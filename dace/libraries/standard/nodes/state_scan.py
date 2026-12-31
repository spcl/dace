# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``StateScan``: the sequence of states a loop-carried recurrence passes through, computed as a parallel scan.

The recurrence is ``s[k+1] = f(s[k], k)`` for ``k`` in ``[begin, end)``, where ``f`` is the ``step`` SDFG: a region
that reads the symbol ``state`` and the iteration symbol ``iterate`` and assigns ``state``. :class:`Scan` carries a
value through a fixed operator; this node carries a STATE through arbitrary code. That composes cheaply in two
cases, the node's ``kind``:

- ``FINITE``: the state takes ``count`` values starting at ``base``
  (:mod:`~dace.transformation.passes.analysis.finite_state`). A block of iterations is the table of its end state
  per start state, and two tables compose by lookup.
- ``GF2_AFFINE``: ``f(s, k) = A s (+) c_k`` over GF(2) with ``A`` the same at every ``k``
  (:mod:`~dace.transformation.passes.analysis.carried_state`). A block of ``l`` iterations is
  ``s -> A^l s (+) c_block``; ``A`` is read off the step at ``begin`` and ``c_block`` is the block run from zero.

Output ``_out[k - begin]`` is the state before iteration ``k``, and ``_out[end - begin]`` the state after the last.

Every expansion is one SDFG, scheduled for the device: ``chunks`` blocks summarize themselves in parallel, one
thread composes the summaries from ``_init`` into each block's start state, and the blocks run again from those
states recording every state. A finite scan does ``(count + 1) * N`` steps against ``N`` for the loop; a GF(2) scan
``2 * N + bits + 1`` steps and ``bits^2 log N`` word operations.

On a CPU a loop is lifted behind a run-time test (:func:`pays_on_team`), and a team too small, or a loop too short, for
all that work runs the loop itself.
"""

import copy
import enum
import re
from types import SimpleNamespace
from typing import Any

import dace
from dace import SDFG, dtypes, library, subsets, symbolic
from dace.libraries.standard import block_reduce
from dace.libraries.standard.block_reduce import BLOCK_COLLECTIVE_THREADS, enclosing_maps, schedule_dispatch
from dace.libraries.standard.helper import ALL_GPU_SCHEDULES, collapse_to_elements, free_parameters
from dace.libraries.standard.pure_components import chain, counted_loop, tasklet_state
from dace.memlet import Memlet
from dace.properties import CodeBlock, EnumProperty, Property, SDFGReferenceProperty, SymbolicProperty
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion
from dace.transformation.transformation import ExpandTransformation

INIT_CONNECTOR = "_init"
OUT_CONNECTOR = "_out"
#: Threads per GPU thread block for the block maps.
GPU_BLOCK_THREADS = 128

#: Recorded on every node: the device trade of the scan against the loop it replaces.
STATE_SCAN_HINT = (
    "parallel -- scan over a recurrence; alt: the sequential loop (often faster on CPU; GF(2) scans do 2x work)"
)


class StateScanKind(enum.Enum):
    """How a :class:`StateScan` summarizes a block of iterations."""

    #: A table of ``count`` end states, one per start state.
    FINITE = "finite"
    #: The constant of ``s -> A^l s (+) c``; ``A`` is shared by every block.
    GF2_AFFINE = "gf2_affine"


def text(expr: symbolic.SymbolicType | int | str) -> str:
    return symbolic.symstr(expr, cpp_mode=False)


def own_names(node: "StateScan", sdfg: SDFG) -> SimpleNamespace:
    """The names the expansion gives the parameters, loop variables and symbols it adds, ``c`` for ``__c``, each
    changed if an operand in ``sdfg``, the step or a property of the node names it."""
    names = ("c", "j", "b", "r", "lo", "hi", "pos", "rec", "seed", "size", "length", "changed", "unit")
    operands = [desc for desc in sdfg.arrays.values() if not desc.transient]
    of_step = [symbolic.symbol(name) for name in (node.state, node.iterate, *node.step.symbols)]
    free = free_parameters([f"__{name}" for name in names], [*operands, node, *of_step])
    return SimpleNamespace(**dict(zip(names, free)))


def chunk_bounds(node: "StateScan", o: SimpleNamespace) -> tuple[str, str]:
    """The first and one-past-last iteration of block ``__c``."""
    size = f"int_ceil({text(node.end - node.begin)}, {text(node.chunks)})"
    return f"{text(node.begin)} + {o.c} * {size}", f"min({text(node.begin)} + ({o.c} + 1) * {size}, {text(node.end)})"


def argument(outer: SDFG, name: str) -> dace.data.Data:
    """``outer``'s container ``name`` as a nested SDFG's non-transient argument."""
    desc = copy.deepcopy(outer.arrays[name])
    desc.transient = False
    return desc


def declare_operands(node: "StateScan", sdfg: SDFG, outer: SDFG, state: dace.SDFGState) -> None:
    """The node's tables and ``_init`` as non-transient containers of ``sdfg``, and ``_out`` as the window of states
    it writes: its container may hold more than one scan's states (one row per block of a kernel)."""
    for edge in state.in_edges(node):
        sdfg.add_datadesc(edge.dst_conn, argument(outer, edge.data.data))
    for edge in state.out_edges(node):
        desc = outer.arrays[edge.data.data]
        subset = edge.data.subset
        assert isinstance(subset, subsets.Range)
        shape, strides = collapse_to_elements(subset, list(desc.strides))
        sdfg.add_array(edge.src_conn, shape, desc.dtype, desc.storage, strides=strides)


def run_sdfg(
    node: "StateScan",
    label: str,
    outer: SDFG,
    seed: str,
    bounds: tuple[str, str],
    sink: str | None,
    index: str,
    record: bool = False,
    speculative: dtypes.ScheduleType | None = None,
) -> SDFG:
    """A sequential run of the step from ``seed`` over ``bounds``. It writes its end state to ``sink[index]`` and,
    with ``record`` or no ``sink``, records every state into ``_out``. ``__c`` and ``__j`` are the map's symbols.
    A ``speculative`` run, given as the schedule it runs under, may start from a state the program never reaches: it
    keeps the state in range by :func:`clamp_state` on a GPU and :func:`stay_in_range` elsewhere."""
    o = own_names(node, outer)
    inner = SDFG(label)
    step = copy.deepcopy(node.step)
    for name, desc in step.arrays.items():
        inner.add_datadesc(name, argument(outer, name) if name in node.in_connectors else copy.deepcopy(desc))
    used = f"{seed} {bounds[0]} {bounds[1]} {index}"
    for name, dtype in [*step.symbols.items(), (o.c, dtypes.int64), (o.j, dtypes.int64)]:
        bound = name == node.iterate
        if not bound and name not in inner.symbols and (name in step.symbols or name in used):
            inner.add_symbol(name, dtype)
    for name in [name for name in outer.arrays if name in re.findall(r"[A-Za-z_]\w*", seed)]:
        inner.add_datadesc(name, argument(outer, name))
    recording = record or sink is None
    for target in dict.fromkeys(name for name in (sink, OUT_CONNECTOR if recording else None) if name is not None):
        inner.add_datadesc(target, argument(outer, target))
    # Bound once: a chunk's end divides by the number of chunks, and the loop tests it at every step
    inner.add_symbol(o.hi, dtypes.int64)
    loop = counted_loop(f"{label}_iterations", node.iterate, bounds[0], o.hi)
    for block in list(step.nodes()):
        loop.add_node(block, is_start_block=not recording and block is step.start_block)
    for edge in step.edges():
        loop.add_edge(edge.src, edge.dst, edge.data)
    if recording:
        at = f"{OUT_CONNECTOR}[{node.iterate} - ({text(node.begin)})]"
        record_state = store_state(node, inner, f"{label}_record", at)
        loop.add_node(record_state, is_start_block=True)
        loop.add_edge(record_state, step.start_block, dace.InterstateEdge())
    runs = loop
    leaves_range = speculative is not None and speculative not in ALL_GPU_SCHEDULES
    if speculative in ALL_GPU_SCHEDULES:
        clamp_state(node, loop)
    elif leaves_range:
        inner.add_symbol(o.pos, dtypes.int64)
        runs = stay_in_range(node, o, loop, step.start_block, o.hi)
    entry = dace.SDFGState(f"{label}_entry", sdfg=inner)
    if sink is not None:
        leave = store_state(node, inner, f"{label}_leave", f"{sink}[{index}]")
    else:
        leave = dace.SDFGState(f"{label}_leave", sdfg=inner)
    first = [entry]
    if node.state in step.arrays:
        inner.add_symbol(o.seed, outer.arrays[OUT_CONNECTOR].dtype)
        first.append(
            tasklet_state(inner, f"{label}_seed", f"first = {o.seed}", {}, {"first": Memlet(f"{node.state}[0]")})
        )
    chain(inner, [*first, runs, leave])
    if leaves_range:
        inner.out_edges(entry)[0].data.assignments[o.pos] = bounds[0]
    inner.out_edges(entry)[0].data.assignments[o.hi] = bounds[1]
    inner.out_edges(entry)[0].data.assignments[o.seed if node.state in step.arrays else node.state] = seed
    inner.reset_cfg_list()
    return inner


def store_state(node: "StateScan", sdfg: SDFG, label: str, target: str) -> dace.SDFGState:
    """A state that writes the carried state to the element ``target``. A state the step holds in a scalar is read
    through a memlet, which an inliner renaming the scalar follows; a tasklet's text it does not."""
    if node.state not in sdfg.arrays:
        return tasklet_state(sdfg, label, f"out = {node.state}", {}, {"out": Memlet(target)})
    return tasklet_state(sdfg, label, "out = held", {"held": Memlet(f"{node.state}[0]")}, {"out": Memlet(target)})


def clamp_state(node: "StateScan", loop: LoopRegion) -> None:
    """Move the state into the FINITE range at the head of every iteration of ``loop``, the step's run on a GPU.

    It is what :func:`stay_in_range` does without its branch: the program's own states are in range and stay as they
    are, and a run that left the range is one the fix-ups discard or the tables never look up. A GPU thread waits at a
    branch on the state for the table read that gave it, before it can start the next iteration's reads. As data the
    range check delays only the reads the state indexes. The state after the last iteration is not clamped, since it
    may lie outside the range.

    One unsigned comparison is enough: a state below the base wraps past every count. aho_corasick on an RTX 3090 took
    44.6 ms with a ``min`` and a ``max``, 35.7 ms with it."""
    start = loop.start_block
    head = loop.add_state(f"{loop.label}_head", is_start_block=True)
    base, count = text(node.base), text(node.count)
    kept = f"({base}) + dace.int64(min(dace.uint64({node.state} - ({base})), dace.uint64(({count}) - 1)))"
    loop.add_edge(head, start, dace.InterstateEdge(assignments={node.state: kept}))


def stay_in_range(
    node: "StateScan", o: SimpleNamespace, loop: LoopRegion, start: ControlFlowBlock, high: str, going: str = ""
) -> LoopRegion:
    """``loop`` around the step, whose first block is ``start``, made to run from iteration ``__pos`` and to leave when
    the state leaves the FINITE range; returns the loop that moves the state back in and resumes until ``high``.
    ``going`` is a further condition of both.

    A table may hold anything for a state the program never reaches (``-1`` for a missing transition), and the step
    would index with it. The program's own states are in range at every iteration, so its runs never leave early. An
    exit costs a CPU a predicted branch, where :func:`clamp_state` would lengthen the chain the steps form. Known
    cost: the comparison made the table form 2.6 % slower on one thread (a counter modulo 16, EPYC 7742)."""
    if loop.in_degree(start) == 0:
        loop.add_edge(loop.add_state(f"{loop.label}_head", is_start_block=True), start, dace.InterstateEdge())
    (edge,) = loop.in_edges(start)
    edge.data.assignments[o.pos] = f"{node.iterate} + 1"
    base, end = text(node.base), text(node.base + node.count)
    loop.init_statement = CodeBlock(f"{node.iterate} = {o.pos}")
    # One unsigned comparison: a state below the base wraps past every count
    loop.loop_condition = CodeBlock(
        f"{node.iterate} < {high} and dace.uint64({node.state} - ({base})) < {text(node.count)}{going}"
    )
    resume = LoopRegion(f"{loop.label}_resume", f"{o.pos} < {high}{going}")
    left = ConditionalBlock(f"{loop.label}_left_range")
    repair = ControlFlowRegion(f"{loop.label}_repair", sdfg=loop.sdfg)
    repair.add_edge(
        repair.add_state("repair", is_start_block=True),
        repair.add_state("repaired"),
        dace.InterstateEdge(assignments={node.state: f"min(max({node.state}, {base}), {end} - 1)"}),
    )
    left.add_branch(CodeBlock(f"{o.pos} < {high}"), repair)
    chain(resume, [loop, left])
    return resume


def finite_compose_sdfg(node: "StateScan", outer: SDFG) -> SDFG:
    """One thread: ``starts`` from ``_init`` and the block tables, and the final state into ``_out``."""
    o = own_names(node, outer)
    inner = SDFG("compose")
    for name in ("__scan_table", "__scan_starts", INIT_CONNECTOR, OUT_CONNECTOR):
        inner.add_datadesc(name, argument(outer, name))
    seed = dace.SDFGState("seed", sdfg=inner)
    copy_in = seed.add_tasklet("seed", {"init": None}, {"first": None}, "first = init")
    seed.add_edge(seed.add_read(INIT_CONNECTOR), None, copy_in, "init", Memlet(f"{INIT_CONNECTOR}[0]"))
    seed.add_edge(copy_in, "first", seed.add_write("__scan_starts"), None, Memlet("__scan_starts[0]"))
    # Only the blocks that hold an iteration: the state after the last one may be outside the table
    blocks = used_chunks(node)
    loop = counted_loop("compose_blocks", o.c, "0", blocks)
    hop = loop.add_state("hop", is_start_block=True)
    look = hop.add_tasklet(
        "look",
        {"tbl": None, "cur": None},
        {"nxt": None},
        f"nxt = tbl[{o.c} * ({text(node.count)}) + cur - ({text(node.base)})]",
    )
    hop.add_edge(hop.add_read("__scan_table"), None, look, "tbl", whole(inner, "__scan_table"))
    hop.add_edge(hop.add_read("__scan_starts"), None, look, "cur", Memlet(f"__scan_starts[{o.c}]"))
    hop.add_edge(look, "nxt", hop.add_write("__scan_starts"), None, Memlet(f"__scan_starts[{o.c} + 1]"))
    final = dace.SDFGState("final", sdfg=inner)
    last = final.add_tasklet("last", {"cur": None}, {"out": None}, "out = cur")
    final.add_edge(final.add_read("__scan_starts"), None, last, "cur", Memlet(f"__scan_starts[{blocks}]"))
    final.add_edge(
        last, "out", final.add_write(OUT_CONNECTOR), None, Memlet(f"{OUT_CONNECTOR}[{text(node.end - node.begin)}]")
    )
    chain(inner, [seed, loop, final])
    inner.reset_cfg_list()
    return inner


#: The uint64 scratch of the GF(2) nests: ``unit[j] = 1 << j``, the step's columns, the block powers, a product
#: staging buffer and one accumulator word. The expansion declares it with the device's storage, as it does
#: ``starts``: 64 words is too large for a kernel's registers.
#: Every container the expansion declares itself carries the ``__scan_`` prefix: the node's operands keep the names the
#: program gave them, and a table called ``full`` or ``starts`` is legal.
GF2_SCRATCH = (
    "__scan_unit",
    "__scan_column",
    "__scan_full",
    "__scan_last",
    "__scan_base",
    "__scan_product",
    "__scan_word",
)


def unit_blocks(o: SimpleNamespace, inner: SDFG, bits: int) -> list[ControlFlowBlock]:
    """``unit[j] = 1 << j`` by doubling, so no shift overflows a narrower literal."""
    one = tasklet_state(inner, "unit_one", "u = 1", {}, {"u": Memlet("__scan_unit[0]")})
    double = counted_loop("unit_doubling", o.j, "1", str(bits))
    double.add_node(
        tasklet_state(
            inner,
            "unit_double",
            "u = v + v",
            {"v": Memlet(f"__scan_unit[{o.j} - 1]")},
            {"u": Memlet(f"__scan_unit[{o.j}]")},
        ),
        is_start_block=True,
    )
    return [one, double]


def word_loop(
    o: SimpleNamespace,
    inner: SDFG,
    label: str,
    bits: int,
    code: str,
    reads: dict[str, Memlet],
    writes: dict[str, Memlet],
):
    """``code`` once per ``__j`` in ``[0, bits)``."""
    loop = counted_loop(label, o.j, "0", str(bits))
    loop.add_node(tasklet_state(inner, label, code, reads, writes), is_start_block=True)
    return loop


def times(o: SimpleNamespace, inner: SDFG, label: str, bits: int, operand: str) -> list[ControlFlowBlock]:
    """``operand := base * operand`` over GF(2): column ``j`` becomes the XOR of the ``base`` columns at its set
    bits, staged through ``product``."""
    rows = counted_loop(f"{label}_columns", o.j, "0", str(bits))
    zero = tasklet_state(inner, f"{label}_zero", "w = 0", {}, {"w": Memlet("__scan_word[0]")})
    fold = counted_loop(f"{label}_bits", o.b, "0", str(bits))
    fold.add_node(
        tasklet_state(
            inner,
            f"{label}_fold",
            f"w = acc ^ (col if ((x >> {o.b}) & 1) == 1 else 0)",
            {"acc": Memlet("__scan_word[0]"), "col": Memlet(f"__scan_base[{o.b}]"), "x": Memlet(f"{operand}[{o.j}]")},
            {"w": Memlet("__scan_word[0]")},
        ),
        is_start_block=True,
    )
    store = tasklet_state(
        inner, f"{label}_store", "y = w", {"w": Memlet("__scan_word[0]")}, {"y": Memlet(f"__scan_product[{o.j}]")}
    )
    chain(rows, [zero, fold, store])
    back = word_loop(
        o,
        inner,
        f"{label}_back",
        bits,
        "y = x",
        {"x": Memlet(f"__scan_product[{o.j}]")},
        {"y": Memlet(f"{operand}[{o.j}]")},
    )
    return [rows, back]


def power_blocks(o: SimpleNamespace, inner: SDFG, bits: int, power: str, exponent: str) -> list[ControlFlowBlock]:
    """``power := A^exponent`` by repeated squaring of ``base``, with ``A``'s columns in ``column``."""
    start = word_loop(
        o,
        inner,
        f"{power}_start",
        bits,
        "p = u\nb = c",
        {"u": Memlet(f"__scan_unit[{o.j}]"), "c": Memlet(f"__scan_column[{o.j}]")},
        {"p": Memlet(f"{power}[{o.j}]"), "b": Memlet(f"__scan_base[{o.j}]")},
    )
    variable = f"__e_{power}"
    squaring = LoopRegion(
        f"{power}_squaring", f"{variable} > 0", variable, f"{variable} = {exponent}", f"{variable} = {variable} // 2"
    )
    odd = ConditionalBlock(f"{power}_odd")
    multiply = ControlFlowRegion(f"{power}_multiply", sdfg=inner)
    chain(multiply, times(o, inner, f"{power}_times", bits, power))
    odd.add_branch(CodeBlock(f"{variable} % 2 == 1"), multiply)
    chain(squaring, [odd, *times(o, inner, f"{power}_square", bits, "__scan_base")])
    return [start, squaring]


def gf2_compose_sdfg(node: "StateScan", outer: SDFG) -> SDFG:
    """One thread: ``A`` from the basis runs, its block powers, ``starts`` and the final state into ``_out``.
    ``basis_images[j]`` (``raw``) is the step at ``begin`` from basis state ``j`` (from zero at ``j == bits``), so
    column ``j`` of ``A`` is ``raw[j] ^ raw[bits]``. Every non-empty block is ``__size`` long except at most one,
    which holds the remainder; ``A^__size`` and that block's power come from repeated squaring."""
    o = own_names(node, outer)
    inner = SDFG("compose")
    for name in ("__scan_raw", "__scan_block", "__scan_starts", INIT_CONNECTOR, OUT_CONNECTOR):
        inner.add_datadesc(name, argument(outer, name))
    bits = node.bits
    for name in GF2_SCRATCH:
        inner.add_datadesc(name, argument(outer, name))
    for name in (o.size, o.length):
        inner.add_symbol(name, dtypes.int64)
    span = text(node.end - node.begin)
    columns = word_loop(
        o,
        inner,
        "columns",
        bits,
        "c = r ^ z",
        {"r": Memlet(f"__scan_raw[{o.j}]"), "z": Memlet(f"__scan_raw[{bits}]")},
        {"c": Memlet(f"__scan_column[{o.j}]")},
    )
    seed = tasklet_state(
        inner, "seed", "first = init", {"init": Memlet(f"{INIT_CONNECTOR}[0]")}, {"first": Memlet("__scan_starts[0]")}
    )
    hops = counted_loop("compose_blocks", o.c, "0", text(node.chunks))
    zero = tasklet_state(inner, "hop_zero", "w = 0", {}, {"w": Memlet("__scan_word[0]")})
    fold = counted_loop("hop_bits", o.b, "0", str(bits))
    fold.add_node(
        tasklet_state(
            inner,
            "hop_fold",
            f"w = acc ^ ((f if {o.length} == {o.size} else (l if {o.length} > 0 else u)) if ((x >> {o.b}) & 1) == 1 else 0)",
            {
                "acc": Memlet("__scan_word[0]"),
                "f": Memlet(f"__scan_full[{o.b}]"),
                "l": Memlet(f"__scan_last[{o.b}]"),
                "u": Memlet(f"__scan_unit[{o.b}]"),
                "x": Memlet(f"__scan_starts[{o.c}]"),
            },
            {"w": Memlet("__scan_word[0]")},
        ),
        is_start_block=True,
    )
    store = tasklet_state(
        inner,
        "hop_store",
        "s = w ^ k",
        {"w": Memlet("__scan_word[0]"), "k": Memlet(f"__scan_block[{o.c}]")},
        {"s": Memlet(f"__scan_starts[{o.c} + 1]")},
    )
    chain(hops, [zero, fold, store])
    low, high = chunk_bounds(node, o)
    hops.out_edges(zero)[0].data.assignments[o.length] = f"({high}) - min({low}, {text(node.end)})"
    final = tasklet_state(
        inner,
        "final",
        "out = cur",
        {"cur": Memlet(f"__scan_starts[{text(node.chunks)}]")},
        {"out": Memlet(f"{OUT_CONNECTOR}[{span}]")},
    )
    blocks = [
        *unit_blocks(o, inner, bits),
        columns,
        *power_blocks(o, inner, bits, "__scan_full", o.size),
        *power_blocks(o, inner, bits, "__scan_last", f"({span}) % max({o.size}, 1)"),
        seed,
        hops,
        final,
    ]
    chain(inner, blocks)
    inner.out_edges(blocks[0])[0].data.assignments[o.size] = f"int_ceil({span}, {text(node.chunks)})"
    inner.reset_cfg_list()
    return inner


def basis_sdfg(node: "StateScan", outer: SDFG) -> SDFG:
    """``seeds[j]``: the basis state ``1 << j`` for ``j < bits``, and zero at ``j == bits``."""
    o = own_names(node, outer)
    inner = SDFG("basis")
    inner.add_datadesc("__scan_seeds", argument(outer, "__scan_seeds"))
    bits = node.bits
    inner.add_datadesc("__scan_unit", argument(outer, "__scan_unit"))
    copy_out = word_loop(
        o,
        inner,
        "basis_copy",
        bits,
        "s = u",
        {"u": Memlet(f"__scan_unit[{o.j}]")},
        {"s": Memlet(f"__scan_seeds[{o.j}]")},
    )
    clear = tasklet_state(inner, "basis_zero", "s = 0", {}, {"s": Memlet(f"__scan_seeds[{bits}]")})
    chain(inner, [*unit_blocks(o, inner, bits), copy_out, clear])
    inner.reset_cfg_list()
    return inner


def whole(sdfg: SDFG, name: str) -> Memlet:
    return Memlet.from_array(name, sdfg.arrays[name])


def nest(
    state: dace.SDFGState,
    sdfg: SDFG,
    inner: SDFG,
    reads: list[str],
    writes: list[str],
    ranges: dict[str, str | subsets.Subset],
    schedule: dtypes.ScheduleType,
) -> None:
    """``inner`` under a map over ``ranges``, reading and writing whole containers of ``sdfg``."""
    entry, leave = state.add_map(inner.name, ranges, schedule=schedule)
    if schedule == dtypes.ScheduleType.GPU_Device:
        # one thread per map point; a single-point map gets one thread
        threads = GPU_BLOCK_THREADS if list(ranges.values()) != ["0:1"] else 1
        entry.map.schedule = entry.map.schedule.replace(block_size=(threads, 1, 1))
    mapping = {name: name for name in inner.free_symbols if name not in inner.arrays}
    # add_nested_sdfg takes None-valued connector dicts but its annotation lacks them
    call = state.add_nested_sdfg(
        inner,
        dict.fromkeys(reads),  # type: ignore[arg-type]
        dict.fromkeys(writes),  # type: ignore[arg-type]
        symbol_mapping=mapping,
    )
    for name in reads:
        entry.add_in_connector(f"IN_{name}")
        entry.add_out_connector(f"OUT_{name}")
        state.add_edge(state.add_read(name), None, entry, f"IN_{name}", whole(sdfg, name))
        state.add_edge(entry, f"OUT_{name}", call, name, whole(sdfg, name))
    if not reads:
        state.add_edge(entry, None, call, None, Memlet())
    for name in writes:
        leave.add_in_connector(f"IN_{name}")
        leave.add_out_connector(f"OUT_{name}")
        state.add_edge(call, name, leave, f"IN_{name}", whole(sdfg, name))
        state.add_edge(leave, f"OUT_{name}", state.add_write(name), None, whole(sdfg, name))


def phases(region: ControlFlowRegion, count: int) -> list[dace.SDFGState]:
    states = [region.add_state(f"phase_{index}", is_start_block=index == 0) for index in range(count)]
    for first, second in zip(states, states[1:]):
        region.add_edge(first, second, dace.InterstateEdge())
    return states


#: What the regions, the scratch and the serial part of a FINITE scan cost, in steps of its loop. Measured on an EPYC
#: 7742 over 20000 iterations on 4 and 8 threads: 5000 (KMP) to 10000 (an automaton of 4 or 16 states).
TEAM_OVERHEAD_STEPS = 1 << 13

#: Iterations per state besides those: 16 chunks of the 8 iterations per state ``ChooseStateScanChunks`` cuts a CPU chunk
#: to at least, for its run to meet the one that corrects it. A shorter loop leaves threads of the team without a chunk.
MEETING_STEPS_PER_STATE = 1 << 7

#: The schedules a FINITE scan speculates on: one team or grid runs every chunk at once.
SPECULATIVE_SCHEDULES = (dtypes.ScheduleType.CPU_Multicore, dtypes.ScheduleType.GPU_Device)


def used_chunks(node: "StateScan") -> str:
    """How many chunks hold an iteration: the ones after them are empty."""
    span = text(node.end - node.begin)
    return f"int_ceil({span}, max(int_ceil({span}, {text(node.chunks)}), 1))"


def last_chunk(node: "StateScan") -> str:
    """The last chunk that holds an iteration, 0 when none does."""
    return f"max({used_chunks(node)} - 1, 0)"


def fixup_sdfg(node: "StateScan", outer: SDFG) -> SDFG:
    """Chunk ``__c`` (at least 1) reruns from the end state of the last chunk before it until its state meets the
    one its previous run recorded there: from that iteration on both runs agree. ``__scan_next[__c]`` is its end
    state, and ``__scan_moved[__c]`` is 1 iff that end state changed."""
    o = own_names(node, outer)
    inner = SDFG("fixup")
    step = copy.deepcopy(node.step)
    for name, desc in step.arrays.items():
        inner.add_datadesc(name, argument(outer, name) if name in node.in_connectors else copy.deepcopy(desc))
    for name in ("__scan_ends", "__scan_next", "__scan_moved", OUT_CONNECTOR):
        inner.add_datadesc(name, argument(outer, name))
    # a shape may have declared one already (a reloaded SDFG types it from its text)
    for name, dtype in step.symbols.items():
        if name != node.iterate and name not in inner.symbols:
            inner.add_symbol(name, dtype)
    if node.state not in inner.symbols:
        inner.add_symbol(node.state, outer.arrays[OUT_CONNECTOR].dtype)
    for name in (o.c, o.lo, o.hi, o.pos):
        inner.add_symbol(name, dtypes.int64)
    inner.add_symbol(o.rec, outer.arrays[OUT_CONNECTOR].dtype)
    low, high = chunk_bounds(node, o)
    first, end, it = text(node.begin), text(node.end), node.iterate
    loop = LoopRegion(
        "fixup_iterations", f"{it} < {o.hi} and {node.state} != {o.rec}", it, f"{it} = {o.lo}", f"{it} = {it} + 1"
    )
    record = dace.SDFGState("fixup_record", sdfg=inner)
    write = record.add_tasklet("record", {}, {"__o": None}, f"__o = {node.state}")
    record.add_edge(write, "__o", record.add_write(OUT_CONNECTOR), None, Memlet(f"{OUT_CONNECTOR}[{it} - ({first})]"))
    loop.add_node(record, is_start_block=True)
    for block in list(step.nodes()):
        loop.add_node(block)
    for edge in step.edges():
        loop.add_edge(edge.src, edge.dst, edge.data)
    # the state the previous run recorded before the next iteration, read before this run overwrites it
    loop.add_edge(
        record,
        step.start_block,
        dace.InterstateEdge(
            assignments={o.pos: f"{it} + 1", o.rec: f"{OUT_CONNECTOR}[min({it} + 1, {o.hi} - 1) - ({first})]"}
        ),
    )
    runs = stay_in_range(node, o, loop, step.start_block, o.hi, f" and {node.state} != {o.rec}")
    entry = dace.SDFGState("fixup_entry", sdfg=inner)
    seed = dace.SDFGState("fixup_seed", sdfg=inner)
    leave = tasklet_state(
        inner,
        "fixup_leave",
        f"__nxt = __old if {o.pos} < {o.hi} else {node.state}\n__moved = 1 if (__nxt != __old and {o.lo} < {o.hi}) else 0",
        {"__old": Memlet(f"__scan_ends[{o.c}]")},
        {"__nxt": Memlet(f"__scan_next[{o.c}]"), "__moved": Memlet(f"__scan_moved[{o.c}]")},
    )
    chain(inner, [entry, seed, runs, leave])
    inner.out_edges(entry)[0].data.assignments.update(
        {node.state: f"__scan_ends[min({o.c} - 1, {last_chunk(node)})]", o.lo: low, o.hi: high}
    )
    inner.out_edges(seed)[0].data.assignments.update(
        {o.pos: o.lo, o.rec: f"{OUT_CONNECTOR}[min({o.lo}, {end}) - ({first})]"}
    )
    inner.reset_cfg_list()
    return inner


def any_moved_sdfg(node: "StateScan", outer: SDFG) -> SDFG:
    """One thread: ``__scan_flag[0]`` is the number of chunks whose end state moved."""
    o = own_names(node, outer)
    inner = SDFG("any_moved")
    for name in ("__scan_moved", "__scan_flag"):
        inner.add_datadesc(name, argument(outer, name))
    clear = tasklet_state(inner, "clear", "f = 0", {}, {"f": Memlet("__scan_flag[0]")})
    fold = counted_loop("any_chunk", o.c, "1", text(node.chunks))
    fold.add_node(
        tasklet_state(
            inner,
            "fold",
            "f = a + m",
            {"a": Memlet("__scan_flag[0]"), "m": Memlet(f"__scan_moved[{o.c}]")},
            {"f": Memlet("__scan_flag[0]")},
        ),
        is_start_block=True,
    )
    chain(inner, [clear, fold])
    inner.reset_cfg_list()
    return inner


def count_moved(
    node: "StateScan", sdfg: SDFG, schedule: dtypes.ScheduleType, single: dtypes.ScheduleType
) -> list[dace.SDFGState]:
    """States that leave the number of chunks whose end state moved in ``__scan_flag[0]``.

    One thread counts the few hundred chunks of a CPU team. A GPU scan has up to 126000 chunks: one thread of an RTX 4050 took
    4 ms a round, a fifth of a scan of 64 million iterations, so there every chunk adds to the count."""
    o = own_names(node, sdfg)
    count = dace.SDFGState("any_moved", sdfg=sdfg)
    if schedule != dtypes.ScheduleType.GPU_Device:
        nest(count, sdfg, any_moved_sdfg(node, sdfg), ["__scan_moved"], ["__scan_flag"], {o.unit: "0:1"}, single)
        return [count]
    clear = dace.SDFGState("clear_moved", sdfg=sdfg)
    unit = clear.add_mapped_tasklet(
        "clear_moved",
        {o.unit: "0:1"},
        {},
        "f = 0",
        {"f": Memlet("__scan_flag[0]")},
        schedule=single,
        external_edges=True,
    )[1]
    unit.map.schedule = unit.map.schedule.replace(block_size=(1, 1, 1))
    chunks = count.add_mapped_tasklet(
        "any_moved",
        {o.c: f"1:{text(node.chunks)}"},
        {"m": Memlet(f"__scan_moved[{o.c}]")},
        "f = m",
        {"f": Memlet("__scan_flag[0]", wcr="lambda a, b: a + b")},
        schedule=schedule,
        external_edges=True,
    )[1]
    chunks.map.schedule = chunks.map.schedule.replace(block_size=(GPU_BLOCK_THREADS, 1, 1))
    return [clear, count]


def final_sdfg(node: "StateScan", outer: SDFG) -> SDFG:
    """One thread: the state after the last iteration into ``_out``."""
    inner = SDFG("final")
    for name in ("__scan_ends", OUT_CONNECTOR):
        inner.add_datadesc(name, argument(outer, name))
    chain(
        inner,
        [
            tasklet_state(
                inner,
                "final",
                "out = cur",
                {"cur": Memlet(f"__scan_ends[{last_chunk(node)}]")},
                {"out": Memlet(f"{OUT_CONNECTOR}[{text(node.end - node.begin)}]")},
            )
        ],
    )
    inner.reset_cfg_list()
    return inner


def speculate(
    node: "StateScan",
    sdfg: SDFG,
    outer: SDFG,
    tables: list[str],
    schedule: dtypes.ScheduleType,
    storage: dtypes.StorageType,
    single: dtypes.ScheduleType,
) -> ControlFlowRegion:
    """The work-optimal form of a FINITE scan, built into ``sdfg``; returns the region the table form goes into, which
    runs when the speculation fails.

    Every chunk runs once from a guess, ``_init`` for the first and ``base`` for the rest, recording its states.
    Then rounds of fix-ups: in parallel, each chunk reruns from the end state the chunk before it reached in the
    previous round and stops at the first state that equals the one it recorded, since both runs agree from there
    on. A round in which no end state moves leaves every state right. An automaton that forgets its start (KMP: the
    state depends on the last ``count - 1`` symbols only) meets the recorded run within a few iterations, so the scan
    does about ``N`` steps in two rounds instead of ``(count + 1) * N``. After ``count + 1`` rounds that still move
    states (a counter modulo ``count`` never meets), the table form runs instead.

    On a CPU team the thread count decides more. A round reruns the chunks behind an end
    state that moved, so ``moved`` of them need up to ``moved * min(count + 1, moved)`` chunk runs more: the rounds
    end once the team would take longer for those than one thread for all ``chunks``. The table form replaces a failed
    speculation on more than ``count + 1`` threads, and one run from ``_init`` on fewer.
    """
    o = own_names(node, sdfg)
    chunks = text(node.chunks)
    dtype = sdfg.arrays[OUT_CONNECTOR].dtype
    for name in ("__scan_ends", "__scan_next"):
        sdfg.add_array(name, [node.chunks + 1], dtype, storage=storage, transient=True)
    sdfg.add_array("__scan_moved", [node.chunks + 1], dtypes.int64, storage=storage, transient=True)
    sdfg.add_array("__scan_flag", [2], dtypes.int64, storage=storage, transient=True)
    flag = "__scan_flag"
    if schedule in ALL_GPU_SCHEDULES:
        flag = "__scan_flag_host"
        sdfg.add_array(flag, [2], dtypes.int64, storage=dtypes.StorageType.CPU_Heap, transient=True)
    sdfg.add_symbol(o.changed, dtypes.int64)
    on_team = schedule == dtypes.ScheduleType.CPU_Multicore
    going = f"{o.changed} != 0"
    if on_team:
        declare_thread_count(outer)
        sdfg.add_symbol(symbolic.NUM_THREADS_SYMBOL, dtypes.int64)
        going += (
            f" and {o.changed} * min({text(node.count)} + 1, {o.changed}) < ({chunks}) * {symbolic.NUM_THREADS_SYMBOL}"
        )
    guess = dace.SDFGState("speculate", sdfg=sdfg)
    seed = f"{INIT_CONNECTOR}[0] + min({o.c}, 1) * (({text(node.base)}) - {INIT_CONNECTOR}[0])"
    nest(
        guess,
        sdfg,
        run_sdfg(
            node,
            "block_guess",
            sdfg,
            seed,
            chunk_bounds(node, o),
            "__scan_ends",
            o.c,
            record=True,
            speculative=schedule,
        ),
        [*tables, INIT_CONNECTOR],
        ["__scan_ends", OUT_CONNECTOR],
        {o.c: f"0:{chunks}"},
        schedule,
    )
    rounds = LoopRegion(
        "fixup_rounds", f"{o.r} < ({text(node.count)}) + 1 and {going}", o.r, f"{o.r} = 0", f"{o.r} = {o.r} + 1"
    )
    fix = dace.SDFGState("fixup", sdfg=sdfg)
    nest(
        fix,
        sdfg,
        fixup_sdfg(node, sdfg),
        [*tables, "__scan_ends", OUT_CONNECTOR],
        ["__scan_next", "__scan_moved", OUT_CONNECTOR],
        {o.c: f"1:{chunks}"},
        schedule,
    )
    advance = dace.SDFGState("advance", sdfg=sdfg)
    entry = advance.add_mapped_tasklet(
        "advance",
        {o.c: f"1:{chunks}"},
        {"n": Memlet(f"__scan_next[{o.c}]")},
        "e = n",
        {"e": Memlet(f"__scan_ends[{o.c}]")},
        schedule=schedule,
        external_edges=True,
    )[1]
    if schedule == dtypes.ScheduleType.GPU_Device:
        entry.map.schedule = entry.map.schedule.replace(block_size=(GPU_BLOCK_THREADS, 1, 1))
    body = [fix, advance, *count_moved(node, sdfg, schedule, single)]
    if flag != "__scan_flag":
        fetch = dace.SDFGState("fetch_flag", sdfg=sdfg)
        fetch.add_nedge(fetch.add_read("__scan_flag"), fetch.add_write(flag), Memlet("__scan_flag[0:2]"))
        body.append(fetch)
    body.append(dace.SDFGState("round_end", sdfg=sdfg))
    chain(rounds, body)
    rounds.in_edges(body[-1])[0].data.assignments[o.changed] = f"{flag}[0]"
    decide = ConditionalBlock("speculation_failed")
    held = ControlFlowRegion("speculation_held", sdfg=sdfg)
    done = held.add_state("final", is_start_block=True)
    nest(done, sdfg, final_sdfg(node, sdfg), ["__scan_ends"], [OUT_CONNECTOR], {o.unit: "0:1"}, single)
    decide.add_branch(CodeBlock(f"{o.changed} == 0"), held)
    fallback = ControlFlowRegion("table_scan", sdfg=sdfg)
    if on_team:
        decide.add_branch(CodeBlock(f"{symbolic.NUM_THREADS_SYMBOL} > {text(node.count)} + 1"), fallback)
        one_run = ControlFlowRegion("one_run", sdfg=sdfg)
        sequential_scan(node, sdfg, one_run, tables, single)
        decide.add_branch(None, one_run)
    else:
        decide.add_branch(None, fallback)
    chain(sdfg, [guess, rounds, decide])
    sdfg.out_edges(guess)[0].data.assignments[o.changed] = "1"
    return fallback


def pays_on_team(node: "StateScan", redone: bool, tables: bool = False) -> str:
    """Whether the scan and the map after it beat the loop: the premise :class:`LiftScans` versions a loop under on a
    CPU. The team does ``work`` steps per step of the loop, and a serial part besides: for a FINITE scan the regions and
    the iterations two runs take to meet, for a GF(2) scan the powers of its matrix, ``bits^2`` word operations for each
    bit of the block length, about four to a step (15000 steps measured at 64 bits).

    The scan alone is two: a GF(2) scan runs every iteration twice, and a speculative run costs a second step in its
    range check and the state it stores. ``redone``: the loop's other work needs the step again, which is a third.
    ``tables``: the speculation fails after ``count + 1`` rounds and the table form runs from each state, up to
    ``2 * (count + 1)`` runs more of two steps each."""
    work = f"{3 if redone else 2}" + (f" - 4 * ({text(node.count)} + 1)" if tables else "")
    threads = symbolic.NUM_THREADS_SYMBOL
    span = text(node.end - node.begin)
    return f"({threads} - {work}) * ({span}) > {threads} * ({text(serial_steps(node))})"


def serial_steps(node: "StateScan") -> symbolic.SymbolicType | int:
    """What the serial part of a scan on a CPU team costs, in steps of its loop."""
    if node.kind is StateScanKind.GF2_AFFINE:
        return 4 * node.bits**2
    return TEAM_OVERHEAD_STEPS + MEETING_STEPS_PER_STATE * node.count


def never_pays_on_team(node: "StateScan", facts: symbolic.Facts) -> bool:
    """Whether :func:`pays_on_team` is false for every team and size: the loop is no longer than the serial part."""
    span = node.end - node.begin
    if symbolic.provably_le(span, serial_steps(node), facts):
        return True
    # The prover takes no product of sizes: ``N * M`` states are at least ``N`` once ``M`` is positive
    count = symbolic.pystr_to_symbolic(node.count)
    return node.kind is StateScanKind.FINITE and any(
        symbolic.provably_le(span, factor, facts) and symbolic.provably_positive(count / factor, facts)
        for factor in count.as_powers_dict()
    )


def declare_thread_count(sdfg: SDFG) -> None:
    """Declare the reserved thread-count symbol, which the top level sets, in ``sdfg`` and every SDFG around it."""
    name = symbolic.NUM_THREADS_SYMBOL
    while True:
        if name not in sdfg.symbols:
            sdfg.add_symbol(name, dtypes.int64)
        owner = sdfg.parent_nsdfg_node
        if owner is None:
            return
        owner.symbol_mapping[name] = symbolic.pystr_to_symbolic(name)
        sdfg = sdfg.parent_sdfg


def sequential_scan(
    node: "StateScan", sdfg: SDFG, region: ControlFlowRegion, tables: list[str], single: dtypes.ScheduleType
) -> None:
    """The loop itself, into ``region``: one run from ``_init``, its end state after the recorded ones."""
    o = own_names(node, sdfg)
    run = run_sdfg(
        node,
        "sequential_scan",
        sdfg,
        f"{INIT_CONNECTOR}[0]",
        (text(node.begin), text(node.end)),
        OUT_CONNECTOR,
        text(node.end - node.begin),
        record=True,
    )
    main = region.add_state("sequential_scan", is_start_block=True)
    nest(main, sdfg, run, [*tables, INIT_CONNECTOR], [OUT_CONNECTOR], {o.unit: "0:1"}, single)


def scan_sdfg(node: "StateScan", state: dace.SDFGState, outer: SDFG, schedule: dtypes.ScheduleType) -> SDFG:
    """The expansion with every map at ``schedule``."""
    sdfg = SDFG(f"{node.label}_expansion")
    declare_operands(node, sdfg, outer, state)
    o = own_names(node, sdfg)
    on_gpu = schedule in ALL_GPU_SCHEDULES
    storage = dtypes.StorageType.GPU_Global if on_gpu else dtypes.StorageType.CPU_Heap
    if schedule == dtypes.ScheduleType.GPU_ThreadBlock:
        # one block runs the whole scan: its scratch is the block's
        storage = dtypes.StorageType.GPU_Shared  # type: ignore[assignment]  # a template class equal to every instance
    single = schedule if on_gpu else dtypes.ScheduleType.Sequential
    tables = sorted(edge.dst_conn for edge in state.in_edges(node) if edge.dst_conn != INIT_CONNECTOR)
    if symbolic.pystr_to_symbolic(node.chunks) == 1:
        sequential_scan(node, sdfg, sdfg, tables, single)
        sdfg.reset_cfg_list()
        return sdfg
    dtype = sdfg.arrays[OUT_CONNECTOR].dtype
    # flat and one element longer than needed: a container of one element reaches a tasklet as a scalar, not an array
    sdfg.add_array("__scan_starts", [node.chunks + 1], dtype, storage=storage, transient=True)
    chunks = text(node.chunks)
    blocks = chunk_bounds(node, o)
    if node.kind is StateScanKind.FINITE:
        sdfg.add_array("__scan_table", [node.chunks * node.count + 1], dtype, storage=storage, transient=True)
        region: ControlFlowRegion = sdfg
        if schedule in SPECULATIVE_SCHEDULES:
            region = speculate(node, sdfg, outer, tables, schedule, storage, single)
        first, second, third = phases(region, 3)
        table_range: dict[str, str | subsets.Subset] = {o.c: f"0:{chunks}", o.j: f"0:{text(node.count)}"}
        if schedule == dtypes.ScheduleType.GPU_ThreadBlock:
            # a block's x lane takes the last parameter: chunks there, as in the last phase, keep the block at
            # chunks x count lanes instead of chunks x chunks
            table_range = dict(reversed(table_range.items()))
        nest(
            first,
            sdfg,
            run_sdfg(
                node,
                "block_table",
                sdfg,
                f"({text(node.base)}) + {o.j}",
                blocks,
                "__scan_table",
                f"{o.c} * ({text(node.count)}) + {o.j}",
                speculative=schedule,
            ),
            tables,
            ["__scan_table"],
            table_range,
            schedule,
        )
        nest(
            second,
            sdfg,
            finite_compose_sdfg(node, sdfg),
            ["__scan_table", INIT_CONNECTOR],
            ["__scan_starts", OUT_CONNECTOR],
            {o.unit: "0:1"},
            single,
        )
    else:
        sdfg.add_array("__scan_seeds", [node.bits + 1], dtype, storage=storage, transient=True)
        sdfg.add_array("__scan_raw", [node.bits + 1], dtype, storage=storage, transient=True)
        sdfg.add_array("__scan_block", [node.chunks + 1], dtype, storage=storage, transient=True)
        for name in GF2_SCRATCH:
            words = 1 if name == "__scan_word" else node.bits
            sdfg.add_array(name, [words], dtypes.uint64, storage=storage, transient=True)
        basis, columns, summaries, second, third = phases(sdfg, 5)
        nest(basis, sdfg, basis_sdfg(node, sdfg), [], ["__scan_seeds", "__scan_unit"], {o.unit: "0:1"}, single)
        once = (text(node.begin), f"min({text(node.begin)} + 1, {text(node.end)})")
        nest(
            columns,
            sdfg,
            run_sdfg(node, "basis_step", sdfg, f"__scan_seeds[{o.j}]", once, "__scan_raw", o.j),
            [*tables, "__scan_seeds"],
            ["__scan_raw"],
            {o.j: f"0:{node.bits + 1}"},
            schedule,
        )
        nest(
            summaries,
            sdfg,
            run_sdfg(node, "block_constant", sdfg, "0", blocks, "__scan_block", o.c),
            tables,
            ["__scan_block"],
            {o.c: f"0:{chunks}"},
            schedule,
        )
        nest(
            second,
            sdfg,
            gf2_compose_sdfg(node, sdfg),
            ["__scan_raw", "__scan_block", INIT_CONNECTOR],
            ["__scan_starts", OUT_CONNECTOR, *GF2_SCRATCH],
            {o.unit: "0:1"},
            single,
        )
    nest(
        third,
        sdfg,
        run_sdfg(node, "block_states", sdfg, f"__scan_starts[{o.c}]", blocks, None, ""),
        [*tables, "__scan_starts"],
        [OUT_CONNECTOR],
        {o.c: f"0:{chunks}"},
        schedule,
    )
    sdfg.reset_cfg_list()
    return sdfg


@library.expansion
class ExpandCPU(ExpandTransformation):
    """The block maps on ``CPU_Multicore``."""

    environments: list[type] = []

    @staticmethod
    def expansion(node: "StateScan", state: dace.SDFGState, sdfg: SDFG) -> SDFG:  # type: ignore[override]  # narrows the node type
        return scan_sdfg(node, state, sdfg, dtypes.ScheduleType.CPU_Multicore)


@library.expansion
class ExpandCUDA(ExpandTransformation):
    """The block maps on ``GPU_Device``; the GPU code generator lowers them for CUDA and HIP alike."""

    environments: list[type] = []

    @staticmethod
    def expansion(node: "StateScan", state: dace.SDFGState, sdfg: SDFG) -> SDFG:  # type: ignore[override]  # narrows the node type
        return scan_sdfg(node, state, sdfg, dtypes.ScheduleType.GPU_Device)


def block_chunks(node: "StateScan") -> int | None:
    """How many chunks one block of :data:`BLOCK_COLLECTIVE_THREADS` lanes scans in: one lane per chunk and start
    state (FINITE), or one per chunk (GF2-affine); ``None`` for a FINITE scan whose state count is not a literal."""
    if node.kind is StateScanKind.GF2_AFFINE:
        return BLOCK_COLLECTIVE_THREADS
    count = symbolic.pystr_to_symbolic(node.count)
    if not count.is_Integer or not 0 < int(count) <= BLOCK_COLLECTIVE_THREADS:
        return None
    return BLOCK_COLLECTIVE_THREADS // int(count)


@library.expansion
class ExpandCUDABlock(ExpandTransformation):
    """One thread BLOCK scans inside a kernel: the chunk maps across its lanes, the scratch in shared memory."""

    environments: list[type] = []
    runs_inside_kernel = True

    @staticmethod
    def expansion(node: "StateScan", state: dace.SDFGState, sdfg: SDFG) -> SDFG:  # type: ignore[override]  # narrows the node type
        chunks = block_chunks(node)
        if chunks is None:
            raise NotImplementedError(f"StateScan(CUDA (block)): {node.count} states do not fit one block")
        # the node is replaced by its expansion, so the chunking is its own to change
        node.chunks = chunks
        return scan_sdfg(node, state, sdfg, dtypes.ScheduleType.GPU_ThreadBlock)


@library.expansion
class ExpandPure(ExpandTransformation):
    """Sequential maps, for consumers that read the SDFG. Inside a map one thread runs the scan: one chunk, no scratch."""

    environments: list[type] = []
    runs_inside_kernel = True

    @staticmethod
    def expansion(node: "StateScan", state: dace.SDFGState, sdfg: SDFG) -> SDFG:  # type: ignore[override]  # narrows the node type
        if enclosing_maps(node, state):
            node.chunks = 1
        return scan_sdfg(node, state, sdfg, dtypes.ScheduleType.Sequential)


@library.expansion
class ExpandAuto(ExpandTransformation):
    """Picks ``CPU``, ``CUDA`` or ``pure`` from the node's schedule: inside a kernel, ``pure``, which each thread runs."""

    environments: list[type] = []
    runs_inside_kernel = True

    @staticmethod
    def expansion(node: "StateScan", state: dace.SDFGState, sdfg: SDFG) -> SDFG:  # type: ignore[override]  # narrows the node type
        return schedule_dispatch(node, state)


@library.node
class StateScan(nodes.LibraryNode):
    """The states of the recurrence ``s[k+1] = step(s[k], k)`` over ``k`` in ``[begin, end)``.

    Inputs: one connector per container the step reads, named as the step names it, and ``_init``, the state
    before ``begin``. Output: ``_out``, ``end - begin + 1`` states.
    """

    kind = EnumProperty(dtype=StateScanKind, default=StateScanKind.FINITE, desc="How a block is summarized.")
    step = SDFGReferenceProperty(
        allow_none=True,
        desc="The step: a region reading the symbols ``state`` and ``iterate`` and assigning ``state``.",
    )
    state = Property(dtype=str, default="", desc="The carried state symbol.")
    iterate = Property(dtype=str, default="", desc="The iteration symbol the step reads.")
    begin = SymbolicProperty(default=0, desc="The first iteration.")
    end = SymbolicProperty(default=0, desc="One past the last iteration.")
    base = SymbolicProperty(default=0, desc="FINITE: the smallest state.")
    count = SymbolicProperty(default=1, desc="FINITE: how many states there are.")
    bits = Property(dtype=int, default=64, desc="GF2_AFFINE: the width of the state, at most 64.")
    chunks = SymbolicProperty(default=256, desc="How many blocks the iterations are cut into.")

    implementations = {
        "CPU": ExpandCPU,
        "CUDA": ExpandCUDA,
        "CUDA (block)": ExpandCUDABlock,
        "pure": ExpandPure,
        "Auto": ExpandAuto,
    }
    default_implementation = "Auto"

    def __init__(self, name: str = "StateScan", tables: tuple[str, ...] = (), *args: Any, **kwargs: Any) -> None:
        super().__init__(
            name, *args, inputs=dict.fromkeys([*tables, INIT_CONNECTOR]), outputs={OUT_CONNECTOR: None}, **kwargs
        )
        self.specialization_hint = STATE_SCAN_HINT

    @property
    def free_symbols(self) -> set[str]:
        """The node's own symbols and the ones its step reads from outside: a pass that drops symbols nothing uses
        must see the step's, which live in a property it does not walk."""
        own = super().free_symbols
        if self.step is None:
            return own
        return own | (self.step.free_symbols - set(self.step.arrays) - {self.state, self.iterate})

    def rename_symbols(self, repl: dict[str, str]) -> None:
        """The step names the symbols it reads from outside as the caller does."""
        if self.step is None:
            return
        own = {self.state, self.iterate, *self.step.arrays}
        renames = {old: new for old, new in repl.items() if old in self.step.free_symbols and old not in own}
        if renames:
            self.step.replace_dict(renames)

    def validate(self, sdfg: SDFG, state: dace.SDFGState):
        connected = {edge.dst_conn for edge in state.in_edges(self)}
        if INIT_CONNECTOR not in connected or not state.out_edges(self):
            raise ValueError(f"{self.label}: '{INIT_CONNECTOR}' and '{OUT_CONNECTOR}' must be connected")
        if self.step is None or not self.state or not self.iterate:
            raise ValueError(f"{self.label}: step, state and iterate must be set")
        if self.kind is StateScanKind.GF2_AFFINE and not 0 < self.bits <= 64:
            raise ValueError(f"{self.label}: a GF(2) state is 1 to 64 bits wide, not {self.bits}")


def state_scan_block_refusal(node: StateScan, state: dace.SDFGState, sdfg: SDFG) -> str | None:
    """Why the block lowering refuses ``node``: a FINITE scan whose state count is not a literal up to the block."""
    return None if block_chunks(node) is not None else "state count is not a literal of at most one block"


block_reduce.BLOCK_REFUSALS[StateScan] = state_scan_block_refusal  # type: ignore[assignment]  # narrows the node type
block_reduce.LANE_MAP_NODES.append(StateScan)
