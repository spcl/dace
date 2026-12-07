# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Schedule an accumulating scatter ``y[key[i]] += e(i)`` without atomics when a declared fact orders its keys.

Two premises qualify, each read off the key array's declared facts:

* ``NONDECREASING`` on ``key`` (sorted keys): colliding updates are adjacent, so the scatter becomes a segmented
  reduction. One parallel pass stores ``e(i)`` into a scratch array, a second one lets the first iteration of every
  run of equal keys sum its run and update ``y[key]`` with one plain store.
* ``COLOR_INJECTIVE`` on ``key`` with ``segments`` naming a nonnegative color array (FEM and mesh assembly
  colorings): ``key`` is injective within each color class. The scratch pass runs first, then the colors in
  sequence, each color's iterations a parallel loop with plain stores.

With guards on (config ``optimizer.canonicalization.guards``) the loop is versioned on a hoisted O(n) check of the
premise, the original loop kept as the fallback; with guards off the declared fact is trusted.
"""

import ast
from typing import NamedTuple

import numpy as np

import dace
from dace import SDFG, Memlet, SDFGState, data, dtypes, symbolic
from dace.sdfg import nodes
from dace.sdfg import tasklet_utils as tutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ControlFlowRegion, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.loop_specialization import (
    ACCUMULATIONS,
    body_assignments,
    specialize_loop_under_condition,
)
from dace.transformation.passes.parallelization.contracts.guarded_scatter import splice_guard_before
from dace.transformation.passes.parallelization.contracts.under_constraint import (
    attached,
    nondecreasing_check,
    pointer_check_host,
)
from dace.transformation.passes.scatter_conflict_guard import build_guard_states

SORTED_HINT = (
    "parallel -- segmented reduction: {key} is nondecreasing, so the updates of {target} through equal keys are "
    "adjacent; the first iteration of each run of equal {key} sums the run and updates {target} once, no atomics"
)
COLORED_HINT = (
    "parallel per color -- {key} is injective within each color class of {color}: the colors run in order, the "
    "iterations of one color update distinct elements of {target}, no atomics"
)


class KeyedSum(NamedTuple):
    """A loop's one accumulation ``target[s] = target[s] + e`` with ``s = key[i]`` bound in the loop body."""

    state: SDFGState
    tasklet: nodes.Tasklet
    read: MultiConnectorEdge[Memlet]
    write: MultiConnectorEdge[Memlet]
    target: str
    key: str
    low: symbolic.SymbolicType
    high: symbolic.SymbolicType


def keyed_sum(loop: LoopRegion) -> KeyedSum | None:
    """The :class:`KeyedSum` of ``loop`` when its only access to a one-dimensional non-transient ``target`` is one
    sum into ``target[s]``, ``s`` loaded from ``key[i]`` at the loop variable ``i``, the loop has stride 1 and
    ``key`` is a one-dimensional integer input nothing writes; ``None`` otherwise."""
    sdfg = loop.sdfg
    low, last = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    if low is None or last is None or loop_analysis.get_loop_stride(loop) != 1:
        return None
    bound = {}
    for name, value in body_assignments(loop).items():
        try:
            expr = ast.parse(value, mode="eval").body
        except SyntaxError:
            continue
        if (
            isinstance(expr, ast.Subscript)
            and isinstance(expr.value, ast.Name)
            and ast.unparse(expr.slice) == str(loop.loop_variable)
        ):
            bound[name] = expr.value.id
    found = [
        (state, edge)
        for state in loop.states()
        for node in state.data_nodes()
        if not node.desc(sdfg).transient and isinstance(node.desc(sdfg), data.Array) and len(node.desc(sdfg).shape) == 1
        for edge in state.in_edges(node)
        if str(edge.data.subset) in bound and isinstance(edge.src, nodes.Tasklet)
    ]
    if len(found) != 1:
        return None
    state, write = found[0]
    target, key = write.data.data, bound[str(write.data.subset)]
    tasklet = write.src
    reads = [e for e in state.in_edges(tasklet) if e.data.data == target]
    body = tasklet.code.code if tasklet.code.language is dtypes.Language.Python else []
    if (
        len(reads) != 1
        or str(reads[0].data.subset) != str(write.data.subset)
        or write.data.wcr is not None
        or len(body) != 1
        or not isinstance(body[0], ast.Assign)
        or not isinstance(body[0].value, ast.BinOp)
        or ACCUMULATIONS.get(type(body[0].value.op)) != "a sum"
    ):
        return None
    accesses = [n for s in loop.states() for n in s.data_nodes() if n.data == target]
    if len(accesses) != 2 or any(n not in (write.dst, state.memlet_path(reads[0])[0].src) for n in accesses):
        return None
    kdesc = sdfg.arrays.get(key)
    if kdesc is None or kdesc.transient or len(kdesc.shape) != 1 or kdesc.dtype not in dtypes.INTEGER_TYPES:
        return None
    if key in loop_analysis.written_names(sdfg):
        return None
    return KeyedSum(state, tasklet, reads[0], write, target, key, low, last + 1)


def whole(fact: symbolic.DataFact, desc: data.Data) -> bool:
    """Whether ``fact``'s range is all of the one-dimensional ``desc``."""
    if fact.lo is None or fact.hi is None:
        return False
    zero = symbolic.pystr_to_symbolic(0)
    return symbolic.equal_valued(fact.lo, zero) and symbolic.equal_valued(fact.hi, desc.shape[0] - 1)


def declared_premise(sdfg: SDFG, key: str) -> str | None:
    """``"sorted"`` when ``key`` is declared nondecreasing over its whole extent, the color array's name when it is
    declared injective within each color class, else ``None``."""
    desc = sdfg.arrays[key]
    for fact in sdfg.data_assumptions(key):
        if fact.kind is symbolic.DataFactKind.COLOR_INJECTIVE and fact.segments not in loop_analysis.written_names(
            sdfg
        ):
            return fact.segments
    for fact in sdfg.data_assumptions(key):
        if fact.kind is symbolic.DataFactKind.NONDECREASING and whole(fact, desc):
            return "sorted"
    return None


def sorted_combine_sdfg(n, m, vtype: dtypes.typeclass, ktype: dtypes.typeclass) -> SDFG:
    """``y[key[r]] += sum(tmp[run])`` once per run of equal keys, the first iteration of the run summing it."""

    def combine(y: vtype[m], tmp: vtype[n], key: ktype[n]):
        for r in dace.map[0:n]:
            start = r == 0
            if r > 0:
                start = key[r - 1] != key[r]
            if start:
                k = key[r]
                acc = tmp[r]
                j = r + 1
                while j < n:
                    if key[j] != k:
                        break
                    acc = acc + tmp[j]
                    j = j + 1
                y[k] = y[k] + acc

    return dace.program(combine).to_sdfg(simplify=True)


def colored_combine_sdfg(n, m, vtype: dtypes.typeclass, ctype: dtypes.typeclass, ktype: dtypes.typeclass) -> SDFG:
    """``y[idx[i]] += tmp[i]``, the colors of ``color`` in order, the iterations of one color in parallel. Color ``c``
    runs over the span ``[lo[c], hi[c])`` of positions that hold it (one O(n) min/max pass), masked: the span moves
    with ``c``, so no loop interchange can move the color loop inside the map."""

    # shortcut: a color spread over all of 0..n is masked over all of it (O(colors * n)); renumber by color for O(n)
    def combine(y: vtype[m], tmp: vtype[n], color: ctype[n], idx: ktype[n]):
        colors = np.max(color) + 1
        lo = np.full(colors, n, dtype=np.int64)
        hi = np.zeros(colors, dtype=np.int64)
        for i in dace.map[0:n]:
            k = color[i]
            with dace.tasklet:
                low >> lo(1, lambda a, b: min(a, b))[k]
                high >> hi(1, lambda a, b: max(a, b))[k]
                low = i
                high = i + 1
        for c in range(colors):
            begin = lo[c]
            end = hi[c]
            for i in dace.map[begin:end]:
                if color[i] == c:
                    y[idx[i]] = y[idx[i]] + tmp[i]

    return dace.program(combine).to_sdfg(simplify=True)


def color_key_sdfg(n, m, ctype: dtypes.typeclass, ktype: dtypes.typeclass) -> SDFG:
    """``ckey[i] = max(color[i], 0) * m + idx[i]``, one value per (color, index) pair once ``low = min(color)`` is
    nonnegative (the clamp keeps a negative color, which fails the guard anyway, inside the tag array)."""

    def keys(ckey: dace.int64[n], low: dace.int64[1], color: ctype[n], idx: ktype[n]):
        low[0] = np.min(color)
        for i in dace.map[0:n]:
            ckey[i] = max(color[i], 0) * m + idx[i]

    return dace.program(keys).to_sdfg(simplify=True)


def nest(state: SDFGState, inner: SDFG, inputs: dict[str, str], outputs: dict[str, str]) -> None:
    """Call ``inner``, whose shapes are the caller's expressions, in ``state``; connectors bound to ``array[subset]``."""
    node = state.add_nested_sdfg(inner, dict.fromkeys(inputs), dict.fromkeys(outputs))
    for conn, bind in inputs.items():
        state.add_edge(state.add_read(bind.split("[")[0]), None, node, conn, Memlet(bind))
    for conn, bind in outputs.items():
        state.add_edge(node, conn, state.add_write(bind.split("[")[0]), None, Memlet(bind))


def split_deltas(loop: LoopRegion, match: KeyedSum) -> str:
    """Make ``loop`` store each iteration's addend into a new scratch array at ``i - low`` instead of adding it into
    the target; returns the scratch array's name."""
    sdfg, state = loop.sdfg, match.state
    vtype = sdfg.arrays[match.target].dtype
    tmp = sdfg.add_array(
        f"{match.target}_addends", [match.high - match.low], vtype, transient=True, find_new_name=True
    )[0]
    conn = match.read.dst_conn
    match.tasklet.code = dace.properties.CodeBlock(tutil.token_replace_dict(match.tasklet.code.as_string, {conn: "0"}))
    read_node, write_node = state.memlet_path(match.read)[0].src, match.write.dst
    state.remove_memlet_path(match.read)
    match.tasklet.remove_in_connector(conn)
    index = f"{loop.loop_variable} - ({symbolic.symstr(match.low)})"
    state.add_edge(match.tasklet, match.write.src_conn, state.add_write(tmp), None, Memlet(f"{tmp}[{index}]"))
    state.remove_edge(match.write)
    for node in (read_node, write_node):
        if node in state.nodes() and state.degree(node) == 0:
            state.remove_node(node)
    return tmp


def add_combine(loop: LoopRegion, match: KeyedSum, tmp: str, color: str | None, hint: str) -> None:
    """Add, right after ``loop``, the pass that adds the scratch array ``tmp`` into the target (sorted or colored),
    its parallel map labelled ``hint``."""
    sdfg = loop.sdfg
    region = loop.parent_graph
    after = region.add_state_after(loop, f"{match.target}_combine")
    vtype, ktype = sdfg.arrays[match.target].dtype, sdfg.arrays[match.key].dtype
    span = f"{symbolic.symstr(match.low)}:{symbolic.symstr(match.high)}"
    n, m = match.high - match.low, sdfg.arrays[match.target].shape[0]
    target = f"{match.target}[0:{symbolic.symstr(sdfg.arrays[match.target].shape[0])}]"
    inputs = {"y": target, "tmp": f"{tmp}[0:{symbolic.symstr(match.high - match.low)}]"}
    if color is None:
        inner = sorted_combine_sdfg(n, m, vtype, ktype)
        inputs["key"] = f"{match.key}[{span}]"
    else:
        inner = colored_combine_sdfg(n, m, vtype, sdfg.arrays[color].dtype, ktype)
        inputs.update(color=f"{color}[{span}]", idx=f"{match.key}[{span}]")
    for entry in [pair[0] for pair in inner.all_nodes_recursive() if isinstance(pair[0], nodes.MapEntry)]:
        entry.specialization_hint = hint
    nest(after, inner, inputs, {"y": target})


def min_host(loop: LoopRegion, hosts: list[LoopRegion]) -> LoopRegion:
    """The host of ``hosts`` closest to ``loop``."""
    block = loop
    while block not in hosts:
        block = block.parent_graph
    return block


def sorted_guard(loop: LoopRegion, match: KeyedSum) -> str:
    """The condition, computed once before the outermost loop that keeps ``key`` and the loop bounds, that ``key`` is
    nondecreasing over the loop's range: an O(n) parallel count of descents."""
    bounds = symbolic.free_symbol_names([match.low, match.high])
    host = pointer_check_host(loop, match.key, bounds)
    low, high = symbolic.symstr(match.low), symbolic.symstr(match.high - 1)
    return f"{nondecreasing_check(loop.sdfg, host, match.key, low, high)} == 0"


def coloring_guard(loop: LoopRegion, match: KeyedSum, color: str) -> str:
    """The condition, computed once before the outermost loop that keeps ``key``, ``color`` and the loop bounds, that
    the colors are nonnegative and no two iterations of one color share a key: the pairs keyed as
    ``color * m + key`` and checked by the O(n) tag-array :class:`ScatterConflictCheck`."""
    sdfg = loop.sdfg
    bounds = symbolic.free_symbol_names([match.low, match.high])
    host = min_host(loop, [pointer_check_host(loop, name, bounds) for name in (match.key, color)])
    region: ControlFlowRegion = host.parent_graph
    count = match.high - match.low
    ckey = sdfg.add_array(f"{match.key}_color_keys", [count], dtypes.int64, transient=True, find_new_name=True)[0]
    low = sdfg.add_array(f"{color}_min", [1], dtypes.int64, transient=True, find_new_name=True)[0]
    fill = region.add_state_before(host, f"{ckey}_fill", is_start_block=region.start_block is host)
    span = f"{symbolic.symstr(match.low)}:{symbolic.symstr(match.high)}"
    m = sdfg.arrays[match.target].shape[0]
    inner = color_key_sdfg(count, m, sdfg.arrays[color].dtype, sdfg.arrays[match.key].dtype)
    outputs = {"ckey": f"{ckey}[0:{symbolic.symstr(count)}]", "low": f"{low}[0]"}
    nest(fill, inner, {"color": f"{color}[{span}]", "idx": f"{match.key}[{span}]"}, outputs)
    check, trap, name, flag = build_guard_states(sdfg, ckey, emit_trap=False, region=region)
    splice_guard_before(region, host, check, trap, name, flag)
    least = sdfg.find_new_symbol(f"{color}_least")
    sdfg.add_symbol(least, dtypes.int64)
    for edge in region.edges_between(check, host):
        edge.data.assignments[least] = f"{low}[0]"
    return f"({flag} == 0) and ({least} >= 0)"


class KeyedScatterSchedule(ppl.Pass):
    """Schedule the accumulating scatters through declared sorted or colored keys without atomics (module doc)."""

    CATEGORY: str = "Optimization Preparation"

    def __init__(self, check: bool = True) -> None:
        super().__init__()
        self.check = check

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results) -> int | None:
        """Version (or, with ``check`` off, rewrite) every matching loop.

        :returns: The number of loops scheduled, or ``None`` if none.
        """
        done = 0
        for sd in sdfg.all_sdfgs_recursive():
            for loop in [r for r in sd.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]:
                # A loop inside one versioned above sits in the copy left behind
                match = keyed_sum(loop) if loop.loop_variable and attached(loop, sd) else None
                premise = None if match is None else declared_premise(sd, match.key)
                if match is None or premise is None:
                    continue
                color = None if premise == "sorted" else premise
                condition = "True"
                if self.check:
                    condition = sorted_guard(loop, match) if color is None else coloring_guard(loop, match, color)
                hint = (
                    SORTED_HINT.format(key=match.key, target=match.target)
                    if color is None
                    else COLORED_HINT.format(key=match.key, color=color, target=match.target)
                )

                def schedule(
                    par_loop: LoopRegion,
                    par_region: ControlFlowRegion,
                    owner: SDFG,
                    color: str | None = color,
                    hint: str = hint,
                ) -> None:
                    found = keyed_sum(par_loop)
                    if found is None:
                        raise ValueError(f"{par_loop.label}: the copy lost its keyed sum")
                    tmp = split_deltas(par_loop, found)
                    add_combine(par_loop, found, tmp, color, hint)

                specialize_loop_under_condition(loop, condition, schedule, sd, assume=not self.check, pin=False)
                done += 1
        return done or None


__all__ = ["KeyedScatterSchedule", "keyed_sum", "sorted_guard", "coloring_guard"]
