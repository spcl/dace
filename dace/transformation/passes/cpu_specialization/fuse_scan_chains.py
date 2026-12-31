# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compute the input of a ``Scan`` in the blocks the scan runs in, instead of in one array ahead of it.

Canonicalization lifts ``b[i] = b[i-1] + c[i]*d[i] + c[i]*e[i]`` into a map that writes the deltas to a transient
and a ``Scan`` over that transient. On the CPU the buffer costs a full write and a full read: the scan is memory
bound, so it runs at the speed of the extra traffic. This pass replaces the map, the buffer and the scan by::

    for base in 0 : n : threads * block                      # a tile: what the caches of the team hold
        map p in 0:threads:  totals[p] = sum(produced values of block p)
        for p in 0:threads:  starts[p] = carry; carry = carry + totals[p]
        map p in 0:threads:  for each strip of block p: map: strip buffer; Scan(strip buffer, from the running value)

Each thread computes its block of values twice, the second time while what they are computed from is still in its
cache. The strip buffer stays in the first-level cache. One thread runs the last line alone, over all positions.
An earlier form of this pass did the same in one C++ tasklet: 42 ms with the buffer, 27 ms fused (s323's scan, 32M
doubles, four x86 cores). That form opened one parallel region, this one opens two per tile.

The producer must be a top-level one-dimensional map of single-assignment Python tasklets (through scalar temporaries)
that writes one element of the buffer per iteration and reads single elements of arrays the scan does not write. The
buffer must have no reader but the scan and no writer but the map. The scan must be a unit-stride, single-chain ``+``,
``*``, ``min`` or ``max`` scan outside any parallel scope, and a ``min`` / ``max`` scan must carry a seed or an
identity. Anything else is left as it is.
"""

import copy
from typing import Any, NamedTuple

import sympy

from dace import SDFG, InterstateEdge, Memlet, SDFGState, data, dtypes, subsets, symbolic
from dace.libraries.standard.nodes.scan import (
    COMBINE_PY,
    INIT_CONNECTOR_NAME,
    INPUT_CONNECTOR_NAME,
    Scan,
    ScanOp,
)
from dace.libraries.standard.nodes.state_scan import declare_thread_count
from dace.libraries.standard.pure_components import chain, counted_loop, tasklet_state
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, StateSubgraphView
from dace.sdfg.tasklet_utils import tasklet_assignment
from dace.transformation import pass_pipeline as ppl
from dace.transformation.helpers import nest_state_subgraph
from dace.transformation.passes.canonicalize.libnode_parallelism import libnode_is_sequential

#: Bytes one thread's block reads from memory.
BLOCK_BYTES = 1 << 19
#: Values a thread computes ahead of scanning them.
STRIP = 512

#: The fold of each scan operation the pass takes.
FOLDS = {
    ScanOp.SUM: "lambda a, b: a + b",
    ScanOp.PRODUCT: "lambda a, b: a * b",
    ScanOp.MIN: "lambda a, b: min(a, b)",
    ScanOp.MAX: "lambda a, b: max(a, b)",
}
#: The seed of an unseeded scan. ``min`` and ``max`` have none without a type bound.
IDENTITY = {ScanOp.SUM: "0", ScanOp.PRODUCT: "1"}


class Form(NamedTuple):
    """A producer map, its buffer and the ``Scan`` over it, in one state."""

    entry: nodes.MapEntry
    write: MultiConnectorEdge
    buffer: nodes.AccessNode
    scan: Scan
    read: MultiConnectorEdge
    seed: MultiConnectorEdge | None
    out: MultiConnectorEdge

    @property
    def length(self) -> symbolic.SymbolicType:
        return self.read.data.subset.num_elements()

    @property
    def shift(self) -> symbolic.SymbolicType:
        """The iteration of the map that computes position 0 of the scan."""
        written = self.write.data.subset.ndrange()[0][0]
        param = symbolic.pystr_to_symbolic(self.entry.map.params[0])
        return self.read.data.subset.ndrange()[0][0] - (written - param)


def text(expr: Any) -> str:
    return symbolic.symstr(expr, cpp_mode=False)


def single_element(edge: MultiConnectorEdge) -> bool:
    memlet = edge.data
    return not memlet.dynamic and memlet.wcr is None and memlet.subset is not None and memlet.subset.num_elements() == 1


def recomputable(state: SDFGState, entry: nodes.MapEntry, sdfg: SDFG) -> bool:
    """Whether the body of ``entry`` is single-assignment Python tasklets over single elements and scalar temporaries."""
    body = state.scope_subgraph(entry, include_entry=False, include_exit=False)
    for node in body.nodes():
        if isinstance(node, nodes.Tasklet):
            if node.language is not dtypes.Language.Python or tasklet_assignment(node) is None or node.side_effects:
                return False
        elif not isinstance(node, nodes.AccessNode):
            return False
        elif (
            not sdfg.arrays[node.data].transient or sdfg.arrays[node.data].total_size != 1 or not state.in_degree(node)
        ):
            return False
    edges = [*state.scope_subgraph(entry).edges()]
    return all(edge.data.is_empty() or single_element(edge) for edge in edges)


def match(state: SDFGState, scan: Scan, sdfg: SDFG) -> Form | None:
    """The producer map, the buffer and the edges of ``scan``, or ``None`` where the pass does not apply."""
    if scan.op not in FOLDS or scan.chains != 1 or not symbolic.equal_valued(1, scan.stride):
        return None
    if scan.segments is not None and not symbolic.equal_valued(1, scan.segments):
        return None
    inputs = {e.dst_conn: e for e in state.in_edges(scan)}
    outputs = state.out_edges(scan)
    if INPUT_CONNECTOR_NAME not in inputs or len(outputs) != 1:
        return None
    read, out, seed = inputs[INPUT_CONNECTOR_NAME], outputs[0], inputs.get(INIT_CONNECTOR_NAME)
    if seed is None and scan.op not in IDENTITY and not (scan.exclusive and scan.identity is not None):
        return None
    buffer = read.src
    if not isinstance(buffer, nodes.AccessNode) or not isinstance(out.dst, nodes.AccessNode):
        return None
    desc = sdfg.arrays[buffer.data]
    if not desc.transient or len(desc.shape) != 1 or state.in_degree(buffer) != 1 or state.out_degree(buffer) != 1:
        return None
    if any(node.data == buffer.data and node is not buffer for s in sdfg.states() for node in s.data_nodes()):
        return None
    if not isinstance(sdfg.arrays[out.dst.data], data.Array) or len(out.data.subset) != 1:
        return None
    if read.data.subset.ndrange()[0][2] != 1 or out.data.subset.num_elements() != read.data.subset.num_elements():
        return None
    leave = state.in_edges(buffer)[0].src
    if not isinstance(leave, nodes.MapExit):
        return None
    entry = state.entry_node(leave)
    if len(entry.map.params) != 1 or state.entry_node(entry) is not None or entry.map.range[0][2] != 1:
        return None
    if state.out_degree(leave) != 1 or state.in_degree(leave) != 1 or not recomputable(state, entry, sdfg):
        return None
    write = state.in_edges(leave)[0]
    if not isinstance(write.src, nodes.Tasklet):
        return None
    form = Form(entry, write, buffer, scan, read, seed, out)
    # A clamped length stays a Scan, as in 1.2.1: two parallel regions per tile in place of one are not measured
    if symbolic.pystr_to_symbolic(form.length).atoms(sympy.Min, sympy.Max):
        return None
    # The map writes buffer[p + k] for a constant k
    if entry.map.params[0] in {str(symbol) for symbol in symbolic.free_symbols_and_functions(form.shift)}:
        return None
    # A value computed again in a block must not read what the block before it wrote
    if any(edge.data.data == out.data.data for edge in state.in_edges(entry)):
        return None
    return form


def run_positions(form: Form, first: str, count: str) -> None:
    """Make the map of ``form`` compute the ``count`` positions of the scan from ``first`` on."""
    begin = form.shift + symbolic.pystr_to_symbolic(first)
    form.entry.map.range = subsets.Range([(begin, begin + symbolic.pystr_to_symbolic(count) - 1, 1)])
    form.entry.map.schedule = dtypes.ScheduleType.Sequential


def only_form(state: SDFGState) -> Form:
    """The form in ``state``, which holds nothing else."""
    scan = next(node for node in state.nodes() if isinstance(node, Scan))
    form = match(state, scan, state.sdfg)
    assert form is not None, "nesting or copying a form leaves it one"
    return form


class Blocks:
    """Builds the blocks of a scan out of ``whole``, an SDFG that holds a :class:`Form` in one state."""

    def __init__(self, whole: SDFG):
        self.whole = whole
        self.state = whole.start_block
        self.form = only_form(self.state)
        self.dtype = whole.arrays[self.form.out.data.data].dtype
        self.op = self.form.scan.op
        self.first, self.last, self.thread = (
            whole.find_new_symbol(name) for name in ("block_first", "block_last", "block_thread")
        )
        self.threads = [symbolic.pystr_to_symbolic(symbolic.NUM_THREADS_SYMBOL)]
        self.carry, _ = whole.add_transient("carry", [1], self.dtype, find_new_name=True)
        self.totals, _ = whole.add_transient("block_totals", self.threads, self.dtype, find_new_name=True)
        self.starts, _ = whole.add_transient("block_starts", self.threads, self.dtype, find_new_name=True)
        self.reads = [edge.data.data for edge in self.state.in_edges(self.form.entry) if not edge.data.is_empty()]

    def combine(self, a: str, x: str) -> str:
        return COMBINE_PY[self.op].format(a=a, x=x)

    def empty_block(self, label: str) -> SDFG:
        """A copy of the form's SDFG over positions ``[first, last)``, the block of ``thread``."""
        block = copy.deepcopy(self.whole)
        block.name = label
        for name in (self.first, self.last, self.thread):
            block.add_symbol(name, dtypes.int64)
        for name in (self.carry, self.totals, self.starts):
            block.arrays[name].transient = False
        return block

    def fold(self) -> SDFG:
        """The fold of a block's values, into ``totals``. ``min`` and ``max`` start at the value before the tile, which
        leaves the result of the scan as it is and needs no bound of the type."""
        block = self.empty_block("scan_block_total")
        state = block.start_block
        form = only_form(state)
        run_positions(form, self.first, f"{self.last} - {self.first}")
        total = f"{self.totals}[{self.thread}]"
        written = state.add_access(self.totals)
        leave = state.exit_node(form.entry)
        state.remove_nodes_from([node for node in state.nodes() if node in (form.scan, form.out.dst, form.buffer)])
        if form.seed is not None and state.degree(form.seed.src) == 0:
            state.remove_node(form.seed.src)
        folded = Memlet(total, wcr=FOLDS[self.op])
        folded.wcr_nonatomic = True  # each thread folds into its own element
        form.write.data = copy.deepcopy(folded)
        state.add_edge(leave, f"OUT_{form.write.dst_conn[len('IN_') :]}", written, None, folded)
        if self.op in IDENTITY:
            start = tasklet_state(block, "start", f"scan_out = {IDENTITY[self.op]}", {}, {"scan_out": Memlet(total)})
        else:
            reads = {"scan_in": Memlet(f"{self.carry}[0]")}
            start = tasklet_state(block, "start", "scan_out = scan_in", reads, {"scan_out": Memlet(total)})
        block.add_node(start, is_start_block=True)
        block.add_edge(start, state, InterstateEdge())
        self.drop_unused(block)
        return block

    def scan(self) -> SDFG:
        """The scan of a block, strip by strip."""
        block = self.empty_block("scan_block")
        state = block.start_block
        form = only_form(state)
        strip, end = (block.find_new_symbol(name) for name in ("strip", "strip_end"))
        block.add_symbol(end, dtypes.int64)
        running, _ = block.add_scalar("running", self.dtype, transient=True, find_new_name=True)

        run_positions(form, strip, f"{end} - {strip}")
        out, dtype = form.out.data, block.arrays[form.buffer.data].dtype
        values, _ = block.add_transient(
            "strip_values", [STRIP], dtype, storage=dtypes.StorageType.Register, find_new_name=True
        )
        position = f"{form.entry.map.params[0]} - ({text(form.shift)}) - {strip}"
        for edge in state.memlet_path(form.write):
            edge.data = Memlet(f"{values}[{position if edge is form.write else f'0:{end} - {strip}'}]")
        form.buffer.data = values
        form.read.data = Memlet(f"{values}[0:{end} - {strip}]")
        begin = text(out.subset.ndrange()[0][0])
        form.out.data = Memlet(f"{out.data}[{begin} + {strip}:{begin} + {end}]")
        if form.seed is not None:
            state.remove_edge(form.seed)
            if state.degree(form.seed.src) == 0:
                state.remove_node(form.seed.src)
        form.scan.add_in_connector(INIT_CONNECTOR_NAME)
        state.add_edge(state.add_read(running), None, form.scan, INIT_CONNECTOR_NAME, Memlet(f"{running}[0]"))
        # One call of the runtime's vector scan: the lowering of a scan in a sequential scope is a scalar loop
        form.scan.schedule = dtypes.ScheduleType.Sequential
        form.scan.implementation = "CPU"
        form.scan.auto_select_implementation = False

        reads = {"scan_in": Memlet(f"{out.data}[{begin} + {end} - 1]")}
        after = "scan_in"
        if form.scan.exclusive:
            reads["scan_added"] = Memlet(f"{values}[{end} - {strip} - 1]")
            after = self.combine("scan_in", "scan_added")
        advance = tasklet_state(block, "advance", f"scan_out = {after}", reads, {"scan_out": Memlet(f"{running}[0]")})
        enter = tasklet_state(
            block,
            "enter",
            "scan_out = scan_in",
            {"scan_in": Memlet(f"{self.starts}[{self.thread}]")},
            {"scan_out": Memlet(f"{running}[0]")},
        )
        strips = counted_loop("strips", strip, self.first, self.last, str(STRIP))
        block.remove_node(state)
        bounds = SDFGState("strip_bounds", sdfg=block)
        chain(strips, [bounds, state, advance])
        strips.out_edges(bounds)[0].data.assignments[end] = f"min({strip} + {STRIP}, {self.last})"
        chain(block, [enter, strips])
        self.drop_unused(block)
        return block

    def drop_unused(self, block: SDFG) -> None:
        used = {node.data for state in block.states() for node in state.data_nodes()}
        for name in [name for name in block.arrays if name not in used]:
            block.remove_data(name, validate=False)
        block.reset_cfg_list()


def call_block(
    state: SDFGState,
    block: SDFG,
    bounds: dict[str, str],
    scope: tuple[nodes.MapEntry, nodes.MapExit] | None = None,
) -> None:
    """Call ``block`` over the positions ``bounds`` in ``state``, inside the map ``scope`` if there is one. Its
    arguments are the arrays of the same name."""
    reads, writes = block.read_and_write_sets()
    reads = sorted(name for name in reads if not block.arrays[name].transient)
    writes = sorted(name for name in writes if not block.arrays[name].transient)
    sdfg = state.sdfg
    mapping = {name: name for name in sorted(block.free_symbols) if name not in bounds} | bounds
    call = state.add_nested_sdfg(block, dict.fromkeys(reads), dict.fromkeys(writes), symbol_mapping=mapping)

    def argument(name: str) -> Memlet:
        whole = Memlet.from_array(name, sdfg.arrays[name])
        whole.dynamic = True
        return whole

    inward, outward = ([scope[0]], [scope[1]]) if scope is not None else ([], [])
    for name in reads:
        state.add_memlet_path(state.add_read(name), *inward, call, dst_conn=name, memlet=argument(name))
    if scope is not None and not reads:
        state.add_nedge(scope[0], call, Memlet())
    for name in writes:
        state.add_memlet_path(call, *outward, state.add_write(name), src_conn=name, memlet=argument(name))


def scan_in_blocks(whole: SDFG) -> None:
    """Rewrite ``whole``, which holds a :class:`Form` in one state, into the shape of the module docstring."""
    declare_thread_count(whole)
    blocks = Blocks(whole)
    form, carry, totals, starts = blocks.form, blocks.carry, blocks.totals, blocks.starts
    length = text(form.length)
    threads = symbolic.NUM_THREADS_SYMBOL
    size, base, turn = (whole.find_new_symbol(name) for name in ("block_size", "tile_first", "turn"))
    whole.add_symbol(size, dtypes.int64)
    fold, scan = blocks.fold(), blocks.scan()
    held = {"scan_out": Memlet(f"{carry}[0]")}
    if form.seed is not None:
        seed = tasklet_state(whole, "seed", "scan_out = scan_in", {"scan_in": form.seed.data}, held)
    else:
        first = form.scan.identity if form.scan.exclusive and form.scan.identity is not None else IDENTITY[blocks.op]
        seed = tasklet_state(whole, "seed", f"scan_out = {first}", {}, held)

    bytes_read = sum(whole.arrays[name].dtype.bytes for name in blocks.reads if whole.arrays[name].total_size != 1)
    block = max(1, BLOCK_BYTES // (bytes_read or blocks.dtype.bytes))
    whole.remove_node(blocks.state)
    whole.remove_data(form.buffer.data, validate=False)
    for name in [node.data for node in blocks.state.data_nodes()]:
        # A scalar temporary of the producer is a block's own
        if name in whole.arrays and whole.arrays[name].transient:
            whole.remove_data(name, validate=False)

    tiles = counted_loop("tiles", base, "0", length, f"{threads} * {size}")
    fold_state, scan_state = SDFGState("totals", sdfg=whole), SDFGState("blocks", sdfg=whole)
    param = "scan_thread"
    bounds = {
        blocks.first: f"min({base} + {param} * {size}, {length})",
        blocks.last: f"min({base} + ({param} + 1) * {size}, {length})",
        blocks.thread: param,
    }
    one_carry = Memlet(f"{carry}[0]")
    for state, body in ((fold_state, fold), (scan_state, scan)):
        entry, leave = state.add_map(state.label, {param: f"0:{threads}"}, schedule=dtypes.ScheduleType.CPU_Multicore)
        entry.map.schedule = entry.map.schedule.replace(schedule=dtypes.OMPScheduleType.Static)
        call_block(state, body, bounds, (entry, leave))
    turns = counted_loop("block_values", turn, "0", threads)
    step = tasklet_state(
        whole,
        "block_value",
        f"scan_start = scan_in\nscan_out = {blocks.combine('scan_in', 'scan_added')}",
        {"scan_in": one_carry, "scan_added": Memlet(f"{totals}[{turn}]")},
        {"scan_start": Memlet(f"{starts}[{turn}]"), "scan_out": one_carry},
    )
    turns.add_node(step, is_start_block=True)
    chain(tiles, [fold_state, turns, scan_state])

    team, alone = ControlFlowRegion("team", sdfg=whole), ControlFlowRegion("alone", sdfg=whole)
    team.add_node(tiles, is_start_block=True)
    single = SDFGState("block", sdfg=whole)
    first = {"scan_out": Memlet(f"{starts}[0]")}
    chain(alone, [tasklet_state(whole, "start", "scan_out = scan_in", {"scan_in": one_carry}, first), single])
    call_block(single, copy.deepcopy(scan), {blocks.first: "0", blocks.last: length, blocks.thread: "0"})
    choice = ConditionalBlock("team_or_alone")
    choice.add_branch(CodeBlock(f"{threads} > 1"), team)
    choice.add_branch(None, alone)
    chain(whole, [seed, choice])
    whole.out_edges(seed)[0].data.assignments[size] = f"min({block}, int_ceil({length}, {threads}))"
    whole.reset_cfg_list()


class FuseScanChains(ppl.Pass):
    """Compute the input of each ``Scan`` in the blocks the scan runs in (module docstring)."""

    CATEGORY: str = "CPU Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Nodes | ppl.Modifies.Edges))

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        fused = 0
        for scan, state in list(sdfg.all_nodes_recursive()):
            if not isinstance(scan, Scan) or not isinstance(state, SDFGState):
                continue
            if libnode_is_sequential(scan, state, state.sdfg) or state.entry_node(scan) is not None:
                continue
            form = match(state, scan, state.sdfg)
            if form is None:
                continue
            scope = state.scope_subgraph(form.entry).nodes()
            subgraph = StateSubgraphView(state, [*scope, form.buffer, scan])
            nest = nest_state_subgraph(state.sdfg, state, subgraph, name=f"{scan.label}_fused")
            scan_in_blocks(nest.sdfg)
            fused += 1
        return fused or None
