# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Recompute a one-operation elementwise producer where nested SDFGs read its output one element at a time.

``X[i, j] = A[i] + B[i, j]`` materializes ``X`` although every reader takes single elements inside a nested SDFG:
viterbi's ``scores = V[:, None] + log_trans``, which its argmax fold reads row by row, is 512 MiB written and read
again every step at ``K = 8192``. Each read ``X[a, b] -> d`` becomes the producer's tasklet on ``A[a], B[a, b]``
writing ``d``, the readers take ``A`` and ``B`` instead of ``X``, and the producer and ``X`` go away.

:class:`~dace.transformation.passes.cpu_specialization.recompute_oversized_intermediates.RecomputeIntermediates` does
this for consumer maps in the producer's state; this pass reaches readers in later states and inside nested SDFGs.

Legal when nothing between the producer and its last reader writes ``A`` or ``B``: each read then sees the inputs
the producer saw. Gated on one arithmetic operation, so recomputing never costs more than the load it replaces.
"""

import ast
import copy
from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, data, properties, subsets, symbolic
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ControlFlowBlock, LoopRegion, SDFGState, is_written
from dace.sdfg.tasklet_utils import tasklet_assignment
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.dead_stores import PINNED_BY as SINK_PINNED_BY


def one_operation(tasklet: nodes.Tasklet) -> bool:
    """Whether the tasklet is ``out = a OP b`` over its connectors and constants."""
    assign = tasklet_assignment(tasklet)
    if assign is None or not isinstance(assign.value, ast.BinOp):
        return False
    operands = (assign.value.left, assign.value.right)
    return all(isinstance(o, (ast.Name, ast.Constant)) for o in operands)


def at(subset: subsets.Range, position: dict[str, Any]) -> subsets.Range:
    """``subset`` with the producer's map parameters replaced by the indices of one read."""
    result = copy.deepcopy(subset)
    found = {s for r in result.ranges for b in r for s in symbolic.pystr_to_symbolic(b).free_symbols}
    # The subset's own symbol instances, not ones minted from the names: identity is per dtype
    result.replace({s: position[str(s)] for s in found if str(s) in position})
    return result


def writes(block: ControlFlowBlock) -> set[str]:
    if isinstance(block, SDFGState):
        return {n.data for n in block.data_nodes() if is_written(block, n)}
    return loop_analysis.written_names(block)


class Producer:
    """The map nest writing ``X`` elementwise, its tasklet, and its inputs as ``connector -> memlet``."""

    def __init__(self, state: SDFGState, entries: list[nodes.MapEntry], tasklet: nodes.Tasklet, output: str) -> None:
        self.state, self.entry, self.tasklet, self.output = state, entries[0], tasklet, output
        self.inputs = {e.dst_conn: e.data for e in state.in_edges(tasklet)}
        self.params = [param for entry in entries for param in entry.map.params]
        self.output_node: nodes.AccessNode | None = None


def map_nest(state: SDFGState, entry: nodes.MapEntry) -> tuple[list[nodes.MapEntry], nodes.Tasklet] | None:
    """The maps from ``entry`` inward and the one tasklet in the innermost, when each map holds nothing else."""
    children = state.scope_children()
    entries = [entry]
    while True:
        inner = [n for n in children[entries[-1]] if not isinstance(n, nodes.MapExit)]
        if len(inner) != 1:
            return None
        if isinstance(inner[0], nodes.Tasklet):
            return entries, inner[0]
        if not isinstance(inner[0], nodes.MapEntry):
            return None
        entries.append(inner[0])


def producer(state: SDFGState, entry: nodes.MapEntry) -> Producer | None:
    """The map nest of ``entry`` as a one-operation elementwise producer of a whole transient, or ``None``."""
    found = map_nest(state, entry)
    if found is None or not one_operation(found[1]):
        return None
    entries, tasklet = found
    if any(
        e.src is not entries[-1] or e.data.is_empty() or e.data.wcr is not None or e.data.dynamic
        for e in state.in_edges(tasklet)
    ):
        return None
    (out,) = state.out_edges(tasklet) if state.out_degree(tasklet) == 1 else (None,)
    if out is None or out.data.wcr is not None or out.data.dynamic:
        return None
    desc = state.sdfg.arrays[out.data.data]
    params = [param for e in entries for param in e.map.params]
    indices = [str(i) for i in out.data.subset.min_element()]
    if not desc.transient or indices != params or out.data.subset.num_elements() != 1:
        return None
    ranges = subsets.Range([r for e in entries for r in e.map.range])
    if ranges != subsets.Range.from_array(desc) or type(desc) is not data.Array:
        return None
    result = Producer(state, entries, tasklet, out.data.data)
    result.output_node = next(
        (
            edge.dst
            for edge in state.out_edges(state.exit_node(entry))
            if isinstance(edge.dst, nodes.AccessNode) and edge.dst.data == result.output
        ),
        None,
    )
    return result


def direct_producer(state: SDFGState, output: nodes.AccessNode) -> Producer | None:
    """An isolated whole-array map writer, before fusion gives its map other outputs."""
    if state.in_degree(output) != 1:
        return None
    write = state.in_edges(output)[0]
    if not isinstance(write.src, nodes.MapExit):
        return None
    entry = state.entry_node(write.src)
    if entry is None or state.entry_node(entry) is not None:
        return None
    result = producer(state, entry)
    if result is None or result.output_node is not output:
        return None
    exit_node = state.exit_node(entry)
    if any(e.data.is_empty() for e in (*state.in_edges(entry), *state.out_edges(exit_node))):
        return None
    return result


def reader_paths(sdfg: SDFG, name: str, writer: SDFGState) -> list[tuple[SDFGState, Any]] | None:
    """``(state, edge into a nested SDFG)`` for every read of ``name`` besides the producer's write, or ``None``."""
    found = []
    for state in sdfg.states():
        for node in state.data_nodes():
            if node.data != name:
                continue
            if state.in_degree(node) > 0:
                if state is not writer:
                    return None
                if state.out_degree(node) > 0:
                    return None
                continue
            for edge in state.out_edges(node):
                path = state.memlet_path(edge)
                if not isinstance(path[-1].dst, nodes.NestedSDFG):
                    return None
                if any(not isinstance(e.dst, (nodes.MapEntry, nodes.NestedSDFG)) for e in path):
                    return None
                found.append((state, path[-1]))
    return found


def element_reads(body: SDFG, connector: str) -> list[tuple[SDFGState, Any]] | None:
    """Every edge of ``body`` reading one element of ``connector`` into an access node, or ``None``."""
    found = []
    for state in body.states():
        for node in state.data_nodes():
            if node.data != connector:
                continue
            if state.in_degree(node) > 0:
                return None
            for edge in state.out_edges(node):
                subset = edge.data.get_src_subset(edge, state)
                if not isinstance(edge.dst, nodes.AccessNode) or subset is None or subset.num_elements() != 1:
                    return None
                if edge.data.wcr is not None:
                    return None
                found.append((state, edge))
    for edge in body.all_interstate_edges():
        if connector in edge.data.free_symbols:
            return None
    for region in body.all_control_flow_regions():
        for code in region.get_meta_codeblocks():
            if connector in {str(s) for s in code.get_free_symbols()}:
                return None
    if any(isinstance(n, nodes.NestedSDFG) for s in body.states() for n in s.nodes()):
        return None  # shortcut: one nesting level; recurse when a reader nests deeper
    return found


def top_block(state: SDFGState, region: Any) -> ControlFlowBlock | None:
    """The block of ``region`` that holds ``state``, or ``None``."""
    block: Any = state
    while block is not None and block.parent_graph is not region:
        block = block.parent_graph
    return block


def inputs_unchanged(p: Producer, readers: list[tuple[SDFGState, Any]]) -> bool:
    """Whether no block from the producer's state to its last reader writes an input of the producer."""
    region = p.state.parent_graph
    inputs = {m.data for m in p.inputs.values()} | {p.output}
    pending = {top_block(reader[0], region) for reader in readers}
    if None in pending:
        return False
    if p.state in pending or writes(p.state) & (inputs - {p.output}):
        return False
    block = p.state
    while pending:
        successors = region.successors(block)
        if len(successors) != 1:
            return False
        block = successors[0]
        if block is p.state:
            return False
        if writes(block) & inputs:
            return False
        pending.discard(block)
    return True


def direct_reader(p: Producer, state: SDFGState, edge: Any) -> tuple[SDFGState, Any, dict[str, Any]] | None:
    """One tasklet read in the last-only scan pinned after this producer."""
    if (
        edge.data.is_empty()
        or edge.data.wcr is not None
        or edge.data.dynamic
        or not isinstance(edge.dst, nodes.Tasklet)
    ):
        return None
    subset = edge.data.get_src_subset(edge, state)
    if subset is None:
        return None
    if len(subset) != len(p.params) or subset.num_elements() != 1:
        return None
    position = dict(zip(p.params, subset.min_element()))
    loop = top_block(state, p.state.parent_graph)
    if not isinstance(loop, LoopRegion) or loop.pinned_by != SINK_PINNED_BY:
        return None
    return state, edge, position


def direct_readers(p: Producer) -> list[tuple[SDFGState, Any, dict[str, Any]]] | None:
    """Every read of the output, all in one pinned scan, or ``None`` on any other use."""
    if p.output_node is None or p.state.in_degree(p.output_node) != 1 or p.state.out_degree(p.output_node) != 0:
        return None
    sdfg = p.state.sdfg
    readers = []
    loops: OrderedSet[LoopRegion] = OrderedSet()
    for state in sdfg.states():
        for node in state.data_nodes():
            if node.data != p.output or node is p.output_node:
                continue
            if state.in_degree(node) != 0:
                return None
            for edge in state.out_edges(node):
                reader = direct_reader(p, state, edge)
                if reader is None:
                    return None
                readers.append(reader)
                loops.add(top_block(state, p.state.parent_graph))
    for nested in sdfg.all_sdfgs_recursive():
        if nested is not sdfg and p.output in nested.arrays:
            return None
    for edge in sdfg.all_interstate_edges():
        if any(m.data == p.output for m in edge.data.get_read_memlets(sdfg.arrays)):
            return None
    if not readers or len(loops) != 1:
        return None
    return readers


def direct_inputs_unchanged(p: Producer, readers: list[tuple[SDFGState, Any, dict[str, Any]]]) -> bool:
    """The scan immediately follows the producer state, and no recomputed input changes in either."""
    loop = top_block(readers[0][0], p.state.parent_graph)
    region = p.state.parent_graph
    if not isinstance(loop, LoopRegion) or loop.parent_graph is not region:
        return False
    successors, predecessors = list(region.successors(p.state)), list(region.predecessors(loop))
    if successors != [loop] or predecessors != [p.state]:
        return False
    edge = region.out_edges(p.state)[0]
    if not edge.data.is_unconditional() or edge.data.assignments:
        return False
    inputs = OrderedSet(m.data for m in p.inputs.values())
    if p.output in inputs or any(type(p.state.sdfg.arrays[name]) is not data.Array for name in inputs):
        return False
    if loop_analysis.written_names(loop) & inputs:
        return False
    upstream = sdutil.find_upstream_nodes(p.entry, p.state)
    for node in p.state.data_nodes():
        if node.data in inputs and is_written(p.state, node) and node not in upstream:
            return False
    for state in p.state.sdfg.states():
        for node in state.data_nodes():
            if isinstance(node.desc(state.sdfg), data.View):
                viewed = sdutil.get_view_node(state, node)
                if viewed is not None and viewed.data in inputs:
                    return False
    return True


def recompute_direct_read(p: Producer, state: SDFGState, reads: list[tuple[Any, dict[str, Any]]]) -> None:
    """Share one producer clone among identical operands of one consumer tasklet."""
    tasklet = state.add_tasklet(
        p.tasklet.label,
        dict(p.tasklet.in_connectors),
        dict(p.tasklet.out_connectors),
        copy.deepcopy(p.tasklet.code),
    )
    position = reads[0][1]
    for connector, memlet in p.inputs.items():
        name = memlet.data
        state.add_edge(
            state.add_read(name), None, tasklet, connector, Memlet(data=name, subset=at(memlet.subset, position))
        )
    name = state.sdfg.add_scalar(
        f"recomputed_{p.output}", state.sdfg.arrays[p.output].dtype, transient=True, find_new_name=True
    )[0]
    value = state.add_access(name)
    state.add_edge(tasklet, next(iter(tasklet.out_connectors)), value, None, Memlet(data=name, subset="0"))
    for read, position in reads:
        state.add_edge(value, None, read.dst, read.dst_conn, Memlet(data=name, subset="0"))
        state.remove_edge(read)


def recompute_direct(p: Producer, readers: list[tuple[SDFGState, Any, dict[str, Any]]]) -> None:
    """Recompute an isolated producer at each read and delete its map and output."""
    groups: dict[tuple[SDFGState, nodes.Tasklet, tuple[str, ...]], list[tuple[Any, dict[str, Any]]]] = {}
    for state, edge, position in readers:
        key = (state, edge.dst, tuple(symbolic.symstr(position[param]) for param in p.params))
        groups.setdefault(key, []).append((edge, position))
    scope = list(p.state.scope_subgraph(p.entry, include_entry=True, include_exit=True).nodes())
    for key, reads in groups.items():
        recompute_direct_read(p, key[0], reads)
    sdfg = p.state.sdfg
    for state in sdfg.states():
        for edge in list(state.edges()):
            if edge.data.data == p.output:
                state.remove_edge(edge)
        for node in list(state.data_nodes()):
            if node.data == p.output and state.degree(node) == 0:
                state.remove_node(node)
    sources = [edge.src for edge in p.state.in_edges(p.entry)]
    p.state.remove_nodes_from(scope)
    for node in sources:
        if node in p.state.nodes() and p.state.degree(node) == 0:
            p.state.remove_node(node)
    sdfg.remove_data(p.output, validate=False)


def recompute(p: Producer, readers: list[tuple[SDFGState, Any]], reads: list[list]) -> None:
    """Rewrite every read of ``p.output`` to the producer's tasklet and remove the producer (module docstring)."""
    sdfg = p.state.sdfg
    for (state, edge), inner_reads in zip(readers, reads):
        nsdfg: nodes.NestedSDFG = edge.dst
        body = nsdfg.sdfg
        # The producer's inputs, under their outer names when free inside
        names: dict[str, str] = {}
        for memlet in p.inputs.values():
            if memlet.data in names:
                continue
            outer_desc = sdfg.arrays[memlet.data]
            inner = (
                memlet.data
                if memlet.data not in body.arrays
                else sdutil.find_new_name_avoiding_connectors(body, memlet.data)
            )
            desc = copy.deepcopy(outer_desc)
            desc.transient = False
            body.add_datadesc(inner, desc)
            nsdfg.add_in_connector(inner)
            path = state.memlet_path(edge)
            state.add_memlet_path(
                state.add_read(memlet.data),
                *[e.dst for e in path[:-1]],
                nsdfg,
                memlet=Memlet.from_array(memlet.data, outer_desc),
                dst_conn=inner,
            )
            names[memlet.data] = inner
        for inner_state, read in inner_reads:
            position = dict(zip(p.params, read.data.get_src_subset(read, inner_state).min_element()))
            tasklet = inner_state.add_tasklet(
                p.tasklet.label,
                dict(p.tasklet.in_connectors),
                dict(p.tasklet.out_connectors),
                copy.deepcopy(p.tasklet.code),
            )
            for conn, memlet in p.inputs.items():
                subset = at(memlet.subset, position)
                inner_state.add_edge(
                    inner_state.add_read(names[memlet.data]),
                    None,
                    tasklet,
                    conn,
                    Memlet(data=names[memlet.data], subset=subset),
                )
            target = read.dst
            out_conn = next(iter(p.tasklet.out_connectors))
            inner_state.add_edge(
                tasklet,
                out_conn,
                target,
                read.dst_conn,
                Memlet(data=target.data, subset=copy.deepcopy(read.data.get_dst_subset(read, inner_state))),
            )
            source = read.src
            inner_state.remove_edge(read)
            if inner_state.degree(source) == 0:
                inner_state.remove_node(source)
        connector = edge.dst_conn
        sdutil.remove_edge_and_dangling_path(state, edge)
        nsdfg.remove_in_connector(connector)
        body.remove_data(connector, validate=False)
    # The producer and its output
    state = p.state
    exit_node = state.exit_node(p.entry)
    scope = list(state.scope_subgraph(p.entry, include_entry=True, include_exit=True).nodes())
    outside = [e.src for e in state.in_edges(p.entry)] + [e.dst for e in state.out_edges(exit_node)]
    state.remove_nodes_from(scope)
    for node in outside:
        if node in state.nodes() and state.degree(node) == 0:
            state.remove_node(node)
    sdfg.remove_data(p.output, validate=False)


@properties.make_properties
class RecomputeElementwiseReads(ppl.Pass):
    """Recompute one-operation elementwise producers at their element reads in nested SDFGs (module docstring)."""

    CATEGORY: str = "CPU Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> set:
        return set()

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Recompute every such producer; returns how many, or ``None``."""
        applied = 0
        while self.apply_one(sdfg):
            applied += 1
        return applied or None

    @staticmethod
    def apply_one(sdfg: SDFG) -> bool:
        for sd in sdfg.all_sdfgs_recursive():
            for state in sd.states():
                for node in state.nodes():
                    if isinstance(node, nodes.AccessNode):
                        p = direct_producer(state, node)
                        if p is None:
                            continue
                        readers = direct_readers(p)
                        if readers and direct_inputs_unchanged(p, readers):
                            recompute_direct(p, readers)
                            return True
                        continue
                    if not isinstance(node, nodes.MapEntry) or state.entry_node(node) is not None:
                        continue
                    p = producer(state, node)
                    if p is None:
                        continue
                    readers = reader_paths(sd, p.output, state)
                    if not readers:
                        continue
                    reads = [element_reads(reader[1].dst.sdfg, reader[1].dst_conn) for reader in readers]
                    if any(r is None for r in reads) or not inputs_unchanged(p, readers):
                        continue
                    recompute(p, readers, reads)
                    return True
        return False
