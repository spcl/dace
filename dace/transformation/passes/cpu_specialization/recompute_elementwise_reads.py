# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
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

from dace import SDFG, properties, subsets, symbolic
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ControlFlowBlock, SDFGState, is_written
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import loop_analysis


def one_operation(tasklet: nodes.Tasklet) -> bool:
    """Whether the tasklet is ``out = a OP b`` over its connectors and constants."""
    body = tasklet.code.code if isinstance(tasklet.code.code, list) else []
    if len(body) != 1 or not isinstance(body[0], ast.Assign) or not isinstance(body[0].value, ast.BinOp):
        return False
    operands = (body[0].value.left, body[0].value.right)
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
    """The map writing ``X`` elementwise, its tasklet, and its inputs as ``connector -> memlet``."""

    def __init__(self, state: SDFGState, entry: nodes.MapEntry, tasklet: nodes.Tasklet, output: str) -> None:
        self.state, self.entry, self.tasklet, self.output = state, entry, tasklet, output
        self.inputs = {e.dst_conn: e.data for e in state.in_edges(tasklet)}
        self.params = list(entry.map.params)


def producer(state: SDFGState, entry: nodes.MapEntry) -> Producer | None:
    """The map ``entry`` as a one-operation elementwise producer of a whole transient, or ``None``."""
    inner = [n for n in state.scope_children()[entry] if not isinstance(n, nodes.MapExit)]
    if len(inner) != 1 or not isinstance(inner[0], nodes.Tasklet) or not one_operation(inner[0]):
        return None
    tasklet = inner[0]
    if any(e.src is not entry or e.data.is_empty() or e.data.wcr is not None for e in state.in_edges(tasklet)):
        return None
    (out,) = state.out_edges(tasklet) if state.out_degree(tasklet) == 1 else (None,)
    if out is None or out.data.wcr is not None or out.data.dynamic:
        return None
    desc = state.sdfg.arrays[out.data.data]
    indices = [str(i) for i in out.data.subset.min_element()]
    if not desc.transient or indices != list(entry.map.params) or out.data.subset.num_elements() != 1:
        return None
    if entry.map.range != subsets.Range.from_array(desc):
        return None
    return Producer(state, entry, tasklet, out.data.data)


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
                memlet.data if memlet.data not in body.arrays else body.find_new_name_avoiding_connectors(memlet.data)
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
    scope = [p.entry, p.tasklet, exit_node]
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
