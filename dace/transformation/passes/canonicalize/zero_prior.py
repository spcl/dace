# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Fold beta onto covering zero stores; drop dead zeros."""

import ast
from dataclasses import dataclass

from dace import Memlet, dtypes, nodes, subsets, symbolic
from dace.libraries.standard.nodes.fill.node import FillLibraryNode
from dace.sdfg.state import ControlFlowBlock, SDFGState
from dace.sdfg.utils import data_in_edges


@dataclass(slots=True)
class ZeroStore:
    """A store of ``0`` into ``node``, the access node it lands in, over ``subset``; ``observed`` when anything but the sum reads the zeros."""

    state: SDFGState
    node: nodes.AccessNode
    writer: nodes.Node
    subset: subsets.Subset
    observed: bool = False

    def remove(self) -> None:
        """Delete the store, keeping the ordering it gave the access node's successors."""
        state, node = self.state, self.node
        (edge,) = data_in_edges(state, node)
        succs = [e.dst for e in state.out_edges(node)]
        if isinstance(self.writer, nodes.LibraryNode):
            before = [e.src for e in state.in_edges(self.writer)]
            state.remove_node(self.writer)
        else:
            path = state.memlet_path(edge)
            outer = state.entry_node(path[-1].src)
            scope = state.scope_subgraph(outer)
            if [n for n in scope.nodes() if not isinstance(n, (nodes.EntryNode, nodes.ExitNode))] == [self.writer]:
                before = [e.src for e in state.in_edges(outer)]
                state.remove_nodes_from(scope.nodes())
            else:
                before = [path[-1].src]
                for hop in path[1:]:
                    state.remove_edge(hop)
                    hop.src.remove_in_connector(hop.src_conn.replace("OUT_", "IN_", 1))
                    hop.src.remove_out_connector(hop.src_conn)
                state.remove_node(self.writer)
        before += [e.src for e in state.in_edges(node)]
        state.remove_node(node)
        for src in before:
            for dst in succs:
                if src in state.nodes() and not any(e.dst is dst for e in state.out_edges(src)):
                    state.add_nedge(src, dst, Memlet())


def zero_store(state: SDFGState, node: nodes.AccessNode) -> ZeroStore | None:
    """The store of ``0`` that is ``node``'s only write, if it is one (module docstring)."""
    writes = data_in_edges(state, node)
    if len(writes) != 1 or state.entry_node(node) is not None or writes[0].data.data != node.data:
        return None
    edge = writes[0]
    observed = any(not e.data.is_empty() for e in state.out_edges(node))
    if isinstance(edge.src, FillLibraryNode):
        if edge.src.value_edge(state) is not None or edge.src.value != 0 or isinstance(edge.src.value, bool):
            return None
        return ZeroStore(state, node, edge.src, edge.data.subset, observed)
    if not isinstance(edge.src, nodes.MapExit):
        return None
    tasklet = state.memlet_path(edge)[0].src
    if not isinstance(tasklet, nodes.Tasklet) or tasklet.code.language != dtypes.Language.Python:
        return None
    if state.out_degree(tasklet) != 1 or any(not e.data.is_empty() for e in state.in_edges(tasklet)):
        return None
    code = tasklet.code.code
    if len(code) != 1 or not isinstance(code[0], ast.Assign) or not isinstance(code[0].value, ast.Constant):
        return None
    value = code[0].value.value
    if isinstance(value, bool) or value != 0:
        return None
    return ZeroStore(state, node, tasklet, edge.data.subset, observed)


def zero_before_scope(state: SDFGState, out_node: nodes.AccessNode, entry: nodes.Node) -> ZeroStore | None:
    """The zeros ``out_node``'s array holds when the scope ``entry`` (or node) summing into ``out_node`` starts, stored in this state: ordered before ``entry``, every other access of the array before the zeros or after the sum."""
    name = out_node.data
    others = [n for n in state.data_nodes() if n.data == name and n is not out_node]
    for node in others:
        found = zero_store(state, node)
        if found is None:
            continue
        after = set(state.bfs_nodes(node))
        if entry not in after:
            continue
        downstream = set(state.bfs_nodes(out_node))
        if all(n is node or n in downstream or node in set(state.bfs_nodes(n)) for n in others):
            return found
    return None


def zero_before_block(block: ControlFlowBlock, name: str) -> ZeroStore | None:
    """The zeros array ``name`` holds when ``block`` starts, stored by an earlier state of ``block``'s region and not touched since (module docstring)."""
    region = block.parent_graph
    current = block
    while True:
        edges = region.in_edges(current)
        if len(edges) != 1 or not edges[0].data.is_unconditional() or name in edges[0].data.free_symbols:
            return None
        current = edges[0].src
        if not isinstance(current, SDFGState):
            return None
        accesses = [n for n in current.data_nodes() if n.data == name]
        if not accesses:
            continue
        last = [n for n in accesses if not any(m is not n and m in current.bfs_nodes(n) for m in accesses)]
        if len(last) != 1:
            return None
        found = zero_store(current, last[0])
        if found is None or current.entry_node(last[0]) is not None:
            return None
        return found


def fold_zero_store(
    zeros: ZeroStore | None, output: subsets.Subset, beta: object, facts: symbolic.Facts
) -> tuple[object, ZeroStore | None]:
    """Fold an accumulated beta onto covering zeros; return dead zeros when removal is also safe."""
    if zeros is None or not zeros.subset.covers_precise(output, facts):
        return beta, None
    dead = None if zeros.observed or not output.covers_precise(zeros.subset, facts) else zeros
    return 0, dead


def fold_zero_beta(
    block: ControlFlowBlock, array: str, output: subsets.Subset, beta: object
) -> tuple[object, ZeroStore | None]:
    """Fold an accumulated beta onto covering zeros; return dead zeros when removal is also safe."""
    zeros = zero_before_block(block, array) if symbolic.equal_valued(1, beta) else None
    return fold_zero_store(zeros, output, beta, block.sdfg.facts())
