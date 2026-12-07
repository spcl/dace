# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Sum a map's reduction into the element its staged scalar is added to.

``acc = 0; for j in map: acc += f(j); X[s] = X[s] + acc`` becomes ``for j in map: X[s] += f(j)`` (a ``+`` WCR on
``X[s]``). Inside an outer map over ``i`` (``s`` naming ``X[i]``) the outer body is then the inner map alone and
``MapCollapse`` makes one map over ``(i, j)`` with a reduction axis ``j``: QE's newdxx sums ``ig`` per ``ih``. CPU
specialization still runs the reduction in a register (the owner axis on the threads), GPU gives each block one
``i`` and splits ``j`` over its threads.

Only the in-place update is forwarded: the zero seed and ``X[s] + acc`` add the sum to the value ``X[s]`` holds, so
``X[s]`` needs no fill. The rewrite keeps every value: ``acc`` is a transient scalar only these nodes touch, the seed
is the identity of ``+``, and no node in the outer scope but the update touches ``X``, so nothing observes
``X[s]`` between the terms.
"""

import ast
import copy
from typing import Any

from dace import SDFG, dtypes, nodes
from dace.frontend.operations import detect_reduction_type
from dace.memlet import Memlet
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.canonicalize.loop_to_transpose import _is_copy_tasklet as is_copy_tasklet
from dace.transformation.transformation import explicit_cf_compatible


def tasklet_assignment(tasklet: nodes.Tasklet) -> ast.expr | None:
    """The value of a one-statement Python tasklet ``out = value``, else None."""
    if tasklet.code.language != dtypes.Language.Python or len(tasklet.code.code) != 1:
        return None
    stmt = tasklet.code.code[0]
    if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
        return None
    return stmt.value


def zero_seed(state: SDFGState, node: nodes.AccessNode) -> nodes.Tasklet | None:
    """The input-free tasklet writing 0 into ``node``, its only data producer, else None."""
    edges = [e for e in state.in_edges(node) if not e.data.is_empty()]
    if len(edges) != 1 or len(state.in_edges(node)) != 1 or not isinstance(edges[0].src, nodes.Tasklet):
        return None
    seed = edges[0].src
    if any(not e.data.is_empty() for e in state.in_edges(seed)) or state.out_degree(seed) != 1:
        return None
    value = tasklet_assignment(seed)
    try:
        return seed if value is not None and ast.literal_eval(value) == 0 else None
    except ValueError:
        return None


def adds_operands(tasklet: nodes.Tasklet) -> bool:
    """Whether ``tasklet`` is ``out = a + b`` over its two input connectors."""
    value = tasklet_assignment(tasklet)
    if not isinstance(value, ast.BinOp) or not isinstance(value.op, ast.Add):
        return False
    names = {o.id for o in (value.left, value.right) if isinstance(o, ast.Name)}
    return len(names) == 2 and names == set(tasklet.in_connectors) and len(tasklet.out_connectors) == 1


class ForwardMapSumToElement(ppl.Pass):
    """Forward a zero-seeded scalar a map sums into the element it is added to (module docstring)."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.Nodes

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        forwarded = 0
        for sd in sdfg.all_sdfgs_recursive():
            for state in sd.states():
                for node in [n for n in state.data_nodes() if n in state.nodes()]:
                    if node in state.nodes() and self.forward(sd, state, node):
                        forwarded += 1
        return forwarded or None

    def forward(self, sdfg: SDFG, state: SDFGState, summed: nodes.AccessNode) -> bool:
        """Forward the sum ``summed`` receives from a map into the element it is added to; whether it did."""
        name = summed.data
        desc = sdfg.arrays[name]
        if not desc.transient or desc.total_size != 1 or state.in_degree(summed) != 1 or state.out_degree(summed) != 1:
            return False
        reduction = state.in_edges(summed)[0]
        if (
            not isinstance(reduction.src, nodes.MapExit)
            or reduction.data.wcr is None
            or detect_reduction_type(reduction.data.wcr) != dtypes.ReductionType.Sum
        ):
            return False
        inner_exit: nodes.MapExit = reduction.src
        inner_entry = state.entry_node(inner_exit)
        scope = state.scope_dict()
        outer_entry = scope[summed]
        if outer_entry is None or scope[inner_entry] is not outer_entry:
            return False  # only an outer map gains: its body becomes the inner map, and the two collapse
        # The seed: one other access node of the scalar, ordering the map and feeding nothing else.
        seeded = [n for n in state.data_nodes() if n.data == name and n is not summed and scope[n] is outer_entry]
        if len(seeded) != 1 or any(not e.data.is_empty() for e in state.out_edges(seeded[0])):
            return False
        merge = self.zero_seed_update(state, summed, seeded[0]) or self.element_seed_writeback(state, summed, seeded[0])
        if merge is None:
            return False
        read, write, doomed = merge
        target = write.data.data
        if read.data.is_empty() or write.data.is_empty() or read.data.data != target or target == name:
            return False
        if read.data.subset != write.data.subset or write.data.subset.num_elements() != 1:
            return False
        if write.data.wcr is not None or read.data.wcr is not None:
            return False
        # The outer scope reads ``target`` only for the merge and writes it only by it.
        if read.src is not outer_entry:
            return False
        if not isinstance(write.dst, nodes.MapExit) or state.entry_node(write.dst) is not outer_entry:
            return False
        inside = state.scope_subgraph(outer_entry, include_entry=False, include_exit=False)
        others = [
            e
            for e in inside.edges()
            if e is not read and e is not write and not e.data.is_empty() and e.data.data == target
        ]
        if others or any(isinstance(n, nodes.AccessNode) and n.data == target for n in inside.nodes()):
            return False
        if any(n.data == name for s in sdfg.states() for n in s.data_nodes() if n not in (summed, seeded[0])):
            return False
        element = write.data.subset
        for tree in state.memlet_tree(reduction).root().traverse_children(include_self=True):
            edge = tree.edge
            if edge.data.data != name:
                continue
            # A copy from a scalar node keeps that node's element as its source subset
            source = (
                copy.deepcopy(edge.data.get_src_subset(edge, state)) if isinstance(edge.src, nodes.AccessNode) else None
            )
            edge.data = Memlet(data=target, subset=copy.deepcopy(element), wcr=edge.data.wcr, other_subset=source)
        new = state.add_edge(
            inner_exit,
            reduction.src_conn,
            write.dst,
            write.dst_conn,
            Memlet(data=target, subset=copy.deepcopy(element), wcr=reduction.data.wcr),
        )
        for tree in state.memlet_tree(new).root().traverse_children(include_self=True):
            tree.edge.data.wcr = reduction.data.wcr
        self.drop_read(state, read)
        for node in doomed:
            state.remove_node(node)
        if not any(n.data == name for s in sdfg.states() for n in s.data_nodes()):
            sdfg.remove_data(name, validate=False)
        return True

    @staticmethod
    def zero_seed_update(
        state: SDFGState, summed: nodes.AccessNode, seeded: nodes.AccessNode
    ) -> tuple[MultiConnectorEdge, MultiConnectorEdge, list[nodes.Node]] | None:
        """``acc = 0; map: acc += t; X[s] = X[s] + acc``: the update's read and write of ``X[s]`` and the nodes that
        go, else None."""
        update = state.out_edges(summed)[0].dst
        if not isinstance(update, nodes.Tasklet) or not adds_operands(update) or state.out_degree(update) != 1:
            return None
        seed = zero_seed(state, seeded)
        read = next((e for e in state.in_edges(update) if e.src is not summed), None)
        if seed is None or read is None:
            return None
        return read, state.out_edges(update)[0], [update, summed, seed, seeded]

    @staticmethod
    def element_seed_writeback(
        state: SDFGState, summed: nodes.AccessNode, seeded: nodes.AccessNode
    ) -> tuple[MultiConnectorEdge, MultiConnectorEdge, list[nodes.Node]] | None:
        """``acc = X[s]; map: acc += t; X[s] = acc`` (a privatized accumulator): the seed's read and the write-back
        of ``X[s]`` and the nodes that go, else None."""
        doomed: list[nodes.Node] = [summed, seeded]
        write = state.out_edges(summed)[0]
        if is_copy_tasklet(write.dst) and state.out_degree(write.dst) == 1:
            doomed.append(write.dst)
            write = state.out_edges(write.dst)[0]
        elif write.data.data == summed.data:
            return None
        if len(state.in_edges(seeded)) != 1:
            return None
        read = state.in_edges(seeded)[0]
        if is_copy_tasklet(read.src) and state.in_degree(read.src) == 1 and state.out_degree(read.src) == 1:
            doomed.append(read.src)
            read = state.in_edges(read.src)[0]
        elif read.data.data == seeded.data:
            return None
        return read, write, doomed

    @staticmethod
    def drop_read(state: SDFGState, read: MultiConnectorEdge) -> None:
        """Remove ``read`` and, when nothing else uses it, the path that brought the element to it."""
        state.remove_edge(read)
        src = read.src
        if isinstance(src, nodes.MapEntry) and read.src_conn is not None:
            if any(e.src_conn == read.src_conn for e in state.out_edges(src)):
                return
            in_conn = "IN_" + read.src_conn[len("OUT_") :]
            for e in list(state.in_edges_by_connector(src, in_conn)):
                state.remove_edge(e)
                # An empty memlet that only kept the node in its scope orders nothing once the node feeds nothing:
                # kept, it became isolated when a later pass nested the scope (qe_regterg's GPU block tiling)
                feeder = e.src
                if (
                    isinstance(feeder, nodes.AccessNode)
                    and state.out_degree(feeder) == 0
                    and all(edge.data.is_empty() for edge in state.in_edges(feeder))
                ):
                    state.remove_node(feeder)
            src.remove_out_connector(read.src_conn)
            src.remove_in_connector(in_conn)


explicit_cf_compatible(ForwardMapSumToElement)
