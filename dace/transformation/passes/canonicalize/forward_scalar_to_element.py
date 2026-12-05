# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A transient scalar that one state computes and then copies whole into one array element is that element.

``m = 0; map: m max= f(j); X[s] = m`` becomes ``X[s] = 0; map: X[s] max= f(j)``, and ``m = Reduce(A); X[s] = m``
becomes ``X[s] = Reduce(A)``: the reduction writes its destination, with no scalar between (ICON velocity's
per-block CFL maximum ``vcflmax(jb) = maxvcfl``).

``RedundantArray`` cannot fold the copy: the scalar has a second access node (its seed), and a ``Scalar`` is not an
``Array``. The rewrite keeps every value: only this state touches the scalar, every write of it reaches the copy,
and the state touches the target container only through the copy's destination, so nothing observes ``X[s]``
between the first write of the scalar and the copy.
"""

import copy
from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, data, subsets
from dace.libraries.standard.nodes.reduce import Reduce
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ConditionalBlock, LoopRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation.transformation import explicit_cf_compatible


def element_copy(
    sdfg: SDFG, state: SDFGState, scalar: list[nodes.AccessNode]
) -> tuple[MultiConnectorEdge[Memlet], nodes.AccessNode, subsets.Range] | None:
    """The one copy of the scalar into an element of another container, directly or out of its scope, the copy's
    destination, and that element; else None."""
    reads = [e for n in scalar for e in state.out_edges(n) if not e.data.is_empty()]
    if len(reads) != 1 or reads[0].data.wcr is not None:
        return None
    edge = reads[0]
    target = state.memlet_path(edge)[-1].dst
    if not isinstance(edge.dst, (nodes.AccessNode, nodes.ExitNode)) or not isinstance(target, nodes.AccessNode):
        return None
    desc = sdfg.arrays[target.data]
    if isinstance(desc, data.View) or target.data == edge.src.data:
        return None
    element = edge.data.get_dst_subset(edge, state)
    if element is None or element.num_elements() != 1 or desc.dtype != sdfg.arrays[edge.src.data].dtype:
        return None
    return edge, target, element


def forward(sdfg: SDFG, state: SDFGState, name: str) -> bool:
    """Make the element the scalar ``name`` is copied to hold its value from the first write on; whether it did."""
    scalar = [n for n in state.data_nodes() if n.data == name]
    found = element_copy(sdfg, state, scalar)
    if found is None:
        return False
    edge, target, element = found
    last = edge.src
    scope = state.scope_dict()
    if any(scope[n] is not scope[last] for n in scalar):
        return False
    # The scalar is a register. Only a body that kernel fission splits (a second map beside the reduction, VT's clip
    # beside its CFL maximum) would leave the copy a one-thread kernel; a lone reduction stays one kernel that reduces
    # in a register (SpMV's row sum ``s``, one thread block per row)
    if sum(isinstance(n, nodes.MapEntry) and scope[n] is None for n in state.nodes()) < 2:
        return False
    # A reduction staged in the scalar: a constant seed, WCR edges out of maps, or a Reduce. Another writer (a nested
    # SDFG's connector, CloudSC's zcorqsice) keeps its scalar descriptor inside, which an element would not match
    for node in scalar:
        for write in state.in_edges(node):
            seed = isinstance(write.src, nodes.Tasklet) and all(e.data.is_empty() for e in state.in_edges(write.src))
            folded = isinstance(write.src, nodes.MapExit) and write.data.wcr is not None
            if not (write.data.is_empty() or seed or folded or isinstance(write.src, Reduce)):
                return False
    # The target's only access is the copy's destination, which nothing but the copy writes
    if state.in_degree(target) != 1 or any(n.data == target.data and n is not target for n in state.data_nodes()):
        return False
    # Every write of the scalar happens before the copy reads it
    if any(n is not last and state.in_degree(n) > 0 and last not in state.bfs_nodes(n) for n in scalar):
        return False

    for node in scalar:
        for adjacent in state.all_edges(node):
            if adjacent.data.is_empty() or adjacent is edge:
                continue
            if adjacent.data.data != name:  # a copy from or to another container: its side of the scalar
                adjacent.data.other_subset = copy.deepcopy(element)
                continue
            for tree in state.memlet_tree(adjacent).root().traverse_children(include_self=True):
                if tree.edge.data.data == name:
                    tree.edge.data.data = target.data
                    tree.edge.data.subset = copy.deepcopy(element)
        node.data = target.data
    if edge.dst is target:
        state.remove_edge(edge)
        for out in state.out_edges(target):
            state.add_edge(last, out.src_conn, out.dst, out.dst_conn, out.data)
        state.remove_node(target)
    else:  # the element leaves the scope as itself
        edge.data = Memlet(data=target.data, subset=copy.deepcopy(element))
    sdfg.remove_data(name, validate=False)
    return True


class ForwardScalarToElement(ppl.Pass):
    """Forward a transient scalar a state copies into one element into that element (module docstring)."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.AccessNodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.AccessNodes

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        forwarded = 0
        for sd in sdfg.all_sdfgs_recursive():
            accessed: dict[str, list[SDFGState]] = {}
            for state in sd.states():
                for node in state.data_nodes():
                    states = accessed.setdefault(node.data, [])
                    if not states or states[-1] is not state:
                        states.append(state)
            symbols: OrderedSet[str] = OrderedSet()
            for edge in sd.all_interstate_edges(recursive=True):
                symbols |= edge.data.free_symbols
            for block in sd.all_control_flow_blocks(recursive=True):
                if isinstance(block, (ConditionalBlock, LoopRegion)):
                    symbols |= {m.data for m in block.get_meta_read_memlets()}
            for name, states in accessed.items():
                desc = sd.arrays[name]
                if not desc.transient or desc.total_size != 1 or isinstance(desc, data.View) or name in symbols:
                    continue
                if len(states) == 1 and forward(sd, states[0], name):
                    forwarded += 1
        return forwarded or None


explicit_cf_compatible(ForwardScalarToElement)
