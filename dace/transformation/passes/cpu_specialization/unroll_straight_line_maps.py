# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Unroll the small straight-line maps nested in a map: one copy of the body per iteration.

``for j: { for k in 0:3: d[k] = p[i, k] - p[j, k]; ...; for k in 0:3: acc[k] += f * d[k] }`` keeps two loops of three
trips inside the loop over ``j``. A ``simd`` clause cannot vectorize ``j`` across them (GCC: "loop nest containing two
or more consecutive inner loops"), and the per-element accumulators stay array elements no register holds. Unrolled,
every access of ``d`` and ``acc`` names a constant element, which
:func:`~dace.transformation.passes.vectorization.split_constant_indexed_buffers.split_constant_indexed_buffer` then
turns into scalars. Only a map whose every write lands in a transient of the enclosing iteration is unrolled
(:func:`~dace.transformation.passes.mark_simd_maps.is_straight_line_map`): code of that iteration, not a loop of its
own.
"""

import copy
from typing import Any

from dace import SDFG, Memlet, data, dtypes, properties
from dace.sdfg import nodes, propagation
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation

#: The most iterations a map is unrolled into.
MAX_TRIPS = 8


def unrollable(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether ``entry`` is a sequential straight-line map of at most :data:`MAX_TRIPS` iterations inside another map,
    with a body of tasklets and scope-local access nodes whose code does not name its parameters."""
    # Avoid import loop: interstate.loop_unroll -> passes -> canonicalize -> cpu_specialization
    from dace.transformation.passes.mark_simd_maps import is_straight_line_map
    from dace.transformation.passes.unroll_small_maps import constant_trips

    trips = constant_trips(entry)
    if trips is None or not 0 < trips <= MAX_TRIPS or len(entry.map.params) != 1:
        return False
    if entry.map.schedule != dtypes.ScheduleType.Sequential or state.entry_node(entry) is None:
        return False
    if not is_straight_line_map(state, entry):
        return False
    exit_node = state.exit_node(entry)
    param = entry.map.params[0]
    for node in state.scope_children()[entry]:
        if node is exit_node:
            continue
        if isinstance(node, nodes.Tasklet):
            if param in node.free_symbols:
                return False
        elif not isinstance(node, nodes.AccessNode) or not isinstance(state.sdfg.arrays[node.data], data.Scalar):
            return False
    # One edge per connector, and each output leaves through its own connector pair of an enclosing exit
    if any(len(list(state.in_edges_by_connector(exit_node, c))) != 1 for c in exit_node.in_connectors):
        return False
    for edge in state.out_edges(exit_node):
        if (
            isinstance(edge.dst, nodes.ExitNode)
            and len(list(state.in_edges_by_connector(edge.dst, edge.dst_conn))) != 1
        ):
            return False
    return True


def outer_in_edge(state: SDFGState, entry: nodes.MapEntry, conn: str):
    return next(e for e in state.in_edges(entry) if e.dst_conn == "IN_" + conn[4:])


def unroll(state: SDFGState, entry: nodes.MapEntry) -> None:
    """Replace ``entry``'s map by one copy of its body per iteration, wired to the scope around it."""
    sdfg = state.sdfg
    exit_node = state.exit_node(entry)
    param = entry.map.params[0]
    begin, end, step = entry.map.range[0]
    # Scopes before any edge moves: a half-rewired scope has none
    scope = state.scope_dict()
    parent_entry = scope[entry]
    parent_exit = state.exit_node(parent_entry)
    body = [n for n in state.scope_children()[entry] if n is not exit_node]
    inner = [e for e in state.edges() if e.src in body and e.dst in body]
    ins = state.out_edges(entry)
    outs = state.in_edges(exit_node)
    # What the map was ordered after and before
    before = [e.src for e in state.in_edges(entry) if e.data.is_empty()]
    after = [e.dst for e in state.out_edges(exit_node) if e.data.is_empty()]
    heads = [n for n in body if not any(e.src in body for e in state.in_edges(n))]
    tails = [n for n in body if not any(e.dst in body for e in state.out_edges(n))]
    # Each output that leaves through enclosing exits: the exits and the outer memlet at each hop, lifted now
    hops: dict[int, list] = {}
    for edge in outs:
        if edge.data.is_empty():
            continue
        (outer,) = [e for e in state.out_edges(exit_node) if e.src_conn == "OUT_" + edge.dst_conn[3:]]
        if isinstance(outer.dst, nodes.ExitNode):
            hops[id(edge)] = state.memlet_path(outer)[1:]
    for value in range(int(begin), int(end) + 1, int(step)):
        clone: dict[nodes.Node, nodes.Node] = {}
        for node in body:
            twin = copy.deepcopy(node)
            if isinstance(twin, nodes.AccessNode) and sdfg.arrays[node.data].transient:
                twin.data = sdfg.add_datadesc(node.data, copy.deepcopy(sdfg.arrays[node.data]), find_new_name=True)
            state.add_node(twin)
            clone[node] = twin

        def memlet(edge) -> Memlet:
            new = copy.deepcopy(edge.data)
            new.replace({param: str(value)})
            # The iterations ran one after another and land in the enclosing iteration's own transients
            new.wcr_nonatomic = new.wcr is not None
            return new

        for edge in inner:
            src, dst = clone[edge.src], clone[edge.dst]
            new = memlet(edge)
            for old, twin in ((edge.src, src), (edge.dst, dst)):
                if isinstance(old, nodes.AccessNode) and new.data == old.data:
                    new.data = twin.data
            state.add_edge(src, edge.src_conn, dst, edge.dst_conn, new)
        for edge in ins:
            if edge.data.is_empty():
                state.add_edge(parent_entry, None, clone[edge.dst], None, Memlet())
            else:
                outer = outer_in_edge(state, entry, edge.src_conn)
                state.add_edge(outer.src, outer.src_conn, clone[edge.dst], edge.dst_conn, memlet(edge))
        for edge in outs:
            if edge.data.is_empty():
                state.add_edge(clone[edge.src], None, parent_exit, None, Memlet())
            elif id(edge) in hops:
                # A connector pair of its own on each enclosing exit, so each copy's element stays apart
                current, src, src_conn = memlet(edge), clone[edge.src], edge.src_conn
                for hop, following in zip(hops[id(edge)][:-1], hops[id(edge)][1:]):
                    conn = hop.dst.next_connector(current.data)
                    hop.dst.add_in_connector("IN_" + conn)
                    hop.dst.add_out_connector("OUT_" + conn)
                    state.add_edge(src, src_conn, hop.dst, "IN_" + conn, current)
                    current = propagation.propagate_memlet(state, current, scope[hop.dst], False)
                    # Only the copy's own write is non-atomic; outer hops keep theirs, so loop kinds still see a reduction
                    current.wcr_nonatomic = following.data.wcr_nonatomic
                    src, src_conn = hop.dst, "OUT_" + conn
                last = hops[id(edge)][-1]
                state.add_edge(src, src_conn, last.dst, last.dst_conn, current)
            else:
                (outer,) = [e for e in state.out_edges(exit_node) if e.src_conn == "OUT_" + edge.dst_conn[3:]]
                state.add_edge(clone[edge.src], edge.src_conn, outer.dst, outer.dst_conn, memlet(edge))
        for node in before:
            for head in heads:
                state.add_edge(node, None, clone[head], None, Memlet())
        for node in after:
            for tail in tails:
                state.add_edge(clone[tail], None, node, None, Memlet())
    for path in hops.values():
        for hop in path:
            state.remove_edge(hop)
            if hop.src is not exit_node:
                hop.src.remove_out_connector(hop.src_conn)
            if isinstance(hop.dst, nodes.ExitNode):
                hop.dst.remove_in_connector(hop.dst_conn)
    for node in body:
        state.remove_node(node)
    state.remove_node(entry)
    state.remove_node(exit_node)


@properties.make_properties
@transformation.explicit_cf_compatible
class UnrollStraightLineMaps(ppl.Pass):
    """Unroll every map :func:`unrollable` accepts."""

    CATEGORY: str = "Optimization Preparation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Memlets | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Nodes | ppl.Modifies.Scopes))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        unrolled = 0
        for nsdfg in sdfg.all_sdfgs_recursive():
            for state in nsdfg.states():
                for entry in [n for n in state.nodes() if isinstance(n, nodes.MapEntry) and unrollable(state, n)]:
                    unroll(state, entry)
                    unrolled += 1
        return unrolled or None
