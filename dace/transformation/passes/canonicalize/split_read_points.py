# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Compute a map-local row read at a few constant points as one temporary per point.

``for i in map: t[0, j] = 2 * a[i, j] for j in map[0:N]; out[i] = t[0, 0] + t[0, N - 1]`` fills the whole row of
the fusion temporary ``t`` for two elements. Each read point gets its own copy of the inner map, over that point
alone, writing its own temporary; trivial-map elimination and the map-local shrink then make each a scalar (owner
ruling 12-02: live constant elements of a fusion temporary are separate scalars).

The temporary ``t`` qualifies when, in one state and nowhere else:

* its one access node ``w`` sits in a map body and takes one write, from an inner map in that body with one
  parameter ``p`` running over the whole of one axis, whose one leaf write is ``t[..., p, ...]`` (other axes free
  of every parameter), not WCR or dynamic;
* the inner map's scope holds side-effect-free tasklets, maps and transients it alone names;
* every read out of ``w`` names one constant point of that axis (no symbol a scope in the body defines) and the
  leaf's other axes; there are two to four distinct points (one point is dead-row elimination's).

Reads are in bounds by the program's contract, so each point lies on the axis the inner map covers whole.
"""

import copy
from typing import Any

from dace import SDFG, data, properties, symbolic
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation

#: Most read points split; more would copy the inner map more often than it saves.
MAX_POINTS = 4


def defined_in(state: SDFGState, body: nodes.MapEntry) -> set[str]:
    """The symbols ``body`` and the scopes inside it define."""
    names = set(body.map.params)
    for node in state.scope_subgraph(body).nodes():
        if isinstance(node, nodes.MapEntry):
            names |= set(node.map.params)
            names |= {c for c in node.in_connectors if not c.startswith("IN_")}
    return names


def split_candidate(sdfg: SDFG, state: SDFGState, written: nodes.AccessNode) -> tuple | None:
    """``(inner entry, leaf edge, axis, points)`` when ``written`` qualifies (module docstring), else ``None``."""
    name = written.data
    desc = sdfg.arrays[name]
    if not desc.transient or type(desc) is not data.Array:
        return None
    scope = state.scope_dict()
    body = scope[written]
    if not isinstance(body, nodes.MapEntry):
        return None
    if any(n.data == name and n is not written for s in sdfg.states() for n in s.data_nodes()):
        return None
    in_edges = state.in_edges(written)
    if len(in_edges) != 1 or not isinstance(in_edges[0].src, nodes.MapExit):
        return None
    exit_node = in_edges[0].src
    entry = state.entry_node(exit_node)
    if scope[entry] is not body or len(entry.map.params) != 1 or state.out_degree(exit_node) != 1:
        return None
    leaves = state.in_edges(exit_node)
    if len(leaves) != 1 or leaves[0].data.data != name or leaves[0].data.wcr is not None or leaves[0].data.dynamic:
        return None
    param = entry.map.params[0]
    begin, end, step = entry.map.range[0]
    ranges = leaves[0].data.subset.ranges
    axes = [a for a, (b, e, s) in enumerate(ranges) if str(b) == param and str(e) == param]
    if len(axes) != 1:
        return None
    axis = axes[0]
    inner_names = defined_in(state, body)
    if any(
        symbolic.free_symbols_and_functions(b) & {param} or symbolic.free_symbols_and_functions(e) & {param}
        for a, (b, e, s) in enumerate(ranges)
        if a != axis
    ):
        return None
    if step != 1 or symbolic.equal(begin, 0, is_length=False) is not True:
        return None
    if symbolic.equal(end, desc.shape[axis] - 1, is_length=False) is not True:
        return None
    for node in state.scope_subgraph(entry).nodes():
        if isinstance(node, nodes.Tasklet):
            if node.has_side_effects(sdfg):
                return None
        elif isinstance(node, nodes.AccessNode):
            inner = sdfg.arrays[node.data]
            if not inner.transient or any(
                n.data == node.data and n is not node for s in sdfg.states() for n in s.data_nodes()
            ):
                return None
        elif not isinstance(node, (nodes.MapEntry, nodes.MapExit)):
            return None
    points: dict[str, Any] = {}
    for edge in state.out_edges(written):
        if edge.data.is_empty() or edge.data.other_subset is not None or edge.data.wcr is not None:
            return None
        read = edge.data.subset.ranges
        if len(read) != len(ranges):
            return None
        if any(str(r) != str(w) for a, (r, w) in enumerate(zip(read, ranges)) if a != axis):
            return None
        point, last = read[axis][0], read[axis][1]
        if point != last or {str(s) for s in symbolic.free_symbols_and_functions(point)} & inner_names:
            return None
        points[str(point)] = point
    if not 2 <= len(points) <= MAX_POINTS:
        return None
    return entry, leaves[0], axis, list(points.values())


def split_read_points(sdfg: SDFG, state: SDFGState, written: nodes.AccessNode, candidate: tuple) -> None:
    """Give each read point of ``written`` its own one-point copy of the inner map and its own temporary."""
    entry, leaf, axis, points = candidate
    name = written.data
    exit_node = state.exit_node(entry)
    scope_nodes = list(state.scope_subgraph(entry).nodes())
    inside = set(scope_nodes)
    readers = list(state.out_edges(written))
    internal = [e for e in state.edges() if e.src in inside and e.dst in inside]
    incoming = list(state.in_edges(entry))
    outgoing = list(state.out_edges(exit_node))
    for point in points:
        # The point's temporary, and fresh names for the scope's own transients
        target = sdfg.add_datadesc(f"{name}_at", copy.deepcopy(sdfg.arrays[name]), find_new_name=True)
        renamed = {name: target}
        for node in scope_nodes:
            if isinstance(node, nodes.AccessNode) and node.data not in renamed:
                renamed[node.data] = sdfg.add_datadesc(
                    node.data, copy.deepcopy(sdfg.arrays[node.data]), find_new_name=True
                )
        copies = {node: copy.deepcopy(node) for node in scope_nodes}
        new_entry, new_exit = copies[entry], copies[exit_node]
        new_entry.map.range = type(entry.map.range)([(point, point, 1)])
        new_exit.map = new_entry.map
        for node in copies.values():
            if isinstance(node, nodes.AccessNode):
                node.data = renamed[node.data]
            state.add_node(node)

        def moved(memlet: Memlet) -> Memlet:
            result = copy.deepcopy(memlet)
            if result.data in renamed:
                result.data = renamed[result.data]
            return result

        for edge in internal:
            state.add_edge(copies[edge.src], edge.src_conn, copies[edge.dst], edge.dst_conn, moved(edge.data))
        for edge in incoming:
            state.add_edge(edge.src, edge.src_conn, new_entry, edge.dst_conn, copy.deepcopy(edge.data))
        stored = state.add_access(target)
        subset = copy.deepcopy(leaf.data.subset)
        subset[axis] = (point, point, 1)
        state.add_edge(new_exit, outgoing[0].src_conn, stored, None, Memlet(data=target, subset=subset))
        for edge in outgoing:
            if edge.data.is_empty():
                state.add_edge(new_exit, None, edge.dst, edge.dst_conn, Memlet())
        for edge in readers:
            if str(edge.data.subset.ranges[axis][0]) == str(point):
                state.add_edge(stored, edge.src_conn, edge.dst, edge.dst_conn, moved(edge.data))
    state.remove_nodes_from([*scope_nodes, written])
    for removed in {name, *(n.data for n in scope_nodes if isinstance(n, nodes.AccessNode))}:
        if not any(n.data == removed for s in sdfg.states() for n in s.data_nodes()):
            sdfg.remove_data(removed, validate=False)


@properties.make_properties
@transformation.explicit_cf_compatible
class SplitReadPoints(ppl.Pass):
    """Split every map-local row read at a few constant points into one temporary per point (module docstring)."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Nodes | ppl.Modifies.Memlets))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        split = 0
        for nested in sdfg.all_sdfgs_recursive():
            for state in nested.states():
                for written in list(state.data_nodes()):
                    if written not in state.nodes():
                        continue
                    candidate = split_candidate(nested, state, written)
                    if candidate is not None:
                        split_read_points(nested, state, written, candidate)
                        split += 1
        return split or None
