# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Splits a kernel that holds a map beside other work into one kernel per part."""

from ordered_set import OrderedSet

from dace import Memlet, data, symbolic
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge, SubgraphView
from dace.sdfg.state import LoopRegion, SDFGState, SymbolResolver
from dace.symbolic_facts import is_small_extent
from dace.transformation.dataflow import MapCollapse, MapFission
from dace.transformation.helpers import nest_state_subgraph
from dace.transformation.interstate.sdfg_nesting import InlineSDFG
from dace.transformation.passes.canonicalize.guards import move_guards_into_maps


def fission_kernels_over_maps(kernels: list[tuple[SDFGState, nodes.MapEntry]]) -> bool:
    """Split a kernel whose body has a map beside other work into one kernel per part, each collapsed with its map.

    Separates per-thread sequential maps (and per-level guards/counts) so each map becomes a kernel over its
    own axes; the non-offloaded CPU form stays one parallel region. Returns whether any kernel was split.
    """
    changed = False
    for state, entry in kernels:
        children = state.scope_children()[entry]
        inner = [node for node in children if isinstance(node, nodes.MapEntry)]
        body = nested_body_with_maps(children)
        if body is not None:
            # A nested whole body splits per ordered block; fission widens values handed to later blocks.
            if not MapFission.can_be_applied_to(state.sdfg, map_entry=entry, nested_sdfg=body, expr_index=1):
                continue
        else:
            # A map beside other work splits too; access nodes between parts mark kernel boundaries
            # widened by fission along the kernel's axes.
            parts = [node for node in children if not isinstance(node, (nodes.MapExit, nodes.AccessNode))]
            if not inner or len(parts) < 2:
                continue
            # Handing data between parts pays a launch each, so require two wide maps walked sequentially, or one
            # that fills an array a later part reads: that array is in memory either way, and the split only moves
            # its axis onto the threads. A wide reduction feeding scalar work stays one block per row.
            linked = any(isinstance(node, nodes.AccessNode) for node in children) or any(
                edge.data.wcr is not None for edge in state.in_edges(state.exit_node(entry))
            )
            lone = linked and wide_maps(state, entry, inner) < 2
            producers = array_producers(state, entry, inner) if lone else []
            if lone and not producers:
                continue
            # A nested part walking a wide map cannot collapse and stays one kernel; later tiling may
            # parallelize its rows.
            nested_maps = [
                node
                for child in children
                if isinstance(child, nodes.NestedSDFG)
                for node, parent in child.sdfg.all_nodes_recursive()
                if isinstance(node, nodes.MapEntry)
            ]
            if linked and wide_maps(state, entry, nested_maps) > 0:
                continue
            # A transient between parts also named inside a part's inner map cannot split: MapFission widens
            # that inner memlet once per scope, so the parts stay one kernel.
            between = OrderedSet(
                node.data
                for node in children
                if isinstance(node, nodes.AccessNode)
                and any(edge.dst is not state.exit_node(entry) for edge in state.out_edges(node))
            )
            if any(
                isinstance(node, nodes.AccessNode) and node.data in between
                for map_entry in inner
                for node in state.scope_subgraph(map_entry, include_entry=False, include_exit=False).nodes()
            ):
                continue
            # A transient sized by kernel parameters has no widened form over the kernel axes; parts stay
            # one kernel.
            params = OrderedSet(entry.map.params)
            if any(
                isinstance(node, nodes.AccessNode)
                and params & OrderedSet(str(free) for free in state.sdfg.arrays[node.data].free_symbols)
                for node in children
            ):
                continue
            # An empty ordering tasklet is not a part (fission would launch it); restore it if fission declines.
            bypassed = bypass_ordering_tasklets(state, children)
            if not MapFission.can_be_applied_to(state.sdfg, map_entry=entry):
                restore_ordering_tasklets(state, bypassed)
                continue
            readers = readers_to_nest(state, entry, producers) if producers else []
            if readers and not shares_outside(state, entry, readers):
                nest_state_subgraph(state.sdfg, state, SubgraphView(state, readers))
        parent = state.entry_node(entry)
        siblings = OrderedSet(state.scope_children()[parent])
        if body is not None:
            MapFission.apply_to(state.sdfg, map_entry=entry, nested_sdfg=body, expr_index=1, annotate=False)
        else:
            MapFission.apply_to(state.sdfg, map_entry=entry, annotate=False)
        # MapFission propagated this state, the only one it changed: inlining below composes those memlets
        changed = True
        # A part holding one map and nothing else becomes one kernel over both; nested body parts sit inside it.
        places = [(state, parent)] if body is None else [(part_state, None) for part_state in body.sdfg.states()]
        for part_state, scope in places:
            for part in list(part_state.scope_children()[scope]):
                if not isinstance(part, nodes.MapEntry) or part in siblings:
                    continue
                inline_part_body(part_state, part)
                held = [node for node in part_state.scope_children()[part] if isinstance(node, nodes.MapEntry)]
                if len(held) == 1 and MapCollapse.can_be_applied_to(
                    part_state.sdfg, outer_map_entry=part, inner_map_entry=held[0]
                ):
                    MapCollapse.apply_to(part_state.sdfg, outer_map_entry=part, inner_map_entry=held[0])
    return changed


def nested_body_with_maps(children: list[nodes.Node]) -> nodes.NestedSDFG | None:
    """The nested SDFG that is a kernel's whole body when >=2 top-level blocks hold maps and no transient
    links them (fission would widen a kernel-local buffer to a global one)."""
    inside = [node for node in children if not isinstance(node, nodes.MapExit)]
    if len(inside) != 1 or not isinstance(inside[0], nodes.NestedSDFG):
        return None
    body = inside[0]
    holding = [
        block
        for block in body.sdfg.nodes()
        if any(isinstance(node, nodes.MapEntry) for node, parent in block.all_nodes_recursive())
    ]
    # One state with a map beside other work splits only when no part reads what a map part writes.
    if len(holding) == 1 and len(body.sdfg.nodes()) == 1 and isinstance(holding[0], SDFGState):
        state = holding[0]
        top = state.scope_children()[None]
        parts = [node for node in top if not isinstance(node, (nodes.AccessNode, nodes.MapExit))]
        outputs = [edge.dst for node in top if isinstance(node, nodes.MapExit) for edge in state.out_edges(node)]
        if len(parts) < 2 or any(state.out_degree(node) > 0 for node in outputs):
            return None
        return body
    if len(holding) < 2:
        return None
    seen: set[str] = set()
    for block in body.sdfg.nodes():
        names = {
            node.data
            for node, parent in block.all_nodes_recursive()
            if isinstance(node, nodes.AccessNode) and parent.sdfg is body.sdfg and body.sdfg.arrays[node.data].transient
        }
        if names & seen:
            return None
        seen |= names
    return body


def wide_maps(state: SDFGState, entry: nodes.MapEntry, inner: list[nodes.MapEntry]) -> int:
    """How many of the maps ``inner`` in the kernel ``entry`` span more than a small extent. A map whose range
    reads data (a CSR row ``A_row[i]:A_row[i + 1]``) is irregular work a thread block shares, not a wide map."""
    facts = SymbolResolver().facts_at(state, entry)
    return sum(
        not any(not conn.startswith("IN_") for conn in node.in_connectors)
        and not all(is_small_extent(symbolic.pystr_to_symbolic(size), facts) for size in node.map.range.size())
        for node in inner
    )


def array_producers(state: SDFGState, entry: nodes.MapEntry, inner: list[nodes.MapEntry]) -> list[nodes.MapEntry]:
    """The wide maps of ``inner`` that write, without reducing, an array the rest of the kernel reads; none if a
    part walks such an array in a loop. Fission widens the array with the kernel axes leading, so one thread would
    walk it with their extent as its stride."""
    found: list[nodes.MapEntry] = []
    for part in inner:
        if not wide_maps(state, entry, [part]):
            continue
        for edge in state.out_edges(state.exit_node(part)):
            filled = edge.dst
            if edge.data.wcr is not None or not isinstance(filled, nodes.AccessNode):
                continue
            if not isinstance(state.sdfg.arrays[filled.data], data.Array):
                continue
            readers = [read.dst for read in state.out_edges(filled) if read.dst is not state.exit_node(entry)]
            if any(
                isinstance(region, LoopRegion)
                for reader in readers
                if isinstance(reader, nodes.NestedSDFG)
                for region in reader.sdfg.all_control_flow_regions(recursive=True)
            ):
                return []
            if readers:
                found.append(part)
    return list(dict.fromkeys(found))


def readers_to_nest(state: SDFGState, entry: nodes.MapEntry, producers: list[nodes.MapEntry]) -> list[nodes.Node]:
    """What kernel ``entry`` does beside ``producers`` and what feeds them, to nest so that fission keeps it one
    part; nothing if it is one part already."""
    before = set()
    for part in producers:
        before |= set(state.scope_subgraph(part).nodes())
    pending = list(producers)
    while pending:
        for edge in state.in_edges(pending.pop()):
            if edge.src is not entry and edge.src not in before:
                before.add(edge.src)
                pending.append(edge.src)
    exit_ = state.exit_node(entry)
    # What the producers fill and what leaves the kernel stays between the parts, outside the nest
    rest = [
        node
        for node in state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes()
        if node not in before
        and not (
            isinstance(node, nodes.AccessNode)
            and (
                any(edge.src in before for edge in state.in_edges(node))
                or all(edge.dst is exit_ for edge in state.out_edges(node))
            )
        )
    ]
    return rest if sum(not isinstance(node, nodes.AccessNode) for node in rest) > 1 else []


def shares_outside(state: SDFGState, entry: nodes.MapEntry, readers: list[nodes.Node]) -> bool:
    """Whether fission would widen an array for the parts of the kernel ``entry`` that something outside of the
    kernel accesses too, once ``readers`` are nested. Fission keeps an array between the parts as it is while every
    access names its own iteration's part, but a nested SDFG takes the whole array. An array whose access nodes in
    the kernel all move into the nest is not between the parts: it leaves through the kernel's exit unwidened."""
    inside = set(state.scope_subgraph(entry).nodes())
    ends = OrderedSet(end for node in readers for edge in state.all_edges(node) for end in (edge.src, edge.dst))
    taken = {node.data for node in ends if isinstance(node, nodes.AccessNode)}
    between = {node.data for node in inside - set(readers) if isinstance(node, nodes.AccessNode)}
    return any(
        node.data in taken & between and node not in inside
        for other in state.sdfg.states()
        for node in other.data_nodes()
    )


def bypass_ordering_tasklets(
    state: SDFGState, children: list[nodes.Node]
) -> list[tuple[nodes.Tasklet, list[MultiConnectorEdge[Memlet]], list[MultiConnectorEdge[Memlet]]]]:
    """Replace empty ordering tasklets among ``children`` by predecessor-to-successor ordering edges; return
    per replaced tasklet its old edges and the edges added in its place."""
    relays = [
        node
        for node in children
        if isinstance(node, nodes.Tasklet)
        and not node.in_connectors
        and not node.out_connectors
        and not node.code.as_string.strip()
        and state.in_degree(node) > 0
        and state.out_degree(node) > 0
    ]
    bypassed = []
    for relay in relays:
        removed = list(state.all_edges(relay))
        added = [
            state.add_nedge(before, after, Memlet())
            for before in OrderedSet(edge.src for edge in state.in_edges(relay))
            for after in OrderedSet(edge.dst for edge in state.out_edges(relay))
            if not any(edge.data.is_empty() for edge in state.edges_between(before, after))
        ]
        state.remove_node(relay)
        bypassed.append((relay, removed, added))
    return bypassed


def restore_ordering_tasklets(
    state: SDFGState,
    bypassed: list[tuple[nodes.Tasklet, list[MultiConnectorEdge[Memlet]], list[MultiConnectorEdge[Memlet]]]],
) -> None:
    """Undo :func:`bypass_ordering_tasklets`: drop the added ordering edges, put each tasklet and its edges back."""
    for relay, removed, added in reversed(bypassed):
        for edge in added:
            state.remove_edge(edge)
        state.add_node(relay)
        for edge in removed:
            state.add_edge(edge.src, edge.src_conn, edge.dst, edge.dst_conn, edge.data)


def inline_part_body(state: SDFGState, part: nodes.MapEntry) -> None:
    """Push the guards of the nested SDFG a fissioned kernel part holds into its maps and inline it, so the map
    it holds sits right under the part."""
    held = [node for node in state.scope_children()[part] if isinstance(node, nodes.NestedSDFG)]
    if len(held) != 1:
        return
    while True:
        moved = move_guards_into_maps(held[0].sdfg)
        inlined = held[0].sdfg.apply_transformations_repeated([InlineSDFG], validate=False)
        if not moved and not inlined:
            break
    if InlineSDFG.can_be_applied_to(state.sdfg, nested_sdfg=held[0]):
        InlineSDFG.apply_to(state.sdfg, nested_sdfg=held[0])
