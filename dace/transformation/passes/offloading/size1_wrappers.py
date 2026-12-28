# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Resolve a hybrid state by wrapping its host code that touches arrays into size-1 GPU maps."""

from collections import deque
from copy import deepcopy

import networkx as nx
from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import Memlet, dtypes
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.graph import MultiConnectorEdge


def wrap_host_code(sdfg: SDFG, state: SDFGState, host_maps: OrderedSet[nodes.MapEntry]) -> None:
    """Wrap every partition of ``state`` between its device work that touches an array in a size-1 map.

    Kernels, host maps and nested SDFGs launching kernels bound the partitions, and so does a callback, which
    only the host can run.
    """
    top_level = state.scope_children()[None]
    boundary = OrderedSet(node for node in top_level if helpers.is_device_work(node) or node in host_maps)
    boundary |= OrderedSet(state.exit_node(node) for node in boundary if isinstance(node, nodes.MapEntry))
    callbacks = helpers.callback_symbol_names(sdfg)
    boundary |= OrderedSet(node for node in top_level if helpers.is_callback_tasklet(node, callbacks))

    for partition in partitions(state, boundary):
        peel_outer_access_nodes(state, partition)
        # An array can be behind a scalar: ``tasklet -> s -> A[0]`` writes ``A``.
        if not any(
            helpers.get_data_used_by_access_nodes(sdfg, state, node, downstream)
            for node in partition
            for downstream in (False, True)
        ):
            continue
        map_entry, map_exit = wrap_in_size1_map(state, partition)
        insert_access_between_adjacent_maps(state, map_exit)
        forward_input_only_map_data(state, map_entry, map_exit)


def partitions(state: SDFGState, boundary: OrderedSet[nodes.Node]) -> list[OrderedSet[nodes.Node]]:
    """The connected host code of ``state`` between ``boundary`` and the access nodes that ``boundary`` touches, in
    state order. Nodes with a different number of crossings from the boundary to host code on their longest path are
    never together, so no path leaves a partition and comes back to it, and wrapping them all closes no cycle."""
    top_level = OrderedSet(state.scope_children()[None])
    boundary = boundary | OrderedSet(
        node
        for node in top_level
        if isinstance(node, nodes.AccessNode)
        and any(end in boundary for edge in state.all_edges(node) for end in (edge.src, edge.dst))
    )
    crossings: dict[nodes.Node, int] = {}
    for node in nx.topological_sort(state.nx):
        crossings[node] = max(
            (crossings[before] + (before in boundary and node not in boundary) for before in state.predecessors(node)),
            default=0,
        )
    host = nx.Graph()
    host.add_nodes_from(node for node in top_level if node not in boundary)
    host.add_edges_from(
        (edge.src, edge.dst)
        for edge in state.edges()
        if edge.src in host and edge.dst in host and crossings[edge.src] == crossings[edge.dst]
    )
    return [OrderedSet(node for node in top_level if node in found) for found in nx.connected_components(host)]


def peel_outer_access_nodes(state: SDFGState, group: OrderedSet[nodes.Node]) -> None:
    """Peel access nodes off the group's boundary until none is left there: they stay outside the wrapper."""
    while True:
        outer = OrderedSet(
            node
            for node in group
            if isinstance(node, nodes.AccessNode)
            and (
                all(edge.src not in group for edge in state.in_edges(node))
                or all(edge.dst not in group for edge in state.out_edges(node))
            )
        )
        if not outer:
            return
        group -= outer


def wrap_in_size1_map(state: SDFGState, region: OrderedSet[nodes.Node]) -> tuple[nodes.MapEntry, nodes.MapExit]:
    label, param = helpers.new_map_identifiers(state, "size1_wrap_region", "__wrap_i")
    map_entry, map_exit = state.add_map(name=label, ndrange={param: "0:1"}, schedule=dtypes.ScheduleType.GPU_Device)

    boundary_in = [edge for node in region for edge in state.in_edges(node) if edge.src not in region]
    boundary_out = [edge for node in region for edge in state.out_edges(node) if edge.dst not in region]
    route_through(state, boundary_in, map_entry, "REGION_IN")
    route_through(state, boundary_out, map_exit, "REGION_OUT")

    for node in region:
        if state.in_degree(node) == 0:
            state.add_nedge(map_entry, node, Memlet())
        if state.out_degree(node) == 0:
            state.add_nedge(node, map_exit, Memlet())
    return map_entry, map_exit


def route_through(state: SDFGState, edges: list[MultiConnectorEdge], scope_node: nodes.Node, prefix: str) -> None:
    """Routes each edge crossing into or out of a new scope through ``scope_node``; an empty memlet takes no
    connector."""
    index = 0
    for edge in edges:
        state.remove_edge(edge)
        if edge.data.is_empty():
            state.add_nedge(edge.src, scope_node, deepcopy(edge.data))
            state.add_nedge(scope_node, edge.dst, deepcopy(edge.data))
            continue
        in_conn, out_conn = f"IN_{prefix}_{index}", f"OUT_{prefix}_{index}"
        index += 1
        scope_node.add_in_connector(in_conn)
        scope_node.add_out_connector(out_conn)
        state.add_edge(edge.src, edge.src_conn, scope_node, in_conn, deepcopy(edge.data))
        state.add_edge(scope_node, out_conn, edge.dst, edge.dst_conn, deepcopy(edge.data))


def insert_access_between_adjacent_maps(state: SDFGState, map_exit: nodes.MapExit) -> None:
    """Route a direct map-exit to map-entry edge through an access node."""
    for edge in list(state.out_edges(map_exit)):
        if not isinstance(edge.dst, nodes.MapEntry) or edge.data.is_empty():
            continue
        access = state.add_access(edge.data.data)
        state.remove_edge(edge)
        state.add_edge(edge.src, edge.src_conn, access, None, deepcopy(edge.data))
        state.add_edge(access, None, edge.dst, edge.dst_conn, deepcopy(edge.data))


def forward_input_only_map_data(state: SDFGState, map_entry: nodes.MapEntry, map_exit: nodes.MapExit) -> None:
    """Routes the last in-map access of each input that is not an output through the exit."""
    input_memlets = [edge.data for edge in state.in_edges(map_entry) if not edge.data.is_empty()]
    written = OrderedSet(edge.data.data for edge in state.out_edges(map_exit) if not edge.data.is_empty())
    input_only = OrderedSet(memlet.data for memlet in input_memlets if memlet.data not in written)
    last_accesses = last_access_nodes_in_map(state, map_entry, map_exit, input_only)

    for memlet in input_memlets:
        if memlet.data not in last_accesses:
            continue
        connector = map_exit.next_connector(memlet.data)
        in_conn, out_conn = f"IN_{connector}", f"OUT_{connector}"
        map_exit.add_in_connector(in_conn)
        map_exit.add_out_connector(out_conn)
        state.add_edge(last_accesses[memlet.data], None, map_exit, in_conn, deepcopy(memlet))
        state.add_edge(map_exit, out_conn, state.add_access(memlet.data), None, deepcopy(memlet))


def last_access_nodes_in_map(
    state: SDFGState, map_entry: nodes.MapEntry, map_exit: nodes.MapExit, names: OrderedSet[str]
) -> dict[str, nodes.AccessNode]:
    """The access node of each name in ``names`` that a breadth-first walk from the entry reaches last."""
    last_access: dict[str, nodes.AccessNode] = {}
    queue = deque([map_entry])
    visited = OrderedSet([map_entry])
    while names and queue:
        node = queue.popleft()
        if isinstance(node, nodes.AccessNode) and node.data in names:
            last_access[node.data] = node
        if node is map_exit:
            continue
        for child in state.successors(node):
            if child not in visited:
                visited.add(child)
                queue.append(child)
    return last_access
