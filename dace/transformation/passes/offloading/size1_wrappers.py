# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Resolve a hybrid state by wrapping its host code that touches arrays into size-1 GPU maps."""

from copy import deepcopy

import networkx as nx
from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import Memlet, dtypes
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.graph import MultiConnectorEdge


def wrap_host_code(sdfg: SDFG, state: SDFGState) -> None:
    """Wrap every partition of ``state`` between its device work that touches an array in a size-1 map.

    Kernels and nested SDFGs launching kernels bound the partitions.
    """
    top_level = state.scope_children()[None]
    boundary = OrderedSet(node for node in top_level if helpers.is_device_work(node))
    boundary |= OrderedSet(state.exit_node(node) for node in boundary if isinstance(node, nodes.MapEntry))

    for partition in partitions(state, boundary):
        peel_outer_access_nodes(state, partition)
        # An array can be behind a scalar: ``tasklet -> s -> A[0]`` writes ``A``.
        if any(
            helpers.get_data_used_by_access_nodes(sdfg, state, node, downstream)
            for node in partition
            for downstream in (False, True)
        ):
            wrap_in_size1_map(state, partition)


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


def wrap_in_size1_map(state: SDFGState, region: OrderedSet[nodes.Node]) -> None:
    map_entry, map_exit = state.add_map(
        "size1_wrap_region", {"__wrap_i": "0:1"}, schedule=dtypes.ScheduleType.GPU_Device
    )
    route_through(
        state, [edge for node in region for edge in state.in_edges(node) if edge.src not in region], map_entry
    )
    route_through(
        state, [edge for node in region for edge in state.out_edges(node) if edge.dst not in region], map_exit
    )
    for node in region:
        if state.in_degree(node) == 0:
            state.add_nedge(map_entry, node, Memlet())
        if state.out_degree(node) == 0:
            state.add_nedge(node, map_exit, Memlet())


def route_through(
    state: SDFGState, edges: list[MultiConnectorEdge], scope_node: nodes.EntryNode | nodes.ExitNode
) -> None:
    """Routes each edge crossing into or out of a new scope through ``scope_node``; an empty memlet takes no
    connector."""
    for index, edge in enumerate(edges):
        state.remove_edge(edge)
        into, out_of = (None, None) if edge.data.is_empty() else (f"IN_{index}", f"OUT_{index}")
        if into:
            scope_node.add_in_connector(into)
            scope_node.add_out_connector(out_of)
        state.add_edge(edge.src, edge.src_conn, scope_node, into, deepcopy(edge.data))
        state.add_edge(scope_node, out_of, edge.dst, edge.dst_conn, deepcopy(edge.data))
