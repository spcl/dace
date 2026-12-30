# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Wraps host code of a hybrid state into size-1 GPU maps."""

from collections import deque
from collections.abc import MutableSet
from collections.abc import Set as AbstractSet
from copy import deepcopy

from ordered_set import OrderedSet

from dace import Memlet, dtypes
from dace.optionals import required
from dace.sdfg import SDFG, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import SDFGState
from dace.transformation.passes.offloading.host_code import HostCode
from dace.transformation.passes.offloading.offloading_helpers import (
    get_new_map_identifiers,
    host_connector_data,
    is_scalar,
)
from dace.transformation.passes.offloading.taskloop import is_device_work


def wrap_region_in_size1_map(
    state: SDFGState, region_nodes: AbstractSet[nodes.Node]
) -> tuple[nodes.MapEntry, nodes.MapExit] | None:
    if not region_nodes:
        return None
    map_label, map_param = get_new_map_identifiers(state, "size1_wrap_region", "__wrap_i")
    map_entry, map_exit = state.add_map(
        name=map_label, ndrange={map_param: "0:1"}, schedule=dtypes.ScheduleType.GPU_Device
    )

    def route(edges: list[MultiConnectorEdge], scope: nodes.EntryNode | nodes.ExitNode, prefix: str) -> None:
        index = 0
        for edge in edges:
            state.remove_edge(edge)
            outer, inner = deepcopy(edge.data), deepcopy(edge.data)
            # An empty memlet ORDERS; it carries no data and so may not carry a connector.
            if edge.data.is_empty():
                state.add_nedge(edge.src, scope, outer)
                state.add_nedge(scope, edge.dst, inner)
                continue
            into, out_of = f"IN_{prefix}_{index}", f"OUT_{prefix}_{index}"
            scope.add_in_connector(into)
            scope.add_out_connector(out_of)
            index += 1
            state.add_edge(edge.src, edge.src_conn, scope, into, outer)
            state.add_edge(scope, out_of, edge.dst, edge.dst_conn, inner)

    route([e for n in region_nodes for e in state.in_edges(n) if e.src not in region_nodes], map_entry, "REGION_IN")
    # A root or a leaf of the region has no edge to route; ordered after the entry and before the exit, it is in scope
    for node in region_nodes:
        if state.in_degree(node) == 0:
            state.add_nedge(map_entry, node, Memlet())
    route([e for n in region_nodes for e in state.out_edges(n) if e.dst not in region_nodes], map_exit, "REGION_OUT")
    for node in region_nodes:
        if state.out_degree(node) == 0:
            state.add_nedge(node, map_exit, Memlet())

    return map_entry, map_exit


def subgraphs_after_removing_partition_nodes(
    state: SDFGState, partition_nodes: AbstractSet[nodes.Node], scope_entry=None, scope_children=None
) -> list[OrderedSet[nodes.Node]]:
    """Connected components of nodes in one state-graph scope after removing ``partition_nodes``.

    ``scope_entry`` is the partitioned map or None for top level; connectivity is undirected without leaving
    the scope (edges out land on boundary entry/exit nodes, not members).
    """
    visited: OrderedSet[nodes.Node] = OrderedSet()
    components: list[OrderedSet[nodes.Node]] = []
    if scope_children is None:
        scope_children = state.scope_children()
    members = scope_children[scope_entry]
    scope_nodes = OrderedSet(members)
    remaining_nodes = [n for n in members if n not in partition_nodes]

    for start in remaining_nodes:
        if start in visited:
            continue

        comp: OrderedSet[nodes.Node] = OrderedSet()
        queue = deque([start])
        visited.add(start)

        while queue:
            u = queue.popleft()
            comp.add(u)

            neighbors = OrderedSet(e.dst for e in state.out_edges(u)) | OrderedSet(e.src for e in state.in_edges(u))
            for v in neighbors:
                if v in partition_nodes or v in visited or v not in scope_nodes:
                    continue
                visited.add(v)
                queue.append(v)

        components.append(comp)

    return components


def convex_pieces(state: SDFGState, partition: OrderedSet[nodes.Node]) -> list[OrderedSet[nodes.Node]]:
    """``partition`` split so no dataflow path leaves a piece and re-enters it.

    Re-entry count along paths yields pieces; otherwise one wrapper around two tasklets joined by a shared
    read would feed a kernel between them and wait on it.
    """
    if not partition or not reenters(state, partition):
        return [partition] if partition else []
    reentries: dict[nodes.Node, int] = {}
    for node in sdutil.dfs_topological_sort(state):
        inside = node in partition
        counts = [
            reentries[e.src] + (1 if inside and e.src not in partition else 0)
            for e in state.in_edges(node)
            if e.src in reentries
        ]
        if inside or counts:
            reentries[node] = max(counts, default=0)
    pieces: dict[int, OrderedSet[nodes.Node]] = {}
    for node in partition:
        pieces.setdefault(reentries[node], OrderedSet()).add(node)
    result: list[OrderedSet[nodes.Node]] = []
    for key in sorted(pieces):
        piece = pieces[key]
        remove_all_outer_access_nodes_from_group(state, piece)
        # Dropping an access node a later piece reads can cut a path through it: split what is left again.
        result += convex_pieces(state, piece)
    return result


def reenters(state: SDFGState, region: AbstractSet[nodes.Node]) -> bool:
    """Whether a dataflow path leaves ``region`` and comes back into it."""
    frontier = [e.dst for node in region for e in state.out_edges(node) if e.dst not in region]
    seen: OrderedSet[nodes.Node] = OrderedSet()
    while frontier:
        node = frontier.pop()
        if node in seen:
            continue
        seen.add(node)
        for edge in state.out_edges(node):
            if edge.dst in region:
                return True
            frontier.append(edge.dst)
    return False


def remove_all_outer_access_nodes_from_group(state: SDFGState, group: MutableSet[nodes.Node]):
    def outer(group: MutableSet[nodes.Node]) -> OrderedSet[nodes.Node]:
        # An access node written by outside code stays outside even if ordering-tied to the group:
        # wrapping would let the entry take data straight from that code node.
        written_outside = OrderedSet(
            node
            for node in group
            if isinstance(node, nodes.AccessNode)
            and any(
                e.src not in group and not isinstance(e.src, nodes.AccessNode) and not e.data.is_empty()
                for e in state.in_edges(node)
            )
        )
        # Likewise an access node read by outside code: the exit would end its path there, not at data.
        read_outside = OrderedSet(
            node
            for node in group
            if isinstance(node, nodes.AccessNode)
            and any(
                e.dst not in group and not isinstance(e.dst, nodes.AccessNode) and not e.data.is_empty()
                for e in state.out_edges(node)
            )
        )
        outer_nodes = OrderedSet(n for n in group if all(e.src not in group for e in state.in_edges(n)))
        outer_nodes |= OrderedSet(n for n in group if all(e.dst not in group for e in state.out_edges(n)))
        return (
            OrderedSet(node for node in outer_nodes if isinstance(node, nodes.AccessNode))
            | written_outside
            | read_outside
        )

    nodes_to_remove = outer(group)
    while nodes_to_remove:
        group -= nodes_to_remove
        nodes_to_remove = outer(group)


def insert_access_between_adjacent_maps(state: SDFGState, map_exit: nodes.MapExit) -> None:
    # avoid illegal direct map-to-map connections by routing through an access node.
    for edge in list(state.out_edges(map_exit)):
        if not isinstance(edge.dst, nodes.MapEntry):
            continue
        if edge.data is None or edge.data.is_empty() or edge.data.data is None:
            continue

        src, src_conn, dst, dst_conn = edge.src, edge.src_conn, edge.dst, edge.dst_conn
        access = state.add_access(edge.data.data)
        out_memlet = deepcopy(edge.data)
        in_memlet = deepcopy(edge.data)

        state.remove_edge(edge)
        state.add_edge(src, src_conn, access, None, out_memlet)
        state.add_edge(access, None, dst, dst_conn, in_memlet)


def reads_host_pins_into_scalars(sdfg: SDFG, state: SDFGState, node: nodes.Node, pinned: AbstractSet[str]) -> bool:
    """Whether ``node`` reads host-pinned data (:func:`host_connector_data`) and writes only scalars."""
    if not isinstance(node, nodes.Tasklet):
        return False
    reads = [edge.data.data for edge in state.in_edges(node) if not edge.data.is_empty()]
    writes = [edge.data.data for edge in state.out_edges(node) if not edge.data.is_empty()]
    return (
        any(name in pinned for name in reads)
        and all(name in pinned or is_scalar(name, sdfg) for name in reads)
        and bool(writes)
        and all(is_scalar(name, sdfg) for name in writes)
    )


def stage_host_pin_reads(sdfg: SDFG, state: SDFGState, scope_entry=None) -> None:
    """Route every single-element read of host-pinned data by host work to be wrapped through a scalar.

    A host tasklet reading a host-pinned result while writing an array would be wrapped into a kernel that
    dereferences the host pointer; a preceding scalar tasklet is kept out of the kernel and passed by value.
    Only direct reads at this scope's level count; a read through a scope entry is device code.
    """
    pinned = host_connector_data(state)
    if not pinned:
        return
    for node in list(state.scope_children()[scope_entry]):
        if not isinstance(node, nodes.Tasklet) or reads_host_pins_into_scalars(sdfg, state, node, pinned):
            continue
        for edge in list(state.in_edges(node)):
            name = edge.data.data
            if (
                name not in pinned
                or not isinstance(edge.src, nodes.AccessNode)
                or edge.data.is_empty()
                or edge.data.dynamic
                or edge.data.subset.num_elements() != 1
            ):
                continue
            scalar = sdfg.add_scalar(f"{name}_host_elem", sdfg.arrays[name].dtype, transient=True, find_new_name=True)[
                0
            ]
            load = state.add_tasklet(f"load_{scalar}", {"__inp"}, {"__out"}, "__out = __inp")
            staged = state.add_access(scalar)
            state.remove_edge(edge)
            state.add_edge(edge.src, edge.src_conn, load, "__inp", deepcopy(edge.data))
            state.add_edge(load, "__out", staged, None, Memlet(data=scalar, subset="0"))
            state.add_edge(staged, None, node, edge.dst_conn, Memlet(data=scalar, subset="0"))


def make_size1_map_wrappers(host_code: HostCode, sdfg: SDFG, state: SDFGState):
    # Wrapping never adds or removes a taskloop or host map, so the scope list is read once.
    scopes = host_code.host_level_scopes(state, state.scope_children())
    new_maps: OrderedSet[tuple[nodes.MapEntry, nodes.MapExit]] = OrderedSet()
    for scope_entry in scopes:
        new_maps |= wrap_free_computation(host_code, sdfg, state, scope_entry)
    return new_maps


def wrap_free_computation(host_code: HostCode, sdfg: SDFG, state: SDFGState, scope_entry=None):
    """Lift the host work of one hybrid host scope into kernels (:func:`is_device_work`).

    Taskloop/host maps, callbacks and caller-kept host library nodes are boundaries like device work so closing a
    partition does not drag their whole body or run a host expansion in a one-thread kernel.
    """
    stage_host_pin_reads(sdfg, state, scope_entry)
    scope_children = state.scope_children()
    members = scope_children[scope_entry]
    partition_nodes: OrderedSet[nodes.Node] = OrderedSet(
        node
        for node in members
        if is_device_work(node)
        or isinstance(node, nodes.LibraryNode)
        or node in host_code.callbacks
        or (
            isinstance(node, nodes.MapEntry)
            and (node in host_code.taskloops or node in host_code.host_maps or node in host_code.pinned)
        )
    )
    partition_nodes |= OrderedSet(
        required(state.exit_node(node)) for node in partition_nodes if isinstance(node, nodes.MapEntry)
    )
    if scope_entry is not None:
        # The scope's own exit is its boundary, and scope_children lists it beside the body.
        partition_nodes.add(required(state.exit_node(scope_entry)))

    partitions = subgraphs_after_removing_partition_nodes(state, partition_nodes, scope_entry, scope_children)
    new_maps: OrderedSet[tuple[nodes.MapEntry, nodes.MapExit]] = OrderedSet()

    # each partition is wrapped into a map
    for partition in partitions:
        # Host work touching no array needs no kernel; inspect tasklet memlets since arrays go through entry/exit.
        array_access = any(
            edge.data.data and not is_scalar(edge.data.data, sdfg)
            for node in partition
            for edge in state.all_edges(node)
        )
        if not array_access:
            continue

        # Tasklets turning host-pinned data into scalars stay host work: wrapped, a kernel would dereference
        # the host pointer, while the scalar reaches kernels by value.
        pinned = host_connector_data(state)
        partition -= OrderedSet(node for node in partition if reads_host_pins_into_scalars(sdfg, state, node, pinned))

        # reduce partition to nodes which need to go into wrap
        remove_all_outer_access_nodes_from_group(state, partition)

        # Wrap every piece before the fix-ups: two pieces of one partition can be adjacent.
        wrappers = [required(wrap_region_in_size1_map(state, piece)) for piece in convex_pieces(state, partition)]
        for map_entry, map_exit in wrappers:
            new_maps.add((map_entry, map_exit))

            # Avoid illegal direct map-to-map connections by routing through an access node.
            insert_access_between_adjacent_maps(state, map_exit)

    return new_maps
