# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tasklets that only compute host scalars run in a host state before the kernels."""

from collections.abc import Set as AbstractSet

from ordered_set import OrderedSet

from dace import graphlib as nx
from dace.sdfg import SDFG, nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import SDFGState
from dace.transformation.passes.offloading.device_data import data_written_by_device_code
from dace.transformation.passes.offloading.host_code import HostCode
from dace.transformation.passes.offloading.offloading_helpers import has_GPU_schedule, is_scalar


def split_off_host_scalar_tasklets(host_code: HostCode, sdfg: SDFG) -> bool:
    """Move the tasklets that only compute host scalars, such as the flags a kernel branches on, into a host
    state before the one holding the kernels. Kernels take the scalar by value; left beside them, the tasklets
    would be wrapped into a kernel themselves and the scalar would become a device array.

    :returns: whether any tasklet moved.
    """
    split = False
    device_written = data_written_by_device_code(sdfg)
    for state in list(sdfg.states()):
        top, scopes = state.scope_children()[None], state.scope_dict()
        # A host map around kernels makes the state one of both sides as a kernel beside the tasklets does
        if not any(host_code.touches_device_code(scopes, node) for node in state.nodes()):
            continue
        moved = host_scalar_tasklets(sdfg, state, top, device_written)
        if not moved:
            continue
        split = True
        region = state.parent_graph
        first = region.add_state_before(state, f"{state.label}_flags", is_start_block=region.start_block is state)
        accesses: dict[str, nodes.AccessNode] = {}

        def access(name: str) -> nodes.AccessNode:
            if name not in accesses:
                accesses[name] = first.add_access(name)
            return accesses[name]

        for tasklet in moved:
            reads, writes = state.in_edges(tasklet), state.out_edges(tasklet)
            first.add_node(tasklet)
            for edge in reads:
                first.add_edge(access(edge.data.data), None, tasklet, edge.dst_conn, edge.data)
            for edge in writes:
                first.add_edge(tasklet, edge.src_conn, access(edge.data.data), None, edge.data)
            state.remove_node(tasklet)
            for edge in (*reads, *writes):
                node = edge.src if edge.dst is tasklet else edge.dst
                if node in state.nodes() and state.degree(node) == 0:
                    state.remove_node(node)
    return split


def host_scalar_tasklets(
    sdfg: SDFG, state: SDFGState, top: list[nodes.Node], device_written: AbstractSet[str]
) -> OrderedSet[nodes.Tasklet]:
    """Tasklets of ``state``'s top level that can run before it on the host, in dataflow order.

    Each reads data and writes only scalars no device code writes; one that reads an array element and whose
    scalar is copied into one device code writes stays (:func:`seeds_device_scalar`). Each input is a single element of a container
    neither device code nor ``state`` writes, or a scalar an earlier such tasklet writes. A value that a tasklet
    outside every map computes an array from stays where it is (:func:`feeds_array_computation`).
    """
    written: dict[str, list[nodes.AccessNode]] = {}
    for node in state.data_nodes():
        if state.in_degree(node) > 0:
            written.setdefault(node.data, []).append(node)
    found: OrderedSet[nodes.Tasklet] = OrderedSet()

    def available(edge: MultiConnectorEdge) -> bool:
        source = edge.src
        if not isinstance(source, nodes.AccessNode) or edge.data.data != source.data:
            return False
        if source.data in device_written or edge.data.dynamic or edge.data.subset.num_elements() != 1:
            return False
        if state.in_degree(source) == 0:
            return source.data not in written
        return all(writer.src in found for writer in state.in_edges(source))

    for node in nx.topological_sort(state.nx):
        if node not in top or not isinstance(node, nodes.Tasklet):
            continue
        reads, writes = state.in_edges(node), state.out_edges(node)
        if (
            reads
            and writes
            and not any(edge.data.is_empty() for edge in (*reads, *writes))
            and all(available(edge) for edge in reads)
            and all(
                is_scalar(edge.data.data, sdfg)
                and edge.data.data not in device_written
                and written[edge.data.data] == [edge.dst]
                and state.in_degree(edge.dst) == 1
                for edge in writes
            )
            and not any(feeds_array_computation(sdfg, edge.data.data) for edge in writes)
            and not (
                any(not is_scalar(edge.data.data, sdfg) for edge in reads)
                and any(seeds_device_scalar(state, edge.dst, device_written) for edge in writes)
            )
        ):
            found.add(node)
    return found


def feeds_array_computation(sdfg: SDFG, scalar: str) -> bool:
    """Whether a tasklet outside every map computes an array element from ``scalar``, directly or through other
    scalars. That tasklet becomes a kernel, so computing ``scalar`` beside it costs no launch, while on the host
    it would cost a copy of every array ``scalar`` is computed from."""
    pending, seen = [scalar], {scalar}
    while pending:
        name = pending.pop()
        for state in sdfg.states():
            top = state.scope_children()[None]
            for edge in state.edges():
                reader = edge.dst
                if edge.data.data != name or reader not in top or not isinstance(reader, nodes.Tasklet):
                    continue
                for written in (out.data.data for out in state.out_edges(reader) if not out.data.is_empty()):
                    if not is_scalar(written, sdfg):
                        return True
                    if written not in seen:
                        seen.add(written)
                        pending.append(written)
    return False


def seeds_device_scalar(state: SDFGState, node: nodes.AccessNode, device_written: AbstractSet[str]) -> bool:
    """Whether ``node``'s value is copied into a container device code writes, such as the first value of what
    kernels accumulate into. Computed from an array element, it costs a launch on the device, and a copy of that
    array to the host otherwise."""
    return any(
        isinstance(edge.dst, nodes.AccessNode) and edge.dst.data in device_written for edge in state.out_edges(node)
    )


def is_device_value(sdfg: SDFG, scalar: str) -> bool:
    """Whether device code writes ``scalar``, or is all that reads it: kernels, and tasklets outside every map
    that compute an array from it and so become kernels. A branch, a range or a container copy reads it on the
    host."""
    if scalar in data_written_by_device_code(sdfg):
        return True
    if any(scalar in edge.data.used_arrays(sdfg.arrays) for edge in sdfg.all_interstate_edges()) or any(
        memlet.data == scalar for region in sdfg.all_control_flow_regions() for memlet in region.get_meta_read_memlets()
    ):
        return False
    readers = [
        (state, edge)
        for state in sdfg.states()
        for node in state.data_nodes()
        if node.data == scalar
        for edge in state.out_edges(node)
        if not edge.data.is_empty()
    ]
    computes = feeds_array_computation(sdfg, scalar)
    return bool(readers) and all(
        (isinstance(edge.dst, nodes.MapEntry) and has_GPU_schedule(edge.dst) and edge.dst_conn.startswith("IN_"))
        or (computes and isinstance(edge.dst, nodes.Tasklet) and state.scope_dict()[edge.dst] is None)
        for state, edge in readers
    )
