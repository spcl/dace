# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Single-element containers: which form each takes across the host/device boundary, and where its copy happens."""

from copy import deepcopy

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import Memlet, data, dtypes
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.transformation.passes.length_one_array_scalar_conversion import (
    ConvertLengthOneArraysToScalars,
    ConvertScalarsToLengthOneArrays,
)


def retype_single_elements(sdfg: SDFG, asked: OrderedSet[tuple[str, bool]]) -> OrderedSet[tuple[str, bool]]:
    """Device-written scalars become length-1 arrays (a kernel takes a scalar by value), the other length-1
    arrays scalars. Return the ``(name, to array)`` requests made, without the ones in ``asked``: wrapping host code
    in a kernel can turn a new scalar back into an array, once."""
    gpu_written = helpers.data_written_by_device_code(sdfg)
    to_arrays = OrderedSet(
        name
        for name, desc in sdfg.arrays.items()
        if isinstance(desc, data.Scalar) and name in gpu_written and (name, True) not in asked
    )
    to_scalars = OrderedSet(
        name
        for name in sdfg.arrays
        if helpers.is_length1_array(name, sdfg)
        and name not in gpu_written
        and (name, False) not in asked
        and not name.startswith("__return")
    )

    if to_arrays:
        ConvertScalarsToLengthOneArrays(recursive=True, preserve_abi=True, filter=to_arrays).apply_pass(sdfg, {})
        for name in to_arrays:
            sdfg.arrays[name].lifetime = dtypes.AllocationLifetime.SDFG
    if to_scalars:
        before = OrderedSet(sdfg.arrays)
        ConvertLengthOneArraysToScalars(recursive=True, preserve_abi=True, filter=to_scalars).apply_pass(sdfg, {})
        # A staged scalar inherits its array's storage; no kernel writes it, so it lives on the host.
        for name in OrderedSet(sdfg.arrays) - before:
            if isinstance(sdfg.arrays[name], data.Scalar) and helpers.is_array_stored_on_GPU(sdfg, name):
                sdfg.arrays[name].storage = dtypes.StorageType.Default
    return OrderedSet((name, False) for name in to_scalars) | OrderedSet((name, True) for name in to_arrays)


def single_element_copies_into_map(sdfg: SDFG) -> None:
    """Move a single-element copy into the map that alone reads it: ``A -> s -> Map`` becomes ``A -> Map -> s``."""
    changes = [
        (state, access, map_entry)
        for state in sdfg.states()
        for map_entry in state.nodes()
        if isinstance(map_entry, nodes.MapEntry)
        for access in OrderedSet(state.predecessors(map_entry))
        if is_movable_copy(sdfg, state, access)
    ]
    for state, access, map_entry in changes:
        if is_movable_copy(sdfg, state, access):  # an earlier rewiring may have taken its edges
            rewire_access_into_map(state, access, map_entry)


def is_movable_copy(sdfg: SDFG, state: SDFGState, access: nodes.Node) -> bool:
    """A single-element container copied from another container and read only through a pass-through connector of
    one map (another reader would be left inside the map's scope; a dynamic input is not passed-on data; an empty
    memlet only orders, it copies nothing). If the state writes the other container again, the kernel would read the new
    value."""
    return (
        isinstance(access, nodes.AccessNode)
        and state.in_degree(access) == 1
        and state.out_degree(access) == 1
        and isinstance(state.in_edges(access)[0].src, nodes.AccessNode)
        and not state.in_edges(access)[0].data.is_empty()
        and isinstance(state.out_edges(access)[0].dst, nodes.MapEntry)
        and (state.out_edges(access)[0].dst_conn or "").startswith("IN_")
        and (isinstance(sdfg.arrays[access.data], data.Scalar) or helpers.is_length1_array(access.data, sdfg))
        and not any(
            node.data == state.in_edges(access)[0].src.data and state.in_degree(node) > 0
            for node in state.data_nodes()
            if node is not state.in_edges(access)[0].src
        )
    )


def rewire_access_into_map(state: SDFGState, access: nodes.AccessNode, map_entry: nodes.MapEntry) -> None:
    """Rewire ``B -> access -> map -> C`` into ``B -> map -> access -> C``."""
    source_edge = state.in_edges(access)[0]
    access_to_map = state.out_edges(access)[0]
    old_in = access_to_map.dst_conn
    old_out = "OUT_" + old_in[len("IN_") :]

    connector = map_entry.next_connector(access.data)
    in_conn, out_conn = f"IN_{connector}", f"OUT_{connector}"
    map_entry.add_in_connector(in_conn)
    map_entry.add_out_connector(out_conn)
    state.remove_edge(source_edge)
    outer, inner = deepcopy(source_edge.data), deepcopy(source_edge.data)
    clear_other_subset(outer, source_edge.src, map_entry)
    clear_other_subset(inner, map_entry, access)
    state.add_edge(source_edge.src, source_edge.src_conn, map_entry, in_conn, outer)
    state.add_edge(map_entry, out_conn, access, None, inner)

    # The access now feeds the map's readers directly.
    readers = [edge for edge in state.out_edges(map_entry) if edge.src_conn == old_out]
    map_entry.remove_in_connector(old_in)
    map_entry.remove_out_connector(old_out)
    state.remove_edge(access_to_map)
    for edge in readers:
        memlet = deepcopy(edge.data)
        clear_other_subset(memlet, access, edge.dst)
        state.add_edge(access, None, edge.dst, edge.dst_conn, memlet)
        state.remove_edge(edge)


def clear_other_subset(memlet: Memlet, src: nodes.Node, dst: nodes.Node) -> None:
    """Drop ``other_subset`` once the edge no longer runs between two containers."""
    if not isinstance(src, nodes.AccessNode) or not isinstance(dst, nodes.AccessNode):
        memlet.other_subset = None


def stage_on_host(sdfg: SDFG, state: SDFGState, edge: MultiConnectorEdge) -> None:
    """Copies the element that ``edge`` reads into a host scalar, which the edge's destination reads in its place."""
    name, desc = sdfg.add_scalar(
        f"{edge.dst_conn}_host",
        sdfg.arrays[edge.data.data].dtype,
        transient=True,
        storage=dtypes.StorageType.Default,
        find_new_name=True,
    )
    staged = state.add_access(name)
    state.remove_edge(edge)
    state.add_edge(edge.src, edge.src_conn, staged, None, deepcopy(edge.data))
    state.add_edge(staged, None, edge.dst, edge.dst_conn, Memlet.from_array(name, desc))


def stage_kernel_ranges_on_host(sdfg: SDFG) -> None:
    """The host launches a kernel, so it must not read the kernel's range from device memory."""
    for state in sdfg.states():
        for node in state.scope_children()[None]:
            if isinstance(node, nodes.MapEntry):
                for edge in sdutil.dynamic_map_inputs(state, node):
                    if helpers.is_array_stored_on_GPU(sdfg, edge.data.data):
                        stage_on_host(sdfg, state, edge)
