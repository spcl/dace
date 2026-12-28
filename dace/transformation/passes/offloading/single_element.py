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
        ConvertScalarsToLengthOneArrays(recursive=False, preserve_abi=True, filter=to_arrays).apply_pass(sdfg, {})
        for name in to_arrays:
            sdfg.arrays[name].lifetime = dtypes.AllocationLifetime.SDFG
    if to_scalars:
        before = OrderedSet(sdfg.arrays)
        ConvertLengthOneArraysToScalars(recursive=False, preserve_abi=True, filter=to_scalars).apply_pass(sdfg, {})
        # A staged scalar inherits its array's storage; no kernel writes it, so it lives on the host.
        for name in OrderedSet(sdfg.arrays) - before:
            if isinstance(sdfg.arrays[name], data.Scalar) and helpers.is_array_stored_on_GPU(sdfg, name):
                sdfg.arrays[name].storage = dtypes.StorageType.Default
    return OrderedSet((name, False) for name in to_scalars) | OrderedSet((name, True) for name in to_arrays)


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


def read_elements_in_kernels(sdfg: SDFG) -> None:
    """Moves a copy of one element into the map that alone reads it: ``A -> s -> Map`` becomes ``A -> Map -> s``.

    Not for a dynamic input of the map or for an edge that only orders. If the state writes ``A`` again, the kernel would
    read the new value."""
    for state in sdfg.states():
        for access in list(state.data_nodes()):
            if state.in_degree(access) != 1 or state.out_degree(access) != 1 or access.desc(sdfg).total_size != 1:
                continue
            (copy,), (read,) = state.in_edges(access), state.out_edges(access)
            if (
                not isinstance(copy.src, nodes.AccessNode)
                or copy.data.is_empty()
                or not isinstance(read.dst, nodes.MapEntry)
                or not (read.dst_conn or "").startswith("IN_")
                or isinstance(access.desc(sdfg), data.View)
                or any(
                    node.data == copy.src.data and node is not copy.src and helpers.is_written(state, node)
                    for node in state.data_nodes()
                )
            ):
                continue
            entry, out_conn = read.dst, "OUT_" + read.dst_conn[len("IN_") :]
            element = Memlet(data=copy.src.data, subset=copy.data.get_src_subset(copy, state))
            readers = list(state.out_edges_by_connector(entry, out_conn))
            for edge in (copy, read, *readers):
                state.remove_edge(edge)
            state.add_edge(copy.src, copy.src_conn, entry, read.dst_conn, element)
            state.add_edge(entry, out_conn, access, None, deepcopy(element))
            for edge in readers:
                state.add_edge(access, None, edge.dst, edge.dst_conn, edge.data)


def bind_body(sdfg: SDFG, state: SDFGState, node: nodes.NestedSDFG) -> None:
    """Gives each array that ``node`` binds the storage of the outer one, and the host code in it a host copy of each
    scalar bound to the device."""
    for edge in state.all_edges(node):
        name = edge.dst_conn if edge.dst is node else edge.src_conn
        if edge.data.is_empty() or name not in node.sdfg.arrays:
            continue
        inner = node.sdfg.arrays[name]
        if not isinstance(inner, data.Scalar):
            inner.storage = sdfg.arrays[edge.data.data].storage
        elif (
            edge.dst is node
            and helpers.is_array_stored_on_GPU(sdfg, edge.data.data)
            and helpers.is_read_on_the_host(node.sdfg, name)
        ):
            stage_on_host(sdfg, state, edge)
            inner.storage = dtypes.StorageType.Default
