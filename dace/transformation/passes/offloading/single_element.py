# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Single-element containers: which form each takes across the host/device boundary, and where its copy happens."""

from copy import deepcopy

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import Memlet, data, dtypes, subsets
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.transformation.passes.analysis import FindSingleUseData
from dace.transformation.passes.length_one_array_scalar_conversion import (
    ConvertScalarsToLengthOneArrays,
    descriptor_is_read,
)


def device_written_scalars_to_arrays(sdfg: SDFG) -> bool:
    """A kernel takes a scalar by value, so one that a kernel writes becomes a length-1 array. Returns whether any did."""
    names = OrderedSet(
        name for name in helpers.data_written_by_device_code(sdfg) if isinstance(sdfg.arrays[name], data.Scalar)
    )
    if names:
        opaque = [name for name in names if isinstance(sdfg.arrays[name].dtype, dtypes.opaque)]
        if opaque:
            raise NotImplementedError(f"kernels cannot write the opaque scalars {opaque}")
        ConvertScalarsToLengthOneArrays(recursive=False, preserve_abi=True, filter=names).apply_pass(sdfg, {})
    return bool(names)


def stage_on_host(sdfg: SDFG, state: SDFGState, edge: MultiConnectorEdge) -> None:
    """Copies the element that ``edge`` reads into a host scalar, which the edge's destination reads in its place."""
    name, desc = sdfg.add_scalar(
        f"host_{edge.dst_conn}",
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
    read the new value. If anything else reads ``s``, it would miss the copy when the map has no iteration."""
    single_use = FindSingleUseData().apply_pass(sdfg, {})[sdfg]
    for state in sdfg.states():
        for access in list(state.data_nodes()):
            if state.in_degree(access) != 1 or state.out_degree(access) != 1 or access.desc(sdfg).total_size != 1:
                continue
            if access.data not in single_use or not access.desc(sdfg).transient:
                continue
            (copy,), (read,) = state.in_edges(access), state.out_edges(access)
            if (
                not isinstance(copy.src, nodes.AccessNode)
                or isinstance(copy.src.desc(sdfg), data.Stream)  # each read pops
                or copy.data.get_src_subset(copy, state) is None
                or not isinstance(read.dst, nodes.MapEntry)
                or not (read.dst_conn or "").startswith("IN_")
                or isinstance(access.desc(sdfg), data.View)
                or any(
                    node.data == copy.src.data and node is not copy.src and node.has_writes(state)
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
            and descriptor_is_read(node.sdfg, name)
        ):
            stage_on_host(sdfg, state, edge)
            inner.storage = dtypes.StorageType.Default


def overlapping_connectors(state: SDFGState, node: nodes.NestedSDFG) -> OrderedSet[str]:
    """The connectors of ``node`` that take one container of which ``node`` writes a part through another connector, unless
    both name it alike and the parts are disjoint."""
    bound: dict[str, tuple[str, Memlet]] = {}
    for edge in state.all_edges(node):
        if edge.data.is_empty():
            continue
        connector, access = (edge.dst_conn, edge.src) if edge.dst is node else (edge.src_conn, edge.dst)
        origin = sdutil.get_last_view_node(state, access) or access if isinstance(access, nodes.AccessNode) else None
        bound[connector] = (origin.data if origin else edge.data.data, edge.data)
    found: OrderedSet[str] = OrderedSet()
    for written in node.out_connectors:
        container, memlet = bound[written]
        for other, (other_container, taken) in bound.items():
            if other == written or other_container != container:
                continue
            if taken.data != memlet.data or subsets.intersects(taken.subset, memlet.subset) is not False:
                found |= [written, other]
    return found
