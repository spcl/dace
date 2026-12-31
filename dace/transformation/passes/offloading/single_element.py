# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Single-element containers: which form each takes across the host/device boundary, and where its copy happens."""

from copy import deepcopy

import networkx as nx
from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import Memlet, data, dtypes
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.transformation.passes.analysis import FindSingleUseData
from dace.transformation.passes.length_one_array_scalar_conversion import (
    ConvertScalarsToLengthOneArrays,
)


def device_scalars_to_arrays(sdfg: SDFG) -> None:
    """A kernel takes a scalar by value, so one that a kernel writes, or that the caller stored on the device, becomes a
    length-1 array, which can be copied."""
    written = helpers.data_written_by_device_code(sdfg)
    names = OrderedSet(
        name
        for name, desc in sdfg.arrays.items()
        if isinstance(desc, data.Scalar) and (name in written or helpers.is_array_stored_on_GPU(sdfg, name))
    )
    if names:
        opaque = [name for name in names if isinstance(sdfg.arrays[name].dtype, dtypes.opaque)]
        if opaque:
            raise NotImplementedError(f"kernels cannot write the opaque scalars {opaque}")
        ConvertScalarsToLengthOneArrays(recursive=False, preserve_abi=True, filter=names).apply_pass(sdfg, {})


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

    Not for a dynamic input of the map or for an edge that only orders. If the state writes ``A`` again, the kernel
    may read the new value (:func:`reads_before_writes`). If anything else reads ``s``, it would miss the copy when the
    map has no iteration."""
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
                or not reads_before_writes(state, copy.src, read.dst)
            ):
                continue
            entry, out_conn = read.dst, "OUT_" + read.dst_conn[len("IN_") :]
            element = Memlet(data=copy.src.data, subset=copy.data.get_src_subset(copy, state))
            readers = list(state.out_edges_by_connector(entry, out_conn))
            for edge in (copy, read, *readers):
                state.remove_edge(edge)
            access.desc(sdfg).storage = dtypes.StorageType.Default  # host memory does not exist in a kernel
            state.add_edge(copy.src, copy.src_conn, entry, read.dst_conn, element)
            state.add_edge(entry, out_conn, access, None, deepcopy(element))
            for edge in readers:
                state.add_edge(access, None, edge.dst, edge.dst_conn, edge.data)


def reads_before_writes(state: SDFGState, source: nodes.AccessNode, entry: nodes.MapEntry) -> bool:
    """The map of ``entry`` reads the value that ``source`` holds: the state writes the container nowhere else, or
    the map runs one tasklet once and every other write comes after it."""
    writes = [
        node
        for node in state.data_nodes()
        if node.data == source.data and node is not source and node.has_writes(state)
    ]
    body = state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes()
    once = entry.map.range.num_elements() == 1 and len(body) == 1
    return not writes or (once and all(nx.has_path(state.nx, entry, write) for write in writes))
