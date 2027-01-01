# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Prepares scalars and single elements that both host code and kernels use."""

from copy import deepcopy

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import Memlet, data, dtypes
from dace.sdfg import SDFG, nodes
from dace.sdfg import utils as sdutil
from dace.transformation.passes.analysis import FindSingleUseData
from dace.transformation.passes.length_one_array_scalar_conversion import (
    ConvertScalarsToLengthOneArrays,
)


def device_scalars_to_arrays(sdfg: SDFG) -> None:
    """Turns a scalar into an array of length 1 if a kernel writes it or if it is stored on the device. A kernel takes a
    scalar by value, so its write would be lost."""
    written = helpers.scalars_written_by_kernels(sdfg)
    names = OrderedSet(
        name
        for name, desc in sdfg.arrays.items()
        if isinstance(desc, data.Scalar) and (name in written or helpers.is_array_stored_on_GPU(sdfg, name))
    )
    if opaque := [name for name in names if isinstance(sdfg.arrays[name].dtype, dtypes.opaque)]:
        raise NotImplementedError(f"the opaque scalars {opaque} cannot be on the device")
    if names:
        ConvertScalarsToLengthOneArrays(recursive=False, preserve_abi=True, filter=names).apply_pass(sdfg, {})


def stage_kernel_ranges_on_host(sdfg: SDFG) -> None:
    """Copies the range of each kernel to the host if it is stored on the device. The host needs the range to launch."""
    for state in sdfg.states():
        for node in state.scope_children()[None]:
            if not isinstance(node, nodes.MapEntry):
                continue
            for edge in sdutil.dynamic_map_inputs(state, node):
                if not helpers.is_array_stored_on_GPU(sdfg, edge.data.data):
                    continue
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


def read_elements_in_kernels(sdfg: SDFG) -> None:
    """Moves the copy of one element into the map that reads it: ``A -> s -> Map`` becomes ``A -> Map -> s``.

    The copy stays outside in these cases:

    * The range of the map uses ``s``.
    * The memlet into ``s`` is empty and copies nothing.
    * The state writes ``A`` or a view of it in another node. The map could read the new value.
    * The index of the element uses a name that the map redefines.
    * ``s`` is an argument or other code uses it. A map without iterations would not write it.
    """
    single_use = FindSingleUseData().apply_pass(sdfg, {})[sdfg]
    for state in sdfg.states():
        for access in list(state.data_nodes()):
            if state.in_degree(access) != 1 or state.out_degree(access) != 1 or access.desc(sdfg).total_size != 1:
                continue
            if access.data not in single_use or not access.desc(sdfg).transient:
                continue
            (copy,), (read,) = state.in_edges(access), state.out_edges(access)
            source = copy.data.get_src_subset(copy, state)
            if (
                not isinstance(copy.src, nodes.AccessNode)
                or isinstance(copy.src.desc(sdfg), data.Stream)  # each iteration would pop
                or source is None
                or not isinstance(read.dst, nodes.MapEntry)
                or not (read.dst_conn or "").startswith("IN_")
                or isinstance(access.desc(sdfg), data.View)
                or source.free_symbols & OrderedSet(read.dst.map.params)
            ):
                continue
            origin = sdutil.get_last_view_node(state, copy.src) or copy.src
            aliases = helpers.with_views(state, OrderedSet([origin.data]))
            if any(
                node.data in aliases and node is not copy.src and node.has_writes(state) for node in state.data_nodes()
            ):
                continue
            entry, out_conn = read.dst, "OUT_" + read.dst_conn[len("IN_") :]
            element = Memlet(data=copy.src.data, subset=source)
            readers = list(state.out_edges_by_connector(entry, out_conn))
            for edge in (copy, read, *readers):
                state.remove_edge(edge)
            access.desc(sdfg).storage = dtypes.StorageType.Default  # kernels have no host memory
            state.add_edge(copy.src, copy.src_conn, entry, read.dst_conn, element)
            state.add_edge(entry, out_conn, access, None, deepcopy(element))
            for edge in readers:
                state.add_edge(access, None, edge.dst, edge.dst_conn, edge.data)
