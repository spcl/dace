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
