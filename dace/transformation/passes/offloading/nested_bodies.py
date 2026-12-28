# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A nested SDFG at a host level is placed as a level of its own, after the level around it."""

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import data, dtypes
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.sdfg import SDFG, SDFGState, nodes
from dace.transformation.passes.offloading.single_element import stage_on_host


def prepare_body(sdfg: SDFG, state: SDFGState, nsdfg_node: nodes.NestedSDFG) -> None:
    """Stage the device scalars the body reads on the host, then bind its arrays to their outer storage."""
    stage_device_scalar_bindings(sdfg, state, nsdfg_node)
    inherit_binding_storage(sdfg, state, nsdfg_node)


def stage_device_scalar_bindings(sdfg: SDFG, state: SDFGState, nsdfg_node: nodes.NestedSDFG) -> None:
    """Copies a device element bound to a scalar connector that the body reads on the host into a host scalar."""
    body = nsdfg_node.sdfg
    for edge in state.in_edges(nsdfg_node):
        if (
            edge.data.is_empty()
            or edge.dst_conn not in body.arrays
            or not isinstance(body.arrays[edge.dst_conn], data.Scalar)
        ):
            continue
        if sdfg.arrays[edge.data.data].storage not in GPU_RESIDENT_STORAGES:
            continue
        if not helpers.is_read(body, edge.dst_conn, outside_kernels=True):
            continue
        stage_on_host(sdfg, state, edge)
        body.arrays[edge.dst_conn].storage = dtypes.StorageType.Default


def inherit_binding_storage(sdfg: SDFG, state: SDFGState, nsdfg_node: nodes.NestedSDFG) -> None:
    """Gives each inner non-scalar container bound to a connector the storage of the outer array it binds."""
    for edge in state.all_edges(nsdfg_node):
        connector = edge.dst_conn if edge.dst is nsdfg_node else edge.src_conn
        if edge.data.is_empty() or connector is None or connector not in nsdfg_node.sdfg.arrays:
            continue
        inner = nsdfg_node.sdfg.arrays[connector]
        if not isinstance(inner, data.Scalar):
            inner.storage = sdfg.arrays[edge.data.data].storage
