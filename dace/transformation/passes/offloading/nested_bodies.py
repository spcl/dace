# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Binds the data of a nested SDFG that is host code to where the outer SDFG keeps it."""

from copy import deepcopy

from dace import Memlet, data, dtypes
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.optionals import required
from dace.sdfg import SDFG, nodes
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import SDFGState, is_read
from dace.transformation.passes.offloading.offloading_helpers import is_scalar


def stage_device_scalar_bindings(sdfg: SDFG, state: SDFGState, nsdfg_node: nodes.NestedSDFG) -> None:
    """Materialize on the host a device element bound to a scalar connector that host code reads.

    Scalar connectors name one element by reference and have no copy-back; staging the element at the
    binding site gives host code valid memory. Inputs only, and only when read outside a kernel. The copy
    goes on the outermost one-element edge of the binding path, with a fresh memlet and a host path to
    the connector through the same scopes; the old path is removed up to the first connector still read.
    """
    for edge in list(state.in_edges(nsdfg_node)):
        if edge.data is None or edge.data.is_empty() or edge.dst_conn is None:
            continue
        body = nsdfg_node.sdfg
        if edge.dst_conn not in body.arrays or not is_scalar(edge.dst_conn, body):
            continue
        if required(sdfg.arrays[required(edge.data.data)]).storage not in GPU_RESIDENT_STORAGES:
            continue
        if not read_outside_a_kernel(body, edge.dst_conn):
            continue
        desc = body.arrays[edge.dst_conn]
        host_name, host_desc = sdfg.add_scalar(
            f"{edge.dst_conn}_host",
            desc.dtype,
            transient=True,
            storage=dtypes.StorageType.Default,
            find_new_name=True,
        )
        staged = state.add_access(host_name)
        path = state.memlet_path(edge)
        # Memlets only widen outward, so the one-element edges are a suffix of the path.
        top = len(path) - 1
        while top > 0 and path[top - 1].data.num_elements() == 1:
            top -= 1
        # Stage from the path's own source/connector (a second access node would be orphaned) with a
        # fresh memlet: the outer edge's volume counts map iterations, while the copy reads once.
        element = Memlet(data=path[top].data.data, subset=deepcopy(path[top].data.subset))
        state.add_edge(path[top].src, path[top].src_conn, staged, None, element)
        state.add_memlet_path(
            staged,
            *(step.dst for step in path[top:-1]),
            nsdfg_node,
            dst_conn=edge.dst_conn,
            memlet=Memlet.from_array(host_name, sdfg.arrays[host_name]),
        )
        state.remove_memlet_path(edge, remove_orphans=True)


def read_outside_a_kernel(sdfg: SDFG, name: str) -> bool:
    """True if ``name`` is read anywhere in ``sdfg`` that a device schedule does not cover."""
    for nested in sdfg.all_sdfgs_recursive():
        for state in nested.states():
            for node in state.data_nodes():
                if node.data == name and is_read(state, node) and not is_devicelevel_gpu(nested, state, node):
                    return True
        for edge in nested.all_interstate_edges():
            if name in edge.data.used_arrays(nested.arrays):
                return True
        # A branch or loop condition names a scalar bare, so it reaches no memlet.
        if any(
            name in region.used_symbols(all_symbols=False, with_contents=False)
            for region in nested.all_control_flow_regions()
        ):
            return True
    return False


def inherit_binding_storage(sdfg: SDFG, state: SDFGState, nsdfg_node: nodes.NestedSDFG) -> None:
    """Bind inner descriptors to their outer storage: the body reads these as starting locations."""
    for edge in state.in_edges(nsdfg_node) + state.out_edges(nsdfg_node):
        if edge.data is None or edge.data.is_empty():
            continue
        connector = edge.dst_conn if edge.dst is nsdfg_node else edge.src_conn
        if connector is None or connector not in nsdfg_node.sdfg.arrays:
            continue
        inner = nsdfg_node.sdfg.arrays[connector]
        # Arrays only: a scalar connector binds one element by reference and has no own storage, so
        # giving it device storage makes host reads of it invalid.
        if isinstance(inner, data.Scalar):
            continue
        inner.storage = required(sdfg.arrays[required(edge.data.data)]).storage
