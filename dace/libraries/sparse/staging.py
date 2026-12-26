# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What the CSR vendor expansions share: operand checks and the copy of host operands to the device."""

from copy import deepcopy as dc

import dace
from dace import SDFG, SDFGState, dtypes, nodes
from dace.libraries.blas import blas_helpers
from dace.libraries.standard.helper import free_parameters
from dace.symbolic import symstr

CONNECTORS = ("_a_rows", "_a_cols", "_a_vals", "_b", "_c")


def require_contiguous(node: nodes.LibraryNode, *vectors: blas_helpers.Operand) -> None:
    """The vendor sparse libraries read a dense vector as one run of memory."""
    for vector in vectors:
        if vector.strides[-1] != 1:
            raise ValueError(f"{node.label}: a vendor sparse library needs a contiguous vector, got {vector.strides}")


def needs_copy(*operands: blas_helpers.Operand) -> bool:
    """Whether an operand lives where the device library cannot read it."""
    return any(o.desc.storage not in (dace.StorageType.GPU_Global, dace.StorageType.CPU_Pinned) for o in operands)


def needs_initial_copy(node: nodes.LibraryNode, state: SDFGState) -> bool:
    """Whether ``_cin`` carries initial output values from a different location than ``_c``."""
    return "_cin" in node.in_connectors and not blas_helpers.same_memory(node, state, "_cin", "_c")


def add_copy_map(
    nsdfg: SDFG,
    state: SDFGState,
    label: str,
    src: str,
    dst: str,
    schedule: dtypes.ScheduleType = dtypes.ScheduleType.Default,
) -> None:
    """Elementwise copy of ``src`` into ``dst`` across arbitrary strides."""
    shape = nsdfg.arrays[dst].shape
    params = free_parameters([f"__sp{d}" for d in range(len(shape))], nsdfg.arrays.values())
    index = ", ".join(params)
    state.add_mapped_tasklet(
        label,
        {p: f"0:{symstr(extent)}" for p, extent in zip(params, shape)},
        {"val": dace.Memlet(f"{src}[{index}]")},
        "out = val",
        {"out": dace.Memlet(f"{dst}[{index}]")},
        schedule=schedule,
        external_edges=True,
    )


def with_initial_c(
    node: nodes.LibraryNode, state: SDFGState, sdfg: SDFG, tasklet: nodes.Tasklet, gpu: bool = False
) -> SDFG:
    """Wraps an in-place vendor tasklet so a distinct ``_cin`` is copied into ``_c`` before the call."""
    nsdfg = blas_helpers.connector_sdfg(node, state, sdfg)
    copy_state = nsdfg.add_state(f"{node.label}_copy_cin", is_start_block=True)
    schedule = dtypes.ScheduleType.GPU_Device if gpu else dtypes.ScheduleType.Default
    add_copy_map(nsdfg, copy_state, f"{node.label}_copy_cin", "_cin", "_c", schedule=schedule)
    call_state = nsdfg.add_state_after(copy_state, f"{node.label}_call")
    # Connectors use the ``_conn`` prefix so none shadow the nested SDFG's array names.
    in_conns = {f"_conn{k}": dtypes.pointer(nsdfg.arrays[k].dtype) for k in CONNECTORS[:4]}
    in_conns["_conn_c_before"] = dtypes.pointer(nsdfg.arrays["_c"].dtype)
    tasklet.in_connectors = in_conns
    tasklet.out_connectors = {"_conn_c": dtypes.pointer(nsdfg.arrays["_c"].dtype)}
    call_state.add_node(tasklet)
    for conn in CONNECTORS[:4]:
        call_state.add_edge(
            call_state.add_read(conn), None, tasklet, f"_conn{conn}", dace.Memlet.from_array(conn, nsdfg.arrays[conn])
        )
    call_state.add_edge(
        call_state.add_read("_c"), None, tasklet, "_conn_c_before", dace.Memlet.from_array("_c", nsdfg.arrays["_c"])
    )
    call_state.add_edge(
        tasklet, "_conn_c", call_state.add_write("_c"), None, dace.Memlet.from_array("_c", nsdfg.arrays["_c"])
    )
    return nsdfg


def stage_on_device(node: nodes.LibraryNode, state: SDFGState, sdfg: SDFG, tasklet: nodes.Tasklet) -> SDFG:
    """A nested SDFG that copies each operand of ``node`` to the device, runs ``tasklet`` on the copies (its
    connectors are the node's with the prefix ``_conn``) and copies the result back. A node with a ``_cin`` starts the
    result from it."""
    nsdfg = blas_helpers.connector_sdfg(node, state, sdfg)
    start_state = None
    cin_source = "_cin"
    if "_cin" in node.in_connectors:
        cin_desc = nsdfg.arrays["_cin"]
        c_desc = nsdfg.arrays["_c"]
        if cin_desc.strides != c_desc.strides or cin_desc.storage != c_desc.storage:
            # Stage a differently strided _cin into a buffer matching _c's layout before device transfer.
            cin_on_gpu = cin_desc.storage == dtypes.StorageType.GPU_Global
            staged = dc(c_desc)
            staged.transient = True
            staged.lifetime = dtypes.AllocationLifetime.Automatic
            staged.storage = dtypes.StorageType.GPU_Global if cin_on_gpu else dtypes.StorageType.Default
            nsdfg.add_datadesc("_cin_staged", staged)
            start_state = nsdfg.add_state(f"{node.label}_stage_cin", is_start_block=True)
            schedule = dtypes.ScheduleType.GPU_Device if cin_on_gpu else dtypes.ScheduleType.Default
            add_copy_map(nsdfg, start_state, f"{node.label}_stage_cin", "_cin", "_cin_staged", schedule=schedule)
            cin_source = "_cin_staged"
    nstate = (
        nsdfg.add_state(f"{node.label}_device", is_start_block=True)
        if start_state is None
        else nsdfg.add_state_after(start_state, f"{node.label}_device")
    )
    tasklet.in_connectors = {f"_conn{k}": dtypes.pointer(nsdfg.arrays[k].dtype) for k in tasklet.in_connectors}
    tasklet.out_connectors = {f"_conn{k}": dtypes.pointer(nsdfg.arrays[k].dtype) for k in tasklet.out_connectors}
    nstate.add_node(tasklet)
    device = {}
    for conn in CONNECTORS:
        desc = dc(nsdfg.arrays[conn])
        desc.lifetime = dtypes.AllocationLifetime.Automatic
        desc.transient = True
        desc.storage = dace.StorageType.GPU_Global
        nsdfg.add_datadesc(f"{conn}_gpu", desc)
        device[conn] = nstate.add_access(f"{conn}_gpu")
    for conn in CONNECTORS[:4]:
        nstate.add_nedge(nstate.add_read(conn), device[conn], dace.Memlet.from_array(conn, nsdfg.arrays[conn]))
        nstate.add_edge(
            device[conn], None, tasklet, f"_conn{conn}", dace.Memlet.from_array(f"{conn}_gpu", nsdfg.arrays[conn])
        )
    nstate.add_edge(tasklet, "_conn_c", device["_c"], None, dace.Memlet.from_array("_c_gpu", nsdfg.arrays["_c"]))
    nstate.add_nedge(device["_c"], nstate.add_write("_c"), dace.Memlet.from_array("_c", nsdfg.arrays["_c"]))
    if "_cin" in node.in_connectors:
        # cuSPARSE accumulates beta * C in place, so C starts from the input values
        start = nstate.add_access("_c_gpu")
        nstate.add_nedge(
            nstate.add_read(cin_source), start, dace.Memlet.from_array(cin_source, nsdfg.arrays[cin_source])
        )
        nstate.add_edge(start, None, tasklet, "_conn_cin", dace.Memlet.from_array("_c_gpu", nsdfg.arrays["_c"]))
    return nsdfg
