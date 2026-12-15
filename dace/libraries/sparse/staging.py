# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What the CSR vendor expansions share: operand checks and the copy of host operands to the device."""

from copy import deepcopy as dc

import dace
from dace import SDFG, SDFGState, dtypes, nodes
from dace.libraries.blas import blas_helpers

CONNECTORS = ("_a_rows", "_a_cols", "_a_vals", "_b", "_c")


def require_contiguous(node: nodes.LibraryNode, *vectors: blas_helpers.Operand) -> None:
    """The vendor sparse libraries read a dense vector as one run of memory."""
    for vector in vectors:
        if vector.strides[-1] != 1:
            raise ValueError(f"{node.label}: a vendor sparse library needs a contiguous vector, got {vector.strides}")


def needs_copy(*operands: blas_helpers.Operand) -> bool:
    """Whether an operand lives where the device library cannot read it."""
    return any(o.desc.storage not in (dace.StorageType.GPU_Global, dace.StorageType.CPU_Pinned) for o in operands)


def stage_on_device(node: nodes.LibraryNode, state: SDFGState, sdfg: SDFG, tasklet: nodes.Tasklet) -> SDFG:
    """A nested SDFG that copies each operand of ``node`` to the device, runs ``tasklet`` on the copies (its
    connectors are the node's with the prefix ``_conn``) and copies the result back. A node with a ``_cin`` starts the
    result from it."""
    nsdfg = blas_helpers.connector_sdfg(node, state, sdfg)
    nstate = nsdfg.add_state()
    tasklet.in_connectors = {f"_conn{k}": None for k in tasklet.in_connectors}
    tasklet.out_connectors = {f"_conn{k}": None for k in tasklet.out_connectors}
    nstate.add_node(tasklet)
    device = {}
    for conn in CONNECTORS:
        desc = dc(nsdfg.arrays[conn])
        desc.lifetime = dtypes.AllocationLifetime.Scope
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
        nstate.add_nedge(nstate.add_read("_cin"), start, dace.Memlet.from_array("_cin", nsdfg.arrays["_cin"]))
        nstate.add_edge(start, None, tasklet, "_conn_cin", dace.Memlet.from_array("_c_gpu", nsdfg.arrays["_c"]))
    return nsdfg
