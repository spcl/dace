# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for cuBLAS zero-extent GEMV and multi-reduction block collectives in one GPU kernel."""

import dace
from dace import dtypes
from dace.libraries.blas.nodes.gemv import Gemv
from dace.libraries.standard.nodes.reduce import Reduce
from dace.transformation.passes.finalize.finalize import canonicalize_set_fast_implementations


def test_cublas_gemv_zero_contracted_dim_guards_output():
    """cuBLAS gemv returns without touching y when the contracted dimension is 0 (cholesky iteration j == 0).
    The expansion must zero (via gpuMemsetAsync when beta == 0 and contiguous) or scale y instead."""
    m = dace.symbol("m", dtype=dace.int64)
    k = dace.symbol("k", dtype=dace.int64)
    sdfg = dace.SDFG("gemv_zero_k")
    sdfg.add_array("A", [m, k], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("x", [k], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("y", [m], dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state(is_start_block=True)
    node = Gemv("gemv", alpha=1.0, beta=0.0)
    node.implementation = "cuBLAS"
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_A", dace.Memlet("A[0:m, 0:k]"))
    state.add_edge(state.add_read("x"), None, node, "_x", dace.Memlet("x[0:k]"))
    state.add_edge(node, "_y", state.add_write("y"), None, dace.Memlet("y[0:m]"))

    sdfg.expand_library_nodes()
    code = "\n".join(c.clean_code for c in sdfg.generate_code())
    assert "if ((k) <= 0)" in code
    assert "gpuMemsetAsync" in code


def test_multiple_block_reduces_in_one_gpu_kernel_all_select_block_collective():
    """Two Reduce(identity=None) nodes in the same GPU_Device kernel (comet_int4_gemm OwnerAxesToThreads) must not
    deadlock each other into ``pure`` when set_fast_implementations temporarily assigns ``pure`` before
    select_implementation runs."""
    n = dace.symbol("n", dtype=dace.int64, positive=True)
    sdfg = dace.SDFG("two_block_reduces")
    sdfg.add_array("p0", [256], dace.int32, storage=dtypes.StorageType.GPU_Shared, transient=True)
    sdfg.add_array("p1", [256], dace.int32, storage=dtypes.StorageType.GPU_Shared, transient=True)
    sdfg.add_array("o0", [n], dace.int32, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("o1", [n], dace.int32, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state(is_start_block=True)

    gme, gmx = state.add_map("kernel", {"i": "0:n"}, schedule=dtypes.ScheduleType.GPU_Device)
    lme, lmx = state.add_map("lanes", {"__lane": "0:256"}, schedule=dtypes.ScheduleType.GPU_ThreadBlock)
    state.add_nedge(gme, lme, dace.Memlet())
    t0 = state.add_tasklet("init0", {}, {"v"}, "v = __lane")
    t1 = state.add_tasklet("init1", {}, {"v"}, "v = __lane * 2")
    state.add_nedge(lme, t0, dace.Memlet())
    state.add_nedge(lme, t1, dace.Memlet())
    p0 = state.add_access("p0")
    p1 = state.add_access("p1")
    state.add_memlet_path(t0, lmx, p0, src_conn="v", memlet=dace.Memlet("p0[__lane]"))
    state.add_memlet_path(t1, lmx, p1, src_conn="v", memlet=dace.Memlet("p1[__lane]"))

    r0 = state.add_reduce("lambda a, b: a + b", None, None)
    r1 = state.add_reduce("lambda a, b: a + b", None, None)
    state.add_edge(p0, None, r0, "_in", dace.Memlet("p0[0:256]"))
    state.add_edge(p1, None, r1, "_in", dace.Memlet("p1[0:256]"))
    state.add_memlet_path(r0, gmx, state.add_write("o0"), src_conn="_out", memlet=dace.Memlet("o0[i]"))
    state.add_memlet_path(r1, gmx, state.add_write("o1"), src_conn="_out", memlet=dace.Memlet("o1[i]"))

    canonicalize_set_fast_implementations(sdfg, dtypes.DeviceType.GPU)
    assert r0.implementation == "CUDA (block strided)"
    assert r1.implementation == "CUDA (block strided)"
