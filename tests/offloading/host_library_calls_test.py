# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A map around library calls no kernel can run stays on the host whole, as in the CPU form (quatrex_rgf's energy map);
one around a call a kernel can run is that kernel (polybench doitgen's matrix-vector product per ``(r, q)``); one
around a call that grows with the problem issues it on the device per iteration (QE vexx's FFT per band block)."""

import numpy as np
import pytest

import dace
from dace.libraries.fft.nodes.fft import FFT
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.offloading.offload_to_accelerator import OffloadToAccelerator

N = dace.symbol("N")
BS = 8
NR, NQ, NP = (dace.symbol(s) for s in ("NR", "NQ", "NP"))
NB, NX, NY = (dace.symbol(s) for s in ("NB", "NX", "NY"))


@dace.program
def inverse_products(A: dace.float64[N, BS, BS], B: dace.float64[N, BS, BS], C: dace.float64[N, BS, BS]):
    for i in dace.map[0:N]:
        C[i] = np.linalg.inv(A[i]) @ B[i]


@dace.program
def doitgen_rows(A: dace.float64[NR, NQ, NP], C4: dace.float64[NP, NP]):
    for r, q in dace.map[0:NR, 0:NQ]:
        A[r, q, :] = A[r, q, :] @ C4


@dace.program
def plane_ffts(X: dace.complex128[NB, NX, NY], Y: dace.complex128[NB, NX, NY]):
    for b in dace.map[0:NB]:
        Y[b] = np.fft.fftn(X[b])


def gpu_final(name: str, program=inverse_products) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = name
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu", validate=True)
    return sdfg


def outer_maps(sdfg: dace.SDFG) -> list[nodes.MapEntry]:
    return [n for s in sdfg.states() for n in s.nodes() if isinstance(n, nodes.MapEntry) and s.entry_node(n) is None]


def test_a_map_around_an_inverse_is_a_kernel():
    sdfg = gpu_final("host_library_calls_structure")
    libraries = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.LibraryNode)]

    # The inverse has an in-kernel thread-block lowering, so the map is a kernel and no host library call remains
    assert [m.map.schedule for m in outer_maps(sdfg)] == [dace.ScheduleType.GPU_Device]
    assert not {n.implementation for n in libraries} & {"OpenBLAS", "MKL", "cuSolverDn", "hipSolverDn"}


# Reproducer: on V100 the block inverse shared its kernel with an 8x8 Gemm pinned to ``pure``, which every lane reran,
# zeroing and accumulating C over each other (ault V100, host_library_calls 924645)
def test_a_block_collective_never_shares_a_kernel_with_a_node_every_lane_reruns():
    sdfg = gpu_final("host_library_calls_lanes")
    implementations = {
        type(n).__name__: n.implementation
        for n, parent in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.LibraryNode)
    }
    assert not (implementations.get("Inv") == "CUDA (block)" and implementations.get("Gemm") == "pure")


@pytest.mark.gpu
def test_a_map_around_an_inverse_computes_what_numpy_computes():
    import cupy

    rng = np.random.default_rng(0)
    n = 5
    A = rng.random((n, BS, BS)) + BS * np.eye(BS)
    B = rng.random((n, BS, BS))
    C = cupy.zeros((n, BS, BS))
    gpu_final("host_library_calls_numerics")(A=cupy.asarray(A), B=cupy.asarray(B), C=C, N=n)
    assert np.allclose(cupy.asnumpy(C), np.linalg.inv(A) @ B)


def test_a_map_around_a_matrix_vector_product_is_a_kernel():
    sdfg = gpu_final("doitgen_rows_structure", doitgen_rows)
    libraries = [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.LibraryNode)]

    assert [m.map.schedule for m in outer_maps(sdfg)] == [dace.ScheduleType.GPU_Device]
    assert libraries and not {n.implementation for n in libraries} & {"cuBLAS", "hipBLAS", "rocBLAS", "OpenBLAS"}


@pytest.mark.gpu
def test_a_kernel_around_a_matrix_vector_product_computes_what_numpy_computes():
    import cupy

    rng = np.random.default_rng(0)
    A, C4 = rng.random((3, 4, 5)), rng.random((5, 5))
    out = cupy.asarray(A)
    gpu_final("doitgen_rows_numerics", doitgen_rows)(A=out, C4=cupy.asarray(C4), NR=3, NQ=4, NP=5)
    np.testing.assert_allclose(cupy.asnumpy(out), A @ C4, rtol=1e-13)


# Reproducer: OffloadToAccelerator: only a map around fixed-size calls no kernel can run stays host code (ef883dd0b7)
def test_a_map_around_a_problem_sized_fft_calls_it_on_the_device():
    sdfg = gpu_final("plane_ffts_structure", plane_ffts)
    ffts = [(n, parent) for n, parent in sdfg.all_nodes_recursive() if isinstance(n, FFT)]

    # A 2-D transform has no in-kernel lowering; its NX x NY operands make it a device-wide call per plane, not
    # host code with host copies of X and Y
    assert ffts
    for node, state in ffts:
        operands = [state.sdfg.arrays[e.data.data] for e in state.all_edges(node) if not e.data.is_empty()]
        assert all(desc.storage == dace.StorageType.GPU_Global for desc in operands), node.label
    assert dace.ScheduleType.CPU_Multicore not in [m.map.schedule for m in outer_maps(sdfg)]


@pytest.mark.gpu
# Reproducer: OffloadToAccelerator: only a map around fixed-size calls no kernel can run stays host code (ef883dd0b7)
def test_a_map_around_a_problem_sized_fft_computes_what_numpy_computes():
    import cupy

    rng = np.random.default_rng(0)
    X = rng.random((3, 4, 6)) + 1j * rng.random((3, 4, 6))
    Y = cupy.zeros((3, 4, 6), dtype=np.complex128)
    gpu_final("plane_ffts_numerics", plane_ffts)(X=cupy.asarray(X), Y=Y, NB=3, NX=4, NY=6)
    np.testing.assert_allclose(cupy.asnumpy(Y), np.fft.fftn(X, axes=(1, 2)), rtol=1e-12, atol=1e-12)


@dace.program
def two_plane_ffts(X: dace.complex128[2, 4, 6], Y: dace.complex128[2, 4, 6]):
    for b in dace.map[0:2]:
        Y[b] = np.fft.fftn(X[b])


# Reproducer (never remove): a map kept on the host whole shared its state with a host map that launches a kernel. They
# fused, and the FFT on the host read device memory, OffloadToAccelerator (4c93428a96)
def test_a_map_kept_on_the_host_shares_no_state_with_one_that_launches_kernels():
    sdfg = two_plane_ffts.to_sdfg(simplify=True)
    for name in "AB":
        sdfg.add_array(name, [2, N], dace.float64)
    sdfg.add_array("D", [4], dace.float64)
    state = next(state for state in sdfg.states() if any(isinstance(node, FFT) for node in state.nodes()))
    launch, launch_exit = state.add_map("launch", {"i": "0:2"})
    kernel, kernel_exit = state.add_map("kernel", {"j": "0:N"})
    bump = state.add_tasklet("bump", {"x"}, {"y"}, "y = x + 1")
    state.add_memlet_path(state.add_read("A"), launch, kernel, bump, dst_conn="x", memlet=dace.Memlet("A[i, j]"))
    state.add_memlet_path(
        bump, kernel_exit, launch_exit, state.add_write("B"), src_conn="y", memlet=dace.Memlet("B[i, j]")
    )
    # Host work on what the kernel reads: it is wrapped into a kernel, and then maps are fused
    double = state.add_tasklet("double", {"x"}, {"y"}, "y = 2 * x")
    state.add_edge(state.add_read("A"), None, double, "x", dace.Memlet("A[0, 0]"))
    state.add_edge(double, "y", state.add_write("D"), None, dace.Memlet("D[0]"))
    sdfg.validate()

    OffloadToAccelerator(host_maps=["launch"]).apply_pass(sdfg, {})
    sdfg.validate()

    ((fft, state),) = [(n, parent) for n, parent in sdfg.all_nodes_recursive() if isinstance(n, FFT)]
    assert fft.schedule == dace.ScheduleType.Sequential
    operands = [state.memlet_path(e)[0].data.data for e in state.all_edges(fft) if not e.data.is_empty()]
    operands += [node.data for node in state.data_nodes()]
    assert all(state.sdfg.arrays[name].storage != dace.StorageType.GPU_Global for name in operands), operands


if __name__ == "__main__":
    test_a_map_kept_on_the_host_shares_no_state_with_one_that_launches_kernels()
    test_a_map_around_an_inverse_is_a_kernel()
    test_a_block_collective_never_shares_a_kernel_with_a_node_every_lane_reruns()
    test_a_map_around_an_inverse_computes_what_numpy_computes()
    test_a_map_around_a_matrix_vector_product_is_a_kernel()
    test_a_kernel_around_a_matrix_vector_product_computes_what_numpy_computes()
    test_a_map_around_a_problem_sized_fft_calls_it_on_the_device()
    test_a_map_around_a_problem_sized_fft_computes_what_numpy_computes()
