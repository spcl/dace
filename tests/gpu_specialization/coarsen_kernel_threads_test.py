# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""CoarsenKernelThreads gives every thread of a kernel several consecutive elements of one axis.

The structural checks need no GPU; the numeric one runs on the device, at sizes the factor does not divide.
"""

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.sdfg.propagation import propagate_memlets_sdfg
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.gpu_specialization.coarsen_kernel_threads import CoarsenKernelThreads
from dace.transformation.passes.gpu_specialization.gpu_specialization_pipeline import GPUSpecializationOptions

M, N = (dace.symbol(s) for s in "MN")


@dace.program
def scaled_columns(w: dace.float64[N], A: dace.float64[M, N], B: dace.float64[M, N]):
    for i, j in dace.map[0:M, 0:N]:
        B[i, j] = w[j] * A[i, j]


def canonical_gpu(name: str) -> dace.SDFG:
    sdfg = scaled_columns.to_sdfg(simplify=True)
    sdfg.name = name
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    # The pass under test takes the kernel as the offload leaves it, without the coalesced tiling or vector words.
    finalize_for_target(sdfg, "gpu", gpu=GPUSpecializationOptions(auto_specialize=False, coarsen_factor=1))
    return sdfg


def kernel_axes(sdfg: dace.SDFG) -> list[str]:
    """The parameters of the one kernel, outermost first: canonicalization names them, so the tests read them."""
    (kernel,) = [
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.GPU_Device
    ]
    return kernel.map.params


def test_the_outer_axis_becomes_a_serial_loop_of_each_thread():
    """By default the outermost parameter (not threadIdx.x) is tiled; the grid keeps the launch properties and the
    tile is a Sequential map."""
    sdfg = canonical_gpu("coarsen_default")
    (kernel,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    outer, inner = kernel_axes(sdfg)
    kernel.map.instrument = dtypes.InstrumentationType.GPU_Events
    block = list(kernel.map.gpu_block_size or [])
    assert CoarsenKernelThreads(factor=4).apply_pass(sdfg, {}) == {kernel.map.label: {outer: 4}}
    entries = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    grid = next(e for e in entries if e.map.schedule == dtypes.ScheduleType.GPU_Device)
    tile = next(e for e in entries if e.map.params == [outer])
    assert grid.map.params == [f"c_{outer}", inner] and str(grid.map.range[0][2]) == "4"
    assert tile.map.schedule == dtypes.ScheduleType.Sequential
    assert list(grid.map.gpu_block_size or []) == block
    assert grid.map.instrument == dtypes.InstrumentationType.GPU_Events
    assert tile.map.instrument == dtypes.InstrumentationType.No_Instrumentation
    sdfg.validate()


def test_a_named_parameter_is_coarsened_and_factor_one_changes_nothing():
    sdfg = canonical_gpu("coarsen_named")
    inner = kernel_axes(sdfg)[-1]
    assert CoarsenKernelThreads(factor=1).apply_pass(sdfg, {}) is None
    with pytest.raises(ValueError, match=r"coarsened no kernel along \['x'\]"):
        CoarsenKernelThreads(factor=4, parameter="x").apply_pass(sdfg, {})
    assert list(CoarsenKernelThreads(factor=4, parameter=inner).apply_pass(sdfg, {}).values()) == [{inner: 4}]


def test_named_factors_on_a_kernel_finalize_tiled_into_thread_blocks_raise():
    # Reproducer: after finalize_for_target the kernel map is g_i, g_j with a t_* thread-block map, so factors naming
    # i matched nothing and the pass returned None; a Beverin coarsening sweep ran the default kernel throughout.
    sdfg = scaled_columns.to_sdfg(simplify=True)
    sdfg.name = "coarsen_block_tiled"
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu", gpu=GPUSpecializationOptions(auto_specialize=False))
    with pytest.raises(ValueError, match="already tiled into thread blocks"):
        CoarsenKernelThreads(factors={"i": 4}).apply_pass(sdfg, {})
    assert CoarsenKernelThreads(factor=4).apply_pass(sdfg, {}) is None  # unnamed: a tiled kernel is left alone


def test_named_factors_on_a_vectorized_kernel_raise():
    # Reproducer: finalize_for_target gave each thread a 2-element word of j (AutoSpecializeKernels); coarsening i by 6
    # afterwards tiled the stepped map, and the run failed with cudaErrorIllegalAddress on an RTX 3090.
    sdfg = scaled_columns.to_sdfg(simplify=True)
    sdfg.name = "coarsen_vectorized"
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    with pytest.raises(ValueError, match="already strided per thread"):
        CoarsenKernelThreads(factors={"i": 6}).apply_pass(sdfg, {})
    assert CoarsenKernelThreads(factor=4).apply_pass(sdfg, {}) is None


def test_two_parameters_are_coarsened_into_a_tile_per_thread():
    sdfg = canonical_gpu("coarsen_2d")
    i, j = kernel_axes(sdfg)
    assert list(CoarsenKernelThreads(factors={i: 3, j: 2}).apply_pass(sdfg, {}).values()) == [{i: 3, j: 2}]
    entries = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    grid = next(e for e in entries if e.map.schedule == dtypes.ScheduleType.GPU_Device)
    tile = next(e for e in entries if e.map.schedule == dtypes.ScheduleType.Sequential)
    assert grid.map.params == [f"c_{i}", f"c_{j}"] and tile.map.params == [i, j]
    sdfg.validate()


@dace.program
def species_rows(w: dace.float64[N], A: dace.float64[5, N], B: dace.float64[5, N]):
    for s, j in dace.map[1:6, 0:N]:
        B[s - 1, j] = w[j] * A[s - 1, j]


def test_a_factor_past_a_constant_extent_stays_in_bounds():
    """CloudSC's species axis 1:6 tiled by 64 left ``A[0:64]`` around the grid once its memlets were propagated."""
    sdfg = species_rows.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu", gpu=GPUSpecializationOptions(auto_specialize=False, coarsen_factor=1))
    species = kernel_axes(sdfg)[0]
    applied = CoarsenKernelThreads(factor=64).apply_pass(sdfg, {})
    propagate_memlets_sdfg(sdfg)
    sdfg.validate()
    assert list(applied.values()) == [{species: 5}]


@pytest.mark.gpu
@pytest.mark.parametrize("axis_factors", [{0: 6}, {1: 6}, {0: 6, 1: 2}])
def test_coarsened_kernels_compute_what_numpy_does(axis_factors):
    import cupy as cp

    m, n = 37, 1013
    sdfg = canonical_gpu("coarsen_numeric_" + "_".join(f"{a}{f}" for a, f in axis_factors.items()))
    axes = kernel_axes(sdfg)
    CoarsenKernelThreads(factors={axes[a]: f for a, f in axis_factors.items()}).apply_pass(sdfg, {})
    rng = np.random.default_rng(0)
    w, a = rng.random(n), rng.random((m, n))
    b = cp.zeros((m, n))
    sdfg(w=cp.asarray(w), A=cp.asarray(a), B=b, M=m, N=n)
    np.testing.assert_allclose(cp.asnumpy(b), w * a)


@dace.program
def row_sums(A: dace.float64[N, M], s: dace.float64[N]):
    for i, j in dace.map[0:N, 0:M]:
        s[i] += A[i, j]


@dace.program
def histogram(idx: dace.int64[N], w: dace.float64[N], h: dace.float64[64]):
    for i in dace.map[0:N]:
        h[idx[i]] += w[i]


def kernel_params(program) -> list[str]:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    return [
        p
        for n, s in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.GPU_Device
        for p in n.map.params
    ]


def test_a_scatter_target_sized_by_the_iteration_space_is_not_coarsened():
    """``s[i] += A[i, j]``: ``s`` has as many elements as the kernel has rows, so no block holds a private copy once
    ``N`` is large, and coarsening for one would serialize the kernel (gem: one block of a few working threads)."""
    assert not any(p.startswith("c_") for p in kernel_params(row_sums))


def test_a_scatter_target_of_its_own_size_is_coarsened():
    """``h[idx[i]] += w[i]`` into 64 bins: the block-private copy pays, so the kernel is coarsened for it."""
    assert any(p.startswith("c_") for p in kernel_params(histogram))


if __name__ == "__main__":
    test_a_scatter_target_sized_by_the_iteration_space_is_not_coarsened()
    test_a_scatter_target_of_its_own_size_is_coarsened()
    test_the_outer_axis_becomes_a_serial_loop_of_each_thread()
    test_a_named_parameter_is_coarsened_and_factor_one_changes_nothing()
    test_named_factors_on_a_kernel_finalize_tiled_into_thread_blocks_raise()
    test_named_factors_on_a_vectorized_kernel_raise()
    test_two_parameters_are_coarsened_into_a_tile_per_thread()
    test_a_factor_past_a_constant_extent_stays_in_bounds()
