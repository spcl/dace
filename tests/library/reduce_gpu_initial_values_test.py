# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU reductions fold a user's initial value into each output exactly once."""

import numpy as np
import pytest

import dace

BLOCK_CASES = [
    ("sum", "lambda a, b: a + b", dace.float64, 5.0, np.array([1, 2, 3], dtype=np.float64), [5, 6, 11]),
    ("product", "lambda a, b: a * b", dace.float64, 2.0, np.array([3, 4, 5], dtype=np.float64), [2, 6, 120]),
    ("xor", "lambda a, b: a ^ b", dace.int32, 1, np.array([6, 3, 5], dtype=np.int32), [1, 7, 1]),
]
GPUAUTO_CASES = [("sum", "lambda a, b: a + b", 5.0), ("product", "lambda a, b: a * b", 2.0)]
PARTIAL_CASES = [
    ([4, 32], [1], {"sum": 37.0, "product": 2.0}),
    ([5, 32], [0], {"sum": 10.0, "product": 2.0}),
    ([2, 3, 4], [0, 1], {"sum": 11.0, "product": 2.0}),
    ([2, 3, 4], [0, 2], {"sum": 13.0, "product": 2.0}),
]


def symbolic_reduce_sdfg(name: str, wcr: str, dtype, initial, implementation: str) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    storage = dace.StorageType.GPU_Global
    sdfg.add_array("A", [dace.symbol("N")], dtype, storage=storage)
    sdfg.add_array("B", [1], dtype, storage=storage)
    state = sdfg.add_state()
    node = state.add_reduce(wcr, None, initial)
    node.implementation = implementation
    if implementation == "CUDA (block strided)":
        entry, leave = state.add_map("one_block", {"b": "0:1"}, schedule=dace.ScheduleType.GPU_Device)
        state.add_memlet_path(state.add_read("A"), entry, node, dst_conn="_in", memlet=dace.Memlet("A[0:N]"))
        state.add_memlet_path(node, leave, state.add_write("B"), src_conn="_out", memlet=dace.Memlet("B[0]"))
    else:
        state.add_edge(state.add_read("A"), None, node, "_in", dace.Memlet("A[0:N]"))
        state.add_edge(node, "_out", state.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg.validate()
    return sdfg


def gpuauto_reduce_sdfg(name: str, shape: list[int], axes: list[int] | None, wcr: str, initial: float) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    storage = dace.StorageType.GPU_Global
    out_shape = [1] if axes is None else [size for axis, size in enumerate(shape) if axis not in axes]
    sdfg.add_array("A", shape, dace.float64, storage=storage)
    sdfg.add_array("B", out_shape, dace.float64, storage=storage)
    state = sdfg.add_state()
    node = state.add_reduce(wcr, axes, initial)
    node.implementation = "GPUAuto"
    in_subset = ",".join(f"0:{size}" for size in shape)
    out_subset = "0" if axes is None else ",".join(f"0:{size}" for size in out_shape)
    state.add_edge(state.add_read("A"), None, node, "_in", dace.Memlet(f"A[{in_subset}]"))
    state.add_edge(node, "_out", state.add_write("B"), None, dace.Memlet(f"B[{out_subset}]"))
    sdfg.validate()
    return sdfg


@pytest.mark.gpu
@pytest.mark.parametrize("name,wcr,dtype,initial,values,expected", BLOCK_CASES)
def test_block_strided_seed_is_included_once(name, wcr, dtype, initial, values, expected):
    import cupy

    sut = symbolic_reduce_sdfg(f"block_seed_once_{name}", wcr, dtype, initial, "CUDA (block strided)").compile()
    for length, want in zip((0, 1, len(values)), expected):
        out = cupy.full(1, -99, dtype=dtype.type)
        sut(A=cupy.asarray(values[:length]), B=out, N=length)
        np.testing.assert_array_equal(out.get(), [want])


@pytest.mark.gpu
@pytest.mark.parametrize("name,wcr,initial", GPUAUTO_CASES)
def test_gpuauto_whole_reduction_seed_is_included_once(name, wcr, initial):
    import cupy

    sut = gpuauto_reduce_sdfg(f"gpuauto_whole_seed_{name}", [32], None, wcr, initial)
    values = np.arange(32, dtype=np.float64) if name == "sum" else np.ones(32)
    out = cupy.full(1, -99.0)
    want = 501.0 if name == "sum" else 2.0
    sut(A=cupy.asarray(values), B=out)
    np.testing.assert_array_equal(out.get(), [want])


@pytest.mark.gpu
@pytest.mark.parametrize("name,wcr,initial", GPUAUTO_CASES)
@pytest.mark.parametrize("shape,axes,wants", PARTIAL_CASES)
def test_gpuauto_partial_reductions_seed_each_output_once(name, wcr, initial, shape, axes, wants):
    import cupy

    suffix = "_".join(str(axis) for axis in axes)
    sut = gpuauto_reduce_sdfg(f"gpuauto_partials_seed_{name}_{suffix}", shape, axes, wcr, initial)
    out_shape = [size for axis, size in enumerate(shape) if axis not in axes]
    out = cupy.full(out_shape, -99.0)
    want = wants[name]
    sut(A=cupy.ones(shape), B=out)
    np.testing.assert_array_equal(out.get(), np.full(out.shape, want))


@pytest.mark.gpu
@pytest.mark.parametrize("name,wcr,initial", GPUAUTO_CASES)
def test_gpuauto_empty_reduction_returns_seed(name, wcr, initial):
    import cupy

    sut = symbolic_reduce_sdfg(f"gpuauto_empty_seed_{name}", wcr, dace.float64, initial, "GPUAuto")
    out = cupy.full(1, -99.0)
    sut(A=cupy.asarray(np.empty(0)), B=out, N=0)
    np.testing.assert_array_equal(out.get(), [initial])


# Reproducer: without an identity a Reduce folds onto its output (``folds_onto_output``), but the block-strided
# lowering seeded the fold with the op's identity and overwrote the output: 6 instead of 4 + 1 + 2 + 3.
@pytest.mark.gpu
def test_block_strided_without_identity_folds_onto_the_output():
    import cupy

    sut = symbolic_reduce_sdfg("block_onto_output", "lambda a, b: a + b", dace.float64, None, "CUDA (block strided)")
    out = cupy.full(1, 4.0)
    sut(A=cupy.asarray([1.0, 2.0, 3.0]), B=out, N=3)
    np.testing.assert_array_equal(out.get(), [10.0])


if __name__ == "__main__":
    for case in BLOCK_CASES:
        test_block_strided_seed_is_included_once(*case)
    for gpu_case in GPUAUTO_CASES:
        test_gpuauto_whole_reduction_seed_is_included_once(*gpu_case)
        test_gpuauto_empty_reduction_returns_seed(*gpu_case)
        for shape, axes, wants in PARTIAL_CASES:
            test_gpuauto_partial_reductions_seed_each_output_once(*gpu_case, shape, axes, wants)
    test_block_strided_without_identity_folds_onto_the_output()
