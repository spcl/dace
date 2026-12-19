# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
"""GPU reductions account for logical memlet steps and descriptor strides."""

import numpy as np
import pytest

import dace


def block_reduce_step_sdfg() -> dace.SDFG:
    sdfg = dace.SDFG("block_reduce_memlet_step")
    storage = dace.StorageType.GPU_Global
    sdfg.add_array("A", [8], dace.float64, storage=storage)
    sdfg.add_array("B", [1], dace.float64, storage=storage)
    state = sdfg.add_state()
    entry, leave = state.add_map("one_block", {"b": "0:1"}, schedule=dace.ScheduleType.GPU_Device)
    reduce = state.add_reduce("lambda a, b: a + b", None, 0)
    reduce.implementation = "CUDA (block strided)"
    state.add_memlet_path(state.add_read("A"), entry, reduce, dst_conn="_in", memlet=dace.Memlet("A[0:8:2]"))
    state.add_memlet_path(reduce, leave, state.add_write("B"), src_conn="_out", memlet=dace.Memlet("B[0]"))
    return sdfg


def gpuauto_steps_sdfg(
    name: str, in_shape: list[int], in_subset: str, axes: list[int], out_shape: list[int], out_subset: str
) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    storage = dace.StorageType.GPU_Global
    sdfg.add_array("A", in_shape, dace.float64, storage=storage)
    sdfg.add_array("B", out_shape, dace.float64, storage=storage)
    state = sdfg.add_state()
    reduce = state.add_reduce("lambda a, b: a + b", axes, 0)
    reduce.implementation = "GPUAuto"
    state.add_edge(state.add_read("A"), None, reduce, "_in", dace.Memlet(in_subset))
    state.add_edge(reduce, "_out", state.add_write("B"), None, dace.Memlet(out_subset))
    sdfg.validate()
    return sdfg


@pytest.mark.gpu
def test_block_strided_reduce_applies_input_memlet_step():
    import cupy

    a = cupy.arange(8, dtype=cupy.float64)
    b = cupy.zeros(1, dtype=cupy.float64)
    block_reduce_step_sdfg()(A=a, B=b)
    np.testing.assert_array_equal(b.get(), [12.0])


@pytest.mark.gpu
def test_gpuauto_reduce_applies_input_memlet_step():
    import cupy

    sut = gpuauto_steps_sdfg("gpuauto_input_step", [8], "A[0:8:2]", [0], [1], "B[0]")
    out = cupy.full(1, -99.0)
    sut(A=cupy.arange(8, dtype=cupy.float64), B=out)
    np.testing.assert_array_equal(out.get(), [12.0])


@pytest.mark.gpu
def test_gpuauto_reduce_applies_output_memlet_step():
    import cupy

    sut = gpuauto_steps_sdfg("gpuauto_output_step", [4, 32], "A[0:4,0:32]", [1], [8], "B[0:8:2]")
    out = cupy.full(8, -99.0)
    values = np.arange(128, dtype=np.float64).reshape(4, 32)
    sut(A=cupy.asarray(values), B=out)
    np.testing.assert_array_equal(out.get(), [496.0, -99.0, 1520.0, -99.0, 2544.0, -99.0, 3568.0, -99.0])


@pytest.mark.gpu
def test_gpuauto_host_output_copy_applies_output_memlet_step():
    import cupy

    sut = gpuauto_steps_sdfg("gpuauto_host_output_step", [4, 32], "A[0:4,0:32]", [1], [8], "B[0:8:2]")
    sut.arrays["B"].storage = dace.StorageType.Default
    for node in sut.nodes()[0].nodes():
        if isinstance(node, dace.nodes.LibraryNode):
            node.schedule = dace.ScheduleType.GPU_Device
    out = np.full(8, -99.0)
    values = np.arange(128, dtype=np.float64).reshape(4, 32)
    sut(A=cupy.asarray(values), B=out)
    np.testing.assert_array_equal(out, [496.0, -99.0, 1520.0, -99.0, 2544.0, -99.0, 3568.0, -99.0])


if __name__ == "__main__":
    test_block_strided_reduce_applies_input_memlet_step()
    test_gpuauto_reduce_applies_input_memlet_step()
    test_gpuauto_reduce_applies_output_memlet_step()
    test_gpuauto_host_output_copy_applies_output_memlet_step()
