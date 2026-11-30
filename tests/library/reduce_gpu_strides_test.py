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


@pytest.mark.gpu
def test_block_strided_reduce_applies_input_memlet_step():
    import cupy

    a = cupy.arange(8, dtype=cupy.float64)
    b = cupy.zeros(1, dtype=cupy.float64)
    block_reduce_step_sdfg()(A=a, B=b)
    np.testing.assert_array_equal(b.get(), [12.0])


if __name__ == "__main__":
    test_block_strided_reduce_applies_input_memlet_step()
