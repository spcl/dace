# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``Tasklet.location['gpu_block']`` selects one block of the grid, in both CUDA code generators."""

import numpy as np
import pytest

import dace
from dace import dtypes


def one_block_sdfg() -> dace.SDFG:
    """A 2 x 4 grid of blocks of 32 threads, in which block 1 writes its element of ``A``."""
    sdfg = dace.SDFG("one_block")
    sdfg.add_array("A", [2, 4], dace.int32, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    grid, grid_exit = state.add_map("grid", {"i": "0:2", "j": "0:4"}, schedule=dtypes.ScheduleType.GPU_Device)
    block, block_exit = state.add_map("block", {"t": "0:32"}, schedule=dtypes.ScheduleType.GPU_ThreadBlock)
    tasklet = state.add_tasklet("write", {}, {"o"}, "o = 1")
    tasklet.location["gpu_block"] = 1
    state.add_nedge(grid, block, dace.Memlet())
    state.add_nedge(block, tasklet, dace.Memlet())
    state.add_memlet_path(
        tasklet, block_exit, grid_exit, state.add_write("A"), src_conn="o", memlet=dace.Memlet("A[i, j]")
    )
    return sdfg


# Reproducer (never remove): the block index left out the grid rows when the thread block was one-dimensional, so the
# tasklet ran in block 1 of every row (port of spcl/dace #2259, 8c2335d0f1)
@pytest.mark.parametrize("implementation", ("experimental", "legacy"))
def test_a_block_location_counts_the_rows_of_the_grid(implementation):
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        with dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"):
            code = next(obj.clean_code for obj in one_block_sdfg().generate_code() if obj.language == "cu")
    assert "gridDim.x * blockIdx.y" in code, code


@pytest.mark.gpu
@pytest.mark.parametrize("implementation", ("experimental", "legacy"))
def test_only_the_named_block_writes(implementation):
    import cupy as cp

    a = cp.zeros((2, 4), dtype=cp.int32)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        one_block_sdfg()(A=a)
    expected = np.zeros((2, 4), dtype=np.int32)
    expected[0, 1] = 1
    np.testing.assert_array_equal(cp.asnumpy(a), expected)


if __name__ == "__main__":
    for generator in ("experimental", "legacy"):
        test_a_block_location_counts_the_rows_of_the_grid(generator)
        test_only_the_named_block_writes(generator)
