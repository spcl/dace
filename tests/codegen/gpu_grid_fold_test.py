# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Tests the grid fold of the experimental CUDA code generator: a two-dimensional grid whose second dimension may exceed
the 65535 blocks that CUDA and HIP allow in ``gridDim.y`` launches ``min(g, 65535)`` blocks there and the remaining
rows in ``gridDim.z``; the dimension's block index is ``blockIdx.y + blockIdx.z * gridDim.y`` and the trailing blocks
of the last row are masked. A kernel whose unit-stride dimension is short and the other one long has such a grid.

The tests that only inspect the generated code run without a GPU; the one marked ``gpu`` runs the program.
"""

import numpy as np
import pytest

import dace
from dace.codegen import common

N = dace.symbol("N", dace.int64)


def tall_sdfg(rows) -> dace.SDFG:
    """A device map over ``rows`` x 4 with a 4-thread block: one block per row, so the grid is ``[1, rows, 1]``."""

    @dace.program
    def tall(
        A: dace.float64[rows, 4] @ dace.StorageType.GPU_Global, B: dace.float64[rows, 4] @ dace.StorageType.GPU_Global
    ):
        for i, j in dace.map[0:rows, 0:4] @ dace.ScheduleType.GPU_Device:
            B[i, j] = A[i, j] * 2.0

    sdfg = tall.to_sdfg(simplify=True)
    for node, parent in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Device:
            node.map.schedule = node.map.schedule.replace(block_size=(4, 1, 1))
    return sdfg


def cuda_code(sdfg: dace.SDFG) -> str:
    with dace.config.temporary_config():
        dace.config.Config.set("compiler", "cuda", "backend", value="cuda")
        dace.config.Config.set("compiler", "cuda", "implementation", value="experimental")
        dace.config.Config.set("compiler", "cuda", "chiplet_number", value=1)
        common.get_gpu_chiplet_count.cache_clear()
        try:
            return next(c for c in sdfg.generate_code() if c.name == f"{sdfg.name}_cuda").clean_code
        finally:
            common.get_gpu_chiplet_count.cache_clear()


def test_a_long_second_grid_dimension_folds_into_the_third():
    code = cuda_code(tall_sdfg(N))
    launch = next(line for line in code.splitlines() if "cudaLaunchKernel" in line)
    assert "65535" in launch, launch
    assert "blockIdx.y" in code and "blockIdx.z" in code and "gridDim.y" in code
    assert "i < N" in code.replace("(", "").replace(")", ""), "the trailing blocks of the last row must be masked"


def test_a_second_grid_dimension_within_the_limit_is_not_folded():
    code = cuda_code(tall_sdfg(1000))
    launch = next(line for line in code.splitlines() if "cudaLaunchKernel" in line)
    assert "65535" not in launch and "blockIdx.z" not in code, launch


@pytest.mark.gpu
def test_a_folded_grid_covers_every_row_once():
    import cupy as cp

    rows = 200000  # three rows of 65535 blocks and a partial fourth
    sdfg = tall_sdfg(N)
    a = cp.arange(rows * 4, dtype=cp.float64).reshape(rows, 4)
    b = cp.zeros_like(a)
    with dace.config.temporary_config():
        dace.config.Config.set("compiler", "cuda", "implementation", value="experimental")
        sdfg(A=a, B=b, N=rows)
    np.testing.assert_array_equal(cp.asnumpy(b), 2 * cp.asnumpy(a))


if __name__ == "__main__":
    test_a_long_second_grid_dimension_folds_into_the_third()
    test_a_second_grid_dimension_within_the_limit_is_not_folded()
    test_a_folded_grid_covers_every_row_once()
