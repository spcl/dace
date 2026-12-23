# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""GPUGridStridedTiling rewrites kernels only."""

import numpy as np

import dace
from dace.transformation.dataflow import GPUGridStridedTiling

H, W, NNZ = (dace.symbol(name, positive=True) for name in ("H", "W", "NNZ"))


@dace.program
def spmv(row: dace.uint32[H + 1], col: dace.uint32[NNZ], val: dace.float32[NNZ], x: dace.float32[W]):
    b = np.zeros([H], dtype=np.float32)
    for i in dace.map[0:H]:
        for j in dace.map[row[i] : row[i + 1]]:
            b[i] += val[j] * x[col[j]]
    return b


# Reproducer (samples/simple/spmv.py): the tiling made a kernel of two host maps, with the result left on the host heap.
def test_the_tiling_is_not_offered_on_host_maps() -> None:
    sdfg = spmv.to_sdfg(simplify=True)

    assert sdfg.apply_transformations(GPUGridStridedTiling) == 0

    sdfg.apply_gpu_transformations()
    assert sdfg.apply_transformations(GPUGridStridedTiling) == 1


if __name__ == "__main__":
    test_the_tiling_is_not_offered_on_host_maps()
