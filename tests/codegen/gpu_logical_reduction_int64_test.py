# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Logical reductions into a 64-bit integer on the GPU: CUDA's bitwise atomics take ``long long``, not ``int64_t``."""

import numpy as np
import pytest

import dace

SIZE = 1 << 12


# Reproducer: amg_setup's ``and`` over int64 flags did not compile, no instance of ``atomicAnd`` takes ``int64_t *``
@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [dace.int64, dace.uint64])
@pytest.mark.parametrize("op, start, odd_one", [("and", 1, 0), ("or", 0, 1), ("!=", 0, 1)])
@pytest.mark.parametrize("decided", [False, True])
def test_a_logical_reduction_into_a_64_bit_integer(dtype, op, start, odd_one, decided):
    sdfg = dace.SDFG(f"logical_{'xor' if op == '!=' else op}_{dtype.to_string()}_{decided}")
    sdfg.add_array("a", [SIZE], dtype)
    sdfg.add_array("out", [1], dtype)
    sdfg.add_state().add_mapped_tasklet(
        "reduce",
        {"i": f"0:{SIZE}"},
        {"x": dace.Memlet("a[i]")},
        "y = x",
        {"y": dace.Memlet("out[0]", wcr=f"lambda p, q: p {op} q")},
        external_edges=True,
    )
    sdfg.apply_gpu_transformations()
    a = np.full(SIZE, start, dtype.type)
    if decided:
        a[SIZE // 3] = odd_one
    out = np.full(1, start, dtype.type)
    sdfg(a=a, out=out)
    assert out[0] == (odd_one if decided else start)


if __name__ == "__main__":
    for dtype in (dace.int64, dace.uint64):
        for decided in (False, True):
            test_a_logical_reduction_into_a_64_bit_integer(dtype, "and", 1, 0, decided)
            test_a_logical_reduction_into_a_64_bit_integer(dtype, "or", 0, 1, decided)
            test_a_logical_reduction_into_a_64_bit_integer(dtype, "!=", 0, 1, decided)
