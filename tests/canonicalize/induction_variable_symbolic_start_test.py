# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A counter stepped by the loop variable has a closed form from a symbolic start as well.

``k = k + j + 1`` over ``j`` in ``i:N`` (TSVC 2 ``s141``, a packed triangle) was left to the state-scan lift, which
stores one counter value per ``(i, j)`` pair and reads it back in a second loop.
"""

import numpy as np

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N", dtype=dace.int64, positive=True)


@dace.program
def packed_triangle(flat: dace.float64[N * (N + 1) // 2 + N], bb: dace.float64[N, N]):
    for i in range(N):
        k = (i + 1) * i // 2 + i
        for j in range(i, N):
            flat[k] = flat[k] + bb[j, i]
            k = k + j + 1


def test_a_counter_stepped_by_the_loop_variable_from_a_symbolic_start_closes():
    sdfg = packed_triangle.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    sdfg.validate()

    transients = [n for n, d in sdfg.arrays.items() if d.transient and d.total_size != 1]
    assert not transients, transients
    assert not [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable == "i"]

    size = 7
    flat = np.zeros(size * (size + 1) // 2 + size)
    bb = np.arange(size * size, dtype=np.float64).reshape(size, size).copy()
    expected = flat.copy()
    for i in range(size):
        k = (i + 1) * i // 2 + i
        for j in range(i, size):
            expected[k] += bb[j, i]
            k += j + 1
    sdfg(flat=flat, bb=bb, N=size)
    np.testing.assert_array_equal(flat, expected)
