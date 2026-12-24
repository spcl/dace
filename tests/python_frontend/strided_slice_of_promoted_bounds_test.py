# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A strided slice over promoted scalar bounds broadcasts against the unit-stride slice of the same length.

``out[lo * S + k : hi * S + k + 1 : S]`` has ``ceiling((S*hi - S*lo + 1)/S)`` elements, which is ``hi - lo + 1`` for
integer ``hi``, ``lo`` and a positive integer ``S``. A registry symbol is a bare name, so that integrality and sign live
in the SDFG's facts, not on the symbol; comparing the two extents without them refused the broadcast
(``conv_transpose3d_avg_pool_clamp_softmax_multiply``: the transposed convolution's strided scatter).
"""

import numpy as np

import dace

N = dace.symbol("N", dace.int64, positive=True)
S = dace.symbol("S", dace.int64, positive=True)


@dace.program
def strided_accumulate(out: dace.float64[N], x: dace.float64[N]):
    for k in range(3):
        lo = max(0, k - 1)
        hi = min(N // S - 1, k + 2)
        if lo > hi:
            continue
        out[lo * S + k : hi * S + k + 1 : S] = out[lo * S + k : hi * S + k + 1 : S] + x[lo : hi + 1]


def test_strided_slice_of_promoted_bounds_broadcasts_against_its_unit_stride_twin():
    n, s = 20, 3
    x = np.arange(n, dtype=np.float64)
    ref = np.zeros(n)
    for k in range(3):
        lo, hi = max(0, k - 1), min(n // s - 1, k + 2)
        if lo > hi:
            continue
        ref[lo * s + k : hi * s + k + 1 : s] += x[lo : hi + 1]
    out = np.zeros(n)
    strided_accumulate(out=out, x=x.copy(), N=n, S=s)
    assert np.allclose(out, ref)


@dace.program
def accumulate_a_counted_slice(out: dace.float64[N], x: dace.float64[N]):
    for k in range(4):
        lo = max(0, 2 - k)
        hi = min(N // S, N // S + 2 - 2 * k)
        count = max(0, hi - lo)
        start = k + lo * S
        n = count + 0
        if n <= 0:
            continue
        out[start : start + n * S : S] = out[start : start + n * S : S] + x[lo:hi]


# Reproducer: convt2d_min_sum_gelu_add, "operands could not be broadcast together with shapes" of n and hi - lo
def test_a_slice_of_max_0_and_a_difference_broadcasts_against_the_slice_of_that_difference():
    n, s = 14, 4
    x = np.random.default_rng(20261224).random(n)
    ref = np.zeros(n)
    for k in range(4):
        lo, hi = max(0, 2 - k), min(n // s, n // s + 2 - 2 * k)
        for i in range(max(0, hi - lo)):
            ref[k + (lo + i) * s] += x[lo + i]
    out = np.zeros(n)
    accumulate_a_counted_slice(out=out, x=x.copy(), N=n, S=s)
    np.testing.assert_array_equal(out, ref)


if __name__ == "__main__":
    test_strided_slice_of_promoted_bounds_broadcasts_against_its_unit_stride_twin()
    test_a_slice_of_max_0_and_a_difference_broadcasts_against_the_slice_of_that_difference()
