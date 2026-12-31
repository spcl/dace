# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A stepped slice whose stop lies past the axis, but whose visited indices do not, is in bounds.

``x[:, 1:8:7]`` on an axis of size 7 reads only index 1. The parsed range ended at ``stop - 1 = 7``, which the
validator reported as out of bounds (``mobilenet_v1``: the 7x7 average pool ``h81[:, :, ky:ky + 7:7, kx:kx + 7:7]``
once its tap loops are unrolled; ``efficientnet_b2``: the stride-2 depthwise tap ``padded[:, :, ky:ky + 2:2, ...]``
on a 3x3 buffer).
"""

import numpy as np

import dace


@dace.program
def stride_past_the_axis(x: dace.float64[2, 7], out: dace.float64[2, 1]):
    out[:] = x[:, 1:8:7]


@dace.program
def unrolled_stride_two_taps(x: dace.float64[2, 3, 3], out: dace.float64[2, 1, 1]):
    for ky in dace.unroll(range(3)):
        for kx in dace.unroll(range(3)):
            out[:] = out + x[:, ky : ky + 2 : 2, kx : kx + 2 : 2]


def test_a_stepped_slice_with_its_stop_past_the_axis_reads_the_visited_index():
    x = np.random.default_rng(20261224).random((2, 7))
    out = np.zeros((2, 1))
    stride_past_the_axis(x=x, out=out)
    assert np.allclose(out, x[:, 1:8:7])


def test_unrolled_stride_two_taps_past_a_three_wide_axis_sum_the_visited_taps():
    x = np.random.default_rng(20261224).random((2, 3, 3))
    ref = np.zeros((2, 1, 1))
    for ky in range(3):
        for kx in range(3):
            ref += x[:, ky : ky + 2 : 2, kx : kx + 2 : 2]
    out = np.zeros((2, 1, 1))
    unrolled_stride_two_taps(x=x, out=out)
    assert np.allclose(out, ref)
