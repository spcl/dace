// Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "types.h"

// Horizontal reduction of a ``vector_width``-wide array to one scalar, as a balanced pairwise tree: pairs (0,1)(2,3)...
// with an odd last element forwarded.
template <typename T, int vector_width, typename Op>
static inline T horizontal_tree(const T *__restrict__ a, Op op) {
    T buf[vector_width];
    for (int i = 0; i < vector_width; i++)
        buf[i] = a[i];
    int n = vector_width;
    while (n > 1) {
        int half = n / 2;
        for (int i = 0; i < half; i++)
            buf[i] = op(buf[2 * i], buf[2 * i + 1]);
        if (n & 1)
            buf[half] = buf[n - 1];
        n = half + (n & 1);
    }
    return buf[0];
}

// Fold of ``n`` elements of ``in`` through ``W`` lanes that start at ``neutral``: the lanes combine as a tree, and the
// elements past the last whole vector follow in order, then ``initial`` takes the total in. The constant-trip lane
// loops unroll to straight-line SIMD.
template <int W, typename T, typename U, typename Op>
static inline T horizontal_fold(const U *in, long long n, T initial, T neutral, Op op) {
    T lanes[W];
    DACE_UNROLL
    for (int l = 0; l < W; ++l)
        lanes[l] = neutral;
    long long i = 0;
    for (; i + W <= n; i += W) {
        DACE_UNROLL
        for (int l = 0; l < W; ++l)
            lanes[l] = op(lanes[l], static_cast<T>(in[i + l]));
    }
    T total = horizontal_tree<T, W>(lanes, op);
    for (; i < n; ++i)
        total = op(total, static_cast<T>(in[i]));
    return op(initial, total);
}
