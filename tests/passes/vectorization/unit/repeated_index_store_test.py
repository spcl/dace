# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A store to ``i // k`` hits one element from ``k`` consecutive lanes: it is no window of consecutive elements."""

import numpy as np
import pytest

import dace
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim


@dace.program
def halved(a: dace.float64[64], b: dace.float64[64]):
    for i in dace.map[0:29]:
        b[i // 2] = 1.0 + a[i // 2]


@dace.program
def thirds(a: dace.float64[64], b: dace.float64[64]):
    for i in dace.map[0:29]:
        b[i // 3] = 1.0 + a[i // 3]


@dace.program
def guarded(a: dace.float64[64], b: dace.float64[64]):
    for i in dace.map[0:29]:
        if a[i] > 0.5:
            b[i // 2] = 1.0


@dace.program
def two_dims(a: dace.float64[2, 64], b: dace.float64[2, 64]):
    for j, i in dace.map[0:2, 0:29]:
        b[j, i // 2] = 1.0 + a[j, i // 2]


@dace.program
def integers(a: dace.int32[64], b: dace.int32[64]):
    for i in dace.map[0:29]:
        b[i // 2] = 1 + a[i // 2]


@dace.program
def through_a_transient(a: dace.float64[64], b: dace.float64[64]):
    t = np.zeros([64], dtype=dace.float64)
    for i in dace.map[0:29]:
        t[i // 2] = 1.0 + a[i // 2]
    b[:] = t


def reference(name: str, a: np.ndarray) -> np.ndarray:
    b = np.zeros_like(a)
    for i in range(29):
        if name == "guarded":
            if a[i] > 0.5:
                b[i // 2] = 1
        elif name == "two_dims":
            b[:, i // 2] = 1 + a[:, i // 2]
        else:
            k = 3 if name == "thirds" else 2
            b[i // k] = 1 + a[i // k]
    return b


# Reproducer: the store went to the eight consecutive elements from ``i // k`` on
@pytest.mark.parametrize("program", (halved, thirds, guarded, two_dims, integers, through_a_transient))
def test_a_store_to_a_repeated_index_keeps_its_values(program):
    sdfg = program.to_sdfg(simplify=True)
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=ISA.SCALAR)).apply_pass(sdfg, {})
    a = np.random.default_rng(1).random((2, 64) if program is two_dims else 64)
    if program is integers:
        a = (9 * a).astype(np.int32)
    b = np.zeros_like(a)
    sdfg(a=a.copy(), b=b)
    np.testing.assert_array_equal(b, reference(program.f.__name__, a))
