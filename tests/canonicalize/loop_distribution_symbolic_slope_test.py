# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Symbolic-slope distinctness regressions for loop distribution."""

import numpy as np
import pytest
import sympy

import dace
from dace.subsets import Range
from dace.transformation.passes.canonicalize.loop_distribution import iteration_distinct
from dace.transformation.passes.canonicalize.pipeline import canonicalize

K = dace.symbol("K")


@dace.program
def symbolic_zero_slope_prefix(x: dace.float64[8], y: dace.float64[8], stride: dace.float64[K]):
    buf = dace.define_local([8], dace.float64)
    for k in range(8):

        @dace.tasklet
        def zero():
            o >> buf[k]
            o = 0.0

    for j in range(8):

        @dace.tasklet
        def comp():
            in_x << x[j]
            in_b << buf[(K - 1) * j]
            out_y >> y[j]
            out_y = in_x + in_b

        @dace.tasklet
        def shift():
            in_y << y[j]
            out_b >> buf[(K - 1) * j]
            out_b = in_y


@pytest.mark.parametrize("text", ["j", "2 * j", "j + 1", "-j"])
def test_affine_point_symbolic_loop_var_is_distinct(text):
    """Unit-slope and constant-slope affine points stay per-iteration."""
    assert iteration_distinct([Range.from_string(text)], "j")


@pytest.mark.parametrize("text", ["(K - 1) * j", "K * j", "(m - 1) * j", "j % 4", "j:j+4", "0:j", "j / 2"])
def test_symbolic_zero_slope_and_non_point_refuse(text):
    """Possibly zero symbolic slopes and multi-element ranges are not per-iteration."""
    assert not iteration_distinct([Range.from_string(text)], "j")


def test_positive_symbolic_slope_remains_distinct():
    """A provably positive symbolic slope is still accepted."""
    m = sympy.Symbol("m", positive=True)
    j = dace.symbol("j")
    assert iteration_distinct([Range([(m * j, m * j, 1)])], "j")


def test_zero_slope_at_runtime_keeps_exact_values():
    """At K = 1 every ``buf[(K - 1) * j]`` aliases ``buf[0]``; distribution must preserve the prefix sum."""
    x = np.arange(1, 9, dtype=np.float64) / 8.0
    want = np.cumsum(x)
    sdfg = symbolic_zero_slope_prefix.to_sdfg(simplify=True)
    sdfg.simplify()
    canonicalize(sdfg, validate_all=False)
    sdfg.validate()
    got = np.zeros_like(x)
    sdfg(x=x, y=got, stride=np.zeros(1), K=1)
    assert np.array_equal(got, want), (got, want)


if __name__ == "__main__":
    for text in ["j", "2 * j", "j + 1", "-j"]:
        test_affine_point_symbolic_loop_var_is_distinct(text)
    for text in ["(K - 1) * j", "K * j", "(m - 1) * j", "j % 4", "j:j+4", "0:j", "j / 2"]:
        test_symbolic_zero_slope_and_non_point_refuse(text)
    test_positive_symbolic_slope_remains_distinct()
    test_zero_slope_at_runtime_keeps_exact_values()
