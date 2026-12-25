# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Expr-statement ufunc keeps its parse context for naming (covariance.py:32)."""

import warnings

import numpy as np

import dace

N = dace.symbol("N", dtype=dace.int64)
M = dace.symbol("M", dtype=dace.int64)


@dace.program
def subtract_out_in_place(data: dace.float64[N, M], mean: dace.float64[M]):
    np.subtract(data, mean, out=data)


@dace.program
def add_without_out_as_statement(a: dace.float64[N], b: dace.float64[N]):
    np.add(a, b)


def test_expr_ufunc_with_out_keeps_the_out_container():
    """``np.subtract(data, mean, out=data)`` writes back into ``data`` with no fresh transient."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sdfg = subtract_out_in_place.to_sdfg(simplify=False)
    assert not [w for w in caught if "get_target_name" in str(w.message)], [str(w.message) for w in caught]
    assert set(sdfg.arrays) == {"data", "mean"}, sorted(sdfg.arrays)
    sdfg.validate()
    data = np.arange(12, dtype=np.float64).reshape(4, 3).copy()
    mean = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    expected = data - mean
    subtract_out_in_place(data, mean, N=4, M=3)
    assert np.allclose(data, expected), (data, expected)


def test_expr_ufunc_without_out_takes_a_readable_name():
    """A bare ``np.add(a, b)`` statement names its transient after the call, not a placeholder."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sdfg = add_without_out_as_statement.to_sdfg(simplify=False)
    assert not [w for w in caught if "get_target_name" in str(w.message)], [str(w.message) for w in caught]
    assert "add_a_b" in sdfg.arrays, sorted(sdfg.arrays)
    assert not [n for n in sdfg.arrays if n.startswith("__tmp")], sorted(sdfg.arrays)
    sdfg.validate()


if __name__ == "__main__":
    test_expr_ufunc_with_out_keeps_the_out_container()
    test_expr_ufunc_without_out_takes_a_readable_name()
