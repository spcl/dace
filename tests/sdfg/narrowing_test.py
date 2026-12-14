# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Narrowing helpers of :mod:`dace.sdfg.narrowing` return the narrowed object or raise ``TypeError``."""

import pytest

from dace import subsets, symbolic
from dace.sdfg import narrowing

N = symbolic.symbol("N")


def test_as_expr_accepts_numbers_strings_and_symexpr():
    assert narrowing.as_expr(3) == 3
    assert narrowing.as_expr("N + 1") == N + 1
    assert narrowing.as_expr(symbolic.SymExpr(N * 2)) == N * 2


def test_as_expr_rejects_a_relational_but_as_basic_keeps_it():
    with pytest.raises(TypeError):
        narrowing.as_expr(N < 4)
    assert narrowing.as_basic(N < 4) == (N < 4)


def test_as_basic_rejects_a_non_sympy_object():
    with pytest.raises(TypeError):
        narrowing.as_basic(None)  # type: ignore[arg-type]


def test_simplified_collapses_the_expression():
    assert narrowing.simplified("N + N - N") == N


def test_as_range_returns_the_same_object_and_rejects_none():
    rng = subsets.Range([(0, N - 1, 1)])
    assert narrowing.as_range(rng) is rng
    with pytest.raises(TypeError):
        narrowing.as_range(None)


if __name__ == "__main__":
    test_as_expr_accepts_numbers_strings_and_symexpr()
    test_as_expr_rejects_a_relational_but_as_basic_keeps_it()
    test_as_basic_rejects_a_non_sympy_object()
    test_simplified_collapses_the_expression()
    test_as_range_returns_the_same_object_and_rejects_none()
