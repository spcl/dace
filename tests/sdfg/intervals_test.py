# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for intervals with symbolic bounds, and for the symbolic helpers they use."""

import sympy

import dace
from dace import symbolic
from dace.sdfg.analysis.intervals import UNBOUNDED, Interval, provably_ge

N = dace.symbol("N")
M = dace.symbol("M")


def test_is_zero() -> None:
    assert (
        symbolic.is_zero(0) and symbolic.is_zero("2 * N - N - N") and symbolic.is_zero((N + 1) ** 2 - N**2 - 2 * N - 1)
    )
    assert not symbolic.is_zero(N) and not symbolic.is_zero(N - M) and not symbolic.is_zero(1)


def test_as_number() -> None:
    assert symbolic.as_number((N + 3) - N) == 3
    assert symbolic.as_number(symbolic.SymExpr("N - N + 2", "N")) == 2
    assert symbolic.as_number(N + 3) is None


def test_as_integer() -> None:
    assert symbolic.as_integer(7) == 7 and symbolic.as_integer("7") == 7
    assert symbolic.as_integer(2.5) is None and symbolic.as_integer(N) is None


def test_provably_ge() -> None:
    assert provably_ge(N + 1, N) and not provably_ge(N, N + 1) and not provably_ge(N, M)
    assert provably_ge(N, sympy.Min(N, M)) and provably_ge(sympy.Max(N, M) + 2, M + 1)
    assert not provably_ge(sympy.Min(N, M), N)


def test_intersect() -> None:
    assert Interval(1, 5).intersect(Interval(3, 9)) == Interval(3, 5)
    assert Interval(1, 5).intersect(UNBOUNDED) == UNBOUNDED.intersect(Interval(1, 5)) == Interval(1, 5)
    assert Interval(lo=N).intersect(Interval(hi=M)) == Interval(N, M)
    assert Interval(N, 5).intersect(Interval(M, 7)) == Interval(sympy.Max(N, M), 5)


def test_provably_empty() -> None:
    assert Interval(N + 1, N).provably_empty()
    assert (
        not Interval(N, N).provably_empty() and not Interval(N, M).provably_empty() and not UNBOUNDED.provably_empty()
    )


def test_provably_before() -> None:
    assert Interval(0, N - 1).provably_before(Interval(N, M))
    assert not Interval(0, N).provably_before(Interval(N, M)) and not UNBOUNDED.provably_before(Interval(N, M))


def test_provably_within() -> None:
    assert Interval(N + 1, N + 2).provably_within(Interval(N, N + 2)) and Interval(N, M).provably_within(UNBOUNDED)
    assert not Interval(N, M).provably_within(Interval(N, N)) and not UNBOUNDED.provably_within(Interval(lo=N))


if __name__ == "__main__":
    test_is_zero()
    test_as_number()
    test_as_integer()
    test_provably_ge()
    test_intersect()
    test_provably_empty()
    test_provably_before()
    test_provably_within()
