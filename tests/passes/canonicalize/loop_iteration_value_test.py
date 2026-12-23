# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The values a loop iteration can store: ``same`` over comparisons, and logical statements in the idiom matchers."""

import pytest
import sympy

import dace
from dace.transformation.passes.canonicalize.idiom_recognition.linear_algebra import LiftLinearAlgebra
from dace.transformation.passes.canonicalize.loop_iteration_value import same

x, y = sympy.Function("x"), sympy.Function("y")
i = sympy.Symbol("i")
N, M = dace.symbol("N"), dace.symbol("M")


@dace.program
def negation_loop(b: dace.bool_[N], c: dace.bool_[N]):
    for j in range(N):
        with dace.tasklet:
            value << b[j]
            negated >> c[j]
            negated = not value


@dace.program
def last_negation_loop(b: dace.bool_[N, M], c: dace.bool_[N]):
    for j in range(N):
        for k in range(M):
            with dace.tasklet:
                value << b[j, k]
                negated >> c[j]
                negated = not value


@dace.program
def last_comparison_loop(b: dace.float64[N, M], c: dace.bool_[N]):
    for j in range(N):
        for k in range(M):
            with dace.tasklet:
                value << b[j, k]
                positive >> c[j]
                positive = value > 0


@pytest.mark.parametrize("program", [negation_loop, last_negation_loop, last_comparison_loop])
def test_a_loop_storing_a_logical_value_is_no_substitution(program):
    # Reproducer (icon_graupel_rates): ``sympy.expand(Not)`` raised AttributeError in the triangular-solve matcher;
    # an inner loop overwriting the element raised TypeError where the accumulation was tested
    sdfg = program.to_sdfg(simplify=True)
    assert LiftLinearAlgebra().apply_pass(sdfg, {}) is None


def test_a_comparison_value_is_not_an_arithmetic_value():
    # Reproducer: ``StrictGreaterThan - Add`` raised TypeError in the triangular-solve matcher on a ``c = a > b`` loop
    assert not same(x(i) > y(i), y(i) / 2 - x(i))
    assert not same(y(i) / 2 - x(i), x(i) > y(i))


def test_a_comparison_value_equals_itself_only():
    assert same(x(i) > y(i), x(i) > y(i))
    assert not same(x(i) > y(i), x(i) < y(i))


def test_arithmetic_values_compare_by_their_difference():
    assert same(x(i) * 2 + y(i), y(i) + x(i) + x(i))
    assert not same(x(i), y(i))


if __name__ == "__main__":
    test_a_comparison_value_is_not_an_arithmetic_value()
    test_a_comparison_value_equals_itself_only()
    test_arithmetic_values_compare_by_their_difference()
    for program in (negation_loop, last_negation_loop, last_comparison_loop):
        test_a_loop_storing_a_logical_value_is_no_substitution(program)
