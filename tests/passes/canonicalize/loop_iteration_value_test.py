# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``same`` over the values a loop iteration can store, comparisons included."""

import sympy

from dace.transformation.passes.canonicalize.loop_iteration_value import same

x, y = sympy.Function("x"), sympy.Function("y")
i = sympy.Symbol("i")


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
