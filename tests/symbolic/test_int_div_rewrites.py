# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``int_floor`` / ``int_ceil`` rewrite rules.

``int_ceil`` used to fold only when BOTH operands were numbers, unlike ``int_floor`` which already
folded a unit denominator. That asymmetry leaked: ``strides_from_layout`` pads with the default
``alignment=1``, so every symbolic descriptor came back carrying an ``int_ceil(N, 1)`` that never
folded back to ``N``. Both functions now share the unit-denominator and exact-division rules.
"""

import pytest
import sympy

import dace
from dace.symbolic import (
    Facts,
    Predicate,
    deserialize_symbolic,
    int_ceil,
    int_floor,
    predicate_relation,
    py_floor,
    pystr_to_symbolic,
    sympy_intdiv_fix,
    symstr,
)

N = pystr_to_symbolic("N")
M = pystr_to_symbolic("M")


def test_unit_denominator_folds_away():
    """Dividing by 1 rounds nothing up, and int_floor already folds it."""
    assert int_ceil(N, 1) == N
    assert int_floor(N, 1) == N
    assert int_ceil(N * M + 3, 1) == N * M + 3


@pytest.mark.parametrize("fn", [int_floor, int_ceil])
def test_exact_division_yields_the_quotient(fn):
    """Exact division is not a rounding operation, so neither node should survive it.

    Returning the quotient rather than the other rounding function keeps the result comparable and
    simplifiable -- ``int_floor(4*N, 4)`` and ``N`` are the same number and should compare equal.
    """
    assert fn(4 * N, 4) == N
    assert fn(8 * N + 16, 8) == N + 2
    assert fn(12 * N + 6, 3) == 4 * N + 2


@pytest.mark.parametrize("fn", [int_floor, int_ceil])
def test_inexact_division_is_left_symbolic(fn):
    """A numerator that may leave a remainder must keep the rounding node."""
    assert fn(N, 8).func is fn
    assert fn(4 * N + 2, 4).func is fn
    # A symbolic denominator cannot be shown to divide, so it is left alone too.
    assert fn(N, M).func is fn


@pytest.mark.parametrize("rounding", [sympy.floor, sympy.ceiling])
def test_rounding_of_a_non_integer_expression_is_kept(rounding):
    """A rounding call with nothing to divide by must survive the rewrite."""
    x = sympy.Symbol("x")
    expr = rounding(sympy.sin(x))
    assert sympy_intdiv_fix(expr) == expr


@pytest.mark.parametrize("rounding,call", [(sympy.floor, "floor"), (sympy.ceiling, "ceil")])
def test_rounding_of_a_non_integer_expression_lowers_to_the_math_call(rounding, call):
    """The kept rounding must reach C++ as the matching math-library call."""
    x = pystr_to_symbolic("x")
    assert symstr(rounding(sympy.sin(x)), cpp_mode=True) == f"({call}(sin(x)))"


def test_ceiling_of_an_integer_prints_as_its_argument():
    """A ``ceiling`` over a known-integer argument must print as the argument itself.

    Deserialization rebuilds an application through ``Basic.__new__`` and bypasses the
    ``eval`` that would have folded the wrapper, so a stored ``ceiling`` reaches the
    printer unevaluated. Neither call is acceptable there: libm ``ceil`` returns a
    ``double``, and the runtime's ``ceiling`` is only overloaded for ``int``, ``float``
    and ``double``, which leaves a 64-bit or unsigned argument ambiguous.
    """
    stored = deserialize_symbolic("ceiling(__int_floor($N, 2))")
    assert isinstance(stored, sympy.ceiling)
    assert stored.args[0].is_integer

    assert symstr(stored, cpp_mode=True) == "(((N) / (2)))"


@pytest.mark.parametrize(
    "rounding,expected", [(sympy.floor, py_floor(N, 8)), (sympy.ceiling, -py_floor(-N, 8)), (sympy.ceiling, None)]
)
def test_division_by_an_integer_still_rewrites(rounding, expected):
    """The rewrite keeps a typed integer function; a ceiling is the fast int_ceil only for a nonnegative dividend."""
    if expected is None:
        k = dace.symbol("K")
        nonnegative = Facts([predicate_relation(Predicate.NONNEGATIVE, k)], frozenset({"K"}))
        rewritten = sympy_intdiv_fix(rounding(k / 8), nonnegative)
        assert rewritten == int_ceil(k, 8)
    else:
        rewritten = sympy_intdiv_fix(rounding(N / 8))
        assert rewritten == expected
    assert rewritten.is_integer


@pytest.mark.parametrize("x,y,expected", [(17, 8, 3), (16, 8, 2), (1, 8, 1), (0, 8, 0)])
def test_numeric_operands_fold(x, y, expected):
    assert int_ceil(x, y) == expected


if __name__ == "__main__":
    test_unit_denominator_folds_away()
    for fn in (int_floor, int_ceil):
        test_exact_division_yields_the_quotient(fn)
        test_inexact_division_is_left_symbolic(fn)
    for rounding, call in ((sympy.floor, "floor"), (sympy.ceiling, "ceil")):
        test_rounding_of_a_non_integer_expression_is_kept(rounding)
        test_rounding_of_a_non_integer_expression_lowers_to_the_math_call(rounding, call)
    test_ceiling_of_an_integer_prints_as_its_argument()
    test_division_by_an_integer_still_rewrites(sympy.floor, py_floor(N, 8))
    test_division_by_an_integer_still_rewrites(sympy.ceiling, -py_floor(-N, 8))
    test_division_by_an_integer_still_rewrites(sympy.ceiling, None)
    for args in [(17, 8, 3), (16, 8, 2), (1, 8, 1), (0, 8, 0)]:
        test_numeric_operands_fold(*args)
