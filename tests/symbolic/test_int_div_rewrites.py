# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``int_floor`` / ``int_ceil`` rewrite rules.

``int_ceil`` used to fold only when BOTH operands were numbers, unlike ``int_floor`` which already
folded a unit denominator. That asymmetry leaked: ``strides_from_layout`` pads with the default
``alignment=1``, so every symbolic descriptor came back carrying an ``int_ceil(N, 1)`` that never
folded back to ``N``. Both functions now share the unit-denominator and exact-division rules.
"""

import re

import numpy as np
import pytest
import sympy

import dace
from dace import dtypes
from dace.symbolic import (
    Facts,
    Predicate,
    deserialize_symbolic,
    int_ceil,
    int_floor,
    predicate_relation,
    py_floor,
    pystr_to_symbolic,
    symbol,
    sympy_intdiv_fix,
    symstr,
)
from dace.transformation.passes import contract_facts

N = pystr_to_symbolic("N")
M = pystr_to_symbolic("M")
#: A stride and a trip count, under the facts an extent normally arrives with.
P = symbol("P", dtype=dtypes.int64)
K = symbol("K", dtype=dtypes.int64)
EXTENT_FACTS = contract_facts.contract_facts(K, positive={"P"})


def under(expr):
    """``expr`` simplified under the facts of an extent: ``P`` positive, ``K`` nonnegative."""
    return dace.symbolic.simplify(expr, EXTENT_FACTS)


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


def test_ceiling_of_index_arithmetic_is_integer_typed():
    """A ceiling over integer symbols is an extent, and must reach C++ with an integer type.

    ``ceil`` returns a double. As a map's range end that makes the emitted loop compare an integer
    induction variable against a double, which is not OpenMP's canonical form, and the compiler
    rejects the enclosing ``omp for`` outright with "invalid controlling predicate" -- npbench's
    ``stockham_fft``, whose radix extent is ``R ** (K - 1)``.
    """
    r = symbol("R", dtype=dtypes.int64)
    k = symbol("K", dtype=dtypes.int64)
    emitted = symstr(sympy.ceiling(r ** (k - 1)), cpp_mode=True)
    assert "(int64_t)" in emitted, emitted
    assert "ceil(" in emitted, emitted


def test_ceiling_of_a_float_valued_call_on_integer_symbols_stays_floating():
    """Integrality is decided by the OPERATIONS, not the operands.

    Every atom of ``sin(n)`` is an integer symbol and the value is a double, so reading the atoms
    would type this one as an index and truncate it.
    """
    n = symbol("n", dtype=dtypes.int64)
    assert symstr(sympy.ceiling(sympy.sin(n)), cpp_mode=True) == "(ceil(sin(n)))"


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
    "rounding,expected", [(sympy.floor, py_floor(N, 8)), (sympy.ceiling, int_ceil(N, 8)), (sympy.ceiling, None)]
)
def test_division_by_an_integer_still_rewrites(rounding, expected):
    """The rewrite keeps a typed integer function; a ceiling is int_ceil, whose runtime helper rounds up for every sign."""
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


@pytest.mark.parametrize("fn", [int_floor, int_ceil])
def test_a_divisor_that_may_be_zero_is_not_folded(fn):
    """Folding ``i // i`` to 1 asserts ``i != 0``, which nothing established.

    It also costs the expression its only symbol, and the autodiff store identifies a loop by the
    index still being IN the dimension it parsed -- so the fold does not merely over-claim, it
    breaks a consumer that has no way to see what was lost.
    """
    i = pystr_to_symbolic("i")
    assert fn(i, i).func is fn
    assert fn(i, i).free_symbols == {i}
    # The same numerator over a divisor that cannot be zero is exact, and does fold.
    assert under(fn(P, P)) == 1


@pytest.mark.parametrize("fn", [int_floor, int_ceil])
def test_exact_division_reaches_a_symbolic_divisor(fn):
    """sympy cancels a monomial against a monomial but never a sum, so the terms are divided one at
    a time. Exactness needs no assumption beyond a nonzero divisor: nothing is rounded."""
    whole = (P * N + P) / P
    assert whole.is_integer is None, whole
    assert under(fn(P * N + P, P)) == N + 1
    assert under(fn(P * (K - 1) + P, P)) == K


@pytest.mark.parametrize("fn,folded", [(int_floor, K), (int_ceil, K + 1)])
def test_an_inexact_split_needs_the_assumptions_that_make_truncation_flooring(fn, folded):
    """Pulling the divisible terms out and leaving the remainder is an identity about FLOOR, and
    these emit C ``/``, which truncates toward zero. The two agree on a nonnegative numerator over a
    positive divisor -- which is what an extent normally is -- so the split is taken exactly there
    and refused where the assumptions are missing."""
    assert under(fn(4 * K + 2, 4)) == folded
    assert fn(4 * N + 2, 4).func is fn


def test_a_numerator_that_can_go_negative_is_never_split():
    """The hazard the assumptions rule out. ``int_floor(3 - 2*P, P)`` splits to ``int_floor(3, P) -
    2``, which answers -2 where the program, at ``P = 5``, computes ``-7/5 == -1`` -- so a positive
    divisor alone does not earn the split."""
    assert under(int_floor(3 - 2 * P, P)).func is int_floor
    assert under(int_ceil(3 - 2 * P, P)).func is int_ceil


def test_a_strided_slice_extent_folds_to_its_trip_count():
    """``a[0:(K - 1)*P + 1:P]`` has extent ``int_ceil(P*(K - 1) + 1, P)``, which is ``K``.

    The biased numerator is what makes it reachable: ``dace::math::int_ceil`` IS ``(x + y - 1) / y``,
    and biasing turns this one into ``P*K`` over ``P``. So the fold is the value the emitted program
    computes, not an appeal to the mathematical ceiling.
    """
    assert under(int_ceil(P * (K - 1) + 1, P)) == K
    assert under(int_ceil(P * K + 1, P)) == K + 1


def divide_in_a_program(function: str, name: str, numerator: str, p: int) -> int:
    """The value the GENERATED program computes for ``function(numerator, P)``."""
    sdfg = dace.SDFG(f"intdiv_{function}_{name}")
    sdfg.add_symbol("P", dace.int64)
    sdfg.add_symbol("r", dace.int64)
    sdfg.add_array("out", [1], dace.int64)
    entry, body = sdfg.add_state(), sdfg.add_state()
    sdfg.add_edge(entry, body, dace.InterstateEdge(assignments={"r": f"{function}({numerator}, P)"}))
    tasklet = body.add_tasklet("write", {}, {"o"}, "o = r")
    body.add_edge(tasklet, "o", body.add_write("out"), None, dace.Memlet("out[0]"))

    out = np.zeros(1, dtype=np.int64)
    sdfg(out=out, P=p)
    return int(out[0])


def test_int_floor_floors_in_the_generated_code():
    """The semantics every rule above is measured against: ``int_floor`` is C's ``/``, which truncates, and
    ``py_floor`` is Python's ``//``, so a negative numerator rounds down. That is why the ``int_floor`` split is gated
    on the numerator being nonnegative rather than taken unconditionally."""
    assert divide_in_a_program("py_floor", "negative", "3 - 2*P", 5) == -2, "py_floor floors"
    assert divide_in_a_program("int_floor", "negative", "3 - 2*P", 5) == -1, "int_floor truncates"
    # Positive control: where truncation and flooring agree, the same path must still be right.
    assert divide_in_a_program("py_floor", "positive", "2*P + 3", 5) == 2
    assert divide_in_a_program("int_floor", "positive", "2*P + 3", 5) == 2


def test_a_stored_rounding_over_an_integer_folds_in_the_normalizer_not_only_the_printer():
    """``sympy_intdiv_fix`` resolves a known-integer rounding, so consumers see the integer form.

    Deserialization rebuilds an application through ``Basic.__new__``, bypassing the ``eval`` that
    would have folded the wrapper, so a stored rounding arrives unevaluated. The printer has a
    backstop for that, but a backstop only helps the emitted C++ -- range propagation, validation
    and symbol comparison all read the EXPRESSION, and they were seeing a rounding that is the
    identity. Folding it in the normalizer gives every consumer the same view.
    """
    for text in ("ceiling(__int_floor($N, 2) + 1)", "floor(__int_floor($N, 2) + 1)"):
        stored = deserialize_symbolic(text)
        assert stored.args[0].is_integer, text
        folded = sympy_intdiv_fix(stored)
        assert not folded.find(sympy.ceiling), f"{text} -> {folded}"
        assert not folded.find(sympy.floor), f"{text} -> {folded}"


def test_a_stored_floor_over_an_integer_does_not_reach_cpp_as_a_floating_call():
    """The floor counterpart of the ceiling rule: libm ``floor`` returns a double.

    spcl/dace#2550 gave the integer short-circuit to ceilings only, which left this shape emitting
    ``floor(...)`` -- a double where an integer extent belongs, and the same non-integer loop
    predicate that makes OpenMP reject an ``omp for``.
    """
    emitted = symstr(deserialize_symbolic("floor(__int_floor($N, 2) + 1)"), cpp_mode=True)
    assert not re.search(r"(?<![\w])floor\(", emitted), emitted
    assert "/" in emitted or "py_floor(" in emitted, emitted


def test_a_constant_remainder_folds_over_a_provably_nonnegative_numerator():
    """``int_floor(2*P - 1, 2)`` is ``P - 1`` and ``int_ceil(2*P - 1, 2)`` is ``P`` once ``2*P - 1 >= 0`` is provable."""
    assert under(int_floor(2 * P - 1, 2)) == P - 1
    assert under(int_ceil(2 * P - 1, 2)) == P
    assert under(int_floor(3 * P + 5, 3)) == P + 1
    for value in range(1, 9):
        assert (2 * value - 1) // 2 == value - 1
        assert -((1 - 2 * value) // 2) == value


def test_a_constant_remainder_stays_unfolded_when_the_numerator_may_be_negative():
    """At ``K = 0`` the numerator is ``-1``: floor gives -1 but the generated C division gives 0."""
    assert isinstance(under(int_floor(2 * K - 1, 2)), int_floor)


def test_py_floor_floors_a_negative_numerator_and_splits_exactly():
    """``py_floor`` is Python's ``//``: ``floor((q*y + r) / y) == q + floor(r / y)`` holds for every sign, so the
    split needs no assumption, where the truncating ``int_floor`` refuses it."""
    assert py_floor(4 * N + 2, 4) == N
    assert py_floor(-7, 2) == -4 and py_floor(7, -2) == -4 and py_floor(-7, -2) == 3 and py_floor(-8, 2) == -4
    assert py_floor(3 - 5 * N, 5) == -N
    assert py_floor(5 * N - 3, 5) == N - 1
    assert int_floor(5 * N + 3, 5).func is int_floor
    for n in range(-9, 10):
        assert (5 * n + 3) // 5 == n and (3 - 5 * n) // 5 == -n and (5 * n - 3) // 5 == n - 1


@pytest.mark.parametrize("fn", [int_floor, py_floor])
def test_a_unit_divisor_folds_only_an_integer_dividend(fn):
    assert fn(N, 1) == N
    assert fn(N, -1) == -N
    assert fn(N / M, 1).func is fn


def test_int_floor_truncates_numbers_toward_zero():
    assert int_floor(-7, 2) == -3 and int_floor(7, -2) == -3 and int_floor(-7, -2) == 3 and int_floor(-8, 2) == -4
    assert int_floor(7, 2) == 3


if __name__ == "__main__":
    test_unit_denominator_folds_away()
    for fn in (int_floor, int_ceil):
        test_exact_division_yields_the_quotient(fn)
        test_inexact_division_is_left_symbolic(fn)
    for rounding in (sympy.floor, sympy.ceiling):
        test_rounding_of_a_non_integer_expression_is_kept(rounding)
    for rounding, call in ((sympy.floor, "floor"), (sympy.ceiling, "ceil")):
        test_rounding_of_a_non_integer_expression_lowers_to_the_math_call(rounding, call)
    test_ceiling_of_index_arithmetic_is_integer_typed()
    test_ceiling_of_a_float_valued_call_on_integer_symbols_stays_floating()
    test_ceiling_of_an_integer_prints_as_its_argument()
    test_division_by_an_integer_still_rewrites(sympy.floor, py_floor(N, 8))
    test_division_by_an_integer_still_rewrites(sympy.ceiling, int_ceil(N, 8))
    test_division_by_an_integer_still_rewrites(sympy.ceiling, None)
    for args in [(17, 8, 3), (16, 8, 2), (1, 8, 1), (0, 8, 0)]:
        test_numeric_operands_fold(*args)
    for fn in (int_floor, int_ceil):
        test_a_divisor_that_may_be_zero_is_not_folded(fn)
        test_exact_division_reaches_a_symbolic_divisor(fn)
    test_an_inexact_split_needs_the_assumptions_that_make_truncation_flooring(int_floor, K)
    test_an_inexact_split_needs_the_assumptions_that_make_truncation_flooring(int_ceil, K + 1)
    test_a_numerator_that_can_go_negative_is_never_split()
    test_a_strided_slice_extent_folds_to_its_trip_count()
    test_int_floor_floors_in_the_generated_code()
    test_a_stored_rounding_over_an_integer_folds_in_the_normalizer_not_only_the_printer()
    test_a_stored_floor_over_an_integer_does_not_reach_cpp_as_a_floating_call()
    test_a_constant_remainder_folds_over_a_provably_nonnegative_numerator()
    test_a_constant_remainder_stays_unfolded_when_the_numerator_may_be_negative()
    test_py_floor_floors_a_negative_numerator_and_splits_exactly()
    for fn in (int_floor, py_floor):
        test_a_unit_divisor_folds_only_an_integer_dividend(fn)
    test_int_floor_truncates_numbers_toward_zero()
