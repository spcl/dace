# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``int_floor`` is C's truncating ``/``; ``py_floor`` is Python's floor division.

``-7 // 2`` is -4 in Python and C's ``-7 / 2`` is -3: the two agree only on a nonnegative dividend and a positive
divisor. ``//`` in an SDFG string, in the Python frontend, on a ``SymExpr`` and on sympy symbols (``floor(a / b)``)
is ``py_floor``, which keeps its name when printed so it survives a round trip through an SDFG string. Truncating
division is spelled ``int_floor(a, b)``.
"""

import numpy as np
import pytest
import sympy

import dace
from dace import symbolic
from dace.symbolic import symstr

N = dace.symbol("N")
P = dace.symbol("P", positive=True)
K = dace.symbol("K")
K_NONNEGATIVE = symbolic.Facts([symbolic.predicate_relation(symbolic.Predicate.NONNEGATIVE, K)], frozenset({"K"}))


def test_floor_division_in_an_sdfg_string_is_py_floor():
    expr = symbolic.pystr_to_symbolic("N // 2")
    assert isinstance(expr, symbolic.py_floor)
    assert symstr(expr) == "(py_floor(N, 2))"
    assert symstr(expr, cpp_mode=True) == "(py_floor(N, 2))"
    assert symbolic.pystr_to_symbolic("-7 // 2") == -4
    assert symbolic.pystr_to_symbolic("int_floor(-7, 2)") == -3


def test_floor_division_on_symbols_is_py_floor_and_round_trips():
    expr = symbolic.pystr_to_symbolic(symstr(N // 2))
    assert expr.func is symbolic.py_floor
    assert symstr(expr) == "(py_floor(N, 2))"
    assert symstr(expr, cpp_mode=True) == "(py_floor(N, 2))"


def test_floor_division_of_nonnegative_symbols_prints_division():
    expr = symbolic.pystr_to_symbolic(symstr(K // 2))
    assert symstr(expr, cpp_mode=True) == "(py_floor(K, 2))"
    with symbolic.printing_facts(lambda: K_NONNEGATIVE):
        assert symstr(expr, cpp_mode=True) == "(((K) / (2)))"


def test_looking_up_the_printing_facts_may_print_a_division():
    """Reproducer: type inference prints a map's range while its facts are derived, which recursed forever."""

    def lookup() -> symbolic.Facts:
        assert symstr(K // 4, cpp_mode=True) == "(py_floor(K, 4))"
        return K_NONNEGATIVE

    with symbolic.printing_facts(lookup):
        assert symstr(K // 2, cpp_mode=True) == "(((K) / (2)))"
        assert symstr(K // 4, cpp_mode=True) == "(((K) / (4)))"


def test_int_floor_truncates_and_py_floor_floors():
    assert symbolic.int_floor(-7, 2) == -3
    assert symbolic.int_floor(7, -2) == -3
    assert symbolic.int_floor(7, 2) == 3
    assert symbolic.int_floor(-7.0, 2) == -3
    assert symbolic.int_floor(-7.5, 2) == -3
    assert symbolic.py_floor(-7, 2) == -4
    assert symbolic.py_floor(7, -2) == -4
    assert symbolic.py_floor(7, 2) == 3


def test_explicit_int_floor_keeps_its_name_in_python_and_divides_in_cpp():
    expr = symbolic.pystr_to_symbolic("int_floor(N, 2)")
    assert expr.func is symbolic.int_floor
    assert symstr(expr) == "(int_floor(N, 2))"
    assert symstr(expr, cpp_mode=True) == "(((N) / (2)))"


@dace.program
def floor_indexed_copy(A: dace.int64[4], B: dace.int64[1]):
    B[0] = A[N // 2 + 4]


def test_floor_division_negative_operand_in_memlet_index():
    A = np.arange(4, dtype=np.int64)
    B = np.full(1, -1, dtype=np.int64)
    floor_indexed_copy(A, B, N=-7)
    assert B[0] == A[(-7) // 2 + 4]


@dace.program
def floor_assigned_trip_count(B: dace.int64[8]):
    M = (N - 9) // 2 + 5
    for i in range(M):
        B[i] = 1


def test_floor_division_negative_operand_in_symbol_assignment():
    B = np.zeros(8, dtype=np.int64)
    floor_assigned_trip_count(B, N=2)
    assert B.sum() == (2 - 9) // 2 + 5


@pytest.mark.parametrize("numerator,divisor", [(N - 9, 2), (N + 1, 4), (2 * N + 3, 2), (N + 1, -3)])
def test_floor_division_of_a_sum_on_symbols_is_py_floor(numerator, divisor):
    """Reproducer: sympy splits ``(N - 9) / 2``, and the printed ``floor(int_floor(N, 2) - 9/2)`` was wrong."""
    printed = symstr(numerator // divisor)
    assert "floor(" not in printed.replace("py_floor(", "")
    expr = symbolic.pystr_to_symbolic(printed)
    for n in range(-9, 10):
        assert expr.subs(N, n) == numerator.subs(N, n) // divisor


def test_py_floor_simplifies_where_it_is_exact():
    nonnegative = sympy.Symbol("S", integer=True, nonnegative=True)
    assert symbolic.py_floor(N, -1) == -N
    assert symbolic.py_floor(2 * N + 3, 2) == N + 1
    assert symbolic.py_floor(-nonnegative, -2).func is symbolic.int_floor
    assert symbolic.py_floor(N - 9, 2).func is symbolic.py_floor


@dace.program
def floor_indexed_by_sign(A: dace.int64[16], B: dace.int64[2]):
    B[0] = A[P // 4]
    B[1] = A[N // 4 + 4]


def test_frontend_divides_in_c_only_for_a_positive_symbol():
    code = floor_indexed_by_sign.to_sdfg().generate_code()[0].clean_code
    assert "(P / 4)" in code
    assert "py_floor(N, 4)" in code


@pytest.mark.parametrize("numerator,divisor", [(N - 9, 2), (N, 8), (N + 1, 4)])
def test_ceiling_division_on_symbols_rounds_up_for_every_sign(numerator, divisor):
    """Reproducer: a split ``ceiling((N - 9) / 2)`` printed wrongly, and C++ ``int_ceil`` rounds a negative N wrongly."""
    printed = symstr(sympy.ceiling(numerator / divisor))
    assert "int_ceil" not in printed and "ceiling" not in printed
    expr = symbolic.pystr_to_symbolic(printed)
    for n in range(-9, 10):
        assert expr.subs(N, n) == -(-numerator.subs(N, n) // divisor)


def test_ceiling_division_of_a_nonnegative_symbol_keeps_int_ceil():
    with symbolic.printing_facts(lambda: K_NONNEGATIVE):
        assert symstr(sympy.ceiling((K + 3) / 4)) == "(int_ceil(K + 3, 4))"


def test_unit_divisor_does_not_drop_the_rounding_of_a_fraction():
    """Reproducer: ``ceiling(-N / py_floor(M, 2))`` lost its rounding through a divisor-of-minus-one shortcut."""
    M = dace.symbol("M")
    rewritten = symbolic.sympy_intdiv_fix(sympy.ceiling(-N / symbolic.py_floor(M, 2)))
    assert rewritten.subs({N: 7, M: 6}) == -(-(-7) // (6 // 2))
    assert symbolic.py_floor(N / M, 1).func is symbolic.py_floor
    assert symbolic.int_floor(N / M, -1).func is symbolic.int_floor


def test_floor_over_a_product_divisor_recombines():
    """Reproducer: ``floor((4n - 3) / (2m))`` became ``py_floor(2*n - 3/2, m)``."""
    M = dace.symbol("M")
    rewritten = symbolic.sympy_intdiv_fix(sympy.floor((4 * N - 3) / (2 * M)))
    for n in range(-9, 10):
        for m in (-3, -1, 1, 2):
            assert rewritten.subs({N: n, M: m}) == (4 * n - 3) // (2 * m)


def test_nested_ceiling_rounds_up_for_a_negative_divisor():
    """Reproducer: ``ceiling(ceiling(x) / -3)`` built a C++ ``int_ceil`` with a negative divisor."""
    positive = dace.symbol("Q", positive=True)
    rewritten = symbolic.sympy_intdiv_fix(sympy.ceiling(sympy.ceiling(positive / 3) / -3))
    assert "int_ceil(int_ceil" not in symstr(rewritten)
    for q in range(1, 20):
        assert rewritten.subs(positive, q) == -(-(-(-q // 3)) // -3)


def test_a_division_that_leaves_no_rounding_prints_no_rounding():
    """Reproducer: ``(2 * N) // 2`` is ``floor(N)`` in SymPy, which C++ code called on an integer loop bound."""
    for expr in ((2 * N) // 2, N // 1, (N * K) // K, sympy.ceiling(2 * N / 2)):
        assert symstr(expr, cpp_mode=True) == "N"


def test_division_by_zero_stays_unevaluated():
    assert symbolic.int_floor(7, 0).func is symbolic.int_floor
    assert symbolic.py_floor(7, 0).func is symbolic.py_floor


if __name__ == "__main__":
    test_floor_division_in_an_sdfg_string_is_py_floor()
    test_floor_division_on_symbols_is_py_floor_and_round_trips()
    test_floor_division_of_nonnegative_symbols_prints_division()
    test_looking_up_the_printing_facts_may_print_a_division()
    test_int_floor_truncates_and_py_floor_floors()
    test_explicit_int_floor_keeps_its_name_in_python_and_divides_in_cpp()
    test_floor_division_negative_operand_in_memlet_index()
    test_floor_division_negative_operand_in_symbol_assignment()
    test_floor_division_of_a_sum_on_symbols_is_py_floor(N - 9, 2)
    test_floor_division_of_a_sum_on_symbols_is_py_floor(N + 1, 4)
    test_floor_division_of_a_sum_on_symbols_is_py_floor(2 * N + 3, 2)
    test_floor_division_of_a_sum_on_symbols_is_py_floor(N + 1, -3)
    test_py_floor_simplifies_where_it_is_exact()
    test_frontend_divides_in_c_only_for_a_positive_symbol()
    test_ceiling_division_on_symbols_rounds_up_for_every_sign(N - 9, 2)
    test_ceiling_division_on_symbols_rounds_up_for_every_sign(N, 8)
    test_ceiling_division_on_symbols_rounds_up_for_every_sign(N + 1, 4)
    test_ceiling_division_of_a_nonnegative_symbol_keeps_int_ceil()
    test_unit_divisor_does_not_drop_the_rounding_of_a_fraction()
    test_floor_over_a_product_divisor_recombines()
    test_nested_ceiling_rounds_up_for_a_negative_divisor()
    test_a_division_that_leaves_no_rounding_prints_no_rounding()
    test_division_by_zero_stays_unevaluated()
