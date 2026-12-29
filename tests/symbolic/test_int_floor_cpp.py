# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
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
from dace.transformation.passes import contract_facts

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


# Reproducer: convt2d_strided_dilated_grouped and convt1d_strided_dilated, whose strided slice was sized
# ``4 * batch * a + b`` for ``4 * batch * ceiling(a + b)``
@pytest.mark.parametrize("rounding", [sympy.ceiling, sympy.floor])
def test_a_rounding_of_an_integer_sum_keeps_its_parentheses(rounding):
    n, k = symbolic.symbol("N", dace.int64), symbolic.symbol("K", dace.int64)
    expr = 4 * n * rounding(n - k) + 1
    assert expr.has(rounding)  # DaCe's symbols are integers by their dtype, which SymPy does not fold by
    assert eval(symstr(expr, cpp_mode=True), {"N": 7, "K": 3}) == 4 * 7 * (7 - 3) + 1


def halves_of(x_dtype: dace.dtypes.typeclass, scope: dict[str, dace.dtypes.typeclass], rounding) -> str:
    """``rounding(x/2 + y/2)`` in C++ where ``scope`` declares the names, after SymPy cached ``x/2`` over an ``x`` of
    ``x_dtype``: equal symbols share its cache, so it hands back that object."""
    sympy.core.cache.clear_cache()
    earlier = dace.symbol("x", x_dtype)
    assert (earlier / 2).free_symbols == {dace.symbol("x")}
    with symbolic.printing_symbol_types(scope):
        return symstr(rounding(dace.symbol("x") / 2 + dace.symbol("y") / 2), cpp_mode=True)


@pytest.mark.parametrize(
    "rounding, printed", [(sympy.floor, "(py_floor(x + y, 2))"), (sympy.ceiling, "(int_ceil(x + y, 2))")]
)
def test_the_scope_types_a_quotient_whatever_object_sympy_cached(rounding, printed) -> None:
    """A float ``x`` built elsewhere made ``floor(x/2 + y/2)`` print ``py_floor(x, 2) + py_floor(y, 2)``: 0 for 1 and 1."""
    assert halves_of(dace.float64, {"x": dace.int64, "y": dace.int64}, rounding) == printed


@pytest.mark.parametrize("rounding, call", [(sympy.floor, "floor"), (sympy.ceiling, "ceil")])
def test_a_floating_operand_keeps_one_exact_rounding(rounding, call) -> None:
    """The half of the integer ``y`` neither leaves the rounding nor truncates inside it."""
    assert halves_of(dace.int64, {"x": dace.float64, "y": dace.int64}, rounding) == f"({call}(((x + y) / (2))))"


def test_generated_code_rounds_a_mixed_quotient_once() -> None:
    types = {"x": dace.float64, "y": dace.int64}
    low, high = (halves_of(dace.int64, types, rounding) for rounding in (sympy.floor, sympy.ceiling))
    sdfg = dace.SDFG("rounds_a_mixed_quotient_once")
    for name, dtype in types.items():
        sdfg.add_symbol(name, dtype)
    sdfg.add_array("out", [2], dace.int64)
    state = sdfg.add_state(is_start_block=True)
    tasklet = state.add_tasklet("store", {}, {"o"}, f"o[0] = {low}; o[1] = {high};", language=dace.Language.CPP)
    state.add_edge(tasklet, "o", state.add_write("out"), None, dace.Memlet("out[0:2]"))
    out = np.zeros(2, np.int64)
    for x, y in ((1.0, 1), (1.5, 1), (-0.5, 1), (0.5, 3)):
        sdfg(out=out, x=x, y=y)
        assert list(out) == [np.floor((x + y) / 2), np.ceil((x + y) / 2)], (x, y)


def test_floor_division_of_nonnegative_symbols_prints_division():
    """A symbol carries no sign: the facts at the printed code prove it."""
    expr = symbolic.pystr_to_symbolic(symstr(K // 2))
    assert symstr(expr, cpp_mode=True) == "(py_floor(K, 2))"
    assert symstr(symbolic.with_c_divisions(expr, K_NONNEGATIVE), cpp_mode=True) == "(((K) / (2)))"
    assert symstr(symbolic.with_c_divisions(K % 2, K_NONNEGATIVE), cpp_mode=True) == "(((K) % (2)))"
    with symbolic.printing_facts(lambda: contract_facts.contract_facts(K)):
        assert symstr(expr, cpp_mode=True) == "(((K) / (2)))"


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
    assert symbolic.py_floor(-sympy.Symbol("S", nonnegative=True, integer=True), -2).func is symbolic.int_floor
    assert symbolic.py_floor(N - 9, 2).func is symbolic.py_floor


@dace.program
def floor_indexed_by_sign(A: dace.int64[16], B: dace.int64[2]):
    B[0] = A[P // 4]
    B[1] = A[N // 4 + 4]


def test_frontend_divides_in_c_only_for_a_positive_symbol():
    """The facts at the generated code prove ``P`` positive, where #2807 reads the SymPy assumption on ``P``."""
    code = floor_indexed_by_sign.to_sdfg().generate_code()[0].clean_code
    assert "py_floor(N, 4)" in code
    with symbolic.printing_facts(lambda: contract_facts.contract_facts(P)):
        assert symstr(P // 4, cpp_mode=True) == "(((P) / (4)))"
        assert symstr(N // 4 + 4, cpp_mode=True) == "(py_floor(N, 4) + 4)"


@pytest.mark.parametrize("numerator,divisor", [(N - 9, 2), (N, 8), (N + 1, 4)])
def test_ceiling_division_on_symbols_rounds_up_for_every_sign(numerator, divisor):
    """Reproducer: a split ``ceiling((N - 9) / 2)`` printed wrongly. The runtime ``int_ceil`` of this branch rounds a
    negative dividend up (see ``test_runtime_division_helpers_match_python_and_c``), so it stays an ``int_ceil``."""
    printed = symstr(sympy.ceiling(numerator / divisor))
    assert "ceiling" not in printed
    expr = symbolic.pystr_to_symbolic(printed)
    for n in range(-9, 10):
        assert expr.subs(N, n) == -(-numerator.subs(N, n) // divisor)


def test_ceiling_division_of_a_nonnegative_symbol_keeps_int_ceil():
    assert symstr(symbolic.with_c_divisions(sympy.ceiling((K + 3) / 4), K_NONNEGATIVE)) == "(int_ceil(K + 3, 4))"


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
    """Reproducer: a quotient of integers that is an integer prints without rounding."""
    for expr in ((2 * N) // 2, N // 1, (N * K) // K, sympy.ceiling(2 * N / 2)):
        assert symstr(symbolic.drop_integer_rounding(expr, frozenset({"N", "K"})), cpp_mode=True) == "N"


def test_division_by_zero_stays_unevaluated():
    assert symbolic.int_floor(7, 0).func is symbolic.int_floor
    assert symbolic.py_floor(7, 0).func is symbolic.py_floor


#: Negative dividend, negative divisor, both negative, and an exact multiple of either sign
CASES = [(a, b) for a in (-7, -8, 0, 7, 8) for b in (-3, -4, 2, 4)]


def truncated(a: int, b: int) -> int:
    quotient = abs(a) // abs(b)
    return quotient if (a < 0) == (b < 0) else -quotient


@pytest.mark.parametrize("a,b", CASES)
def test_symbolic_division_of_negative_numbers_matches_the_references(a, b):
    assert symbolic.py_floor(a, b) == a // b
    assert symbolic.int_floor(a, b) == truncated(a, b)
    assert symbolic.int_ceil(a, b) == -((-a) // b)
    assert symbolic.pystr_to_symbolic(f"py_floor({a}, {b})") == a // b
    assert symbolic.pystr_to_symbolic(f"int_floor({a}, {b})") == truncated(a, b)
    assert symbolic.pystr_to_symbolic(f"({a}) // ({b})") == a // b


def division_sdfg(name: str, code: str) -> dace.SDFG:
    """``out[i] = <code>(a[i], b[i])`` over the cases, in a C++ tasklet that names the runtime helpers (global functions of math.h)."""
    sdfg = dace.SDFG(name)
    for array in ("a", "b", "out"):
        sdfg.add_array(array, [len(CASES)], dace.int64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("cases", {"i": f"0:{len(CASES)}"})
    tasklet = state.add_tasklet("divide", {"x", "y"}, {"o"}, f"o = {code};", language=dace.Language.CPP)
    for array, connector in (("a", "x"), ("b", "y")):
        state.add_memlet_path(
            state.add_read(array), entry, tasklet, dst_conn=connector, memlet=dace.Memlet(f"{array}[i]")
        )
    state.add_memlet_path(tasklet, exit_node, state.add_write("out"), src_conn="o", memlet=dace.Memlet("out[i]"))
    return sdfg


@pytest.mark.parametrize(
    "helper,reference",
    [
        ("py_floor(x, y)", lambda a, b: a // b),
        ("int_floor(x, y)", truncated),
        ("int_ceil(x, y)", lambda a, b: -((-a) // b)),
    ],
    ids=["py_floor", "int_floor", "int_ceil"],
)
def test_runtime_division_helpers_match_python_and_c(helper, reference):
    sdfg = division_sdfg("runtime_division_" + helper.split("(")[0], helper)
    a = np.array([case[0] for case in CASES], dtype=np.int64)
    b = np.array([case[1] for case in CASES], dtype=np.int64)
    out = np.zeros(len(CASES), dtype=np.int64)
    sdfg(a=a, b=b, out=out)
    assert out.tolist() == [reference(x, y) for x, y in CASES]


def divide_in_an_assignment(function: str, a: int, b: int) -> int:
    """The value the generated program computes for the symbolic spelling ``function(A, B)`` on an interstate edge."""
    sdfg = dace.SDFG(f"assignment_{function}_{'n' if a < 0 else 'p'}{abs(a)}_{'n' if b < 0 else 'p'}{abs(b)}")
    for name in ("A", "B", "r"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("out", [1], dace.int64)
    entry, body = sdfg.add_state(), sdfg.add_state()
    sdfg.add_edge(entry, body, dace.InterstateEdge(assignments={"r": f"{function}(A, B)"}))
    tasklet = body.add_tasklet("write", {}, {"o"}, "o = r")
    body.add_edge(tasklet, "o", body.add_write("out"), None, dace.Memlet("out[0]"))
    out = np.zeros(1, dtype=np.int64)
    sdfg(out=out, A=a, B=b)
    return int(out[0])


@pytest.mark.parametrize("a,b", [(-7, 2), (7, -3), (-7, -2), (-8, 4), (8, -4)])
def test_generated_code_divides_negative_numbers_per_function(a, b):
    assert divide_in_an_assignment("py_floor", a, b) == a // b
    assert divide_in_an_assignment("int_floor", a, b) == truncated(a, b)


@dace.program
def frontend_floor_division(A: dace.int64[16], B: dace.int64[8], s: dace.int64, out: dace.int64[4]):
    for i in dace.map[0:8]:
        B[i] = A[(i - 4) // 3 + 8]
    k = N // 2
    j = N // -3
    out[0] = k
    out[1] = j
    out[2] = A[N // 4 + 8]
    m = s // 2 + 1
    out[3] = m


@pytest.mark.parametrize("n", [-7, -8, -9, 6])
def test_frontend_floors_negative_numerators_and_divisors(n):
    A = np.arange(16, dtype=np.int64)
    B = np.zeros(8, dtype=np.int64)
    out = np.zeros(4, dtype=np.int64)
    frontend_floor_division(A, B, np.int64(n), out, N=n)
    assert B.tolist() == [A[(i - 4) // 3 + 8] for i in range(8)]
    assert out.tolist() == [n // 2, n // -3, A[n // 4 + 8], n // 2 + 1]


def test_simplification_rules_hold_for_negative_values():
    """Every rule that rewrites a division keeps its value over negative operands: the truncating ``int_floor``
    is never split or relaxed where it differs from the floor, and ``py_floor`` splits and relaxes exactly."""
    nonnegative = sympy.Symbol("S", nonnegative=True, integer=True)
    rules = {
        "int_floor split refused": lambda x: symbolic.int_floor(5 * x + 3, 5),
        "int_floor negative remainder": lambda x: symbolic.int_floor(5 * x - 3, 5),
        "py_floor split": lambda x: symbolic.py_floor(5 * x + 3, 5),
        "py_floor negative remainder": lambda x: symbolic.py_floor(5 * x - 3, 5),
        "py_floor negative divisor": lambda x: symbolic.py_floor(3 - 5 * x, -5),
        "relax_int_floor of py_floor": lambda x: symbolic.relax_int_floor(symbolic.py_floor(x - 9, 2)),
        "relax_int_floor of int_floor": lambda x: symbolic.relax_int_floor(symbolic.int_floor(x - 9, 2)),
    }
    references = {
        "int_floor split refused": lambda n: truncated(5 * n + 3, 5),
        "int_floor negative remainder": lambda n: truncated(5 * n - 3, 5),
        "py_floor split": lambda n: (5 * n + 3) // 5,
        "py_floor negative remainder": lambda n: (5 * n - 3) // 5,
        "py_floor negative divisor": lambda n: (3 - 5 * n) // -5,
        "relax_int_floor of py_floor": lambda n: (n - 9) // 2,
        "relax_int_floor of int_floor": lambda n: truncated(n - 9, 2),
    }
    for name, build in rules.items():
        expr = build(N)
        for n in range(-9, 10):
            assert expr.subs(N, n) == references[name](n), (name, n)
    # Nonnegative operands: the truncation is the floor, so it relaxes
    relaxed = symbolic.relax_int_floor(symbolic.int_floor(nonnegative, 2))
    assert isinstance(relaxed, sympy.floor)
    assert isinstance(symbolic.relax_int_floor(symbolic.int_floor(N, 2)), symbolic.int_floor)


@dace.program
def map_range_floor(out: dace.int64[16]):
    for i in dace.map[0 : N // 4 + 5]:
        out[i] = 1


@pytest.mark.parametrize("n", [-7, -8, 6])
def test_a_map_range_floors_its_division(n):
    out = np.zeros(16, dtype=np.int64)
    map_range_floor(out, N=n)
    assert out.sum() == n // 4 + 5


if __name__ == "__main__":
    test_the_scope_types_a_quotient_whatever_object_sympy_cached(sympy.floor, "(py_floor(x + y, 2))")
    test_the_scope_types_a_quotient_whatever_object_sympy_cached(sympy.ceiling, "(int_ceil(x + y, 2))")
    test_a_floating_operand_keeps_one_exact_rounding(sympy.floor, "floor")
    test_a_floating_operand_keeps_one_exact_rounding(sympy.ceiling, "ceil")
    test_generated_code_rounds_a_mixed_quotient_once()
    test_floor_division_in_an_sdfg_string_is_py_floor()
    test_floor_division_on_symbols_is_py_floor_and_round_trips()
    test_floor_division_of_nonnegative_symbols_prints_division()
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
    test_simplification_rules_hold_for_negative_values()
    for n in (-7, -8, -9, 6):
        test_frontend_floors_negative_numerators_and_divisors(n)
    for n in (-7, -8, 6):
        test_a_map_range_floors_its_division(n)
    for a, b in CASES:
        test_symbolic_division_of_negative_numbers_matches_the_references(a, b)
    test_runtime_division_helpers_match_python_and_c("py_floor(x, y)", lambda a, b: a // b)
    test_runtime_division_helpers_match_python_and_c("int_floor(x, y)", truncated)
    test_runtime_division_helpers_match_python_and_c("int_ceil(x, y)", lambda a, b: -((-a) // b))
    for a, b in [(-7, 2), (7, -3), (-7, -2), (-8, 4), (8, -4)]:
        test_generated_code_divides_negative_numbers_per_function(a, b)


def test_a_clamped_extent_over_an_integer_symbol_divides_as_nonnegative_integers():
    """A DaCe symbol carries its integer type in its dtype, not as a SymPy assumption. A tile DSL prints the truncating
    ``int_floor(Max(0, N - 1), 512)`` as the floor only where the operands prove the two agree."""
    n = symbolic.symbol("N", dace.int64)
    assert symbolic.nonnegative_integers(sympy.Max(0, n - 1), sympy.Integer(512))
    assert not symbolic.nonnegative_integers(n - 1, sympy.Integer(512))
