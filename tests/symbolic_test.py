# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.

from sympy import Max, Min

import dace
from dace import symbolic
from dace.symbolic import simplify_ext, symbol


def test_simplify_ext_min() -> None:
    N = symbol("N")

    assert simplify_ext(Min(N, 4) + 1) == Min(N + 1, 5)
    assert simplify_ext(Max(N, 4) + 1) == Max(N + 1, 5)

    untouched = Min(N, 4)
    assert simplify_ext(untouched) == untouched


def test_affine_coefficients() -> None:
    i, N = symbol("i"), symbol("N")
    assert symbolic.affine_coefficients(i * N + 2 * i + 1, i) == (N + 2, 1)
    assert symbolic.affine_coefficients(N, i) == (0, N)
    assert symbolic.affine_coefficients(5, i) == (0, 5)
    # Symbols are matched by name
    assert symbolic.affine_coefficients(symbol("i", nonnegative=True) * 3, i) == (3, 0)
    assert symbolic.affine_coefficients(i * i, i) is None
    assert symbolic.affine_coefficients(symbolic.int_floor(i, 2), i) is None


def test_integer_quotient() -> None:
    M, N = symbol("M"), symbol("N")
    assert symbolic.integer_quotient(M * N + N, N) == M + 1
    assert symbolic.integer_quotient(symbol("N", positive=True) * 4, 2 * N) == 2
    assert symbolic.integer_quotient(N, 2) is None
    assert symbolic.integer_quotient(M, N) is None


if __name__ == "__main__":
    test_affine_coefficients()
    test_integer_quotient()
    test_simplify_ext_min()


def test_ifexpr_derivative() -> None:
    # ``IfExpr`` differentiates like ``sympy.Piecewise``: values are differentiated, the
    # condition is kept. Differentiating the (relational) condition used to raise
    # ``AttributeError: 'GreaterThan' object has no attribute 'diff'``.
    x, y = symbol("x"), symbol("y")
    expr = symbolic.IfExpr(x >= y, x * x, y)
    assert expr.diff(x) == symbolic.IfExpr(x >= y, 2 * x, 0)
    assert expr.diff(y) == symbolic.IfExpr(x >= y, 0, 1)


def test_boolean_function_derivative() -> None:
    # Truth values are piecewise constant.
    x, y, z = symbol("x"), symbol("y"), symbol("z")
    assert symbolic.OR(x >= y, y >= z).diff(x) == 0
    assert symbolic.AND(x >= y, y >= z).diff(x) == 0


def test_simplify_comparison_with_ternary() -> None:
    # Simplifying a comparison calls ``(lhs - rhs).equals(0)``, which differentiates; with a
    # ternary on one side this used to raise ``AttributeError``.
    symbolic.simplify(symbolic.pystr_to_symbolic("(x if x >= y else x) >= x"))
    symbolic.simplify(symbolic.pystr_to_symbolic("(x if (x >= y or y >= z) else y) >= x"))


def test_memlet_propagation_with_ternary_map_range() -> None:
    # Memlet propagation simplifies the propagated volume, which contains the map range.
    sdfg = dace.SDFG("ternary_map_range")
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_array("B", ["N"], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "copy",
        {"i": "0:(N if (N if N >= M else N) >= N else M)"},
        {"a": dace.Memlet("A[i]")},
        "b = a",
        {"b": dace.Memlet("B[i]")},
        external_edges=True,
    )
    sdfg.validate()


def test_variable_with_the_name_of_a_sympy_function() -> None:
    for name in ("shape", "field", "limit", "test", "div", "bin", "sum"):
        assert symbolic.pystr_to_symbolic(f"{name} * 2 + 1") == symbolic.symbol(name) * 2 + 1
    assert symbolic.pystr_to_symbolic("ceiling(limit / 2)").free_symbols == {symbolic.symbol("limit")}
