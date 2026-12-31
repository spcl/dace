# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later

import pytest
import sympy
from sympy import Max, Min

import dace
from dace import symbolic
from dace.symbolic import pystr_to_symbolic, shapes_equal, simplify_ext, symbol


def test_simplify_ext_min() -> None:
    N = symbol("N")

    assert simplify_ext(Min(N, 4) + 1) == Min(N + 1, 5)
    assert simplify_ext(Max(N, 4) + 1) == Max(N + 1, 5)

    untouched = Min(N, 4)
    assert simplify_ext(untouched) == untouched


def test_shapes_equal_compares_by_name() -> None:
    """Two instances of one name -- what a rebuilt descriptor and a reparsed bound produce -- are
    the same dimension."""
    wide = symbol("SEQ", dace.int32)
    narrow = symbol("SEQ", dace.int64)
    parsed = pystr_to_symbolic("SEQ")

    assert shapes_equal([4, wide], [4, narrow])
    assert shapes_equal([wide, narrow], [parsed, parsed])
    assert shapes_equal([wide * 2], [narrow * 2])
    assert shapes_equal([], [])

    # a genuine mismatch must still be reported, in rank and in extent
    assert not shapes_equal([4, wide], [4, wide, 1])
    assert not shapes_equal([4, wide], [5, wide])
    assert not shapes_equal([wide], [symbol("SOTHER")])
    assert not shapes_equal([wide + 1], [narrow])


def test_refold_booleans_folds_literal_arms():
    """The parser builds non-evaluating AND/OR nodes; refold_booleans re-constructs them so a
    literal arm short-circuits even when the other arm is an unresolved relational (cloudsc:
    ``AND(False, k >= m)`` guarded a dead branch that DeadStateElimination could not prune)."""
    import sympy

    from dace.symbolic import pystr_to_symbolic, refold_booleans

    assert refold_booleans(pystr_to_symbolic("(k < k) and (k >= m)")) is sympy.false
    assert refold_booleans(pystr_to_symbolic("(k <= k) or (k >= m)")) is sympy.true
    # A nested literal folds bottom-up; an undecidable pair stays symbolic.
    assert refold_booleans(pystr_to_symbolic("((k < k) or (k > m)) and (k < n)")) == refold_booleans(
        pystr_to_symbolic("(k > m) and (k < n)")
    )
    folded = refold_booleans(pystr_to_symbolic("(k < m) and (k < n)"))
    assert str(folded.func) == "AND"


def test_and_or_of_two_symbolic_booleans_keep_both_operands():
    """``AND``/``OR`` evaluated two symbolic booleans with Python's ``and``/``or``, which returns one
    operand: ``(not p) and (not q)`` became ``not q``. ConditionFusion writes simplified guards back
    from these trees, so the dropped conjunct reached the generated code."""
    import sympy

    from dace.symbolic import pystr_to_symbolic

    p, q = sympy.symbols("p q")
    for text, want in (
        ("(not p) and (not q)", sympy.And(~p, ~q)),
        ("(not p) or (not q)", sympy.Or(~p, ~q)),
        ("p and ((not p) and (not q))", sympy.false),
    ):
        parsed = pystr_to_symbolic(text)
        for pv in (False, True):
            for qv in (False, True):
                assert parsed.subs({p: pv, q: qv}) == want.subs({p: pv, q: qv}), (text, parsed, pv, qv)


def test_floordiv_on_a_symbol_is_py_floor():
    """One extent must have ONE spelling. Python's ``//`` on a symbol is ``py_floor``, as on a ``SymExpr``, where
    sympy's inherited ``floor(x/y)`` compared unequal to the parsed spelling. ``//`` in an SDFG string is ``py_floor``
    as well."""
    from dace.symbolic import equal, pystr_to_symbolic, symbol

    n = symbol("n", dtype=dace.int64, positive=True)
    assert equal(n // 2, pystr_to_symbolic("py_floor(n, 2)")) is True
    assert equal(64 // n, pystr_to_symbolic("py_floor(64, n)")) is True
    assert equal(n // 2, pystr_to_symbolic("n // 2")) is True


def test_relax_int_floor_hands_the_solver_a_head_it_can_invert():
    """``py_floor`` is a bare Function to sympy, which raises rather than declining on one."""
    from dace.symbolic import pystr_to_symbolic, relax_int_floor

    assert str(relax_int_floor(pystr_to_symbolic("py_floor(h - 7, 2) + 1"))) == "floor(h/2 - 7/2) + 1"
    # A truncation of unknown sign is not a floor: it stays a head the solver refuses
    assert str(relax_int_floor(pystr_to_symbolic("(h - 7) // 2 + 1"))) == "floor(h/2 - 7/2) + 1"
    assert str(relax_int_floor(pystr_to_symbolic("int_floor(h - 7, 2) + 1"))) == "int_floor(h - 7, 2) + 1"
    assert str(relax_int_floor(pystr_to_symbolic("int_ceil(h, 2)"))) == "ceiling(h/2)"


def test_a_floor_of_a_floor_by_an_integer_is_one_floor():
    """``h // 2 // 2`` and ``h // 4`` size one tensor of a U-Net's encoder; ``h // 2 // 3`` still differs from
    ``h // 2``."""
    assert not symbolic.inequal_symbols(
        pystr_to_symbolic("py_floor(py_floor(h, 2), 2)"), pystr_to_symbolic("py_floor(h, 4)")
    )
    assert str(symbolic.comparable(pystr_to_symbolic("py_floor(py_floor(py_floor(h, 2), 2), 3)"))) == "floor(h/12)"
    assert symbolic.inequal_symbols(
        pystr_to_symbolic("py_floor(py_floor(h, 2), 3)"), pystr_to_symbolic("py_floor(h, 2)")
    )


@pytest.mark.parametrize("text", ["N - 1 < M", "i + 2*j", "x ^ 2", "min(a, b)", "a\n+ b", "True", "3.5e-3"])
@pytest.mark.parametrize("evaluate", [None, True, False])
def test_string_parse_on_the_shared_namespace_matches_sympify(text: str, evaluate: bool | None) -> None:
    expected = sympy.sympify(text, symbolic._PYSTR2SYM_locals, evaluate=evaluate)
    assert sympy.srepr(symbolic.sympify_text(text, evaluate)) == sympy.srepr(expected)


def test_string_parse_error_is_a_sympify_error() -> None:
    with pytest.raises(sympy.SympifyError):
        symbolic.sympify_text("1 +", None)


def test_parse_leaves_the_shared_namespace_unchanged() -> None:
    before = dict(symbolic.SYMPY_PARSER_GLOBALS)
    symbolic.sympify_text("sqrt(x) + pi + x ^ y", None)
    assert symbolic.SYMPY_PARSER_GLOBALS == before


def dace_renaming(expr: sympy.Basic) -> dict:
    return {atom: symbol(atom.name, dace.int64) for atom in expr.atoms(sympy.Symbol)}


@pytest.mark.parametrize("text", ["i + 1 < N", "Min(i, N - 1) + 2*j**2", "py_floor(N, 2) >= j"])
def test_renaming_plain_symbols_matches_subs(text: str) -> None:
    raw = symbolic.sympify_text(text, None)
    repl = dace_renaming(raw)
    renamed = symbolic.rename_symbols(raw, repl)
    assert sympy.srepr(renamed) == sympy.srepr(raw.subs(repl))


def test_renaming_under_a_piecewise_matches_subs() -> None:
    x = sympy.Symbol("x")
    raw = sympy.Piecewise((x, x < 0), (x + 1, True))
    repl = dace_renaming(raw)
    assert sympy.srepr(symbolic.rename_symbols(raw, repl)) == sympy.srepr(raw.subs(repl))


def test_renaming_two_symbols_of_one_name_matches_subs() -> None:
    plain, typed = sympy.Symbol("N"), symbol("N", dace.int32)
    raw = plain + 2 * typed
    repl = {plain: symbol("N", dace.int64), typed: symbol("N", dace.uint8)}
    assert sympy.srepr(symbolic.rename_symbols(raw, repl)) == sympy.srepr(raw.subs(repl))


@pytest.mark.parametrize("name", ["rf", "input", "conj", "N"])
def test_a_container_named_like_a_parser_builtin_parses_as_a_subscript(name: str) -> None:
    # ``rf`` is sympy's RisingFactorial, ``input`` a Python builtin: a subscript on a container of that
    # name must stay a subscript on a symbol of that name.
    parsed = symbolic.pystr_to_symbolic(f"{name}[__i0, __i1 + j]")
    assert isinstance(parsed, symbolic.Subscript)
    assert isinstance(parsed.args[0], sympy.Symbol) and parsed.args[0].name == name


def test_a_strided_thread_block_extent_overapproximates_to_its_full_tile() -> None:
    """examinimd on GPU: a thread-block map of step 4 over a 256-wide tile has 64 threads, partial last tile or not."""
    g, n = symbol("g"), symbol("n")
    extent = sympy.ceiling(-g / 4 + Min(g + 255, 4 * n**3 - 1) / 4 + sympy.Rational(1, 4))
    assert symbolic.overapproximate(extent) == 64


def test_a_tile_clipped_by_a_ceiling_bound_overapproximates_to_its_full_tile() -> None:
    """stockham_fft on GPU: a 16-wide tile clipped at ``ceiling(R**k) - 1`` has 16 threads; the ``ceiling`` around the
    clip hid that, and the extent then conflicted with the kernel's ``gpu_block_size`` of 16."""
    g, r, k = symbol("g"), symbol("R"), symbol("k")
    extent = -g + sympy.ceiling(Min(g + 15, sympy.ceiling(r**k) - 1)) + 1
    assert symbolic.overapproximate(extent) == 16
    # Only an integer-valued argument loses its ceiling: a fractional one still rounds up.
    assert symbolic.overapproximate(sympy.ceiling(Min(symbol("N"), sympy.Rational(9, 2)))) == 5


# Reproducer: ``E1`` parsed as sympy's exponential integral, so ``E1 + 1`` raised TypeError.
def test_a_symbol_named_e1_is_a_symbol():
    expr = pystr_to_symbolic("E0 * E1 + 1")
    assert {str(s) for s in expr.free_symbols} == {"E0", "E1"}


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


if __name__ == "__main__":
    test_simplify_ext_min()
    test_shapes_equal_compares_by_name()
    test_refold_booleans_folds_literal_arms()
    test_and_or_of_two_symbolic_booleans_keep_both_operands()
    test_floordiv_on_a_symbol_is_py_floor()
    test_relax_int_floor_hands_the_solver_a_head_it_can_invert()
    test_a_floor_of_a_floor_by_an_integer_is_one_floor()
    test_a_strided_thread_block_extent_overapproximates_to_its_full_tile()
    test_a_tile_clipped_by_a_ceiling_bound_overapproximates_to_its_full_tile()
    test_a_symbol_named_e1_is_a_symbol()
    test_ifexpr_derivative()
    test_boolean_function_derivative()
    test_simplify_comparison_with_ternary()
    test_memlet_propagation_with_ternary_map_range()
    for text in ("N - 1 < M", "i + 2*j", "x ^ 2", "min(a, b)", "a\n+ b", "True", "3.5e-3"):
        for evaluate in (None, True, False):
            test_string_parse_on_the_shared_namespace_matches_sympify(text, evaluate)
    test_string_parse_error_is_a_sympify_error()
    test_parse_leaves_the_shared_namespace_unchanged()
    for text in ("i + 1 < N", "Min(i, N - 1) + 2*j**2", "py_floor(N, 2) >= j"):
        test_renaming_plain_symbols_matches_subs(text)
    test_renaming_under_a_piecewise_matches_subs()
    test_renaming_two_symbols_of_one_name_matches_subs()
    for name in ("rf", "input", "conj", "N"):
        test_a_container_named_like_a_parser_builtin_parses_as_a_subscript(name)
