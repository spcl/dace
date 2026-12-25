# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``IfExpr``, ``OR`` and ``AND`` fold only on literal booleans; symbolic predicates keep every operand."""

import pytest
import sympy

import dace
from dace import symbolic


@pytest.mark.parametrize("predicate", ["not x", "(x > 0) and (not y)", "x or (not y)"])
def test_a_symbolic_predicate_keeps_both_arms(predicate: str):
    # Reproducer: ``(a if not x else b)`` parsed to ``a``
    expr = symbolic.pystr_to_symbolic(f"(a if ({predicate}) else b)")
    assert isinstance(expr, symbolic.IfExpr), expr
    assert {"a", "b"} <= {str(s) for s in expr.free_symbols}, expr


def test_symbolic_or_and_keep_both_operands():
    # Reproducer: ``(not p) or (not q)`` parsed to ``not p``, ``(not p) and (not q)`` to ``not q``
    for op in ("or", "and"):
        expr = symbolic.pystr_to_symbolic(f"(not p) {op} (not q)")
        assert {"p", "q"} <= {str(s) for s in expr.free_symbols}, expr


def test_literal_booleans_still_fold():
    assert symbolic.pystr_to_symbolic("(a if (2 > 0) else b)") == symbolic.pystr_to_symbolic("a")
    assert symbolic.pystr_to_symbolic("(a if (0 > 0) else b)") == symbolic.pystr_to_symbolic("b")


def test_a_literal_operand_short_circuits():
    p = symbolic.pystr_to_symbolic("p")
    assert symbolic.OR(sympy.true, p) == sympy.true
    assert symbolic.OR(sympy.false, p) == p
    assert symbolic.AND(sympy.false, p) == sympy.false
    assert symbolic.AND(p, sympy.true) == p


def test_an_interstate_edge_reads_every_operand():
    edge = dace.InterstateEdge(assignments={"f": "(1 if (not x) else b)"})
    assert {"x", "b"} <= set(edge.read_symbols())


# Reproducer: ArgMaxLift simplified a CloudSC index holding a comparison of an IfExpr over a comparison; sympy's
# relational simplify differentiates the sides and raised ('LessThan' object has no attribute 'diff')
def test_a_comparison_of_an_ifexpr_over_a_comparison_simplifies_without_raising():
    ratio = (
        "-(-2.0*zqe_0 + 2.0*zqsice[j, k - 1]*IfExpr(OR(ztp1[j, k - 1] >= scal_rtt, Eq(scal_nssopt, 0)), 1.0, "
        "zfokoop[j]))/Max(1.0e-14, 1.0 - za[j, k - 1])"
    )
    expr = symbolic.pystr_to_symbolic(f"i + IfExpr({ratio} > 0, 1, 0) - i")
    offset = symbolic.simplify(expr)
    assert "i" not in {str(s) for s in offset.free_symbols}, offset


if __name__ == "__main__":
    pytest.main([__file__])
