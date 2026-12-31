# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A conditional expression whose arms are equal is that arm: the predicate decides nothing."""

from dace import symbolic


# Reproducer: VT map ranges carried IfExpr(Eq(jb, endblk), 1, 1) after HoistSymbolAssignments folded get_indices
def test_equal_arms_fold_to_the_arm():
    folded = symbolic.pystr_to_symbolic("(1 if jb == endblk else 1)")
    assert folded == 1
    nested = symbolic.pystr_to_symbolic("((e if jb == b else n) if jb == s else (e if jb == b else n))")
    assert nested == symbolic.pystr_to_symbolic("e if jb == b else n")


def test_different_arms_stay_conditional():
    expr = symbolic.pystr_to_symbolic("e if jb == b else n")
    assert isinstance(expr, symbolic.IfExpr)


# Reproducer (never remove): a map range held ``jb != s`` and the memlet of the read ``s != jb``, so the store was not
# seen to cover the read (ICON solve_nh, block loops jb_8 and jb_17)
def test_the_order_of_the_sides_of_an_equality_makes_no_difference():
    for test, mirrored in (("jb == s", "s == jb"), ("jb != s", "s != jb"), ("jb == 3", "3 == jb")):
        first, second = (symbolic.pystr_to_symbolic(f"(e if {text} else n)") for text in (test, mirrored))
        assert first == second and symbolic.pystr_to_symbolic(symbolic.symstr(first)) == first
    assert symbolic.pystr_to_symbolic("(e if jb < s else n)") != symbolic.pystr_to_symbolic("(e if s < jb else n)")


if __name__ == "__main__":
    test_equal_arms_fold_to_the_arm()
    test_different_arms_stay_conditional()
    test_the_order_of_the_sides_of_an_equality_makes_no_difference()
