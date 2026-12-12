# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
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


if __name__ == "__main__":
    test_equal_arms_fold_to_the_arm()
    test_different_arms_stay_conditional()
