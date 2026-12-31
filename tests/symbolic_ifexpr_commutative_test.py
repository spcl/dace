# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A conditional expression is a value: SymPy may compare a sum that holds one."""

import pytest
import sympy

from dace import symbolic


# Reproducer: a relational predicate left IfExpr's commutativity unknown, so SymPy read -(a + IfExpr(x >= t, ...)) as
# non-real and comparing it raised TypeError in CloudSC's loop classification (break_anti_dependence, resolve_bindings)
@pytest.mark.parametrize("head", ["IfExpr", "ITE"])
def test_a_negated_sum_with_a_conditional_compares(head):
    expr = symbolic.pystr_to_symbolic(f"-(z0 + {head}(x >= t, 1.0, zf[i]))")

    assert expr.is_extended_real is not False
    assert isinstance(sympy.Ge(symbolic.pystr_to_symbolic("y"), expr), sympy.GreaterThan)


if __name__ == "__main__":
    test_a_negated_sum_with_a_conditional_compares("IfExpr")
    test_a_negated_sum_with_a_conditional_compares("ITE")
