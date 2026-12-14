# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Narrowing of DaCe's loosely typed symbolic and subset unions to sympy and ``Range`` types."""

import sympy

from dace import subsets, symbolic

SymbolicLike = sympy.Basic | symbolic.SymExpr | int | float | str


def as_basic(value: SymbolicLike) -> sympy.Basic:
    """``value`` as a sympy ``Basic`` (relationals included); raises ``TypeError`` otherwise."""
    expr = value.expr if isinstance(value, symbolic.SymExpr) else value
    if isinstance(expr, (int, float, str)):
        expr = symbolic.pystr_to_symbolic(expr)
    if not isinstance(expr, sympy.Basic):
        raise TypeError(f"{expr!r} is not a sympy object")
    return expr


def as_expr(value: SymbolicLike) -> sympy.Expr:
    """``value`` as a sympy ``Expr``; raises ``TypeError`` for a relational or boolean."""
    expr = as_basic(value)
    if not isinstance(expr, sympy.Expr):
        raise TypeError(f"{expr!r} is not a sympy expression")
    return expr


def simplified(value: SymbolicLike) -> sympy.Expr:
    return as_expr(symbolic.simplify(as_expr(value)))


def as_range(subset: subsets.Subset | None) -> subsets.Range:
    """``subset`` as a ``Range``; raises ``TypeError`` for ``None`` or a ``SubsetUnion``."""
    if not isinstance(subset, subsets.Range):
        raise TypeError(f"expected a Range subset, got {type(subset).__name__}")
    return subset
