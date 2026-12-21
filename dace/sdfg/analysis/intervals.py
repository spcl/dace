# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Integer intervals with symbolic bounds, and comparisons that hold for all values of their symbols."""

from typing import NamedTuple

import sympy

from dace import symbolic


def _split_min_max(expr: sympy.Expr) -> tuple[sympy.Expr, sympy.Expr] | None:
    """``(t, r)`` with ``expr == t + r`` for a sum with a single ``Min``/``Max`` term ``t``, else ``None``."""
    if not isinstance(expr, sympy.Add):
        return None
    terms = [a for a in expr.args if isinstance(a, (sympy.Min, sympy.Max))]
    if len(terms) != 1:
        return None
    return terms[0], expr - terms[0]


def provably_ge(a: symbolic.SymbolicType, b: symbolic.SymbolicType, depth: int = 4) -> bool:
    """
    Whether ``a >= b`` for all values of the symbols, looking through ``Min``/``Max`` terms (as produced by intersecting
    intervals) where the difference alone does not simplify to a number.

    :param a: The first expression.
    :param b: The second expression.
    :param depth: How many nested ``Min``/``Max`` terms to look through.
    :return: ``True`` if the comparison is proven to hold, ``False`` if it may not.
    """
    difference = symbolic.as_number(a - b)
    if difference is not None:
        return bool(difference >= 0)
    if depth == 0:
        return False
    a, b = symbolic.pystr_to_symbolic(a), symbolic.pystr_to_symbolic(b)
    if isinstance(a, sympy.Min):
        return all(provably_ge(x, b, depth - 1) for x in a.args)
    if isinstance(b, sympy.Max):
        return all(provably_ge(a, y, depth - 1) for y in b.args)
    if isinstance(a, sympy.Max):
        return any(provably_ge(x, b, depth - 1) for x in a.args)
    if isinstance(b, sympy.Min):
        return any(provably_ge(a, y, depth - 1) for y in b.args)
    split = _split_min_max(a)
    if split is not None:
        return provably_ge(split[0], b - split[1], depth - 1)
    split = _split_min_max(b)
    if split is not None:
        return provably_ge(a - split[1], split[0], depth - 1)
    return False


class Interval(NamedTuple):
    """
    A closed integer interval ``[lo, hi]`` with symbolic bounds; ``None`` on either side means unbounded. The
    ``provably_*`` methods return ``True`` only if the property holds for all values of the symbols in the bounds.
    """

    lo: sympy.Expr | None = None
    hi: sympy.Expr | None = None

    def intersect(self, other: "Interval") -> "Interval":
        """The points in both intervals."""
        if self.lo is None or other.lo is None:
            lo = other.lo if self.lo is None else self.lo
        else:
            lo = sympy.Max(self.lo, other.lo)
        if self.hi is None or other.hi is None:
            hi = other.hi if self.hi is None else self.hi
        else:
            hi = sympy.Min(self.hi, other.hi)
        return Interval(lo, hi)

    def provably_empty(self) -> bool:
        """Whether the interval contains no point."""
        return self.lo is not None and self.hi is not None and provably_ge(self.lo, self.hi + 1)

    def provably_before(self, other: "Interval") -> bool:
        """Whether every point of this interval lies strictly below every point of ``other``."""
        return self.hi is not None and other.lo is not None and provably_ge(other.lo, self.hi + 1)

    def provably_within(self, other: "Interval") -> bool:
        """Whether every point of this interval lies in ``other``."""
        if other.lo is not None and (self.lo is None or not provably_ge(self.lo, other.lo)):
            return False
        return other.hi is None or (self.hi is not None and provably_ge(other.hi, self.hi))


#: The interval of all integers
UNBOUNDED = Interval()
