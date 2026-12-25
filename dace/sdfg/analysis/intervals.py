# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Integer intervals with symbolic bounds, and comparisons that hold for all values of their symbols."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import sympy

from dace import data, dtypes, symbolic

if TYPE_CHECKING:
    from dace.sdfg.sdfg import SDFG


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


#: Inclusive ``(low, high)`` of an iterator. ``None`` means that a bound is not known.
Bounds = tuple[symbolic.SymbolicType | None, symbolic.SymbolicType | None]
#: The live iteration ranges, by iterator name, from the outermost to the innermost.
Ranges = dict[str, Bounds]

#: Operations whose result is nonnegative if all of their operands are
_SIGN_PRESERVING = (
    sympy.Add,
    sympy.Mul,
    sympy.Min,
    sympy.Max,
    sympy.floor,
    symbolic.int_floor,
    symbolic.py_floor,
    symbolic.int_ceil,
)


@dataclass(frozen=True, slots=True)
class SignFacts:
    """Names an SDFG declares positive, non-negative or integer, kept by name so that a same-named symbol that lost
    its assumptions is still covered."""

    positive: frozenset = frozenset()
    nonnegative: frozenset = frozenset()
    integer: frozenset = frozenset()

    @staticmethod
    def of_sdfg(sdfg: "SDFG") -> "SignFacts":
        # TODO: Use the assumptions of the symbol repository once it exists.
        # The assumptions live on the symbol objects in the descriptors; ``sdfg.free_symbols`` only has names.
        syms = set()
        for desc in sdfg.arrays.values():
            if isinstance(desc, data.Array):
                syms |= desc.free_symbols
        # An unsigned dtype is a sign fact sympy's assumptions do not carry
        unsigned = frozenset(
            name
            for name, dtype in sdfg.symbols.items()
            if type(dtype) is dtypes.typeclass and dtype.as_numpy_dtype().kind == "u"
        )
        nonnegative = frozenset(s.name for s in syms if s.is_nonnegative and not s.is_positive)
        return SignFacts(
            positive=frozenset(s.name for s in syms if s.is_positive),
            nonnegative=nonnegative | unsigned,
            integer=frozenset(s.name for s in syms if s.is_integer) | unsigned,
        )

    def assumptions(self, symbols: Iterable[sympy.Symbol]) -> list[sympy.logic.boolalg.Boolean]:
        facts = []
        for sym in symbols:
            if sym.is_integer or sym.name in self.integer:
                facts.append(sympy.Q.integer(sym))
            if sym.name in self.positive:
                facts.append(sympy.Q.positive(sym))
            elif sym.name in self.nonnegative:
                facts.append(sympy.Q.nonnegative(sym))
        return facts


def proven_nonnegative(exp: sympy.Expr, ranges: Ranges, facts: SignFacts) -> bool:
    """
    Whether an integer expression is ``>= 0`` for all values of its symbols.

    The analysis replaces an iterator that the expression is affine in by the bound that minimizes the expression. It
    starts with the innermost iterator, since bounds can refer to the iterators around it, e.g., ``i - j`` is
    nonnegative if ``j`` is in ``[0, i]``.

    :param exp: The expression.
    :param ranges: The live iteration ranges.
    :param facts: What is known about other symbols.
    :return: ``True`` if the expression is proven to be nonnegative, ``False`` if it may be negative.
    """
    known: dict[str, sympy.Symbol] = {}

    def with_known_signs(value: symbolic.SymbolicType) -> sympy.Basic:
        value = symbolic.pystr_to_symbolic(value.expr if isinstance(value, symbolic.SymExpr) else value)
        for sym in value.free_symbols:
            if sym.name not in known:
                known[sym.name] = sympy.Symbol(
                    sym.name,
                    integer=sym.is_integer or sym.name in facts.integer or None,
                    positive=sym.is_positive or sym.name in facts.positive or None,
                    nonnegative=sym.is_nonnegative or sym.name in facts.nonnegative or None,
                )
        return symbolic.replace_symbols(value, known)

    def is_nonnegative(value: sympy.Expr, iterators: list[str]) -> bool:
        if value.is_nonnegative:
            return True
        if value.is_number:
            return False
        names = {sym.name for sym in value.free_symbols}
        used = [name for name in iterators if name in names]
        if used:
            sym, (low, high) = known[used[-1]], ranges[used[-1]]
            enclosing = iterators[: iterators.index(used[-1])]
            expanded = value.expand()
            slope = expanded.coeff(sym)
            constant = (expanded - slope * sym).expand()
            if not slope.has(sym) and not constant.has(sym):
                corner = None
                if low is not None and is_nonnegative(slope, enclosing):
                    corner = low
                elif high is not None and is_nonnegative(-slope, enclosing):
                    corner = high
                if corner is not None and is_nonnegative(constant + slope * with_known_signs(corner), enclosing):
                    return True
        for division in value.atoms(sympy.floor, symbolic.int_floor, symbolic.py_floor):
            # (x - y + 1) / y <= x // y <= x / y. Truncation only rounds down if x is nonnegative.
            if isinstance(division, sympy.floor):
                dividend, divisor = sympy.fraction(sympy.together(division.args[0]))
            else:
                dividend, divisor = division.args
            expanded = value.expand()
            factor = expanded.coeff(division)
            if not divisor.is_positive or factor.has(division) or (expanded - factor * division).has(division):
                continue
            quotient = None
            if is_nonnegative(factor, iterators):
                quotient = (dividend - divisor + 1) / divisor
            elif is_nonnegative(-factor, iterators):
                if not isinstance(division, symbolic.int_floor) or is_nonnegative(dividend, iterators):
                    quotient = dividend / divisor
            if quotient is not None and is_nonnegative(
                (expanded - factor * division + factor * quotient).expand(), iterators
            ):
                return True
        return isinstance(value, _SIGN_PRESERVING) and all(is_nonnegative(each, iterators) for each in value.args)

    # The signs of the iterators themselves decide those of products and divisions
    iterators: list[str] = []
    for name, (low, _) in ranges.items():
        nonnegative = low is not None and is_nonnegative(with_known_signs(low), iterators)
        known[name] = sympy.Symbol(name, integer=True, nonnegative=nonnegative or None)
        iterators.append(name)
    return is_nonnegative(with_known_signs(exp), iterators)
