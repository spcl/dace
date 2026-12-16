# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Facts about symbols (sign predicates and relations) and the prover that answers questions under them."""

import copy
import enum
import functools
from collections.abc import Callable, Iterable
from typing import NamedTuple, TypeVar, cast

import sympy
from ordered_set import OrderedSet

from dace import symbolic


class Predicate(enum.Enum):
    """A sign fact about one symbol."""

    POSITIVE = enum.auto()
    NONNEGATIVE = enum.auto()
    NEGATIVE = enum.auto()
    NONPOSITIVE = enum.auto()
    NONZERO = enum.auto()


class Scale(enum.Enum):
    """How large a symbol's values are. A ``SMALL`` symbol is much smaller than every ``DEFAULT`` one; a proof that
    relies on this records the order, and the compiled program checks it on every call."""

    SMALL = enum.auto()
    DEFAULT = enum.auto()


class RelationKind(enum.Enum):
    LT = enum.auto()
    LE = enum.auto()
    EQ = enum.auto()
    NE = enum.auto()
    #: ``lhs`` divides ``rhs``: ``rhs`` is ``lhs`` times an integer
    DIVIDES = enum.auto()
    #: ``lhs << rhs``: supplies strict ``lhs < rhs`` plus a scale/order marker, never a numeric ratio or bound
    MUCH_LT = enum.auto()


class Relation(NamedTuple):
    """``lhs <kind> rhs`` between two symbolic expressions."""

    kind: RelationKind
    lhs: sympy.Expr
    rhs: sympy.Expr

    def replaced(self, mapping) -> "Relation":
        """This relation with the symbols of both sides replaced, as ``symbolic.replace_symbols`` does."""
        return Relation(
            self.kind, symbolic.replace_symbols(self.lhs, mapping), symbolic.replace_symbols(self.rhs, mapping)
        )


class Truth(enum.Enum):
    TRUE = enum.auto()
    FALSE = enum.auto()
    UNKNOWN = enum.auto()


class InconsistentAssumptionsError(ValueError):
    """Raised when registered facts contradict each other."""

    def __init__(self, subject: str, facts: list[str]) -> None:
        super().__init__(f"Inconsistent facts about {subject}: {', '.join(facts)}")


def predicate_relation(predicate: Predicate, expr: sympy.Expr) -> Relation:
    """The relation saying ``expr`` satisfies ``predicate``."""
    zero = sympy.Integer(0)
    if predicate is Predicate.POSITIVE:
        return Relation(RelationKind.LT, zero, expr)
    if predicate is Predicate.NONNEGATIVE:
        return Relation(RelationKind.LE, zero, expr)
    if predicate is Predicate.NEGATIVE:
        return Relation(RelationKind.LT, expr, zero)
    if predicate is Predicate.NONPOSITIVE:
        return Relation(RelationKind.LE, expr, zero)
    return Relation(RelationKind.NE, expr, zero)


def comparison_relation(condition: sympy.Basic) -> Relation | None:
    """The relation a comparison (``<``, ``<=``, ``>``, ``>=``, ``==``, ``!=``) states, or None for any other
    expression."""
    if isinstance(condition, (sympy.StrictLessThan, sympy.LessThan)):
        kind = RelationKind.LT if isinstance(condition, sympy.StrictLessThan) else RelationKind.LE
        return Relation(kind, cast(sympy.Expr, condition.lhs), cast(sympy.Expr, condition.rhs))
    if isinstance(condition, (sympy.StrictGreaterThan, sympy.GreaterThan)):
        kind = RelationKind.LT if isinstance(condition, sympy.StrictGreaterThan) else RelationKind.LE
        return Relation(kind, cast(sympy.Expr, condition.rhs), cast(sympy.Expr, condition.lhs))
    if isinstance(condition, (sympy.Equality, sympy.Unequality)):
        kind = RelationKind.EQ if isinstance(condition, sympy.Equality) else RelationKind.NE
        return Relation(kind, cast(sympy.Expr, condition.lhs), cast(sympy.Expr, condition.rhs))
    return None


def main_expr(expr: sympy.Expr) -> sympy.Expr:
    """The exact form of a ``SymExpr``; ``sympy.sympify`` rejects the pair."""
    return expr.expr if isinstance(expr, symbolic.SymExpr) else expr


def free_names(expr: sympy.Expr) -> set[str]:
    """The symbol names of ``expr``, read from a ``SymExpr``'s exact form."""
    return {str(free) for free in sympy.sympify(main_expr(expr)).free_symbols}


@functools.lru_cache(maxsize=1 << 16, typed=True)
def relation_order_text(kind: RelationKind, lhs: sympy.Expr, rhs: sympy.Expr) -> tuple[str, str, str]:
    return kind.name, str(lhs), str(rhs)


def relation_order(relation: Relation) -> tuple[str, str, str]:
    """The canonical, cached sort key of a relation."""
    return relation_order_text(relation.kind, relation.lhs, relation.rhs)


class Facts:
    """Relations that hold at one graph point, with integer names known from dtypes or scope declarations.

    ``small`` names the ``SMALL`` symbols and ``parameters`` the symbols a check at program entry can read; an order
    proven only from their scales is added to ``assumed``, the runtime assumptions of the SDFG the facts belong to.
    Without ``assumed``, scales prove nothing. ``Facts.none()`` assumes nothing. Unsupported proofs return
    ``Truth.UNKNOWN``. Solutions rewrite symbols in nonnegative slack variables and are cached explicitly.
    """

    __slots__ = ("relations", "integers", "small", "parameters", "assumed", "solution", "fallback", "memo")

    relations: tuple[Relation, ...]
    integers: frozenset[str]
    small: frozenset[str]
    parameters: frozenset[str]
    assumed: OrderedSet[Relation] | None

    def __init__(
        self,
        relations: Iterable[Relation],
        integers: frozenset[str],
        small: frozenset[str] = frozenset(),
        parameters: frozenset[str] = frozenset(),
        assumed: OrderedSet[Relation] | None = None,
        *,
        check: bool = True,
        fallback: Iterable[Relation] | None = None,
    ) -> None:
        """:param check: Solve now and reject contradictions; otherwise solve on the first proof.
        :param fallback: Relations to use instead if ``relations`` contradict with lazy checking."""
        self.relations = tuple(sorted(dict.fromkeys(relations), key=relation_order))
        self.integers = integers
        self.small = frozenset(small)
        self.parameters = frozenset(parameters)
        self.assumed = assumed
        self.fallback = None if fallback is None else tuple(sorted(dict.fromkeys(fallback), key=relation_order))
        self.solution = solve(self.relations, integers) if check else None
        #: Per ``known()``: its relations with their symbol names, and ``about`` by the names asked
        self.memo: (
            tuple[tuple[Relation, ...], list[tuple[Relation, frozenset[str]]], dict[frozenset[str], Facts]] | None
        ) = None

    def solved(
        self,
    ) -> tuple[
        dict[sympy.Symbol, sympy.Expr], dict[sympy.Dummy, sympy.Expr], tuple[sympy.Expr, ...], tuple[sympy.Expr, ...]
    ]:
        if self.solution is None:
            try:
                self.solution = solve(self.relations, self.integers)
                self.fallback = None
            except InconsistentAssumptionsError:
                if self.fallback is None:
                    raise
                self.solution = solve(self.fallback, self.integers)
        return self.solution

    def known(self) -> tuple[Relation, ...]:
        """The relations the facts are solved from: the fallback when ``relations`` contradict."""
        if self.fallback is not None:
            self.solved()
        return self.relations if self.fallback is None else self.fallback

    @property
    def substitution(self) -> dict[sympy.Symbol, sympy.Expr]:
        return self.solved()[0]

    @property
    def slacks(self) -> dict[sympy.Dummy, sympy.Expr]:
        return self.solved()[1]

    @property
    def residuals(self) -> tuple[sympy.Expr, ...]:
        return self.solved()[2]

    @property
    def nonzero(self) -> tuple[sympy.Expr, ...]:
        return self.solved()[3]

    @classmethod
    def none(cls) -> "Facts":
        return cls((), frozenset())

    def with_relations(self, relations: Iterable[Relation]) -> "Facts":
        """These facts with more relations, the same scales and recording destination."""
        return Facts((*self.known(), *relations), self.integers, self.small, self.parameters, self.assumed)

    def about(self, names: set[str]) -> "Facts":
        """The relations connected to ``names``: the part that decides their proofs."""
        known = self.known()
        if self.memo is None or self.memo[0] is not known:
            self.memo = (known, [(relation, relation_names(relation)) for relation in known], {})
        asked = frozenset(names)
        found = self.memo[2].get(asked)
        if found is None:
            found = self.memo[2][asked] = self.connected_part(asked, self.memo[1])
        return found

    def connected_part(self, asked: frozenset[str], named: list[tuple[Relation, frozenset[str]]]) -> "Facts":
        names, kept, rest = set(asked), [], named
        grown = True
        while grown:
            grown = False
            unrelated = []
            for relation, used in rest:
                if used & names:
                    names |= used
                    kept.append(relation)
                    grown = True
                else:
                    unrelated.append((relation, used))
            rest = unrelated
        if not rest and self.fallback is None and names >= self.integers | self.small | self.parameters:
            return self
        return Facts(
            kept, self.integers & names, self.small & names, self.parameters & names, self.assumed, check=False
        )

    def recording(self, assumed: OrderedSet[Relation] | None) -> "Facts":
        """These facts recording derived orders into ``assumed`` instead; warm memo entries are not shared."""
        recording = copy.copy(self)
        recording.assumed = assumed
        recording.memo = None
        return recording

    def key(self) -> tuple[object, ...]:
        return (self.relations, self.integers, self.small, self.parameters, self.assumed is not None)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Facts) and self.key() == other.key()

    def __hash__(self) -> int:
        return hash(self.key())

    def assumptions(self, name: str) -> dict[str, bool]:
        """SymPy assumptions the facts prove for ``name``: integrality, and a sign or nonzero."""
        assumed = {"integer": True} if name in self.integers else {"real": True}
        free, zero = sympy.Symbol(name), sympy.Integer(0)
        for kind, lhs, rhs, sign in (
            (RelationKind.LT, zero, free, "positive"),
            (RelationKind.LE, zero, free, "nonnegative"),
            (RelationKind.LT, free, zero, "negative"),
            (RelationKind.LE, free, zero, "nonpositive"),
        ):
            if holds(Relation(kind, lhs, rhs), self):
                assumed[sign] = True
                break
        else:
            if holds(Relation(RelationKind.NE, free, zero), self):
                assumed["nonzero"] = True
        return assumed


Result = TypeVar("Result")


def cached_proof(function: Callable[[sympy.Expr, Facts], Result]) -> Callable[[sympy.Expr, Facts], Result]:
    """Caches proofs using the connected facts and replays recorded assumptions on every call, hit or miss."""

    @functools.lru_cache(maxsize=2048, typed=True)
    def cached(expr: sympy.Expr, facts: Facts) -> tuple[Result, tuple[Relation, ...]]:
        assumed: OrderedSet[Relation] | None = None if facts.assumed is None else OrderedSet()
        result = function(expr, facts.recording(assumed))
        return result, tuple(assumed or ())

    @functools.wraps(cached)
    def normalized(expr: sympy.Expr, facts: Facts) -> Result:
        names = free_names(expr)
        result, assumed = cached(expr, facts.about(names))
        if facts.assumed is not None and assumed:
            facts.assumed.update(assumed)
        return result

    setattr(normalized, "cache_info", cached.cache_info)
    setattr(normalized, "cache_clear", cached.cache_clear)
    return normalized


@functools.lru_cache(maxsize=4096, typed=True)
def relation_names(relation: Relation) -> frozenset[str]:
    return frozenset(
        str(free) for side in (relation.lhs, relation.rhs) for free in sympy.sympify(main_expr(side)).free_symbols
    )


def with_integers(expr: sympy.Expr, integers: frozenset[str]) -> sympy.Expr:
    """``expr`` over plain SymPy symbols, flagged integer where the dtype says so."""
    return cast(
        sympy.Expr,
        expr.xreplace(
            {
                free: sympy.Symbol(free.name, integer=free.name in integers or None)
                for free in expr.free_symbols
                if isinstance(free, sympy.Symbol) and not isinstance(free, sympy.Dummy)
            }
        ),
    )


def linear_slacks(difference: sympy.Expr) -> list[sympy.Dummy]:
    """The slacks ``difference`` is linear in, with a numeric coefficient, in creation order."""
    return sorted(
        (
            free
            for free in difference.free_symbols
            if isinstance(free, sympy.Dummy)
            and free.is_nonnegative  # Excludes divisibility quotients
            and cast(sympy.Expr, difference.coeff(free)).is_number
            and (poly := difference.as_poly(free)) is not None
            and poly.degree() == 1
        ),
        key=lambda free: free.dummy_index,
    )


def linear_symbols(difference: sympy.Expr) -> list[sympy.Symbol]:
    """The non-slack symbols ``difference`` is linear in, with a numeric coefficient, by name."""
    symbols = [
        free for free in difference.free_symbols if isinstance(free, sympy.Symbol) and not isinstance(free, sympy.Dummy)
    ]
    return sorted(
        (
            free
            for free in symbols
            if cast(sympy.Expr, difference.coeff(free)).is_number
            and (poly := difference.as_poly(free)) is not None
            and poly.degree() == 1
        ),
        key=lambda free: free.name,
    )


def split_extrema(relation: Relation) -> list[Relation]:
    """Splits an ordering whose ``rhs - lhs`` adds a ``Min`` or subtracts a ``Max`` into one relation per argument,
    e.g. ``a <= Min(b, c) - 1`` into ``a <= b - 1`` and ``a <= c - 1``."""
    if relation.kind not in (RelationKind.LT, RelationKind.LE):
        return [relation]
    difference = cast(sympy.Expr, sympy.sympify(relation.rhs - relation.lhs))
    for extremum in sorted(difference.atoms(sympy.Min, sympy.Max), key=str):
        coefficient = cast(sympy.Expr, difference.coeff(extremum))
        rest = sympy.expand(difference - coefficient * extremum)
        if not coefficient.is_number or extremum in rest.atoms(sympy.Min, sympy.Max):
            continue
        if coefficient.is_positive if isinstance(extremum, sympy.Min) else coefficient.is_negative:
            return [
                split
                for arg in extremum.args
                for split in split_extrema(Relation(relation.kind, sympy.Integer(0), rest + coefficient * arg))
            ]
    return [relation]


@functools.lru_cache(maxsize=1 << 14, typed=True)
def solve(
    relations: tuple[Relation, ...], integers: frozenset[str]
) -> tuple[
    dict[sympy.Symbol, sympy.Expr], dict[sympy.Dummy, sympy.Expr], tuple[sympy.Expr, ...], tuple[sympy.Expr, ...]
]:
    """Immutable solution of ``Facts``: substitution, slacks, residuals, and ``!=`` facts reduced through the
    substitution."""
    substitution, slacks, residuals = eliminate(relations, integers)
    nonzero = tuple(
        reduced(relation, integers, substitution) for relation in relations if relation.kind is RelationKind.NE
    )
    if any(difference.is_zero for difference in nonzero):
        raise InconsistentAssumptionsError(
            "relations", [f"{lhs} != {rhs}" for kind, lhs, rhs in relations if kind is RelationKind.NE]
        )
    return substitution, slacks, residuals, nonzero


def eliminate(
    relations: Iterable[Relation], integers: frozenset[str]
) -> tuple[dict[sympy.Symbol, sympy.Expr], dict[sympy.Dummy, sympy.Expr], tuple[sympy.Expr, ...]]:
    """
    Solves each relation, rewritten as ``e >= 0`` (or ``e == 0``), for one of its symbols as ``e = slack`` with a
    nonnegative slack (zero for an equality), and substitutes the result into the rest. A relation over slacks only
    is solved for a slack, whose own bound is kept as a residual. Also returns each slack as ``e`` over the original
    symbols, and the residuals (expressions ``>= 0``).
    """
    substitution: dict[sympy.Symbol, sympy.Expr] = {}
    slacks: dict[sympy.Dummy, sympy.Expr] = {}
    residuals: list[sympy.Expr] = []
    # A MUCH_LT fact supplies only strict LT for solving
    normalized = [
        Relation(RelationKind.LT, relation.lhs, relation.rhs) if relation.kind is RelationKind.MUCH_LT else relation
        for relation in relations
    ]
    splits = [split for relation in normalized for split in split_extrema(relation)]
    # Solves divisibility facts last
    for relation in sorted(splits, key=lambda relation: relation.kind is RelationKind.DIVIDES):
        # Skips ``!=`` facts and facts containing ``Mod``
        if relation.kind is RelationKind.NE or any(
            sympy.sympify(side).atoms(sympy.Mod) for side in (relation.lhs, relation.rhs)
        ):
            continue
        kind = relation.kind
        if kind is RelationKind.DIVIDES:
            # multiple == divisor * quotient, with an integer quotient
            divisor, multiple = (rewritten(side, integers, substitution) for side in (relation.lhs, relation.rhs))
            if divisor.is_number and multiple.is_number:
                if not (multiple.is_zero if divisor.is_zero else (multiple / divisor).is_integer):
                    raise InconsistentAssumptionsError("relations", [f"{relation.lhs} DIVIDES {relation.rhs}"])
                continue
            quotient = sympy.Dummy("quotient", integer=True)
            difference = sympy.expand(multiple - divisor * quotient)
            kind = RelationKind.EQ
            slacks[quotient] = with_integers(cast(sympy.Expr, sympy.sympify(relation.rhs / relation.lhs)), integers)
        else:
            difference = reduced(relation, integers, substitution)
        original = with_integers(cast(sympy.Expr, sympy.sympify(relation.rhs - relation.lhs)), integers)
        if kind is RelationKind.LT and difference.is_integer:
            difference -= 1
            original -= 1
        if difference.is_negative or (kind is RelationKind.EQ and difference.is_nonzero):
            raise InconsistentAssumptionsError("relations", [f"{relation.lhs} {relation.kind.name} {relation.rhs}"])
        # Solves for a program symbol, else for a slack
        linear = linear_symbols(difference) or linear_slacks(difference)
        if not linear:
            continue
        target = linear[-1]
        coefficient = cast(sympy.Expr, difference.coeff(target))  # numeric, checked by linear_symbols
        slack = (
            sympy.Integer(0)
            if kind is RelationKind.EQ
            else sympy.Dummy("slack", integer=difference.is_integer, nonnegative=True)
        )
        if isinstance(slack, sympy.Dummy):
            slacks[slack] = original
        solved = sympy.expand((slack - (difference - coefficient * target)) / coefficient)
        substitution = {name: sympy.expand(value.xreplace({target: solved})) for name, value in substitution.items()}
        residuals = [sympy.expand(residual.xreplace({target: solved})) for residual in residuals]
        if isinstance(target, sympy.Dummy):
            residuals.append(solved)
        substitution[target] = solved
    return substitution, slacks, tuple(residuals)


def rewritten(expr: sympy.Expr, integers: frozenset[str], substitution: dict[sympy.Symbol, sympy.Expr]) -> sympy.Expr:
    """``expr`` rewritten through the substitution."""
    return sympy.expand(with_integers(sympy.sympify(expr), integers).xreplace(substitution))


def reduced(relation: Relation, integers: frozenset[str], substitution: dict[sympy.Symbol, sympy.Expr]) -> sympy.Expr:
    """``rhs - lhs`` of the relation, rewritten through the substitution."""
    return rewritten(relation.rhs - relation.lhs, integers, substitution)


class DivisionKind(enum.Enum):
    FLOOR = enum.auto()
    CEIL = enum.auto()
    MOD = enum.auto()
    #: SymPy's ``floor`` and ``ceiling`` of a real: exact, whatever the sign of their argument
    REAL_FLOOR = enum.auto()
    REAL_CEIL = enum.auto()

    @property
    def exact(self) -> bool:
        """Whether the bounds hold for every argument, not only for a nonnegative numerator over a positive
        denominator."""
        return self in (DivisionKind.REAL_FLOOR, DivisionKind.REAL_CEIL)


class Division(NamedTuple):
    """An ``int_floor``, ``int_ceil`` or ``Mod`` in a query, with C++ truncating semantics. Its bounds are known for a
    nonnegative numerator and a positive denominator."""

    kind: DivisionKind
    numerator: sympy.Expr
    denominator: sympy.Expr

    def bounds(self, lower: bool) -> tuple[sympy.Expr, ...]:
        """The lower (or upper) bounds of the quotient (or remainder), for a nonnegative numerator over a positive
        denominator."""
        x, y = self.numerator, self.denominator
        if self.kind is DivisionKind.FLOOR:
            return (sympy.Integer(0), (x - y + 1) / y) if lower else (x / y, x)
        if self.kind is DivisionKind.CEIL:
            return (sympy.Integer(0), x / y) if lower else ((x + y - 1) / y, x)
        if self.kind is DivisionKind.REAL_FLOOR:
            return (x - 1,) if lower else (x,)
        if self.kind is DivisionKind.REAL_CEIL:
            return (x,) if lower else (x + 1,)
        return (sympy.Integer(0),) if lower else (y - 1, x)


def division_types() -> tuple[type, ...]:
    """The atoms the proof treats as divisions: their bounds are known, their values are not."""
    return (symbolic.int_floor, symbolic.int_ceil, sympy.Mod, sympy.floor, sympy.ceiling)


def division_operands(atom: sympy.Expr) -> tuple[sympy.Expr, sympy.Expr]:
    """Numerator and denominator. Treats ``floor`` and ``ceiling`` of a quotient as ``int_floor`` and ``int_ceil``."""
    if isinstance(atom, (sympy.floor, sympy.ceiling)):
        numerator, denominator = sympy.fraction(sympy.together(atom.args[0]))
        return cast(sympy.Expr, numerator), cast(sympy.Expr, denominator)
    if not atom.args:
        return sympy.Integer(0), sympy.Integer(1)
    return cast(sympy.Expr, atom.args[0]), cast(sympy.Expr, atom.args[1])


def division_kind(atom: sympy.Expr) -> DivisionKind:
    if isinstance(atom, sympy.floor):
        return DivisionKind.REAL_FLOOR if division_operands(atom)[1] == 1 else DivisionKind.FLOOR
    if isinstance(atom, sympy.ceiling):
        return DivisionKind.REAL_CEIL if division_operands(atom)[1] == 1 else DivisionKind.CEIL
    if isinstance(atom, symbolic.int_floor):
        return DivisionKind.FLOOR
    if isinstance(atom, symbolic.int_ceil):
        return DivisionKind.CEIL
    return DivisionKind.MOD


def lowered(
    expr: sympy.Expr,
    integers: frozenset[str],
    substitution: dict[sympy.Symbol, sympy.Expr],
    divisions: dict[sympy.Symbol, Division],
) -> sympy.Expr:
    """``expr`` with every division replaced, innermost first, by an integer placeholder recorded in ``divisions``;
    equal divisions share a placeholder. Operands are rewritten through ``substitution``."""
    types = division_types()
    while innermost := [atom for atom in expr.atoms(*types) if not any(arg.atoms(*types) for arg in atom.args)]:
        replacements: dict[sympy.Expr, sympy.Expr] = {}
        for atom in sorted(innermost, key=str):
            known = integers | {placeholder.name for placeholder in divisions}
            numerator, denominator = (
                lowered(
                    sympy.expand(with_integers(cast(sympy.Expr, arg), known).xreplace(substitution)),
                    integers,
                    {},
                    divisions,
                )
                for arg in division_operands(atom)
            )
            division = Division(division_kind(atom), numerator, denominator)
            # Folds exact floor quotients and remainders; not int_ceil
            quotient = cast(sympy.Expr, sympy.cancel(numerator / denominator))
            if division.kind is not DivisionKind.CEIL and quotient.is_integer:
                replacements[atom] = sympy.Integer(0) if division.kind is DivisionKind.MOD else quotient
                continue
            placeholder = next((known for known, existing in divisions.items() if existing == division), None)
            if placeholder is None:
                placeholder = sympy.Symbol(f"{division.kind.name.lower()}:{len(divisions)}", integer=True)
                divisions[placeholder] = division
            replacements[atom] = placeholder
        expr = cast(sympy.Expr, expr.xreplace(replacements))
    return expr


def proves_sign(expr: sympy.Expr, divisions: dict[sympy.Symbol, Division], strict: bool) -> bool:
    """Whether ``expr`` is provably nonnegative (positive if ``strict``). Replaces each linear division placeholder by
    its lower or upper bounds, by the sign of its coefficient, outermost first."""
    expr = sympy.expand(expr)
    if strict and expr.is_integer:
        expr, strict = expr - 1, False
    placeholder = next((known for known in reversed(divisions) if known in expr.free_symbols), None)
    if placeholder is None:
        return (expr.is_positive if strict else expr.is_nonnegative) is True
    division = divisions[placeholder]
    poly = expr.as_poly(placeholder)
    if poly is None or poly.degree() != 1:
        return False
    positive = proves_sign(division.denominator, divisions, True)
    known = division.kind.exact or (positive and proves_sign(division.numerator, divisions, False))
    coefficient = cast(sympy.Expr, poly.coeff_monomial(placeholder))
    if proves_sign(coefficient, divisions, False):
        # ``x / y`` is a lower bound of ``int_ceil(x, y)`` for any ``x``
        if known:
            bounds = division.bounds(lower=True)
        elif positive and division.kind is DivisionKind.CEIL:
            bounds = (division.numerator / division.denominator,)
        else:
            return False
    elif known and proves_sign(-coefficient, divisions, False):
        bounds = division.bounds(lower=False)
    else:
        return False
    integer = not strict and expr.is_integer
    return any(
        proves_sign(cast(sympy.Expr, expr.xreplace({placeholder: bound})) + 1, divisions, True)
        if integer
        else proves_sign(cast(sympy.Expr, expr.xreplace({placeholder: bound})), divisions, strict)
        for bound in bounds
    )


def generalized_divisions(expr: sympy.Expr) -> sympy.Expr:
    """``expr`` with every division (and rounding) atom replaced by a fresh symbol, the same atom by the same one."""
    atoms = sorted(expr.atoms(*division_types()), key=str)
    if not atoms:
        return expr
    # Plain symbols, as Dummies are slacks
    taken = {str(free) for free in expr.free_symbols}
    names = (f"__dace_division{index}" for index in range(len(atoms) + len(taken)))
    fresh = [name for name in names if name not in taken][: len(atoms)]
    return cast(sympy.Expr, expr.xreplace({atom: sympy.Symbol(name) for atom, name in zip(atoms, fresh)}))


def by_cases(expr: sympy.Expr, kind: RelationKind, extremum: sympy.Expr, facts: Facts) -> Truth:
    """``0 <kind> expr`` asked once for each argument the ``Min`` or ``Max`` can equal, assuming it does."""
    truths: set[Truth] = set()
    for arg in cast(tuple[sympy.Expr, ...], extremum.args):
        others = [other for other in cast(tuple[sympy.Expr, ...], extremum.args) if other != arg]
        case = [
            Relation(RelationKind.LE, arg, other)
            if isinstance(extremum, sympy.Min)
            else Relation(RelationKind.LE, other, arg)
            for other in others
        ]
        try:
            case_facts = facts.with_relations(case)
        except InconsistentAssumptionsError:
            continue  # The argument is never the extremum
        truths.add(
            prove(Relation(kind, sympy.Integer(0), cast(sympy.Expr, expr.xreplace({extremum: arg}))), case_facts)
        )
    return truths.pop() if len(truths) == 1 else Truth.UNKNOWN


def divides(query: Relation, facts: Facts) -> Truth:
    """Whether ``lhs`` divides ``rhs``: true when their quotient is an integer under the facts."""
    divisor, multiple = (rewritten(side, facts.integers, facts.substitution) for side in (query.lhs, query.rhs))
    if divisor.is_zero:
        return prove(Relation(RelationKind.EQ, query.rhs, sympy.Integer(0)), facts)
    if cast(sympy.Expr, sympy.cancel(multiple / divisor)).is_integer:
        return Truth.TRUE
    return Truth.FALSE if divisor.is_number and multiple.is_number else Truth.UNKNOWN


def scale_class(expr: sympy.Expr, facts: Facts) -> tuple[Scale | None, tuple[Relation, ...]]:
    """The scale of an expression under the supported algebra, and the positivity guards that algebra needs."""
    expr = sympy.sympify(main_expr(expr))
    if isinstance(expr, sympy.Symbol):
        if expr.name not in facts.parameters:
            return None, ()
        return (Scale.SMALL if expr.name in facts.small else Scale.DEFAULT), ()
    if isinstance(expr, sympy.Add):
        # A constant term is small beside a symbol, so ``s - 1`` is SMALL and ``N + 2`` is DEFAULT
        terms = [(Scale.SMALL, ()) if term.is_number else scale_class(term, facts) for term in expr.args]
        defaults = sum(scale is Scale.DEFAULT for scale, _ in terms)
        if any(scale is None for scale, _ in terms) or defaults > 1:
            return None, ()
        # A sum of small terms is small; one default term dominates the small ones
        return (Scale.DEFAULT if defaults else Scale.SMALL), tuple(guard for _, guards in terms for guard in guards)
    if not isinstance(expr, sympy.Mul):
        return None, ()
    coefficient, product = expr.as_coeff_Mul()
    if coefficient.is_positive is not True:
        return None, ()
    factors = [(factor, *scale_class(factor, facts)) for factor in sympy.Mul.make_args(product)]
    if any(scale is None for _, scale, _ in factors):
        return None, ()
    guards = tuple(guard for _, _, required in factors for guard in required)
    if len(factors) == 1:
        # A positive literal rescaling preserves either scale
        return factors[0][1], guards
    if len(factors) == 2 and {scale for _, scale, _ in factors} == {Scale.DEFAULT, Scale.SMALL}:
        default = next(factor for factor, scale, _ in factors if scale is Scale.DEFAULT)
        positive = Relation(RelationKind.LT, sympy.Integer(0), default)
        return Scale.SMALL, (*guards, positive)
    return None, ()


def assume(order: Relation, facts: Facts) -> Truth:
    """TRUE when ``lhs`` is SMALL and ``rhs`` is DEFAULT-scale, recording every unproven runtime guard."""
    if order.kind is RelationKind.MUCH_LT:
        order = Relation(RelationKind.LT, order.lhs, order.rhs)
    elif order.kind is not RelationKind.LT:
        return Truth.UNKNOWN
    if facts.assumed is None:
        return Truth.UNKNOWN
    lhs_scale, lhs_guards = scale_class(order.lhs, facts)
    rhs_scale, rhs_guards = scale_class(order.rhs, facts)
    if lhs_scale is not Scale.SMALL or rhs_scale is not Scale.DEFAULT:
        return Truth.UNKNOWN
    guards = {guard: prove(guard, facts) for guard in dict.fromkeys((*lhs_guards, *rhs_guards, order))}
    if Truth.FALSE in guards.values():
        return Truth.UNKNOWN
    facts.assumed.update(guard for guard, truth in guards.items() if truth is Truth.UNKNOWN)
    return Truth.TRUE


def ask(query: Relation, facts: Facts) -> Truth:
    """Whether the query holds under the facts. Scale-derived orders are recorded in ``facts.assumed``."""
    answer = prove(query, facts)
    if query.kind is RelationKind.MUCH_LT:
        return assume(Relation(RelationKind.LT, query.lhs, query.rhs), facts) if answer is Truth.UNKNOWN else answer
    if answer is not Truth.UNKNOWN or query.kind not in (RelationKind.LT, RelationKind.LE):
        return answer
    if (truth := assume(Relation(RelationKind.LT, query.lhs, query.rhs), facts)) is Truth.TRUE:
        return truth
    if assume(Relation(RelationKind.LT, query.rhs, query.lhs), facts) is Truth.TRUE:
        return Truth.FALSE
    return Truth.UNKNOWN


def prove(query: Relation, facts: Facts) -> Truth:
    """Whether the query follows from the relations alone (scale proofs are not used)."""
    if query.kind is RelationKind.MUCH_LT:
        if query in facts.known():
            return Truth.TRUE
        reverse = Relation(RelationKind.LE, query.rhs, query.lhs)
        return Truth.FALSE if prove(reverse, facts) is Truth.TRUE else Truth.UNKNOWN
    if query.kind is RelationKind.DIVIDES:
        return divides(query, facts)
    # The elimination may have solved a fact's symbols away (``0 < R`` beside ``i <= N + 2 * R - 1``)
    known = facts.known()
    if query in known:
        return Truth.TRUE
    if query.kind is RelationKind.LT and Relation(RelationKind.MUCH_LT, query.lhs, query.rhs) in known:
        return Truth.TRUE
    expr = cast(sympy.Expr, sympy.sympify(main_expr(query.rhs - query.lhs)))
    if expr.is_number:
        answer = {
            RelationKind.EQ: expr.is_zero,
            RelationKind.NE: expr.is_nonzero,
            RelationKind.LT: expr.is_positive,
            RelationKind.LE: expr.is_nonnegative,
        }[query.kind]
        return Truth.UNKNOWN if answer is None else Truth.TRUE if answer else Truth.FALSE
    facts = facts.about(free_names(expr))
    extrema = sorted(expr.atoms(sympy.Min, sympy.Max), key=str)
    if extrema:
        truth = by_cases(expr, query.kind, extrema[0], facts)
        if truth is Truth.UNKNOWN and expr.atoms(*division_types()):
            # Retries with divisions generalized to fresh symbols
            return by_cases(generalized_divisions(expr), query.kind, generalized_divisions(extrema[0]), facts)
        return truth
    divisions: dict[sympy.Symbol, Division] = {}
    difference = lowered(expr, facts.integers, facts.substitution, divisions)
    difference = with_integers(difference, facts.integers | {placeholder.name for placeholder in divisions})
    difference = lowered(sympy.expand(difference.xreplace(facts.substitution)), facts.integers, {}, divisions)
    if query.kind in (RelationKind.EQ, RelationKind.NE):
        equal = difference.is_zero
        if equal is None and (difference in facts.nonzero or -difference in facts.nonzero):
            equal = False
        if equal is None:
            equal = ordered_equality(query.lhs, query.rhs, facts)
        if equal is None:
            return Truth.UNKNOWN
        return Truth.TRUE if equal is (query.kind is RelationKind.EQ) else Truth.FALSE
    strict = query.kind is RelationKind.LT
    if any(proves_sign(difference - bound, divisions, strict) for bound in residual_bounds(difference, facts)):
        return Truth.TRUE
    if any(proves_sign(-difference - bound, divisions, not strict) for bound in residual_bounds(-difference, facts)):
        return Truth.FALSE
    return Truth.UNKNOWN


def ordered_equality(lhs: sympy.Expr, rhs: sympy.Expr, facts: Facts) -> bool | None:
    """Whether ``lhs == rhs`` follows from order facts: False if one side is less than the other, True if each is at
    most the other, None otherwise."""
    if (
        prove(Relation(RelationKind.LT, lhs, rhs), facts) is Truth.TRUE
        or prove(Relation(RelationKind.LT, rhs, lhs), facts) is Truth.TRUE
    ):
        return False
    if (
        prove(Relation(RelationKind.LE, lhs, rhs), facts) is Truth.TRUE
        and prove(Relation(RelationKind.LE, rhs, lhs), facts) is Truth.TRUE
    ):
        return True
    return None


def residual_bounds(difference: sympy.Expr, facts: Facts) -> list[sympy.Expr]:
    """Zero, and each residual (``>= 0``) scaled by 1 and by every positive factor that cancels one of its slacks in
    ``difference``."""
    bounds: list[sympy.Expr] = [sympy.Integer(0)]
    for residual in facts.residuals:
        factors = set()
        for slack in residual.free_symbols:
            if not isinstance(slack, sympy.Dummy):
                continue
            numerator, denominator = difference.coeff(slack), residual.coeff(slack)
            if numerator is not None and denominator not in (None, 0):
                factors.add(numerator / denominator)
        bounds += [factor * residual for factor in [sympy.Integer(1), *factors] if factor.is_positive]
    return list(dict.fromkeys(bounds))


def holds(query: Relation, facts: Facts) -> bool:
    """Whether the query is TRUE under the facts. Scale-derived orders are recorded only for a TRUE answer."""
    if facts.assumed is None:
        return ask(query, facts) is Truth.TRUE
    trial: OrderedSet[Relation] = OrderedSet()
    if ask(query, facts.recording(trial)) is not Truth.TRUE:
        return False
    if trial:
        facts.assumed.update(trial)
    return True


def provably_nonnegative(expr: sympy.Expr, facts: Facts) -> bool:
    return holds(Relation(RelationKind.LE, sympy.Integer(0), expr), facts)


def provably_le(lhs: sympy.Expr, rhs: sympy.Expr, facts: Facts) -> bool:
    return holds(Relation(RelationKind.LE, lhs, rhs), facts)
