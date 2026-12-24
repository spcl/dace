# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Facts about symbols (sign predicates and relations), facts about the contents of data containers, and the prover
that answers questions under the symbol facts."""

import copy
import dataclasses
import enum
import functools
from collections.abc import Callable, Iterable
from collections.abc import Set as AbstractSet
from typing import NamedTuple, cast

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
    """How large a symbol's values are. Every ``SMALL`` symbol is much smaller than every ``DEFAULT`` one; a proof that
    relies on this records the relation, and the compiled program checks it on every call."""

    SMALL = enum.auto()
    DEFAULT = enum.auto()


class RelationKind(enum.Enum):
    LT = enum.auto()
    LE = enum.auto()
    EQ = enum.auto()
    NE = enum.auto()
    #: ``lhs`` divides ``rhs``: ``rhs`` is ``lhs`` times an integer
    DIVIDES = enum.auto()
    #: ``lhs << rhs``, which implies ``lhs < rhs``; ``lhs >> rhs`` is ``rhs << lhs``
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


class FactKind(enum.Enum):
    """The form of a fact about the entries of a container ``A``."""

    #: Every entry lies in ``[lo, hi]``; a side that is None is open, and ``strict`` makes ``lo`` exclusive. ``lo = 0``
    #: is nonnegative, with ``strict`` positive.
    BOUND = enum.auto()
    #: ``A[x] + width <= A[y]`` for ``lo <= x < y <= hi`` (an end that is None is the container's). Width 0 is
    #: nondecreasing (CSR row pointers, prefix sums); a larger width makes the segments ``[A[x], A[x] + width)`` ascend
    #: without overlap (box offsets of an owner-computes block scatter, a prefix sum of sizes >= ``width``).
    ORDER = enum.auto()
    #: The entries are pairwise distinct within the :class:`DistinctGroup` ``group``.
    DISTINCT = enum.auto()
    #: One half of a valid level schedule, declared on two containers: on the row order ``Q`` with ``segments`` the
    #: level pointers ``P`` (level ``l`` holds the rows ``Q[P[l] .. P[l + 1]]``, none twice), and on the column
    #: indices ``J`` with ``segments`` the row pointers ``R`` of the CSR pattern it orders: every nonzero ``(i, j)``,
    #: ``j != i``, has ``level(j) < level(i)``.
    LEVEL_SCHEDULE = enum.auto()
    #: Of a neighbour table ``A`` of shape ``(degree, *entities)``: slot ``k`` of entity ``e`` names an entity of the
    #: same set, ``A[k, e]`` (or ``(B[k, e], A[k, e])`` with ``segments`` naming the block table ``B`` of a blocked
    #: ``(blocks, nproma)`` set), and ``e`` lists ``f`` as often as ``f`` lists ``e`` (ICON's cell neighbours).
    SYMMETRIC_ADJACENCY = enum.auto()
    #: ``partners = (plus, minus)`` name two index arrays into a C-order grid of shape ``grid``: ``plus`` is
    #: injective, ``minus[i]`` is the grid point of ``-plus[i]`` (every axis negated modulo its extent), the images
    #: meet only where ``plus[i] == minus[i]``, and there every row of ``A`` (its last axis indexed by ``i``) is real.
    #: So scattering a row through ``plus`` and its conjugate through ``minus`` into a zeroed grid gives a
    #: conjugate-symmetric grid, whose inverse Fourier transform is real (QE's gamma-only ``psi``, ``nl``, ``nlm``).
    HERMITIAN = enum.auto()
    #: Of a container of rank two or more: ``A[..., p, q] == A[..., q, p]`` (QE's pair index ``ijtoh``).
    SYMMETRIC_LAST_TWO_AXES = enum.auto()
    #: Along the last axis, within ``[lo, hi]``, the zero entries form a suffix: ``A[.., x] == 0`` implies
    #: ``A[.., y] == 0`` for ``x <= y`` (band occupations that fall to exactly zero past the last occupied band). On a
    #: container of more than one dimension it holds for every row.
    ZERO_TAIL = enum.auto()


class DistinctGroup(enum.Enum):
    """Which entries of a container a ``DISTINCT`` premise keeps pairwise distinct."""

    #: All entries other than ``sentinel``, which lie in ``[lo, hi]``; ``permutation(0..N-1)`` has ``lo = 0``,
    #: ``hi = N - 1`` and no sentinel over an array of extent ``N``.
    ALL = enum.auto()
    #: Of a container of any rank: the entries of each row along the last axis (``A[r, x] != A[r, y]`` for
    #: ``x != y``); two rows may share values (per-k-point G-to-grid maps).
    ROW = enum.auto()
    #: Of a two-dimensional container: the entries of each column along the first axis (``A[x, c] != A[y, c]`` for
    #: ``x != y``); two columns may share values (LULESH's per-corner node lists).
    COLUMN = enum.auto()
    #: The entries within each segment ``[segments[r], segments[r + 1])`` (unique column indices in every row of a CSR
    #: matrix whose row pointers are ``segments``).
    SEGMENT = enum.auto()
    #: The entries at the positions where the container ``segments`` names (the coloring, of the same extent) holds one
    #: value: a write index injective within each color class (FEM assembly). With ``segments`` a second index array
    #: the pairs ``(A[x], segments[x])`` are distinct (a COO list after ``sum_duplicates``, a mesh edge list): a store
    #: into ``C[A[x], B[x]]`` meets no other iteration's.
    COLOR = enum.auto()
    #: The entries at the positions ``lo <= x <= hi`` (what a parallel map that covers part of the container declares).
    SPAN = enum.auto()


#: The fields a premise of each kind, or of each distinct group, cannot do without; the others default to the whole
#: container or are unused.
REQUIRED_FIELDS: dict[FactKind | DistinctGroup, tuple[str, ...]] = {
    DistinctGroup.SEGMENT: ("segments",),
    DistinctGroup.COLOR: ("segments",),
    DistinctGroup.SPAN: ("lo", "hi"),
    FactKind.LEVEL_SCHEDULE: ("segments",),
    FactKind.HERMITIAN: ("partners", "grid"),
}


class PremiseSource(enum.Enum):
    """Who establishes a premise; ordered from strongest to weakest."""

    #: The caller.
    DECLARED = 1
    #: The descriptor's dtype: no rewrite of the program can break it.
    DTYPE = 2
    #: The program alone, as long as the accesses it is proven from stay.
    INFERRED = 3
    #: The program together with a declared premise.
    DERIVED = 4
    #: A run-time check, in the branch it guards.
    CHECKED = 5

    @property
    def by_program(self) -> bool:
        """Whether the program establishes the premise at every point its proof covers, not only on entry."""
        return self in (PremiseSource.DTYPE, PremiseSource.INFERRED, PremiseSource.DERIVED)


@dataclasses.dataclass(frozen=True, slots=True)
class Premise:
    """A fact about the contents of one container; ``lo``, ``hi``, ``width`` and ``grid`` are symbolic, ``segments``
    and ``partners`` name containers. An ``ORDER`` premise without ``width`` has width 0, a ``DISTINCT`` premise
    without ``group`` the group ``ALL``."""

    kind: FactKind
    lo: sympy.Expr | None = None
    hi: sympy.Expr | None = None
    sentinel: int | None = None
    segments: str | None = None
    width: sympy.Expr | None = None
    partners: tuple[str, str] | None = None
    grid: tuple[sympy.Expr, ...] | None = None
    strict: bool = False
    group: DistinctGroup | None = None
    #: The symbol ``width`` names for the segment's own index: ``A[x] + width(x) <= A[y]``; ``None`` for a fixed width.
    element: str | None = None
    source: PremiseSource = dataclasses.field(default=PremiseSource.DECLARED, compare=False)
    #: How it was established, for display only.
    origin: str = dataclasses.field(default="", compare=False)

    def __post_init__(self) -> None:
        if self.kind is FactKind.ORDER and self.width is None:
            object.__setattr__(self, "width", sympy.Integer(0))
        if self.kind is FactKind.DISTINCT and self.group is None:
            object.__setattr__(self, "group", DistinctGroup.ALL)

    def replaced(self, mapping, renames: dict[str, str] | None = None) -> "Premise":
        """This fact with its bounds', width's and grid's symbols replaced, as ``symbolic.replace_symbols`` does, and
        the containers it names renamed by ``renames``."""
        bound = [None if b is None else symbolic.replace_symbols(b, mapping) for b in (self.lo, self.hi)]
        # The segment index is bound in the width, not a symbol of the program
        own = {key: value for key, value in (mapping or {}).items() if key != self.element}
        bound.append(None if self.width is None else symbolic.replace_symbols(self.width, own))
        names = renames or {}
        segments = None if self.segments is None else names.get(self.segments, self.segments)
        partners = (
            None
            if self.partners is None
            else (names.get(self.partners[0], self.partners[0]), names.get(self.partners[1], self.partners[1]))
        )
        grid = None if self.grid is None else tuple(symbolic.replace_symbols(e, mapping) for e in self.grid)
        return dataclasses.replace(
            self, lo=bound[0], hi=bound[1], segments=segments, width=bound[2], partners=partners, grid=grid
        )

    def names(self) -> set[str]:
        """The symbols the bounds, the width and the grid name."""
        exprs = [b for b in (self.lo, self.hi, self.width) if b is not None] + list(self.grid or ())
        return {str(s) for b in exprs for s in b.free_symbols} - {self.element}

    def missing_fields(self) -> list[str]:
        """The fields :data:`REQUIRED_FIELDS` asks of this premise's kind or group that it leaves unset."""
        values = {
            "lo": self.lo,
            "hi": self.hi,
            "segments": self.segments,
            "width": self.width,
            "partners": self.partners,
            "grid": self.grid,
        }
        form = self.group if self.kind is FactKind.DISTINCT else self.kind
        return [name for name in REQUIRED_FIELDS.get(form, ()) if values[name] is None]

    def containers(self) -> list[str]:
        """The other containers this fact names."""
        return ([self.segments] if self.segments is not None else []) + list(self.partners or ())

    def is_distinct(self, group: DistinctGroup) -> bool:
        """Whether this is a ``DISTINCT`` premise of ``group``."""
        return self.kind is FactKind.DISTINCT and self.group is group

    def is_nonnegative(self) -> bool:
        """Whether this says every entry is ``>= 0``: a ``BOUND`` from a nonnegative number."""
        return self.kind is FactKind.BOUND and self.lo is not None and self.lo.is_number and self.lo >= 0

    def any_rank(self) -> bool:
        """Whether the fact is stated for a container of any rank, not only a one-dimensional one."""
        if self.kind is FactKind.DISTINCT:
            return self.group in (DistinctGroup.ROW, DistinctGroup.COLUMN)
        return self.kind in (
            FactKind.BOUND,
            FactKind.SYMMETRIC_ADJACENCY,
            FactKind.HERMITIAN,
            FactKind.ZERO_TAIL,
        )

    def text(self, array: str) -> str:
        if self.kind is FactKind.BOUND:
            if self.lo == 0 and self.hi is None:
                return f"{array} positive" if self.strict else f"{array} nonnegative"
            opening = "(" if self.strict or self.lo is None else "["
            closing = ")" if self.hi is None else "]"
            return f"{array} in {opening}{'-oo' if self.lo is None else self.lo}, {'oo' if self.hi is None else self.hi}{closing}"
        if self.kind is FactKind.ORDER:
            if self.width == 0:
                return f"{array} nondecreasing on [{self.lo}, {self.hi}]"
            at = "" if self.element is None else f" (segment {self.element})"
            return f"{array} starts ascending disjoint segments of width {self.width}{at} on [{self.lo}, {self.hi}]"
        if self.kind is FactKind.DISTINCT:
            if self.group is DistinctGroup.ROW:
                return f"{array} injective within each row"
            if self.group is DistinctGroup.COLUMN:
                return f"{array} injective within each column"
            if self.group is DistinctGroup.SEGMENT:
                return f"{array} injective within each segment of {self.segments}"
            if self.group is DistinctGroup.COLOR:
                return f"{array} injective within each color of {self.segments}"
            if self.group is DistinctGroup.SPAN:
                return f"{array} injective on [{self.lo}, {self.hi}]"
            values = f" with values in [{self.lo}, {self.hi}]" if self.lo is not None else ""
            off = f" apart from {self.sentinel}" if self.sentinel is not None else ""
            return f"{array} injective{off}{values}"
        if self.kind is FactKind.LEVEL_SCHEDULE:
            return f"{array} level-scheduled with {self.segments}"
        if self.kind is FactKind.SYMMETRIC_ADJACENCY:
            blocks = f" with blocks {self.segments}" if self.segments is not None else ""
            return f"{array} a symmetric adjacency{blocks}"
        if self.kind is FactKind.HERMITIAN and self.partners is not None:
            plus, minus = self.partners
            return f"{array} conjugate-symmetric through {plus} (G) and {minus} (-G) on the grid {self.grid}"
        if self.kind is FactKind.SYMMETRIC_LAST_TWO_AXES:
            return f"{array} symmetric in its last two axes"
        return f"{array} zero from its first zero on, on [{self.lo}, {self.hi}] of its last axis"


def permutation(lo: sympy.Expr, hi: sympy.Expr) -> Premise:
    """``permutation(lo..hi)``: every value in ``[lo, hi]`` once (over an array of extent ``hi - lo + 1``)."""
    return Premise(FactKind.DISTINCT, sympy.sympify(lo), sympy.sympify(hi))


def disjoint_segments(lo: sympy.Expr, hi: sympy.Expr, width: sympy.Expr, element: str | None = None) -> Premise:
    """``A[x] + width <= A[y]`` for ``lo <= x < y <= hi``: the segments ``[A[x], A[x] + width)`` ascend disjoint. A
    width that names ``element`` is the width of segment ``x`` at ``element = x``."""
    return Premise(FactKind.ORDER, sympy.sympify(lo), sympy.sympify(hi), width=sympy.sympify(width), element=element)


class Truth(enum.Enum):
    TRUE = enum.auto()
    FALSE = enum.auto()
    UNKNOWN = enum.auto()


class InconsistentPremisesError(ValueError):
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
    expression, or a comparison of truth values (``(a == b) == c``), which no order relation states."""
    if not isinstance(condition, sympy.Rel) or not all(isinstance(side, sympy.Expr) for side in condition.args):
        return None
    if isinstance(condition, (sympy.StrictLessThan, sympy.LessThan)):
        kind = RelationKind.LT if isinstance(condition, sympy.StrictLessThan) else RelationKind.LE
        return Relation(kind, condition.lhs, condition.rhs)
    if isinstance(condition, (sympy.StrictGreaterThan, sympy.GreaterThan)):
        kind = RelationKind.LT if isinstance(condition, sympy.StrictGreaterThan) else RelationKind.LE
        return Relation(kind, condition.rhs, condition.lhs)
    if isinstance(condition, (sympy.Equality, sympy.Unequality)):
        kind = RelationKind.EQ if isinstance(condition, sympy.Equality) else RelationKind.NE
        return Relation(kind, condition.lhs, condition.rhs)
    return None


def as_relation(fact: Relation | sympy.Basic | str) -> Relation:
    """The relation a fact states: a ``Relation``, a comparison such as ``A > B``, or its text (``"A == B"``).

    :raise ValueError: If the fact is no comparison, or one whose truth no symbol decides. ``A == B`` in Python compares
                       the two objects, so an equality is written as text or as ``sympy.Eq(A, B)``.
    """
    if isinstance(fact, Relation):
        return fact
    condition = symbolic.pystr_to_symbolic(fact) if isinstance(fact, str) else fact
    relation = comparison_relation(condition)
    if relation is None:
        raise ValueError(f'"{fact}" is not a comparison of symbolic expressions, such as A > B, A > 2 or "A == B"')
    return relation


@functools.lru_cache(maxsize=1 << 16, typed=True)
def relation_order_text(kind: RelationKind, lhs: sympy.Expr, rhs: sympy.Expr) -> tuple[str, str, str]:
    """``relation_order`` of the relation ``lhs <kind> rhs``: its text, a pure function of the (immutable) sides."""
    return kind.name, str(lhs), str(rhs)


def relation_order(relation: Relation) -> tuple[str, str, str]:
    """The canonical sort key of a relation. Printing the sides is the cost of building ``Facts``, and the same
    relations are given again and again (every derivation of the facts of a scope), so the text is cached."""
    return relation_order_text(relation.kind, relation.lhs, relation.rhs)


class Facts:
    """
    Relations that may be assumed, and which symbol names are integers (from their dtypes). Passed explicitly to every
    proof; ``Facts.none()`` assumes nothing. The relations are solved once, on construction, into ``substitution``,
    which rewrites a symbol as an expression of nonnegative slack variables; ``slacks`` gives each slack as the difference
    of its relation (and each divisibility quotient as the quotient of its sides), ``residuals`` the bounds (expressions ``>= 0``) of slacks solved away, and ``nonzero`` keeps the
    ``!=`` facts.

    ``small`` names the ``SMALL`` symbols and ``parameters`` the symbols a check at program entry can read; an order
    proven only from their scales is added to ``assumed``, the runtime assumptions of the SDFG the facts belong to.
    Without ``assumed``, scales prove nothing.
    """

    __slots__ = (
        "relations",
        "integers",
        "small",
        "parameters",
        "assumed",
        "solution",
        "fallback",
        "memo",
    )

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
        check: bool = True,
        fallback: Iterable[Relation] | None = None,
    ) -> None:
        """:param check: Solve the relations now, raising ``InconsistentPremisesError`` if they contradict; without,
        they are solved by the first proof that needs them.
        :param fallback: The relations solved instead when ``relations`` contradict (``check`` off only): a subset that
            is sound to know where they do."""
        # A canonical order, so that what is proven does not depend on the order the facts were given in
        self.relations = tuple(sorted(dict.fromkeys(relations), key=relation_order))
        self.integers = integers
        self.small = small
        self.parameters = parameters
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
            except InconsistentPremisesError:
                if self.fallback is None:
                    raise
                # ``relations`` stay the key: equal facts share their proofs either way
                self.solution = solve(self.fallback, self.integers)
        return self.solution

    def known(self) -> tuple[Relation, ...]:
        """The relations the facts are solved from: the fallback when ``relations`` contradict."""
        # Whether they contradict is decided per group of relations sharing symbols, each solved once for every facts
        # holding it, not by solving all relations of every scope (most of QE vexx's LoopToMap)
        if self.fallback is not None and self.solution is None and consistent(self.relations, self.integers):
            self.fallback = None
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
        """These facts with more relations, the same scales, recording into the same assumptions."""
        return Facts((*self.known(), *relations), self.integers, self.small, self.parameters, self.assumed)

    def about(self, names: set[str]) -> "Facts":
        """These facts without the relations sharing no symbol with ``names``, directly or through other relations:
        what they prove about an expression over ``names`` is the same."""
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
        # A part of facts is as consistent as the whole
        return Facts(
            kept, self.integers & names, self.small & names, self.parameters & names, self.assumed, check=False
        )

    def recording(self, assumed: OrderedSet[Relation] | None) -> "Facts":
        """These facts, recording into ``assumed`` instead."""
        recording = copy.copy(self)
        recording.assumed = assumed
        # ``about`` hands its parts the assumptions recorded into
        recording.memo = None
        return recording

    # Determined by what it proves, so equal facts share cached proofs; where proofs are recorded is no part of it,
    # but whether they may be (scales prove nothing without) is
    def key(self) -> tuple[object, ...]:
        return (self.relations, self.integers, self.small, self.parameters, self.assumed is not None)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Facts) and self.key() == other.key()

    def __hash__(self) -> int:
        return hash(self.key())

    def assumptions(self, name: str) -> dict[str, bool]:
        """The SymPy assumptions the facts prove for the symbol ``name``: integrality from its dtype, and a sign, or at
        least that it is nonzero."""
        assumed = {"integer": True} if name in self.integers else {"real": True}
        free, zero = sympy.Symbol(name), sympy.Integer(0)
        for kind, lhs, rhs, sign in (
            (RelationKind.LT, zero, free, "positive"),
            (RelationKind.LE, zero, free, "nonnegative"),
            (RelationKind.LT, free, zero, "negative"),
            (RelationKind.LE, free, zero, "nonpositive"),
        ):
            if ask(Relation(kind, lhs, rhs), self) is Truth.TRUE:
                assumed[sign] = True
                break
        else:
            if ask(Relation(RelationKind.NE, free, zero), self) is Truth.TRUE:
                assumed["nonzero"] = True
        return assumed


@functools.lru_cache(maxsize=1 << 14, typed=True)
def expression_shape(expr: sympy.Basic) -> tuple[tuple[object, ...], tuple[sympy.Symbol, ...]] | None:
    """``expr`` in preorder without the names of its symbols, and those symbols in that order. None when a symbol is
    not known by its name (a ``Dummy``, an undefined value)."""
    tokens: list[object] = []
    symbols: list[sympy.Symbol] = []
    pending: list[object] = [expr]
    while pending:
        node = pending.pop()
        if isinstance(node, sympy.Symbol):
            if type(node) not in (sympy.Symbol, symbolic.symbol):
                return None
            symbols.append(node)
            tokens.append((type(node), frozenset(node.assumptions0.items())))
        elif isinstance(node, sympy.Basic) and node.args:
            tokens.append((node.func, len(node.args)))
            pending.extend(reversed(node.args))
        else:
            tokens.append((type(node), node))
    return tuple(tokens), tuple(symbols)


@functools.lru_cache(maxsize=1 << 14)
def generator_order(names: tuple[str, ...]) -> tuple[int, ...]:
    """The places in ``names`` in the order SymPy gives the generators of a polynomial over them (``i`` before ``N``):
    the form ``sympy.simplify`` picks follows it."""
    if len(names) < 2:
        return tuple(range(len(names)))
    generators = sympy.Poly(sympy.Add(*map(sympy.Symbol, names))).gens
    return tuple(names.index(str(generator)) for generator in generators)


class Question:
    """A question to the prover: an expression, or None for the solution of the relations alone, under facts. Questions
    that differ only in the names of their symbols are equal (the bounds of two loops of one range), so a cache keyed
    by them answers all by the first one asked. The prover reads of a name its place in the order of the names, whether
    it is a renamed outer symbol (its ``:``) and, in ``sympy.simplify``, its place among generators; the key has
    all three."""

    __slots__ = ("expr", "facts", "names", "symbols", "key")

    expr: sympy.Expr | None
    facts: Facts
    names: tuple[str, ...]
    symbols: dict[str, sympy.Symbol]
    key: tuple[object, ...]

    def __init__(self, expr: sympy.Expr | None, facts: Facts) -> None:
        self.expr, self.facts = expr, facts
        self.names, self.symbols = (), {}
        self.key = (type(expr), expr, facts)
        asked = [] if expr is None else [sympy.sympify(expr)]
        sides = [sympy.sympify(side) for relation in facts.relations for side in (relation.lhs, relation.rhs)]
        shapes = [expression_shape(side) for side in (*asked, *sides)]
        if None in shapes:
            return
        occurring = [symbol for shape in shapes if shape is not None for symbol in shape[1]]
        self.names = tuple(sorted({symbol.name for symbol in occurring}))
        # Those of ``expr`` first: an answer is written in them
        for symbol in occurring:
            self.symbols.setdefault(symbol.name, symbol)
        places = {name: place for place, name in enumerate(self.names)}
        self.key = (
            type(expr),
            tuple(shape[0] for shape in shapes if shape is not None),
            tuple(places[symbol.name] for symbol in occurring),
            tuple(":" in name for name in self.names),
            () if expr is None else generator_order(self.names),
            tuple(relation.kind for relation in facts.relations),
            *(
                frozenset(places.get(name, name) for name in names)
                for names in (facts.integers, facts.small, facts.parameters)
            ),
            facts.assumed is not None,
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Question) and self.key == other.key

    def __hash__(self) -> int:
        return hash(self.key)

    def restated(self, answer: sympy.Expr, asker: "Question") -> sympy.Expr:
        """``answer``, given to ``asker``, an equal question, in the names of this one."""
        named = dict(zip(asker.names, self.names))
        return answer.xreplace(
            {
                free: self.renamed(free, named[free.name])
                # The container of ``a[i]`` is no free symbol, but part of the question
                for free in answer.atoms(sympy.Symbol)
                if type(free) in (sympy.Symbol, symbolic.symbol) and free.name in named
            }
        )

    def renamed(self, free: sympy.Symbol, name: str) -> sympy.Symbol:
        """``free`` as ``name``: the symbol this question has of that name, if it is one of the same kind."""
        own = self.symbols[name]
        found = symbolic.symbol(name) if type(free) is symbolic.symbol else sympy.Symbol(name, **free.assumptions0)
        return own if type(own) is type(found) and own == found else found


class cached_proof:
    """``lru_cache`` for ``function(expr, facts)``, an expression, that keeps what the proofs assumed with the result, and
    records it into ``facts.assumed`` on every call, a cache hit included. A question that differs from an answered one
    in the names of its symbols only (:class:`Question`) takes that answer."""

    def __init__(self, function: Callable[[sympy.Expr, Facts], sympy.Expr]) -> None:
        functools.update_wrapper(self, function)

        def prove_now(expr: sympy.Expr, facts: Facts) -> tuple[sympy.Expr, tuple[Relation, ...]]:
            assumed: OrderedSet[Relation] | None = None if facts.assumed is None else OrderedSet()
            return function(expr, facts.recording(assumed)), tuple(assumed or ())

        @functools.lru_cache(maxsize=2048)
        def proved(question: Question) -> tuple[Question, sympy.Expr, tuple[Relation, ...]]:
            return question, *prove_now(question.expr, question.facts)

        @functools.lru_cache(maxsize=2048, typed=True)
        def cached(expr: sympy.Expr, facts: Facts) -> tuple[sympy.Expr, tuple[Relation, ...]]:
            question = Question(expr, facts)
            asker, result, assumed = proved(question)
            if asker.names == question.names:
                return result, assumed
            restated = question.restated(result, asker)
            before, after = expression_shape(result), expression_shape(restated)
            # An unevaluated answer (a ``Max`` left as built) may evaluate when it is rebuilt
            if before is None or after is None or before[0] != after[0]:
                return prove_now(expr, facts)
            return restated, tuple(
                Relation(kind, *(question.restated(sympy.sympify(side), asker) for side in sides))
                for kind, *sides in assumed
            )

        def cache_clear() -> None:
            cached.cache_clear()
            proved.cache_clear()

        self.cached = cached
        self.cache_info = cached.cache_info
        self.cache_clear = cache_clear

    def __call__(self, expr: sympy.Expr, facts: Facts) -> sympy.Expr:
        # Only the relations connected to the symbols of ``expr`` decide it, so facts that differ elsewhere (the
        # iterators of other loops) share the cached result
        names = {str(free) for free in sympy.sympify(expr).free_symbols}
        result, assumed = self.cached(expr, facts.about(names))
        if facts.assumed is not None:
            facts.assumed.update(assumed)
        return result


@functools.lru_cache(maxsize=4096)
def relation_names(relation: Relation) -> frozenset[str]:
    return frozenset(str(free) for side in (relation.lhs, relation.rhs) for free in sympy.sympify(side).free_symbols)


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


def linear_coeff(expr: sympy.Expr, free: sympy.Symbol) -> sympy.Expr | None:
    """The coefficient of ``free`` if ``expr`` (expanded) is degree 1 in ``free``, else ``None``.

    Walks the top-level sum in O(terms) instead of constructing a multivariate :class:`sympy.Poly`, falling back to
    ``as_poly`` only when an unexpanded factor contains ``free`` inside a sum."""
    if free not in expr.free_symbols:
        return None
    coeffs: list[sympy.Expr] = []
    for term in sympy.Add.make_args(expr):
        if free not in term.free_symbols:
            continue
        if term == free:
            coeffs.append(sympy.S.One)
        elif isinstance(term, sympy.Mul):
            if free in term.args:
                others = [arg for arg in term.args if arg is not free]
                if any(free in arg.free_symbols for arg in others):
                    return None
                coeffs.append(sympy.Mul(*others) if others else sympy.S.One)
            elif any(isinstance(arg, sympy.Add) and free in arg.free_symbols for arg in term.args):
                poly = expr.as_poly(free)
                return cast(sympy.Expr, poly.coeff_monomial(free)) if poly is not None and poly.degree() == 1 else None
            else:
                return None
        else:
            return None
    if not coeffs:
        return None
    coeff = sympy.Add(*coeffs)
    return None if coeff == 0 else coeff


def linear_in(difference: sympy.Expr, free: sympy.Symbol) -> bool:
    """Whether ``difference`` is of degree 1 in ``free``, with a numeric coefficient."""
    coefficient = linear_coeff(difference, free)
    return coefficient is not None and bool(coefficient.is_number)


def linear_slacks(difference: sympy.Expr) -> list[sympy.Dummy]:
    """The slacks ``difference`` is linear in, with a numeric coefficient, in creation order."""
    return sorted(
        (
            free
            for free in difference.free_symbols
            if isinstance(free, sympy.Dummy)
            and free.is_nonnegative  # A slack, not the quotient of a divisibility fact
            and linear_in(difference, free)
        ),
        key=lambda free: free.dummy_index,
    )


def linear_symbols(difference: sympy.Expr) -> list[sympy.Symbol]:
    """The non-slack symbols ``difference`` is linear in, with a numeric coefficient, by name."""
    symbols = [
        free for free in difference.free_symbols if isinstance(free, sympy.Symbol) and not isinstance(free, sympy.Dummy)
    ]
    return sorted(
        (free for free in symbols if linear_in(difference, free)),
        key=lambda free: free.name,
    )


def split_extrema(relation: Relation) -> list[Relation]:
    """
    An ordering whose difference ``rhs - lhs`` adds a ``Min`` (or subtracts a ``Max``) as one relation per argument,
    since it holds exactly when it holds for every one; ``a <= Min(b, c) - 1`` is ``a <= b - 1`` and ``a <= c - 1``.
    """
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


def consistent(relations: tuple[Relation, ...], integers: frozenset[str]) -> bool:
    """Whether ``relations`` do not contradict: ``eliminate`` solves each relation over the symbols of the relations it
    shares symbols with, so they contradict exactly when the relations of one such group do."""
    groups: list[tuple[frozenset[str], list[int]]] = []
    for index, relation in enumerate(relations):
        names, members = relation_names(relation), [index]
        for group in [group for group in groups if group[0] & names]:
            groups.remove(group)
            names, members = names | group[0], members + group[1]
        groups.append((names, members))
    try:
        for names, members in groups:
            # In the order of ``relations``, as the whole would solve them
            solve(tuple(relations[index] for index in sorted(members)), integers & names)
    except InconsistentPremisesError:
        return False
    return True


Solution = tuple[
    dict[sympy.Symbol, sympy.Expr], dict[sympy.Dummy, sympy.Expr], tuple[sympy.Expr, ...], tuple[sympy.Expr, ...]
]


@functools.lru_cache(maxsize=1 << 14)
def solve(relations: tuple[Relation, ...], integers: frozenset[str]) -> Solution:
    """What ``Facts`` solves its relations into, shared by equal facts and never modified: the substitution, slacks and
    residuals ``eliminate`` gives, and the ``!=`` facts reduced through the substitution. Relations that differ from
    solved ones in the names of their symbols only (:class:`Question`) take their solution."""
    facts = Facts((), integers, check=False)
    facts.relations = relations  # In the order given, which decides what is solved for what
    question = Question(None, facts)
    asker, solution = solve_question(question)
    if asker.names == question.names:
        return solution
    substitution, slacks, residuals, nonzero = solution
    return (
        {question.restated(target, asker): question.restated(value, asker) for target, value in substitution.items()},
        {slack: question.restated(value, asker) for slack, value in slacks.items()},
        tuple(question.restated(residual, asker) for residual in residuals),
        tuple(question.restated(difference, asker) for difference in nonzero),
    )


@functools.lru_cache(maxsize=1 << 14)
def solve_question(question: Question) -> tuple[Question, Solution]:
    relations, integers = question.facts.relations, question.facts.integers
    substitution, slacks, residuals = eliminate(relations, integers)
    nonzero = tuple(
        reduced(relation, integers, substitution) for relation in relations if relation.kind is RelationKind.NE
    )
    if any(difference.is_zero for difference in nonzero):
        raise InconsistentPremisesError(
            "relations", [f"{lhs} != {rhs}" for kind, lhs, rhs in relations if kind is RelationKind.NE]
        )
    return question, (substitution, slacks, residuals, nonzero)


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
    splits = [split for relation in relations for split in split_extrema(relation)]
    # A divisibility fact last: solved first, it rewrites its multiple in a quotient no later order on it can bound
    for relation in sorted(splits, key=lambda relation: relation.kind is RelationKind.DIVIDES):
        # SymPy rewrites a ``Mod`` it is substituted into by Python's rounding (``Mod(x + 2, 2)`` is ``Mod(x, 2)``),
        # which C's ``%`` does not share; leaving such a fact out only proves less
        if relation.kind is RelationKind.NE or any(
            sympy.sympify(side).atoms(sympy.Mod) for side in (relation.lhs, relation.rhs)
        ):
            continue
        kind = RelationKind.LT if relation.kind is RelationKind.MUCH_LT else relation.kind
        if kind is RelationKind.DIVIDES:
            # The multiple equals the divisor times an integer quotient
            divisor, multiple = (rewritten(side, integers, substitution) for side in (relation.lhs, relation.rhs))
            if divisor.is_number and multiple.is_number:
                if not (multiple.is_zero if divisor.is_zero else (multiple / divisor).is_integer):
                    raise InconsistentPremisesError("relations", [f"{relation.lhs} DIVIDES {relation.rhs}"])
                continue
            quotient = sympy.Dummy("quotient", integer=True)
            difference = sympy.expand(multiple - divisor * quotient)
            kind = RelationKind.EQ
            # Written back like a slack, as the quotient of the original sides
            slacks[quotient] = with_integers(cast(sympy.Expr, sympy.sympify(relation.rhs / relation.lhs)), integers)
        else:
            difference = reduced(relation, integers, substitution)
        original = with_integers(cast(sympy.Expr, sympy.sympify(relation.rhs - relation.lhs)), integers)
        diff_is_int = is_provably_integer(difference)
        if kind is RelationKind.LT and diff_is_int:
            difference -= 1
            original -= 1
        if leaf_proves_sign(-difference, True) or (kind is RelationKind.EQ and difference.is_nonzero):
            raise InconsistentPremisesError("relations", [f"{relation.lhs} {relation.kind.name} {relation.rhs}"])
        # A relation over slacks only constrains earlier relations; solving it for a slack keeps it, and forgetting
        # that slack's own bound only proves less
        linear = linear_symbols(difference) or linear_slacks(difference)
        if not linear:
            # An order over terms no symbol is solvable from (``0 <= a[i]`` once ``x = a[i]``) is still a bound
            if kind is not RelationKind.EQ and not difference.is_number:
                residuals.append(difference)
            continue
        target = linear[-1]
        coefficient = cast(sympy.Expr, difference.coeff(target))  # numeric, checked by linear_symbols
        slack = (
            sympy.Integer(0)
            if kind is RelationKind.EQ
            else sympy.Dummy("slack", integer=diff_is_int or None, nonnegative=True)
        )
        if isinstance(slack, sympy.Dummy):
            slacks[slack] = original
        solved = sympy.expand((slack - (difference - coefficient * target)) / coefficient)
        # Every value is expanded already: only those that read ``target`` change (a solve of R relations rewrote all
        # R values per relation)
        substitution = {
            name: sympy.expand(value.xreplace({target: solved})) if target in value.free_symbols else value
            for name, value in substitution.items()
        }
        residuals = [
            sympy.expand(residual.xreplace({target: solved})) if target in residual.free_symbols else residual
            for residual in residuals
        ]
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
    #: ``int_floor``: C's ``/``, which truncates
    TRUNC = enum.auto()
    CEIL = enum.auto()
    MOD = enum.auto()
    #: SymPy's ``floor`` and ``ceiling`` of a real: exact, whatever the sign of their argument
    REAL_FLOOR = enum.auto()
    REAL_CEIL = enum.auto()
    #: ``int_sqrt``: the integer square root, -1 below zero
    SQRT = enum.auto()

    @property
    def exact(self) -> bool:
        """Whether the bounds hold for every argument, not only for a nonnegative numerator over a positive
        denominator."""
        return self in (DivisionKind.REAL_FLOOR, DivisionKind.REAL_CEIL, DivisionKind.SQRT)


class Division(NamedTuple):
    """
    A ``py_floor``, ``int_floor``, ``int_ceil`` or ``Mod`` in a query. ``py_floor`` floors like Python, so its bounds
    hold for every numerator over a positive denominator. ``int_floor``, ``%`` and ``int_ceil`` divide like C++, with
    truncation (``dace::math::int_ceil`` is ``(x + y - 1) / y``), which agrees with rounding down only for a
    nonnegative numerator over a positive denominator, so only there are their bounds known.
    """

    kind: DivisionKind
    numerator: sympy.Expr
    denominator: sympy.Expr

    def bounds(self, lower: bool) -> tuple[sympy.Expr, ...]:
        """The lower (or upper) bounds of the quotient (or remainder), for a nonnegative numerator over a positive
        denominator."""
        x, y = self.numerator, self.denominator
        if self.kind in (DivisionKind.FLOOR, DivisionKind.TRUNC):
            return ((x - y + 1) / y,) if lower else (x / y,)
        if self.kind is DivisionKind.CEIL:
            return (sympy.Integer(0), x / y) if lower else ((x + y - 1) / y, x)
        if self.kind is DivisionKind.REAL_FLOOR:
            return (x - 1,) if lower else (x,)
        if self.kind is DivisionKind.REAL_CEIL:
            return (x,) if lower else (x + 1,)
        if self.kind is DivisionKind.SQRT:
            return (sympy.Integer(-1),) if lower else ()
        return (sympy.Integer(0),) if lower else (y - 1, x)


def division_kind(atom: sympy.Expr) -> DivisionKind:
    if isinstance(atom, sympy.floor):
        return DivisionKind.REAL_FLOOR
    if isinstance(atom, sympy.ceiling):
        return DivisionKind.REAL_CEIL
    if isinstance(atom, symbolic.int_sqrt):
        return DivisionKind.SQRT
    if isinstance(atom, symbolic.py_floor):
        return DivisionKind.FLOOR
    if isinstance(atom, symbolic.int_floor):
        return DivisionKind.TRUNC
    if isinstance(atom, symbolic.int_ceil):
        return DivisionKind.CEIL
    return DivisionKind.MOD


def integer_floor(division: Division, integers: frozenset[str]) -> Division:
    """The real ``floor(n / d)`` of an integer ``n`` over a positive integer constant ``d`` as the integer division it
    is, whose lower bound ``(n - d + 1) / d`` is tighter than the real ``n / d - 1``: ``floor((H - 1) / 4) >= 0`` for
    a positive integer ``H`` (a stride-4 stage's extent)."""
    numerator, denominator = sympy.fraction(sympy.together(division.numerator))
    numerator = with_integers(cast(sympy.Expr, sympy.expand(numerator)), integers)
    if not (denominator.is_Integer and denominator.is_positive and numerator.is_integer):
        return division
    return Division(DivisionKind.FLOOR, numerator, cast(sympy.Expr, denominator))


def lowered(
    expr: sympy.Expr,
    integers: frozenset[str],
    substitution: dict[sympy.Symbol, sympy.Expr],
    divisions: dict[sympy.Symbol, Division],
) -> sympy.Expr:
    """
    ``expr`` with every division replaced, innermost first, by an integer placeholder recorded in ``divisions`` (the
    same division by the same placeholder), whose operands are rewritten through ``substitution``. This comes before
    anything rebuilds ``expr``, which would have SymPy rewrite a ``Mod`` by Python's rounding.
    """
    division_types = (
        symbolic.int_floor,
        symbolic.py_floor,
        symbolic.int_ceil,
        sympy.Mod,
        sympy.floor,
        sympy.ceiling,
        symbolic.int_sqrt,
    )
    while innermost := [
        atom for atom in expr.atoms(*division_types) if not any(arg.atoms(*division_types) for arg in atom.args)
    ]:
        replacements: dict[sympy.Expr, sympy.Symbol] = {}
        for atom in sorted(innermost, key=str):
            # Placeholders of inner divisions are integers too
            known = integers | {placeholder.name for placeholder in divisions}
            numerator, denominator = (
                lowered(
                    sympy.expand(with_integers(cast(sympy.Expr, arg), known).xreplace(substitution)),
                    integers,
                    {},
                    divisions,
                )
                for arg in (*atom.args, sympy.Integer(1))[:2]
            )
            division = Division(division_kind(atom), numerator, denominator)
            if division.kind is DivisionKind.REAL_FLOOR:
                division = integer_floor(division, known)
            # An exact quotient (and its zero remainder) is the same under C's truncation and Python's rounding; an
            # exact int_ceil is not, as C computes it as ``(x + y - 1) / y``
            quotient = cast(sympy.Expr, sympy.cancel(numerator / denominator))
            if division.kind in (
                DivisionKind.FLOOR,
                DivisionKind.TRUNC,
                DivisionKind.MOD,
                DivisionKind.REAL_FLOOR,
                DivisionKind.REAL_CEIL,
            ) and (quotient.is_integer):
                replacements[atom] = sympy.Integer(0) if division.kind is DivisionKind.MOD else quotient
                continue
            placeholder = next((known for known, existing in divisions.items() if existing == division), None)
            if placeholder is None:
                # The name cannot be a program symbol, so the placeholder never meets the substitution
                placeholder = sympy.Symbol(f"{division.kind.name.lower()}:{len(divisions)}", integer=True)
                divisions[placeholder] = division
            replacements[atom] = placeholder
        expr = expr.xreplace(replacements)
    return expr


def is_provably_integer(expr: sympy.Expr) -> bool:
    """Whether ``expr`` is provably an integer without invoking SymPy's expensive parity/fraction assumptions on
    expanded sums with symbolic denominators (which always return ``None``)."""
    if isinstance(expr, sympy.Integer):
        return True
    if isinstance(expr, sympy.Rational):
        return False
    if isinstance(expr, sympy.Symbol):
        return expr.is_integer is True
    if isinstance(expr, sympy.Pow):
        if expr.exp.is_negative:
            return False
        if isinstance(expr.exp, sympy.Integer) and expr.exp > 0:
            return is_provably_integer(expr.base)
        return expr.is_integer is True
    if isinstance(expr, sympy.Mul):
        has_sym_denom = False
        all_int = True
        for arg in expr.args:
            if isinstance(arg, sympy.Pow) and arg.exp.is_negative:
                if arg.base.is_Integer is not True:
                    has_sym_denom = True
                all_int = False
            elif not is_provably_integer(arg):
                all_int = False
        if all_int:
            return True
        if has_sym_denom:
            return False
        return expr.is_integer is True
    if isinstance(expr, sympy.Add):
        has_non_int = False
        for term in expr.args:
            if not is_provably_integer(term):
                has_non_int = True
                # An expanded sum with a symbolic-denominator term (e.g. ``_slack / (_slack + 1)``) never proves
                # integral in SymPy without ``together``/``cancel``.
                if any(
                    isinstance(f, sympy.Pow) and f.exp.is_negative and f.base.is_Integer is not True
                    for f in sympy.Mul.make_args(term)
                ):
                    return False
        if not has_non_int:
            return True
        return expr.is_integer is True
    return expr.is_integer is True


def term_sign(expr: sympy.Expr) -> int | None:
    """Fast sound sign classification of ``expr`` over nonnegative slacks and real symbols:
    ``2`` (provably > 0), ``1`` (provably >= 0), ``0`` (zero), ``-1`` (provably <= 0), ``-2`` (provably < 0),
    or ``None`` (unknown). Avoids SymPy's ``Add._eval_is_extended_positive``/``_monotonic_sign`` fallback on
    multi-variable mixed-sign sums."""
    if expr.is_Number:
        if expr.is_zero:
            return 0
        return 2 if expr.is_positive else -2
    if isinstance(expr, sympy.Symbol):
        if expr.is_positive is True:
            return 2
        if expr.is_nonnegative is True:
            return 1
        if expr.is_negative is True:
            return -2
        if expr.is_nonpositive is True:
            return -1
        return None
    if isinstance(expr, sympy.Pow):
        base_s = term_sign(expr.base)
        if isinstance(expr.exp, sympy.Integer):
            if expr.exp.is_even:
                if base_s in (2, -2):
                    return 2
                if expr.exp > 0 and expr.base.is_real is True:
                    return 1
            elif base_s is not None:
                return base_s
        if base_s == 2 and expr.exp.is_real is True:
            return 2
        return None
    if isinstance(expr, sympy.Mul):
        sign = 2
        for arg in expr.args:
            arg_s = term_sign(arg)
            if arg_s is None:
                return None
            if arg_s == 0:
                return 0
            if arg_s < 0:
                sign = -sign
                arg_s = -arg_s
            if arg_s == 1:
                sign = 1 if sign > 0 else -1
        return sign
    if isinstance(expr, sympy.Add):
        saw_pos = False
        saw_neg = False
        saw_nonneg = False
        saw_nonpos = False
        for term in expr.args:
            s = term_sign(term)
            if s is None:
                return None
            if s == 2:
                saw_pos = True
            elif s == 1:
                saw_nonneg = True
            elif s == -2:
                saw_neg = True
            elif s == -1:
                saw_nonpos = True
        if not saw_neg and not saw_nonpos:
            return 2 if saw_pos else 1 if saw_nonneg else 0
        if not saw_pos and not saw_nonneg:
            return -2 if saw_neg else -1 if saw_nonpos else 0
        return None
    if isinstance(expr, symbolic.IntegerDivision):
        if term_sign(expr.args[0]) in (0, 1, 2) and term_sign(expr.args[1]) == 2:
            return 1
        return None
    if isinstance(expr, symbolic.ipow):
        if expr.is_positive is True:
            return 2
        if expr.is_nonnegative is True:
            return 1
        return None
    return None


def leaf_proves_sign(expr: sympy.Expr, strict: bool) -> bool:
    """Whether a placeholder-free expanded ``expr`` is provably nonnegative (or positive if ``strict``)."""
    sign = term_sign(expr)
    if sign is not None:
        return sign == 2 if strict else sign >= 0
    if isinstance(expr, sympy.Add) and len(expr.free_symbols) >= 2:
        # SymPy's ``Add._eval_is_extended_{positive,nonnegative}`` only proves a multi-variable sum with a
        # nonzero constant ``c + a`` when ``a`` itself is nonnegative; if any non-constant term is not >= 0,
        # SymPy only burns time in ``_monotonic_sign``/``_eval_is_odd``/``random.shuffle`` to return ``None``.
        const, rest = expr.as_coeff_Add()
        if const.is_zero or term_sign(rest) not in (0, 1, 2):
            return False
    return (expr.is_positive if strict else expr.is_nonnegative) is True


def proves_sign(
    expr: sympy.Expr,
    divisions: dict[sympy.Symbol, Division],
    strict: bool,
    memo: dict[tuple[sympy.Expr, bool], bool] | None = None,
) -> bool:
    """
    Whether ``expr`` is provably nonnegative (positive if ``strict``). A placeholder it is linear in is replaced by
    each bound of its division in turn, the lower ones if its coefficient is nonnegative and the upper ones if it is
    nonpositive, outermost first; for an integer ``expr``, a bound above -1 suffices.
    """
    if memo is None:
        memo = {}
    key = (expr, strict)
    cached = memo.get(key)
    if cached is not None:
        return cached
    if expr.is_number:
        result = (expr.is_positive if strict else expr.is_nonnegative) is True
        memo[key] = result
        return result
    expanded = sympy.expand(expr)
    if strict and is_provably_integer(expanded):
        expanded, strict = expanded - 1, False
    expanded_key = (expanded, strict)
    cached = memo.get(expanded_key)
    if cached is not None:
        memo[key] = cached
        return cached
    expr_symbols = expanded.free_symbols
    placeholder = next((known for known in reversed(divisions) if known in expr_symbols), None)
    if placeholder is None:
        result = leaf_proves_sign(expanded, strict)
        memo[key] = memo[expanded_key] = result
        return result
    division = divisions[placeholder]
    coefficient = linear_coeff(expanded, placeholder)
    if coefficient is None:
        memo[key] = memo[expanded_key] = False
        return False
    positive = proves_sign(division.denominator, divisions, True, memo)
    nonneg_num: bool | None = None
    if division.kind.exact:
        known = True
    elif not positive:
        known = False
    elif division.kind is DivisionKind.FLOOR:
        known = True
    else:
        nonneg_num = proves_sign(division.numerator, divisions, False, memo)
        known = nonneg_num
    if proves_sign(coefficient, divisions, False, memo):
        if known:
            bounds = division.bounds(lower=True)
            # A floored quotient of a nonnegative numerator by a positive denominator is nonnegative
            if division.kind in (DivisionKind.FLOOR, DivisionKind.TRUNC):
                if nonneg_num is None:
                    nonneg_num = proves_sign(division.numerator, divisions, False, memo)
                if nonneg_num:
                    bounds = (*bounds, sympy.Integer(0))
        elif positive and division.kind is DivisionKind.CEIL:
            # ``x / y`` is a lower bound of ``int_ceil(x, y)`` for any ``x``
            bounds = (division.numerator / division.denominator,)
        else:
            memo[key] = memo[expanded_key] = False
            return False
    elif known and proves_sign(-coefficient, divisions, False, memo):
        bounds = division.bounds(lower=False)
    else:
        memo[key] = memo[expanded_key] = False
        return False
    integer = not strict and is_provably_integer(expanded)
    result = any(
        proves_sign(expanded.xreplace({placeholder: bound}) + 1, divisions, True, memo)
        if integer
        else proves_sign(expanded.xreplace({placeholder: bound}), divisions, strict, memo)
        for bound in bounds
    )
    memo[key] = memo[expanded_key] = result
    return result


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
        except InconsistentPremisesError:
            continue  # The argument is never the extremum
        chosen = cast(sympy.Expr, expr.xreplace({extremum: arg}))
        query = Relation(kind, sympy.Integer(0), chosen)
        answer = ask(query, case_facts)
        if answer is Truth.UNKNOWN and not chosen.has(sympy.Min, sympy.Max):
            # What holds without the case's relation holds with it, and solved with it, the elimination may no longer
            # reach the proof (a second name for ``N`` beside ``N - 256 * i`` under ``i <= int_floor(N + 255, 256) - 1``).
            # Only for the last extremum: asked at each, every further one would double the questions
            answer = ask(query, facts)
        truths.add(answer)
        # An unknown case, or two cases that disagree, decide the answer: the remaining cases cannot change it
        if Truth.UNKNOWN in truths or len(truths) > 1:
            return Truth.UNKNOWN
    return truths.pop() if len(truths) == 1 else Truth.UNKNOWN


def generalized_divisions(expr: sympy.Expr) -> sympy.Expr:
    """``expr`` with every division (and rounding) atom replaced by a fresh symbol, the same atom by the same one."""
    division_types = (
        symbolic.int_floor,
        symbolic.py_floor,
        symbolic.int_ceil,
        sympy.Mod,
        sympy.floor,
        sympy.ceiling,
        symbolic.int_sqrt,
    )
    atoms = sorted(expr.atoms(*division_types), key=str)
    if not atoms:
        return expr
    # Plain symbols: the proof treats a Dummy as one of its own slacks. The names cannot be program symbols.
    taken = {str(free) for free in expr.free_symbols}
    names = (f"__dace_division{index}" for index in range(len(atoms) + len(taken)))
    fresh = [name for name in names if name not in taken][: len(atoms)]
    return cast(sympy.Expr, expr.xreplace({atom: sympy.Symbol(name) for atom, name in zip(atoms, fresh)}))


def divides(query: Relation, facts: Facts) -> Truth:
    """Whether ``lhs`` divides ``rhs``: true when their quotient is an integer under the facts."""
    divisor, multiple = (rewritten(side, facts.integers, facts.substitution) for side in (query.lhs, query.rhs))
    if divisor.is_zero:
        return ask(Relation(RelationKind.EQ, query.rhs, sympy.Integer(0)), facts)
    if cast(sympy.Expr, sympy.cancel(multiple / divisor)).is_integer:
        return Truth.TRUE
    return Truth.FALSE if divisor.is_number and multiple.is_number else Truth.UNKNOWN


def _main_expr(expr: sympy.Expr) -> sympy.Expr:
    """The exact form of a ``SymExpr``. ``sympy.sympify`` rejects the pair."""
    return expr.expr if isinstance(expr, symbolic.SymExpr) else expr


#: Functions whose value is SMALL when every argument is SMALL or a literal
SMALL_PRESERVING = (sympy.Min, sympy.Max, sympy.Abs, sympy.floor, sympy.ceiling)


def scale_of(expr: sympy.Expr, small: AbstractSet[str]) -> Scale | None:
    """The scale of ``expr``, the symbols ``small`` names being ``SMALL`` and the others ``DEFAULT``, in the restricted
    algebra: ``SMALL`` for a sum of literals and literal multiples of ``SMALL`` terms (a ``SMALL`` symbol, or a
    ``Min``, ``Max``, ``Abs`` or rounding of ``SMALL`` terms and literals), with at least one symbol. ``DEFAULT`` for
    such a sum plus positive literal multiples of ``DEFAULT`` symbols, at least one. None otherwise: literals only, a
    product of symbols, a negative multiple of a ``DEFAULT`` symbol, any other function."""
    expr = sympy.expand(sympy.sympify(_main_expr(expr)))
    if expr.is_number:
        return None
    scale = Scale.SMALL
    for term in sympy.Add.make_args(expr):
        if term.is_number:
            continue
        coefficient, rest = term.as_coeff_Mul()
        if small_term(rest, small):
            continue
        if not (isinstance(rest, sympy.Symbol) and coefficient.is_positive):
            return None
        scale = Scale.DEFAULT
    return scale


def small_term(term: sympy.Expr, small: AbstractSet[str]) -> bool:
    if isinstance(term, sympy.Symbol):
        return term.name in small
    if not isinstance(term, (*SMALL_PRESERVING, symbolic.int_floor, symbolic.int_ceil)):
        return False
    return all(arg.is_number or scale_of(arg, small) is Scale.SMALL for arg in term.args)


def is_small(expr: sympy.Expr, facts: Facts) -> bool:
    """Whether ``expr`` is ``SMALL`` (:func:`scale_of`); an expression of literals only has no scale."""
    return scale_of(expr, facts.small) is Scale.SMALL


#: A literal extent below this is as small as a ``SMALL`` symbol for a schedule: too few iterations to share out.
SMALL_CONSTANT_EXTENT = 64


def is_small_extent(expr: sympy.Expr, facts: Facts) -> bool:
    """Whether a scheduled extent is too small to share out: ``SMALL`` (:func:`is_small`), or a literal below
    :data:`SMALL_CONSTANT_EXTENT`. For schedules only: the canonical form stays parallel over literals."""
    expr = sympy.sympify(_main_expr(expr))
    if expr.is_number:
        return bool(expr < SMALL_CONSTANT_EXTENT)
    return is_small(expr, facts)


def much_less(lhs: sympy.Expr, rhs: sympy.Expr, facts: Facts) -> bool:
    """Whether ``lhs << rhs`` follows from the scales (:func:`scale_of`): ``lhs`` is ``SMALL``, ``rhs`` is ``DEFAULT``,
    and the facts record into runtime assumptions that can read both sides."""
    if facts.assumed is None:
        return False
    names = {str(free) for side in (lhs, rhs) for free in sympy.sympify(_main_expr(side)).free_symbols}
    return (
        names <= facts.parameters
        and scale_of(lhs, facts.small) is Scale.SMALL
        and scale_of(rhs, facts.small) is Scale.DEFAULT
    )


def ask(query: Relation, facts: Facts) -> Truth:
    """Whether the query holds under the facts. An order proven only from scales (``lhs << rhs``) is TRUE, and is
    recorded in ``facts.assumed``, so that the program checks it before it runs."""
    if query.kind is RelationKind.MUCH_LT:
        if prove(Relation(RelationKind.LE, query.rhs, query.lhs), facts) is Truth.TRUE:
            return Truth.FALSE
        # A declared ``a << b`` with ``lhs <= a`` and ``b <= rhs``
        if any(
            kind is RelationKind.MUCH_LT
            and prove(Relation(RelationKind.LE, query.lhs, lhs), facts) is Truth.TRUE
            and prove(Relation(RelationKind.LE, rhs, query.rhs), facts) is Truth.TRUE
            for kind, lhs, rhs in facts.known()
        ):
            return Truth.TRUE
    else:
        answer = prove(query, facts)
        if answer is not Truth.UNKNOWN or query.kind not in (RelationKind.LT, RelationKind.LE):
            return answer
    if (truth := assume(Relation(RelationKind.LT, query.lhs, query.rhs), facts)) is Truth.TRUE:
        return truth
    if assume(Relation(RelationKind.LT, query.rhs, query.lhs), facts) is Truth.TRUE:
        return Truth.FALSE
    return Truth.UNKNOWN


def assume(order: Relation, facts: Facts) -> Truth:
    """TRUE, recording ``order`` (``lhs < rhs``), when the scales make ``lhs << rhs``; UNKNOWN otherwise."""
    if not much_less(order.lhs, order.rhs, facts):
        return Truth.UNKNOWN
    assert facts.assumed is not None  # checked by much_less
    facts.assumed.add(order)
    return Truth.TRUE


def prove(query: Relation, facts: Facts) -> Truth:
    """Whether the query follows from the relations alone."""
    if query.kind is RelationKind.DIVIDES:
        return divides(query, facts)
    # A fact is provable as given: the elimination may have solved its symbols away into other relations (``0 < R``
    # beside ``i <= N + 2 * R - 1``) and no longer bound them
    if query in facts.relations:
        return Truth.TRUE
    expr = cast(sympy.Expr, sympy.sympify(query.rhs - query.lhs))
    if expr.is_number and query.kind is not RelationKind.MUCH_LT:
        answer = {
            RelationKind.EQ: expr.is_zero,
            RelationKind.NE: expr.is_nonzero,
            RelationKind.LT: expr.is_positive,
            RelationKind.LE: expr.is_nonnegative,
        }[query.kind]
        return Truth.UNKNOWN if answer is None else Truth.TRUE if answer else Truth.FALSE
    facts = facts.about({str(free) for free in expr.free_symbols})
    extrema = sorted(expr.atoms(sympy.Min, sympy.Max), key=str)
    if extrema:
        answer = by_cases(expr, query.kind, extrema[0], facts)
        if answer is Truth.UNKNOWN:
            # A case relation over a division (``int_floor(N, 2) <= N - 1``) is not one the solver uses. What holds
            # for every integer in place of each division holds for the division too, so ask that instead.
            # The generalized query is asked whole: an extremum that occurred only inside a division is gone with
            # it (``int_floor(Min(N, i + 13) - i - 1, 7)``), so there may be no extremum left to split on.
            generalized = generalized_divisions(expr)
            if generalized is not expr:
                answer = prove(Relation(query.kind, sympy.Integer(0), generalized), facts)
        return answer
    return prove_extremum_free(query.kind, expr, facts.relations, facts.integers)


@functools.lru_cache(maxsize=1 << 13)
def prove_extremum_free(
    kind: RelationKind, expr: sympy.Expr, relations: tuple[Relation, ...], integers: frozenset[str]
) -> Truth:
    """Prove an extremum-free ``0 <kind> expr`` from ``relations`` and ``integers`` alone (pure and cached)."""
    substitution, unused_slacks, residuals, nonzero = solve(relations, integers)
    divisions: dict[sympy.Symbol, Division] = {}
    difference = lowered(expr, integers, substitution, divisions)
    difference = with_integers(difference, integers | {placeholder.name for placeholder in divisions})
    # The substitution may bring in divisions of its own
    difference = lowered(sympy.expand(difference.xreplace(substitution)), integers, {}, divisions)
    if kind in (RelationKind.EQ, RelationKind.NE):
        equal = difference.is_zero
        if equal is None and (difference in nonzero or -difference in nonzero):
            equal = False
        if equal is None:
            if (
                prove_extremum_free(RelationKind.LT, expr, relations, integers) is Truth.TRUE
                or prove_extremum_free(RelationKind.LT, -expr, relations, integers) is Truth.TRUE
            ):
                equal = False
            elif (
                prove_extremum_free(RelationKind.LE, expr, relations, integers) is Truth.TRUE
                and prove_extremum_free(RelationKind.LE, -expr, relations, integers) is Truth.TRUE
            ):
                equal = True
        answer = None if equal is None else equal is (kind is RelationKind.EQ)
    else:
        strict = kind is RelationKind.LT
        active_symbols = set(difference.free_symbols)
        for div in divisions.values():
            active_symbols.update(div.numerator.free_symbols)
            active_symbols.update(div.denominator.free_symbols)
        relevant_residuals = tuple(
            res
            for res in residuals
            if not res.free_symbols.isdisjoint(active_symbols) and term_sign(res) not in (0, 1, 2)
        )
        memo: dict[tuple[sympy.Expr, bool], bool] = {}
        # A difference that is at least a nonnegative multiple of a residual (or nothing) has the residual's sign
        if any(
            proves_sign(difference - bound, divisions, strict, memo)
            for bound in residual_bounds(difference, relevant_residuals, active_symbols)
        ):
            return Truth.TRUE
        if any(
            proves_sign(-difference - bound, divisions, not strict, memo)
            for bound in residual_bounds(-difference, relevant_residuals, active_symbols)
        ):
            return Truth.FALSE
        return Truth.UNKNOWN
    if answer is None:
        return Truth.UNKNOWN
    return Truth.TRUE if answer else Truth.FALSE


def residual_bounds(
    difference: sympy.Expr, residuals: Iterable[sympy.Expr], active_symbols: AbstractSet[sympy.Symbol] | None = None
) -> list[sympy.Expr]:
    """Zero, and each residual (``>= 0``) scaled by 1 and by every positive factor that cancels one of its terms in
    ``difference``: the slack ``N - 1 - i`` of ``i <= N - 1`` bounds ``2 * N - 2`` only twice over, and ``2 * a[k] - 1``
    bounds ``a[k]`` half over (``0 <= a[k]`` once ``x = a[k]`` and ``0 <= 2 * x - 1``)."""
    bounds: list[sympy.Expr] = [sympy.Integer(0)]
    for residual in residuals:
        # Subtracting a residual that carries a positive term over symbols absent from ``difference`` and its divisions
        # leaves an uncancelled negative term in those symbols, so ``proves_sign`` cannot prove it nonnegative.
        if active_symbols is not None:
            unmatched_pos = False
            for term in sympy.Add.make_args(residual):
                if term_sign(term) in (1, 2) and not (term.free_symbols <= active_symbols):
                    unmatched_pos = True
                    break
            if unmatched_pos:
                continue
        terms = [term.as_coeff_Mul() for term in sympy.Add.make_args(residual)]
        factors = {difference.coeff(rest) / scale for scale, rest in terms if not rest.is_number and scale != 0}
        bounds += [factor * residual for factor in [sympy.Integer(1), *factors] if factor.is_positive]
    return list(dict.fromkeys(bounds))


def holds(query: Relation, facts: Facts) -> bool:
    """Whether the query is TRUE under the facts. The orders its proof took from the scales are recorded only then: a
    caller that acts on TRUE alone does not rely on an order that only disproved the query."""
    trial: OrderedSet[Relation] | None = None if facts.assumed is None else OrderedSet()
    if ask(query, facts.recording(trial)) is not Truth.TRUE:
        return False
    if facts.assumed is not None and trial:
        facts.assumed.update(trial)
    return True


def provably_nonnegative(expr: sympy.Expr, facts: Facts) -> bool:
    return holds(Relation(RelationKind.LE, sympy.Integer(0), expr), facts)


def provably_le(lhs: sympy.Expr, rhs: sympy.Expr, facts: Facts) -> bool:
    return holds(Relation(RelationKind.LE, lhs, rhs), facts)


def provably_integer(expr: sympy.Expr, facts: Facts) -> bool:
    """Whether ``expr`` is an integer for every value of its symbols, those the facts type as integers flagged so."""
    return with_integers(cast(sympy.Expr, sympy.sympify(expr)), facts.integers).is_integer is True


def provably_positive(expr: sympy.Expr, facts: Facts) -> bool:
    return holds(Relation(RelationKind.LT, sympy.Integer(0), cast(sympy.Expr, sympy.sympify(expr))), facts)
