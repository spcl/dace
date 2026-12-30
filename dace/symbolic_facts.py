# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Facts about symbols, such as ``N`` is nonnegative or ``A < B``, and the questions they answer.

Z3 answers the questions, see ``dace.symbolic_solver``.
"""

import dataclasses
import enum
import functools
from collections.abc import Callable, Iterable, Mapping
from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING, NamedTuple, TypeVar, cast

import sympy

from dace import graphlib as nx
from dace import symbolic

if TYPE_CHECKING:
    from dace.symbolic_solver import RelationSolver


class Predicate(enum.Enum):
    """A sign fact about one symbol."""

    POSITIVE = enum.auto()
    NONNEGATIVE = enum.auto()
    NEGATIVE = enum.auto()
    NONPOSITIVE = enum.auto()
    NONZERO = enum.auto()


class RelationKind(enum.Enum):
    LT = enum.auto()
    LE = enum.auto()
    EQ = enum.auto()
    NE = enum.auto()
    #: ``lhs`` divides ``rhs``: ``rhs`` is ``lhs`` times an integer
    DIVIDES = enum.auto()


class Relation(NamedTuple):
    """``lhs <kind> rhs`` between two symbolic expressions."""

    kind: RelationKind
    lhs: sympy.Expr
    rhs: sympy.Expr

    def replaced(self, mapping: dict[str, sympy.Expr]) -> "Relation":
        """This relation with names replaced on both sides, as ``symbolic.replace_symbols`` does."""
        lhs, rhs = (sympy.sympify(symbolic.replace_symbols(side, mapping)) for side in (self.lhs, self.rhs))
        return Relation(self.kind, lhs, rhs)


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
    """The answer to a question about facts. Compare it with ``is``, it has no truth value of its own."""

    TRUE = enum.auto()
    FALSE = enum.auto()
    UNKNOWN = enum.auto()

    def __bool__(self) -> bool:
        raise TypeError("Compare a Truth with 'is Truth.TRUE' or 'is Truth.FALSE'")


class InconsistentPremisesError(ValueError):
    """Raised when registered facts contradict each other."""

    def __init__(self, subject: str, facts: list[str]) -> None:
        super().__init__(f"Inconsistent facts about {subject}: {', '.join(facts)}")


#: How each relation kind reads
RELATION_OPERATORS = {
    RelationKind.LT: "<",
    RelationKind.LE: "<=",
    RelationKind.EQ: "==",
    RelationKind.NE: "!=",
    RelationKind.DIVIDES: "divides",
}


def relation_text(relation: Relation) -> str:
    """How a relation reads in a message."""
    return f"{relation.lhs} {RELATION_OPERATORS[relation.kind]} {relation.rhs}"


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
    expression and for a comparison of truth values (``(a == b) == c``)."""
    if not isinstance(condition, sympy.Rel) or not all(isinstance(side, sympy.Expr) for side in condition.args):
        return None
    if isinstance(condition, (sympy.StrictLessThan, sympy.StrictGreaterThan)):
        return Relation(RelationKind.LT, condition.lts, condition.gts)
    if isinstance(condition, (sympy.LessThan, sympy.GreaterThan)):
        return Relation(RelationKind.LE, condition.lts, condition.gts)
    if isinstance(condition, (sympy.Equality, sympy.Unequality)):
        kind = RelationKind.EQ if isinstance(condition, sympy.Equality) else RelationKind.NE
        return Relation(kind, cast(sympy.Expr, condition.lhs), cast(sympy.Expr, condition.rhs))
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


@functools.lru_cache(maxsize=1 << 16)
def relation_order(relation: Relation) -> tuple[str, str, str]:
    """The canonical sort key of a relation."""
    return relation.kind.name, str(relation.lhs), str(relation.rhs)


@functools.lru_cache(maxsize=4096, typed=True)
def relation_names(relation: Relation) -> frozenset[str]:
    """The names both sides of a relation use."""
    return frozenset(str(free) for side in (relation.lhs, relation.rhs) for free in sympy.sympify(side).free_symbols)


class Facts:
    """Relations that hold at one point of a program, and the names known to be integers.

    Relations that contradict each other describe a point that no execution reaches.
    """

    __slots__ = ("relations", "integers", "connected", "bounded_small")

    relations: tuple[Relation, ...]
    integers: frozenset[str]

    def __init__(self, relations: Iterable[Relation], integers: AbstractSet[str], *, check: bool = True) -> None:
        """Creates facts.

        :param relations: The relations.
        :param integers: The names known to be integers.
        :param check: Whether to reject relations that contradict each other.
        :raise InconsistentPremisesError: If ``check`` is set and the relations contradict each other.
        """
        self.relations = tuple(sorted(dict.fromkeys(relations), key=relation_order))
        self.integers = frozenset(integers)
        #: Caches ``about``
        self.connected: dict[frozenset[str], Facts] = {}
        self.bounded_small: frozenset[str] | None = None
        if check and not self.reachable:
            conflict = relation_solver(self).conflict()
            raise InconsistentPremisesError("relations", [relation_text(relation) for relation in conflict])

    @classmethod
    def none(cls) -> "Facts":
        """No facts."""
        return cls((), frozenset())

    @property
    def reachable(self) -> bool:
        """Whether an execution may reach this point: False if the relations contradict each other."""
        return not self.relations or relation_solver(self).is_consistent

    def about(self, names: Iterable[str]) -> "Facts":
        """The relations connected to ``names`` through shared names. Only they decide questions about ``names``."""
        asked = frozenset(names)
        if asked not in self.connected:
            relations, reached = connected_relations(self.relations, asked)
            self.connected[asked] = Facts(relations, self.integers & reached, check=False)
        return self.connected[asked]

    def with_relations(self, relations: Iterable[Relation]) -> "Facts":
        """These facts and more relations."""
        return Facts((*self.relations, *relations), self.integers, check=False)

    @property
    def small(self) -> frozenset[str]:
        """The names that a relation bounds by a literal of at most :data:`SMALL_CONSTANT_EXTENT`: an axis of that size
        is too short to share out."""
        if self.bounded_small is None:
            self.bounded_small = frozenset(small_bounds(self.relations))
        return self.bounded_small

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Facts) and (self.relations, self.integers) == (other.relations, other.integers)

    def __hash__(self) -> int:
        return hash((self.relations, self.integers))

    def assumptions(self, name: str) -> dict[str, bool]:
        """The SymPy assumptions the facts prove for ``name``: integrality and the strongest sign."""
        assumed = {"integer": True} if name in self.integers else {"real": True}
        for predicate in SIGNS_BY_STRENGTH:
            if holds(predicate_relation(predicate, sympy.Symbol(name)), self):
                assumed[predicate.name.lower()] = True
                break
        return assumed


#: The predicates from the strongest to the weakest
SIGNS_BY_STRENGTH = (
    Predicate.POSITIVE,
    Predicate.NEGATIVE,
    Predicate.NONNEGATIVE,
    Predicate.NONPOSITIVE,
    Predicate.NONZERO,
)


def connected_relations(relations: Iterable[Relation], names: frozenset[str]) -> tuple[list[Relation], frozenset[str]]:
    """The relations that ``names`` reach through shared names, and all names reached."""
    graph = nx.DiGraph()
    graph.add_nodes_from(names)
    for relation in relations:
        graph.add_edges_from((relation, name) for name in relation_names(relation))
    reached = set().union(*(nx.weakly_connected_component(graph, name) for name in names)) if names else set()
    # A relation without names is connected to every question
    kept = [relation for relation in relations if relation in reached or not relation_names(relation)]
    return kept, frozenset(node for node in reached if isinstance(node, str))


def relation_solver(facts: Facts) -> "RelationSolver":
    """The solver that holds the relations of ``facts``."""
    return solver_of(facts.relations, facts.integers)


@functools.lru_cache(maxsize=1024, typed=True)
def solver_of(relations: tuple[Relation, ...], integers: frozenset[str]) -> "RelationSolver":
    from dace.symbolic_solver import RelationSolver  # Avoid import loop

    return RelationSolver(relations, integers)


@functools.lru_cache(maxsize=1 << 14, typed=True)
def is_proven(query: Relation, facts: Facts) -> bool:
    return facts.reachable and relation_solver(facts).proves(query)


@functools.lru_cache(maxsize=1 << 14, typed=True)
def is_refuted(query: Relation, facts: Facts) -> bool:
    return facts.reachable and relation_solver(facts).refutes(query)


def constant_truth(query: Relation) -> Truth:
    """Whether a relation whose sides differ by a constant is true or false, or unknown for any other relation. Needs no
    facts and no solver."""
    if query.kind is RelationKind.DIVIDES:
        return Truth.UNKNOWN
    difference = sympy.sympify(query.rhs) - sympy.sympify(query.lhs)
    if not difference.is_number:
        return Truth.UNKNOWN
    if query.kind is RelationKind.LT:
        answer = difference.is_positive
    elif query.kind is RelationKind.LE:
        answer = difference.is_nonnegative
    elif query.kind is RelationKind.EQ:
        answer = difference.is_zero
    else:
        answer = difference.is_nonzero
    return Truth.UNKNOWN if answer is None else Truth.TRUE if answer else Truth.FALSE


def main_expr(expr: sympy.Expr) -> sympy.Expr:
    """The exact form of a ``SymExpr``. ``sympy.sympify`` rejects the pair."""
    return expr.expr if isinstance(expr, symbolic.SymExpr) else expr


#: An extent below this has too few iterations to share out
SMALL_CONSTANT_EXTENT = 64

#: Functions whose value is small if every argument is small or a literal
SMALL_PRESERVING = (sympy.Min, sympy.Max, sympy.Abs, sympy.floor, sympy.ceiling)


def small_bounds(relations: Iterable[Relation]) -> dict[str, Relation]:
    """By name, a relation that bounds it by a literal of at most :data:`SMALL_CONSTANT_EXTENT`."""
    return {
        relation.lhs.name: relation
        for relation in relations
        if relation.kind in (RelationKind.LT, RelationKind.LE)
        and isinstance(relation.lhs, sympy.Symbol)
        and (bound := sympy.sympify(relation.rhs)).is_number
        and bound <= SMALL_CONSTANT_EXTENT
    }


def small_bound_of(value: sympy.Expr | str | int, bounds: Mapping[str, Relation]) -> sympy.Integer | None:
    """The literal of at most :data:`SMALL_CONSTANT_EXTENT` that bounds ``value``, a sum of literals and positive multiples
    of names in ``bounds``, or None."""
    expr = sympy.expand(sympy.sympify(main_expr(symbolic.pystr_to_symbolic(value))))
    terms = [term.as_coeff_Mul() for term in sympy.Add.make_args(expr) if not term.is_number]
    if not terms or any(factor <= 0 or str(name) not in bounds for factor, name in terms):
        return None
    most = {name: bounds[name.name].rhs - (bounds[name.name].kind is RelationKind.LT) for factor, name in terms}
    bound = expr.subs(most)
    return bound if bound.is_Integer and bound <= SMALL_CONSTANT_EXTENT else None


def is_small_sum(expr: sympy.Expr, small: AbstractSet[str]) -> bool:
    """Whether ``expr`` is a sum of literals and literal multiples of small terms, at least one: a name in ``small``, or a
    ``Min``, ``Max``, ``Abs`` or rounding of small terms and literals. A product of names is not small."""
    expr = sympy.expand(sympy.sympify(main_expr(expr)))
    terms = [term.as_coeff_Mul()[1] for term in sympy.Add.make_args(expr) if not term.is_number]
    return bool(terms) and all(small_term(term, small) for term in terms)


def small_term(term: sympy.Expr, small: AbstractSet[str]) -> bool:
    if isinstance(term, sympy.Symbol):
        return term.name in small
    if not isinstance(term, (*SMALL_PRESERVING, symbolic.int_floor, symbolic.int_ceil)):
        return False
    return all(arg.is_number or is_small_sum(arg, small) for arg in term.args)


def is_small(expr: sympy.Expr, facts: Facts) -> bool:
    """Whether ``expr`` is small (:func:`is_small_sum`) over the names the facts bound; false for a literal."""
    return is_small_sum(expr, facts.small)


def is_small_extent(expr: sympy.Expr, facts: Facts) -> bool:
    """Whether a scheduled extent is too small to share out: :func:`is_small`, or a literal below
    :data:`SMALL_CONSTANT_EXTENT`. For schedules only: the canonical form stays parallel over literals."""
    expr = sympy.sympify(main_expr(expr))
    if expr.is_number:
        return bool(expr < SMALL_CONSTANT_EXTENT)
    return is_small(expr, facts)


def holds(query: Relation, facts: Facts) -> bool:
    """Whether the facts prove the query. Contradicting facts prove nothing about the names they connect to."""
    constant = constant_truth(query)
    if constant is not Truth.UNKNOWN:
        return constant is Truth.TRUE
    return is_proven(query, facts.about(relation_names(query)))


def ask(query: Relation, facts: Facts) -> Truth:
    """Whether the query is true or false under the facts, or unknown. It is unknown for names that connect
    to contradicting facts."""
    constant = constant_truth(query)
    if constant is not Truth.UNKNOWN:
        return constant
    connected = facts.about(relation_names(query))
    if is_proven(query, connected):
        return Truth.TRUE
    return Truth.FALSE if is_refuted(query, connected) else Truth.UNKNOWN


def provably_nonnegative(expr: sympy.Expr, facts: Facts) -> bool:
    """Whether the facts prove ``expr >= 0``."""
    return holds(predicate_relation(Predicate.NONNEGATIVE, expr), facts)


def provably_positive(expr: sympy.Expr, facts: Facts) -> bool:
    """Whether the facts prove ``expr > 0``."""
    return holds(predicate_relation(Predicate.POSITIVE, expr), facts)


def provably_integer(expr: sympy.Expr, facts: Facts) -> bool:
    """Whether ``expr`` is an integer, given the names known to be integers."""
    return with_integers(sympy.sympify(expr), facts.integers).is_integer is True


def provably_negative(expr: sympy.Expr, facts: Facts) -> bool:
    """Whether the facts prove ``expr < 0``."""
    return holds(predicate_relation(Predicate.NEGATIVE, expr), facts)


def provably_le(lhs: sympy.Expr, rhs: sympy.Expr, facts: Facts) -> bool:
    """Whether the facts prove ``lhs <= rhs``."""
    return holds(Relation(RelationKind.LE, lhs, rhs), facts)


Result = TypeVar("Result")


def cached_proof(function: Callable[[sympy.Expr, Facts], Result]) -> Callable[[sympy.Expr, Facts], Result]:
    """Caches a function of an expression and the facts connected to it."""

    @functools.lru_cache(maxsize=1 << 14, typed=True)
    def cached(expr: sympy.Expr, facts: Facts) -> Result:
        return function(expr, facts)

    @functools.wraps(cached)
    def normalized(expr: sympy.Expr, facts: Facts = Facts.none()) -> Result:
        return cached(expr, facts.about(str(free) for free in sympy.sympify(expr).free_symbols))

    normalized.cache_info, normalized.cache_clear = cached.cache_info, cached.cache_clear
    return normalized


def with_integers(expr: sympy.Expr, integers: frozenset[str]) -> sympy.Expr:
    """``expr`` over plain SymPy symbols: integers for the names in ``integers``, reals for all others."""
    return cast(
        sympy.Expr,
        expr.xreplace(
            {
                free: sympy.Symbol(free.name, **({"integer": True} if free.name in integers else {"real": True}))
                for free in expr.free_symbols
                if isinstance(free, sympy.Symbol) and not isinstance(free, sympy.Dummy)
            }
        ),
    )
