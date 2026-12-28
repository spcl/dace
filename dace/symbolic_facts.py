# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Facts about symbols, such as ``N`` is nonnegative or ``A < B``, and the questions they answer.

Z3 answers the questions, see ``dace.symbolic_solver``.
"""

import enum
import functools
from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING, NamedTuple, TypeVar, cast

import networkx as nx
import sympy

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

    def replaced(self, mapping: Mapping[str, sympy.Expr]) -> "Relation":
        """This relation with names replaced on both sides, as ``symbolic.replace_symbols`` does."""
        lhs, rhs = (sympy.sympify(symbolic.replace_symbols(side, mapping)) for side in (self.lhs, self.rhs))
        return Relation(self.kind, lhs, rhs)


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
    expression."""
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


@functools.lru_cache(maxsize=1 << 16, typed=True)
def relation_order_text(kind: RelationKind, lhs: sympy.Expr, rhs: sympy.Expr) -> tuple[str, str, str]:
    return kind.name, str(lhs), str(rhs)


def relation_order(relation: Relation) -> tuple[str, str, str]:
    """The canonical sort key of a relation."""
    return relation_order_text(relation.kind, relation.lhs, relation.rhs)


@functools.lru_cache(maxsize=4096, typed=True)
def relation_names(relation: Relation) -> frozenset[str]:
    """The names both sides of a relation use."""
    return frozenset(str(free) for side in (relation.lhs, relation.rhs) for free in sympy.sympify(side).free_symbols)


class Facts:
    """Relations that hold at one point of a program, and the names known to be integers.

    Relations that contradict each other describe a point that no execution reaches.
    """

    __slots__ = ("relations", "integers", "connected")

    relations: tuple[Relation, ...]
    integers: frozenset[str]

    def __init__(self, relations: Iterable[Relation], integers: frozenset[str], *, check: bool = True) -> None:
        """Creates facts.

        :param relations: The relations.
        :param integers: The names known to be integers.
        :param check: Whether to reject relations that contradict each other.
        :raise InconsistentPremisesError: If ``check`` is set and the relations contradict each other.
        """
        self.relations = tuple(sorted(dict.fromkeys(relations), key=relation_order))
        self.integers = integers
        #: Caches ``about``
        self.connected: dict[frozenset[str], Facts] = {}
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

    def with_relations(self, relations: Iterable[Relation], *, check: bool = True) -> "Facts":
        """These facts with more relations."""
        return Facts((*self.relations, *relations), self.integers, check=check)

    def about(self, names: Iterable[str]) -> "Facts":
        """The relations connected to ``names`` through shared names. Only they decide questions about ``names``."""
        asked = frozenset(names)
        if asked not in self.connected:
            relations, reached = connected_relations(self.relations, asked)
            self.connected[asked] = Facts(relations, self.integers & reached, check=False)
        return self.connected[asked]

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
    graph = nx.Graph()
    graph.add_nodes_from(names)
    for relation in relations:
        graph.add_edges_from((relation, name) for name in relation_names(relation))
    reached = set().union(*(nx.node_connected_component(graph, name) for name in names)) if names else set()
    # A relation without names is connected to every question
    kept = [relation for relation in relations if relation in reached or not relation_names(relation)]
    return kept, frozenset(node for node in reached if isinstance(node, str))


@functools.lru_cache(maxsize=1024, typed=True)
def relation_solver(facts: Facts) -> "RelationSolver":
    """The solver that holds the relations of ``facts``."""
    from dace.symbolic_solver import RelationSolver  # Avoid import loop

    return RelationSolver(facts.relations, facts.integers)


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


def holds(query: Relation, facts: Facts) -> bool:
    """Whether the facts prove the query. At a point that no execution reaches, they only prove constant relations."""
    constant = constant_truth(query)
    if constant is not Truth.UNKNOWN:
        return constant is Truth.TRUE
    return is_proven(query, facts.about(relation_names(query)))


def ask(query: Relation, facts: Facts) -> Truth:
    """Whether the query is true or false under the facts, or unknown. At a point that no execution reaches, only
    constant relations are decided."""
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


def provably_negative(expr: sympy.Expr, facts: Facts) -> bool:
    """Whether the facts prove ``expr < 0``."""
    return holds(predicate_relation(Predicate.NEGATIVE, expr), facts)


def provably_le(lhs: sympy.Expr, rhs: sympy.Expr, facts: Facts) -> bool:
    """Whether the facts prove ``lhs <= rhs``."""
    return holds(Relation(RelationKind.LE, lhs, rhs), facts)


Result = TypeVar("Result")


def cached_proof(function: Callable[[sympy.Expr, Facts], Result]) -> Callable[[sympy.Expr, Facts], Result]:
    """Caches a function of an expression and the facts connected to it."""

    @functools.lru_cache(maxsize=2048, typed=True)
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
