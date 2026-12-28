# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The symbol repository stores the types and premises of symbols, such as ``N`` is nonnegative.

Every SDFG has one. A loop, scope entry or interstate edge may have one for the names it binds. It hides outer
declarations of the same names. A repository does not know the graph: ``dace.sdfg.symbol_scopes`` walks the graph.
"""

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import sympy
from ordered_set import OrderedSet

from dace import dtypes, symbolic
from dace.dtypes import validate_name
from dace.properties import Property
from dace.symbolic_facts import (
    Facts,
    InconsistentPremisesError,
    Predicate,
    Relation,
    RelationKind,
    connected_relations,
    predicate_relation,
    relation_names,
    relation_text,
)

UNSIGNED_TYPES = (dtypes.uint8, dtypes.uint16, dtypes.uint32, dtypes.uint64)

NO_PREDICATES: frozenset[Predicate] = frozenset()


def is_integer_type(dtype: dtypes.typeclass | None) -> bool:
    """Whether ``dtype`` is an integer type other than bool."""
    return dtype in dtypes.INTEGER_TYPES and dtype != dtypes.bool_


def is_widening(source: dtypes.typeclass | None, target: dtypes.typeclass | None) -> bool:
    """Whether both types are integers of the same signedness and ``target`` is wider."""
    return (
        is_integer_type(source)
        and is_integer_type(target)
        and (source in UNSIGNED_TYPES) == (target in UNSIGNED_TYPES)
        and target.bytes > source.bytes
    )


def is_narrower(source: dtypes.typeclass | None, target: dtypes.typeclass | None) -> bool:
    """Whether both types are integers, or both are floating-point types, and ``source`` has fewer bytes."""
    same_kind = (is_integer_type(source) and is_integer_type(target)) or {source, target} <= dtypes.FLOAT_TYPES
    return same_kind and source.bytes < target.bytes


def holds_integer(dtype: dtypes.typeclass | None, value: int) -> bool:
    """Whether the integer type ``dtype`` holds ``value``."""
    if not is_integer_type(dtype):
        return False
    limits = np.iinfo(dtype.type)
    return limits.min <= value <= limits.max


def integer_names(types: Mapping[str, dtypes.typeclass | None]) -> frozenset[str]:
    """The names with an integer type other than bool."""
    return frozenset(name for name, dtype in types.items() if is_integer_type(dtype))


def predicate_relations(predicates: Iterable[Predicate], expr: sympy.Expr) -> list[Relation]:
    """The predicates of ``expr`` as relations, in a fixed order."""
    return [predicate_relation(p, expr) for p in sorted(predicates, key=lambda predicate: predicate.name)]


@dataclass(slots=True)
class SymbolRepo:
    """The types, sign predicates and relations declared for the names of one scope.

    A method that raises changes nothing.
    """

    types: dict[str, dtypes.typeclass] = field(default_factory=dict)
    predicates: dict[str, frozenset[Predicate]] = field(default_factory=dict)
    relations: OrderedSet[Relation] = field(default_factory=lambda: OrderedSet[Relation]([]))

    def declared_relations(self) -> list[Relation]:
        """The sign predicates as relations, then the relations."""
        signs = [r for name, ps in self.predicates.items() for r in predicate_relations(ps, symbolic.symbol(name))]
        return [*signs, *self.relations]

    def facts(self) -> Facts:
        """The declared facts. Unsigned types imply nonnegative names.

        :raise TypeError: If a divisibility relation uses a name that is not an integer.
        :raise InconsistentPremisesError: If the facts contradict each other.
        """
        integers = integer_names(self.types)
        for relation in self.relations:
            if relation.kind is RelationKind.DIVIDES and not relation_names(relation) <= integers:
                raise TypeError(f"Divisibility relations require integer symbols: {relation_text(relation)}")
        unsigned = [
            predicate_relation(Predicate.NONNEGATIVE, symbolic.symbol(name))
            for name, dtype in self.types.items()
            if dtype in UNSIGNED_TYPES
        ]
        return Facts((*unsigned, *self.declared_relations()), integers)

    def connected_to(self, names: Iterable[str]) -> "SymbolRepo":
        """The declarations that ``names`` reach through shared names in relations."""
        relations, reached = connected_relations(self.relations, frozenset(names))
        return SymbolRepo(
            {name: self.types[name] for name in sorted(reached) if name in self.types},
            {name: self.predicates[name] for name in sorted(reached) if name in self.predicates},
            OrderedSet(relations),
        )

    def add(self, name: str, dtype: dtypes.typeclass, predicates: frozenset[Predicate] = NO_PREDICATES) -> None:
        """Declares a name. Declaring it again with the same type and predicates does nothing.

        :param name: The name.
        :param dtype: The type of the name.
        :param predicates: The signs of the name.
        :raise InconsistentPremisesError: If the name is declared differently, or the predicates contradict the facts.
        """
        if dtype.type is None:
            raise TypeError(f'Cannot declare symbol "{name}" with no type')
        old = (self.types.get(name), self.predicates.get(name, NO_PREDICATES))
        if name not in self.types:
            self.declare(name, dtype, predicates)
        elif old != (dtype, predicates):
            before, after = (f"{t} {sorted(p.name for p in ps)}" for t, ps in (old, (dtype, predicates)))
            raise InconsistentPremisesError(
                name, [f"declared {before}", f"re-added as {after}. Call add_symbol before a shape uses the symbol"]
            )

    def set_type(self, name: str, dtype: dtypes.typeclass) -> None:
        """Changes the type of a declared name and keeps its facts."""
        self.require_declared(name)
        self.declare(name, dtype, self.predicates.get(name, NO_PREDICATES))

    def set_predicates(self, name: str, predicates: frozenset[Predicate]) -> None:
        """Replaces the sign predicates of a declared name."""
        self.require_declared(name)
        self.declare(name, self.types[name], predicates)

    def require_declared(self, name: str) -> None:
        """Raises ``KeyError`` if ``name`` is not declared."""
        if name not in self.types:
            raise KeyError(f'Symbol "{name}" is not declared in this scope')

    def declare(self, name: str, dtype: dtypes.typeclass, predicates: frozenset[Predicate]) -> None:
        """Checks a declaration against the facts connected to it and stores it."""
        candidate = self.connected_to([name])
        candidate.types[name] = dtype
        candidate.predicates[name] = predicates
        candidate.facts()
        self.types[name] = dtype
        self.predicates.pop(name, None)
        if predicates:
            self.predicates[name] = predicates

    def add_relation(self, relation: Relation) -> None:
        """Assumes a relation. Assuming a known relation again does nothing.

        :raise TypeError: If a divisibility relation uses a name that is not an integer.
        :raise InconsistentPremisesError: If the relation contradicts the facts.
        """
        candidate = self.connected_to(relation_names(relation))
        candidate.relations.add(relation)
        candidate.facts()
        self.relations.add(relation)

    def drop_relations(self, name: str) -> None:
        """Removes the relations that use ``name``."""
        self.relations = OrderedSet(r for r in self.relations if name not in relation_names(r))

    def remove(self, name: str) -> None:
        """Removes a declared name. Keeps relations that use it."""
        self.require_declared(name)
        self.predicates.pop(name, None)
        del self.types[name]

    def replace(self, names: Mapping[str, str], replacements: Mapping[str, sympy.Basic], check: bool = False) -> None:
        """Replaces names.

        A renamed name keeps its declaration. If the new name is declared already, it keeps its type and gains the
        predicates as relations. A name replaced by an expression passes its predicates on as relations over the
        expression.

        :param names: The new name or expression of each name, as text.
        :param replacements: The same as symbolic expressions.
        :param check: Whether to reject new facts that contradict each other.
        :raise InconsistentPremisesError: If ``check`` is set and the new facts contradict each other.
        """
        new = SymbolRepo(
            {name: dtype for name, dtype in self.types.items() if name not in names},
            {name: predicates for name, predicates in self.predicates.items() if name not in names},
            OrderedSet(relation.replaced(replacements) for relation in self.relations),
        )
        for name in (name for name in names if name in self.types):
            predicates = self.predicates.get(name, NO_PREDICATES)
            target = names[name]
            if validate_name(target) and target not in new.types:
                new.types[target] = self.types[name]
                if predicates:
                    new.predicates[target] = predicates
            else:
                gained = predicates - new.predicates.get(target, NO_PREDICATES)
                new.relations.update(predicate_relations(gained, replacements[name]))
        if check:
            new.facts()
        # ``SDFG.symbols`` is a view of the types
        self.types.clear()
        self.types.update(new.types)
        self.predicates = new.predicates
        # A relation without names says nothing anymore
        self.relations = OrderedSet(relation for relation in new.relations if relation_names(relation))

    def to_json(self) -> dict[str, Any]:
        """Serializes the repository. Leaves out what is empty, except the types."""
        result: dict[str, Any] = {"types": {name: dtype.to_json() for name, dtype in sorted(self.types.items())}}
        if self.predicates:
            result["predicates"] = {name: sorted(p.name for p in ps) for name, ps in sorted(self.predicates.items())}
        if self.relations:
            result["relations"] = [
                {
                    "kind": relation.kind.name,
                    "lhs": symbolic.serialize_symbolic(relation.lhs),
                    "rhs": symbolic.serialize_symbolic(relation.rhs),
                }
                for relation in self.relations
            ]
        return result

    @classmethod
    def from_json(cls, obj: dict[str, Any], context: dict[str, Any] | None = None) -> "SymbolRepo":
        """Loads a repository."""
        return cls(
            {name: dtypes.json_to_typeclass(dtype, context) for name, dtype in obj["types"].items()},
            {name: frozenset(Predicate[p] for p in signs) for name, signs in obj.get("predicates", {}).items()},
            OrderedSet(
                Relation(
                    RelationKind[relation["kind"]],
                    symbolic.deserialize_symbolic(relation["lhs"]),
                    symbolic.deserialize_symbolic(relation["rhs"]),
                )
                for relation in obj.get("relations", [])
            ),
        )


def symbol_repo_property() -> Property:
    """The property ``symbol_repo`` of a loop, scope entry or interstate edge. None without declarations."""
    return Property(
        dtype=SymbolRepo,
        default=None,
        allow_none=True,
        category="Semantics",
        desc="The types and premises of the names this element binds. They hide outer declarations.",
        to_json=lambda repo: None if repo is None else repo.to_json(),
        from_json=lambda obj, context=None: None if obj is None else SymbolRepo.from_json(obj, context),
    )


class VisibleFacts(NamedTuple):
    """The relations, integer names and names of other types visible in a scope. Immutable, so inner scopes share it."""

    relations: tuple[Relation, ...]
    integers: frozenset[str]
    nonintegers: frozenset[str]

    def with_types(self, types: Mapping[str, dtypes.typeclass | None]) -> "VisibleFacts":
        """These facts with new types for names."""
        integers = integer_names(types)
        others = {name for name, dtype in types.items() if dtype is not None and name not in integers}
        return self._replace(
            integers=self.integers.difference(types).union(integers),
            nonintegers=self.nonintegers.difference(types).union(others),
        )

    def with_relations(self, relations: Iterable[Relation]) -> "VisibleFacts":
        """These facts with more relations."""
        return self._replace(relations=(*self.relations, *relations))

    def enter(
        self,
        types: Mapping[str, dtypes.typeclass | None],
        ranges: Collection[tuple[str, sympy.Expr, sympy.Expr, sympy.Expr]],
        repo: SymbolRepo | None,
    ) -> "VisibleFacts":
        """What is known inside an inner scope.

        :param types: The types of the names the scope binds. They hide what the names meant outside.
        :param ranges: The iterators of the scope, each with its first and last value and its step.
        :param repo: The declarations of the scope.
        """
        outer = (relation for relation in self.relations if relation_names(relation).isdisjoint(types))
        inside = self._replace(relations=tuple(outer)).with_types(types)
        for name, low, high, step in ranges:
            # A noninteger name cannot bound an integer range
            reads = {str(free) for bound in (low, high, step) for free in bound.free_symbols}
            if name in inside.integers and inside.nonintegers.isdisjoint(reads):
                if step.is_negative:
                    low, high = high, low
                iterator = symbolic.symbol(name)
                inside = inside.with_relations(
                    [Relation(RelationKind.LE, low, iterator), Relation(RelationKind.LE, iterator, high)]
                )
        return inside if repo is None else inside.with_relations(repo.facts().relations)
