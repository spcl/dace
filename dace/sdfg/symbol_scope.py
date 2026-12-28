# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Symbol scopes: the declarations of one scope, and what is known inside nested scopes.

This module does not know the graph. ``dace.sdfg.scope_owners`` finds the graph elements that own scopes, and
``dace.sdfg.state.SymbolResolver`` walks them.
"""

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import sympy
from ordered_set import OrderedSet

from dace import dtypes, symbolic
from dace.dtypes import validate_name
from dace.properties import Property
from dace.symbolic_facts import (
    Facts,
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


def predicate_relations(predicates: Iterable[Predicate], expr: sympy.Expr) -> list[Relation]:
    """The predicates of ``expr`` as relations, in a fixed order."""
    return [
        predicate_relation(predicate, expr) for predicate in sorted(predicates, key=lambda predicate: predicate.name)
    ]


@dataclass(slots=True)
class SymbolScope:
    """The types, sign predicates and relations declared in one scope."""

    types: dict[str, dtypes.typeclass] = field(default_factory=dict)
    predicates: dict[str, frozenset[Predicate]] = field(default_factory=dict)
    relations: OrderedSet[Relation] = field(default_factory=lambda: OrderedSet[Relation]([]))

    def declared_relations(self) -> list[Relation]:
        """The sign predicates as relations, then the relations."""
        signs = [
            relation
            for name, predicates in self.predicates.items()
            for relation in predicate_relations(predicates, symbolic.symbol(name))
        ]
        return [*signs, *self.relations]

    def connected_to(self, names: Iterable[str]) -> "SymbolScope":
        """The declarations that ``names`` reach through shared names in relations."""
        relations, reached = connected_relations(self.relations, frozenset(names))
        return SymbolScope(
            {name: self.types[name] for name in sorted(reached) if name in self.types},
            {name: self.predicates[name] for name in sorted(reached) if name in self.predicates},
            OrderedSet(relations),
        )

    def declare(self, name: str, dtype: dtypes.typeclass, predicates: frozenset[Predicate]) -> None:
        """Sets the type and predicates of a name."""
        self.types[name] = dtype
        if predicates:
            self.predicates[name] = predicates
        else:
            self.predicates.pop(name, None)

    def assign(self, other: "SymbolScope") -> None:
        """Takes over the content of ``other``. Views of ``types`` stay valid."""
        self.types.clear()
        self.types.update(other.types)
        self.predicates = other.predicates
        self.relations = other.relations


def integer_names(types: Mapping[str, dtypes.typeclass | None]) -> frozenset[str]:
    """The names with an integer type other than bool."""
    return frozenset(name for name, dtype in types.items() if dtype in dtypes.INTEGER_TYPES and dtype != dtypes.bool_)


def require_integer_divisibility(scope: SymbolScope, integers: frozenset[str]) -> None:
    """Raises ``TypeError`` if a divisibility relation uses a name that is not an integer."""
    for relation in scope.relations:
        if relation.kind is RelationKind.DIVIDES and not relation_names(relation) <= integers:
            raise TypeError(f"Divisibility relations require integer symbols: {relation_text(relation)}")


def scope_facts(scope: SymbolScope) -> Facts:
    """The facts a scope declares. Unsigned types imply nonnegative names.

    :raise TypeError: If a divisibility relation uses a name that is not an integer.
    :raise InconsistentPremisesError: If the facts contradict each other.
    """
    integers = integer_names(scope.types)
    require_integer_divisibility(scope, integers)
    unsigned = [
        predicate_relation(Predicate.NONNEGATIVE, symbolic.symbol(name))
        for name, dtype in scope.types.items()
        if dtype in UNSIGNED_TYPES
    ]
    return Facts((*unsigned, *scope.declared_relations()), integers)


def relation_to_json(relation: Relation) -> dict[str, str]:
    """Serializes a relation."""
    return {
        "kind": relation.kind.name,
        "lhs": symbolic.serialize_symbolic(relation.lhs),
        "rhs": symbolic.serialize_symbolic(relation.rhs),
    }


def as_expr(value: Any) -> sympy.Expr:
    """Returns ``value``, or raises ``TypeError`` if it is not a symbolic expression."""
    if not isinstance(value, sympy.Expr):
        raise TypeError(f"{value} is not a symbolic expression")
    return value


def relation_from_json(obj: dict[str, str]) -> Relation:
    """Loads a relation."""
    return Relation(
        RelationKind[obj["kind"]],
        as_expr(symbolic.deserialize_symbolic(obj["lhs"])),
        as_expr(symbolic.deserialize_symbolic(obj["rhs"])),
    )


def scope_to_json(scope: SymbolScope) -> dict[str, Any]:
    """Serializes a scope. Leaves out empty predicates and relations."""
    result: dict[str, Any] = {"types": {name: dtype.to_json() for name, dtype in sorted(scope.types.items())}}
    if scope.predicates:
        result["predicates"] = {
            name: sorted(predicate.name for predicate in named) for name, named in sorted(scope.predicates.items())
        }
    if scope.relations:
        result["relations"] = [relation_to_json(relation) for relation in scope.relations]
    return result


def scope_from_json(obj: dict[str, Any], context: dict[str, Any] | None) -> SymbolScope:
    """Loads a scope."""
    return SymbolScope(
        {name: dtypes.json_to_typeclass(dtype, context) for name, dtype in obj["types"].items()},
        {
            name: frozenset(Predicate[predicate] for predicate in named)
            for name, named in obj.get("predicates", {}).items()
        },
        OrderedSet(relation_from_json(relation) for relation in obj.get("relations", [])),
    )


def replaced_scope(
    scope: SymbolScope, names: Mapping[str, str], replacements: Mapping[str, sympy.Basic]
) -> SymbolScope:
    """``scope`` after replacing names.

    A renamed name keeps its declaration. If the new name is declared already, it keeps its type and gains the predicates
    as relations. A name replaced by an expression passes its predicates on as relations over the expression.
    """
    leaving = scope.types.keys() & names.keys()
    result = SymbolScope(
        {name: dtype for name, dtype in scope.types.items() if name not in leaving},
        {name: predicates for name, predicates in scope.predicates.items() if name not in leaving},
        OrderedSet(relation.replaced(replacements) for relation in scope.relations),
    )
    for name in (name for name in names if name in leaving):
        predicates = scope.predicates.get(name, NO_PREDICATES)
        if not validate_name(names[name]):
            result.relations.update(predicate_relations(predicates, as_expr(replacements[name])))
        elif names[name] not in result.types:
            result.declare(names[name], scope.types[name], predicates)
        else:
            gained = predicates - result.predicates.get(names[name], NO_PREDICATES)
            result.relations.update(predicate_relations(gained, symbolic.symbol(names[name])))
    return result


def without_constant_relations(scope: SymbolScope) -> SymbolScope:
    """``scope`` without the relations that use no names. Expects ``scope_facts`` to have checked them."""
    return SymbolScope(scope.types, scope.predicates, OrderedSet(r for r in scope.relations if relation_names(r)))


def scoped_declarations_property() -> Property:
    """The property in which a loop, scope entry or interstate edge carries the declarations of the names it binds.
    None without declarations."""
    return Property(
        dtype=SymbolScope,
        default=None,
        allow_none=True,
        category="Semantics",
        desc="The types and facts of the names this element binds. They hide outer declarations.",
        to_json=lambda scope: None if scope is None else scope_to_json(scope),
        from_json=lambda obj, context=None: None if obj is None else scope_from_json(obj, context),
    )


class IteratorRange(NamedTuple):
    """The inclusive range of a loop iterator or map parameter."""

    name: str
    low: symbolic.SymbolicType
    high: symbolic.SymbolicType
    step: symbolic.SymbolicType

    def relations(self) -> tuple[Relation, Relation]:
        """The bounds of the name. A descending range swaps them."""
        low, high, name = sympy.sympify(self.low), sympy.sympify(self.high), symbolic.symbol(self.name)
        if sympy.sympify(self.step).is_negative:
            low, high = high, low
        return Relation(RelationKind.LE, low, name), Relation(RelationKind.LE, name, high)

    def read_names(self) -> set[str]:
        """The names the range uses."""
        return {str(free) for side in (self.low, self.high, self.step) for free in sympy.sympify(side).free_symbols}


class OpenScope(NamedTuple):
    """What a loop or scope entry brings into its scope: the types of its names, their declarations and ranges."""

    types: Mapping[str, dtypes.typeclass | None]
    declarations: SymbolScope | None
    ranges: list[IteratorRange]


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

    def without_names(self, names: Collection[str]) -> "VisibleFacts":
        """These facts without the relations that use ``names``."""
        hidden = frozenset(names)
        return self._replace(relations=tuple(r for r in self.relations if hidden.isdisjoint(relation_names(r))))

    def enter(self, scope: OpenScope) -> "VisibleFacts":
        """What is known inside an inner scope: hides what its names meant outside, then adds its ranges and facts."""
        inside = self.without_names(scope.types.keys()).with_types(scope.types)
        for iterator in scope.ranges:
            # A noninteger name cannot bound an integer range
            if iterator.name in inside.integers and inside.nonintegers.isdisjoint(iterator.read_names()):
                inside = inside.with_relations(iterator.relations())
        return (
            inside if scope.declarations is None else inside.with_relations(scope_facts(scope.declarations).relations)
        )
