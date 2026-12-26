# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The symbol repository of an SDFG: the dtypes and facts of its parameters and of the names its scopes open."""

from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Union

import sympy
from ordered_set import OrderedSet

from dace import dtypes, symbolic
from dace.dtypes import validate_name
from dace.sdfg import nodes
from dace.sdfg.state import AbstractControlFlowRegion, LoopRegion, SDFGState
from dace.sdfg.validation import InvalidSDFGError
from dace.symbolic_facts import (
    Facts,
    InconsistentPremisesError,
    Predicate,
    Relation,
    RelationKind,
    predicate_relation,
    relation_names,
)

if TYPE_CHECKING:
    from dace.sdfg.sdfg import SDFG, InterstateEdge

#: What opens a scope: a loop (its iterator), a map or consume entry (its parameters and dynamic inputs), or an
#: interstate edge (its assignments).
ScopeOwner = Union[LoopRegion, nodes.EntryNode, "InterstateEdge"]

UNSIGNED_TYPES = (dtypes.uint8, dtypes.uint16, dtypes.uint32, dtypes.uint64)


@dataclass(slots=True)
class Scope:
    """Dtypes, sign predicates and relations declared in one scope. Nesting comes from the graph."""

    types: dict[str, dtypes.typeclass] = field(default_factory=dict)
    predicates: dict[str, frozenset[Predicate]] = field(default_factory=dict)
    relations: OrderedSet[Relation] = field(default_factory=lambda: OrderedSet[Relation]([]))

    def declared_relations(self) -> list[Relation]:
        """The sign predicates as relations, then the relations."""
        signs = [
            predicate_relation(predicate, symbolic.symbol(name))
            for name, predicates in self.predicates.items()
            for predicate in sorted(predicates, key=lambda predicate: predicate.name)
        ]
        return [*signs, *self.relations]


def scope_owners(graph: AbstractControlFlowRegion) -> Iterator[ScopeOwner]:
    """Every interstate edge, loop and scope entry of an SDFG (not of its nested SDFGs), in a fixed order."""
    for edge in graph.edges():
        yield edge.data
    for block in graph.nodes():
        if isinstance(block, LoopRegion):
            yield block
        if isinstance(block, SDFGState):
            yield from (node for node in block.nodes() if isinstance(node, nodes.EntryNode))
        elif isinstance(block, AbstractControlFlowRegion):
            yield from scope_owners(block)


def bound_names(owner: ScopeOwner) -> set[str]:
    """The names a scope owner binds, which are the only ones its scope may open."""
    if isinstance(owner, LoopRegion):
        return {owner.loop_variable} if owner.loop_variable else set()
    if isinstance(owner, nodes.MapEntry):
        params = owner.map.params
    elif isinstance(owner, nodes.ConsumeEntry):
        params = [owner.consume.pe_index]
    elif isinstance(owner, nodes.EntryNode):
        raise TypeError(f"Unknown scope entry {owner}")
    else:
        return set(owner.assignments)
    return {*params, *(connector for connector in owner.in_connectors if not connector.startswith("IN_"))}


def scope_bound_names(region: AbstractControlFlowRegion) -> set[str]:
    """Names that ``region`` and the loops, maps and consume scopes in it bind, excluding nested SDFGs."""
    names: set[str] = set()
    regions = [region]
    while regions:
        inner = regions.pop()
        if isinstance(inner, LoopRegion) and inner.init_statement is not None:
            names |= bound_names(inner)
        for block in inner.nodes():
            if isinstance(block, SDFGState):
                for entry in block.scope_entries():
                    names |= bound_names(entry)
            elif isinstance(block, AbstractControlFlowRegion):
                regions.append(block)
    return names


def interstate_bound_names(region: AbstractControlFlowRegion, own_loop: LoopRegion | None = None) -> set[str]:
    """Names assigned by the interstate edges and loop statements of ``region``, excluding nested SDFGs. Excludes the
    iterator of ``own_loop``."""
    from dace.transformation.passes.analysis.loop_analysis import assigned_names  # Avoid import loop

    names: set[str] = set()
    for inner in region.all_control_flow_regions():
        for edge in inner.edges():
            names.update(edge.data.assignments)
        if isinstance(inner, LoopRegion):
            header = assigned_names(inner.init_statement) | assigned_names(inner.update_statement)
            names |= header - {inner.loop_variable} if inner is own_loop else header
    return names


def move_scopes(source: "SDFG", target: "SDFG") -> None:
    """Moves the scope declarations of ``source`` whose owners are in ``target`` (not in its nested SDFGs) to
    ``target``."""
    owners = set(scope_owners(target))
    for owner in [owner for owner in source.symbol_repo.scopes if owner in owners]:
        target.symbol_repo.scopes[owner] = source.symbol_repo.scopes.pop(owner)


def integer_names(types: Mapping[str, dtypes.typeclass | None]) -> frozenset[str]:
    return frozenset(name for name, dtype in types.items() if dtype in dtypes.INTEGER_TYPES and dtype != dtypes.bool_)


def scope_facts(scope: Scope) -> Facts:
    """The facts a scope declares on its own; raises ``InconsistentPremisesError`` if they contradict."""
    integers = integer_names(scope.types)
    for relation in scope.relations:
        if relation.kind is RelationKind.DIVIDES and not relation_names(relation) <= integers:
            raise TypeError(f"Divisibility relations require integer symbols: {relation}")
    # Unsigned types imply nonnegativity
    unsigned = [
        predicate_relation(Predicate.NONNEGATIVE, symbolic.symbol(name))
        for name, dtype in scope.types.items()
        if dtype in UNSIGNED_TYPES
    ]
    return Facts((*unsigned, *scope.declared_relations()), integers)


def relation_to_json(relation: Relation) -> dict[str, str]:
    return {
        "kind": relation.kind.name,
        "lhs": symbolic.serialize_symbolic(relation.lhs),
        "rhs": symbolic.serialize_symbolic(relation.rhs),
    }


def as_expr(value: Any) -> sympy.Expr:
    if not isinstance(value, sympy.Expr):
        raise TypeError(f"{value} is not a symbolic expression")
    return value


def relation_from_json(obj: dict[str, str]) -> Relation:
    return Relation(
        RelationKind[obj["kind"]],
        as_expr(symbolic.deserialize_symbolic(obj["lhs"])),
        as_expr(symbolic.deserialize_symbolic(obj["rhs"])),
    )


def scope_to_json(scope: Scope) -> dict[str, Any]:
    result: dict[str, Any] = {"types": {name: dtype.to_json() for name, dtype in sorted(scope.types.items())}}
    if scope.predicates:
        result["predicates"] = {
            name: sorted(predicate.name for predicate in named) for name, named in sorted(scope.predicates.items())
        }
    if scope.relations:
        result["relations"] = [relation_to_json(relation) for relation in scope.relations]
    return result


def scope_from_json(obj: dict[str, Any], context: dict[str, Any] | None) -> Scope:
    return Scope(
        {name: dtypes.json_to_typeclass(dtype, context) for name, dtype in obj["types"].items()},
        {
            name: frozenset(Predicate[predicate] for predicate in named)
            for name, named in obj.get("predicates", {}).items()
        },
        OrderedSet(relation_from_json(relation) for relation in obj.get("relations", [])),
    )


@dataclass(slots=True)
class SymbolRepo:
    """Symbol declarations of one SDFG: its parameters and the scopes of loops, scope entries and interstate edges.
    ``shape_declared`` lists parameters declared only by a descriptor shape."""

    params: Scope = field(default_factory=Scope)
    scopes: dict[ScopeOwner, Scope] = field(default_factory=dict)
    shape_declared: OrderedSet[str] = field(default_factory=lambda: OrderedSet[str]([]))

    def scope(self, at: ScopeOwner | None) -> Scope:
        """The declarations of ``at`` (``None``: the parameters), created empty on first use."""
        if at is None:
            return self.params
        return self.scopes.setdefault(at, Scope())

    def declared(self, at: ScopeOwner | None) -> Scope:
        """The declarations of ``at`` (``None``: the parameters), empty and not stored if it declares nothing."""
        if at is None:
            return self.params
        return self.scopes.get(at, Scope())

    def facts(self) -> Facts:
        """The facts explicitly declared for the parameters."""
        return scope_facts(self.params)

    def add(
        self,
        name: str,
        dtype: dtypes.typeclass,
        predicates: frozenset[Predicate] = frozenset(),
        at: ScopeOwner | None = None,
    ) -> None:
        """Declares a name in the scope of ``at``. Declaring it again with the same dtype and predicates does nothing.

        :raise ValueError: If ``at`` does not bind the name.
        :raise InconsistentPremisesError: If the name is declared there with another dtype or other predicates,
                                          or the predicates contradict the facts there.
        """
        if dtype.type is None:
            raise TypeError(f'Cannot declare symbol "{name}" with no type')
        if at is not None and name not in bound_names(at):
            raise ValueError(f'{at} does not bind "{name}"')
        if predicates and not isinstance(at, (LoopRegion, nodes.EntryNode, type(None))):
            raise NotImplementedError("Facts declared for the names an interstate edge assigns are not supported")
        scope = self.scope(at)
        if at is None and name in self.shape_declared:
            self.shape_declared.remove(name)
            self.set_type(name, dtype)
            self.set_predicates(name, predicates)
            return
        if name in scope.types:
            declared = (scope.types[name], scope.predicates.get(name, frozenset()))
            if declared != (dtype, predicates):
                texts = [f"{t} {sorted(p.name for p in named)}" for t, named in (declared, (dtype, predicates))]
                raise InconsistentPremisesError(name, [f"declared {texts[0]}", f"re-added as {texts[1]}"])
            return
        if predicates:
            if any(name in relation_names(relation) for relation in scope.relations):
                scope_facts(
                    Scope({**scope.types, name: dtype}, {**scope.predicates, name: predicates}, scope.relations)
                )
            else:
                scope_facts(Scope({name: dtype}, {name: predicates}))
            scope.predicates[name] = predicates
        scope.types[name] = dtype

    def set_type(self, name: str, dtype: dtypes.typeclass, at: ScopeOwner | None = None) -> None:
        """Changes the dtype of a declared name, keeping its facts."""
        scope = self.declared(at)
        if name not in scope.types:
            raise KeyError(f'Symbol "{name}" is not declared in this scope')
        scope_facts(Scope({**scope.types, name: dtype}, scope.predicates, scope.relations))
        scope.types[name] = dtype

    def set_predicates(self, name: str, predicates: frozenset[Predicate], at: ScopeOwner | None = None) -> None:
        """Replaces the sign predicates of a declared name."""
        scope = self.declared(at)
        if name not in scope.types:
            raise KeyError(f'Symbol "{name}" is not declared in this scope')
        candidate = {**scope.predicates, name: predicates}
        if not predicates:
            del candidate[name]
        if predicates and not any(name in relation_names(relation) for relation in scope.relations):
            scope_facts(Scope({name: scope.types[name]}, {name: predicates}))
        else:
            scope_facts(Scope(scope.types, candidate, scope.relations))
        scope.predicates = candidate

    def add_relation(self, relation: Relation, at: ScopeOwner | None = None) -> None:
        """Assumes a relation in the scope of ``at``; assuming a known relation again does nothing.

        :raise KeyError: If a relation of the parameters names an undeclared parameter.
        :raise TypeError: If a divisibility relation names non-integer symbols.
        """
        if at is None and (undeclared := sorted(relation_names(relation) - self.params.types.keys())):
            raise KeyError(f'Symbol "{undeclared[0]}" is not declared')
        if not isinstance(at, (LoopRegion, nodes.EntryNode, type(None))):
            raise NotImplementedError("Facts declared for the names an interstate edge assigns are not supported")
        scope = self.scope(at)
        if relation in scope.relations:
            return
        scope_facts(Scope(scope.types, scope.predicates, OrderedSet([*scope.relations, relation])))
        scope.relations.add(relation)

    def remove(self, name: str, at: ScopeOwner | None = None) -> None:
        """Removes a declared name.

        :raise ValueError: If a relation of the same scope still names it.
        """
        scope = self.declared(at)
        if name not in scope.types:
            raise KeyError(f'Symbol "{name}" is not declared in this scope')
        mentioning = [relation for relation in scope.relations if name in relation_names(relation)]
        if mentioning:
            raise ValueError(f'Cannot remove symbol "{name}": the relations {mentioning} still name it')
        scope.predicates.pop(name, None)
        del scope.types[name]
        if at is None:
            self.shape_declared.discard(name)

    def replace(
        self, names: dict[str, str], replacements: Mapping[str, symbolic.SymbolicType], reserved: Collection[str]
    ) -> None:
        """Applies ``SDFG.replace_dict`` to every scope. A renamed name keeps its declaration. A name replaced by an
        expression turns its predicates into relations over the expression; in the parameters, undeclared free names
        of the expression outside ``reserved`` get its dtype."""
        self.shape_declared = OrderedSet(
            names.get(name, name) for name in self.shape_declared if name not in names or validate_name(names[name])
        )
        for owner, scope in [(None, self.params), *self.scopes.items()]:
            scope.relations = OrderedSet(relation.replaced(replacements) for relation in scope.relations)
            # Supports swaps (``a -> b``, ``b -> a``)
            leaving = {
                name: (scope.types.pop(name), scope.predicates.pop(name, frozenset()))
                for name in names
                if name in scope.types
            }
            for name, (dtype, predicates) in leaving.items():
                new_name = names[name]
                if validate_name(new_name):
                    # Renaming into a declared name keeps that declaration
                    if new_name not in scope.types:
                        scope.types[new_name] = dtype
                        if predicates:
                            scope.predicates[new_name] = predicates
                    continue
                replacement = replacements[name]
                if not isinstance(replacement, sympy.Basic):
                    raise TypeError(f'Cannot replace symbol "{name}" by {replacement}')
                if owner is None:
                    for free in sorted(str(free) for free in replacement.free_symbols):
                        if free not in scope.types and free not in reserved:
                            scope.types[free] = dtype
                scope.relations.update(
                    [
                        predicate_relation(predicate, as_expr(replacement))
                        for predicate in sorted(predicates, key=lambda p: p.name)
                    ]
                )

    def validate(self, sdfg: "SDFG") -> None:
        """Raises ``InvalidSDFGError`` if an owner does not bind the names it declares, a fact names an undeclared
        symbol, or the parameters' facts contradict. Skips scopes of owners no longer in ``sdfg``."""
        owners = set(scope_owners(sdfg))
        bound = {name for owner in owners for name in bound_names(owner)}
        for owner, scope in [(None, self.params), *self.scopes.items()]:
            if owner is not None and owner not in owners:
                continue
            if owner is not None and not scope.types.keys() <= bound_names(owner):
                raise InvalidSDFGError(
                    f"{owner} does not bind the symbols {sorted(scope.types)} its scope declares", sdfg, None
                )
            named = {*scope.predicates, *(name for relation in scope.relations for name in relation_names(relation))}
            visible = self.params.types.keys() | (bound if owner is not None else set())
            if not named <= visible:
                raise InvalidSDFGError(f"Symbol facts name undeclared symbols {sorted(named - visible)}", sdfg, None)
        try:
            self.facts()
        except InconsistentPremisesError as error:
            raise InvalidSDFGError(str(error), sdfg, None) from error

    def to_json(self, sdfg: "SDFG") -> dict[str, Any]:
        """Serializes the repository. A scope's owner is its index in ``scope_owners``; removed owners are dropped."""
        result: dict[str, Any] = {"params": scope_to_json(self.params)}
        if self.shape_declared:
            result["shape_declared"] = list(self.shape_declared)
        if self.scopes:
            result["scopes"] = [
                {"owner": index, **scope_to_json(self.scopes[owner])}
                for index, owner in enumerate(scope_owners(sdfg))
                if owner in self.scopes
            ]
        return result

    @classmethod
    def from_json(cls, obj: dict[str, Any], sdfg: "SDFG", context: dict[str, Any] | None = None) -> "SymbolRepo":
        """Loads the repository of ``sdfg``, whose graph is already loaded."""
        scopes = obj.get("scopes", [])
        owners = list(scope_owners(sdfg)) if scopes else []
        return cls(
            scope_from_json(obj["params"], context),
            {owners[scope["owner"]]: scope_from_json(scope, context) for scope in scopes},
            OrderedSet(obj.get("shape_declared", [])),
        )


def program_premises(sdfg: "SDFG") -> list[Relation]:
    """Facts declared for the symbols the program takes."""
    free = {str(name) for name in sdfg.free_symbols}
    taken = {name for name in sdfg.used_symbols(all_symbols=False) if name in free and not name.startswith("__dace")}
    constants = {name: value for name, value in sdfg.constants.items() if name not in sdfg.arrays}
    declared = sdfg.symbol_repo.params.declared_relations()
    # Constants are checked by value
    specialized = OrderedSet(relation.replaced(constants) for relation in declared)
    return [relation for relation in specialized if relation_names(relation) <= taken]


def premise_check(name: str, params: str, premises: list[Relation], readable: Mapping[str, dtypes.typeclass]) -> str:
    """C++ of ``__dace_check_premises_<name>``, which returns the 1-based index of the first premise that does not
    hold for the symbol values it is given (the parameters of ``__dace_init_<name>``), or 0. Compares integers as
    ``int64_t``: C++ would convert a negative ``int`` compared with an ``unsigned`` one. A ``uint64`` value of 2**63 or
    more is therefore out of range.

    :param readable: The symbols the program takes, with their types.

    :raise ValueError: If a premise names a symbol the program does not take.
    """
    wide = {
        symbol: symbolic.symbol(f"__dace_wide_{symbol}")
        for symbol in sorted({symbol for relation in premises for symbol in relation_names(relation)})
        if readable.get(symbol) in dtypes.INTEGER_TYPES
    }
    lines = [f"    const int64_t {copy} = {symbol};" for symbol, copy in wide.items()]
    for index, relation in enumerate(premises, start=1):
        unreadable = relation_names(relation) - readable.keys()
        if unreadable:
            raise ValueError(
                f"Runtime premise {relation_text(relation)} names {sorted(unreadable)}, which {name} does not take"
            )
        # C++ truncates ``A / 2``, so compare without fractions
        _, scale = sympy.fraction(sympy.together(relation.rhs - relation.lhs))
        if scale.is_Integer:
            relation = Relation(relation.kind, sympy.expand(relation.lhs * scale), sympy.expand(relation.rhs * scale))
        widened = relation.replaced(wide)
        lhs, rhs = (symbolic.symstr(side, cpp_mode=True) for side in (widened.lhs, widened.rhs))
        if relation.kind is RelationKind.DIVIDES:
            holds = f"({lhs}) == 0 ? ({rhs}) == 0 : ({rhs}) % ({lhs}) == 0"
        else:
            holds = f"({lhs}) {RELATION_OPERATORS[relation.kind]} ({rhs})"
        lines.append(f"    if (!({holds})) return {index};")
    body = "\n".join(lines)
    return f"""
DACE_EXPORTED int __dace_check_premises_{name}({params})
{{
{body}
    return 0;
}}
"""


#: How each relation kind reads.
RELATION_OPERATORS = {
    RelationKind.LT: "<",
    RelationKind.LE: "<=",
    RelationKind.EQ: "==",
    RelationKind.NE: "!=",
}


def relation_text(relation: Relation) -> str:
    if relation.kind is RelationKind.DIVIDES:
        return f"{relation.lhs} divides {relation.rhs}"
    return f"{relation.lhs} {RELATION_OPERATORS[relation.kind]} {relation.rhs}"
