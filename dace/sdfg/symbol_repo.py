# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The symbol repository of an SDFG: the dtypes and facts of its parameters and of the names its scopes open."""

import enum
import numbers
import operator
from collections.abc import Collection, Iterable, Iterator, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple, Union

import sympy
from ordered_set import OrderedSet

from dace import data as dt
from dace import dtypes, symbolic
from dace.dtypes import validate_name
from dace.sdfg import nodes
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    numeric_expression,
)
from dace.sdfg.validation import InvalidSDFGError
from dace.symbolic_facts import (
    Facts,
    InconsistentPremisesError,
    Predicate,
    PremiseSource,
    Relation,
    RelationKind,
    Scale,
    predicate_relation,
    relation_names,
)

if TYPE_CHECKING:
    from dace.sdfg.sdfg import SDFG, InterstateEdge

#: What opens a scope: a loop (its iterator), a control-flow region (a branch arm holding a ``CHECKED`` premise),
#: a map or consume entry (its parameters and dynamic inputs), or an interstate edge (its assignments).
ScopeOwner = Union[LoopRegion, ControlFlowRegion, nodes.EntryNode, "InterstateEdge"]

UNSIGNED_TYPES = (dtypes.uint8, dtypes.uint16, dtypes.uint32, dtypes.uint64)


class SymbolInfo(NamedTuple):
    dtype: dtypes.typeclass
    predicates: frozenset[Predicate]


@dataclass(slots=True)
class Scope:
    """The dtypes and sign predicates declared for names a scope opens, and the relations assumed in it, of which the
    program itself implies those in ``inferred`` and the caller declared the others. Which scopes enclose which comes
    from the graph (``SymbolResolver.facts_at``), not from the repository."""

    types: dict[str, dtypes.typeclass] = field(default_factory=dict)
    predicates: dict[str, frozenset[Predicate]] = field(default_factory=dict)
    relations: OrderedSet[Relation] = field(default_factory=lambda: OrderedSet[Relation]([]))
    inferred: OrderedSet[Relation] = field(default_factory=lambda: OrderedSet[Relation]([]))

    def source(self, relation: Relation) -> PremiseSource:
        """Who establishes ``relation``, one of the scope's."""
        return PremiseSource.INFERRED if relation in self.inferred else PremiseSource.DECLARED


class OwnerKind(enum.Enum):
    LOOP = enum.auto()
    ENTRY = enum.auto()
    EDGE = enum.auto()
    REGION = enum.auto()


class ScopeKey(NamedTuple):
    """Where a scope owner sits in its SDFG: the block indices down to the region (or state) holding it, and its
    position among the blocks (``LOOP``), nodes (``ENTRY``) or edges (``EDGE``) there."""

    kind: OwnerKind
    graph: tuple[int, ...]
    position: int

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind.name, "graph": list(self.graph), "position": self.position}

    @classmethod
    def from_json(cls, obj: dict[str, Any]) -> "ScopeKey":
        return cls(OwnerKind[obj["kind"]], tuple(obj["graph"]), obj["position"])


def scope_owners(graph: AbstractControlFlowRegion, path: tuple[int, ...] = ()) -> Iterator[tuple[ScopeKey, ScopeOwner]]:
    """Every loop, scope entry and interstate edge of an SDFG (not of its nested SDFGs), with its key."""
    for index, edge in enumerate(graph.edges()):
        yield ScopeKey(OwnerKind.EDGE, path, index), edge.data
    for index, block in enumerate(graph.nodes()):
        if isinstance(block, LoopRegion):
            yield ScopeKey(OwnerKind.LOOP, path, index), block
        elif isinstance(block, ControlFlowRegion):
            yield ScopeKey(OwnerKind.REGION, path, index), block
        if isinstance(block, SDFGState):
            for position, node in enumerate(block.nodes()):
                if isinstance(node, nodes.EntryNode):
                    yield ScopeKey(OwnerKind.ENTRY, (*path, index), position), node
        elif isinstance(block, AbstractControlFlowRegion):
            yield from scope_owners(block, (*path, index))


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
    elif isinstance(owner, ControlFlowRegion):
        return set()
    else:
        return set(owner.assignments)
    return {*params, *(connector for connector in owner.in_connectors if not connector.startswith("IN_"))}


def scope_bound_names(sdfg: "SDFG") -> set[str]:
    """The names a scope of ``sdfg`` binds (not those of its nested SDFGs): the variables of loops that initialize
    them, map and consume parameters, and the dynamic connectors of scope entries. Such a name is never an SDFG
    symbol. A loop without an initializer iterates a variable defined outside it."""

    def binders(graph: AbstractControlFlowRegion) -> Iterator[Any]:
        for block in graph.nodes():
            if isinstance(block, SDFGState):
                yield from block.entry_nodes()
            elif isinstance(block, AbstractControlFlowRegion):
                if isinstance(block, LoopRegion) and block.init_statement is not None:
                    yield block
                yield from binders(block)

    return {name for owner in binders(sdfg) for name in bound_names(owner)}


def expression_names(exprs: Iterable[Any]) -> OrderedSet[str]:
    """The names free in ``exprs``: expressions, expression strings, bare names and nested lists or tuples of them
    (``None`` and numbers name nothing)."""
    names: OrderedSet[str] = OrderedSet([])
    for expr in exprs:
        if expr is None or isinstance(expr, numbers.Number):
            continue
        if isinstance(expr, (list, tuple)):
            names.update(expression_names(expr))
        elif isinstance(expr, str) and validate_name(expr):
            names.add(expr)
        else:
            value = symbolic.pystr_to_symbolic(expr) if isinstance(expr, str) else expr
            value = value.expr if isinstance(value, symbolic.SymExpr) else value
            names.update(str(atom) for atom in value.free_symbols if isinstance(atom, sympy.Symbol))
    return names


def declare_parent_symbols(
    nested: "SDFG",
    parent_sdfg: "SDFG",
    exprs: Iterable[Any],
    parent_state: SDFGState | None = None,
    node: nodes.Node | None = None,
) -> None:
    """Declare in ``nested`` (an expansion's SDFG) the names free in ``exprs`` and in ``node``'s properties, before any
    descriptor reads them, so none falls back to the default type. A parent symbol keeps its dtype, predicates, scale,
    shape declaration and constant; a parent scalar gives its dtype; a parent constant is copied; any other name a scope or interstate
    edge binds takes the dtype it has at ``node`` (an enclosing map or loop variable) with no assumptions. A name none of these knows
    stays undeclared, so adding a descriptor that reads it warns. The scope walk runs once, only when needed.
    """
    names = expression_names(exprs)
    if node is not None:
        names.update(sorted(str(name) for name in node.free_symbols))
    defined: dict[str, dtypes.typeclass] | None = None
    repo = parent_sdfg.symbol_repo
    for name in sorted(names):
        if name in nested.symbols or name in nested.arrays:
            continue
        if name in parent_sdfg.symbols:
            scale = symbolic.Scale.SMALL if name in repo.small else symbolic.Scale.DEFAULT
            nested.add_symbol(
                name, parent_sdfg.symbols[name], predicates=repo.params.predicates.get(name, frozenset()), scale=scale
            )
            if name in repo.shape_declared:
                nested.symbol_repo.shape_declared.add(name)
        elif isinstance(parent_sdfg.arrays.get(name), dt.Scalar):
            nested.add_symbol(name, parent_sdfg.arrays[name].dtype)
        elif name not in parent_sdfg.constants_prop and parent_state is not None and node is not None:
            if defined is None:
                bound = scope_bound_names(parent_sdfg) | interstate_bound_names(parent_sdfg)
                defined = {k: v for k, v in parent_state.symbols_defined_at(node).items() if k in bound}
            if name in defined:
                nested.add_symbol(name, defined[name])
        if name in parent_sdfg.constants_prop and name not in nested.constants_prop:
            ctype, value = parent_sdfg.constants_prop[name]
            nested.add_constant(name, value, ctype)


def interstate_bound_names(region: AbstractControlFlowRegion, own_loop: LoopRegion | None = None) -> set[str]:
    """The names the interstate edges and loop statements of ``region`` (not of its nested SDFGs) assign; an edge types
    them by inference. ``own_loop`` may run its iterator: only other names its statements assign count."""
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
    """Moves the scope declarations and premises of ``source`` whose owners are in ``target`` (not in its nested SDFGs) to
    ``target``."""
    # Most SDFGs declare nothing in a scope: ``target`` need not be walked for them
    if not source.symbol_repo.scopes and not source.premise_repo.scopes:
        return
    owners = {owner for scope, owner in scope_owners(target)}
    for owner in [owner for owner in source.symbol_repo.scopes if owner in owners]:
        target.symbol_repo.scopes[owner] = source.symbol_repo.scopes.pop(owner)
    for owner in [owner for owner in source.premise_repo.scopes if owner in owners]:
        target.premise_repo.scopes[owner] = source.premise_repo.scopes.pop(owner)


def integer_names(types: dict[str, dtypes.typeclass]) -> frozenset[str]:
    return frozenset(name for name, dtype in types.items() if dtype in dtypes.INTEGER_TYPES and dtype != dtypes.bool_)


def symbol_facts(
    types: dict[str, dtypes.typeclass], predicates: dict[str, frozenset[Predicate]], relations: Iterable[Relation]
) -> Facts:
    """The facts of a symbol table; raises ``InconsistentPremisesError`` if they contradict."""
    integers = integer_names(types)
    for relation in relations:
        if relation.kind is RelationKind.DIVIDES and not relation_names(relation) <= integers:
            raise TypeError(f"Divisibility relations require integer symbols: {relation}")
    # An unsigned type is a sign fact of its own
    unsigned = {name: frozenset({Predicate.NONNEGATIVE}) for name, dtype in types.items() if dtype in UNSIGNED_TYPES}
    signs = [
        predicate_relation(predicate, symbolic.symbol(name))
        for name, named in [*predicates.items(), *unsigned.items()]
        for predicate in named
    ]
    return Facts((*signs, *relations), integers)


def scope_facts(scope: Scope) -> Facts:
    """The facts a scope declares on its own."""
    return symbol_facts(scope.types, scope.predicates, scope.relations)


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
    if scope.inferred:
        result["inferred"] = [relation_to_json(relation) for relation in scope.inferred]
    return result


def scope_from_json(obj: dict[str, Any], context: dict[str, Any] | None) -> Scope:
    return Scope(
        {name: dtypes.json_to_typeclass(dtype, context) for name, dtype in obj["types"].items()},
        {
            name: frozenset(Predicate[predicate] for predicate in named)
            for name, named in obj.get("predicates", {}).items()
        },
        OrderedSet(relation_from_json(relation) for relation in obj.get("relations", [])),
        OrderedSet(relation_from_json(relation) for relation in obj.get("inferred", [])),
    )


def inconsistent(name: str, declared: SymbolInfo, added: SymbolInfo) -> InconsistentPremisesError:
    return InconsistentPremisesError(
        name,
        [
            f"declared {declared.dtype} {sorted(p.name for p in declared.predicates)}",
            f"re-added as {added.dtype} {sorted(p.name for p in added.predicates)}",
        ],
    )


@dataclass(slots=True)
class SymbolRepo:
    """
    The symbols of one SDFG. ``params`` declares the names passed in from outside; ``scopes`` holds what is declared
    for the names a loop, scope entry or interstate edge opens, only for owners that declare something. Which scopes
    enclose a point, and the facts holding there, come from the graph (``SymbolResolver.facts_at``).

    ``small`` names the parameters of ``Scale.SMALL``. ``runtime_assumptions`` are the relations a pass relied on
    without a proof (an order taken from the scales, a tile that divides its loop), which the compiled program checks
    on every call. ``shape_declared`` names the parameters only a data descriptor's shape declared, which a scope
    binding the name takes over.
    """

    params: Scope = field(default_factory=Scope)
    scopes: dict[ScopeOwner, Scope] = field(default_factory=dict)
    small: OrderedSet[str] = field(default_factory=lambda: OrderedSet[str]([]))
    runtime_assumptions: OrderedSet[Relation] = field(default_factory=lambda: OrderedSet[Relation]([]))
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
        """The facts of the parameters, for explicit use in proofs; orders proven from scales are recorded here."""
        own = scope_facts(self.params)
        return Facts(
            own.relations, own.integers, frozenset(self.small), frozenset(self.params.types), self.runtime_assumptions
        )

    def set_scale(self, name: str, scale: Scale) -> None:
        """Sets the scale of a declared parameter.

        :raise KeyError: If the parameter is not declared.
        """
        if name not in self.params.types:
            raise KeyError(f'Symbol "{name}" is not declared')
        if scale is Scale.SMALL:
            self.small.add(name)
        else:
            self.small.discard(name)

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
            # A declaration replaces what a shape assumed, and no later scope takes the name over
            self.shape_declared.remove(name)
            self.set_type(name, dtype)
            self.set_predicates(name, predicates)
            return
        added = SymbolInfo(dtype, predicates)
        if name in scope.types:
            declared = SymbolInfo(scope.types[name], scope.predicates.get(name, frozenset()))
            if declared != added:
                raise inconsistent(name, declared, added)
            return
        if predicates:
            # A predicate no relation names is checked alone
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

    def add_relation(
        self, relation: Relation, at: ScopeOwner | None = None, source: PremiseSource = PremiseSource.DECLARED
    ) -> None:
        """Assumes a relation in the scope of ``at``, which its caller declared or the program implies (``source``
        ``INFERRED``). Assuming a known relation again does nothing, but declaring an inferred one makes it declared.

        :raise KeyError: If a relation of the parameters names an undeclared parameter.
        """
        if at is None and (undeclared := sorted(relation_names(relation) - self.params.types.keys())):
            raise KeyError(f'Symbol "{undeclared[0]}" is not declared')
        if not isinstance(at, (LoopRegion, nodes.EntryNode, type(None))):
            raise NotImplementedError("Facts declared for the names an interstate edge assigns are not supported")
        if source not in (PremiseSource.DECLARED, PremiseSource.INFERRED):
            raise ValueError(f"{relation_text(relation)}: a relation is declared or inferred")
        scope = self.scope(at)
        if relation in scope.relations:
            if source is PremiseSource.DECLARED:
                scope.inferred.discard(relation)
            return
        scope_facts(Scope(scope.types, scope.predicates, OrderedSet([*scope.relations, relation])))
        scope.relations.add(relation)
        if source is PremiseSource.INFERRED:
            scope.inferred.add(relation)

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
            self.small.discard(name)
            self.shape_declared.discard(name)

    def replace(
        self, names: dict[str, str], replacements: Mapping[str, symbolic.SymbolicType], reserved: Collection[str]
    ) -> None:
        """Renames declared names (``names``) in every scope, as ``SDFG.replace_dict`` does in the whole graph, and
        rewrites the relations. A name replaced by an expression becomes relations over it; the free symbols of a
        parameter's expression that are not declared yet, nor ``reserved`` (data and scope-bound names), are declared
        with its dtype."""
        self.runtime_assumptions = OrderedSet(relation.replaced(replacements) for relation in self.runtime_assumptions)
        # A parameter replaced by an expression loses its scale; one merged into a declared parameter is that one
        staying = self.params.types.keys() - names.keys()
        self.small = OrderedSet(
            names.get(name, name)
            for name in self.small
            if name not in names or (validate_name(names[name]) and names[name] not in staying)
        )
        self.shape_declared = OrderedSet(
            names.get(name, name) for name in self.shape_declared if name not in names or validate_name(names[name])
        )
        renames = {name: new_name for name, new_name in names.items() if validate_name(new_name)}
        for owner, scope in [(None, self.params), *self.scopes.items()]:
            # A relation that becomes a declared one is declared
            declared = {relation.replaced(replacements) for relation in scope.relations - scope.inferred}
            scope.inferred = OrderedSet(relation.replaced(replacements) for relation in scope.inferred) - declared
            scope.relations = OrderedSet(relation.replaced(replacements) for relation in scope.relations)
            # All names leave before any arrives, so that a swap (``a -> b``, ``b -> a``) keeps both declarations
            leaving = {
                name: (scope.types.pop(name), scope.predicates.pop(name, frozenset()))
                for name in names
                if name in scope.types
            }
            for name, (dtype, predicates) in leaving.items():
                new_name = names[name]
                if validate_name(new_name):
                    # A name merged into a declared one is that one: its declaration stays, and the merged name's
                    # facts, which may not hold for it, are dropped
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
        """Raises ``InvalidSDFGError`` if a declaring owner is not in ``sdfg`` or does not bind the names it declares,
        or if the parameters' facts contradict. The facts at each point are checked where they are derived."""
        owned = list(scope_owners(sdfg))
        owners = {owner for _, owner in owned}
        bound = {name for _, owner in owned for name in bound_names(owner)}
        for owner, scope in [(None, self.params), *self.scopes.items()]:
            if owner is not None and owner not in owners:
                continue  # A transformation removed the owner, and its names with it; serialization drops the scope
            if owner is not None and not scope.types.keys() <= bound_names(owner):
                raise InvalidSDFGError(
                    f"{owner} does not bind the symbols {sorted(scope.types)} its scope declares", sdfg, None
                )
            named = {*scope.predicates, *(name for relation in scope.relations for name in relation_names(relation))}
            visible = self.params.types.keys() | (bound if owner is not None else set())
            if not named <= visible:
                raise InvalidSDFGError(f"Symbol facts name undeclared symbols {sorted(named - visible)}", sdfg, None)
        if not set(self.small) <= self.params.types.keys():
            raise InvalidSDFGError(
                f"SMALL symbols {sorted(set(self.small) - self.params.types.keys())} are not declared", sdfg, None
            )
        try:
            self.facts()
        except InconsistentPremisesError as error:
            raise InvalidSDFGError(str(error), sdfg, None) from error

    def to_json(self, sdfg: "SDFG") -> dict[str, Any]:
        """Serializes the repository with its scopes keyed by the position of their owners in ``sdfg``. A scope whose
        owner is no longer in ``sdfg`` is left out; validation reports it."""
        result: dict[str, Any] = {"params": scope_to_json(self.params)}
        if self.small:
            result["small"] = list(self.small)
        if self.runtime_assumptions:
            result["runtime_assumptions"] = [relation_to_json(relation) for relation in self.runtime_assumptions]
        if self.shape_declared:
            result["shape_declared"] = list(self.shape_declared)
        keys = {owner: key for key, owner in scope_owners(sdfg)} if self.scopes else {}
        live = [(keys[owner], scope) for owner, scope in self.scopes.items() if owner in keys]
        if live:
            result["scopes"] = [{"owner": key.to_json(), **scope_to_json(scope)} for key, scope in live]
        return result

    @classmethod
    def from_json(cls, obj: dict[str, Any], sdfg: "SDFG", context: dict[str, Any] | None = None) -> "SymbolRepo":
        """Loads a repository whose scopes are keyed by the position of their owners in ``sdfg``."""
        if "data" in obj or any("data" in scope for scope in obj.get("scopes", [])):
            # Premises about data live in ``premise_repo``: loading them here would drop them unseen
            raise ValueError(
                f'SDFG "{sdfg.name}" was saved by an older dace-extended (before 1.2.0) with premises about data, which '
                "this version cannot read. Build it again from its source program."
            )
        owners = dict(scope_owners(sdfg)) if obj.get("scopes") else {}

        def owner_at(key: dict[str, Any]) -> ScopeOwner:
            scope_key = ScopeKey.from_json(key)
            if scope_key not in owners:
                raise KeyError(f'No scope owner at {scope_key} in SDFG "{sdfg.name}"')
            return owners[scope_key]

        return cls(
            scope_from_json(obj["params"], context),
            {owner_at(scope["owner"]): scope_from_json(scope, context) for scope in obj.get("scopes", [])},
            OrderedSet(obj.get("small", [])),
            OrderedSet(relation_from_json(relation) for relation in obj.get("runtime_assumptions", [])),
            OrderedSet(obj.get("shape_declared", [])),
        )


def mapped_scales(node: nodes.NestedSDFG, small: AbstractSet[str], parameters: AbstractSet[str]) -> dict[str, Scale]:
    """The scale (:func:`~dace.symbolic_facts.scale_of`) of each symbol ``node`` maps to a value over ``parameters``
    only, ``small`` naming the ``SMALL`` ones. A symbol mapped to anything else has no scale."""
    scales = {}
    for name, value in node.symbol_mapping.items():
        expression = numeric_expression(value)
        if expression is None or not {str(free) for free in expression.free_symbols} <= parameters:
            continue
        # An undefined value (``?``) has no scale, and SymPy does not finish expanding it
        if expression.atoms(symbolic.UndefinedSymbol):
            continue
        scale = symbolic.scale_of(expression, small)
        if scale is not None:
            scales[name] = scale
    return scales


def readable_on_entry(sdfg: "SDFG", names: AbstractSet[str]) -> bool:
    """Whether a check at the program's entry sees the values ``names`` have everywhere in ``sdfg``: parameters nothing
    in it rebinds, which a nested SDFG maps to values over such parameters outside. Only a relation over such names
    may join ``SymbolRepo.runtime_assumptions``."""
    if not names <= sdfg.symbol_repo.params.types.keys() or names & (
        scope_bound_names(sdfg) | interstate_bound_names(sdfg)
    ):
        return False
    node = sdfg.parent_nsdfg_node
    if node is None:
        return True
    values = [numeric_expression(node.symbol_mapping[name]) for name in names if name in node.symbol_mapping]
    if len(values) != len(names) or None in values:
        return False
    return readable_on_entry(sdfg.parent_sdfg, {str(free) for value in values for free in value.free_symbols})


def reached_on_every_call(state: SDFGState, sdfg: "SDFG") -> bool:
    """Whether ``state`` is reached on every call: no enclosing ConditionalBlock or maybe-zero-trip LoopRegion."""
    from dace.transformation.passes.analysis import loop_analysis  # Avoid import loop

    region: AbstractControlFlowRegion | SDFG | None = state.parent_graph
    while region is not None and region is not sdfg:
        if isinstance(region, ConditionalBlock):
            return False
        if isinstance(region, LoopRegion) and not loop_analysis.loop_provably_at_least_one_iteration(region):
            return False
        region = region.parent_graph
    return True


def declared_assumptions(sdfg: "SDFG") -> list[Relation]:
    """The signs and relations known of the symbols ``sdfg`` takes, declared by the caller or implied by an access that
    always runs, and those of its unconditionally reachable nested SDFGs, translated through each nesting node's symbol
    mapping. The program checks them on every call, alongside its runtime assumptions. One naming a symbol bound inside
    (a loop iterator) has no value at the call."""
    # What the generated code passes (the used symbols), less what a scope binds inside (iterators)
    free = {str(name) for name in sdfg.free_symbols}
    taken = {name for name in sdfg.used_symbols(all_symbols=False) if name in free and not name.startswith("__dace")}
    params = sdfg.symbol_repo.params
    declared = OrderedSet(
        predicate_relation(predicate, symbolic.symbol(name))
        for name, named in params.predicates.items()
        if name in taken
        for predicate in sorted(named, key=lambda predicate: predicate.name)
    )
    # Constants are substituted first: a fact naming one still binds the symbols the program takes
    constants = {name: value for name, value in sdfg.constants.items() if name not in sdfg.arrays}
    substituted = (relation.replaced(constants) for relation in params.relations)
    declared.update(relation for relation in substituted if relation_names(relation) <= taken)
    for state, node in nested_sdfg_entries(sdfg):
        if not reached_on_every_call(state, sdfg):
            continue
        mapped = {name: symbolic.pystr_to_symbolic(value) for name, value in node.symbol_mapping.items()}
        declared.update(
            relation
            for relation in (relation.replaced(mapped) for relation in declared_assumptions(node.sdfg))
            if relation_names(relation) <= taken
        )
    return list(declared)


def runtime_assumptions(sdfg: "SDFG") -> list[Relation]:
    """The runtime assumptions stated of ``sdfg`` and of every nested SDFG, over the declared parameters of ``sdfg``.
    A nested one is checked even where the call may skip the nest: a proof there relied on it, and it follows from the
    declared scales of the parameters its symbols are mapped to (``mapped_scales``)."""
    declared_params = sdfg.symbol_repo.params.types.keys()
    assumptions = OrderedSet(sdfg.symbol_repo.runtime_assumptions)
    for node in nested_sdfg_nodes(sdfg):
        mapped = {name: symbolic.pystr_to_symbolic(value) for name, value in node.symbol_mapping.items()}
        for relation in (relation.replaced(mapped) for relation in runtime_assumptions(node.sdfg)):
            undeclared = relation_names(relation) - declared_params
            if undeclared:
                raise InvalidSDFGError(
                    f'Runtime assumption {relation_text(relation)} of nested SDFG "{node.sdfg.name}" names '
                    f"undeclared symbols {sorted(undeclared)}",
                    sdfg,
                    None,
                )
            assumptions.add(relation)
    return list(assumptions)


def nested_sdfg_entries(sdfg: "SDFG") -> list[tuple[SDFGState, nodes.NestedSDFG]]:
    return [(state, node) for state in sdfg.states() for node in state.nodes() if isinstance(node, nodes.NestedSDFG)]


def nested_sdfg_nodes(sdfg: "SDFG") -> list[nodes.NestedSDFG]:
    return [node for _, node in nested_sdfg_entries(sdfg)]


def program_assumptions(sdfg: "SDFG") -> list[Relation]:
    """The assumptions ``sdfg`` checks on entry, in a fixed order: the declared ones (:func:`declared_assumptions`)
    first, then the stated runtime ones, constants substituted."""
    assumptions = OrderedSet(declared_assumptions(sdfg))
    assumptions.update(runtime_assumptions(sdfg))
    constants = {name: value for name, value in sdfg.constants.items() if name not in sdfg.arrays}
    return [relation.replaced(constants) for relation in assumptions]


def assumption_check(
    name: str, params: str, assumptions: list[Relation], readable: Mapping[str, dtypes.typeclass]
) -> str:
    """C++ of ``__dace_check_assumptions_<name>``, which returns the 1-based index of the first assumption that does not
    hold for the symbol values it is given (the parameters of ``__dace_init_<name>``), or 0. Compares integers as
    ``int64_t``, as C++ would convert a negative ``int`` compared with an ``unsigned`` one, so a ``uint64`` value of
    2^63 or more reads as negative.

    :param readable: The symbols the program takes, with their types.
    :raise ValueError: If an assumption names a symbol the program does not take.
    """
    wide = {
        symbol: symbolic.symbol(f"__dace_wide_{symbol}")
        for symbol in sorted({symbol for relation in assumptions for symbol in relation_names(relation)})
        if readable.get(symbol) in dtypes.INTEGER_TYPES
    }
    lines = [f"    const int64_t {copy} = {symbol};" for symbol, copy in wide.items()]
    for index, relation in enumerate(assumptions, start=1):
        unreadable = relation_names(relation) - readable.keys()
        if unreadable:
            raise ValueError(
                f"Runtime assumption {relation_text(relation)} names {sorted(unreadable)}, which {name} does not take"
            )
        # C++ truncates ``A / 2``, so both sides are compared times their common denominator
        sides = (sympy.together(relation.lhs), sympy.together(relation.rhs))
        denominators = [sympy.fraction(side)[1] for side in sides]
        scale = sympy.ilcm(1, *(d for d in denominators if d.is_Integer))
        if scale != 1:
            relation = Relation(relation.kind, *(sympy.expand(side * scale) for side in sides))
        widened = relation.replaced(wide)
        lhs, rhs = (symbolic.symstr(side, cpp_mode=True) for side in (widened.lhs, widened.rhs))
        lines.append(f"    if (!({relation_cpp(relation.kind, lhs, rhs)})) return {index};")
    body = "\n".join(lines)
    return f"""
DACE_EXPORTED int __dace_check_assumptions_{name}({params})
{{
{body}
    return 0;
}}
"""


#: How each relation kind reads, ``MUCH_LT`` checked as the order it implies.
RELATION_OPERATORS = {
    RelationKind.LT: "<",
    RelationKind.LE: "<=",
    RelationKind.EQ: "==",
    RelationKind.NE: "!=",
    RelationKind.MUCH_LT: "<",
}


def relation_cpp(kind: RelationKind, lhs: str, rhs: str) -> str:
    if kind is RelationKind.DIVIDES:
        return f"({lhs}) == 0 ? ({rhs}) == 0 : ({rhs}) % ({lhs}) == 0"
    return f"({lhs}) {RELATION_OPERATORS[kind]} ({rhs})"


COMPARISONS = {"<": operator.lt, "<=": operator.le, "==": operator.eq, "!=": operator.ne}


def relation_holds(relation: Relation, values: Mapping[str, Any]) -> bool:
    """Whether ``relation`` holds for the symbol ``values``, as the check of :func:`relation_cpp` decides it."""
    named = {name: values[name] for name in relation_names(relation)}
    lhs, rhs = (symbolic.evaluate(side, named) for side in (relation.lhs, relation.rhs))
    if relation.kind is RelationKind.DIVIDES:
        return bool(rhs == 0 if lhs == 0 else rhs % lhs == 0)
    return bool(COMPARISONS[RELATION_OPERATORS[relation.kind]](lhs, rhs))


def broken_assumption(program: str, relation: Relation, values: Mapping[str, Any]) -> ValueError:
    """The error of a call of ``program`` whose symbol ``values`` break ``relation``."""
    named = ", ".join(f"{name}={value}" for name, value in values.items() if name in relation_names(relation))
    return ValueError(
        f'"{program}" was optimized assuming {relation_text(relation)} (a premise, a bound its accesses imply, or an '
        f"assumption of an optimization), which does not hold for {named}"
    )


def relation_text(relation: Relation) -> str:
    if relation.kind is RelationKind.DIVIDES:
        return f"{relation.lhs} divides {relation.rhs}"
    return f"{relation.lhs} {RELATION_OPERATORS[relation.kind]} {relation.rhs}"
