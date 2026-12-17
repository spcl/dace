# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The symbol repository of an SDFG: the dtypes and facts of its parameters and of the names its scopes open."""

import enum
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple, Union

import sympy
from ordered_set import OrderedSet

from dace import dtypes, symbolic
from dace.dtypes import validate_name
from dace.sdfg import nodes
from dace.sdfg.state import AbstractControlFlowRegion, ConditionalBlock, LoopRegion, SDFGState
from dace.sdfg.validation import InvalidSDFGError
from dace.symbolic_facts import (
    Facts,
    InconsistentAssumptionsError,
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


class SymbolInfo(NamedTuple):
    dtype: dtypes.typeclass
    predicates: frozenset[Predicate]


@dataclass(slots=True)
class Scope:
    """Dtypes, sign predicates and relations declared in one scope. Nesting comes from the graph."""

    types: dict[str, dtypes.typeclass] = field(default_factory=dict)
    predicates: dict[str, frozenset[Predicate]] = field(default_factory=dict)
    relations: OrderedSet[Relation] = field(default_factory=lambda: OrderedSet[Relation]([]))


class OwnerKind(enum.Enum):
    LOOP = enum.auto()
    ENTRY = enum.auto()
    EDGE = enum.auto()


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
    else:
        return set(owner.assignments)
    return {*params, *(connector for connector in owner.in_connectors if not connector.startswith("IN_"))}


def enclosing_bound_names(sdfg: "SDFG", owned: list[tuple[ScopeKey, ScopeOwner]]) -> dict[ScopeOwner, set[str]]:
    """The names bound in each owner's enclosing chain: its own names, those of the regions enclosing it, and, for a
    map or consume entry, those of the entries enclosing it in its state."""
    by_path: dict[tuple[int, ...], list[ScopeOwner]] = {}
    paths: dict[ScopeOwner, tuple[int, ...]] = {}
    for key, owner in owned:
        # A loop opens its body region; an edge binds in the region holding it, an entry in its state
        path = (*key.graph, key.position) if key.kind is OwnerKind.LOOP else key.graph
        paths[owner] = path
        by_path.setdefault(path, []).append(owner)
    result: dict[ScopeOwner, set[str]] = {}
    # One scope dict per state: every entry of a state shares it
    scope_dicts: dict[Any, dict] = {}
    for key, owner in owned:
        path = paths[owner]
        names = {
            name
            for length in range(len(path) + 1)
            for other in by_path.get(path[:length], ())
            # Sibling entries of a state are not enclosing scopes; the scope chain below handles those
            if other is owner or not (key.kind is OwnerKind.ENTRY and isinstance(other, nodes.EntryNode))
            for name in bound_names(other)
        }
        if key.kind is OwnerKind.ENTRY:
            state = sdfg
            for index in key.graph:
                state = state.nodes()[index]
            # A cyclic state is invalid and state validation rejects it below, so skip its entry scopes rather
            # than letting _scope_dict_inner recurse forever on the cycle
            if state not in scope_dicts:
                scope_dicts[state] = state.scope_dict(validate=False) if not state.has_cycles() else {}
            sdict = scope_dicts[state]
            entry = sdict.get(owner)
            while isinstance(entry, nodes.EntryNode):
                names |= bound_names(entry)
                entry = sdict.get(entry)
        result[owner] = names
    return result


def scope_bound_names(region: AbstractControlFlowRegion) -> set[str]:
    """Names bound by ``region`` and the scopes in it, excluding nested SDFGs: variables of loops with an initializer,
    map and consume parameters, and dynamic scope-entry connectors."""
    owners = [owner for _, owner in scope_owners(region)]
    if isinstance(region, LoopRegion):
        owners.append(region)
    return {
        name
        for owner in owners
        if isinstance(owner, nodes.EntryNode) or (isinstance(owner, LoopRegion) and owner.init_statement is not None)
        for name in bound_names(owner)
    }


def interstate_bound_names(region: AbstractControlFlowRegion, own_loop: LoopRegion | None = None) -> set[str]:
    """Names assigned by the interstate edges and loop statements of ``region``, excluding nested SDFGs. Excludes the
    iterator of ``own_loop``."""
    from dace.transformation.passes.analysis.loop_analysis import get_assignments  # Avoid import loop

    names = {name for edge in region.all_interstate_edges() for name in edge.data.assignments}
    for loop in region.all_control_flow_regions():
        if isinstance(loop, LoopRegion):
            header = get_assignments(loop.init_statement).keys() | get_assignments(loop.update_statement).keys()
            names |= header - {loop.loop_variable} if loop is own_loop else header
    return names


def move_scopes(source: "SDFG", target: "SDFG") -> None:
    """Moves the scope declarations of ``source`` whose owners are in ``target`` (not in its nested SDFGs) to
    ``target``."""
    owners = {owner for _, owner in scope_owners(target)}
    for owner in [owner for owner in source.symbol_repo.scopes if owner in owners]:
        target.symbol_repo.scopes[owner] = source.symbol_repo.scopes.pop(owner)


def runs_on_every_call(state: SDFGState, node: nodes.Node, sdfg: "SDFG") -> bool:
    """Whether ``node`` runs whenever ``sdfg`` runs: outside map and consume scopes, loops and conditional blocks,
    in regions without conditional interstate edges."""
    if state.entry_node(node) is not None:
        return False
    region = state.parent_graph
    while True:
        if isinstance(region, (ConditionalBlock, LoopRegion)):
            return False
        if any(not edge.data.is_unconditional() for edge in region.edges()):
            return False
        if region is sdfg:
            return True
        region = region.parent_graph


def inherit_parameter_facts(source: "SDFG", target: "SDFG") -> None:
    """Declares in ``target`` the facts ``source`` declares for its parameters that name only parameters of
    ``target``, so inlining ``source`` (already written in ``target``'s names) keeps checking them on entry. Callers
    inline only a nested SDFG that ``runs_on_every_call``, since an entry check must not reject a call that skips it."""
    params = source.symbol_repo.params
    declared = [
        predicate_relation(predicate, symbolic.symbol(name))
        for name, predicates in params.predicates.items()
        for predicate in sorted(predicates, key=lambda predicate: predicate.name)
    ]
    visible = target.symbols.keys() - interstate_bound_names(target)
    for relation in [*declared, *params.relations]:
        if relation_names(relation) <= visible:
            target.add_symbol_relation(relation)


def integer_names(types: dict[str, dtypes.typeclass]) -> frozenset[str]:
    return frozenset(name for name, dtype in types.items() if dtype in dtypes.INTEGER_TYPES and dtype != dtypes.bool_)


def scope_facts(scope: Scope) -> Facts:
    """The facts a scope declares on its own; raises ``InconsistentAssumptionsError`` if they contradict."""
    integers = integer_names(scope.types)
    for relation in scope.relations:
        if relation.kind is RelationKind.DIVIDES and not relation_names(relation) <= integers:
            raise TypeError(f"Divisibility relations require integer symbols: {relation}")
    # Unsigned types imply nonnegativity
    unsigned = {
        name: frozenset({Predicate.NONNEGATIVE}) for name, dtype in scope.types.items() if dtype in UNSIGNED_TYPES
    }
    signs = [
        predicate_relation(predicate, symbolic.symbol(name))
        for name, named in [*scope.predicates.items(), *unsigned.items()]
        for predicate in named
    ]
    return Facts((*signs, *scope.relations), integers)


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


def inconsistent(name: str, declared: SymbolInfo, added: SymbolInfo) -> InconsistentAssumptionsError:
    return InconsistentAssumptionsError(
        name,
        [
            f"declared {declared.dtype} {sorted(p.name for p in declared.predicates)}",
            f"re-added as {added.dtype} {sorted(p.name for p in added.predicates)}",
        ],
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
        :raise InconsistentAssumptionsError: If the name is declared there with another dtype or other predicates,
                                             or the predicates contradict the facts there.
        """
        if dtype.type is None:
            raise TypeError(f'Cannot declare symbol "{name}" with no type')
        if at is not None and name not in bound_names(at):
            raise ValueError(f'{at} does not bind "{name}"')
        if predicates and not isinstance(at, (LoopRegion, nodes.EntryNode, type(None))):
            raise NotImplementedError("Facts declared for the names an interstate edge assigns are not supported")
        scope = self.scope(at)
        added = SymbolInfo(dtype, predicates)
        if name in scope.types:
            declared = SymbolInfo(scope.types[name], scope.predicates.get(name, frozenset()))
            if declared != added:
                raise inconsistent(name, declared, added)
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
        owned = list(scope_owners(sdfg))
        owners = {owner for _, owner in owned}
        visible_bound = enclosing_bound_names(sdfg, owned)
        for owner, scope in [(None, self.params), *self.scopes.items()]:
            if owner is not None and owner not in owners:
                continue
            if owner is not None and not scope.types.keys() <= bound_names(owner):
                raise InvalidSDFGError(
                    f"{owner} does not bind the symbols {sorted(scope.types)} its scope declares", sdfg, None
                )
            named = {*scope.predicates, *(name for relation in scope.relations for name in relation_names(relation))}
            visible = self.params.types.keys() | (visible_bound[owner] if owner is not None else set())
            if not named <= visible:
                raise InvalidSDFGError(f"Symbol facts name undeclared symbols {sorted(named - visible)}", sdfg, None)
        try:
            self.facts()
        except InconsistentAssumptionsError as error:
            raise InvalidSDFGError(str(error), sdfg, None) from error

    def to_json(self, sdfg: "SDFG") -> dict[str, Any]:
        """Serializes the repository, keying scopes by owner position in ``sdfg``. Drops scopes of removed owners."""
        result: dict[str, Any] = {"params": scope_to_json(self.params)}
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
        owners = dict(scope_owners(sdfg)) if obj.get("scopes") else {}

        def owner_at(key: dict[str, Any]) -> ScopeOwner:
            scope_key = ScopeKey.from_json(key)
            if scope_key not in owners:
                raise KeyError(f'No scope owner at {scope_key} in SDFG "{sdfg.name}"')
            return owners[scope_key]

        return cls(
            scope_from_json(obj["params"], context),
            {owner_at(scope["owner"]): scope_from_json(scope, context) for scope in obj.get("scopes", [])},
            OrderedSet(obj.get("shape_declared", [])),
        )


def declared_assumptions(sdfg: "SDFG") -> list[Relation]:
    """Facts explicitly declared for symbols the program takes, translated through nested symbol mappings."""
    free = {str(name) for name in sdfg.free_symbols}
    taken = {name for name in sdfg.used_symbols(all_symbols=False) if name in free and not name.startswith("__dace")}
    params = sdfg.symbol_repo.params
    constants = {name: value for name, value in sdfg.constants.items() if name not in sdfg.arrays}

    def specialized(relation: Relation) -> Relation:
        # Specialize before filtering: a constant is no name the program takes, but its value is checkable.
        return relation.replaced(constants)

    declared = OrderedSet(
        relation
        for relation in (
            specialized(predicate_relation(predicate, symbolic.symbol(name)))
            for name, named in params.predicates.items()
            for predicate in sorted(named, key=lambda predicate: predicate.name)
        )
        if relation_names(relation) <= taken
    )
    declared.update(relation for relation in map(specialized, params.relations) if relation_names(relation) <= taken)
    for state in sdfg.states():
        for node in state.nodes():
            if not isinstance(node, nodes.NestedSDFG) or not runs_on_every_call(state, node, sdfg):
                continue
            mapped = {name: symbolic.pystr_to_symbolic(value) for name, value in node.symbol_mapping.items()}
            declared.update(
                [
                    relation
                    for relation in (specialized(rel.replaced(mapped)) for rel in declared_assumptions(node.sdfg))
                    if relation_names(relation) <= taken
                ]
            )
    return list(declared)


def program_assumptions(sdfg: "SDFG") -> list[Relation]:
    """The declared facts to check on entry, with constants substituted."""
    return declared_assumptions(sdfg)


def assumption_check(name: str, params: str, assumptions: list[Relation], readable: set[str]) -> str:
    """C++ of ``__dace_check_assumptions_<name>``, which returns the 1-based index of the first assumption that does not
    hold for the symbol values it is given (the parameters of ``__dace_init_<name>``), or 0.

    :raise ValueError: If an assumption names a symbol the program does not take.
    """
    lines = []
    for index, relation in enumerate(assumptions, start=1):
        unreadable = relation_names(relation) - readable
        if unreadable:
            raise ValueError(
                f"Runtime assumption {relation_text(relation)} names {sorted(unreadable)}, which {name} does not take"
            )
        lhs, rhs = (symbolic.symstr(side, cpp_mode=True) for side in (relation.lhs, relation.rhs))
        if relation.kind is RelationKind.DIVIDES:
            holds = f"({lhs}) == 0 ? ({rhs}) == 0 : ({rhs}) % ({lhs}) == 0"
        else:
            holds = f"({lhs}) {RELATION_OPERATORS[relation.kind]} ({rhs})"
        lines.append(f"    if (!({holds})) return {index};")
    body = "\n".join(lines)
    return f"""
DACE_EXPORTED int __dace_check_assumptions_{name}({params})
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
