# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The symbol repository is the central store for the types and premises of symbols, such as ``N`` is nonnegative.

Every SDFG owns one repository. Loops, scope entries and interstate edges carry the declarations of the names they bind
in ``scoped_declarations``. They hide outer declarations of the same name.
"""

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import sympy
from ordered_set import OrderedSet

from dace import dtypes, symbolic
from dace.dtypes import validate_name
from dace.sdfg import nodes
from dace.sdfg.scope_owners import ScopeOwner, bound_names, opens_name_scope, scope_owners
from dace.sdfg.state import LoopRegion
from dace.sdfg.symbol_scope import (
    NO_PREDICATES,
    SymbolScope,
    replaced_scope,
    scope_facts,
    scope_from_json,
    scope_to_json,
    without_constant_relations,
)
from dace.sdfg.validation import InvalidSDFGError
from dace.symbolic_facts import Facts, InconsistentPremisesError, Predicate, Relation, relation_names, relation_text

if TYPE_CHECKING:
    from dace.sdfg.sdfg import SDFG


def require_same_declaration(
    name: str, scope: SymbolScope, dtype: dtypes.typeclass, predicates: frozenset[Predicate]
) -> None:
    """Raises ``InconsistentPremisesError`` if ``scope`` declares ``name`` with another type or other predicates."""
    declared = (scope.types[name], scope.predicates.get(name, NO_PREDICATES))
    if declared == (dtype, predicates):
        return
    old, new = (
        f"{some_type} {sorted(predicate.name for predicate in some_predicates)}"
        for some_type, some_predicates in (declared, (dtype, predicates))
    )
    raise InconsistentPremisesError(name, [f"declared {old}", f"re-added as {new}"])


def require_premises_supported(at: ScopeOwner | None) -> None:
    """Raises ``NotImplementedError`` if ``at`` is an interstate edge, whose scope only declares types."""
    if not isinstance(at, (LoopRegion, nodes.EntryNode, type(None))):
        raise NotImplementedError("Premises about names that an interstate edge assigns are not supported")


@dataclass(slots=True)
class SymbolRepo:
    """The symbol declarations of one SDFG.

    Stores the parameters. Every method takes a scope owner ``at`` to work on the declarations that the owner carries.
    A method that raises changes nothing.
    """

    params: SymbolScope = field(default_factory=SymbolScope)
    #: The parameters that only the shape of a data container declares. An explicit declaration replaces their type.
    shape_declared: OrderedSet[str] = field(default_factory=lambda: OrderedSet[str]([]))

    def declared(self, at: ScopeOwner | None) -> SymbolScope:
        """The declarations of ``at``, or of the parameters if ``at`` is None. Do not modify the result."""
        return self.params if at is None else at.scoped_declarations or SymbolScope()

    def facts(self) -> Facts:
        """The facts declared for the parameters."""
        return scope_facts(self.params)

    def add(
        self,
        name: str,
        dtype: dtypes.typeclass,
        predicates: frozenset[Predicate] = NO_PREDICATES,
        at: ScopeOwner | None = None,
    ) -> None:
        """Declares a name. Declaring it again with the same type and predicates does nothing.

        :param name: The name.
        :param dtype: The type of the name.
        :param predicates: The signs of the name.
        :param at: The scope that binds the name, or None for a parameter.
        :raise ValueError: If ``at`` does not bind the name.
        :raise InconsistentPremisesError: If the scope declares the name differently, or its facts contradict the
                                          predicates.
        """
        if dtype.type is None:
            raise TypeError(f'Cannot declare symbol "{name}" with no type')
        if at is not None and name not in bound_names(at):
            raise ValueError(f'{at} does not bind "{name}"')
        only_by_shape = at is None and name in self.shape_declared
        if only_by_shape:
            predicates = predicates | self.params.predicates.get(name, NO_PREDICATES)
        if name in self.declared(at).types and not only_by_shape:
            require_same_declaration(name, self.declared(at), dtype, predicates)
            return
        self.declare(name, dtype, predicates, at)
        if only_by_shape:
            self.shape_declared.remove(name)

    def add_from_shape(self, name: str, declaration: symbolic.SymbolDeclaration) -> None:
        """Declares a parameter that sizes a data container, or adds the predicates to its declaration.

        An explicit type replaces the default type of an earlier shape declaration.

        :raise InconsistentPremisesError: If the predicates contradict the facts of the parameters.
        """
        is_new = name not in self.params.types
        dtype = declaration.dtype if is_new else self.params.types[name]
        if name in self.shape_declared and declaration.explicit and dtype == symbolic.DEFAULT_SYMBOL_TYPE:
            dtype = declaration.dtype
        predicates = self.params.predicates.get(name, NO_PREDICATES) | declaration.predicates
        if is_new:
            self.declare(name, dtype, predicates, None)
            self.shape_declared.add(name)
        elif (dtype, predicates) != (self.params.types[name], self.params.predicates.get(name, NO_PREDICATES)):
            self.declare(name, dtype, predicates, None)

    def move_params_into_scopes(self, sdfg: "SDFG") -> None:
        """Moves the type of every parameter that scopes of ``sdfg`` bind into those scopes.

        SDFG files without a repository list loop iterators and map parameters as symbols.
        """
        moved: set[str] = set()
        for owner in scope_owners(sdfg):
            names = bound_names(owner) & self.params.types.keys() if opens_name_scope(owner) else set()
            for name in sorted(names):
                self.add(name, self.params.types[name], at=owner)
            moved |= names
        for name in sorted(moved):
            self.remove(name, sdfg)

    def set_type(self, name: str, dtype: dtypes.typeclass, at: ScopeOwner | None = None) -> None:
        """Changes the type of a declared name and keeps its facts."""
        self.require_declared(name, at)
        self.declare(name, dtype, self.declared(at).predicates.get(name, NO_PREDICATES), at)

    def set_predicates(self, name: str, predicates: frozenset[Predicate], at: ScopeOwner | None = None) -> None:
        """Replaces the sign predicates of a declared name."""
        self.require_declared(name, at)
        self.declare(name, self.declared(at).types[name], predicates, at)

    def require_declared(self, name: str, at: ScopeOwner | None) -> None:
        """Raises ``KeyError`` if ``at`` does not declare ``name``."""
        if name not in self.declared(at).types:
            raise KeyError(f'Symbol "{name}" is not declared in this scope')

    def declare(
        self, name: str, dtype: dtypes.typeclass, predicates: frozenset[Predicate], at: ScopeOwner | None
    ) -> None:
        """Checks a declaration against the facts connected to it and stores it."""
        if predicates:
            require_premises_supported(at)
        candidate = self.declared(at).connected_to([name])
        candidate.declare(name, dtype, predicates)
        scope_facts(candidate)
        self.scope(at).declare(name, dtype, predicates)

    def scope(self, at: ScopeOwner | None) -> SymbolScope:
        """The declarations of ``at`` for modification. Creates them on first use."""
        if at is None:
            return self.params
        if at.scoped_declarations is None:
            at.scoped_declarations = SymbolScope()
        return at.scoped_declarations

    def add_relation(self, relation: Relation, at: ScopeOwner | None = None) -> None:
        """Assumes a relation. Assuming a known relation again does nothing.

        :param relation: The relation.
        :param at: The scope in which the relation holds, or None for the whole SDFG.
        :raise KeyError: If a relation of the whole SDFG uses an undeclared parameter.
        :raise TypeError: If a divisibility relation uses a name that is not an integer.
        :raise InconsistentPremisesError: If the relation contradicts the facts of the scope.
        """
        require_premises_supported(at)
        undeclared = sorted(relation_names(relation) - self.params.types.keys()) if at is None else []
        if undeclared:
            raise KeyError(f'Symbol "{undeclared[0]}" is not declared')
        candidate = self.declared(at).connected_to(relation_names(relation))
        candidate.relations.add(relation)
        scope_facts(candidate)
        self.scope(at).relations.add(relation)

    def remove(self, name: str, sdfg: "SDFG") -> None:
        """Removes a parameter.

        :param name: The name.
        :param sdfg: The SDFG that owns the repository.
        :raise KeyError: If the parameter is not declared.
        :raise ValueError: If a relation of the parameters or of a scope uses the name.
        """
        self.require_declared(name, None)
        users = [relation_text(relation) for relation, names in self.relations_with_names(sdfg) if name in names]
        if users:
            raise ValueError(f'Cannot remove symbol "{name}": the relations {users} use it')
        self.params.predicates.pop(name, None)
        del self.params.types[name]
        self.shape_declared.discard(name)

    def drop_symbol(self, name: str, sdfg: "SDFG") -> None:
        """Removes a parameter together with the relations that use it.

        :param name: The name.
        :param sdfg: The SDFG that owns the repository.
        :raise KeyError: If the parameter is not declared.
        """
        self.require_declared(name, None)
        carried = [
            o.scoped_declarations for o in scope_owners(sdfg) if o.scoped_declarations and name not in bound_names(o)
        ]
        for scope in (self.params, *carried):
            scope.relations = OrderedSet(r for r in scope.relations if name not in relation_names(r))
        self.remove(name, sdfg)

    def relations_with_names(self, sdfg: "SDFG") -> list[tuple[Relation, frozenset[str]]]:
        """The relations in ``sdfg`` and the parameters each one uses. A name that the owner of a scope binds is no
        parameter there."""
        own = [(relation, relation_names(relation)) for relation in self.params.relations]
        owners = (owner for owner in scope_owners(sdfg) if owner.scoped_declarations is not None)
        return own + [
            (relation, relation_names(relation) - bound_names(owner))
            for owner in owners
            for relation in owner.scoped_declarations.relations
        ]

    def replace(
        self, names: Mapping[str, str], replacements: Mapping[str, symbolic.SymbolicType], reserved: Collection[str]
    ) -> None:
        """Replaces names in the parameters, see ``SDFG.replace_dict``.

        :param names: The new name or expression of each name, as text.
        :param replacements: The same as symbolic expressions.
        :param reserved: Names in the new expressions that are not parameters. Other undeclared names become
                         parameters with the type of the name they replace.
        :raise InconsistentPremisesError: If a new value contradicts the facts of the parameters.
        """
        symbols = {name: sympy.sympify(value) for name, value in replacements.items()}
        params = replaced_scope(self.params, names, symbols)
        for name, dtype in self.introduced_names(names, symbols, reserved).items():
            params.types.setdefault(name, dtype)
        scope_facts(params)
        self.shape_declared = self.replaced_shape_declared(names)
        self.params.assign(without_constant_relations(params))

    def introduced_names(
        self, names: Mapping[str, str], replacements: Mapping[str, sympy.Basic], reserved: Collection[str]
    ) -> dict[str, dtypes.typeclass]:
        """The names that expressions bring in for parameters, with the type of the parameter each one replaces."""
        introduced: dict[str, dtypes.typeclass] = {}
        for name, new_name in names.items():
            if name in self.params.types and not validate_name(new_name):
                for free in sorted(str(free) for free in replacements[name].free_symbols):
                    if free not in reserved:
                        introduced.setdefault(free, self.params.types[name])
        return introduced

    def replaced_shape_declared(self, names: Mapping[str, str]) -> OrderedSet[str]:
        """``shape_declared`` after renaming. A new name that is declared explicitly stays explicit."""
        explicit = self.params.types.keys() - self.shape_declared - names.keys()
        renamed = (names.get(name, name) for name in self.shape_declared)
        return OrderedSet(name for name in renamed if validate_name(name) and name not in explicit)

    def validate(self, sdfg: "SDFG") -> None:
        """Checks the declarations of the parameters and of every scope owner.

        :param sdfg: The SDFG that owns the repository.
        :raise InvalidSDFGError: If an owner declares a name it does not bind, a fact uses an undeclared symbol, or
                                 facts contradict each other.
        """
        owners = list(scope_owners(sdfg))
        params = self.params.types.keys()
        bound = {name for owner in owners for name in bound_names(owner)}
        try:
            require_known_names(self.params, params)
            self.facts()
            for owner in owners:
                if owner.scoped_declarations is not None:
                    require_bound_names(owner)
                    require_known_names(owner.scoped_declarations, params | bound)
                    scope_facts(owner.scoped_declarations)
        except (ValueError, TypeError) as error:
            raise InvalidSDFGError(str(error), sdfg, None) from error

    def to_json(self) -> dict[str, Any]:
        """Serializes the parameters. Scope owners serialize their own declarations."""
        result: dict[str, Any] = {"params": scope_to_json(self.params)}
        if self.shape_declared:
            result["shape_declared"] = list(self.shape_declared)
        return result

    @classmethod
    def from_json(cls, obj: dict[str, Any], context: dict[str, Any] | None = None) -> "SymbolRepo":
        """Loads the parameters."""
        return cls(scope_from_json(obj["params"], context), OrderedSet(obj.get("shape_declared", [])))


def require_bound_names(owner: ScopeOwner) -> None:
    """Raises ``ValueError`` if a loop or scope entry declares a name it does not bind. Interstate edges may keep the
    type of an assignment that is gone."""
    unbound = sorted(owner.scoped_declarations.types.keys() - bound_names(owner)) if opens_name_scope(owner) else []
    if unbound:
        raise ValueError(f"{owner} does not bind the symbols {unbound} its scope declares")


def require_known_names(scope: SymbolScope, known: Collection[str]) -> None:
    """Raises ``ValueError`` if a fact of ``scope`` uses a name outside ``known``."""
    used = {name for relation in scope.declared_relations() for name in relation_names(relation)}
    unknown = sorted(used - set(known))
    if unknown:
        raise ValueError(f"Premises use the undeclared symbols {unknown}")
