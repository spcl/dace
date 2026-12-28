# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The graph elements of an SDFG that bind names, such as loops and maps, and the names they bind."""

import itertools
from collections.abc import Collection, Iterator, Mapping
from typing import TYPE_CHECKING, Any, Union

from ordered_set import OrderedSet

from dace import symbolic
from dace.sdfg import nodes
from dace.sdfg.state import AbstractControlFlowRegion, ControlFlowBlock, LoopRegion, SDFGState
from dace.sdfg.symbol_scope import SymbolScope, replaced_scope, without_constant_relations
from dace.symbolic_facts import relation_names

if TYPE_CHECKING:
    from dace.sdfg.sdfg import InterstateEdge

#: What opens a scope: a loop (its iterator), a map or consume entry (its parameters and dynamic inputs), or an
#: interstate edge (its assignments).
ScopeOwner = Union[LoopRegion, nodes.EntryNode, "InterstateEdge"]


def scope_owners(region: AbstractControlFlowRegion) -> Iterator[ScopeOwner]:
    """Every interstate edge, loop and scope entry in ``region``, in a fixed order. Excludes nested SDFGs."""
    for edge in region.edges():
        yield edge.data
    for block in region.nodes():
        if isinstance(block, LoopRegion):
            yield block
        if isinstance(block, SDFGState):
            yield from block.scope_entries()
        elif isinstance(block, AbstractControlFlowRegion):
            yield from scope_owners(block)


def entry_parameters(entry: nodes.EntryNode) -> list[str]:
    """The names a scope entry iterates over."""
    if isinstance(entry, nodes.MapEntry):
        return entry.map.params
    if isinstance(entry, nodes.ConsumeEntry):
        return [entry.consume.pe_index]
    raise TypeError(f"Unknown scope entry {entry}")


def bound_names(owner: ScopeOwner) -> set[str]:
    """The names a scope owner binds. Only these can be declared in its scope."""
    if isinstance(owner, LoopRegion):
        return {owner.loop_variable} if owner.loop_variable else set()
    if isinstance(owner, nodes.EntryNode):
        dynamic_inputs = (connector for connector in owner.in_connectors if not connector.startswith("IN_"))
        return {*entry_parameters(owner), *dynamic_inputs}
    if isinstance(owner, ControlFlowBlock):
        raise TypeError(f"{owner} binds no names. Only loops, scope entries and interstate edges do")
    return set(owner.assignments)


def opens_name_scope(element: AbstractControlFlowRegion | ScopeOwner) -> bool:
    """Whether the names ``element`` binds end with it: true for scope entries and for loops that initialize their
    iterator."""
    if isinstance(element, LoopRegion):
        return element.init_statement is not None
    return isinstance(element, nodes.EntryNode)


def scope_bound_names(region: AbstractControlFlowRegion) -> set[str]:
    """The names that ``region`` and the loops, maps and consume scopes in it bind. Excludes nested SDFGs."""
    elements = itertools.chain([region], scope_owners(region))
    return {name for element in elements if opens_name_scope(element) for name in bound_names(element)}


def loop_assigned_names(loop: LoopRegion) -> set[str]:
    """The names the init and update statements of a loop assign."""
    from dace.transformation.passes.analysis.loop_analysis import assigned_names  # Avoid import loop

    return assigned_names(loop.init_statement) | assigned_names(loop.update_statement)


def interstate_bound_names(region: AbstractControlFlowRegion, own_loop: LoopRegion | None = None) -> set[str]:
    """The names that the interstate edges and loop statements in ``region`` assign. Excludes nested SDFGs.

    :param region: The region to search.
    :param own_loop: A loop whose iterator does not count as assigned by its own statements.
    :return: The names.
    """
    names: set[str] = set()
    for inner in region.all_control_flow_regions():
        for edge in inner.edges():
            names.update(edge.data.assignments)
        if isinstance(inner, LoopRegion):
            own_iterator = {inner.loop_variable} if inner is own_loop else set()
            names |= loop_assigned_names(inner) - own_iterator
    return names


def replace_declared_names(owner: ScopeOwner, replacements: Mapping[str, Any]) -> None:
    """Replaces names in the declarations that ``owner`` carries, after its own names are replaced.

    :param owner: The scope owner.
    :param replacements: The new name or expression of each name. A name that ``owner`` still binds stays.
    """
    if owner.scoped_declarations is None:
        return
    bound = bound_names(owner)
    names = {name: str(value) for name, value in replacements.items() if name not in bound}
    symbols = {name: symbolic.pystr_to_symbolic(value) for name, value in names.items()}
    owner.scoped_declarations = without_constant_relations(replaced_scope(owner.scoped_declarations, names, symbols))


def declarations_of(scope: SymbolScope, names: Collection[str], visible: Collection[str]) -> SymbolScope:
    """The declarations of ``names`` in ``scope``. Includes the relations about ``names`` that only use names of
    ``scope`` in ``visible``, and the relations that use no name of ``scope``."""
    used = {relation: relation_names(relation) & scope.types.keys() for relation in scope.relations}
    return SymbolScope(
        {name: dtype for name, dtype in scope.types.items() if name in names},
        {name: predicates for name, predicates in scope.predicates.items() if name in names},
        OrderedSet(r for r, own in used.items() if own.issubset(visible) and (not own or not own.isdisjoint(names))),
    )


def hand_over_declarations(old: ScopeOwner, *new: ScopeOwner) -> None:
    """Gives every new owner the declarations of the names it binds. ``old`` keeps those it still binds.

    A new owner keeps its other declarations. A relation between names of several owners goes to the innermost one.

    :param old: The owner that carries the declarations.
    :param new: The owners built from ``old``, from the outermost inward.
    """
    scope = old.scoped_declarations
    if scope is None:
        return
    visible: set[str] = set()
    for owner in (old, *new):
        names = bound_names(owner) & scope.types.keys()
        visible |= names
        taken = declarations_of(scope, names, visible)
        kept = SymbolScope() if owner is old else owner.scoped_declarations or SymbolScope()
        owner.scoped_declarations = SymbolScope(
            {**kept.types, **taken.types}, {**kept.predicates, **taken.predicates}, kept.relations | taken.relations
        )
