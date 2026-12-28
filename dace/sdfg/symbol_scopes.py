# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The names that the loops, scope entries and interstate edges of an SDFG bind, and the repositories they carry."""

from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any, TypeAlias

from ordered_set import OrderedSet

from dace import dtypes, symbolic
from dace.sdfg import nodes
from dace.sdfg.state import AbstractControlFlowRegion, LoopRegion, SDFGState
from dace.sdfg.symbol_repo import SymbolRepo
from dace.symbolic_facts import relation_names

if TYPE_CHECKING:
    from dace.sdfg.sdfg import SDFG, InterstateEdge

    #: A graph element with ``bound_names()`` and ``symbol_repo``
    BindingElement: TypeAlias = "LoopRegion | nodes.EntryNode | InterstateEdge"


def binding_elements(region: AbstractControlFlowRegion) -> Iterator["BindingElement"]:
    """Every loop, scope entry and interstate edge in ``region`` that binds or declares names, in a fixed order. Excludes
    nested SDFGs."""
    for edge in region.edges():
        if edge.data.assignments or edge.data.symbol_repo is not None:
            yield edge.data
    for block in region.nodes():
        if isinstance(block, SDFGState):
            yield from block.scope_entries()
        elif isinstance(block, AbstractControlFlowRegion):
            if isinstance(block, LoopRegion):
                yield block
            yield from binding_elements(block)


def opens_scope(element: "AbstractControlFlowRegion | BindingElement") -> bool:
    """Whether the names ``element`` binds end with it: true for scope entries and for loops that initialize their
    iterator."""
    if isinstance(element, LoopRegion):
        return element.init_statement is not None
    return isinstance(element, nodes.EntryNode)


def scope_bound_names(region: AbstractControlFlowRegion) -> set[str]:
    """The names that ``region`` and the loops, maps and consume scopes in it bind. Excludes nested SDFGs."""
    return {
        name
        for element in (region, *binding_elements(region))
        if opens_scope(element)
        for name in element.bound_names()
    }


def interstate_bound_names(region: AbstractControlFlowRegion, own_loop: LoopRegion | None = None) -> set[str]:
    """The names that the interstate edges and loop statements in ``region`` assign. Excludes nested SDFGs.

    :param region: The region to search.
    :param own_loop: A loop whose iterator does not count as assigned by its own statements.
    :return: The names.
    """
    from dace.transformation.passes.analysis.loop_analysis import assigned_names  # Avoid import loop

    names: set[str] = set()
    for inner in region.all_control_flow_regions():
        for edge in inner.edges():
            names.update(edge.data.assignments)
        if isinstance(inner, LoopRegion):
            assigned = assigned_names(inner.init_statement) | assigned_names(inner.update_statement)
            names |= assigned - {inner.loop_variable} if inner is own_loop else assigned
    return names


def repos_with_symbol(sdfg: "SDFG", name: str) -> list[SymbolRepo]:
    """The repositories in ``sdfg`` in which ``name`` means the symbol of the SDFG."""
    inner = (element for element in binding_elements(sdfg) if element.symbol_repo is not None)
    return [sdfg.symbol_repo, *(element.symbol_repo for element in inner if name not in element.bound_names())]


def move_symbols_into_scopes(sdfg: "SDFG") -> None:
    """Moves the type of every symbol that loops and scope entries of ``sdfg`` bind to them.

    SDFG files without a repository list loop iterators and map parameters as symbols.
    """
    types = dict(sdfg.symbols)
    moved: set[str] = set()
    for element in binding_elements(sdfg):
        names = element.bound_names() & types.keys() if opens_scope(element) else set()
        if names:
            element.symbol_repo = SymbolRepo({name: types[name] for name in sorted(names)})
            moved |= names
    for name in moved:
        sdfg.symbol_repo.remove(name)


def replace_declared_names(element: "BindingElement", replacements: Mapping[str, Any]) -> None:
    """Replaces names in the repository of ``element``, after its own names are replaced.

    :param element: The loop, scope entry or interstate edge.
    :param replacements: The new name or expression of each name. A name that ``element`` still binds stays.
    """
    if element.symbol_repo is not None:
        bound = element.bound_names()
        names = {name: str(value) for name, value in replacements.items() if name not in bound}
        element.symbol_repo.replace(names, {name: symbolic.pystr_to_symbolic(value) for name, value in names.items()})


def hand_over_declarations(old: "BindingElement", *new: "BindingElement") -> None:
    """Gives every new element the declarations of the names it binds. ``old`` keeps those it still binds.

    A new element keeps its other declarations. A relation between names of several elements goes to the innermost one.
    An interstate edge takes only types.

    :param old: The element that carries the declarations.
    :param new: The elements built from ``old``, from the outermost inward.
    """
    repo = old.symbol_repo
    if repo is None:
        return
    used = {relation: relation_names(relation) & repo.types.keys() for relation in repo.relations}
    visible: set[str] = set()
    for element in (old, *new):
        names = element.bound_names() & repo.types.keys()
        visible |= names
        kept = SymbolRepo() if element is old else element.symbol_repo or SymbolRepo()
        types = {**kept.types, **{name: dtype for name, dtype in repo.types.items() if name in names}}
        if not isinstance(element, (LoopRegion, nodes.EntryNode)):
            element.symbol_repo = SymbolRepo(types)
            continue
        # Takes the relations about its names, and those that use no declared name
        relations = OrderedSet(r for r, own in used.items() if own <= visible and (not own or own & names))
        element.symbol_repo = SymbolRepo(
            types,
            {**kept.predicates, **{name: signs for name, signs in repo.predicates.items() if name in names}},
            kept.relations | relations,
        )


def take_types_of_parent(sdfg: "SDFG", types: Mapping[str, dtypes.typeclass | None]) -> None:
    """Gives the symbols of an SDFG that is written in the symbols of its parent the types they have there. Continues in
    nested SDFGs that keep the names.

    :param sdfg: The SDFG. Its node maps every symbol to itself.
    :param types: The types of the names visible in the parent.
    """
    for name in sdfg.symbols.keys() - interstate_bound_names(sdfg):
        if types.get(name) is not None:
            sdfg.set_symbol_type(name, types[name])
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                kept = {name for name, value in node.symbol_mapping.items() if str(value) == name}
                visible = {**types, **sdfg.symbols}
                take_types_of_parent(node.sdfg, {name: visible.get(name) for name in kept})
