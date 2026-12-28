# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The names that the loops, scope entries and interstate edges of an SDFG bind."""

from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, TypeAlias

from dace import dtypes
from dace.frontend.python import astutils
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import AbstractControlFlowRegion, LoopRegion, SDFGState
from dace.sdfg.symbol_repo import is_narrower

if TYPE_CHECKING:
    from dace.sdfg.sdfg import SDFG, InterstateEdge

    #: A graph element with ``bound_names()``
    BindingElement: TypeAlias = "LoopRegion | nodes.EntryNode | InterstateEdge"


def binding_elements(region: AbstractControlFlowRegion) -> Iterator["BindingElement"]:
    """Every loop, scope entry and interstate edge in ``region`` that binds names, in a fixed order. Excludes nested
    SDFGs."""
    for edge in region.edges():
        if edge.data.assignments:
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
    from dace.transformation.helpers import _modified_symbols_in_region  # Avoid import loop

    names: set[str] = set()
    for inner in region.all_control_flow_regions():
        for edge in inner.edges():
            names.update(edge.data.assignments)
        modified = _modified_symbols_in_region(inner)
        names |= modified - {inner.loop_variable} if inner is own_loop else modified
    return names


def keep_iterator_type(loop: LoopRegion, dtype: dtypes.typeclass, types: Mapping[str, dtypes.typeclass]) -> None:
    """Writes ``dtype`` into the start of a loop if its range gives the iterator a narrower type.

    :param loop: The loop.
    :param dtype: The type that the iterator needs.
    :param types: The types of the names visible at the loop.
    """
    if is_narrower(loop.new_symbols(types).get(loop.loop_variable), dtype):
        [start] = loop.init_statement.code
        value = f"dace.{dtype.to_string()}({astutils.unparse(start.value)})"
        loop.init_statement = CodeBlock(f"{loop.loop_variable} = {value}")


def drop_listed_iterators(sdfg: "SDFG") -> None:
    """Removes the names that loops and scope entries of ``sdfg`` bind from its symbols.

    SDFG files without a repository list them as symbols. A loop keeps the listed type.
    """
    types = dict(sdfg.symbols)
    for element in binding_elements(sdfg):
        names = element.bound_names() & types.keys() if opens_scope(element) else set()
        for name in sorted(names & sdfg.symbols.keys()):
            sdfg.symbol_repo.remove(name)
        if names and isinstance(element, LoopRegion):
            keep_iterator_type(element, types[element.loop_variable], types)


def take_types_of_parent(sdfg: "SDFG", types: Mapping[str, dtypes.typeclass | None]) -> None:
    """Gives the symbols of an SDFG that is written in the symbols of its parent the types they have there. Continues in
    nested SDFGs that keep the names.

    :param sdfg: The SDFG. Its node maps every symbol to itself.
    :param types: The types of the names visible in the parent.
    """
    for name in sdfg.symbols.keys() - interstate_bound_names(sdfg):
        if types.get(name) is not None:
            sdfg.set_symbol_type(name, types[name])
    around = {**types, **sdfg.symbols}
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                kept = {name for name, value in node.symbol_mapping.items() if str(value) == name}
                state_symbols = state.symbols_defined_at_state(sdfg_symbols=around)
                visible = state.symbols_defined_at(node, state_symbols=state_symbols)
                take_types_of_parent(node.sdfg, {name: visible.get(name) for name in kept})
