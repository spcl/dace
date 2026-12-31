# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The names that the loops, scope entries and interstate edges of an SDFG bind."""

import copy
import numbers
from collections.abc import Iterable, Iterator, Mapping
from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING, Any, TypeAlias

import sympy
from ordered_set import OrderedSet

from dace import data as dt
from dace import dtypes, symbolic
from dace.dtypes import validate_name
from dace.frontend.python import astutils
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import AbstractControlFlowRegion, LoopRegion, SDFGState, SymbolResolver
from dace.sdfg.symbol_repo import is_narrower
from dace.sdfg.type_inference import infer_iteration_symbol_type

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
        # Only a loop's statements assign, and this walk is too frequent to ask every region
        if isinstance(inner, LoopRegion):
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
    nested SDFGs that keep the names, and widens the symbols that they map to an expression.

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
                taken = {name: visible.get(name) for name in kept}
                for name, value in node.symbol_mapping.items():
                    needed = infer_iteration_symbol_type(value, symbols=visible)
                    if name not in kept and is_narrower(node.sdfg.symbols.get(name), needed):
                        taken[name] = needed
                take_types_of_parent(node.sdfg, taken)


def standalone_copy(sdfg: "SDFG") -> "SDFG":
    """A copy of ``sdfg`` that is its own root, to try a rewrite on. A nested SDFG takes the facts about its symbols from
    the scopes around it, which the copy does not have, so the copy declares them."""
    result = copy.deepcopy(sdfg)
    result.parent, result.parent_sdfg, result.parent_nsdfg_node = None, None, None
    result.reset_cfg_list()
    resolver = SymbolResolver()
    if sdfg.parent_nsdfg_node is None or not resolver.facts_in_sdfg(sdfg).reachable:
        return result
    around, _ = resolver.outer_facts(sdfg)
    # ``N == outer:N`` names the outer value. The equalities of an SDFG come before those of the SDFG around it
    names = {name: symbolic.symbol(name) for name in sdfg.symbols}
    equalities = [r for r in around if r.kind is symbolic.RelationKind.EQ and isinstance(r.rhs, sympy.Symbol)]
    for relation in sorted(equalities, key=lambda r: str(r.lhs).count("outer:")):
        if str(relation.lhs) in names:
            names.setdefault(str(relation.rhs), names[str(relation.lhs)])
    for relation in (relation.replaced(names) for relation in around):
        used = symbolic.relation_names(relation)
        if used and used <= sdfg.symbols.keys() and relation.lhs != relation.rhs:
            result.symbol_repo.relations.add(relation)
    return result


def widen_mapped_symbols(state: SDFGState, entry: nodes.EntryNode | None = None) -> None:
    """Declares the mapped symbols of the nested SDFGs in ``state`` (below ``entry``, if given) wide enough for their
    values. A pass calls it after it gave a map wider bounds, such as bounds that read the thread count.
    """
    for node in state.nodes() if entry is None else state.scope_subgraph(entry).nodes():
        if not isinstance(node, nodes.NestedSDFG):
            continue
        visible = state.symbols_defined_at(node)
        widened = False
        for name, value in node.symbol_mapping.items():
            needed = infer_iteration_symbol_type(value, symbols=visible)
            if name in node.sdfg.symbols and is_narrower(node.sdfg.symbols[name], needed):
                node.sdfg.set_symbol_type(name, needed)
                widened = True
        if widened:
            for inner in node.sdfg.states():
                widen_mapped_symbols(inner)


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
    """Declares in ``nested`` (an expansion's SDFG) the names free in ``exprs`` and in the properties of ``node``, with the
    types they have in the parent, before a descriptor reads them. Copies constants of the parent. A name that nothing
    in the parent types stays undeclared, so adding a descriptor that reads it warns.
    """
    names = expression_names(exprs)
    if node is not None:
        names.update(sorted(str(name) for name in node.free_symbols))
    visible: dict[str, dtypes.typeclass] | None = None
    for name in sorted(names):
        if name in nested.symbols or name in nested.arrays:
            continue
        if name in parent_sdfg.symbols:
            nested.add_symbol(name, parent_sdfg.symbols[name])
        elif isinstance(parent_sdfg.arrays.get(name), dt.Scalar):
            nested.add_symbol(name, parent_sdfg.arrays[name].dtype)
        elif name not in parent_sdfg.constants_prop and parent_state is not None and node is not None:
            if visible is None:  # The walk over the scopes runs only if a name needs it
                visible = parent_state.symbols_defined_at(node)
            if visible.get(name) is not None:
                nested.add_symbol(name, visible[name])
        if name in parent_sdfg.constants_prop and name not in nested.constants_prop:
            ctype, value = parent_sdfg.constants_prop[name]
            nested.add_constant(name, value, ctype)


def readable_on_entry(sdfg: "SDFG", names: AbstractSet[str]) -> bool:
    """Whether a check at the call of the program sees the values ``names`` have everywhere in ``sdfg``: symbols that
    nothing in it rebinds, which a nested SDFG maps to values over such symbols outside. Only a relation over such names
    may join ``SymbolRepo.runtime_premises``."""
    if not names <= sdfg.symbols.keys() or names & (scope_bound_names(sdfg) | interstate_bound_names(sdfg)):
        return False
    node = sdfg.parent_nsdfg_node
    if node is None:
        return True
    values = [symbolic.provable_expression(node.symbol_mapping[name]) for name in names if name in node.symbol_mapping]
    if len(values) != len(names) or None in values:
        return False
    return readable_on_entry(sdfg.parent_sdfg, {str(free) for value in values for free in value.free_symbols})
