# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Demote loop-carried non-structural symbols to scalars."""

import ast
import dataclasses
import re
import warnings
from collections.abc import Callable, Container, Iterable
from typing import Any

from ordered_set import OrderedSet

import dace.sdfg.construction_utils as cutil
import dace.sdfg.tasklet_utils as tutil
from dace import SDFG, InterstateEdge, data, dtypes, properties, symbolic
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import AbstractControlFlowRegion, ConditionalBlock, LoopRegion, SDFGState, is_written
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.interstate import StateFusionExtended


@dataclasses.dataclass(slots=True)
class StructuralSymbols:
    """:func:`structural_symbols` of one SDFG, kept current across add-only rewrites."""

    names: set[str] = dataclasses.field(default_factory=set)
    arrays: OrderedSet[str] = dataclasses.field(default_factory=OrderedSet)
    regions: OrderedSet[AbstractControlFlowRegion] = dataclasses.field(default_factory=OrderedSet)
    map_entries: OrderedSet[nodes.MapEntry] = dataclasses.field(default_factory=OrderedSet)
    nested: OrderedSet[nodes.NestedSDFG] = dataclasses.field(default_factory=OrderedSet)
    tasklets: OrderedSet[nodes.Tasklet] = dataclasses.field(default_factory=OrderedSet)
    library_nodes: OrderedSet[nodes.LibraryNode] = dataclasses.field(default_factory=OrderedSet)
    edges: OrderedSet[MultiConnectorEdge[Memlet]] = dataclasses.field(default_factory=OrderedSet)
    interstate: OrderedSet[InterstateEdge] = dataclasses.field(default_factory=OrderedSet)
    #: ``{name: names assigned to it bare}``
    copies: dict[str, set[str]] = dataclasses.field(default_factory=dict)


def extend_structural_symbols(sd: SDFG, found: StructuralSymbols) -> None:
    """Add to ``found`` the structural uses of every descriptor, region, map and edge of ``sd`` it has not seen."""
    for name, desc in sd.arrays.items():
        if name not in found.arrays:
            found.arrays.add(name)
            found.names.update(str(s) for s in desc.free_symbols)
    for region in sd.all_control_flow_regions():
        if region not in found.regions:
            found.regions.add(region)
            if isinstance(region, LoopRegion):
                found.names.update(loop_domain_symbols(region))
            if isinstance(region, (LoopRegion, ConditionalBlock)):
                for code in region.get_meta_codeblocks():
                    found.names.update(subscript_index_symbols(code.code, sd.arrays))

    for iedge in sd.all_interstate_edges():
        if iedge.data not in found.interstate:
            found.interstate.add(iedge.data)
            found.names.update(subscript_index_symbols(iedge.data.condition.code, sd.arrays))
            for lhs, value in iedge.data.assignments.items():
                tree = ast.parse(value.strip(), mode="eval").body
                found.names.update(subscript_index_symbols(tree, sd.arrays))
                if isinstance(tree, ast.Name):
                    found.copies.setdefault(lhs.strip(), set()).add(tree.id)
    for state in sd.states():
        for node in state.nodes():
            if isinstance(node, nodes.MapEntry) and node not in found.map_entries:
                found.map_entries.add(node)
                found.names.update(str(s) for s in node.map.range.free_symbols)
            elif isinstance(node, nodes.NestedSDFG) and node not in found.nested:
                found.nested.add(node)
                found.names.update(nested_mapping_symbols(node))
            elif isinstance(node, nodes.LibraryNode) and node not in found.library_nodes:
                found.library_nodes.add(node)
                found.names.update(str(s) for s in node.structural_free_symbols)
            elif isinstance(node, nodes.Tasklet) and node not in found.tasklets:
                found.tasklets.add(node)
                if node.code.language is dtypes.Language.Python:
                    connectors = node.in_connectors.keys() | node.out_connectors.keys()
                    found.names.update(subscript_index_symbols(node.code.code, connectors))
        for edge in state.edges():
            if edge not in found.edges:
                found.edges.add(edge)
                found.names.update(str(s) for s in edge.data.free_symbols)
    # An assignment to a structural name does not make what it reads structural: an interstate edge reads a scalar as
    # well as a symbol, so ``j = k + 1`` leaves ``k`` data. A bare ``j = k`` does: the two are one index.
    stack = [name for name in found.names if name in found.copies]
    while stack:
        for name in found.copies[stack.pop()] - found.names:
            found.names.add(name)
            if name in found.copies:
                stack.append(name)


def is_boolean_value(sd: SDFG, value: ast.expr) -> bool:
    """Whether an expression assigned to a symbol is boolean: a comparison, ``not``/``and``/``or``, a bool literal, or a read of a ``bool`` container."""
    if isinstance(value, (ast.Compare, ast.BoolOp)):
        return True
    if isinstance(value, ast.UnaryOp):
        return isinstance(value.op, ast.Not)
    if isinstance(value, ast.Constant):
        return isinstance(value.value, bool)
    if isinstance(value, ast.Subscript):
        value = value.value
    if isinstance(value, ast.Name):
        return value.id in sd.arrays and sd.arrays[value.id].dtype == dtypes.bool
    return False


def assigned_values(sd: SDFG) -> dict[str, list[str]]:
    """Every value the interstate edges of ``sd`` assign, by symbol."""
    values: dict[str, list[str]] = {}
    for edge in sd.all_interstate_edges():
        for name, value in edge.data.assignments.items():
            values.setdefault(name, []).append(value)
    return values


def is_boolean_symbol(sd: SDFG, name: str, assigned: dict[str, list[str]]) -> bool:
    """Whether ``name`` is declared ``bool``, or every value ``assigned`` to it (:func:`assigned_values`) is boolean."""
    if sd.symbols[name] == dtypes.bool:
        return True
    values = [ast.parse(value, mode="eval").body for value in assigned.get(name, ())]
    return bool(values) and all(is_boolean_value(sd, value) for value in values)


def demote_symbols(sdfg: SDFG, candidates: Callable[[SDFG], Iterable[str]], booleans: bool = False) -> int:
    """Demote to a transient scalar each symbol ``candidates`` names in an SDFG of ``sdfg``, a boolean one only with ``booleans``, unless the graph's structure is built from it (an array shape, a memlet subset, a map range, a loop's iteration domain, a nested SDFG's mapping) or it cannot become a transient."""
    demoted = 0
    for sd in sdfg.all_sdfgs_recursive():
        # Both gates answer from a whole-SDFG scan, asked once per unmutated span. A demotion only adds to what
        # the structural scan reads, so that set is extended over the additions; ``free_symbols`` is
        # flow-sensitive (a moved read can flip another name), so it is rebuilt, and only once a candidate
        # passes the cheap structural refusal.
        structural: StructuralSymbols | None = None
        structural_stale = False
        free_syms: set[str] | None = None
        assigned: dict[str, list[str]] | None = None
        for name in candidates(sd):
            if name not in sd.symbols:
                continue
            if assigned is None:
                assigned = assigned_values(sd)
            if not booleans and is_boolean_symbol(sd, name, assigned):
                continue
            # No memlet expresses ``A[I[0]]``, so such a value stays on its edge
            values = [ast.parse(value.strip(), mode="eval") for value in assigned.get(name, ())]
            if subscript_index_symbols(values, sd.arrays) & sd.arrays.keys():
                continue
            if structural is None:
                structural = StructuralSymbols()
                extend_structural_symbols(sd, structural)
            elif structural_stale:
                extend_structural_symbols(sd, structural)
            structural_stale = False
            # A symbol the graph's own structure is built from (a loop bound, a nested SDFG's
            # mapping) is not data and must stay a symbol; demoting it would rewrite control
            # flow rather than a read.
            if symbol_carries_graph_structure(sd, name, structural=structural.names):
                continue
            if free_syms is None:
                # Consulted only for a top-level SDFG; a nested one reads its parent's mapping.
                free_syms = sd.free_symbols if sd.parent_nsdfg_node is None else set()
            if not symbol_demotes_to_transient_scalar(sd, name, free_symbols=free_syms):
                continue
            # The symbol's OWN dtype: the arrays it reads carry it, and every consumer already
            # reads the symbol at the type it was declared with.
            demote_symbol_to_scalar(sd, name, sd.symbols[name], None, free_symbols=free_syms)
            demoted += 1
            structural_stale = True
            assigned = None  # the demotion rewrites assignments
            # ``free_syms`` stays valid: the demoted symbol was defined inside ``sd``, so it was
            # never free, and replacing its reads by a scalar frees no other candidate.
    return demoted


def assigned_symbols(sd: SDFG) -> OrderedSet[str]:
    """Every symbol ``sd``'s own interstate edges assign, in insertion order (the demotion adds arrays to ``sd``)."""
    return OrderedSet(name.strip() for edge in sd.all_interstate_edges() for name in edge.data.assignments)


def symbolic_scalars(sd: SDFG) -> dict[str, set[str]]:
    """The scalars of ``sd`` that hold no data, each with the scalars it reads: one never written is the caller's
    argument, and ``ii_plus_W = ii + W``, computed from symbols and other such scalars alone, is a piece of an address
    or a bound the frontend spelled out."""
    reads: dict[str, set[str]] = {
        name: set() for name, desc in sd.arrays.items() if isinstance(desc, data.Scalar) and not desc.transient
    }
    for state in sd.states():
        for node in state.data_nodes():
            if not isinstance(sd.arrays[node.data], data.Scalar) or not is_written(state, node):
                continue
            found = reads.setdefault(node.data, set())
            for write in state.in_edges(node):
                if isinstance(write.src, nodes.Tasklet) and write.data.wcr is None:
                    found.update(e.data.data for e in state.in_edges(write.src) if not e.data.is_empty())
                elif isinstance(write.src, nodes.AccessNode) and write.data.wcr is None:
                    found.add(write.src.data)
                else:
                    found.add(node.data)  # an update or a scope's result: reads itself, so it never enters below
    # Built up from the scalars that read none, so a loop-carried count (``k = k + 1``) never enters
    symbolic_only: dict[str, set[str]] = {}
    grew = True
    while grew:
        found_now = {n: r for n, r in reads.items() if n not in symbolic_only and r <= symbolic_only.keys()}
        symbolic_only.update(found_now)
        grew = bool(found_now)
    return symbolic_only


def structural_scalars(sd: SDFG, names: set[str]) -> set[str]:
    """The scalars in ``names`` that are structural, so promotion makes them symbols: one is read as a subscript
    index, a dynamic map range, a loop bound or an interstate subscript, or is read by an assignment to a
    structural symbol and holds no data itself (:func:`symbolic_scalars`).

    This is the scalar side of :func:`structural_symbols`: a name is a symbol exactly when it accesses data or shapes
    it, whichever form it has now, so promotion and demotion never undo each other."""
    if not names:
        return set()
    seeds = structural_symbols(sd)
    for state in sd.states():
        for node in state.nodes():
            if isinstance(node, nodes.Tasklet) and node.code.language is dtypes.Language.Python:
                indices = subscript_index_symbols(
                    node.code.code, node.in_connectors.keys() | node.out_connectors.keys()
                )
                seeds.update(
                    e.data.data
                    for e in state.in_edges(node)
                    if e.dst_conn in indices and not e.data.is_empty() and e.data.data in names
                )
            elif isinstance(node, nodes.MapEntry):
                # A connector other than IN_* reads a value the map range is written in
                seeds.update(
                    e.data.data
                    for e in state.in_edges(node)
                    if e.dst_conn and not e.dst_conn.startswith("IN_") and not e.data.is_empty()
                )
    symbolic_only = symbolic_scalars(sd)
    if symbolic_only:
        for edge in sd.all_interstate_edges():
            for lhs, value in edge.data.assignments.items():
                if lhs.strip() in seeds:
                    stack = [n for n in symbolic.free_symbols_and_functions(value) if n in symbolic_only]
                    while stack:
                        name = stack.pop()
                        if name not in seeds:
                            seeds.add(name)
                            stack.extend(symbolic_only[name])
    return names & seeds


def fuse_with_neighbour(states: Iterable[SDFGState]) -> None:
    """Fuse each state a demotion added into the state it leads to and the one leading to it, where legal."""
    # The fusion canonicalization runs everywhere else (``FuseStates``): one canon fuses by one rule.

    def fuse(first: SDFGState, second: SDFGState, graph: AbstractControlFlowRegion) -> bool:
        fusion = StateFusionExtended()
        fusion.setup_match(
            first.sdfg,
            graph.cfg_id,
            -1,
            {StateFusionExtended.first_state: first, StateFusionExtended.second_state: second},
            0,
            override=True,
        )
        if not fusion.can_be_applied(graph, 0, first.sdfg):
            return False
        fusion.apply(graph, first.sdfg)
        return True

    def plain(edge) -> bool:
        return edge.data.is_unconditional() and not edge.data.assignments

    for state in states:
        graph = state.parent_graph
        if state not in graph.nodes():
            continue  # fused into an earlier neighbour
        after = graph.out_edges(state)
        if len(after) == 1 and plain(after[0]) and isinstance(after[0].dst, SDFGState):
            follower = after[0].dst
            if graph.in_degree(follower) == 1 and fuse(state, follower, graph) and state not in graph.nodes():
                state = follower
        before = graph.in_edges(state)
        if len(before) == 1 and plain(before[0]) and isinstance(before[0].src, SDFGState):
            if graph.out_degree(before[0].src) == 1:
                fuse(before[0].src, state, graph)


@properties.make_properties
@transformation.explicit_cf_compatible
class DemoteNonStructuralSymbols(ppl.Pass):
    """Demote every assigned symbol that no data access, shape or iteration domain is written in to a scalar: counts,
    sums and flags are data. A symbol stays one exactly when :func:`structural_symbols` names it."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many symbols were demoted, or ``None`` when none was."""
        before = {id(state) for state in sdfg.states()}
        demoted = demote_symbols(sdfg, data_symbols)
        if demoted:
            fuse_with_neighbour([state for state in sdfg.states() if id(state) not in before])
        return demoted or None

    def report(self, pass_retval: int) -> str:
        return f"Demoted {pass_retval} non-structural symbols to scalars."


def symbol_demotes_to_transient_scalar(sdfg: SDFG, symbol_str: str, free_symbols: set[str] | None = None) -> bool:
    """Whether demoting ``symbol_str`` would produce a TRANSIENT scalar of ``sdfg``.

    False for a symbol that enters ``sdfg`` from outside -- a top-level argument (shape,
    stride or loop bound, i.e. a member of :attr:`~dace.sdfg.SDFG.free_symbols`) or a value
    bound by the parent nested-SDFG node's symbol mapping. Such a symbol has no definition
    inside ``sdfg`` to turn into a scalar assignment, so :func:`demote_symbol_to_scalar`
    needs an ``in_scalar_name`` to write into and raises without one. Callers that demote
    opportunistically test this first and leave the symbol alone.

    :param sdfg: The SDFG holding the symbol.
    :param symbol_str: Name of the symbol.
    :param free_symbols: ``sdfg.free_symbols``, when the caller already holds it for an UNMUTATED
        span. That property is uncached and re-parses every interstate assignment, so asking it per
        candidate symbol re-walks the whole SDFG per symbol. ``None`` reads it here, as before.
    :return: ``True`` if the demoted scalar would be transient.
    """
    if sdfg.parent_nsdfg_node is None:
        return symbol_str not in (sdfg.free_symbols if free_symbols is None else free_symbols)
    return symbol_str not in sdfg.parent_nsdfg_node.symbol_mapping


def structural_symbols(sdfg: SDFG) -> set[str]:
    """Every symbol :func:`symbol_carries_graph_structure` would refuse, collected in ONE scan.

    That predicate walks the whole SDFG per symbol, so a selection loop over many candidates is
    quadratic in the graph. Build this once for a span during which ``sdfg`` is NOT mutated and
    answer every candidate by membership instead.

    :param sdfg: The SDFG to scan, at the depth :func:`demote_symbol_to_scalar` rewrites (this
        SDFG's own blocks, not the bodies of nested SDFGs).
    :return: Names with a structural (non-tasklet) use.
    """
    found = StructuralSymbols()
    extend_structural_symbols(sdfg, found)
    return found.names


def data_symbols(sd: SDFG) -> list[str]:
    """The symbols ``sd`` assigns: the candidates canonicalization demotes unless they are structural."""
    return assigned_symbols(sd)


def subscript_index_symbols(code: ast.AST | list[ast.AST], containers: Container[str]) -> set[str]:
    """The names an index of a subscript into one of ``containers`` is written in: ``k`` in ``A[k, i] > 0``.

    Such a name selects the element a data access reads, wherever the access is written -- a branch condition, an
    interstate edge or a tasklet's own subscript of a connector -- so it is a data-access symbol.
    """
    names: set[str] = set()
    for tree in code if isinstance(code, list) else [code]:
        if isinstance(tree, str):  # C++ has no AST here: every name of the text may index
            names.update(re.findall(r"[A-Za-z_]\w*", tree))
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in containers:
                names.update(n.id for n in ast.walk(node.slice) if isinstance(n, ast.Name))
    return names


def loop_domain_symbols(loop: LoopRegion) -> set[str]:
    """The symbols ``loop``'s iteration domain is written in: its variable and its init, condition and update."""
    names = {str(loop.loop_variable)} if loop.loop_variable else set()
    for code in (loop.init_statement, loop.loop_condition, loop.update_statement):
        if code is not None:
            names.update(str(s) for s in code.get_free_symbols())
    return names


def nested_mapping_symbols(node: nodes.NestedSDFG) -> set[str]:
    """The symbols ``node`` passes into its nested SDFG under a name that is structural inside it, at any depth, or
    that the nested SDFG assigns anew: a scalar input written there would be the parent's.

    A value mapped to a name the nested SDFG only reads as data reaches it as a scalar connector instead."""
    structural = structural_symbols(node.sdfg) | assigned_symbols(node.sdfg)
    return {
        str(s)
        for inner, value in node.symbol_mapping.items()
        if inner in structural
        for s in symbolic.pystr_to_symbolic(value).free_symbols
    }


def pass_mapped_symbol_as_dataflow(state: SDFGState, node: nodes.NestedSDFG, symbol_str: str, scalar: str) -> None:
    """Rewrite every ``inner: <expr of symbol_str>`` of ``node``'s mapping, which ``symbol_str`` no longer is a symbol
    for, into a scalar in-connector ``inner`` that reads the parent's scalar ``scalar``.

    A bare ``inner: symbol_str`` reads the scalar directly. A compound value (``symbol_str + 1``) is computed by a
    tasklet into a fresh parent scalar first, since a connector carries a container, not an expression."""
    parsed = {inner: symbolic.pystr_to_symbolic(value) for inner, value in node.symbol_mapping.items()}
    mapped = {inner: expr for inner, expr in parsed.items() if symbol_str in {str(s) for s in expr.free_symbols}}
    if not mapped:
        return
    sdict = state.scope_dict()
    structural = structural_symbols(node.sdfg)
    for inner, expr in mapped.items():
        if inner in structural:
            raise NotImplementedError(
                f"Cannot demote {symbol_str}: nested SDFG {node.label} uses {inner} (mapped from {expr}) in a "
                f"shape, iteration space or data access, so it must stay a symbol."
            )
        dtype = node.sdfg.symbols[inner]
        demote_symbol_to_scalar(node.sdfg, inner, dtype, in_scalar_name=inner)
        node.sdfg.add_scalar(inner, dtype, transient=False)
        source = state.add_access(scalar)
        if sdict[node] is not None:
            state.add_edge(sdict[node], None, source, None, Memlet())
        if str(expr) == symbol_str:
            carrier, carrier_conn = source, None
            memlet = Memlet(expr=f"{scalar}[0]")
        else:
            sdfg = state.sdfg
            fresh = sdfg.add_scalar(f"{inner}_arg", dtype, transient=True, find_new_name=True)[0]
            conn = f"_in_{symbol_str}"
            code = symbolic.symstr(
                expr.xreplace({sym: symbolic.symbol(conn) for sym in expr.free_symbols if str(sym) == symbol_str})
            )
            task = state.add_tasklet(f"{inner}_arg", {conn: None}, {"__out": None}, f"__out = {code}")
            state.add_edge(source, None, task, conn, Memlet(expr=f"{scalar}[0]"))
            carrier = state.add_access(fresh)
            state.add_edge(task, "__out", carrier, None, Memlet(expr=f"{fresh}[0]"))
            carrier_conn, memlet = None, Memlet(expr=f"{fresh}[0]")
        node.add_in_connector(inner)
        state.add_edge(carrier, carrier_conn, node, inner, memlet)


def symbol_carries_graph_structure(sdfg: SDFG, symbol_str: str, structural: set[str] | None = None) -> bool:
    """Whether ``symbol_str`` is load-bearing anywhere outside tasklet code in ``sdfg``.

    A demoted symbol becomes a scalar container of the demotion dtype, so any use that
    the graph itself evaluates symbolically -- a descriptor shape or stride, a memlet
    subset, a map range, a loop's iteration domain, a nested SDFG's symbol mapping -- stops
    being expressible. Those uses
    make the symbol undemotable; a symbol read only by tasklet code (typically bound by an
    interstate-edge assignment) is free to become a scalar.

    Scanned at the same depth :func:`demote_symbol_to_scalar` rewrites: this SDFG's own
    blocks, not the bodies of nested SDFGs.

    :param sdfg: The SDFG to scan.
    :param symbol_str: Name of the symbol.
    :param structural: :func:`structural_symbols` for ``sdfg``, when the caller already holds it for
        an UNMUTATED span; answered by membership then. ``None`` runs the scan here, as before.
    :return: ``True`` if some structural use would break under demotion.
    """
    return symbol_str in (structural if structural is not None else structural_symbols(sdfg))


def wire_coefficients(state: SDFGState, node: nodes.LibraryNode, symbol_str: str, scalar_name: str) -> None:
    """Moves each coefficient property of ``node`` that reads ``symbol_str`` onto the scalar connector of the
    coefficient: ``scalar_name`` itself, or a tasklet computing the expression of it, which the caller's tasklet
    rewrite then reads the scalar in. The property is left at 1, the identity of both ways the node reads a wired
    scalar (it replaces the property, or multiplies it)."""
    for connector, attr in node.coefficient_properties.items():
        prop, value = next((p, v) for p, v in node.properties() if p.attr_name == attr)
        expr = symbolic.pystr_to_symbolic(value)
        if symbol_str not in {str(sym) for sym in expr.free_symbols}:
            continue
        prop.__set__(node, 1)
        wired = next(iter(state.in_edges_by_connector(node, connector)), None)
        if wired is not None and connector not in node.composed_coefficients:
            continue  # the wired scalar replaces the property: it was dead
        if wired is None:
            node.add_coefficient_connector(connector)
        if wired is None and str(expr) == symbol_str:
            access = state.add_access(scalar_name)
            state.add_edge(access, None, node, connector, Memlet(expr=f"{scalar_name}[0]"))
            scope = state.scope_dict()[node]
            if scope is not None:
                state.add_edge(scope, None, access, None, Memlet())
            continue
        # The expansions multiply the coefficient with the operands: it has their element type
        result = next(e for e in state.out_edges(node) if not e.data.is_empty())
        dtype = state.sdfg.arrays[result.data.data].dtype.base_type
        scale, desc = state.sdfg.add_scalar(f"__scale{connector}", dtype, transient=True, find_new_name=True)
        code = f"__out = {expr} * __w" if wired else f"__out = {expr}"
        tasklet = state.add_tasklet(f"{attr}_value", {"__w": None} if wired else {}, {"__out": None}, code)
        if wired:
            state.remove_edge(wired)
            state.add_edge(wired.src, wired.src_conn, tasklet, "__w", wired.data)
        access = state.add_access(scale)
        state.add_edge(tasklet, "__out", access, None, Memlet(scale))
        state.add_edge(access, None, node, connector, Memlet(scale))


def demote_symbol_to_scalar(
    sdfg: SDFG,
    symbol_str: str,
    default_type: dtypes.typeclass | None = None,
    in_scalar_name: str | None = None,
    free_symbols: set[str] | None = None,
) -> None:
    # ``free_symbols``: ``sdfg.free_symbols`` when the caller already holds it; see
    # :func:`symbol_demotes_to_transient_scalar`.
    if default_type is None:
        default_type = dtypes.int32

    # If assignment is to symbol_str, append it to last scalar before
    if symbol_str in sdfg.symbols:
        sym_dtype = sdfg.symbols[symbol_str]
    else:
        warnings.warn(f"Symbol {symbol_str} not in the symbols of {sdfg.label}, using the default type {default_type}")
        sym_dtype = default_type

    # If top-level and in free symbols
    # Or not top-level and in symbol mapping need to make it non transient
    is_transient = symbol_demotes_to_transient_scalar(sdfg, symbol_str, free_symbols=free_symbols)

    if is_transient is False:
        if in_scalar_name is None:
            raise Exception(
                "Scalar to symbol demotion only works if the resulting scalar would be transient or an input scalar name is provided"
            )

    if symbol_str in sdfg.symbols:
        sdfg.remove_symbol(symbol_str)

    if is_transient is True:
        sdfg.add_scalar(name=symbol_str, dtype=sym_dtype, storage=dtypes.StorageType.Register, transient=is_transient)
        scalar_name = symbol_str
    else:
        scalar_name = in_scalar_name

    for g in sdfg.states():
        for n in g.nodes():
            if isinstance(n, nodes.LibraryNode):
                wire_coefficients(g, n, symbol_str, scalar_name)

    # For any tasklet that uses the symbol - make an access node to the scalar and connect through the in connector
    # 1. Replace all symbols of name appearing
    # 2.1 If symbol <- expr in any interstate edge
    # 2.2 Add a new state before edge.dst, and add assignment to the scalar

    # 1
    # Replace all code in tasklets and access nodes
    for g in sdfg.states():
        # Once per state, not per match: the mutations below clear the scope-dict cache, and no
        # lookup here is of a node they touch. Lazy, so a state with no match is never walked.
        sdict = None
        for n in g.nodes():
            if isinstance(n, nodes.Tasklet):
                assert isinstance(g, SDFGState)
                if tutil.tasklet_has_symbol(n, symbol_str):
                    # 2. If used in tasklet try to replace symbol name with an in connector and add an access to the scalar
                    # Sanity check no tasklet should assign to a symbol. Read off the statements, not
                    # off a ``" = "`` split of the source: a body need not be a single assignment, or
                    # any assignment at all -- a C++ guard tasklet is ``if (s > 0) { std::abort(); }``
                    # and splitting that crashed here instead of checking anything.
                    assert not tutil.tasklet_assigns_name(n, symbol_str)
                    assert symbol_str != "True"
                    assert symbol_str != "False"
                    # Token replacement over the whole body, in every language: a C++ guard such as
                    # ``if (s > 0) { std::abort(); }`` must be rewritten too, and a Python body must
                    # keep its expression as written -- the sympy path reorders it (``a - s`` into
                    # ``-s + a``) and changes the rounding of anything with three or more terms.
                    tutil.tasklet_replace_code(n, {symbol_str: f"_in_{symbol_str}"}, py_only=False, use_sym_expr=False)
                    n.add_in_connector(f"_in_{symbol_str}")
                    if sdict is None:
                        sdict = g.scope_dict()
                    access = g.add_access(scalar_name)
                    g.add_edge(access, None, n, f"_in_{symbol_str}", Memlet(expr=f"{scalar_name}[0]"))
                    # If parent scope is not None add a dependency edge to it
                    if sdict[n] is not None:
                        g.add_edge(sdict[n], None, access, None, Memlet())
            elif isinstance(n, nodes.NestedSDFG):
                pass_mapped_symbol_as_dataflow(g, n, symbol_str, scalar_name)

    # 2
    # Snapshot, since the writes add edges. Each write goes on its OWN edge: ``add_state_before`` moves every
    # in-edge of ``e.dst``, so a join ran every branch's write on every path and the last one won.
    for e in list(sdfg.all_interstate_edges()):
        matching_assignments = {(k, v) for k, v in e.data.assignments.items() if k.strip() == symbol_str}
        if len(matching_assignments) > 0:
            cfg = e.dst.parent_graph
            state = cfg.add_state(label=f"_{e.dst}_sym_assign")
            cfg.remove_edge(e)
            cfg.add_edge(e.src, state, e.data)
            cfg.add_edge(state, e.dst, InterstateEdge())
            # Go through all matching assignments
            # Add symbols etc. as necessary
            for k, v in matching_assignments:
                del e.data.assignments[k]
                symbol_str = k.strip()
                if symbol_str in state.sdfg.symbols:
                    state.sdfg.remove_symbol(symbol_str)
                if symbol_str not in state.sdfg.arrays:
                    state.sdfg.add_scalar(
                        name=symbol_str,
                        dtype=sym_dtype,
                        storage=dtypes.StorageType.Register,
                        transient=is_transient,
                    )
                cutil.generate_assignment_as_tasklet_in_state(state, k, v)
