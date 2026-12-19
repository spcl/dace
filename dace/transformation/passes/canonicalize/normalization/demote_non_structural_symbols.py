# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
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
from dace import SDFG, InterstateEdge, dtypes, properties, symbolic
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
            for value in iedge.data.assignments.values():
                found.names.update(subscript_index_symbols(ast.parse(value), sd.arrays))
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
                found.names.update(str(s) for s in node.free_symbols)
            elif isinstance(node, nodes.Tasklet) and node not in found.tasklets:
                found.tasklets.add(node)
                if node.code.language is dtypes.Language.Python:
                    connectors = node.in_connectors.keys() | node.out_connectors.keys()
                    found.names.update(subscript_index_symbols(node.code.code, connectors))
        for edge in state.edges():
            if edge not in found.edges:
                found.edges.add(edge)
                found.names.update(str(s) for s in edge.data.free_symbols)


def is_boolean_value(sd: SDFG, value: ast.expr, connectors: dict[str, bool] | None = None) -> bool:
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
        if connectors is not None and value.id in connectors:
            return connectors[value.id]
        return value.id in sd.arrays and sd.arrays[value.id].dtype == dtypes.bool
    return False


def is_boolean_symbol(sd: SDFG, name: str) -> bool:
    """Whether ``name`` is declared ``bool``, or every value ``sd``'s interstate edges assign it is boolean."""
    if sd.symbols[name] == dtypes.bool:
        return True
    values = [
        ast.parse(edge.data.assignments[name], mode="eval").body
        for edge in sd.all_interstate_edges()
        if name in edge.data.assignments
    ]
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
        for name in candidates(sd):
            if name not in sd.symbols or (not booleans and is_boolean_symbol(sd, name)):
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
            # ``free_syms`` stays valid: the demoted symbol was defined inside ``sd``, so it was
            # never free, and replacing its reads by a scalar frees no other candidate.
    return demoted


def assigned_symbols(sd: SDFG) -> OrderedSet[str]:
    """Every symbol ``sd``'s own interstate edges assign, in insertion order (the demotion adds arrays to ``sd``)."""
    return OrderedSet(name.strip() for edge in sd.all_interstate_edges() for name in edge.data.assignments)


def loop_carried_symbols(sd: SDFG, fresh_only: bool = False) -> OrderedSet[str]:
    """Every symbol a loop body of ``sd`` assigns, or with ``fresh_only`` only those it does not update from
    themselves (``count := count + 1``, or through the symbols the same loop assigns on the way:
    ``count_0 := count + 1; count := count_0``)."""
    carried: OrderedSet[str] = OrderedSet()
    for loop in sd.all_control_flow_regions(recursive=True):
        if not isinstance(loop, LoopRegion):
            continue
        reads: dict[str, set[str]] = {}
        for edge in loop.all_interstate_edges():
            for name, value in edge.data.assignments.items():
                reads.setdefault(name.strip(), set()).update(symbolic.free_symbols_and_functions(value))
        # A symbol a body assigns afresh each iteration (``idx := a[i]``) carries nothing either, but it keeps
        # ``LoopToMap`` from the loop; as a scalar it is per-iteration data.
        for name in reads:
            if not (fresh_only and updates_itself(name, reads)):
                carried.add(name)
    return carried


def updates_itself(name: str, reads: dict[str, set[str]]) -> bool:
    """Whether ``name`` reads itself through the symbols ``reads`` maps to what their assignments read."""
    seen: set[str] = set()
    frontier = set(reads[name])
    while frontier:
        current = frontier.pop()
        if current == name:
            return True
        if current in reads and current not in seen:
            seen.add(current)
            frontier |= reads[current]
    return False


def loop_carried_scalars(sd: SDFG, names: set[str]) -> set[str]:
    """The candidates in ``names`` whose updates in a loop read back through their own promoted definitions."""
    reads: dict[str, set[str]] = {}
    for state in sd.states():
        region = state.parent_graph
        while region is not None and not isinstance(region, LoopRegion):
            region = region.parent_graph
        if region is None:
            continue
        for node in state.data_nodes():
            if node.data not in names or not is_written(state, node) or state.in_degree(node) != 1:
                continue
            source = state.in_edges(node)[0].src
            if isinstance(source, nodes.AccessNode):
                found = {source.data}
            elif isinstance(source, nodes.Tasklet):
                conns = {e.dst_conn: e.src.data for e in state.in_edges(source) if isinstance(e.src, nodes.AccessNode)}
                code = source.code.as_string
                names_in_code = (
                    tutil.python_names(code)
                    if source.code.language is dtypes.Language.Python
                    else set(re.findall(r"[A-Za-z_]\w*", code))
                )
                found = {conns.get(name, name) for name in names_in_code}
            else:
                continue
            reads.setdefault(node.data, set()).update(found)
    for loop in sd.all_control_flow_regions(recursive=True):
        if not isinstance(loop, LoopRegion):
            continue
        for edge in loop.all_interstate_edges():
            for lhs, value in edge.data.assignments.items():
                reads.setdefault(lhs.strip(), set()).update(str(s) for s in symbolic.free_symbols_and_functions(value))
    carried: set[str] = set()
    for name in names:
        seen: set[str] = set()
        frontier = set(reads.get(name, ()))
        while frontier:
            current = frontier.pop()
            if current == name:
                carried.add(name)
                break
            if current in reads and current not in seen:
                seen.add(current)
                frontier |= reads[current]
    return carried


def promotion_demotes(sd: SDFG, names: set[str]) -> set[str]:
    """The candidates in ``names`` whose non-boolean, non-structural loop-carried promoted symbols would immediately demote."""
    carried = loop_carried_scalars(sd, names)
    if not carried:
        return set()
    structural = structural_symbols(sd)
    for state in sd.states():
        for node in state.nodes():
            if isinstance(node, nodes.Tasklet) and node.code.language is dtypes.Language.Python:
                indices = subscript_index_symbols(
                    node.code.code, node.in_connectors.keys() | node.out_connectors.keys()
                )
                for edge in state.in_edges(node):
                    if isinstance(edge.src, nodes.AccessNode) and edge.src.data in carried and edge.dst_conn in indices:
                        structural.add(edge.src.data)
    skipped: set[str] = set()
    for name in carried:
        if name in structural or not symbol_demotes_to_transient_scalar(sd, name):
            continue
        if sd.arrays[name].dtype == dtypes.bool:
            continue
        values: list[bool] = []
        for state in sd.states():
            for node in state.data_nodes():
                if node.data != name or not is_written(state, node):
                    continue
                source = state.in_edges(node)[0].src if state.in_degree(node) == 1 else None
                if isinstance(source, nodes.AccessNode):
                    values.append(
                        sd.arrays.get(source.data) is not None and sd.arrays[source.data].dtype == dtypes.bool
                    )
                else:
                    stmt = tutil.tasklet_assignment(source) if isinstance(source, nodes.Tasklet) else None
                    conns = (
                        {
                            e.dst_conn: sd.arrays[e.src.data].dtype == dtypes.bool
                            for e in state.in_edges(source)
                            if isinstance(e.src, nodes.AccessNode)
                        }
                        if isinstance(source, nodes.Tasklet)
                        else {}
                    )
                    values.append(stmt is not None and is_boolean_value(sd, stmt.value, conns))
        for edge in sd.all_interstate_edges():
            for lhs, rhs in edge.data.assignments.items():
                if lhs.strip() == name:
                    values.append(is_boolean_value(sd, ast.parse(rhs, mode="eval").body))
        if not (values and all(values)):
            skipped.add(name)
    return skipped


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
    """Demote every non-boolean symbol a loop updates from itself and no iteration domain or data access is written in to a scalar; a symbol assigned once stays a s."""

    CATEGORY: str = "Canonicalization"

    fresh_only = properties.Property(
        dtype=bool,
        default=False,
        desc="Demote only the symbols a loop assigns afresh each iteration: one it updates from itself stays a"
        " symbol, which is the carried state a scan lifts.",
    )

    def __init__(self, fresh_only: bool = False):
        super().__init__()
        self.fresh_only = fresh_only

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many symbols were demoted, or ``None`` when none was."""
        before = {id(state) for state in sdfg.states()}
        demoted = demote_symbols(sdfg, lambda sd: loop_carried_symbols(sd, self.fresh_only))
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
    structural: set[str] = set()
    for desc in sdfg.arrays.values():
        structural.update(str(s) for s in desc.free_symbols)
    for cfr in sdfg.all_control_flow_regions():
        if isinstance(cfr, LoopRegion):
            structural.update(loop_domain_symbols(cfr))
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.MapEntry):
                structural.update(str(s) for s in node.map.range.free_symbols)
            elif isinstance(node, nodes.NestedSDFG):
                structural.update(nested_mapping_symbols(node))
            elif isinstance(node, nodes.LibraryNode):
                # A library node reads its properties' symbols (a BLAS alpha), which a demotion cannot rewrite
                structural.update(str(s) for s in node.free_symbols)
            if isinstance(node, nodes.Tasklet) and node.code.language is dtypes.Language.Python:
                structural.update(
                    subscript_index_symbols(node.code.code, node.in_connectors.keys() | node.out_connectors.keys())
                )
        for edge in state.edges():
            structural.update(str(s) for s in edge.data.free_symbols)
    reads: dict[str, set[str]] = {}
    for edge in sdfg.all_interstate_edges():
        structural.update(subscript_index_symbols(edge.data.condition.code, sdfg.arrays))
        for lhs, value in edge.data.assignments.items():
            structural.update(subscript_index_symbols(ast.parse(value), sdfg.arrays))
            reads.setdefault(lhs.strip(), set()).update(str(s) for s in symbolic.free_symbols_and_functions(value))
    stack = [name for name in structural if name in reads]
    while stack:
        for name in reads[stack.pop()]:
            if name not in structural:
                structural.add(name)
                if name in reads:
                    stack.append(name)
    for block in sdfg.all_control_flow_blocks():
        if isinstance(block, (LoopRegion, ConditionalBlock)):
            for code in block.get_meta_codeblocks():
                structural.update(subscript_index_symbols(code.code, sdfg.arrays))
    return structural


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
    """The symbols ``node`` passes into its nested SDFG, which reads them as symbols."""
    return {str(s) for value in node.symbol_mapping.values() for s in symbolic.pystr_to_symbolic(value).free_symbols}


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
