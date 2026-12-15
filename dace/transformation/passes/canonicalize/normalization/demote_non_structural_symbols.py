# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Demote loop-carried non-structural symbols to scalars."""

import ast
import dataclasses
from collections.abc import Callable, Iterable
from typing import Any

from dace import SDFG, InterstateEdge, dtypes, properties, symbolic
from dace.memlet import Memlet
from dace.ordered import OrderedSet
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import AbstractControlFlowRegion, ConditionalBlock, LoopRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.interstate import StateFusionExtended


@dataclasses.dataclass(slots=True)
class StructuralSymbols:
    """:func:`~dace.sdfg.utils.structural_symbols` of one SDFG, kept current across add-only rewrites."""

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
                found.names.update(sdutil.loop_domain_symbols(region))
            if isinstance(region, (LoopRegion, ConditionalBlock)):
                for code in region.get_meta_codeblocks():
                    found.names.update(sdutil.subscript_index_symbols(code.code, sd.arrays))
    for iedge in sd.all_interstate_edges():
        if iedge.data not in found.interstate:
            found.interstate.add(iedge.data)
            found.names.update(sdutil.subscript_index_symbols(iedge.data.condition.code, sd.arrays))
            for value in iedge.data.assignments.values():
                found.names.update(sdutil.subscript_index_symbols(ast.parse(value), sd.arrays))
    for state in sd.states():
        for node in state.nodes():
            if isinstance(node, nodes.MapEntry) and node not in found.map_entries:
                found.map_entries.add(node)
                found.names.update(str(s) for s in node.map.range.free_symbols)
            elif isinstance(node, nodes.NestedSDFG) and node not in found.nested:
                found.nested.add(node)
                found.names.update(sdutil.nested_mapping_symbols(node))
            elif isinstance(node, nodes.LibraryNode) and node not in found.library_nodes:
                found.library_nodes.add(node)
                found.names.update(str(s) for s in node.free_symbols)
            elif isinstance(node, nodes.Tasklet) and node not in found.tasklets:
                found.tasklets.add(node)
                if node.code.language is dtypes.Language.Python:
                    connectors = node.in_connectors.keys() | node.out_connectors.keys()
                    found.names.update(sdutil.subscript_index_symbols(node.code.code, connectors))
        for edge in state.edges():
            if edge not in found.edges:
                found.edges.add(edge)
                found.names.update(str(s) for s in edge.data.free_symbols)


def is_boolean_symbol(sd: SDFG, name: str) -> bool:
    """Whether ``name`` is declared ``bool``, or every value ``sd``'s interstate edges assign it is boolean: a comparison, a ``not``/``and``/``or``, a ``True``/``False`` literal, or a read of a ``bool`` array or scalar."""
    if sd.symbols[name] == dtypes.bool:
        return True

    def boolean(value: ast.expr) -> bool:
        if isinstance(value, (ast.Compare, ast.BoolOp)):
            return True
        if isinstance(value, ast.UnaryOp):
            return isinstance(value.op, ast.Not)
        if isinstance(value, ast.Constant):
            return isinstance(value.value, bool)
        if isinstance(value, ast.Subscript):
            value = value.value
        return isinstance(value, ast.Name) and value.id in sd.arrays and sd.arrays[value.id].dtype == dtypes.bool

    values = [
        ast.parse(edge.data.assignments[name], mode="eval").body
        for edge in sd.all_interstate_edges()
        if name in edge.data.assignments
    ]
    return bool(values) and all(boolean(value) for value in values)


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
            if sdutil.symbol_carries_graph_structure(sd, name, structural=structural.names):
                continue
            if free_syms is None:
                # Consulted only for a top-level SDFG; a nested one reads its parent's mapping.
                free_syms = sd.free_symbols if sd.parent_nsdfg_node is None else set()
            if not sdutil.symbol_demotes_to_transient_scalar(sd, name, free_symbols=free_syms):
                continue
            # The symbol's OWN dtype: the arrays it reads carry it, and every consumer already
            # reads the symbol at the type it was declared with.
            sdutil.demote_symbol_to_scalar(sd, name, sd.symbols[name], None, free_symbols=free_syms)
            demoted += 1
            structural_stale = True
            # ``free_syms`` stays valid: the demoted symbol was defined inside ``sd``, so it was
            # never free, and replacing its reads by a scalar frees no other candidate.
    return demoted


def assigned_symbols(sd: SDFG) -> OrderedSet[str]:
    """Every symbol ``sd``'s own interstate edges assign, in insertion order (the demotion adds arrays to ``sd``)."""
    return OrderedSet(name.strip() for edge in sd.all_interstate_edges() for name in edge.data.assignments)


def loop_carried_symbols(sd: SDFG) -> OrderedSet[str]:
    """Every symbol a loop body of ``sd`` updates from itself: ``count := count + 1``, or through the symbols the same loop assigns on the way (``count_0 := count + 1; count := count_0``)."""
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
        carried.update(reads)
        for name in reads:
            seen: set[str] = set()
            frontier = set(reads[name])
            while frontier:
                current = frontier.pop()
                if current == name:
                    carried.add(name)
                    break
                if current in reads and current not in seen:
                    seen.add(current)
                    frontier |= reads[current]
    return carried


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

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many symbols were demoted, or ``None`` when none was."""
        before = {id(state) for state in sdfg.states()}
        demoted = demote_symbols(sdfg, loop_carried_symbols)
        if demoted:
            fuse_with_neighbour([state for state in sdfg.states() if id(state) not in before])
        return demoted or None

    def report(self, pass_retval: int) -> str:
        return f"Demoted {pass_retval} non-structural symbols to scalars."
