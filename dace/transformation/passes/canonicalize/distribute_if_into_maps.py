# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Move a conditional whose branches hold only maps into those maps, so fusion joins them with the maps beside it."""

from dataclasses import replace
from typing import Any

from dace import memlet as mm
from dace import sdfg as sd
from dace.ordered import OrderedSet
from dace.sdfg.nodes import MapEntry
from dace.sdfg.propagation import propagate_memlets_state
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.interstate.move_if_into_map import (
    GuardMatch,
    MoveIfIntoMap,
    declare_guard_names,
    descriptor_symbols,
    names_read,
    sibling_maps,
    single_body_nsdfg,
    wrap_in_condition,
)
from dace.transformation.interstate.state_fusion import keep_start_block
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR


def map_chain(region: ControlFlowRegion) -> list[SDFGState] | None:
    """The states of ``region`` in order when it is a chain of plain edges and every state that is not empty holds only
    sibling maps and access nodes."""
    states = [b for b in region.nodes() if isinstance(b, SDFGState)]
    if len(states) != len(region.nodes()) or len(region.edges()) != len(states) - 1:
        return None
    if any(not e.data.is_unconditional() or e.data.assignments for e in region.edges()):
        return None
    order = [region.start_block]
    while region.out_degree(order[-1]) == 1:
        order.append(region.out_edges(order[-1])[0].dst)
    if len(order) != len(states):
        return None
    full = [s for s in order if not s.is_empty()]
    if not full or any(sibling_maps(s) is None for s in full):
        return None
    return full


def condition_footprint(
    enclosing: sd.SDFG, condition: str, region: ConditionalBlock, state: SDFGState
) -> GuardMatch | None:
    """What ``condition`` reads, when every iteration of the region's maps sees one value of it: the region writes
    nothing it reads, and each symbol it reads is the SDFG's (not a scope's)."""
    reads, symbols = names_read(condition, enclosing.arrays)
    symbols |= descriptor_symbols(enclosing.arrays, reads)
    written = {n.data for s in region.states() for n in s.data_nodes() if s.in_degree(n) > 0}
    if (reads | symbols) & written or not symbols <= enclosing.symbols.keys():
        return None
    return GuardMatch(enclosing, state, [], reads, set(), set(), symbols)


def guard_maps(match: GuardMatch, label: str, condition: str, states: list[SDFGState]) -> None:
    """Moves ``if condition`` into the body of every map of ``states``; what the bodies write becomes dynamic."""
    for state in states:
        for entry in sibling_maps(state):
            nsdfg = single_body_nsdfg(state, entry)
            NormalizeWCR().normalize_nested_node(state, nsdfg)
            declare_guard_names(match, nsdfg)
            moved = wrap_in_condition(nsdfg.sdfg, label, condition)
            nsdfg.sdfg.add_node(moved, is_start_block=True, ensure_unique_name=True)
            for name in sorted(match.reads):
                nsdfg.add_in_connector(name)
                memlet = mm.Memlet.from_array(name, match.enclosing.arrays[name])
                state.add_memlet_path(state.add_read(name), entry, nsdfg, memlet=memlet, dst_conn=name)
            # A false condition writes nothing: the old values stay, which the producers before must see
            for out in state.out_edges(nsdfg):
                for edge in state.memlet_path(out):
                    edge.data.dynamic = True
        # Each iteration's own elements, not the whole containers nesting the body bound: fusion reads them per element
        propagate_memlets_state(state.sdfg, state)


def touched(state: SDFGState, entry: MapEntry) -> set[str]:
    """The containers the map of ``entry`` reads or writes."""
    edges = (*state.in_edges(entry), *state.out_edges(state.exit_node(entry)))
    return {e.data.data for e in edges if not e.data.is_empty()}


def ancestors(region: ControlFlowRegion, block: ControlFlowBlock) -> OrderedSet[ControlFlowBlock]:
    """The blocks of ``region`` with a path to ``block``, ``block`` included."""
    found, pending = OrderedSet([block]), [block]
    while pending:
        for edge in region.in_edges(pending.pop()):
            if edge.src not in found:
                found.add(edge.src)
                pending.append(edge.src)
    return found


def before_condition(cb: ConditionalBlock) -> OrderedSet[ControlFlowBlock]:
    """The blocks beside ``cb`` (:func:`beside_branch`) that run before an interstate edge assigns a symbol its condition reads:
    the condition has no value there, so its guarded maps cannot move up to fuse with them (a scatter's conflict count,
    read off the fill beside it)."""
    reads = OrderedSet(str(s) for c, branch in cb.branches if c is not None for s in c.get_free_symbols())
    excluded: OrderedSet[ControlFlowBlock] = OrderedSet()
    block: ControlFlowBlock = cb
    while True:
        region = block.parent_graph
        upstream = ancestors(region, block)
        for edge in region.edges():
            if edge.dst in upstream and not reads.isdisjoint(edge.data.assignments.keys()):
                excluded.update(ancestors(region, edge.src))
        owner = region.parent_graph
        if not isinstance(owner, ConditionalBlock):
            return excluded
        block = owner


def has_neighbour(cb: ConditionalBlock, states: list[SDFGState]) -> bool:
    """Whether a state beside ``cb`` (:func:`beside_branch`), and not before its condition (:func:`before_condition`), holds a
    top-level map over the range of a branch map that touches a container the branch map touches: moving the condition
    in pays only when the guarded map can then fuse with it."""
    # WHY: lazy import for the real cycle guards <-> distribute_if_into_maps
    # (guards.sink_guards_to_maps needs DistributeIfIntoMaps; this refusal needs guards.beside_branch).
    from dace.transformation.passes.canonicalize.guards import beside_branch

    branch = [(s, me) for s in states for me in sibling_maps(s)]
    excluded = before_condition(cb)
    for st in beside_branch(cb):
        if st in excluded:
            continue
        for n in st.nodes():
            if not isinstance(n, MapEntry) or st.entry_node(n) is not None:
                continue
            if any(n.map.range == me.map.range and touched(st, n) & touched(s, me) for s, me in branch):
                return True
    return False


def guarded_chains(cb: ConditionalBlock) -> list[tuple[str, list[SDFGState], GuardMatch]] | None:
    """Per branch of ``if c: A`` or ``if c: A else: B``, the condition under which it runs, its map states and the
    condition's footprint; ``None`` when a branch is not a chain of map states or reads a value the branches change."""
    if len(cb.branches) not in (1, 2) or cb.branches[0][0] is None:
        return None
    if len(cb.branches) == 2 and cb.branches[1][0] is not None:
        return None
    condition = cb.branches[0][0].as_string
    found = []
    for i, (branch_condition, region) in enumerate(cb.branches):
        states = map_chain(region)
        if states is None:
            return None
        # ``B``'s guard is read after ``A`` ran: neither may change what the condition reads
        match = condition_footprint(cb.sdfg, condition, cb, states[0])
        if match is None:
            return None
        found.append((condition if i == 0 else f"not ({condition})", states, match))
    if not has_neighbour(cb, [s for f in found for s in f[1]]):
        return None
    return found


@transformation.explicit_cf_compatible
class DistributeIfIntoMaps(ppl.Pass):
    """
    Moves a conditional whose branches hold only maps into those maps, innermost first:
    ``if c: { map A; if d: map B } else: map C`` becomes ``map A'; map B'; map C'`` whose bodies are
    ``if c``, ``if c and d`` (two nested guards) and ``if not (c)``.

    The guarded maps then sit beside the maps before the conditional, which fusion joins with them (velocity_tendencies'
    ``ldeepatmo`` and ``ddt_vn_cor_associated`` arms). Each map re-evaluates the condition per iteration, which yields
    one value as long as no branch writes what it reads, which is refused; the CPU and GPU specializations hoist the
    invariant guard again (``hoist_invariant_guards``).
    """

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.CFG

    def apply_pass(self, sdfg: sd.SDFG, pipeline_results: dict[str, Any]) -> int | None:
        moved = 0
        # Innermost first: a moved inner conditional leaves its branch a chain of map states for the outer one
        while True:
            for cb in reversed(list(sdfg.all_control_flow_regions(recursive=True))):
                if isinstance(cb, ConditionalBlock) and self.distribute(cb):
                    moved += 1
                    break
            else:
                return moved or None

    @staticmethod
    def distribute(cb: ConditionalBlock) -> bool:
        """Replace ``cb`` by the guarded map states of its branches, in order; whether it moved."""
        # WHY: lazy import for the real cycle guards <-> distribute_if_into_maps
        # (guards.sink_guards_to_maps needs DistributeIfIntoMaps; this check needs guards.merge_match).
        from dace.transformation.passes.canonicalize.guards import merge_match

        # An if/else of two same-range maps row 5 merges into one selecting map, which fuses whole
        if merge_match(cb.sdfg, cb, set(cb.sdfg.arrays)) is not None:
            return False
        found = guarded_chains(cb)
        if found is None:
            return False
        for condition, states, match in found:
            for state in states:
                if not all(MoveIfIntoMap.fits(replace(match, branch_state=state), me) for me in sibling_maps(state)):
                    return False
        parent = cb.parent_graph
        in_edges, out_edges = list(parent.in_edges(cb)), list(parent.out_edges(cb))
        is_start = parent.start_block is cb
        chain: list[SDFGState] = []
        for condition, states, match in found:
            guard_maps(match, cb.label, condition, states)
            for state in states:
                state.parent_graph.remove_node(state)
                parent.add_node(state, ensure_unique_name=True)
                chain.append(state)
        for a, b in zip(chain, chain[1:]):
            parent.add_edge(a, b, InterstateEdge())
        for e in in_edges:
            parent.add_edge(e.src, chain[0], e.data)
        for e in out_edges:
            parent.add_edge(chain[-1], e.dst, e.data)
        parent.remove_node(cb)
        if is_start:
            keep_start_block(parent, chain[0])
        return True
