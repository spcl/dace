# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Transformation that pushes a conditional block through one level of map nesting.

``map i: { guard; if c: { map j: body } }`` becomes ``map i: { map j: { guard; if c: body } }``, so the two maps become
neighbours that fusion and ``MapCollapse`` can combine. The guard is everything that computes ``c``: a linear chain of
states that only write transients the condition reads (``if_cond = levmask[i]``) and the interstate assignments on its
edges.
"""

import copy
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from dace import memlet as mm
from dace import sdfg as sd
from dace import symbolic
from dace.data import Data
from dace.properties import CodeBlock
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import SubgraphView
from dace.sdfg.nodes import AccessNode, MapEntry, NestedSDFG, Tasklet
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, SDFGState
from dace.transformation import helpers as xfh
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.interstate.state_fusion import keep_start_block
from dace.transformation.passes.normalize_wcr import NormalizeWCR


@dataclass(slots=True)
class GuardMatch:
    """What :class:`MoveIfIntoMap` moves: the guard chain and the names it reads, writes and assigns."""

    enclosing: sd.SDFG
    branch_state: SDFGState
    chain: list[SDFGState]
    reads: set[str]
    locals: set[str]
    assigned: set[str]
    symbols: set[str]


def single_meaningful_state(region: ControlFlowRegion) -> SDFGState | None:
    """The one non-empty state of ``region`` when every other block is an empty state joined by plain edges."""
    if any(not isinstance(b, SDFGState) for b in region.nodes()):
        return None
    if any(not e.data.is_unconditional() or e.data.assignments for e in region.edges()):
        return None
    non_empty = [s for s in region.nodes() if not s.is_empty()]
    return non_empty[0] if len(non_empty) == 1 else None


def sibling_maps(state: SDFGState) -> list[MapEntry] | None:
    """The top-level maps of ``state`` when everything else at the top level is an access node, else ``None``. A copy
    between two access nodes is no map, and would run unguarded."""
    scope = state.scope_dict()
    top = [n for n in state.nodes() if scope[n] is None]
    entries = [n for n in top if isinstance(n, MapEntry)]
    exits = {state.exit_node(me) for me in entries}
    if not entries or any(not isinstance(n, AccessNode) for n in top if n not in exits and n not in entries):
        return None
    if any(isinstance(e.src, AccessNode) and isinstance(e.dst, AccessNode) for e in state.edges()):
        return None
    if any(all(isinstance(n, AccessNode) for n in state.all_nodes_between(me, state.exit_node(me))) for me in entries):
        return None
    return entries


def guard_chain(enclosing: sd.SDFG, cond_block: ConditionalBlock) -> list[SDFGState] | None:
    """The linear chain of states from the region entry to ``cond_block``, joined by unconditional edges."""
    chain: list[SDFGState] = []
    block = cond_block
    while enclosing.in_degree(block) == 1:
        edge = enclosing.in_edges(block)[0]
        pred = edge.src
        if not isinstance(pred, SDFGState) or enclosing.out_degree(pred) != 1 or not edge.data.is_unconditional():
            return None
        if any(not isinstance(n, (AccessNode, Tasklet)) for n in pred.nodes()):
            return None
        chain.insert(0, pred)
        block = pred
    return chain if enclosing.in_degree(block) == 0 else None


def single_body_nsdfg(state: SDFGState, entry: MapEntry) -> NestedSDFG:
    """The nested SDFG that forms the whole body of ``entry``; nests the body first if it is not one already."""
    body = list(state.all_nodes_between(entry, state.exit_node(entry)))
    code = [n for n in body if not isinstance(n, AccessNode)]
    if len(code) == 1 and isinstance(code[0], NestedSDFG):
        return code[0]
    return xfh.nest_state_subgraph(state.sdfg, state, SubgraphView(state, body))


@transformation.explicit_cf_compatible
class MoveIfIntoMap(transformation.MultiStateTransformation):
    """
    Pushes a single-branch conditional block, and the guard that computes its condition, into each inner map.

    Matches a map whose body is a nested SDFG holding ``guard -> ConditionalBlock(c)``, where the one branch holds one
    or more sibling top-level maps. Every inner map body becomes ``guard -> ConditionalBlock(c) -> old body``; the data
    the guard reads is piped in through the inner map, and its symbols through ``symbol_mapping``.

    Soundness: the guard sits above the inner maps, so it never reads their parameters. It is re-evaluated once per
    inner iteration and yields the value it had once per outer iteration as long as nothing in the branch writes what
    the guard reads, which is refused. The guard's transients and assigned symbols must be private to the guard, since
    they leave the outer body.

    Refused: ``else``/``elif`` branches, non-linear guard chains, guard states with anything but tasklets and access
    nodes (they would be recomputed per inner iteration), nested inner maps, and name clashes with the inner body.
    """

    cond_block = transformation.PatternNode(ConditionalBlock)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.cond_block)]

    def match(self) -> GuardMatch | None:
        """The guard to move, or ``None`` when the conditional block does not match."""
        cond_block: ConditionalBlock = self.cond_block
        if len(cond_block.branches) != 1 or cond_block.branches[0][0] is None:
            return None
        enclosing = cond_block.parent_graph
        if not isinstance(enclosing, sd.SDFG) or enclosing.parent_nsdfg_node is None:
            return None
        if enclosing.parent.entry_node(enclosing.parent_nsdfg_node) is None:
            return None
        branch_state = single_meaningful_state(cond_block.branches[0][1])
        if branch_state is None or sibling_maps(branch_state) is None:
            return None
        chain = guard_chain(enclosing, cond_block)
        if chain is None:
            return None
        trailing = set(enclosing.nodes()) - set(chain) - {cond_block}
        if any(not isinstance(b, SDFGState) or not b.is_empty() for b in trailing):
            return None
        match = guard_footprint(enclosing, cond_block, branch_state, chain)
        if not private_to_guard(match):
            return None
        return match if all(self.fits(match, me) for me in sibling_maps(branch_state)) else None

    @staticmethod
    def fits(match: GuardMatch, entry: MapEntry) -> bool:
        """Whether the guard's names can enter the body of ``entry`` without clashing with names already there."""
        state = match.branch_state
        scope = state.scope_subgraph(entry, include_entry=False, include_exit=False)
        names = {e.data.data for e in scope.edges() if e.data.data is not None}
        symbols = set(scope.free_symbols)
        for node in scope.nodes():
            if isinstance(node, NestedSDFG):
                names |= node.sdfg.arrays.keys()
                symbols |= node.sdfg.symbols.keys()
                # The moved guard reads the parent's value; a body that rebinds the name reads another
                if any(str(node.symbol_mapping.get(name, name)) != name for name in match.symbols):
                    return False
        return not (match.reads | match.locals) & names and not match.assigned & symbols

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        return self.match() is not None

    def apply(self, graph: ControlFlowRegion, sdfg: sd.SDFG):
        cond_block: ConditionalBlock = self.cond_block
        match = self.match()
        assert match is not None
        enclosing, state = match.enclosing, match.branch_state
        for entry in sibling_maps(state):
            nsdfg = single_body_nsdfg(state, entry)
            # The nest repeats a body reduction on its boundary; surface it the way NormalizeWCR does
            NormalizeWCR().normalize_nested_node(state, nsdfg)
            self.guard_inner_body(match, cond_block, nsdfg)
            for name in sorted(match.reads):
                nsdfg.add_in_connector(name)
                memlet = mm.Memlet.from_array(name, enclosing.arrays[name])
                state.add_memlet_path(state.add_read(name), entry, nsdfg, memlet=memlet, dst_conn=name)

        cond_block.branches[0][1].remove_node(state)
        enclosing.add_node(state, ensure_unique_name=True)
        for e in enclosing.out_edges(cond_block):
            enclosing.add_edge(state, e.dst, e.data)
        enclosing.remove_nodes_from([cond_block, *match.chain])
        enclosing.remove_nodes_from([b for b in enclosing.nodes() if b is not state and not enclosing.degree(b)])
        enclosing.start_block = enclosing.node_id(state)
        for name in match.locals:
            enclosing.remove_data(name, validate=False)
        for name in match.assigned & enclosing.symbols.keys():
            enclosing.remove_symbol(name)

    @staticmethod
    def guard_inner_body(match: GuardMatch, cond_block: ConditionalBlock, nsdfg: NestedSDFG) -> None:
        """Wraps the body of ``nsdfg`` in a copy of the condition, preceded by a copy of the guard chain."""
        declare_guard_names(match, nsdfg)
        inner, enclosing = nsdfg.sdfg, match.enclosing
        moved = wrap_in_condition(inner, cond_block.label, cond_block.branches[0][0].as_string)
        guard_edges = [e for s in match.chain for e in enclosing.out_edges(s)]
        if all(s.is_empty() for s in match.chain) and not any(e.data.assignments for e in guard_edges):
            inner.add_node(moved, is_start_block=True, ensure_unique_name=True)
            return
        copies = {s: copy.deepcopy(s) for s in match.chain}
        for i, s in enumerate(match.chain):
            inner.add_node(copies[s], is_start_block=i == 0, ensure_unique_name=True)
        inner.add_node(moved, ensure_unique_name=True)
        for e in guard_edges:
            dst = moved if e.dst is cond_block else copies[e.dst]
            inner.add_edge(copies[e.src], dst, InterstateEdge(assignments=dict(e.data.assignments)))


def names_read(expr: str, arrays: Mapping[str, Data]) -> tuple[set[str], set[str]]:
    """The data containers and the symbols ``expr`` reads."""
    data = symbolic.arrays(expr) | symbolic.scalars(expr, arrays)
    return data, symbolic.free_symbols_and_functions(expr) - data


def edges_read(edges: list, arrays: Mapping[str, Data]) -> tuple[set[str], set[str]]:
    """The data containers and the symbols the conditions and assignments of ``edges`` read."""
    data: set[str] = set()
    symbols: set[str] = set()
    for e in edges:
        for expr in (e.data.condition.as_string, *e.data.assignments.values()):
            expr_data, expr_symbols = names_read(expr, arrays)
            data |= expr_data
            symbols |= expr_symbols
    return data, symbols


def descriptor_symbols(arrays: Mapping[str, Data], names: Iterable[str]) -> set[str]:
    """The symbols the shapes, strides and offsets of the named containers use."""
    return {str(s) for name in names for s in arrays[name].free_symbols}


def guard_footprint(
    enclosing: sd.SDFG, cond_block: ConditionalBlock, branch_state: SDFGState, chain: list[SDFGState]
) -> GuardMatch:
    """What the guard chain and condition read, write as transients, assign and use as symbols."""
    guard_edges = [e for b in chain for e in enclosing.out_edges(b)]
    reads, symbols = names_read(cond_block.branches[0][0].as_string, enclosing.arrays)
    edge_reads, edge_symbols = edges_read(guard_edges, enclosing.arrays)
    reads |= edge_reads
    symbols |= edge_symbols
    written: set[str] = set()
    for state in chain:
        state_reads, state_writes = state.read_and_write_sets()
        reads |= state_reads
        written |= state_writes
        symbols |= state.used_symbols(all_symbols=True)
    assigned = {name for e in guard_edges for name in e.data.assignments}
    reads -= written
    symbols |= descriptor_symbols(enclosing.arrays, reads)
    return GuardMatch(enclosing, branch_state, chain, reads, written, assigned, symbols - assigned)


def private_to_guard(match: GuardMatch) -> bool:
    """Whether the guard can leave the outer body: its transients and symbols are used nowhere else, and the branch
    writes nothing it reads."""
    enclosing = match.enclosing
    body_reads, body_writes = match.branch_state.read_and_write_sets()
    outside_reads, outside_syms = outside_guard(match)
    if any(not enclosing.arrays[n].transient for n in match.locals):
        return False
    # ``declare_guard_names`` drops the parent's value of an assigned symbol, which the guard may read
    if match.assigned & enclosing.parent_nsdfg_node.symbol_mapping.keys():
        return False
    if match.locals & (body_reads | body_writes | outside_reads) or match.reads & body_writes:
        return False
    return not match.assigned & outside_syms and (match.symbols | match.assigned) <= enclosing.symbols.keys()


def outside_guard(match: GuardMatch) -> tuple[set[str], set[str]]:
    """The data read and the symbols used or assigned in the outer body outside the guard."""
    enclosing = match.enclosing
    guard_edges = [e for b in match.chain for e in enclosing.out_edges(b)]
    outside_edges = [e for e in enclosing.edges() if e not in guard_edges]
    reads, symbols = edges_read(outside_edges, enclosing.arrays)
    symbols |= {name for e in outside_edges for name in e.data.assignments}
    symbols |= match.branch_state.used_symbols(all_symbols=True)
    symbols |= descriptor_symbols(enclosing.arrays, enclosing.arrays)
    return reads, symbols


def declare_guard_names(match: GuardMatch, nsdfg: NestedSDFG) -> None:
    """Declares the guard's data and symbols in ``nsdfg``; the guard's own transients and symbols stay private."""
    inner, enclosing = nsdfg.sdfg, match.enclosing
    for name in match.reads | match.locals:
        if name not in inner.arrays:
            desc = copy.deepcopy(enclosing.arrays[name])
            desc.transient = name in match.locals
            inner.add_datadesc(name, desc)
    for name in match.symbols | match.assigned:
        if name not in inner.symbols:
            inner.add_symbol(name, enclosing.symbols[name])
    for name in match.symbols:
        nsdfg.symbol_mapping.setdefault(name, name)
    for name in match.assigned:
        nsdfg.symbol_mapping.pop(name, None)


def wrap_in_condition(inner: sd.SDFG, label: str, condition: str) -> ConditionalBlock:
    """Moves every block of ``inner`` into the one branch of a new ``if condition``, which is returned unattached."""
    body = ControlFlowRegion(label=f"{label}_body")
    blocks, edges, start = list(inner.nodes()), list(inner.edges()), inner.start_block
    inner.remove_nodes_from(blocks)
    for b in blocks:
        body.add_node(b, is_start_block=b is start)
    for e in edges:
        body.add_edge(e.src, e.dst, e.data)
    moved = ConditionalBlock(label=f"{label}_moved")
    moved.add_branch(CodeBlock(condition), body)
    return moved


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


def touched(state: SDFGState, entry: MapEntry) -> set[str]:
    """The containers the map of ``entry`` reads or writes."""
    edges = (*state.in_edges(entry), *state.out_edges(state.exit_node(entry)))
    return {e.data.data for e in edges if not e.data.is_empty()}


def has_neighbour(cb: ConditionalBlock, states: list[SDFGState]) -> bool:
    """Whether a state beside ``cb`` holds a top-level map over the range of a branch map that touches a container the
    branch map touches: moving the condition in pays only when the guarded map can then fuse with it."""
    branch = [(s, me) for s in states for me in sibling_maps(s)]
    for st in cb.parent_graph.nodes():
        if not isinstance(st, SDFGState):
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
