# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Push a single-branch conditional block and the guard chain before it into each map of its branch.

``MoveIfIntoMap`` is the transformation; :func:`move_guard_match` and :func:`apply_guard_move` are its match and
rewrite, which canonicalize's guard normalization (:mod:`dace.transformation.passes.canonicalize.guards`) also drives.
"""

import copy
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from dace import SDFG, InterstateEdge, symbolic
from dace.data import Data
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import SubgraphView
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, SDFGState
from dace.transformation import helpers as xfh
from dace.transformation import transformation
from dace.transformation.interstate.state_fusion import keep_start_block
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR


def sole_top_level_map(st: SDFGState, me: nodes.MapEntry) -> bool:
    """Whether the state is one top map wired through access nodes only."""
    top = [n for n in st.nodes() if st.entry_node(n) is None]
    if len([n for n in top if isinstance(n, nodes.MapEntry)]) != 1:
        return False
    if any(not isinstance(n, (nodes.MapEntry, nodes.MapExit, nodes.AccessNode)) for n in top):
        return False
    # Every top node must connect through the map; a map-free copy would become conditionally skipped.
    mx = st.exit_node(me)
    for n in top:
        if n is me or n is mx:
            continue
        if not any(e.dst is me for e in st.out_edges(n)) and not any(e.src is mx for e in st.in_edges(n)):
            return False
    return True


@dataclass(slots=True)
class GuardMatch:
    """Row-3 sink footprint: guard chain and names it reads, writes and assigns."""

    enclosing: SDFG
    branch_state: SDFGState
    chain: list[SDFGState]
    reads: set[str]
    locals: set[str]
    assigned: set[str]
    symbols: set[str]


def single_meaningful_state(region: ControlFlowRegion) -> SDFGState | None:
    """One non-empty state joined by plain edges, else None."""
    if any(not isinstance(b, SDFGState) for b in region.nodes()):
        return None
    if any(not e.data.is_unconditional() or e.data.assignments for e in region.edges()):
        return None
    non_empty = [s for s in region.nodes() if not s.is_empty()]
    return non_empty[0] if len(non_empty) == 1 else None


def sibling_maps(state: SDFGState) -> list[nodes.MapEntry] | None:
    """Top-level maps when the rest is access nodes, else None."""
    scope = state.scope_dict()
    top = [n for n in state.nodes() if scope[n] is None]
    entries = [n for n in top if isinstance(n, nodes.MapEntry)]
    exits = {state.exit_node(me) for me in entries}
    if not entries or any(not isinstance(n, nodes.AccessNode) for n in top if n not in exits and n not in entries):
        return None
    if any(isinstance(e.src, nodes.AccessNode) and isinstance(e.dst, nodes.AccessNode) for e in state.edges()):
        return None
    if any(
        all(isinstance(n, nodes.AccessNode) for n in state.all_nodes_between(me, state.exit_node(me))) for me in entries
    ):
        return None
    return entries


def guard_chain(enclosing: SDFG, cond_block: ConditionalBlock) -> list[SDFGState] | None:
    """Linear chain of states into a conditional, else None."""
    chain: list[SDFGState] = []
    block: ControlFlowRegion = cond_block
    while enclosing.in_degree(block) == 1:
        edge = enclosing.in_edges(block)[0]
        pred = edge.src
        if not isinstance(pred, SDFGState) or enclosing.out_degree(pred) != 1 or not edge.data.is_unconditional():
            return None
        if any(not isinstance(n, (nodes.AccessNode, nodes.Tasklet)) for n in pred.nodes()):
            return None
        chain.insert(0, pred)
        block = pred
    return chain if enclosing.in_degree(block) == 0 else None


def single_body_nsdfg(state: SDFGState, entry: nodes.MapEntry) -> nodes.NestedSDFG:
    """Nested SDFG forming a map body; nest body first if needed."""
    body = list(state.all_nodes_between(entry, state.exit_node(entry)))
    code = [n for n in body if not isinstance(n, nodes.AccessNode)]
    if len(code) == 1 and isinstance(code[0], nodes.NestedSDFG):
        return code[0]
    return xfh.nest_state_subgraph(state.sdfg, state, SubgraphView(state, body))


def names_read(expr: str, arrays: Mapping[str, Data]) -> tuple[set[str], set[str]]:
    """Data containers and symbols an expression reads."""
    data = symbolic.arrays(expr) | symbolic.scalars(expr, arrays)
    return data, symbolic.free_symbols_and_functions(expr) - data


def edges_read(edges: list[Any], arrays: Mapping[str, Data]) -> tuple[set[str], set[str]]:
    """Data and symbols edge conditions and assignments read."""
    read = [
        names_read(expr, arrays) for e in edges for expr in (e.data.condition.as_string, *e.data.assignments.values())
    ]
    return set().union(*(data for data, symbols in read)), set().union(*(symbols for data, symbols in read))


def descriptor_symbols(arrays: Mapping[str, Data], names: Iterable[str]) -> set[str]:
    """Shape and stride symbols of named containers."""
    return {str(s) for name in names for s in arrays[name].free_symbols}


def guard_footprint(
    enclosing: SDFG, cond_block: ConditionalBlock, branch_state: SDFGState, chain: list[SDFGState]
) -> GuardMatch:
    """What a guard chain and condition read, write, assign and use."""
    guard_edges = [e for b in chain for e in enclosing.out_edges(b)]
    reads, symbols = names_read(cond_block.branches[0][0].as_string, enclosing.arrays)
    edge_reads, edge_symbols = edges_read(guard_edges, enclosing.arrays)
    reads |= edge_reads
    symbols |= edge_symbols
    written: set[str] = set()
    early: set[str] = set()
    for state in chain:
        state_reads, state_writes = state.read_and_write_sets()
        # Read before chain write needs incoming value (in-place update).
        early |= state_reads - written
        written |= state_writes
        symbols |= state.used_symbols(all_symbols=True)
    assigned = {name for e in guard_edges for name in e.data.assignments}
    reads = (reads - written) | early
    symbols |= descriptor_symbols(enclosing.arrays, reads)
    return GuardMatch(enclosing, branch_state, chain, reads, written, assigned, symbols - assigned)


def outside_guard(match: GuardMatch) -> tuple[set[str], set[str]]:
    """Data and symbols the outer body reads outside the guard."""
    enclosing = match.enclosing
    guard_edges = [e for b in match.chain for e in enclosing.out_edges(b)]
    outside_edges = [e for e in enclosing.edges() if e not in guard_edges]
    reads, symbols = edges_read(outside_edges, enclosing.arrays)
    symbols |= {name for e in outside_edges for name in e.data.assignments}
    symbols |= match.branch_state.used_symbols(all_symbols=True) | descriptor_symbols(
        enclosing.arrays, enclosing.arrays
    )
    return reads, symbols


def private_to_guard(match: GuardMatch) -> bool:
    """Whether the guard can leave the body: private names and writes."""
    enclosing = match.enclosing
    body_reads, body_writes = match.branch_state.read_and_write_sets()
    outside_reads, outside_syms = outside_guard(match)
    if any(not enclosing.arrays[n].transient for n in match.locals):
        return False
    # Assigned symbols are removed from symbol_mapping; guard may still read the parent value.
    if match.assigned & enclosing.parent_nsdfg_node.symbol_mapping.keys():
        return False
    if match.locals & (body_reads | body_writes | outside_reads) or match.reads & body_writes:
        return False
    return not match.assigned & outside_syms and (match.symbols | match.assigned) <= enclosing.symbols.keys()


def declare_guard_names(match: GuardMatch, nsdfg: nodes.NestedSDFG) -> None:
    """Declare guard data and symbols in a nested SDFG."""
    inner, enclosing = nsdfg.sdfg, match.enclosing
    # Symbols first: a shape would declare them with the default type
    for name in match.symbols | match.assigned:
        if name not in inner.symbols:
            inner.add_symbol(name, enclosing.symbols[name])
    for name in match.reads | match.locals:
        if name not in inner.arrays:
            desc = copy.deepcopy(enclosing.arrays[name])
            desc.transient = name in match.locals
            inner.add_datadesc(name, desc)
    for name in match.symbols:
        nsdfg.symbol_mapping.setdefault(name, name)
    for name in match.assigned:
        nsdfg.symbol_mapping.pop(name, None)


def wrap_in_condition(inner: SDFG, label: str, condition: str) -> ConditionalBlock:
    """Move SDFG blocks into the branch of a new if."""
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


def guard_inner_body(match: GuardMatch, cond_block: ConditionalBlock, nsdfg: nodes.NestedSDFG) -> None:
    """Wrap a nested body in the guard condition and chain."""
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


def move_guard_match(cond_block: ConditionalBlock, keep_unswitched: bool = False) -> GuardMatch | None:
    """Movable guard footprint, or ``None`` on refusal; ``keep_unswitched`` avoids cycling with row-2 hoisting."""
    if len(cond_block.branches) != 1 or cond_block.branches[0][0] is None:
        return None
    enclosing = cond_block.parent_graph
    if not isinstance(enclosing, SDFG) or enclosing.parent_nsdfg_node is None or enclosing.parent is None:
        return None
    if enclosing.parent.entry_node(enclosing.parent_nsdfg_node) is None:
        return None
    branch_state = single_meaningful_state(cond_block.branches[0][1])
    if branch_state is None:
        return None
    maps = sibling_maps(branch_state)
    if maps is None:
        return None
    if keep_unswitched and len(maps) == 1 and sole_top_level_map(branch_state, maps[0]):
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
    return match if all(MoveIfIntoMap.fits(match, me) for me in maps) else None


def apply_guard_move(match: GuardMatch, cond_block: ConditionalBlock) -> None:
    """Push a guard and chain into every sibling map."""
    enclosing, state = match.enclosing, match.branch_state
    for entry in sibling_maps(state):
        nsdfg = single_body_nsdfg(state, entry)
        # Surface boundary WCR before moving the guard into the nest.
        NormalizeWCR().normalize_nested_node(state, nsdfg)
        guard_inner_body(match, cond_block, nsdfg)
        for name in sorted(match.reads):
            nsdfg.add_in_connector(name)
            state.add_memlet_path(
                state.add_read(name),
                entry,
                nsdfg,
                memlet=Memlet.from_array(name, enclosing.arrays[name]),
                dst_conn=name,
            )
    cond_block.branches[0][1].remove_node(state)
    enclosing.add_node(state, ensure_unique_name=True)
    for e in enclosing.out_edges(cond_block):
        enclosing.add_edge(state, e.dst, e.data)
    enclosing.remove_nodes_from([cond_block, *match.chain])
    enclosing.remove_nodes_from([b for b in enclosing.nodes() if b is not state and not enclosing.degree(b)])
    keep_start_block(enclosing, state)
    for name in match.locals:
        enclosing.remove_data(name, validate=False)
    for name in match.assigned & enclosing.symbols.keys():
        enclosing.remove_symbol(name)


@transformation.explicit_cf_compatible
class MoveIfIntoMap(transformation.MultiStateTransformation):
    """Pushes a single-branch conditional block and its guard chain into each map of its branch."""

    cond_block = transformation.PatternNode(ConditionalBlock)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.cond_block)]

    @staticmethod
    def fits(match: GuardMatch, entry: nodes.MapEntry) -> bool:
        """Whether guard names enter a map body without clashes."""
        state = match.branch_state
        scope = state.scope_subgraph(entry, include_entry=False, include_exit=False)
        # Include boundary edges: direct entry readers already own connector names.
        edges = (*scope.edges(), *state.out_edges(entry), *state.in_edges(state.exit_node(entry)))
        names = {e.data.data for e in edges if e.data.data is not None}
        symbols = set(scope.free_symbols)
        for node in scope.nodes():
            if isinstance(node, nodes.NestedSDFG):
                names |= node.sdfg.arrays.keys()
                symbols |= node.sdfg.symbols.keys()
                # Moved guard reads parent value; a body remapping the name reads another.
                if any(str(node.symbol_mapping.get(name, name)) != name for name in match.symbols):
                    return False
        return not (match.reads | match.locals) & names and not match.assigned & symbols

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False) -> bool:
        return move_guard_match(self.cond_block) is not None

    def apply(self, graph, sdfg) -> None:
        match = move_guard_match(self.cond_block)
        if match is None:
            raise ValueError(f"MoveIfIntoMap no longer matches {self.cond_block.label}")
        apply_guard_move(match, self.cond_block)
