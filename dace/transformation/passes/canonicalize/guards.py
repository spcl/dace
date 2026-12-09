# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Shared guard analysis for the conditionals family.

Normal form: (1) A guard sits at the outermost scope where its condition is invariant (hoisted out of maps and
loops, or pushed into them when it is not invariant there). (2) Guards with equal or opposite conditions are merged.
(3) A guard whose arms only store values becomes a select (masked write) inside one map. (4) A guard with a constant
condition is gone.

This module only computes facts, it never rewrites. Later tickets add the single rewrite over these facts.
"""

import enum
from dataclasses import dataclass
from typing import Any

import sympy

from dace import SDFG, symbolic
from dace.ordered import OrderedSet
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState


class ArmKind(enum.Enum):
    """What one branch arm holds, as rows of the future single rewrite."""

    STORES_ONLY = 1
    ONE_ELEMENT = 2
    MAPS_ONLY = 3
    MIXED = 4


@dataclass(frozen=True)
class GuardFact:
    """One guard the family rewrites."""

    block: ConditionalBlock
    condition: sympy.Basic
    reads: tuple[str, ...]
    invariant_up_to: ControlFlowRegion | nodes.MapEntry
    arms: tuple[ArmKind, ...]


def first_condition(block: ConditionalBlock) -> CodeBlock | None:
    """The first conditioned branch of ``block``, else None for an unguarded block."""
    for pair in block.branches:
        if pair[0] is not None:
            return pair[0]
    return None


def symbolic_condition(text: str) -> sympy.Basic:
    """The SymPy form of guard ``text`` with the house parser, never sympify."""
    return symbolic.pystr_to_symbolic(text)


def condition_reads(owner: SDFG, cond: CodeBlock) -> tuple[str, ...]:
    """Sorted names the guard reads: containers plus symbols (member MoveIfIntoMap.names_read)."""
    found: OrderedSet[str] = OrderedSet()
    for name in cond.get_free_symbols():
        found.add(str(name))
    try:
        text = cond.as_string
        for name in symbolic.arrays(text):
            found.add(str(name))
        for name in symbolic.scalars(text, owner.arrays):
            found.add(str(name))
        for name in symbolic.free_symbols_and_functions(text):
            found.add(str(name))
    except Exception:
        # The parser rejects some Fortran-style nests; free symbols above still name the guard.
        pass
    return tuple(sorted(found))


def enclosing_entries(state: SDFGState, node: nodes.Node) -> list[nodes.MapEntry]:
    """Map entries enclosing ``node`` in ``state``, innermost first."""
    entries: list[nodes.MapEntry] = []
    scope = state.entry_node(node)
    while scope is not None:
        if isinstance(scope, nodes.MapEntry):
            entries.append(scope)
        scope = state.entry_node(scope)
    return entries


def invariant_scope(block: ConditionalBlock, reads: OrderedSet[str]) -> ControlFlowRegion | nodes.MapEntry:
    """Outermost scope where all of ``reads`` are unchanged.

    A loop that binds a read and a map whose parameter a read names both define that name, so the guard must stay
    inside them (members MoveIfIntoLoop.match_guard and MoveMapInvariantIfUp._condition_invariant refuse to cross).
    An interstate assignment to a read clobbers it, so the guard stays below that edge. Anything else promotes
    outward to the owning SDFG.
    """
    owner = block.sdfg
    start = block.parent_graph
    if owner is None or start is None:
        return start
    candidate: ControlFlowRegion | nodes.MapEntry = start
    current: ControlFlowRegion | None = start
    while current is not None and current is not owner:
        if isinstance(current, LoopRegion):
            variable = current.loop_variable
            if variable is not None and str(variable) in reads:
                return current
        for edge in current.edges():
            for name in edge.data.assignments.keys():
                if str(name) in reads:
                    return candidate
        candidate = current
        parent = current.parent_graph
        # A branch region hangs under its guard, which binds nothing itself.
        if isinstance(parent, ConditionalBlock):
            parent = parent.parent_graph
        current = parent
    # A nested body under maps: invariant exactly when no read names a map parameter.
    parent_state = owner.parent
    parent_node = owner.parent_nsdfg_node
    if parent_state is not None and parent_node is not None and isinstance(parent_state, SDFGState):
        for entry in enclosing_entries(parent_state, parent_node):
            for param in entry.map.params:
                if str(param) in reads:
                    return entry
    for edge in owner.edges():
        for name in edge.data.assignments.keys():
            if str(name) in reads:
                return candidate
    return owner


def sole_state(region: ControlFlowRegion) -> SDFGState | None:
    """One non-empty state of straight-line ``region`` binding nothing (member SelectBranchMaps.sole_work_state)."""
    for edge in region.edges():
        if edge.data.assignments or not edge.data.is_unconditional():
            return None
    states = [block for block in region.nodes() if isinstance(block, SDFGState)]
    if len(states) != len(list(region.nodes())):
        return None
    full = [state for state in states if state.number_of_nodes() > 0]
    return full[0] if len(full) == 1 else None


def is_elementwise(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether the map holds only scalar tasklets and writes only from tasklets (member SelectBranchMaps)."""
    scope = state.scope_subgraph(entry)
    body = [node for node in scope.nodes() if node is not entry and node is not state.exit_node(entry)]
    for node in body:
        if not isinstance(node, (nodes.Tasklet, nodes.AccessNode)):
            return False
    for node in body:
        if isinstance(node, nodes.AccessNode) and state.sdfg.arrays[node.data].total_size != 1:
            return False
    for edge in scope.edges():
        if edge.data.wcr is not None:
            return False
    # A tasklet handed several elements picks one in code; the guard would hide the others.
    for edge in scope.edges():
        if isinstance(edge.dst, nodes.Tasklet) and not edge.data.is_empty():
            if edge.data.subset.num_elements() != 1:
                return False
    for edge in state.in_edges(state.exit_node(entry)):
        if not edge.data.is_empty() and not isinstance(edge.src, nodes.Tasklet):
            return False
    return True


def branch_map_of(region: ControlFlowRegion) -> tuple[SDFGState, nodes.MapEntry] | None:
    """Single top-level map of ``region`` when the contract admits it (member SelectBranchMaps.branch_map)."""
    state = sole_state(region)
    if state is None:
        return None
    entries = [node for node in state.nodes() if isinstance(node, nodes.MapEntry) and state.entry_node(node) is None]
    if len(entries) != 1:
        return None
    entry = entries[0]
    scope_nodes: OrderedSet[nodes.Node] = OrderedSet()
    for scope_node in state.scope_subgraph(entry).nodes():
        scope_nodes.add(scope_node)
    top_nodes: list[nodes.Node] = [
        candidate_node for candidate_node in state.nodes() if candidate_node not in scope_nodes
    ]
    for node in top_nodes:
        if not isinstance(node, nodes.AccessNode):
            return None
    # A copy between two top access nodes runs only in its branch; the merged map would drop it.
    for edge in state.edges():
        if edge.src in top_nodes and edge.dst in top_nodes:
            return None
    return (state, entry) if is_elementwise(state, entry) else None


def single_store(sdfg: SDFG, state: SDFGState) -> tuple[nodes.AccessNode, Any] | None:
    """One element store of ``state`` with its edge (member SelectSameElementStores.arm_store)."""
    stores = [node for node in state.data_nodes() if state.in_degree(node) > 0 and state.out_degree(node) == 0]
    if len(stores) != 1 or state.in_degree(stores[0]) != 1:
        return None
    edge = state.in_edges(stores[0])[0]
    if edge.data.is_empty():
        return None
    if not isinstance(edge.src, (nodes.Tasklet, nodes.AccessNode)):
        return None
    if edge.data.wcr is not None:
        return None
    if edge.data.get_dst_subset(edge, state).num_elements() != 1:
        return None
    if isinstance(edge.src, nodes.AccessNode):
        src_subset = edge.data.get_src_subset(edge, state)
        if src_subset is None:
            src_subset = edge.data.get_dst_subset(edge, state)
        if src_subset.num_elements() != 1:
            return None
    for node in state.data_nodes():
        if node is stores[0] or state.in_degree(node) == 0:
            continue
        desc = sdfg.arrays[node.data]
        if not desc.transient or desc.total_size != 1:
            return None
        for other in sdfg.states():
            if other is not state:
                for peer in other.data_nodes():
                    if peer.data == node.data:
                        return None
    return stores[0], edge


def is_stores_only(region: ControlFlowRegion) -> bool:
    """Whether every block only writes through tasklets, with no maps or control (stores-only row)."""
    blocks = list(region.nodes())
    if not blocks:
        return False
    for block in blocks:
        if not isinstance(block, SDFGState):
            return False
        for node in block.nodes():
            if not isinstance(node, (nodes.Tasklet, nodes.AccessNode)):
                return False
            if isinstance(node, nodes.NestedSDFG):
                return False
    found_write = False
    for block in blocks:
        if not isinstance(block, SDFGState):
            continue
        for node in block.data_nodes():
            for edge in block.in_edges(node):
                if edge.data.is_empty():
                    continue
                if edge.data.wcr is not None:
                    return False
                found_write = True
    return found_write


def classify_arm(sdfg: SDFG, region: ControlFlowRegion) -> ArmKind:
    """Kind of one arm region, map first, then single element, then stores, else mixed."""
    if branch_map_of(region) is not None:
        return ArmKind.MAPS_ONLY
    state = sole_state(region)
    if state is not None and single_store(sdfg, state) is not None:
        # Member SelectSameElementStores converts only chains; a lone store stays for masked lifts.
        return ArmKind.ONE_ELEMENT
    if is_stores_only(region):
        # Member SelectBranchMaps refuses non-map arms, SelectSameElementStores refuses multi-store arms.
        return ArmKind.STORES_ONLY
    return ArmKind.MIXED


def guard_facts(sdfg: SDFG) -> list[GuardFact]:
    """Every conditional guard of ``sdfg`` in deterministic order. Reads only."""
    found: list[GuardFact] = []
    for region in sdfg.all_control_flow_regions(recursive=True):
        for block in list(region.nodes()):
            if not isinstance(block, ConditionalBlock):
                continue
            cond = first_condition(block)
            if cond is None:
                continue
            owner = block.sdfg
            if owner is None:
                continue
            try:
                condition = symbolic_condition(cond.as_string)
            except Exception:
                condition = sympy.true
            reads_tuple = condition_reads(owner, cond)
            reads_set: OrderedSet[str] = OrderedSet()
            for name in reads_tuple:
                reads_set.add(name)
            scope = invariant_scope(block, reads_set)
            arms_list: list[ArmKind] = [classify_arm(owner, pair[1]) for pair in block.branches]
            found.append(
                GuardFact(
                    block=block,
                    condition=condition,
                    reads=reads_tuple,
                    invariant_up_to=scope,
                    arms=tuple(arms_list),
                )
            )
    return found
