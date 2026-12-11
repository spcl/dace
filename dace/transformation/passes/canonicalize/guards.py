# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Shared guard analysis and the joint guard rewrite for the conditionals family.

Normal form: (1) A guard sits at the outermost scope where its condition is invariant (hoisted out of maps and
loops, or pushed into them when it is not invariant there). (2) Guards with equal or opposite conditions are merged.
(3) A guard whose arms only store values becomes a select (masked write) inside one map. (4) A guard with a constant
condition is gone.

``guard_facts`` only computes facts, it never rewrites. ``NormalizeGuards`` runs the six design rows over those
facts to a fixpoint; row 4's merge and row 5 run their inlined rewrites, the remaining member passes keep their
call sites until their S-tickets switch them over, and row 4 calls the kept ``ConditionFusion`` in matching-only
mode for the consecutive and nested fusions the merge does not cover.

Row 6 binds a map axis whose body runs only where the axis equals a loaded value (QE ``ityp[na] == nt``): at
most one iteration over that axis does work, so the axis is dropped and its parameter bound to the loaded value
behind a range guard (dropped when a fact bounds the array within the axis range). Legality: the body is one
nested SDFG whose last block is a single-branch conditional, the blocks before it write only transients, and
the guard term ``x == p`` has ``x`` a transient scalar loaded once from an array the body does not write, at
an index free of ``p``.
"""

import ast
import copy
import enum
import re
from collections import deque
from dataclasses import dataclass
from typing import Any

import sympy

from dace import SDFG, InterstateEdge, dtypes, subsets, symbolic
from dace.memlet import Memlet
from dace.ordered import OrderedSet
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import (
    ConditionalBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    SymbolResolver,
    is_written,
    rehome_claimed_block,
)
from dace.sdfg.tasklet_utils import integer_division
from dace.symbolic_facts import PremiseKind
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.interstate.condition_fusion import ConditionFusion
from dace.transformation.interstate.move_if_into_map import MoveIfIntoMap
from dace.transformation.interstate.move_map_invariant_if_up import MoveMapInvariantIfUp
from dace.transformation.passes.canonicalize.distribute_if_into_maps import DistributeIfIntoMaps
from dace.transformation.passes.cpu_specialization.interchange_loops_into_lane_maps import move_blocks
from dace.transformation.passes.lift_trivial_if import LiftTrivialIf
from dace.transformation.passes.loop_fission import linear_blocks
from dace.transformation.passes.loop_invariant_code_motion import subset_in_bounds
from dace.transformation.passes.pattern_matching import PatternApplyOnceEverywhere, PatternMatchAndApplyRepeated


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
    conditions: tuple[sympy.Basic | None, ...]
    reads: tuple[str, ...]
    invariant_up_to: ControlFlowRegion | nodes.MapEntry | None
    arms: tuple[ArmKind, ...]


#: Opaque placeholder for a guard condition the house parser rejects: never constant, never equal to another guard.
UNKNOWN_CONDITION: sympy.Basic = sympy.Symbol("__unknown_guard_condition")


def first_condition(block: ConditionalBlock) -> CodeBlock | None:
    """The first conditioned branch of ``block``, else None for an unguarded block."""
    for pair in block.branches:
        if pair[0] is not None:
            return pair[0]
    return None


def symbolic_condition(text: str) -> sympy.Basic:
    """The SymPy form of guard ``text`` with the house parser, never sympify."""
    return symbolic.pystr_to_symbolic(text)


def branch_conditions(block: ConditionalBlock) -> tuple[sympy.Basic | None, ...]:
    """The parsed condition of every branch of ``block`` in order, ``None`` for an ``else`` branch."""
    parsed: list[sympy.Basic | None] = []
    for cond, branch in block.branches:
        if cond is None:
            parsed.append(None)
            continue
        try:
            parsed.append(symbolic_condition(cond.as_string))
        except Exception:
            # Unparseable text stays opaque: never constant, never equal to another guard.
            parsed.append(UNKNOWN_CONDITION)
    return tuple(parsed)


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


def invariant_scope(block: ConditionalBlock, reads: OrderedSet[str]) -> ControlFlowRegion | nodes.MapEntry | None:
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
    dst_subset = edge.data.get_dst_subset(edge, state)
    # An access-to-access copy carrying only the source side leaves the destination subset empty: not provably single.
    if dst_subset is None or dst_subset.num_elements() != 1:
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
                # A condition the parser rejects is opaque, never trivially true: folding needs reads == ().
                condition = UNKNOWN_CONDITION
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
                    conditions=branch_conditions(block),
                    reads=reads_tuple,
                    invariant_up_to=scope,
                    arms=tuple(arms_list),
                )
            )
    return found


def count_rewrites(result: int | dict[str, Any] | None) -> int:
    """How many rewrites a member result reports: a count, a per-kind dict, or a per-pattern match dict."""
    if result is None:
        return 0
    if isinstance(result, int):
        return result
    total = 0
    for value in result.values():
        total += value if isinstance(value, int) else len(value)
    return total


#: Most tasklets the two merged bodies may hold together (member SelectBranchMaps).
MAX_TASKLETS: int = 64

#: One arm of a chain: its condition (``None`` for the final ``else``) and its one state.
ChainArm = tuple[CodeBlock | None, SDFGState]


def chain_arms(block: ConditionalBlock) -> list[ChainArm] | None:
    """The arms of ``block`` in test order, an ``else`` holding one conditional unfolded into its arms."""
    arms: list[ChainArm] = []
    for cond, region in block.branches:
        state = sole_state(region)
        if state is not None:
            arms.append((cond, state))
            continue
        blocks = region.nodes()
        if cond is None and all(isinstance(item, SDFGState) and item.number_of_nodes() == 0 for item in blocks):
            continue
        inner = nested_chain(region) if cond is None else None
        if inner is None:
            return None
        arms.extend(inner)
    return arms


def nested_chain(region: ControlFlowRegion) -> list[ChainArm] | None:
    """The arms of the one conditional block an ``else`` region holds beside empty states."""
    if any(edge.data.assignments or not edge.data.is_unconditional() for edge in region.edges()):
        return None
    blocks = [item for item in region.nodes() if not (isinstance(item, SDFGState) and item.number_of_nodes() == 0)]
    if len(blocks) != 1 or not isinstance(blocks[0], ConditionalBlock):
        return None
    return chain_arms(blocks[0])


def read_subset(edge: Any, state: SDFGState) -> subsets.Subset:
    """The subset ``edge`` reads; a copy memlet naming its destination only reads the same subset it writes."""
    src = edge.data.get_src_subset(edge, state)
    return src if src is not None else edge.data.get_dst_subset(edge, state)


def stores_safe_unguarded(sdfg: SDFG, block: ConditionalBlock, arms: list[ChainArm]) -> bool:
    """Whether every chain arm may run on every path: no integer division, conditions over symbols only."""
    tested = {str(symbol) for cond, state in arms if cond is not None for symbol in cond.get_free_symbols()}
    if tested & set(sdfg.arrays):
        return False
    facts: symbolic.Facts | None = None
    for cond, state in arms:
        if any(isinstance(node, nodes.Tasklet) and integer_division(state, node) for node in state.nodes()):
            return False
        for edge in state.edges():
            if not isinstance(edge.src, nodes.AccessNode) or edge.data.is_empty():
                continue
            subset = read_subset(edge, state)
            if not {str(symbol) for symbol in subset.free_symbols} & tested:
                continue
            if facts is None:
                facts = SymbolResolver().facts_at(block)
            if not subset_in_bounds(subset, sdfg.arrays[edge.src.data], facts):
                return False
    return True


def chain_iteration_invariant(sdfg: SDFG, block: ConditionalBlock, arms: list[ChainArm]) -> bool:
    """Whether ``block`` sits in a loop or map body and no condition changes per iteration: hoisting beats a select."""
    tested = {str(symbol) for cond, state in arms if cond is not None for symbol in cond.get_free_symbols()}
    assigned = {key: None for edge in sdfg.all_interstate_edges() for key in edge.data.assignments}
    iterating = False
    region = block.parent_graph
    while region is not None and region is not sdfg:
        if isinstance(region, LoopRegion):
            iterating = True
            inner = {key for edge in region.all_interstate_edges() for key in edge.data.assignments}
            if str(region.loop_variable) in tested or tested & inner:
                return False
        region = region.parent_graph
    node = sdfg.parent_nsdfg_node
    state = sdfg.parent
    if node is not None and isinstance(state, SDFGState):
        scope = state.entry_node(node)
        params: set[str] = set()
        while scope is not None:
            iterating = True
            if isinstance(scope, nodes.MapEntry):
                params |= {str(param) for param in scope.map.params}
            scope = state.entry_node(scope)
        for name in tested:
            if name in assigned:
                return False
            outer = node.symbol_mapping.get(name)
            if (
                outer is not None
                and {str(item) for item in symbolic.pystr_to_symbolic(str(outer)).free_symbols} & params
            ):
                return False
    return iterating


def select_code(conds: list[CodeBlock | None], has_else: bool, storing: list[int] | None = None) -> str:
    """``__o = __v0 if (c0) else (__v1 if (c1) else __old)``; arms not in ``storing`` keep the old value."""

    def value(index: int) -> str:
        return f"__v{index}" if storing is None or index in storing else "__old"

    tail = value(len(conds) - 1) if has_else else "__old"
    tested = conds[:-1] if has_else else conds
    for index in reversed(range(len(tested))):
        cond = tested[index]
        assert cond is not None
        tail = f"({value(index)} if ({cond.as_string}) else {tail})"
    return f"__o = {tail}"


def convert_same_element_chain(sdfg: SDFG, block: ConditionalBlock) -> int:
    """If-convert a chain storing one element into selects; ``0`` when a refusal keeps the branch."""
    arms = chain_arms(block)
    # One guarded store is a masked statement other lifts match: only chains convert.
    if arms is None or len(arms) < 2:
        return 0
    found = [single_store(sdfg, state) for cond, state in arms]
    if any(item is None for item in found):
        return 0
    stores: list[tuple[nodes.AccessNode, Any]] = [item for item in found if item is not None]
    targets: dict[tuple[str, str], list[int]] = {}
    for index, ((node, edge), (cond, state)) in enumerate(zip(stores, arms)):
        targets.setdefault((node.data, str(edge.data.get_dst_subset(edge, state))), []).append(index)
    names = [name for name, element in targets]
    targets_by_name = dict(targets.keys())
    if len(set(names)) != len(names):
        return 0
    reads = [{node.data for node in state.data_nodes() if state.out_degree(node) > 0} for cond, state in arms]
    if len(targets) == 1:
        if any(names[0] in read for read in reads):
            return 0
    elif any(store.data in read for (store, edge), read in zip(stores, reads)):
        return 0
    elif any(
        node.data in targets_by_name and str(read_subset(edge, state)) != targets_by_name[node.data]
        for cond, state in arms
        for node in state.data_nodes()
        for edge in state.out_edges(node)
        if not edge.data.is_empty()
    ):
        return 0
    if not stores_safe_unguarded(sdfg, block, arms) or chain_iteration_invariant(sdfg, block, arms):
        return 0
    has_else = arms[-1][0] is None
    parent = block.parent_graph
    merged = parent.add_state(f"{block.label}_select", is_start_block=parent.start_block is block)
    conds = [cond for cond, state in arms]
    selects: dict[str, nodes.Tasklet] = {}
    for (name, element), storing in targets.items():
        keeps_old = not has_else or len(storing) != len(arms)
        selects[name] = merged.add_tasklet(
            f"select_{name}",
            {f"__v{i}": None for i in storing} | ({"__old": None} if keeps_old else {}),
            {"__o": None},
            select_code(conds, has_else, None if len(targets) == 1 else storing),
        )
        if keeps_old:
            merged.add_edge(merged.add_read(name), None, selects[name], "__old", Memlet(f"{name}[{element}]"))
        merged.add_edge(selects[name], "__o", merged.add_write(name), None, Memlet(data=name, subset=element))
    for index, (cond, state) in enumerate(arms):
        store, edge = stores[index]
        select = selects[store.data]
        copies: dict[nodes.Node, nodes.Node] = {
            node: copy.deepcopy(node) for node in state.nodes() if node is not store
        }
        for node in copies.values():
            merged.add_node(node)
        for edge_item in state.edges():
            if edge_item.dst is not store:
                merged.add_edge(
                    copies[edge_item.src],
                    edge_item.src_conn,
                    copies[edge_item.dst],
                    edge_item.dst_conn,
                    copy.deepcopy(edge_item.data),
                )
        for node in copies.values():
            if isinstance(node, nodes.AccessNode) and node.data in selects and selects[node.data] is not select:
                for out_edge in merged.out_edges(node):
                    merged.add_nedge(out_edge.dst, selects[node.data], Memlet())
        if isinstance(edge.src, nodes.AccessNode):
            source = Memlet(data=edge.src.data, subset=copy.deepcopy(read_subset(edge, state)))
            merged.add_edge(copies[edge.src], None, select, f"__v{index}", source)
            continue
        value_name = sdfg.add_scalar(
            f"__select_{store.data}_{index}",
            sdfg.arrays[store.data].dtype,
            transient=True,
            storage=dtypes.StorageType.Register,
            find_new_name=True,
        )[0]
        access = merged.add_access(value_name)
        merged.add_edge(copies[edge.src], edge.src_conn, access, None, Memlet(f"{value_name}[0]"))
        merged.add_edge(access, None, select, f"__v{index}", Memlet(f"{value_name}[0]"))
    for edge_item in parent.in_edges(block):
        parent.add_edge(edge_item.src, merged, copy.deepcopy(edge_item.data))
    for edge_item in parent.out_edges(block):
        parent.add_edge(merged, edge_item.dst, copy.deepcopy(edge_item.data))
    parent.remove_node(block)
    return 1


def beside_branch(block: ConditionalBlock) -> list[SDFGState]:
    """States beside ``block`` and beside every conditional holding it: the innermost of nested conditionals."""
    states: list[SDFGState] = []
    current = block
    while True:
        states.extend(st for st in current.parent_graph.nodes() if isinstance(st, SDFGState))
        owner = current.parent_graph.parent_graph
        if not isinstance(owner, ConditionalBlock):
            return states
        current = owner


def fusion_partner(block: ConditionalBlock, rng: Any, reads: set[str], writes: set[str]) -> bool:
    """Whether a state beside ``block`` holds a top-level map over ``rng`` sharing data with the branches."""
    for state in beside_branch(block):
        for node in state.nodes():
            if not isinstance(node, nodes.MapEntry) or state.entry_node(node) is not None or node.map.range != rng:
                continue
            ins = {edge.data.data for edge in state.in_edges(node)}
            outs = {edge.data.data for edge in state.out_edges(state.exit_node(node))}
            if ins & writes or outs & reads:
                return True
    return False


def perfects_nest(block: ConditionalBlock, cond_names: set[str]) -> bool:
    """Whether ``block`` is the only work of a nested SDFG that is a map body, besides condition reads."""
    sdfg, parent = block.sdfg, block.parent_graph
    if parent is not sdfg or sdfg is None or sdfg.parent_nsdfg_node is None:
        return False
    for other in parent.nodes():
        if other is block:
            continue
        if not isinstance(other, SDFGState):
            return False
        if any(other.in_degree(node) > 0 and node.data not in cond_names for node in other.data_nodes()):
            return False
    parent_state = sdfg.parent
    return isinstance(parent_state, SDFGState) and isinstance(
        parent_state.entry_node(sdfg.parent_nsdfg_node), nodes.MapEntry
    )


def map_accesses(state: SDFGState, entry: nodes.MapEntry) -> set[tuple[str, str]]:
    """``(container, subset)`` of what the map at ``entry`` reads and writes, over its whole range."""
    edges = (*state.in_edges(entry), *state.out_edges(state.exit_node(entry)))
    return {(edge.data.data, str(edge.data.subset)) for edge in edges if not edge.data.is_empty()}


def branch_safe_unguarded(block: ConditionalBlock, arms: list[tuple[SDFGState, nodes.MapEntry]]) -> bool:
    """Whether both maps may run on every path: only-one-side accesses stay in range without the guard."""
    (state, entry), (other, entry_other) = arms
    only_one = map_accesses(state, entry) ^ map_accesses(other, entry_other)
    facts = SymbolResolver().facts_at(block)
    for map_state, map_entry in arms:
        scope = map_state.scope_subgraph(map_entry).nodes()
        if any(isinstance(node, nodes.Tasklet) and integer_division(map_state, node) for node in scope):
            return False
        for edge in (*map_state.in_edges(map_entry), *map_state.out_edges(map_state.exit_node(map_entry))):
            if edge.data.is_empty() or (edge.data.data, str(edge.data.subset)) not in only_one:
                continue
            if not subset_in_bounds(edge.data.subset, map_state.sdfg.arrays[edge.data.data], facts):
                return False
    return True


def map_outputs(state: SDFGState, exit_node: nodes.MapExit, ren: dict[Any, Any]) -> dict[str, tuple[Any, str]] | None:
    """Per written container, the exit in-edge and its subset under ``ren``; ``None`` when one is written twice."""
    out: dict[str, tuple[Any, str]] = {}
    for edge in state.in_edges(exit_node):
        if edge.data.is_empty():
            continue
        inner = copy.deepcopy(edge.data)
        inner.replace(ren)
        if edge.data.data in out:
            return None
        out[edge.data.data] = (edge, str(inner.subset))
    return out


@dataclass(slots=True)
class BranchMerge:
    """Two branch maps the matcher admits."""

    cond: CodeBlock
    region_t: ControlFlowRegion
    state: SDFGState
    entry: nodes.MapEntry
    other: SDFGState
    entry_f: nodes.MapEntry
    rename: dict[Any, Any]
    cond_data: list[str]
    body_f: list[nodes.Node]
    exit_t: nodes.MapExit
    outs_t: dict[str, tuple[Any, str]]
    outs_f: dict[str, tuple[Any, str]]


def merge_match(sdfg: SDFG, block: ConditionalBlock, arrays: set[str]) -> BranchMerge | None:
    """The two arms' maps when they cover one range, write the same elements, and may run unguarded."""
    if len(block.branches) != 2 or block.branches[0][0] is None or block.branches[1][0] is not None:
        return None
    cond, region_t = block.branches[0]
    region_f = block.branches[1][1]
    found_t = branch_map_of(region_t)
    found_f = branch_map_of(region_f)
    if found_t is None or found_f is None:
        return None
    (state, entry), (other, entry_f) = found_t, found_f
    params, params_f = entry.map.params, entry_f.map.params
    if len(params) != len(params_f):
        return None
    rename = {
        param_f: symbolic.pystr_to_symbolic(param_t) for param_f, param_t in zip(params_f, params) if param_f != param_t
    }
    range_f = copy.deepcopy(entry_f.map.range)
    range_f.replace(rename)
    if range_f != entry.map.range:
        return None
    cond_names = {str(symbol) for symbol in cond.get_free_symbols()}
    if cond_names & (set(params) | set(params_f)):
        return None
    cond_data = sorted(cond_names & arrays)
    if any(sdfg.arrays[name].total_size != 1 for name in cond_data):
        return None
    if any(node.data in cond_data and state.in_degree(node) > 0 for st in (state, other) for node in st.data_nodes()):
        return None
    body_t = state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes()
    body_f = other.scope_subgraph(entry_f, include_entry=False, include_exit=False).nodes()
    if sum(isinstance(node, nodes.Tasklet) for node in [*body_t, *body_f]) > MAX_TASKLETS:
        return None
    exit_t, exit_f = state.exit_node(entry), other.exit_node(entry_f)
    outs_t, outs_f = map_outputs(state, exit_t, {}), map_outputs(other, exit_f, rename)
    if outs_t is None or outs_f is None or set(outs_t) != set(outs_f):
        return None
    if any(outs_t[key][1] != outs_f[key][1] for key in outs_t):
        return None
    reads = {
        edge.data.data for st, en in ((state, entry), (other, entry_f)) for edge in st.in_edges(en) if edge.data.data
    }
    if not perfects_nest(block, cond_names) and not fusion_partner(block, entry.map.range, reads, set(outs_t)):
        return None
    if not branch_safe_unguarded(block, [found_t, found_f]):
        return None
    return BranchMerge(cond, region_t, state, entry, other, entry_f, rename, cond_data, body_f, exit_t, outs_t, outs_f)


def copy_else_body(sdfg: SDFG, merge: BranchMerge) -> dict[nodes.Node, nodes.Node]:
    """Copy the else body into the if map, renamed and given fresh containers; returns the copy of each else node."""
    state, entry, other, entry_f, rename = merge.state, merge.entry, merge.other, merge.entry_f, merge.rename
    mapping: dict[nodes.Node, nodes.Node] = {}
    renamed: dict[str, str] = {}
    for node in merge.body_f:
        new = copy.deepcopy(node)
        if isinstance(node, nodes.AccessNode):
            if node.data not in renamed:
                renamed[node.data] = sdfg.add_datadesc(node.data + "_else", copy.deepcopy(sdfg.arrays[node.data]), True)
            new.data = renamed[node.data]
        state.add_node(new)
        mapping[node] = new

    def moved(memlet: Memlet) -> Memlet:
        result = copy.deepcopy(memlet)
        result.replace(rename)
        if result.data in renamed:
            result.data = renamed[result.data]
        return result

    for edge in other.edges():
        if edge.src in mapping and edge.dst in mapping:
            state.add_edge(mapping[edge.src], edge.src_conn, mapping[edge.dst], edge.dst_conn, moved(edge.data))
    reads: dict[str, nodes.AccessNode] = {}
    for edge in other.out_edges(entry_f):
        if edge.dst not in mapping:
            continue
        if edge.data.is_empty():
            state.add_nedge(entry, mapping[edge.dst], Memlet())
            continue
        (outer,) = [item for item in other.in_edges(entry_f) if item.dst_conn == "IN_" + edge.src_conn[4:]]
        name = outer.data.data
        if name not in reads:
            reads[name] = state.add_read(name)
        conn = entry.next_connector(name)
        entry.add_in_connector("IN_" + conn)
        entry.add_out_connector("OUT_" + conn)
        state.add_edge(reads[name], None, entry, "IN_" + conn, moved(outer.data))
        state.add_edge(entry, "OUT_" + conn, mapping[edge.dst], edge.dst_conn, moved(edge.data))
    return mapping


def add_selects(sdfg: SDFG, merge: BranchMerge, mapping: dict[nodes.Node, nodes.Node]) -> None:
    """Route each output's two values into fresh scalars and a select on the condition, into the if map's exit."""
    state, entry, cond, cond_data, exit_t = merge.state, merge.entry, merge.cond, merge.cond_data, merge.exit_t
    code_cond = cond.as_string
    cond_conns = {name: f"__cond{i}" for i, name in enumerate(cond_data)}
    for name, conn in cond_conns.items():
        code_cond = re.sub(rf"\b{re.escape(name)}\b(?:\[[0,\s]*\])?", conn, code_cond)
    cond_inputs: dict[str, str] = {}
    for name in cond_data:
        outer = entry.next_connector(name)
        entry.add_in_connector("IN_" + outer)
        entry.add_out_connector("OUT_" + outer)
        state.add_edge(state.add_read(name), None, entry, "IN_" + outer, Memlet(f"{name}[0]"))
        cond_inputs[name] = "OUT_" + outer
    for name, outs in merge.outs_t.items():
        edge_t = outs[0]
        edge_f = merge.outs_f[name][0]
        dtype = sdfg.arrays[name].dtype
        picks = []
        for tag, src, conn in (("t", edge_t.src, edge_t.src_conn), ("f", mapping[edge_f.src], edge_f.src_conn)):
            scalar = sdfg.add_scalar(
                f"__select_{name}_{tag}",
                dtype,
                transient=True,
                storage=dtypes.StorageType.Register,
                find_new_name=True,
            )[0]
            node = state.add_access(scalar)
            state.add_edge(src, conn, node, None, Memlet(f"{scalar}[0]"))
            picks.append(node)
        select = state.add_tasklet(
            f"select_{name}",
            {"__t": None, "__f": None, **dict.fromkeys(cond_conns.values())},
            {"__o": None},
            f"__o = __t if ({code_cond}) else __f",
        )
        for data_name, conn in cond_conns.items():
            state.add_edge(entry, cond_inputs[data_name], select, conn, Memlet(f"{data_name}[0]"))
        state.add_edge(picks[0], None, select, "__t", Memlet(f"{picks[0].data}[0]"))
        state.add_edge(picks[1], None, select, "__f", Memlet(f"{picks[1].data}[0]"))
        state.add_edge(select, "__o", exit_t, edge_t.dst_conn, copy.deepcopy(edge_t.data))
        state.remove_edge(edge_t)


def try_merge_branch_maps(sdfg: SDFG, block: ConditionalBlock, arrays: set[str]) -> int:
    """Merge one if/else pair of same-range maps into one selecting map; ``0`` when a refusal keeps the branch."""
    merge = merge_match(sdfg, block, arrays)
    if merge is None:
        return 0
    add_selects(sdfg, merge, copy_else_body(sdfg, merge))
    # The if branch now holds both; the else is unreachable and the fold row removes it.
    block.branches[0] = (CodeBlock("1"), merge.region_t)
    return 1


def single_guard(block: ConditionalBlock) -> tuple[CodeBlock, ControlFlowRegion] | None:
    """The one ``(condition, body)`` of a block with a single, non-``else`` branch, else ``None``."""
    if len(block.branches) != 1 or block.branches[0][0] is None:
        return None
    return block.branches[0]


def changed_by(block: ConditionalBlock) -> set[str]:
    """The names ``block`` may change: the symbols it assigns, the loop variables its loops leave set, and the
    containers it writes."""
    changed: set[str] = set()
    for edge in block.all_interstate_edges(recursive=True):
        changed |= edge.data.assignments.keys()
    for region in block.all_control_flow_regions(recursive=True):
        if isinstance(region, LoopRegion) and region.loop_variable:
            changed.add(region.loop_variable)
    for state in block.states():
        changed |= {node.data for node in state.data_nodes() if is_written(state, node)}
    return changed


#: ``(guard, other guard) -> 'equal' | 'opposite' | None``: the relation proved between two guard texts, per pass run.
Verdicts = dict[tuple[str, str], str | None]


def guard_relation(guard: str, other: str, verdicts: Verdicts) -> str | None:
    """Whether ``other`` is provably ``'equal'`` or ``'opposite'`` to ``guard``, memoized in ``verdicts``."""
    key = (guard, other)
    if key not in verdicts:
        if symbolic.guards_equal(guard, other):
            verdicts[key] = "equal"
        elif symbolic.guards_opposite(guard, other):
            verdicts[key] = "opposite"
        else:
            verdicts[key] = None
    return verdicts[key]


def merge_consecutive(first: ConditionalBlock, second: ConditionalBlock, verdicts: Verdicts | None = None) -> bool:
    """Merge ``second`` into ``first`` when their guards are equal or opposite. ``False`` if they stay apart."""
    region = first.parent_graph
    if region.out_degree(first) != 1 or region.in_degree(second) != 1:
        return False
    link = region.out_edges(first)[0]
    # Merged, an assignment on the link would run only on the guarded path.
    if link.dst is not second or not link.data.is_unconditional() or link.data.assignments:
        return False
    guard, body = single_guard(first) or (None, None)
    other_guard, other_body = single_guard(second) or (None, None)
    if guard is None or other_guard is None or len(body.sink_nodes()) != 1:
        return False
    if other_guard.get_free_symbols() & changed_by(first):
        return False

    relation = guard_relation(guard.as_string, other_guard.as_string, {} if verdicts is None else verdicts)
    if relation == "equal":
        sink = body.sink_nodes()[0]
        start = other_body.start_block
        for block in other_body.nodes():
            body.add_node(block, ensure_unique_name=True)
        body.add_edge(sink, start, InterstateEdge())
        for edge in other_body.edges():
            body.add_edge(edge.src, edge.dst, edge.data)
    elif relation == "opposite":
        second.remove_branch(other_body)
        first.add_branch(None, other_body)
    else:
        return False

    for edge in region.out_edges(second):
        region.add_edge(first, edge.dst, edge.data)
    region.remove_node(second)
    rehome_claimed_block(first, region.sdfg)
    return True


#: Expression nodes a hoisted load may hold: nothing a skipped iteration could trip on (a division, a call).
SAFE_LOAD_NODES = (
    ast.Expression,
    ast.Name,
    ast.Constant,
    ast.Subscript,
    ast.Tuple,
    ast.Load,
    ast.BinOp,
    ast.UnaryOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.USub,
    # Comparisons and boolean operators trap on nothing either (a guard flag: ``levelmask[jk] != 0 or ...``)
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.Not,
)


def hoist_loads(outer: ConditionalBlock, inner: ConditionalBlock) -> bool:
    """Move the symbol loads between ``outer``'s test and ``inner`` above ``outer``, leaving ``inner`` alone in the
    branch (dbcsr's ``if a_bid >= 0: {b_bid = b_index[ib, 2]; if b_bid >= 0: ...}``)."""
    branch = inner.parent_graph
    order = linear_blocks(branch, allow_assignments=True)
    if order is None or order[-1] is not inner or any(b.number_of_nodes() for b in order[:-1]):
        return False
    sdfg = outer.sdfg
    loads = [branch.edges_between(a, b)[0].data for a, b in zip(order, order[1:])]
    names = {lhs for load in loads for lhs in load.assignments}
    if names & {str(s) for s in single_guard(outer)[0].get_free_symbols()}:
        return False
    if any(
        not isinstance(n, SAFE_LOAD_NODES)
        for load in loads
        for rhs in load.assignments.values()
        for n in ast.walk(ast.parse(rhs, mode="eval"))
    ):
        return False
    reads = [m for load in loads for m in load.get_read_memlets(sdfg.arrays)]
    if {m.data for m in reads} & changed_by(outer):
        return False
    inside = set(outer.all_control_flow_blocks(recursive=True))
    if any(
        edge.src not in inside and names & (edge.data.assignments.keys() | edge.data.free_symbols)
        for edge in sdfg.all_interstate_edges(recursive=True)
    ) or any(names & state.free_symbols for state in sdfg.states() if state not in inside):
        return False
    facts = SymbolResolver().facts_at(outer.parent_graph)
    if not all(subset_in_bounds(m.subset, sdfg.arrays[m.data], facts) for m in reads):
        return False
    region = outer.parent_graph
    for load in loads:
        region.add_state_before(
            outer, f"{outer.label}_load", is_start_block=region.start_block is outer, assignments=load.assignments
        )
    for block in order[:-1]:
        branch.remove_node(block)
    return True


def flatten_nested(inner: ConditionalBlock) -> bool:
    """Fold ``inner`` into the guard around it when it is alone in that guard's only branch, or only loads that
    :func:`hoist_loads` moves above that guard precede it."""
    branch = inner.parent_graph
    outer = branch.parent_graph if branch is not None else None
    if not isinstance(outer, ConditionalBlock):
        return False
    outer_guard = single_guard(outer)
    inner_guard = single_guard(inner)
    if outer_guard is None or inner_guard is None:
        return False
    if branch.number_of_nodes() != 1 and not hoist_loads(outer, inner):
        return False
    body = inner_guard[1]
    inner.remove_branch(body)
    outer.remove_branch(branch)
    outer.add_branch(CodeBlock(f"({outer_guard[0].as_string}) and ({inner_guard[0].as_string})"), body)
    rehome_claimed_block(outer, outer.sdfg)
    return True


def flatten_else(inner: ConditionalBlock) -> bool:
    """Lift ``inner``'s branches into the guard around it when ``inner`` is alone in that guard's ``else``."""
    branch = inner.parent_graph
    outer = branch.parent_graph if branch is not None else None
    if not isinstance(outer, ConditionalBlock) or branch.number_of_nodes() != 1:
        return False
    if outer.branches[-1][1] is not branch or outer.branches[-1][0] is not None:
        return False
    outer.remove_branch(branch)
    for condition, body in list(inner.branches):
        inner.remove_branch(body)
        outer.add_branch(condition, body)
    rehome_claimed_block(outer, outer.sdfg)
    return True


def attached(region: ControlFlowRegion) -> bool:
    """Whether ``region`` is still part of its SDFG: a merge empties and detaches the branches it dissolves."""
    while not isinstance(region, SDFG):
        parent = region.parent_graph
        if parent is None:
            return False
        if isinstance(parent, ConditionalBlock):
            if all(branch is not region for _, branch in parent.branches):
                return False
        elif region not in parent.nodes():
            return False
        region = parent
    return True


def merge_region(region: ControlFlowRegion, pending: deque[ControlFlowRegion], verdicts: Verdicts) -> int:
    """Apply every merge rooted at a guard of ``region``, consecutive guards before nested ones, and queue onto
    ``pending`` the regions a merge changed elsewhere: the body that received a second body's blocks, the region of
    the guard a nested one folded into."""
    merged = 0
    progress = True
    # The guard a nested one folds into, read before the fold detaches ``region`` from it.
    outer = region.parent_graph
    while progress and attached(region):
        progress = False
        for block in region.nodes():
            if not isinstance(block, ConditionalBlock):
                continue
            successors = region.successors(block)
            if (
                len(successors) == 1
                and isinstance(successors[0], ConditionalBlock)
                and merge_consecutive(block, successors[0], verdicts)
            ):
                pending.extend(branch for _, branch in block.branches)
                progress = True
            elif flatten_nested(block) or flatten_else(block):
                pending.append(outer.parent_graph)
                pending.extend(branch for _, branch in outer.branches)
                return merged + 1
            else:
                continue
            merged += 1
            break
    return merged


def merge_equal_or_opposite_guards(sdfg: SDFG) -> int | None:
    """Merge every guard of ``sdfg`` and its nested SDFGs whose neighbours are equal or opposite, and fold a guard
    nested alone into the guard around it, to a fixpoint. ``None`` when nothing merges."""
    merged = 0
    # Every region once, nested SDFGs included
    pending = deque(sdfg.all_control_flow_regions(recursive=True))
    verdicts: Verdicts = {}
    while pending:
        merged += merge_region(pending.popleft(), pending, verdicts)
    return merged or None


def equality_term(term: ast.expr, param: str) -> str | None:
    """The name ``x`` of a guard term ``x == param``, ``param == x`` or ``not (x != param)``, else ``None``."""
    if isinstance(term, ast.UnaryOp) and isinstance(term.op, ast.Not):
        inner = term.operand
        wanted: type[ast.cmpop] = ast.NotEq
    else:
        inner, wanted = term, ast.Eq
    if not (isinstance(inner, ast.Compare) and len(inner.ops) == 1 and isinstance(inner.ops[0], wanted)):
        return None
    left, right = inner.left, inner.comparators[0]
    if not (isinstance(left, ast.Name) and isinstance(right, ast.Name)):
        return None
    if right.id == param and left.id != param:
        return left.id
    if left.id == param and right.id != param:
        return right.id
    return None


def conjuncts(condition: str) -> list[ast.expr] | None:
    """The top-level ``and`` terms of ``condition``, or ``None`` if it does not parse as one expression."""
    try:
        tree = ast.parse(condition, mode="eval").body
    except SyntaxError:
        return None
    return list(tree.values) if isinstance(tree, ast.BoolOp) and isinstance(tree.op, ast.And) else [tree]


def scalar_load(inner: SDFG, name: str, param: str) -> tuple[str, subsets.Subset] | None:
    """The ``(array, index)`` the transient scalar ``name`` is loaded from, the one write of ``name`` in ``inner``:
    a copy from an array ``inner`` never writes, at an index free of ``param``. ``None`` otherwise."""
    desc = inner.arrays.get(name)
    if desc is None or not desc.transient or desc.total_size != 1:
        return None
    loads = [
        (state, edge)
        for state in inner.states()
        for node in state.data_nodes()
        if node.data == name
        for edge in state.in_edges(node)
        if not edge.data.is_empty()
    ]
    if len(loads) != 1:
        return None
    edge = loads[0][1]
    if not isinstance(edge.src, nodes.AccessNode):
        return None
    source = edge.src.data
    # A copy's memlet names either end: the source's index is its subset, or the other subset when it names ``name``.
    index = edge.data.subset if edge.data.data == source else edge.data.other_subset
    if index is None or inner.arrays[source].transient or param in {str(s) for s in index.free_symbols}:
        return None
    if any(n.data == source and is_written(st, n) for st in inner.states() for n in st.data_nodes()):
        return None
    return source, index


def bounded_within(inner: SDFG, array: str, low: Any, high: Any) -> bool:
    """Whether a fact on ``array`` puts every entry in ``[low, high]``."""
    for fact in SymbolResolver().data_facts_at(inner.start_block, array):
        if fact.kind not in (PremiseKind.BOUNDED, PremiseKind.INJECTIVE) or fact.sentinel is not None:
            continue
        if fact.lo is None or fact.hi is None:
            continue
        if symbolic.simplify(fact.lo - low).is_nonnegative and symbolic.simplify(high - fact.hi).is_nonnegative:
            return True
    return False


def widen(memlet: Any, param: str, low: Any, high: Any, shape: Any) -> None:
    """``memlet`` over every value ``param`` takes in ``[low, high]``: a dimension indexed by ``param`` alone spans that
    range, any other dimension naming it the whole extent; dynamic, as the body reads one of them."""
    ranges = []
    for (start, stop, step), extent in zip(memlet.subset.ndrange(), shape):
        named = {str(s) for s in symbolic.pystr_to_symbolic(str(start)).free_symbols} | {
            str(s) for s in symbolic.pystr_to_symbolic(str(stop)).free_symbols
        }
        if param not in named:
            ranges.append((start, stop, step))
        elif start == stop and str(start) == param:
            ranges.append((low, high, 1))
        else:
            ranges.append((0, extent - 1, 1))
    memlet.subset = subsets.Range(ranges)
    memlet.dynamic = True


def bind_equality_guarded_axis(
    state: SDFGState,
    entry: nodes.MapEntry,
    nsdfg: nodes.NestedSDFG,
    index: int,
    bounds: tuple[Any, Any],
    load: tuple[str, subsets.Subset],
    guard: ConditionalBlock,
    rest: list[ast.expr],
) -> None:
    """Drop axis ``index`` of ``entry`` and bind its parameter in ``nsdfg`` to the loaded value."""
    param = entry.map.params[index]
    low, high = bounds
    inner = nsdfg.sdfg
    source, subset = load
    # The guard keeps its other terms; the equality now holds by construction.
    condition = ast.unparse(ast.BoolOp(op=ast.And(), values=rest)) if len(rest) > 1 else None
    condition = condition or (ast.unparse(rest[0]) if rest else "1")
    guard.branches[0] = (CodeBlock(condition), guard.branches[0][1])
    # The value loaded once, before anything that reads the parameter.
    value = inner.add_scalar(f"{param}_value", inner.arrays[source].dtype, transient=True, find_new_name=True)[0]
    if bounded_within(inner, source, low, high):
        start = inner.start_block
        head = inner.add_state(f"{param}_bind", is_start_block=True)
        inner.add_edge(head, start, InterstateEdge(assignments={param: value}))
    else:
        region = ControlFlowRegion(f"{param}_bound_body", inner)
        move_blocks(inner, region, inner.start_block)
        in_range = ConditionalBlock(f"{param}_in_range", inner)
        in_range.add_branch(CodeBlock(f"({low} <= {param}) and ({param} <= {high})"), region)
        # The check reads the axis bounds: their symbols (QE's ``NTYP``) enter the nest
        for name, bound in symbolic.symlist([low, high]).items():
            if name not in nsdfg.symbol_mapping:
                nsdfg.symbol_mapping[name] = bound
                if name not in inner.symbols:
                    inner.add_symbol(name, bound.dtype)
        head = inner.add_state(f"{param}_bind", is_start_block=True)
        inner.add_node(in_range)
        inner.add_edge(head, in_range, InterstateEdge(assignments={param: value}))
    head.add_nedge(head.add_read(source), head.add_write(value), Memlet(data=source, subset=copy.deepcopy(subset)))
    if param not in inner.symbols:
        inner.add_symbol(param, dtypes.int64)
    del nsdfg.symbol_mapping[param]
    # The map loses the axis; the body's memlets that named it span its range.
    entry.map.params = [p for i, p in enumerate(entry.map.params) if i != index]
    entry.map.range = subsets.Range([r for i, r in enumerate(entry.map.range) if i != index])
    parent = state.sdfg
    for edge in state.in_edges(nsdfg) + state.out_edges(nsdfg):
        if not edge.data.is_empty() and param in {str(s) for s in edge.data.subset.free_symbols}:
            widen(edge.data, param, low, high, parent.arrays[edge.data.data].shape)


def equality_guarded_axis_rewrite(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Rewrite the first axis of ``entry`` that qualifies; whether one did."""
    # Cheapest first: a map of at least two axes whose whole body is one nested SDFG.
    if len(entry.map.params) < 2:
        return False
    body = [n for n in state.scope_children()[entry] if n is not state.exit_node(entry)]
    if len(body) != 1 or not isinstance(body[0], nodes.NestedSDFG):
        return False
    nsdfg = body[0]
    inner = nsdfg.sdfg
    sinks = inner.sink_nodes()
    if len(sinks) != 1 or not isinstance(sinks[0], ConditionalBlock):
        return False
    guard = sinks[0]
    if len(guard.branches) != 1 or guard.branches[0][0] is None:
        return False
    prelude = [b for b in inner.nodes() if b is not guard]
    if not all(isinstance(b, SDFGState) for b in prelude):
        return False
    for block in prelude:
        for node in block.data_nodes():
            if is_written(block, node) and not inner.arrays[node.data].transient:
                return False
    terms = conjuncts(guard.branches[0][0].as_string)
    if terms is None:
        return False
    for index, (param, (low, high, step)) in enumerate(zip(entry.map.params, entry.map.range)):
        if step != 1 or str(nsdfg.symbol_mapping.get(param)) != param:
            continue
        for term in terms:
            name = equality_term(term, param)
            load = scalar_load(inner, name, param) if name else None
            if load is None:
                continue
            rest = [t for t in terms if t is not term]
            bind_equality_guarded_axis(state, entry, nsdfg, index, (low, high), load, guard, rest)
            return True
    return False


@transformation.explicit_cf_compatible
class NormalizeGuards(ppl.Pass):
    """The six conditionals-family rows applied to a fixpoint, in design order.

    Rows: (1) fold constant conditions, (2) hoist each guard to its invariance level, (3) sink a guard whose arms
    are only maps into those maps, (4) merge equal or opposite neighbours and fold a guard nested alone, (5)
    if-convert arms that only store, (6) bind a map axis a guard compares to a loaded value. Each row screens on
    the facts and keeps its refusals; rows 1-3 delegate to their member passes, row 4 runs the inlined
    guard merge plus ``ConditionFusion`` in matching-only mode, and rows 5-6 run their inlined rewrites;
    remaining members keep their call sites until their S-tickets switch them over.
    """

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return (
            ppl.Modifies.CFG
            | ppl.Modifies.States
            | ppl.Modifies.Scopes
            | ppl.Modifies.Nodes
            | ppl.Modifies.Edges
            | ppl.Modifies.Memlets
            | ppl.Modifies.Descriptors
        )

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.CFG | ppl.Modifies.States | ppl.Modifies.Scopes))

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def fold_constant_guards(self, sdfg: SDFG) -> int:
        """Row 1: fold guards LiftTrivialIf proves constant (literals, contradictions, range decides)."""
        if not guard_facts(sdfg):
            return 0
        return count_rewrites(LiftTrivialIf().apply_pass(sdfg, {}))

    def hoist_guards(self, sdfg: SDFG) -> int:
        """Row 2: hoist each guard out of the maps it is invariant over, one level per fixpoint round."""
        if not any(isinstance(fact.invariant_up_to, SDFG) for fact in guard_facts(sdfg)):
            return 0
        return count_rewrites(MoveMapInvariantIfUp().apply_pass(sdfg, {}))

    def sink_guards_to_maps(self, sdfg: SDFG) -> int:
        """Row 3: sink a guard whose arms hold only maps into those maps, nested-guard case included."""
        if not any(all(kind is ArmKind.MAPS_ONLY for kind in fact.arms) for fact in guard_facts(sdfg)):
            return 0
        moved = count_rewrites(PatternApplyOnceEverywhere([MoveIfIntoMap()]).apply_pass(sdfg, {}))
        return moved + count_rewrites(DistributeIfIntoMaps().apply_pass(sdfg, {}))

    def merge_guards(self, sdfg: SDFG) -> int:
        """Row 4: merge equal or opposite neighbours and fold a guard nested alone, over per-branch conditions."""
        if not guard_facts(sdfg):
            return 0
        fusion = ConditionFusion()
        fusion.matching_only = True
        merged = count_rewrites(merge_equal_or_opposite_guards(sdfg))
        return merged + count_rewrites(PatternMatchAndApplyRepeated([fusion]).apply_pass(sdfg, {}))

    def if_convert(self, sdfg: SDFG) -> int:
        """Row 5: if-convert arms that only store, element or map granularity, never mixed control flow."""
        if not any(
            all(kind in (ArmKind.STORES_ONLY, ArmKind.ONE_ELEMENT, ArmKind.MAPS_ONLY) for kind in fact.arms)
            for fact in guard_facts(sdfg)
        ):
            return 0
        converted = 0
        for nested in sdfg.all_sdfgs_recursive():
            # Outermost first: converting a chain retires the conditional blocks nested in its else arm.
            for block in [item for item in nested.all_control_flow_blocks() if isinstance(item, ConditionalBlock)]:
                if block.parent_graph is not None and block in block.parent_graph.nodes():
                    converted += convert_same_element_chain(nested, block)
        for nested in sdfg.all_sdfgs_recursive():
            arrays = set(nested.arrays)
            for block in [item for item in nested.all_control_flow_blocks() if isinstance(item, ConditionalBlock)]:
                converted += try_merge_branch_maps(nested, block, arrays)
        return converted

    def bind_equality_guarded_axes(self, sdfg: SDFG) -> int:
        """Row 6: bind a map axis to the value a guard over it compares against, a lookup for a scan."""
        if not any(isinstance(fact.invariant_up_to, nodes.MapEntry) for fact in guard_facts(sdfg)):
            return 0
        applied = 0
        for state in [s for sd in sdfg.all_sdfgs_recursive() for s in sd.states()]:
            for entry in [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]:
                applied += equality_guarded_axis_rewrite(state, entry)
        if applied:
            sdfg.reset_cfg_list()
        return applied

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Run the six rows in order until a whole round changes nothing.

        :param sdfg: The SDFG to normalize in place.
        :param pipeline_results: Results of prior passes in the pipeline (unused).
        :returns: How many guards were rewritten, or ``None`` when nothing changed.
        """
        total = 0
        while True:
            progress = 0
            progress += self.fold_constant_guards(sdfg)
            progress += self.hoist_guards(sdfg)
            progress += self.sink_guards_to_maps(sdfg)
            progress += self.merge_guards(sdfg)
            progress += self.if_convert(sdfg)
            progress += self.bind_equality_guarded_axes(sdfg)
            total += progress
            if progress == 0:
                break
        return total or None
