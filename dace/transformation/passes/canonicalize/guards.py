# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Shared guard analysis and the joint guard rewrite for the conditionals family.

Normal form: (1) a guard sits at its outermost invariant scope; (2) equal/opposite guards merge;
(3) store-only arms become selects in one map; (4) constant guards fold. ``guard_facts`` only
computes facts; ``NormalizeGuards`` runs the six design rows to a fixpoint. Row 6 drops a map axis
whose body runs only where the axis equals a loaded value.
"""

import ast
import copy
import enum
import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import sympy
from ordered_set import OrderedSet

from dace import SDFG, InterstateEdge, dtypes, graphlib, subsets, symbolic
from dace.data import Data, Scalar
from dace.memlet import Memlet
from dace.properties import CodeBlock, ListProperty, Property, make_properties
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import SubgraphView
from dace.sdfg.propagation import (
    propagate_memlets_nested_sdfg,
    propagate_memlets_scope,
    propagate_memlets_sdfg,
    propagate_states,
    reset_state_annotations,
)
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import (
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    SymbolResolver,
    block_writes,
    is_written,
    rehome_claimed_block,
)
from dace.sdfg.tasklet_utils import integer_division
from dace.symbolic_facts import DistinctGroup, PremiseKind
from dace.transformation import helpers as xfh
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.helpers import nest_state_subgraph, state_fission
from dace.transformation.interstate.condition_fusion import ConditionFusion
from dace.transformation.interstate.move_loop_invariant_if_up import MoveLoopInvariantIfUp, decide_known_guards
from dace.transformation.interstate.state_fusion import keep_start_block
from dace.transformation.passes.analysis.analysis import names_read_by_text
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR
from dace.transformation.passes.cpu_specialization.interchange_loops_into_lane_maps import move_blocks
from dace.transformation.passes.lift_trivial_if import LiftTrivialIf
from dace.transformation.passes.loop_fission import linear_blocks
from dace.transformation.passes.loop_invariant_code_motion import subset_in_bounds
from dace.transformation.passes.pattern_matching import PatternMatchAndApplyRepeated


class ArmKind(enum.Enum):
    """One branch arm shape."""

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
    """First conditioned branch, else None."""
    for pair in block.branches:
        if pair[0] is not None:
            return pair[0]
    return None


def symbolic_condition(text: str) -> sympy.Basic:
    """SymPy form of guard text via the house parser."""
    return symbolic.pystr_to_symbolic(text)


def branch_conditions(block: ConditionalBlock) -> tuple[sympy.Basic | None, ...]:
    """Parsed condition per branch, None for else."""
    parsed: list[sympy.Basic | None] = []
    for cond, branch in block.branches:
        if cond is None:
            parsed.append(None)
            continue
        try:
            parsed.append(symbolic_condition(cond.as_string))
        except (SyntaxError, TypeError, sympy.SympifyError):
            # Unparseable text stays opaque: never constant, never equal to another guard.
            parsed.append(UNKNOWN_CONDITION)
    return tuple(parsed)


def condition_reads(owner: SDFG, cond: CodeBlock) -> tuple[str, ...]:
    """Sorted names the guard reads."""
    found: OrderedSet[str] = OrderedSet()
    for name in cond.get_free_symbols():
        found.add(str(name))
    text = cond.as_string
    try:
        names = [*symbolic.arrays(text), *symbolic.scalars(text, owner.arrays)]
        names += symbolic.free_symbols_and_functions(text)
    except (SyntaxError, TypeError, sympy.SympifyError):
        # An operator sympy cannot hold (``a @ b``): the guard is opaque, and its code's free symbols name its reads
        names = []
    for name in names:
        found.add(str(name))
    return tuple(sorted(found))


def enclosing_entries(state: SDFGState, node: nodes.Node) -> list[nodes.MapEntry]:
    """Enclosing map entries, innermost first."""
    entries: list[nodes.MapEntry] = []
    scope = state.entry_node(node)
    while scope is not None:
        if isinstance(scope, nodes.MapEntry):
            entries.append(scope)
        scope = state.entry_node(scope)
    return entries


def invariant_scope(block: ConditionalBlock, reads: OrderedSet[str]) -> ControlFlowRegion | nodes.MapEntry | None:
    """Outermost scope where reads are unchanged; binding loops/maps and clobbering edges stop promotion."""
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
    """Single non-empty straight-line state, else None."""
    for edge in region.edges():
        if edge.data.assignments or not edge.data.is_unconditional():
            return None
    states = [block for block in region.nodes() if isinstance(block, SDFGState)]
    if len(states) != len(list(region.nodes())):
        return None
    full = [state for state in states if state.number_of_nodes() > 0]
    return full[0] if len(full) == 1 else None


def is_elementwise(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether the map holds only scalar tasklets writing single elements without WCR."""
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
    """Single top-level elementwise map of ``region``, else None."""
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
    """Single provably-one-element store of ``state`` with its edge."""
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
    """Whether every block only writes through tasklets, with no maps or control."""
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
    """Kind of one arm region: map first, then single element, then stores, else mixed."""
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
            except (SyntaxError, TypeError, sympy.SympifyError):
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


def innermost_loop(sdfg: SDFG, block: ConditionalBlock) -> LoopRegion | None:
    """The innermost loop around ``block`` within ``sdfg``, or ``None`` outside every loop."""
    region = block.parent_graph
    while region is not None and region is not sdfg:
        if isinstance(region, LoopRegion):
            return region
        region = region.parent_graph
    return None


def fresh_before_conditional(loop: LoopRegion, block: ConditionalBlock, name: str) -> bool:
    """Whether one state of ``loop`` writes ``name`` and dominates ``block``, so the conditional reads this iteration's value."""
    writers = [s for s in loop.all_control_flow_blocks() if isinstance(s, SDFGState) and block_writes(s, name)]
    if len(writers) != 1:
        return False
    try:
        dominators = graphlib.immediate_dominators(loop.nx, loop.start_block)
    except (ValueError, graphlib.NetworkXError):
        return False
    seen: set[ControlFlowBlock] = set()
    node: ControlFlowBlock | None = block
    while node is not None and node not in seen:
        seen.add(node)
        node = dominators.get(node)
    return writers[0] in seen


def demoted_guards(sdfg: SDFG, block: ConditionalBlock, tested: set[str]) -> dict[str, str]:
    """The demoted guard scalars among ``tested``, each with the select's connector its test reads."""
    loop = innermost_loop(sdfg, block)
    if loop is None:
        return {}
    return {
        name: f"_in_{name}"
        for name in sorted(tested)
        if isinstance(sdfg.arrays.get(name), Scalar)
        and sdfg.arrays[name].transient
        and fresh_before_conditional(loop, block, name)
    }


def stores_safe_unguarded(sdfg: SDFG, block: ConditionalBlock, arms: list[ChainArm]) -> bool:
    """Whether every chain arm may run on every path: no integer division, conditions over symbols only."""
    tested = {str(symbol) for cond, state in arms if cond is not None for symbol in cond.get_free_symbols()}
    # A demoted guard reads a scalar the loop writes fresh each iteration: only the remaining containers refuse.
    demoted = demoted_guards(sdfg, block, tested)
    if (tested & set(sdfg.arrays)) - set(demoted):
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


def body_written(region: ControlFlowRegion) -> set[str]:
    """The containers a value edge writes somewhere under ``region``."""
    return {
        node.data
        for state in [block for block in region.all_control_flow_blocks() if isinstance(block, SDFGState)]
        for node in state.data_nodes()
        if is_written(state, node)
    }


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
            # A demoted guard no longer has its interstate assignment: the body's dataflow writes it instead.
            inner |= body_written(region)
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
    conds = [cond for cond, state in arms]
    # A demoted guard is a scalar container now: spell its test over the wired connector the select reads.
    tested = {str(symbol) for cond, state in arms if cond is not None for symbol in cond.get_free_symbols()}
    # The guards come from the pristine graph the safety check walked, before the merged state joins the loop.
    guards = demoted_guards(sdfg, block, tested)
    merged = parent.add_state(f"{block.label}_select", is_start_block=parent.start_block is block)
    rewired: list[CodeBlock | None] = []
    for cond in conds:
        if cond is None:
            rewired.append(None)
            continue
        text = cond.as_string
        for name, connector in guards.items():
            text = re.sub(rf"\b{re.escape(name)}\b", connector, text)
        rewired.append(CodeBlock(text))
    selects: dict[str, nodes.Tasklet] = {}
    for (name, element), storing in targets.items():
        keeps_old = not has_else or len(storing) != len(arms)
        selects[name] = merged.add_tasklet(
            f"select_{name}",
            {f"__v{i}": None for i in storing}
            | ({"__old": None} if keeps_old else {})
            | dict.fromkeys(guards.values()),
            {"__o": None},
            select_code(rewired, has_else, None if len(targets) == 1 else storing),
        )
        for guard, connector in guards.items():
            merged.add_edge(merged.add_read(guard), None, selects[name], connector, Memlet(f"{guard}[0]"))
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
    """The single conditioned branch of a block, else None."""
    if len(block.branches) != 1 or block.branches[0][0] is None:
        return None
    return block.branches[0]


def changed_by(block: ConditionalBlock) -> set[str]:
    """Names a block may change: assigned symbols, loop variables, written containers."""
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
    """Whether other is provably equal or opposite to guard."""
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
    """Merge a second guard into the first when equal or opposite."""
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
    """Move symbol loads between outer and inner tests above the outer guard."""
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
    """Fold a guard alone in its parent branch into the parent guard."""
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
    """Lift branches of a guard alone in an else into the parent."""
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
    """Whether a region is still part of its SDFG."""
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
    """Apply merges rooted at a region guards and queue changed regions."""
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
    """Merge equal and opposite guards and fold nested-alone guards to a fixpoint."""
    merged = 0
    # Every region once, nested SDFGs included
    pending = deque(sdfg.all_control_flow_regions(recursive=True))
    verdicts: Verdicts = {}
    while pending:
        merged += merge_region(pending.popleft(), pending, verdicts)
    return merged or None


def equality_term(term: ast.expr, param: str) -> str | None:
    """Name x of guard term x == param, else None."""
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
    """Top-level and-terms of a condition, or None."""
    try:
        tree = ast.parse(condition, mode="eval").body
    except SyntaxError:
        return None
    return list(tree.values) if isinstance(tree, ast.BoolOp) and isinstance(tree.op, ast.And) else [tree]


def scalar_load(inner: SDFG, name: str, param: str) -> tuple[str, subsets.Subset] | None:
    """Single write loading transient scalar ``name`` from an array it never writes, at a ``param``-free index."""
    desc = inner.arrays.get(name)
    if desc is None:
        values = [
            rhs for edge in inner.all_interstate_edges() for lhs, rhs in edge.data.assignments.items() if lhs == name
        ]
        if len(values) != 1:
            return None
        try:
            subscript = ast.parse(values[0].strip(), mode="eval").body
        except SyntaxError:
            return None
        if not isinstance(subscript, ast.Subscript) or not isinstance(subscript.value, ast.Name):
            return None
        source = subscript.value.id
        if source not in inner.arrays or inner.arrays[source].transient:
            return None
        axes = subscript.slice.elts if isinstance(subscript.slice, ast.Tuple) else [subscript.slice]
        index = subsets.Range([[symbolic.pystr_to_symbolic(ast.unparse(axis))] * 2 + [1] for axis in axes])
        if param in {str(s) for s in index.free_symbols}:
            return None
        if any(n.data == source and is_written(st, n) for st in inner.states() for n in st.data_nodes()):
            return None
        return source, index
    if not desc.transient or desc.total_size != 1:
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
    """Whether a data fact bounds every array entry in [low, high]."""
    for fact in SymbolResolver().data_facts_at(inner.start_block, array):
        if not (fact.kind is PremiseKind.BOUND or fact.is_distinct(DistinctGroup.ALL)) or fact.sentinel is not None:
            continue
        if fact.lo is None or fact.hi is None:
            continue
        if symbolic.simplify(fact.lo - low).is_nonnegative and symbolic.simplify(high - fact.hi).is_nonnegative:
            return True
    return False


def widen(memlet: Any, param: str, low: Any, high: Any, shape: Any) -> None:
    """Widen a memlet over every value a param takes in [low, high]."""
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
    """Drop an equality-guarded axis and bind its param to the loaded value."""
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
    """Rewrite the first qualifying axis, if any."""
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


def identifiers_in(expr: str) -> set[str]:
    """Bare identifiers in expression source."""
    return set(re.findall(r"\b[A-Za-z_]\w*\b", expr))


def single_meaningful_conditional(inner: SDFG) -> ConditionalBlock | None:
    """Sole conditional block when every other block is an empty state, else None."""
    cbs = [b for b in inner.nodes() if isinstance(b, ConditionalBlock)]
    if len(cbs) != 1:
        return None
    for b in inner.nodes():
        if b is cbs[0]:
            continue
        if not isinstance(b, SDFGState) or b.number_of_nodes() != 0:
            return None
    return cbs[0]


def staged_guard(
    inner: SDFG,
    map_params: Iterable[str] | None = None,
    symbol_mapping: Mapping[str, Any] | None = None,
) -> bool:
    """Whether ``inner`` is one single-arm guard after non-empty transient-writing states whose staged test depends on ``map_params``."""
    cbs = [b for b in inner.nodes() if isinstance(b, ConditionalBlock)]
    if len(cbs) != 1 or len(cbs[0].branches) != 1 or cbs[0].branches[0][0] is None:
        return False
    prelude = [b for b in inner.nodes() if b is not cbs[0]]
    if not prelude or not all(isinstance(b, SDFGState) for b in prelude):
        return False
    if all(b.number_of_nodes() == 0 for b in prelude):
        return False
    if not all(inner.arrays[node.data].transient for b in prelude for node in b.data_nodes() if is_written(b, node)):
        return False
    if any(not isinstance(node, (nodes.AccessNode, nodes.Tasklet)) for b in prelude for node in b.nodes()):
        return True  # Fail closed: unanalyzed staging dataflow may carry the parameter.
    parent_node = inner.parent_nsdfg_node
    if map_params is None:
        state = inner.parent
        if isinstance(parent_node, nodes.NestedSDFG) and isinstance(state, SDFGState):
            found: set[str] = set()
            scope = state.entry_node(parent_node)
            while scope is not None:
                if isinstance(scope, nodes.MapEntry):
                    found |= {str(p) for p in scope.map.params}
                scope = state.entry_node(scope)
            map_params = found
        else:
            map_params = set(inner.symbols)
    params = {str(p) for p in map_params}
    if not params:
        return False
    if symbol_mapping is None:
        symbol_mapping = parent_node.symbol_mapping if isinstance(parent_node, nodes.NestedSDFG) else {}
    mapping = dict(symbol_mapping)

    def depends(name: str) -> bool:
        if name in params:
            return True
        if name in mapping:
            _, resolved_syms = resolve_through_mapping(CodeBlock(name), mapping)
            return bool(resolved_syms & params)
        return False

    def expr_depends(expr: str) -> bool:
        return any(depends(name) for name in identifiers_in(expr))

    def names_depend(names: Iterable[str]) -> bool:
        return any(depends(str(name)) for name in names)

    assignments = [(lhs, rhs) for edge in inner.all_interstate_edges() for lhs, rhs in edge.data.assignments.items()]
    tainted: set[str] = set()
    tainted_symbols: set[str] = {name for name in inner.symbols if depends(name)}
    changed = True
    while changed:
        changed = False
        for lhs, rhs in assignments:
            if lhs not in tainted_symbols and (
                expr_depends(rhs) or any(name in tainted or name in tainted_symbols for name in identifiers_in(rhs))
            ):
                tainted_symbols.add(lhs)
                changed = True
        for state in prelude:
            tainted_nodes: set[nodes.Tasklet] = {
                node
                for node in state.nodes()
                if isinstance(node, nodes.Tasklet)
                and (
                    expr_depends(node.code.as_string)
                    or any(name in tainted_symbols for name in identifiers_in(node.code.as_string))
                )
            }
            state_changed = True
            while state_changed:
                state_changed = False
                for edge in state.edges():
                    subset_syms: set[str] = set()
                    for subset in (edge.data.subset, edge.data.other_subset):
                        if subset is not None:
                            subset_syms |= {str(s) for s in subset.free_symbols}
                    dep = names_depend(subset_syms)
                    src_taint = (
                        edge.src.data in tainted
                        if isinstance(edge.src, nodes.AccessNode)
                        else edge.src in tainted_nodes
                    )
                    if not (dep or src_taint):
                        continue
                    if isinstance(edge.dst, nodes.Tasklet):
                        if edge.dst not in tainted_nodes:
                            tainted_nodes.add(edge.dst)
                            state_changed = changed = True
                    elif (
                        isinstance(edge.dst, nodes.AccessNode)
                        and is_written(state, edge.dst)
                        and edge.dst.data not in tainted
                    ):
                        tainted.add(edge.dst.data)
                        state_changed = changed = True
    cond = cbs[0].branches[0][0]
    return any(depends(name) or name in tainted or name in tainted_symbols for name in identifiers_in(cond.as_string))


def resolve_through_mapping(cond: CodeBlock, symbol_mapping: dict[str, Any]) -> tuple[str, set[str]]:
    """Rewrite ``cond`` to outer-scope names via mapping; return text and free symbols."""
    expr = symbolic.pystr_to_symbolic(cond.as_string)
    # Simultaneous: the outer names may swap the inner ones (``{i: j, j: i}``).
    repl = {
        s: symbolic.pystr_to_symbolic(str(symbol_mapping[str(s)]))
        for s in expr.free_symbols
        if str(s) in symbol_mapping and str(symbol_mapping[str(s)]) != str(s)
    }
    resolved = expr.subs(repl, simultaneous=True) if repl else expr
    return symbolic.symstr(resolved), {str(s) for s in resolved.free_symbols}


def inner_assignments(ns: nodes.NestedSDFG) -> dict[str, str]:
    """Symbols assigned on body edges; multi-assigned map to None."""
    defs: dict[str, str] = {}
    for e in ns.sdfg.all_interstate_edges():
        for lhs, rhs in e.data.assignments.items():
            defs[lhs] = None if lhs in defs else rhs
    return defs


def connector_reads(ns: nodes.NestedSDFG, state: SDFGState) -> dict[str, set[str]]:
    """Free symbols per input connector memlet."""
    reads: dict[str, set[str]] = {}
    for e in state.in_edges(ns):
        if e.dst_conn is None or e.data.is_empty():
            continue
        syms = {str(s) for s in e.data.subset.free_symbols} if e.data.subset is not None else set()
        reads[e.dst_conn] = syms
    return reads


def condition_invariant(
    cond: CodeBlock, ns: nodes.NestedSDFG, state: SDFGState, map_params: set[str], allow_inner_defs: bool = True
) -> bool:
    """Whether ``cond`` is invariant over the map; per-element masks refuse. Body defs only with ``allow_inner_defs``."""
    defs = inner_assignments(ns)
    reads = connector_reads(ns, state)
    mapping = ns.symbol_mapping
    # The hoisted guard runs where the map entry is. At host level it can only read data the host can.
    entry = state.entry_node(ns)
    host_level = entry is not None and not is_devicelevel_gpu(state.sdfg, state, entry)

    def readable_at_guard(conn: str) -> bool:
        if not host_level:
            return True
        for e in state.in_edges_by_connector(ns, conn):
            source = state.memlet_path(e)[0].src
            if isinstance(source, nodes.AccessNode) and not dtypes.can_access(
                dtypes.ScheduleType.CPU_Multicore, source.desc(state.sdfg).storage
            ):
                return False
        return True

    def written_in_body(conn: str) -> bool:
        # A container the map body itself writes (a demoted guard staged in from ``cond[i]``) holds a value per
        # element, however plainly the connector's own memlet reads it. One the state writes beside the map (a copy
        # into it) is not there above the state, where the hoisted guard would read it.
        for e in state.in_edges_by_connector(ns, conn):
            source = state.memlet_path(e)[0].src
            if isinstance(source, nodes.AccessNode) and state.in_degree(source) > 0:
                return True
        return False

    def qualifies(name: str, depth: int) -> bool:
        if depth > 8:  # pathological definition chain; refuse rather than recurse
            return False
        # A body-local definition SHADOWS the value threaded in through
        # ``symbol_mapping``, so it has to be consulted first. Reading the
        # mapping first would call a symbol invariant on the strength of its
        # outer value while the body reassigns it per element.
        if name in defs:
            rhs = defs[name]
            if rhs is None or not allow_inner_defs:
                return False
            return all(qualifies(s, depth + 1) for s in free_names(rhs))
        if name in mapping:
            resolved, resolved_syms = resolve_through_mapping(CodeBlock(name), mapping)
            return not (resolved_syms & map_params)
        if name in reads:
            # A data container read through a connector: invariant exactly when
            # the memlet that brings it in does not index by a map parameter and
            # the body does not write it.
            return (
                not (reads[name] & map_params)
                and name not in ns.out_connectors
                and not written_in_body(name)
                and readable_at_guard(name)
            )
        # Not a map parameter and not defined anywhere we can see: it is an
        # outer-scope symbol, constant for the whole map.
        return name not in map_params

    return all(qualifies(s, 0) for s in {str(x) for x in cond.get_free_symbols()})


def free_names(expr: str) -> frozenset[str]:
    """Names an interstate RHS reads, including subscripted containers."""
    return names_read_by_text(expr)


def sole_map_hoist_candidate(
    sdfg: SDFG, require_full_hoist: bool = False, target: nodes.MapEntry | None = None
) -> tuple[SDFGState, nodes.MapEntry, nodes.NestedSDFG, ConditionalBlock] | None:
    """Single-map state whose body is one invariant guard."""
    # ``allow_inner_defs=False``: this path re-expresses the condition through
    # ``symbol_mapping`` only, so a body-defined condition symbol would be left
    # behind undefined. Those reach the guard via ``inner_hoist_candidate`` instead.
    for st, me, ns, cb in hoist_candidates(sdfg, False, require_full_hoist, target):
        if st.entry_node(me) is None and sole_top_level_map(st, me):
            return st, me, ns, cb
    return None


def sole_top_level_map(st: SDFGState, me: nodes.MapEntry) -> bool:
    """Whether the state is one top map wired through access nodes only."""
    top = [n for n in st.nodes() if st.entry_node(n) is None]
    if len([n for n in top if isinstance(n, nodes.MapEntry)]) != 1:
        return False
    if any(not isinstance(n, (nodes.MapEntry, nodes.MapExit, nodes.AccessNode)) for n in top):
        return False
    # Every top-level node must actually be wired through the map. Being an
    # nodes.AccessNode is not enough: a second, map-free component in the same
    # state (the ``a -> b`` copy StateFusion merges in for ``b[:] = a[:]``)
    # would be swept into the conditional along with the map, so with a
    # single-branch guard it would stop running when the guard is false --
    # silently wrong, since it was unconditional before.
    mx = st.exit_node(me)
    for n in top:
        if n is me or n is mx:
            continue
        if not any(e.dst is me for e in st.out_edges(n)) and not any(e.src is mx for e in st.in_edges(n)):
            return False
    return True


def match_equal_guards(
    sdfg: SDFG, target: nodes.MapEntry | None = None
) -> tuple[SDFGState, nodes.MapEntry, list[nodes.NestedSDFG]] | None:
    """Single-map state whose guards unswitch together."""
    for sd in sdfg.all_sdfgs_recursive():
        for st in sd.states():
            for me in [n for n in st.nodes() if isinstance(n, nodes.MapEntry) and st.entry_node(n) is None]:
                if target is not None and me is not target:
                    continue
                guards = equal_guards_at(st, me)
                if guards is not None and sole_top_level_map(st, me):
                    return st, me, guards
    return None


def equal_guards_at(st: SDFGState, me: nodes.MapEntry) -> list[nodes.NestedSDFG] | None:
    """Guard nested SDFGs of a map body that unswitch together, else None."""
    body = [n for n in st.nodes() if st.entry_node(n) is me]
    if any(not isinstance(n, (nodes.NestedSDFG, nodes.Tasklet, nodes.AccessNode, nodes.MapExit)) for n in body):
        return None
    map_params = {str(p) for p in me.map.params}
    guards: list[nodes.NestedSDFG] = []
    conditions: list[str] = []
    for ns in (n for n in body if isinstance(n, nodes.NestedSDFG)):
        if staged_guard(ns.sdfg, map_params, ns.symbol_mapping):
            # A demoted guard (``cond[i]`` staged into a scalar) still predicates its work: its test reads a value
            # the body loads per element, so no invariant guard equals it and unswitching one around it would only
            # duplicate the map.
            return None
        cb = single_meaningful_conditional(ns.sdfg)
        if cb is None or len(cb.branches) != 1 or cb.branches[0][0] is None or not cb.branches[0][1].nodes():
            continue
        guards.append(ns)
        conditions.append(outer_condition(st, ns, cb.branches[0][0]))
    unguarded = any(isinstance(n, (nodes.Tasklet, nodes.NestedSDFG)) and n not in guards for n in body)
    # A lone guard with nothing beside it is ``sole_map_hoist_candidate``'s case.
    if not guards or (len(guards) == 1 and not unguarded):
        return None
    if not all(symbolic.guards_equal(conditions[0], c) for c in conditions[1:]):
        return None
    mx = st.exit_node(me)
    written = {e.data.data for e in st.in_edges(mx) if e.data.data is not None}
    written |= {n.data for n in body if isinstance(n, nodes.AccessNode) and st.in_degree(n) > 0}
    for ns in guards:
        # The arm without the guards drops them, and what the body reads of their value with them
        for e in st.out_edges(ns):
            if isinstance(e.dst, nodes.AccessNode) and any(
                o.dst is not mx and o.dst not in guards for o in st.out_edges(e.dst)
            ):
                return None
        cond = single_meaningful_conditional(ns.sdfg).branches[0][0]
        if not condition_invariant(cond, ns, st, map_params, allow_inner_defs=False):
            return None
        names = {str(x) for x in cond.get_free_symbols()}
        for e in st.in_edges(ns):
            if e.dst_conn in names and (e.data.data in written or source_written(st, e, written)):
                return None
    return guards


def source_written(st: SDFGState, edge, written: set[str]) -> bool:
    """Whether the outer end of an edge memlet path is written by the map."""
    source = st.memlet_path(edge)[0].src
    return isinstance(source, nodes.AccessNode) and source.data in written


def outer_condition(st: SDFGState, ns: nodes.NestedSDFG, cond: CodeBlock) -> str:
    """Guard condition in outer-scope names; connectors as the brought-in element."""
    resolved, resolved_syms = resolve_through_mapping(cond, ns.symbol_mapping)
    for e in st.in_edges(ns):
        if e.dst_conn is not None and not e.data.is_empty() and e.dst_conn in identifiers_in(resolved):
            outer = e.data.data
            # A subscripted connector is the whole outer array: its own subscript already names the element.
            whole = isinstance(st.sdfg.arrays[outer], Scalar) or e.dst_conn in symbolic.arrays(resolved)
            resolved = substitute_name(resolved, e.dst_conn, outer if whole else f"{outer}[{e.data.subset}]")
    return resolved


def branch_holds_a_map(cb: ConditionalBlock) -> bool:
    """Whether any branch contains a map."""
    return any(
        isinstance(n, nodes.MapEntry) for cond, branch in cb.branches for bst in branch.states() for n in bst.nodes()
    )


def enclosing_map_params(st: SDFGState, me: nodes.MapEntry) -> set[str]:
    """Params of every map enclosing a node."""
    params: set[str] = set()
    scope = st.entry_node(me)
    while scope is not None:
        assert isinstance(scope, nodes.MapEntry)
        params |= {str(p) for p in scope.map.params}
        scope = st.entry_node(scope)
    return params


def hoist_candidates(
    sdfg: SDFG, allow_inner_defs: bool = True, require_full_hoist: bool = False, target: nodes.MapEntry | None = None
):
    """Yield every map-body guard invariant over its own map params."""
    # ``states()`` stops at the nested-SDFG boundary, so recurse explicitly:
    # after an inner map is isolated, its guard lives one nesting level down.
    for sd in sdfg.all_sdfgs_recursive():
        for st in sd.states():
            for me in [n for n in st.nodes() if isinstance(n, nodes.MapEntry) and (target is None or n is target)]:
                cand = hoistable_at(st, me, allow_inner_defs, require_full_hoist)
                if cand is not None:
                    yield cand


def hoistable_at(
    st: SDFGState, me: nodes.MapEntry, allow_inner_defs: bool, require_full_hoist: bool
) -> tuple[SDFGState, nodes.MapEntry, nodes.NestedSDFG, ConditionalBlock] | None:
    """Hoist candidate at one map entry."""
    cand = candidate_at(st, me, allow_inner_defs)
    if cand is None:
        return None
    # A guard whose branch still contains a map is exactly what
    # the row-3 guard sink produces when it pushes a guard down to
    # co-locate inner maps for fusion. Hoisting it back one level
    # would undo that and the two passes would trade the guard back
    # and forth. Taking it only when it clears the ENTIRE chain
    # breaks the tie: the guard leaves the nest altogether, which
    # is a strict win and not a move the sink will reverse
    # (it only ever pushes a guard into maps below it).
    if require_full_hoist or branch_holds_a_map(cand[3]):
        outer = enclosing_map_params(st, me)
        if outer and not all(
            condition_invariant(c, cand[2], st, outer, allow_inner_defs)
            for c, branch in cand[3].branches
            if c is not None
        ):
            return None
    return cand


def split_map_producers(sdfg: SDFG, require_full_hoist: bool = False, target: nodes.MapEntry | None = None) -> bool:
    """Split producer dataflow off a hoistable single-map state."""
    for st, me, *guard in hoist_candidates(sdfg, False, require_full_hoist, target):
        if st.entry_node(me) is not None:
            continue
        top = [n for n in st.nodes() if st.entry_node(n) is None]
        if len([n for n in top if isinstance(n, nodes.MapEntry)]) != 1:
            continue
        producers = [n for n in top if not isinstance(n, (nodes.AccessNode, nodes.MapEntry, nodes.MapExit))]
        if not producers:
            continue
        after_map = sdutil.find_downstream_nodes(st.exit_node(me), st)
        if any(n in after_map or me not in sdutil.find_downstream_nodes(n, st) for n in producers):
            continue
        state_fission(SubgraphView(st, producers))
        return True
    return False


def split_off_first_map(sdfg: SDFG, require_full_hoist: bool = False, target: nodes.MapEntry | None = None) -> bool:
    """Split a hoistable map with its reads into its own state."""
    for st, me, *guard in hoist_candidates(sdfg, False, require_full_hoist, target):
        if st.entry_node(me) is not None:
            continue
        top_maps = [n for n in st.nodes() if isinstance(n, nodes.MapEntry) and st.entry_node(n) is None]
        if len(top_maps) < 2:
            continue
        for first in top_maps:
            upstream = [
                n
                for n in sdutil.find_upstream_nodes(first, st)
                if n is not first and not isinstance(n, nodes.AccessNode) and st.entry_node(n) is None
            ]
            if upstream:
                continue
            scope = st.scope_subgraph(first, include_entry=True, include_exit=True).nodes()
            readers = [e.src for e in st.in_edges(first) if isinstance(e.src, nodes.AccessNode)]
            # A node other maps write as well would pull them along: running first, this map writes one of its own
            first_exit = st.exit_node(first)
            writers: list[nodes.AccessNode] = []
            for edge in list(st.out_edges(first_exit)):
                if isinstance(edge.dst, nodes.AccessNode) and any(
                    e.src is not first_exit for e in st.in_edges(edge.dst)
                ):
                    st.remove_edge(edge)
                    writer = st.add_access(edge.dst.data)
                    st.add_edge(first_exit, edge.src_conn, writer, edge.dst_conn, edge.data)
                    writers.append(writer)
            state_fission(SubgraphView(st, list(scope) + readers + writers), allow_isolated_nodes=False)
            return bool(st.nodes())
    return False


def candidate_at(
    st: SDFGState, me: nodes.MapEntry, allow_inner_defs: bool = True
) -> tuple[SDFGState, nodes.MapEntry, nodes.NestedSDFG, ConditionalBlock] | None:
    """Hoist candidate rooted at one map entry."""
    body = [n for n in st.nodes() if st.entry_node(n) is me]
    nsdfgs = [n for n in body if isinstance(n, nodes.NestedSDFG)]
    if len(nsdfgs) != 1 or any(not isinstance(n, (nodes.NestedSDFG, nodes.MapExit, nodes.AccessNode)) for n in body):
        return None
    ns = nsdfgs[0]
    cb = single_meaningful_conditional(ns.sdfg)
    if cb is None:
        return None
    # A branch containing further maps is NOT a reason to refuse. The condition
    # is evaluated at the conditional, outside every branch-nested map, so it
    # cannot depend on their parameters; invariance w.r.t. the map being hoisted
    # past is the whole soundness requirement and is checked below. Refusing
    # here would pin a fully invariant guard inside the first level of a chain,
    # since after one hoist the guard's own branch always contains the map it
    # just cleared.
    map_params = {str(p) for p in me.map.params}
    if not all(
        condition_invariant(cond, ns, st, map_params, allow_inner_defs) for cond, _b in cb.branches if cond is not None
    ):
        return None
    # A branch with no blocks has no start block to splice in its place, and
    # ``start_block`` raises on a node-less region rather than returning None.
    if any(not branch.nodes() for cond, branch in cb.branches):
        return None
    return st, me, ns, cb


def inner_hoist_candidate(
    sdfg: SDFG, require_full_hoist: bool = False, target: nodes.MapEntry | None = None
) -> tuple[SDFGState, nodes.MapEntry, nodes.NestedSDFG, ConditionalBlock] | None:
    """Guard invariant over an inner map of a chain."""
    for st, me, ns, cb in hoist_candidates(sdfg, True, require_full_hoist, target):
        if st.entry_node(me) is None:
            continue
        if liftable_prelude(ns, st, {str(p) for p in me.map.params}) is None:
            continue
        return st, me, ns, cb
    return None


def liftable_prelude(ns: nodes.NestedSDFG, state: SDFGState, map_params: set[str]) -> dict[str, str] | None:
    """Body assignments re-expressed outside the map; None when a def needs map params."""
    conn_expr: dict[str, str] = {}
    for e in state.in_edges(ns):
        if e.dst_conn is None or e.data.is_empty() or e.data.data is None:
            continue
        if e.data.subset is not None and ({str(s) for s in e.data.subset.free_symbols} & map_params):
            continue
        subset = str(e.data.subset) if e.data.subset is not None else ""
        conn_expr[e.dst_conn] = f"{e.data.data}[{subset}]" if subset else e.data.data

    lifted: dict[str, str] = {}
    for lhs, rhs in inner_assignments(ns).items():
        if rhs is None:
            return None
        names = free_names(rhs)
        if names & map_params:
            return None
        expr = rhs
        # A subscripted connector stays: it is the whole array, and the subscript already names the element.
        for name in names - symbolic.arrays(rhs):
            if name in conn_expr:
                expr = substitute_name(expr, name, conn_expr[name])
            elif name in ns.symbol_mapping:
                expr = substitute_name(expr, name, str(ns.symbol_mapping[name]))
            elif name in lifted:
                continue
            elif name in inner_assignments(ns):
                return None  # depends on a definition we have not lifted yet
        lifted[lhs] = expr
    return lifted


def substitute_name(expr: str, name: str, replacement: str) -> str:
    """Whole-word name replacement for subscripted connectors sympy cannot name."""
    return re.sub(rf"\b{re.escape(name)}\b", f"({replacement})", expr)


def replace_conditional_with_branch(inner: SDFG, cb_label: str, branch: ControlFlowRegion):
    """Splice a branch body in place of a conditional block."""
    cb = next(b for b in inner.nodes() if isinstance(b, ConditionalBlock) and b.label == cb_label)
    cb_was_start = inner.start_block is cb
    in_edges = [(e.src, copy.deepcopy(e.data)) for e in inner.in_edges(cb)]
    out_edges = [(e.dst, copy.deepcopy(e.data)) for e in inner.out_edges(cb)]
    for e in list(inner.in_edges(cb)) + list(inner.out_edges(cb)):
        inner.remove_edge(e)
    inner.remove_node(cb)

    bb = list(branch.nodes())
    bstart = branch.start_block
    node_map = {}
    for b in bb:
        nb = copy.deepcopy(b)
        node_map[b] = nb
        inner.add_node(nb, is_start_block=(cb_was_start and b is bstart), ensure_unique_name=True)
    for e in branch.edges():
        inner.add_edge(node_map[e.src], node_map[e.dst], copy.deepcopy(e.data))
    if cb_was_start:
        inner.start_block = inner.node_id(node_map[bstart])

    # Reconnect the spliced body in place of the conditional. Dropping these
    # would strand it: the guard is only the start block when nothing precedes
    # it, and a prelude state assigning the condition always does.
    for src, data in in_edges:
        inner.add_edge(src, node_map[bstart], data)
    if out_edges:
        sinks = [node_map[b] for b in bb if branch.out_degree(b) == 0] or [node_map[bstart]]
        for dst, data in out_edges:
            for sink in sinks:
                inner.add_edge(sink, dst, copy.deepcopy(data))


def isolate_inner_map(st: SDFGState, me: nodes.MapEntry, ns: nodes.NestedSDFG, cb: ConditionalBlock) -> bool:
    """Wrap an inner map in a nested SDFG so its guard can land between maps; maps cannot hold conditionals."""
    map_params = {str(p) for p in me.map.params}
    if liftable_prelude(ns, st, map_params) is None:
        return False

    subgraph = st.scope_subgraph(me, include_entry=True, include_exit=True)
    wrapper = nest_state_subgraph(st.sdfg, st, subgraph, name=f"{me.map.label}_guard_scope")

    # The guard's definitions now belong one level out, in the wrapper's
    # own CFG; leaving copies behind would keep the condition looking
    # body-defined (and so non-invariant) to the next match.
    inner_ns = next(
        n for w in wrapper.sdfg.states() for n in w.nodes() if isinstance(n, nodes.NestedSDFG) and n.sdfg is ns.sdfg
    )
    inner_st = next(w for w in wrapper.sdfg.states() if inner_ns in w.nodes())
    # Recompute against the wrapper's own memlets: nesting re-bases data
    # names and subsets, so expressions built from the outer state would
    # read the wrong element here.
    # ``{}`` means the condition needs nothing lifted (it already reads only
    # outer-scope symbols); only ``None`` means it cannot be expressed here.
    lifted = liftable_prelude(inner_ns, inner_st, map_params)
    if lifted is None:
        return False
    lifted_types: dict[str, dtypes.typeclass] = {}
    for e in inner_ns.sdfg.all_interstate_edges():
        new_symbols = e.data.new_symbols(inner_ns.sdfg, inner_ns.sdfg.symbols)
        for lhs in list(e.data.assignments.keys()):
            if lhs in lifted:
                lifted_types[lhs] = inner_ns.sdfg.symbols.get(lhs, new_symbols.get(lhs))
                del e.data.assignments[lhs]
    for lhs in lifted:
        inner_ns.symbol_mapping[lhs] = symbolic.pystr_to_symbolic(lhs)
        if lhs not in inner_ns.sdfg.symbols:
            inner_ns.sdfg.add_symbol(lhs, lifted_types[lhs])

    if not lifted:
        return True  # nothing to lift; isolating the map was the whole job

    # Put the lifted definitions on the wrapper's entry edge, so they are
    # evaluated once per parent-map element instead of once per inner one.
    pre = wrapper.sdfg.add_state(f"{me.map.label}_guard_pre", is_start_block=True)
    wrapper.sdfg.add_edge(pre, inner_st, InterstateEdge(assignments=lifted))
    for lhs in lifted:
        if lhs not in wrapper.sdfg.symbols:
            wrapper.sdfg.add_symbol(lhs, lifted_types[lhs])

    # The lifted expressions were written in the *outer* scope's names, so
    # any symbol they read (the parent map's parameter in ``a[i]``) has to
    # be threaded into the wrapper -- nesting ran before they existed.
    outer_symbols = st.sdfg.symbols
    for expr in lifted.values():
        for name in identifiers_in(expr):
            if name in wrapper.sdfg.arrays or name in lifted:
                continue
            if name not in wrapper.symbol_mapping:
                wrapper.symbol_mapping[name] = symbolic.pystr_to_symbolic(name)
            if name not in wrapper.sdfg.symbols:
                wrapper.sdfg.add_symbol(name, outer_symbols.get(name, dtypes.int64))
    return True


def move_map_guard(st: SDFGState, me: nodes.MapEntry, ns: nodes.NestedSDFG, cb: ConditionalBlock):
    """Replace a single-map state with one map copy per guard branch."""
    conditions = [None if cond is None else CodeBlock(outer_condition(st, ns, cond)) for cond, _ in cb.branches]
    # The last branch takes the state itself, spliced while it still hangs in the tree, the others a copy each
    states = [copy.deepcopy(st) for _ in cb.branches[:-1]] + [st]
    replace_conditional_with_branch(ns.sdfg, cb.label, cb.branches[-1][1])
    cfg, in_edges, out_edges, is_start = detach_state(st)

    outer_cb = ConditionalBlock(label=f"{st.label}_guard")
    for (_, branch), outer_cond, new_st in zip(cb.branches, conditions, states):
        if new_st is not st:
            new_ns = next(
                n for n in new_st.nodes() if isinstance(n, nodes.NestedSDFG) and n.sdfg.label == ns.sdfg.label
            )
            replace_conditional_with_branch(new_ns.sdfg, cb.label, branch)
        wrap = ControlFlowRegion(label=f"{st.label}_branch_{len(outer_cb.branches)}")
        wrap.add_node(new_st, is_start_block=True, ensure_unique_name=True)
        outer_cb.add_branch(outer_cond, wrap)

    attach_guard(cfg, outer_cb, in_edges, out_edges, is_start)


def detach_state(st: SDFGState) -> tuple[ControlFlowRegion, list, list, bool]:
    """Take ``st`` out of its parent CFG: the parent, ``st``'s in and out edges and whether it was the start block."""
    cfg = st.parent_graph
    in_edges, out_edges = list(cfg.in_edges(st)), list(cfg.out_edges(st))
    is_start = cfg.start_block is st
    for e in in_edges + out_edges:
        cfg.remove_edge(e)
    cfg.remove_node(st)
    return cfg, in_edges, out_edges, is_start


def attach_guard(cfg: ControlFlowRegion, outer_cb: ConditionalBlock, in_edges: list, out_edges: list, is_start: bool):
    """Put ``outer_cb`` where a state :func:`detach_state` took out stood."""
    cfg.add_node(outer_cb, ensure_unique_name=True)
    for e in in_edges:
        cfg.add_edge(e.src, outer_cb, copy.deepcopy(e.data))
    for e in out_edges:
        cfg.add_edge(outer_cb, e.dst, copy.deepcopy(e.data))
    if is_start:
        cfg.start_block = cfg.node_id(outer_cb)


def move_equal_map_guards(st: SDFGState, me: nodes.MapEntry, guards: list[nodes.NestedSDFG]):
    """Unswitch equal guards holding unguarded work beside them."""
    conditionals = {st.node_id(ns): single_meaningful_conditional(ns.sdfg) for ns in guards}
    cond = CodeBlock(outer_condition(st, guards[0], conditionals[st.node_id(guards[0])].branches[0][0]))

    outer_cb = ConditionalBlock(label=f"{st.label}_guard")
    taken = copy.deepcopy(st)
    for node_id, cb in conditionals.items():
        replace_conditional_with_branch(taken.node(node_id).sdfg, cb.label, cb.branches[0][1])
    wrap = ControlFlowRegion(label=f"{st.label}_branch_0")
    wrap.add_node(taken, is_start_block=True, ensure_unique_name=True)
    outer_cb.add_branch(cond, wrap)

    skipped = copy.deepcopy(st)
    # A copy outside the graph has no SDFG of its own; removing nodes from it looks up their descriptors
    skipped.sdfg = st.sdfg
    for ns in [skipped.node(node_id) for node_id in conditionals]:
        # What a guard writes through an access node in the body reaches only the exit (``equal_guards_at``)
        results = {e.dst for e in skipped.out_edges(ns) if isinstance(e.dst, nodes.AccessNode)}
        # In-place updates leave the old value when skipped: the read value goes to the exit.
        for out in [e for e in skipped.out_edges(ns) if isinstance(e.dst, nodes.MapExit)]:
            kept = next(
                (
                    e.src
                    for e in skipped.in_edges(ns)
                    if isinstance(e.src, nodes.AccessNode)
                    and e.src.data == out.data.data
                    and e.data.subset == out.data.subset
                ),
                None,
            )
            if kept is not None:
                skipped.add_edge(kept, None, out.dst, out.dst_conn, copy.deepcopy(out.data))
                skipped.remove_edge(out)
        # The order a token gave the skipped guard goes with it; its edges below are removed one by one
        for token in skipped.adjacent_tokens(ns):
            skipped.detach_node(token)
        for e in list(skipped.in_edges(ns)) + list(skipped.out_edges(ns)):
            if e in skipped.edges():
                skipped.remove_memlet_path(e)
        if ns in skipped.nodes():
            skipped.remove_node(ns)
        for node in results:
            if node in skipped.nodes() and skipped.in_degree(node) == 0:
                for e in list(skipped.out_edges(node)):
                    if e in skipped.edges():
                        skipped.remove_memlet_path(e)
                if node in skipped.nodes():
                    skipped.remove_node(node)
    if any(isinstance(n, (nodes.Tasklet, nodes.NestedSDFG)) for n in skipped.nodes()):
        wrap = ControlFlowRegion(label=f"{st.label}_branch_1")
        wrap.add_node(skipped, is_start_block=True, ensure_unique_name=True)
        outer_cb.add_branch(None, wrap)
    cfg, in_edges, out_edges, is_start = detach_state(st)
    attach_guard(cfg, outer_cb, in_edges, out_edges, is_start)


def hoist_map_invariant_guards(
    sdfg: SDFG, require_full_hoist: bool = False, target: nodes.MapEntry | None = None
) -> int | None:
    """Hoist map-invariant guards out of maps to a fixpoint (row 2)."""
    count = 0
    structural_changes = 0
    isolated: set[tuple[int, str]] = set()
    while True:
        m = sole_map_hoist_candidate(sdfg, require_full_hoist, target)
        if m is not None:
            move_map_guard(*m)
            count += 1
            continue
        equal = match_equal_guards(sdfg, target)
        if equal is not None:
            move_equal_map_guards(*equal)
            count += 1
            continue
        if split_map_producers(sdfg, require_full_hoist, target):
            continue
        if split_off_first_map(sdfg, require_full_hoist, target):
            continue
        # No top-level candidate left; try to expose one by isolating an
        # inner map of a chain into its own nested SDFG. That makes its
        # state a single-map state, which the top-level path above then
        # hoists on the next iteration.
        inner = inner_hoist_candidate(sdfg, require_full_hoist, target)
        if inner is None:
            break
        # Isolation nests the inner map before it can know whether the
        # guard's definitions re-express against the wrapper's re-based
        # memlets. That nesting is semantics-preserving but structural, so
        # a later refusal must still be reported as a change -- returning
        # "nothing happened" on a modified graph would let downstream
        # stages skip their invalidation. ``isolated`` tracks maps already
        # wrapped so a refusal cannot spin on the same candidate.
        key = (id(inner[0]), inner[1].map.label)
        if key in isolated:
            break
        isolated.add(key)
        progressed = isolate_inner_map(*inner)
        if not progressed:
            structural_changes += 1
            break
    return (count + structural_changes) or None


def hoist_invariant_guards(sdfg: SDFG, require_full_hoist: bool) -> None:
    """Hoist invariant guards out of loops then maps, then maximal fusion."""
    from dace.transformation.passes.canonicalize.pipeline import maximal_fusion

    # Equal consecutive guards merge into one before the hoist.
    merge_equal_or_opposite_guards(sdfg)
    hoisted = MoveLoopInvariantIfUp(require_full_hoist=require_full_hoist).apply_pass(sdfg, {})
    hoisted_out_of_maps = hoist_map_invariant_guards(sdfg, require_full_hoist=require_full_hoist)
    # Each unswitched copy knows its guard's value: inner guards testing it again are decided.
    decided = decide_known_guards(sdfg) if hoisted or hoisted_out_of_maps else 0
    if not hoisted_out_of_maps and not decided:
        return
    # Decided guards leave writes dynamic, refusing fusion; propagation re-derives from guard-free bodies.
    propagate_memlets_sdfg(sdfg)
    # Two maps under the same guard come out as two ``if c`` blocks: canonicalization's own maximal fusion merges the
    # guards, inlines the bodies and fuses the maps.
    maximal_fusion("gpu" if require_full_hoist else "cpu").apply_pass(sdfg, {})


@dataclass(slots=True)
class GuardMatch:
    """What the row-3 sink moves: the guard chain and the names it reads, writes and assigns."""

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
    """Nested SDFG forming a map body; nest first if needed."""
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
        # A name read before the chain writes it needs the incoming value: an in-place update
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
    # ``declare_guard_names`` drops the parent's value of an assigned symbol, which the guard may read
    if match.assigned & enclosing.parent_nsdfg_node.symbol_mapping.keys():
        return False
    if match.locals & (body_reads | body_writes | outside_reads) or match.reads & body_writes:
        return False
    return not match.assigned & outside_syms and (match.symbols | match.assigned) <= enclosing.symbols.keys()


def guard_fits_map(match: GuardMatch, entry: nodes.MapEntry) -> bool:
    """Whether guard names enter a map body without clashes."""
    state = match.branch_state
    scope = state.scope_subgraph(entry, include_entry=False, include_exit=False)
    # The boundary edges too: a body node reading straight from the entry already holds the name as a connector.
    edges = (*scope.edges(), *state.out_edges(entry), *state.in_edges(state.exit_node(entry)))
    names = {e.data.data for e in edges if e.data.data is not None}
    symbols = set(scope.free_symbols)
    for node in scope.nodes():
        if isinstance(node, nodes.NestedSDFG):
            names |= node.sdfg.arrays.keys()
            symbols |= node.sdfg.symbols.keys()
            # The moved guard reads the parent's value; a body that rebinds the name reads another
            if any(str(node.symbol_mapping.get(name, name)) != name for name in match.symbols):
                return False
    return not (match.reads | match.locals) & names and not match.assigned & symbols


def declare_guard_names(match: GuardMatch, nsdfg: nodes.NestedSDFG) -> None:
    """Declare guard data and symbols in a nested SDFG."""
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
    """Guard movable into inner maps, or None when a refusal keeps it.

    With ``keep_unswitched`` a guard around the one map of its state stays: that is row 2's canonical form, which
    hoists the guard straight back out of a map whose whole body it is, so sinking it would cycle.
    """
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
    return match if all(guard_fits_map(match, me) for me in maps) else None


def apply_guard_move(match: GuardMatch, cond_block: ConditionalBlock) -> None:
    """Push a guard and chain into every sibling map."""
    enclosing, state = match.enclosing, match.branch_state
    for entry in sibling_maps(state):
        nsdfg = single_body_nsdfg(state, entry)
        # The nest repeats a body reduction on its boundary; surface it the way NormalizeWCR does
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


def move_guards_into_maps(sdfg: SDFG, keep_unswitched: bool = False) -> int:
    """Sink every matching guard one map level in; ``keep_unswitched`` as in :func:`move_guard_match`."""
    moved = 0
    for nested in sdfg.all_sdfgs_recursive():
        for block in [item for item in nested.all_control_flow_blocks() if isinstance(item, ConditionalBlock)]:
            match = move_guard_match(block, keep_unswitched)
            if match is None:
                continue
            apply_guard_move(match, block)
            moved += 1
    return moved


def map_chain(region: ControlFlowRegion) -> list[SDFGState] | None:
    """States in order when a region is a plain chain of sibling maps."""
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
    enclosing: SDFG, condition: str, region: ConditionalBlock, state: SDFGState, checked: str | None = None
) -> GuardMatch | None:
    """What a distributed condition reads when invariant over region maps."""
    reads, symbols = names_read(condition, enclosing.arrays)
    symbols |= descriptor_symbols(enclosing.arrays, reads)
    checked_reads, checked_symbols = (reads, symbols) if checked is None else names_read(checked, enclosing.arrays)
    checked_symbols |= descriptor_symbols(enclosing.arrays, checked_reads)
    written = {n.data for s in region.states() for n in s.data_nodes() if s.in_degree(n) > 0}
    if (checked_reads | checked_symbols) & written or not symbols <= enclosing.symbols.keys():
        return None
    return GuardMatch(enclosing, state, [], reads, set(), set(), symbols)


def guard_maps(match: GuardMatch, label: str, conditions: list[str], states: list[SDFGState]) -> None:
    """Move a condition into every map of given states."""
    for state in states:
        for entry in sibling_maps(state):
            nsdfg = single_body_nsdfg(state, entry)
            NormalizeWCR().normalize_nested_node(state, nsdfg)
            declare_guard_names(match, nsdfg)
            for condition in reversed(conditions):
                moved = wrap_in_condition(nsdfg.sdfg, label, condition)
                nsdfg.sdfg.add_node(moved, is_start_block=True, ensure_unique_name=True)
            for name in sorted(match.reads):
                nsdfg.add_in_connector(name)
                state.add_memlet_path(
                    state.add_read(name),
                    entry,
                    nsdfg,
                    memlet=Memlet.from_array(name, match.enclosing.arrays[name]),
                    dst_conn=name,
                )
            # A false condition writes nothing: the old values stay, which the producers before must see
            for out in state.out_edges(nsdfg):
                for edge in state.memlet_path(out):
                    edge.data.dynamic = True
        # Each iteration's own elements, not the whole containers nesting the body bound: fusion reads them per element
        propagate_guarded_bodies(state)


def propagate_guarded_bodies(state: SDFGState) -> None:
    """Propagate a state whose map bodies just gained a guard. The guard wraps each body nest's top level and adds read
    connectors, so the nests below are unchanged: their memlets stay, and only each nest's own interstate annotations,
    its boundary and the map scopes are recomputed."""
    symbols = SymbolResolver()
    for node in state.nodes():
        if isinstance(node, nodes.NestedSDFG):
            reset_state_annotations(node.sdfg)
            propagate_states(node.sdfg)
            propagate_memlets_nested_sdfg(state.sdfg, state, node, symbols)
    propagate_memlets_scope(state.sdfg, state, state.scope_leaves(), symbols=symbols)


def touched(state: SDFGState, entry: nodes.MapEntry) -> set[str]:
    """Containers a map reads or writes."""
    edges = (*state.in_edges(entry), *state.out_edges(state.exit_node(entry)))
    return {e.data.data for e in edges if not e.data.is_empty()}


def before_condition(cb: ConditionalBlock) -> OrderedSet[ControlFlowBlock]:
    """Blocks beside a guard running before its condition symbols are assigned."""
    reads = OrderedSet(str(s) for c, branch in cb.branches if c is not None for s in c.get_free_symbols())
    excluded: OrderedSet[ControlFlowBlock] = OrderedSet()
    block: ControlFlowBlock = cb
    while True:
        region = block.parent_graph
        upstream = {block} | graphlib.ancestors(region.nx, block)
        for edge in region.edges():
            if edge.dst in upstream and not reads.isdisjoint(edge.data.assignments.keys()):
                excluded.update({edge.src} | graphlib.ancestors(region.nx, edge.src))
        owner = region.parent_graph
        if not isinstance(owner, ConditionalBlock):
            return excluded
        block = owner


def has_neighbour(cb: ConditionalBlock, states: list[SDFGState]) -> bool:
    """Whether a beside state holds a top-level map over a branch range sharing data."""
    branch = [(s, me) for s in states for me in sibling_maps(s)]
    excluded = before_condition(cb)
    for st in beside_branch(cb):
        if st in excluded:
            continue
        for n in st.nodes():
            if not isinstance(n, nodes.MapEntry) or st.entry_node(n) is not None:
                continue
            if any(n.map.range == me.map.range and touched(st, n) & touched(s, me) for s, me in branch):
                return True
    return False


def guarded_chains(
    cb: ConditionalBlock, any_chain: bool = False
) -> list[tuple[list[str], list[SDFGState], GuardMatch]] | None:
    """Per-branch guards, map states and footprints, or None."""
    if not cb.branches or cb.branches[0][0] is None:
        return None
    texts = [cond.as_string if cond is not None else None for cond, region in cb.branches]
    if not any_chain and (len(texts) not in (1, 2) or (len(texts) == 2 and texts[1] is not None)):
        return None
    if any(t is None for t in texts[:-1]):
        return None
    # Every condition the chain may read: the branch's own and the negations before it. The write screen checks it whole.
    combined = " or ".join(f"({t})" for t in texts if t is not None)
    found = []
    for i, (branch_condition, region) in enumerate(cb.branches):
        states = map_chain(region)
        if states is None:
            return None
        if any_chain:
            guards = [f"not ({t})" for t in texts[:i] if t is not None]
            guards += [texts[i]] if texts[i] is not None else []
        else:
            guards = [texts[0] if i == 0 else f"not ({texts[0]})"]
        # ``B``'s guard is read after ``A`` ran: no branch may change what a condition reads
        evaluated = texts[0] if not any_chain else " and ".join(f"({guard})" for guard in guards)
        match = condition_footprint(cb.sdfg, evaluated, cb, states[0], checked=combined if any_chain else None)
        if match is None:
            return None
        found.append((guards, states, match))
    if not has_neighbour(cb, [s for f in found for s in f[1]]):
        return None
    return found


def distribute_guard(cb: ConditionalBlock, any_chain: bool = False) -> bool:
    """Replace a guard by the guarded map states of its branches."""
    if merge_match(cb.sdfg, cb, set(cb.sdfg.arrays)) is not None:
        return False
    found = guarded_chains(cb, any_chain)
    if found is None:
        return False
    for guards, states, match in found:
        for state in states:
            if not all(guard_fits_map(replace(match, branch_state=state), me) for me in sibling_maps(state)):
                return False
    parent = cb.parent_graph
    in_edges, out_edges = list(parent.in_edges(cb)), list(parent.out_edges(cb))
    is_start = parent.start_block is cb
    chain: list[SDFGState] = []
    for guards, states, match in found:
        guard_maps(match, cb.label, guards, states)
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


def distribute_guards_into_maps(sdfg: SDFG, any_chain: bool = False) -> int:
    """Distribute every maps-only guard into its branch maps."""
    moved = 0
    while True:
        # Innermost first, so a guard whose inner guards moved out comes after them in the same sweep
        swept = 0
        for cb in reversed(list(sdfg.all_control_flow_regions(recursive=True))):
            if not isinstance(cb, ConditionalBlock):
                continue
            if cb.parent_graph is None or cb not in cb.parent_graph.nodes():
                continue  # removed by an earlier distribution of this sweep
            if distribute_guard(cb, any_chain):
                swept += 1
        moved += swept
        if swept == 0:
            return moved


class GuardFactCache:
    """``guard_facts`` of one SDFG, computed once and kept until a rewrite drops them."""

    __slots__ = ("sdfg", "found")

    def __init__(self, sdfg: SDFG) -> None:
        self.sdfg = sdfg
        self.found: list[GuardFact] | None = None

    def get(self) -> list[GuardFact]:
        if self.found is None:
            self.found = guard_facts(self.sdfg)
        return self.found

    def drop(self) -> None:
        self.found = None


@make_properties
@transformation.explicit_cf_compatible
class NormalizeGuards(ppl.Pass):
    """The six conditionals-family rows applied to a fixpoint, in design order.

    Rows: (1) fold constant conditions, (2) hoist each guard to its invariance level, (3) sink a guard whose arms
    are only maps into those maps, (4) merge equal or opposite neighbours and fold a guard nested alone, (5)
    if-convert arms that only store, (6) bind a map axis a guard compares to a loaded value. Each row screens on
    the facts and keeps its refusals. Rows 2, 3, 5 and 6 own their rewrites; row 1 delegates to the general
    ``LiftTrivialIf`` pass, and row 4 runs the inlined guard merge plus ``ConditionFusion`` in matching-only mode.
    """

    CATEGORY: str = "Canonicalization"

    final_distribute = Property(
        dtype=bool,
        default=False,
        desc="Run only the sink rows, ending with a splice of maps-only guards (incl. merged arms) into their maps.",
    )
    rows = ListProperty(
        element_type=int,
        default=[1, 2, 3, 4, 5, 6],
        desc="The rows this instance runs. Maximal fusion runs row 5 alone: row 4 would fold an ``if`` nested alone "
        "in a branch into a three-armed chain before row 5 merges it, innermost first, into one selecting map.",
    )

    def __init__(self, final_distribute: bool = False, rows: tuple[int, ...] = (1, 2, 3, 4, 5, 6)) -> None:
        super().__init__()
        self.final_distribute = final_distribute
        self.rows = list(rows)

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

    def fold_constant_guards(self, sdfg: SDFG, facts: GuardFactCache | None = None) -> int:
        """Row 1: fold guards LiftTrivialIf proves constant (literals, contradictions, range decides)."""
        facts = facts or GuardFactCache(sdfg)
        if not facts.get():
            return 0
        return count_rewrites(LiftTrivialIf().apply_pass(sdfg, {}))

    def hoist_guards(self, sdfg: SDFG, facts: GuardFactCache | None = None) -> int:
        """Row 2: hoist each guard out of the maps it is invariant over, one level per fixpoint round."""
        facts = facts or GuardFactCache(sdfg)
        if not any(isinstance(fact.invariant_up_to, SDFG) for fact in facts.get()):
            return 0
        return count_rewrites(hoist_map_invariant_guards(sdfg))

    def sink_guards_to_maps(self, sdfg: SDFG, facts: GuardFactCache | None = None) -> int:
        """Row 3: sink a guard whose arms hold only maps into those maps, nested-guard case included.

        When row 2 runs in the same fixpoint, a guard around the sole map of its state stays where row 2 put it.
        """
        facts = facts or GuardFactCache(sdfg)
        keep_unswitched = not self.final_distribute and 2 in self.rows
        total = 0
        while True:
            moved = move_guards_into_maps(sdfg, keep_unswitched)
            if moved:
                facts.drop()
            if any(all(kind is ArmKind.MAPS_ONLY for kind in fact.arms) for fact in facts.get()):
                distributed = distribute_guards_into_maps(sdfg)
                if distributed:
                    facts.drop()
                moved += distributed
            total += moved
            if moved == 0:
                return total

    def merge_branch_map_pairs(self, sdfg: SDFG) -> int:
        """Merge if/else map pairs before condition fusion flattens a nested pair into an elif chain."""
        merged = 0
        for nested in sdfg.all_sdfgs_recursive():
            arrays = set(nested.arrays)
            for block in [item for item in nested.all_control_flow_blocks() if isinstance(item, ConditionalBlock)]:
                merged += try_merge_branch_maps(nested, block, arrays)
        return merged

    def merge_guards(self, sdfg: SDFG, facts: GuardFactCache | None = None) -> int:
        """Row 4: merge equal or opposite neighbours and fold a guard nested alone, over per-branch conditions."""
        facts = facts or GuardFactCache(sdfg)
        if not facts.get():
            return 0
        merged = count_rewrites(merge_equal_or_opposite_guards(sdfg))
        selected = self.merge_branch_map_pairs(sdfg)
        if selected:
            # Fold the branch just made constant before fusing its neighbours into an unmergeable elif chain.
            return merged + selected
        fusion = ConditionFusion()
        fusion.matching_only = True
        return merged + count_rewrites(PatternMatchAndApplyRepeated([fusion]).apply_pass(sdfg, {}))

    def if_convert(self, sdfg: SDFG, facts: GuardFactCache | None = None) -> int:
        """Row 5: if-convert arms that only store, element or map granularity, never mixed control flow."""
        facts = facts or GuardFactCache(sdfg)
        if not any(
            all(kind in (ArmKind.STORES_ONLY, ArmKind.ONE_ELEMENT, ArmKind.MAPS_ONLY) for kind in fact.arms)
            for fact in facts.get()
        ):
            return 0
        converted = 0
        for nested in sdfg.all_sdfgs_recursive():
            # Outermost first: converting a chain retires the conditional blocks nested in its else arm.
            for block in [item for item in nested.all_control_flow_blocks() if isinstance(item, ConditionalBlock)]:
                if block.parent_graph is not None and block in block.parent_graph.nodes():
                    converted += convert_same_element_chain(nested, block)
        return converted

    def bind_equality_guarded_axes(self, sdfg: SDFG, facts: GuardFactCache | None = None) -> int:
        """Row 6: bind a map axis to the value a guard over it compares against, a lookup for a scan."""
        facts = facts or GuardFactCache(sdfg)
        if not any(isinstance(fact.invariant_up_to, nodes.MapEntry) for fact in facts.get()):
            return 0
        applied = 0
        for state in [s for sd in sdfg.all_sdfgs_recursive() for s in sd.states()]:
            for entry in [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]:
                applied += equality_guarded_axis_rewrite(state, entry)
        if applied:
            sdfg.reset_cfg_list()
        return applied

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Run the rows of :attr:`rows` in order until a whole round changes nothing.

        :param sdfg: The SDFG to normalize in place.
        :param pipeline_results: Results of prior passes in the pipeline (unused).
        :returns: How many guards were rewritten, or ``None`` when nothing changed.
        """
        if self.final_distribute:
            # Row 4 merges the guards row 3 spliced back over consecutive maps; splice once here, after the sink.
            total = self.sink_guards_to_maps(sdfg)
            total += distribute_guards_into_maps(sdfg, any_chain=True)
            return total or None
        total = 0
        facts = GuardFactCache(sdfg)
        while True:
            progress = 0
            for row, apply_row in enumerate(
                (
                    self.fold_constant_guards,
                    self.hoist_guards,
                    self.sink_guards_to_maps,
                    self.merge_guards,
                    self.if_convert,
                    self.bind_equality_guarded_axes,
                ),
                start=1,
            ):
                if row in self.rows:
                    changed = apply_row(sdfg, facts)
                    if changed:
                        facts.drop()
                    progress += changed
            total += progress
            if progress == 0:
                break
        return total or None
