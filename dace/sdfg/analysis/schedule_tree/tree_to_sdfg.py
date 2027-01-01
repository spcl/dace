# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import copy
import functools
import itertools
import warnings
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from enum import Enum, auto
from types import TracebackType
from typing import Final

import sympy

from dace import data, dtypes, subsets, symbolic, utils
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg import memlet_utils as mmu
from dace.sdfg import nodes, propagation
from dace.sdfg import utils as sdutil
from dace.sdfg.analysis.schedule_tree import frontend_nodes
from dace.sdfg.analysis.schedule_tree import passes as stpasses
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.analysis.schedule_tree.passes.common import names_read, names_written
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.sdfg import SDFG, ControlFlowRegion, InterstateEdge
from dace.sdfg.state import (
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    LoopRegion,
    NamedRegion,
    ReturnBlock,
    SDFGState,
    UnstructuredControlFlow,
)
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.write_conflict_resolution import ResolveWriteConflicts


class StateBoundaryBehavior(Enum):
    STATE_TRANSITION = auto()  #: Creates multiple states with a state transition
    EMPTY_MEMLET = auto()  #: Happens-before empty memlet edges in the same state


PREFIX_PASSTHROUGH_IN: Final[str] = "IN_"
PREFIX_PASSTHROUGH_OUT: Final[str] = "OUT_"


@dataclass
class _Context:
    """Context information for transforming a schedule tree into an SDFG."""

    root: tn.ScheduleTreeRoot
    current_scope: tn.ScheduleTreeScope | None

    access_cache: dict[tuple[SDFGState, int], dict[str, nodes.AccessNode]]
    """Per scope (hashed by id(scope_node) access_cache."""


class _TreeScope:
    """Automatically set the current scope on the context to the given node."""

    def __init__(self, node: tn.ScheduleTreeScope, ctx: _Context, state: SDFGState) -> None:
        if ctx.current_scope is None and not isinstance(node, tn.ScheduleTreeRoot):
            raise ValueError("ctx.current_scope is only allowed to be 'None' when node it tree root.")

        self._ctx = ctx
        self._parent_scope = ctx.current_scope
        self._node = node
        self._state = state

        cache_key = (state, id(node))
        assert cache_key not in self._ctx.access_cache
        self._ctx.access_cache[cache_key] = {}

    def __enter__(self) -> None:
        assert not self._ctx.access_cache[(self._state, id(self._node))], (
            "Expecting an empty access_cache when entering the context."
        )

        self._ctx.current_scope = self._node

    def __exit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None
    ) -> None:
        cache_key = (self._state, id(self._node))
        assert cache_key in self._ctx.access_cache

        self._ctx.current_scope = self._parent_scope


class _NestedSDFGScope(tn.ControlFlowScope):
    """
    A scope whose children are converted into a nested SDFG. Only used internally during the conversion, e.g., to
    bound the effect of return blocks that lower gotos to the end of this scope.
    """

    def as_string(self, indent: int = 0):
        result = indent * tn.INDENTATION + "nested sdfg:\n"
        return result + super().as_string(indent)


class _StreeToSDFG(frontend_nodes.FrontendNodeConverter):
    def __init__(
        self,
        *,
        start_state: SDFGState | None = None,
        boundary_behavior: StateBoundaryBehavior = StateBoundaryBehavior.STATE_TRANSITION,
        max_nested_sdfg: int = 1000,
        allocations: dict[int, dict[str, dtypes.AllocationLifetime]] | None = None,
    ) -> None:
        self._boundary_behavior = boundary_behavior
        """How state boundaries that do not require a state transition are converted."""

        self._barriers: list[tuple[SDFGState, set[nodes.Node], nodes.EntryNode | None]] = []
        """
        Happens-before barriers: the state, the nodes that precede the barrier, and the entry node of the dataflow
        scope the barrier is in (None at the top level of the state). State boundaries converted within states and
        nodes with side effects are such barriers.
        """

        self._frozen_access_nodes: set[int] = set()
        """IDs of access nodes before such a state boundary, which must not be written to after it."""

        self._ctx: _Context
        """Context information like tree root and current scope."""

        self._current_state = start_state
        """Current SDFGState in the SDFG that we are building."""

        self._interstate_symbols: list[tn.AssignNode] = []
        """Interstate symbol assignments. Will be assigned with the next state transition."""

        self._views: dict[str, tn.ViewNode] = {}
        """Mapping of view container name -> ViewNode that defines the view."""

        self._dynamic_scope_inputs: list[tn.DynScopeCopyNode] = []
        """Dynamic scope inputs (e.g., dynamic map ranges) of the next dataflow scope."""

        self._code_reference_sets: dict[tuple[int, str | int], tn.RefSetNode] = {}
        """Mapping of code node output keys (see ``_code_output_key``) -> the reference set node that the output sets."""

        self._consume_streams: dict[int, str] = {}
        """Mapping of id(ConsumeEntry) -> name of the stream it consumes."""

        self._label_numbers = itertools.count()
        """Numbers that make the labels of states and regions unique. The labels are the same in every run."""

        self._sdfg_calls: list[nodes.NestedSDFG] = []
        """Nested SDFGs of explicit SDFG calls, which are integrated into their parents after the conversion."""

        # state management
        self._state_stack: list[SDFGState] = []

        # dataflow scopes
        # list[ (MapEntryNode, ToConnect) | (SDFG, {"inputs": set(), "outputs": set()}) ]
        self._dataflow_stack: list[
            tuple[nodes.EntryNode, dict[str, tuple[nodes.AccessNode, Memlet]]] | tuple[SDFG, dict[str, set[str]]]
        ] = []

        self._flat_scope_writes: list[dict[str, list[nodes.AccessNode]]] = []
        """The access nodes that write each container in every dataflow scope that is being converted, in order."""

        self._max_nested_sdfg = max_nested_sdfg

        self._allocations = allocations if allocations is not None else {}
        """Mapping of id(dataflow scope) -> containers that every iteration of the scope allocates and their lifetimes, for
        the scopes that were not converted yet."""

        self._local_containers: list[dict[str, dtypes.AllocationLifetime]] = []
        """The containers that each of the dataflow scopes that are being converted allocates."""

    def _add_local_containers(self, sdfg: SDFG, containers: dict[str, dtypes.AllocationLifetime]) -> None:
        """Adds containers that a dataflow scope allocates to an SDFG, if they do not exist."""
        for name, lifetime in containers.items():
            if name not in sdfg.arrays:
                descriptor = copy.deepcopy(self._ctx.root.containers[name])
                descriptor.lifetime = lifetime
                sdfg.add_datadesc(name, descriptor)

    def _parent_sdfg_with_array(self, name: str, sdfg: SDFG) -> SDFG:
        """Find the closest parent SDFG containing an array with the given name."""
        parent_sdfg = sdfg.parent.sdfg
        sdfg_counter = 1
        while name not in parent_sdfg.arrays and sdfg_counter < self._max_nested_sdfg:
            parent_sdfg = parent_sdfg.parent.sdfg
            assert isinstance(parent_sdfg, SDFG)
            sdfg_counter += 1
        assert sdfg_counter < self._max_nested_sdfg, f"Array '{name}' not found in any parent of SDFG '{sdfg.name}'."
        return parent_sdfg

    def _pop_state(self, label: str | None = None) -> SDFGState:
        """Pops the last state from the state stack.

        :param str, optional label: Ensures the popped state's label starts with the given string.

        :return: The popped state.
        """
        if not self._state_stack:
            raise ValueError("Can't pop state from empty stack.")

        popped = self._state_stack.pop()
        if label is not None:
            assert popped.label.startswith(label)

        return popped

    def visit_ScheduleTreeRoot(self, node: tn.ScheduleTreeRoot, sdfg: SDFG) -> None:
        assert self._current_state is None, "Expected no 'current_state' at root."
        assert not self._state_stack, "Expected empty state stack at root."
        assert not self._dataflow_stack, "Expected empty dataflow stack at root."
        assert not self._interstate_symbols, "Expected empty list of symbols at root."

        self._current_state = sdfg.add_state(label="tree_root", is_start_block=True)
        self._ctx = _Context(root=node, access_cache={}, current_scope=None)
        self._code_reference_sets = _code_reference_sets(node)
        with _TreeScope(node, self._ctx, self._current_state):
            self.visit(node.children, sdfg=sdfg)

        assert not self._state_stack, "Expected empty state stack."
        assert not self._dataflow_stack, "Expected empty dataflow stack."
        assert not self._interstate_symbols, "Expected empty list of symbols to add."
        assert not self._allocations, "Expected all scopes with allocations to be converted."

    def visit_GBlock(self, node: tn.GBlock, sdfg: SDFG) -> None:
        """
        Converts a general block into an unstructured control flow region. Every label starts a new state, gotos to
        labels of this block become (conditional) inter-state edges, and falling off the end of a labeled segment exits
        the region.
        """
        before_state = self._current_state
        assert before_state is not None
        cf_region = before_state.parent_graph

        region = UnstructuredControlFlow(f"gblock_{next(self._label_numbers)}", sdfg=sdfg)
        cf_region.add_node(region, ensure_unique_name=True)
        _insert_and_split_assignments(before_state, region, assignments=self._pending_interstate_assignments())

        # Split children into labeled segments, the first of which is the entry of the region
        segments: list[tuple[str | None, list[tn.ScheduleTreeNode]]] = [(None, [])]
        for child in node.children:
            if isinstance(child, tn.StateLabel):
                segments.append((child.name, []))
            else:
                segments[-1][1].append(child)
        for _, children in segments:
            # State boundaries before labels only mark the (already given) state transition
            while children and isinstance(children[-1], tn.StateBoundaryNode):
                children.pop()
        if not segments[0][1] and len(segments) > 1:
            segments.pop(0)
        labels = {name for name, _ in segments if name is not None}
        states = [
            region.add_state(f"gblock_{name or 'entry'}", is_start_block=(i == 0))
            for i, (name, _) in enumerate(segments)
        ]
        label_states = {name: state for (name, _), state in zip(segments, states) if name is not None}

        # Inter-state edges are added after all segments were converted, since gotos may jump forward
        jumps: list[tuple[SDFGState, str, str | None, dict[str, str]]] = []

        for (_, children), state in zip(segments, states):
            self._current_state = state
            conditions: list[str] = []  # Conditions of the preceding gotos out of the current state

            def fall_through_condition() -> str | None:
                return " and ".join(f"(not ({c}))" for c in conditions) if conditions else None

            def continue_after_conditions() -> None:
                # Statements after conditional gotos only run if none of the conditions hold
                if conditions:
                    continuation = region.add_state("gblock_continuation")
                    region.add_edge(self._current_state, continuation, InterstateEdge(fall_through_condition()))
                    self._current_state = continuation
                    conditions.clear()

            for index, child in enumerate(children):
                is_goto = isinstance(child, tn.GotoNode) and child.target in labels
                is_conditional_goto = (
                    isinstance(child, tn.StateIfScope)
                    and len(child.children) == 1
                    and isinstance(child.children[0], tn.GotoNode)
                    and child.children[0].target in labels
                )

                if isinstance(child, tn.StateBoundaryNode):
                    # State boundaries before transitions would add unconditional transitions to the current state
                    following = next(
                        (c for c in children[index + 1 :] if not isinstance(c, tn.StateBoundaryNode)), None
                    )
                    if isinstance(following, (tn.GotoNode, tn.StateIfScope)):
                        continue
                elif is_goto:
                    jumps.append(
                        (
                            self._current_state,
                            child.target,
                            fall_through_condition(),
                            self._pending_interstate_assignments(),
                        )
                    )
                    break  # The rest of the segment is unreachable
                elif is_conditional_goto:
                    if self._interstate_symbols:
                        # Assignments happen before evaluating the condition, i.e., in a transition before
                        continue_after_conditions()
                        self._current_state = _insert_and_split_assignments(
                            self._current_state,
                            label="gblock_assignments",
                            assignments=self._pending_interstate_assignments(),
                        )
                    jumps.append((self._current_state, child.children[0].target, child.condition.as_string, {}))
                    conditions.append(child.condition.as_string)
                    continue

                continue_after_conditions()
                self.visit(child, sdfg=sdfg)
            else:
                # Falling off the end of the segment exits the region, after pending assignments
                if self._interstate_symbols:
                    exit_state = region.add_state("gblock_exit")
                    region.add_edge(
                        self._current_state,
                        exit_state,
                        InterstateEdge(fall_through_condition(), assignments=self._pending_interstate_assignments()),
                    )

        for source, target, condition, assignments in jumps:
            region.add_edge(source, label_states[target], InterstateEdge(condition=condition, assignments=assignments))

        # Remove segments that no goto jumps to
        reachable = set(region.bfs_nodes(region.start_block))
        for block in [block for block in region.nodes() if block not in reachable]:
            region.remove_node(block)

        self._current_state = _insert_and_split_assignments(region, label="gblock_after")

    def visit_StateLabel(self, node: tn.StateLabel, sdfg: SDFG) -> None:
        # Outside of general blocks, labels only mark the target of forward gotos, which are lowered by
        # ``_lower_forward_gotos`` and ``visit_GotoNode``.
        pass

    def visit_GotoNode(self, node: tn.GotoNode, sdfg: SDFG) -> None:
        if node.target is not None:
            label = _find_label(node)
            if label is None or not _jumps_to_sdfg_end(node, label):
                raise ValueError(
                    f"Cannot convert '{node.as_string().strip()}': the target label is not at the end of "
                    "the SDFG being built."
                )
        elif any(isinstance(scope, (tn.DataflowScope, _NestedSDFGScope)) for scope in _ancestors(node)):
            raise ValueError("Exit gotos inside dataflow scopes or nested SDFGs are not supported.")

        # Jumping to the end of the SDFG that is being built is equivalent to returning from it
        self._insert_exit_block(ReturnBlock(f"return_{next(self._label_numbers)}"))

    def visit_AssignNode(self, node: tn.AssignNode, sdfg: SDFG) -> None:
        # We just collect them here. They'll be added when state boundaries are added,
        # see visitors below.
        self._interstate_symbols.append(node)

        # If AssignNode depends on arrays, e.g. `my_sym = my_array[__k] > 0`, make sure array accesses can be resolved.
        input_memlets = node.input_memlets()
        if not input_memlets:
            return

        for entry in reversed(self._dataflow_stack):
            scope_node, to_connect = entry
            if isinstance(scope_node, SDFG):
                # In case we are inside a nested SDFG, make sure memlet data can be
                # resolved by explicitly adding inputs.
                for memlet in input_memlets:
                    # Copy data descriptor from parent SDFG and add input connector
                    if memlet.data not in sdfg.arrays:
                        parent_sdfg = self._parent_sdfg_with_array(memlet.data, sdfg)

                        sdfg.add_datadesc(memlet.data, parent_sdfg.arrays[memlet.data].clone())
                        # Transients passed into a nested SDFG become non-transient inside that nested SDFG
                        if parent_sdfg.arrays[memlet.data].transient:
                            sdfg.arrays[memlet.data].transient = False

                        assert memlet.data not in to_connect["inputs"]
                        to_connect["inputs"].add(memlet.data)
                return

        for memlet in input_memlets:
            # If we aren't inside a nested SDFG, make sure all memlets can be resolved.
            # Imo, this should always be the case. It not, raise an error.
            if memlet.data not in sdfg.arrays:
                raise ValueError(f"Parsing AssignNode {node} failed. Can't find {memlet.data} in {sdfg}.")

    def _loop_state_name_prefix(self, node: tn.LoopScope) -> str:
        if isinstance(node, tn.ForScope):
            return "for"

        if isinstance(node, tn.WhileScope):
            return "while"

        if isinstance(node, tn.DoWhileScope):
            return "do_while"

        return "loop"

    def _add_loop_region(self, node: tn.LoopScope, sdfg: SDFG) -> None:
        current_state = self._current_state
        assert current_state is not None  # just to keep pyright happy
        cf_region = current_state.parent_graph

        loop_region = LoopRegion(
            label=node.loop.label,
            condition_expr=node.loop.loop_condition,
            loop_var=node.loop.loop_variable,
            initialize_expr=node.loop.init_statement,
            update_expr=node.loop.update_statement,
            unroll=node.loop.unroll,
            unroll_factor=node.loop.unroll_factor,
            inverted=node.loop.inverted,
            update_before_condition=node.loop.update_before_condition,
        )

        memlets = loop_region.get_meta_read_memlets(self._ctx.root.containers, include_scalars=True)
        self._ensure_data_descriptors(memlets, sdfg)

        cf_region.add_node(loop_region, ensure_unique_name=True, reset_cfg_list=False)
        prefix = self._loop_state_name_prefix(node)
        loop_state = loop_region.add_state(f"{prefix}_loop_state_{next(self._label_numbers)}", is_start_block=True)

        _insert_and_split_assignments(current_state, loop_region)

        self._current_state = loop_state
        self.visit(node.children, sdfg=sdfg)
        self._flush_pending_assignments(f"{prefix}_loop_body_end")

        after_state = _insert_and_split_assignments(loop_region, label=f"{prefix}_loop_after")
        self._current_state = after_state

    def visit_ForScope(self, node: tn.ForScope, sdfg: SDFG) -> None:
        self._add_loop_region(node, sdfg)

    def visit_WhileScope(self, node: tn.WhileScope, sdfg: SDFG) -> None:
        self._add_loop_region(node, sdfg)

    def visit_DoWhileScope(self, node: tn.DoWhileScope, sdfg: SDFG) -> None:
        self._add_loop_region(node, sdfg)

    def visit_LoopScope(self, node: tn.LoopScope, sdfg: SDFG) -> None:
        # General loops (e.g., do-for loops) are fully described by their loop region properties
        self._add_loop_region(node, sdfg)

    def _ensure_data_descriptors(self, memlets: Sequence[Memlet], sdfg: SDFG) -> None:
        scope_node, to_connect = self._dataflow_stack[-1] if self._dataflow_stack else (None, None)
        if isinstance(scope_node, SDFG):
            for memlet in memlets:
                # Copy data descriptor from parent SDFG and add input connector
                if memlet.data not in sdfg.arrays:
                    parent_sdfg = self._parent_sdfg_with_array(memlet.data, sdfg)

                    sdfg.add_datadesc(memlet.data, parent_sdfg.arrays[memlet.data].clone())
                    # Transients passed into a nested SDFG become non-transient inside that nested SDFG
                    if parent_sdfg.arrays[memlet.data].transient:
                        sdfg.arrays[memlet.data].transient = False

                    assert memlet.data not in to_connect["inputs"]
                    to_connect["inputs"].add(memlet.data)

    def visit_IfScope(self, node: tn.IfScope, sdfg: SDFG) -> None:
        before_state = self._current_state
        assert before_state is not None
        cf_region = before_state.parent_graph

        conditional_block = ConditionalBlock(f"if_scope_{next(self._label_numbers)}")
        cf_region.add_node(conditional_block, reset_cfg_list=False)
        _insert_and_split_assignments(
            before_state,
            conditional_block,
            assignments=self._pending_interstate_assignments(),
        )

        if_body = ControlFlowRegion("if_body", sdfg=sdfg)
        conditional_block.add_branch(node.condition, if_body, reset_cfg_list=False)

        memlets = conditional_block.get_meta_read_memlets(self._ctx.root.containers, include_scalars=True)
        self._ensure_data_descriptors(memlets, sdfg)

        if_state = if_body.add_state("if_state", is_start_block=True)
        self._current_state = if_state

        # visit children of that branch
        self.visit(node.children, sdfg=sdfg)
        self._flush_pending_assignments("if_body_end")

        self._current_state = conditional_block

        # add merge_state
        merge_state = _insert_and_split_assignments(conditional_block, label="merge_state")

        self._process_next_conditional_block(node, conditional_block, merge_state)

    def _process_next_conditional_block(
        self, node: tn.ControlFlowScope, conditional_block: ConditionalBlock, merge_state: SDFGState
    ) -> None:
        """
        Prepares the next branch of a conditional block after visiting the branch of ``node``.

        If an ``ElifScope`` or ``ElseScope`` follows ``node`` in its parent's children, the merge state and the
        conditional block are pushed onto the state stack for that branch. Otherwise, the merge state becomes the
        current state.

        :param node: The if or elif scope whose branch was visited.
        :param conditional_block: The conditional block of the branch.
        :param merge_state: The state after the conditional block.
        """
        # Filter StateBoundaryNodes, which we inserted earlier, for this analysis.
        filtered = [n for n in node.parent.children if not isinstance(n, tn.StateBoundaryNode)]
        index = _list_index(filtered, node)
        has_next_branch = len(filtered) > index + 1 and isinstance(filtered[index + 1], (tn.ElifScope, tn.ElseScope))

        if has_next_branch:
            # push merge_state and condition_block on the stack for later usage in `visit_ElifScope`/`visit_ElseScope`
            self._state_stack.append(merge_state)
            self._state_stack.append(conditional_block)
        else:
            self._current_state = merge_state

    def visit_NamedRegionScope(self, node: tn.NamedRegionScope, sdfg: SDFG) -> None:
        # A labeled grouping becomes a named region, such that the label survives for profiling and transformation
        # targeting.
        self._convert_grouping_region(NamedRegion(node.label), node, "named_region", sdfg)

    def _convert_grouping_region(self, region: NamedRegion, node: tn.ControlFlowScope, prefix: str, sdfg: SDFG) -> None:
        """
        Converts the children of a scope into a region that groups them without constraining their execution.

        :param region: The new region.
        :param node: The scope to convert.
        :param prefix: The label prefix of the states in and after the region.
        :param sdfg: The SDFG that is currently being built.
        """
        current_state = self._current_state
        assert current_state is not None
        cf_region = current_state.parent_graph

        cf_region.add_node(region, ensure_unique_name=True)
        _insert_and_split_assignments(current_state, region, assignments=self._pending_interstate_assignments())

        self._current_state = region.add_state(f"{prefix}_state_{next(self._label_numbers)}", is_start_block=True)
        self.visit(node.children, sdfg=sdfg)
        self._flush_pending_assignments(f"{prefix}_end_{next(self._label_numbers)}")

        self._current_state = _insert_and_split_assignments(region, label=f"{prefix}_after_{next(self._label_numbers)}")

    def visit_StateIfScope(self, node: tn.StateIfScope, sdfg: SDFG) -> None:
        # Outside of general blocks, a state transition condition is a regular conditional (e.g., around a goto)
        self.visit_IfScope(node, sdfg)

    def _insert_exit_block(self, block: BreakBlock | ContinueBlock | ReturnBlock) -> None:
        """
        Adds a control flow exit block (break, continue, or return) after the current state. Statements that follow it
        in the same scope are unreachable and are placed into a new state after the block.

        :param block: The exit block to add.
        """
        cf_region = self._current_state.parent_graph
        cf_region.add_node(block, ensure_unique_name=True, reset_cfg_list=False)
        _insert_and_split_assignments(self._current_state, block, assignments=self._pending_interstate_assignments())
        self._current_state = _insert_and_split_assignments(block, label=f"after_{block.label}")

    def _insert_exit_after_exception(self, sdfg: SDFG) -> None:
        """
        Leaves the SDFG after the current state, which writes ``EXCEPTION_FLAG``, if an exception occurred.

        :param sdfg: The SDFG that is currently being built.
        """
        before_state = self._current_state
        block = ConditionalBlock(f"if_exception_{next(self._label_numbers)}")
        before_state.parent_graph.add_node(block, reset_cfg_list=False)
        _insert_and_split_assignments(before_state, block, assignments=self._pending_interstate_assignments())
        body = ControlFlowRegion("exception", sdfg=sdfg)
        block.add_branch(CodeBlock(frontend_nodes.EXCEPTION_FLAG), body, reset_cfg_list=False)
        body.add_node(ReturnBlock(f"return_{next(self._label_numbers)}"), is_start_block=True)
        self._current_state = _insert_and_split_assignments(block, label=f"after_exception_{next(self._label_numbers)}")

    def visit_BreakNode(self, node: tn.BreakNode, sdfg: SDFG) -> None:
        self._insert_exit_block(BreakBlock(f"break_{next(self._label_numbers)}"))

    def visit_ContinueNode(self, node: tn.ContinueNode, sdfg: SDFG) -> None:
        self._insert_exit_block(ContinueBlock(f"continue_{next(self._label_numbers)}"))

    def visit_ElifScope(self, node: tn.ElifScope, sdfg: SDFG) -> None:
        # get ConditionalBlock and merge state from stack
        conditional_block: ConditionalBlock = self._pop_state("if_scope")
        merge_state = self._pop_state("merge_state")

        elif_body = ControlFlowRegion("elif_body", sdfg=sdfg)
        conditional_block.add_branch(node.condition, elif_body, reset_cfg_list=False)

        memlets = conditional_block.get_meta_read_memlets(self._ctx.root.containers, include_scalars=True)
        self._ensure_data_descriptors(memlets, sdfg)

        self._current_state = elif_body.add_state("elif_state", is_start_block=True)

        # visit children inside the elif branch
        self.visit(node.children, sdfg=sdfg)
        self._flush_pending_assignments("elif_body_end")

        self._process_next_conditional_block(node, conditional_block, merge_state)

    def visit_ElseScope(self, node: tn.ElseScope, sdfg: SDFG) -> None:
        # get ConditionalBlock from stack
        conditional_block: ConditionalBlock = self._pop_state("if_scope")

        else_body = ControlFlowRegion("else_body", sdfg=sdfg)
        conditional_block.add_branch(None, else_body, reset_cfg_list=False)

        else_state = else_body.add_state("else_state", is_start_block=True)
        self._current_state = else_state

        # visit children inside the else branch
        self.visit(node.children, sdfg=sdfg)
        self._flush_pending_assignments("else_body_end")

        # merge false-branch into merge_state
        merge_state = self._pop_state("merge_state")
        self._current_state = merge_state

    def _insert_nested_sdfg(self, node: tn.ScheduleTreeScope, sdfg: SDFG, scope_body: bool) -> nodes.NestedSDFG:
        """
        Converts the children of a scope into a nested SDFG and connects it in the current state.

        :param node: The scope whose children form the body of the nested SDFG.
        :param sdfg: The SDFG that is currently being built.
        :param scope_body: True if the nested SDFG is the entire body of the surrounding dataflow scope, in which case
                           it is connected directly to the pass-through connectors of the scope. Otherwise, it is
                           connected to the accessed data containers like any other node.
        :return: The nested SDFG node.
        """
        dataflow_stack_size = len(self._dataflow_stack)
        state_stack_size = len(self._state_stack)

        # prepare inner SDFG
        inner_sdfg = SDFG("nested_sdfg", parent=self._current_state)
        start_state = inner_sdfg.add_state("nested_root", is_start_block=True)

        # Containers that an iteration allocates are transients of the nested SDFG, if it is the iteration
        local_containers = self._local_containers[-1] if scope_body else self._allocations.pop(id(node), {})
        self._add_local_containers(inner_sdfg, local_containers)

        # update stacks and current state
        old_state_label = self._current_state.label
        self._state_stack.append(self._current_state)
        self._dataflow_stack.append((inner_sdfg, {"inputs": set(), "outputs": set()}))
        self._current_state = start_state

        # visit children
        with _TreeScope(node, self._ctx, self._current_state):
            self.visit(node.children, sdfg=inner_sdfg)

        # restore current state and stacks
        self._current_state = self._pop_state(old_state_label)
        assert len(self._state_stack) == state_stack_size
        _, connectors = self._dataflow_stack.pop()
        assert len(self._dataflow_stack) == dataflow_stack_size

        # The first access of a container that is read may be a write, which does not run every time or only writes other
        # elements. The value from outside is then still necessary. The inner SDFG shows whether a container is really
        # read, as nodes that call replacements consider all of their arguments as inputs (e.g., to append to a stream).
        views = {name: Memlet(data=view.source) for name, view in self._views.items()}
        read = {tn.resolve_views(memlet, views).data for memlet in node.input_memlets(self._ctx.root)}
        connectors["inputs"] |= read & inner_sdfg.read_and_write_sets()[0]
        # Sorted, so that the connectors have the same order in every run
        connectors = {direction: sorted(names - local_containers.keys()) for direction, names in connectors.items()}

        # insert nested SDFG
        nsdfg = self._current_state.add_nested_sdfg(
            sdfg=inner_sdfg,
            inputs=dict.fromkeys(connectors["inputs"]),
            outputs=dict.fromkeys(connectors["outputs"]),
        )
        if scope_body:
            self._connect_nested_sdfg_in_map(nsdfg, inner_sdfg)
        else:
            self._connect_nested_sdfg(nsdfg, inner_sdfg, sdfg)
        return nsdfg

    def _connect_nested_sdfg_in_map(self, nsdfg: nodes.NestedSDFG, inner_sdfg: SDFG) -> None:
        """
        Connects the inputs and outputs of a nested SDFG to the pass-through connectors of the surrounding map scope.

        :param nsdfg: The nested SDFG node.
        :param inner_sdfg: The SDFG of the nested SDFG node.
        """
        map_entry, to_connect = self._dataflow_stack[-1]

        # connect nsdfg input memlets (to be propagated upon completion of the SDFG)
        for name in nsdfg.in_connectors:
            out_connector = f"{PREFIX_PASSTHROUGH_OUT}{name}"
            new_in_connector = map_entry.add_in_connector(f"{PREFIX_PASSTHROUGH_IN}{name}")
            new_out_connector = map_entry.add_out_connector(out_connector)
            assert new_in_connector == True
            assert new_in_connector == new_out_connector

            self._current_state.add_edge(
                map_entry, out_connector, nsdfg, name, Memlet.from_array(name, nsdfg.sdfg.arrays[name])
            )

        # Add empty memlet if we didn't add any in the loop above
        if self._current_state.out_degree(map_entry) < 1:
            self._current_state.add_nedge(map_entry, nsdfg, Memlet())

        # connect nsdfg output memlets (to be propagated)
        for name in nsdfg.out_connectors:
            to_connect[name] = (nsdfg, Memlet.from_array(name, nsdfg.sdfg.arrays[name]))

        # Add empty memlet to the scope exit if the nested SDFG has no outputs
        if not nsdfg.out_connectors:
            to_connect[f"nested_sdfg_{id(nsdfg)}"] = (nsdfg, Memlet())

    def _connect_nested_sdfg(self, nsdfg: nodes.NestedSDFG, inner_sdfg: SDFG, sdfg: SDFG) -> None:
        """
        Connects the inputs and outputs of a nested SDFG outside of a map scope to the accessed data containers.

        :param nsdfg: The nested SDFG node.
        :param inner_sdfg: The SDFG of the nested SDFG node.
        :param sdfg: The SDFG that is currently being built.
        """
        for name in nsdfg.in_connectors:
            source, source_conn = self._read_source(name, sdfg)
            self._current_state.add_edge(
                source, source_conn, nsdfg, name, Memlet.from_array(name, inner_sdfg.arrays[name])
            )
        for name in nsdfg.out_connectors:
            self._connect_output(nsdfg, name, name, Memlet.from_array(name, inner_sdfg.arrays[name]), sdfg)

        # Within a dataflow scope, connect the nested SDFG to the scope even if it has no inputs or outputs
        scope_node, to_connect = self._dataflow_stack[-1] if self._dataflow_stack else (None, None)
        if isinstance(scope_node, nodes.EntryNode):
            if not nsdfg.in_connectors:
                self._current_state.add_nedge(scope_node, nsdfg, Memlet())
            if not nsdfg.out_connectors:
                to_connect[f"nested_sdfg_{id(nsdfg)}"] = (nsdfg, Memlet())

    def visit__NestedSDFGScope(self, node: _NestedSDFGScope, sdfg: SDFG) -> None:
        # Nested SDFGs with side effects keep their order with respect to the surrounding nodes
        effectful = _has_side_effects(node, sdfg)
        if effectful:
            self._add_barrier()
        self._insert_nested_sdfg(node, sdfg, scope_body=False)
        if effectful:
            self._add_barrier()

        # Start a new state such that subsequent accesses do not share access nodes with the nested SDFG's outputs.
        # Within dataflow scopes, nested SDFG scopes span the rest of the scope.
        if not (self._dataflow_stack and isinstance(self._dataflow_stack[-1][0], nodes.EntryNode)):
            self._current_state = _insert_and_split_assignments(
                self._current_state, label="nested_sdfg_after", assignments=self._pending_interstate_assignments()
            )

    def visit_MapScope(self, node: tn.MapScope, sdfg: SDFG) -> None:
        self._visit_dataflow_scope(node, nodes.MapEntry(node.node.map), nodes.MapExit(node.node.map), sdfg)

    def visit_ConsumeScope(self, node: tn.ConsumeScope, sdfg: SDFG) -> None:
        entry = nodes.ConsumeEntry(node.node.consume)
        exit_node = nodes.ConsumeExit(node.node.consume)

        # The consumed stream is given as a dynamic scope input to the entry's stream connector
        stream_inputs = [inp for inp in self._dynamic_scope_inputs if inp.target == "IN_stream"]
        if stream_inputs:
            self._consume_streams[id(entry)] = stream_inputs[-1].memlet.data
        else:
            stream = self._consumed_stream(node)
            self._consume_streams[id(entry)] = stream
            self._dynamic_scope_inputs.append(
                tn.DynScopeCopyNode(
                    target="IN_stream", memlet=Memlet.from_array(stream, self._ctx.root.containers[stream])
                )
            )

        # Code generation supports only one read of the consumed element, and it cannot be passed into nested SDFGs
        stream = self._consume_streams[id(entry)]
        if node.node.consume.chunksize == 1:
            _inline_element_views(node, stream)
        has_boundaries = any(isinstance(child, tn.StateBoundaryNode) for child in node.children)
        if has_boundaries or len(_reads_of(node, stream)) > 1:
            self._hoist_consumed_element(node, stream, sdfg, nest=has_boundaries)

        self._visit_dataflow_scope(node, entry, exit_node, sdfg)

    def _hoist_consumed_element(self, node: tn.ConsumeScope, stream: str, sdfg: SDFG, nest: bool) -> None:
        """
        Copies the consumed element into a new scalar at the beginning of a consume scope, and replaces reads of the
        stream in the scope with reads of that scalar. Operates in-place.

        Within a consume scope, reading the consumed stream provides the current element. Code generation only supports
        one such read, and the element cannot be passed into a nested SDFG under the name of the stream (which is still
        used to push into it).

        :param node: The consume scope.
        :param stream: The name of the consumed stream.
        :param sdfg: The SDFG that is currently being built.
        :param nest: If True, the rest of the scope is converted into a nested SDFG (e.g., due to state boundaries).
        """
        if node.node.consume.chunksize != 1:
            raise NotImplementedError(
                "Consume scopes with chunks that read the element more than once or require "
                "multiple states are not supported."
            )

        # The element is registered in the top-level SDFG, from which nested SDFGs obtain their descriptors
        root_sdfg = sdfg
        while root_sdfg.parent is not None:
            root_sdfg = root_sdfg.parent.sdfg
        containers = self._ctx.root.containers
        element = utils.find_new_name(f"__{stream}_element", set(containers.keys()) | set(root_sdfg.arrays.keys()))
        containers[element] = data.Scalar(containers[stream].dtype, transient=True)
        root_sdfg.add_datadesc(element, containers[element].clone())

        body = list(node.children)
        for child in body:
            _rename_reads(child, stream, element)
        pop = tn.CopyNode(target=element, memlet=Memlet(f"{stream}[0]"))
        pop.parent = node
        if nest:
            nested_body = _NestedSDFGScope(children=body, parent=node)
            # The rest of the iteration is now in the nested SDFG
            self._allocations[id(nested_body)] = self._allocations.pop(id(node), {})
            node.children = [pop, nested_body]
        else:
            node.children = [pop] + body

    def _consumed_stream(self, node: tn.ConsumeScope) -> str:
        """
        Returns the stream a consume scope pops from, if it is not given as a dynamic scope input: the only stream
        read by the code nodes directly in the scope.

        :param node: The consume scope.
        :return: The name of the consumed stream container.
        """
        streams = {
            memlet.data
            for child in node.children
            if isinstance(child, (tn.TaskletNode, tn.LibraryCall))
            for memlet in child.input_memlets()
            if isinstance(self._ctx.root.containers.get(memlet.data), data.Stream)
        }
        if len(streams) != 1:
            raise ValueError(
                f"Cannot determine the consumed stream of '{node.as_string().splitlines()[0].strip()}' "
                f"(candidates: {sorted(streams)})."
            )
        return next(iter(streams))

    def _visit_dataflow_scope(
        self, node: tn.DataflowScope, entry: nodes.EntryNode, exit_node: nodes.ExitNode, sdfg: SDFG
    ) -> None:
        """
        Converts a dataflow scope (map or consume) with the given entry and exit nodes. Inputs and outputs of the scope
        are connected through pass-through connectors on the entry and exit nodes.

        :param node: The dataflow scope to convert.
        :param entry: The entry node of the scope.
        :param exit_node: The exit node of the scope.
        :param sdfg: The SDFG that is currently being built.
        """
        dataflow_stack_size = len(self._dataflow_stack)
        cache_state = self._current_state
        map_entry = entry

        # Scopes with side effects keep their order with respect to the surrounding nodes
        effectful = _has_side_effects(node, sdfg)
        if effectful:
            self._add_barrier()

        # scope entry
        # -----------
        self._current_state.add_node(map_entry)

        # connect dynamic scope inputs (e.g., map ranges), which are read outside of the scope
        for dynamic_input in self._dynamic_scope_inputs:
            map_entry.add_in_connector(dynamic_input.target)
            source, source_conn = self._read_source(dynamic_input.memlet.data, sdfg)
            self._current_state.add_edge(
                source, source_conn, map_entry, dynamic_input.target, copy.deepcopy(dynamic_input.memlet)
            )
        self._dynamic_scope_inputs.clear()

        self._dataflow_stack.append((map_entry, dict()))
        self._local_containers.append(self._allocations.pop(id(node), {}))
        self._flat_scope_writes.append({})

        # visit children inside the map
        type_of_children = [type(child) for child in node.children]
        last_child_is_MapScope = bool(type_of_children) and type_of_children[-1] == tn.MapScope
        all_others_are_Boundaries = type_of_children.count(tn.StateBoundaryNode) == len(type_of_children) - 1
        if last_child_is_MapScope and all_others_are_Boundaries:
            # skip weirdly added StateBoundaryNode
            # tmp: use this - for now - to "backprop-insert" extra state boundaries for nested SDFGs
            with _TreeScope(node, self._ctx, self._current_state):
                self.visit(node.children[-1], sdfg=sdfg)
        elif any(isinstance(child, tn.StateBoundaryNode) for child in node.children):
            self._insert_nested_sdfg(node, sdfg, scope_body=True)
        else:
            self._add_local_containers(sdfg, self._local_containers[-1])
            with _TreeScope(node, self._ctx, self._current_state):
                self.visit(node.children, sdfg=sdfg)

        cache_key = (cache_state, id(self._ctx.current_scope))
        if cache_key not in self._ctx.access_cache:
            self._ctx.access_cache[cache_key] = {}
        access_cache = self._ctx.access_cache[cache_key]

        # dataflow stack management
        scope_writes = self._flat_scope_writes.pop()
        _, to_connect = self._dataflow_stack.pop()
        self._local_containers.pop()
        assert len(self._dataflow_stack) == dataflow_stack_size
        outer_map_entry, outer_to_connect = self._dataflow_stack[-1] if dataflow_stack_size else (None, None)

        # connect potential input connectors on map_entry
        connected = {e.dst_conn for e in self._current_state.in_edges(map_entry)}
        for connector in map_entry.in_connectors:
            if not connector.startswith(PREFIX_PASSTHROUGH_IN) or connector in connected:
                continue  # dynamic scope inputs are already connected
            memlet_data = connector.removeprefix(PREFIX_PASSTHROUGH_IN)

            # connect to local access node (if available)
            if memlet_data in access_cache:
                cached_access = access_cache[memlet_data]
                self._current_state.add_memlet_path(
                    cached_access,
                    map_entry,
                    dst_conn=connector,
                    memlet=Memlet.from_array(memlet_data, sdfg.arrays[memlet_data]),
                )
                continue

            if isinstance(outer_map_entry, nodes.EntryNode) and memlet_data in self._local_containers[-1]:
                # the outer scope reads its own container before writing it
                self._current_state.add_memlet_path(
                    self._read_source(memlet_data, sdfg)[0],
                    map_entry,
                    dst_conn=connector,
                    memlet=Memlet.from_array(memlet_data, sdfg.arrays[memlet_data]),
                )
            elif isinstance(outer_map_entry, nodes.EntryNode):
                # get it from outside the map
                connector_name = f"{PREFIX_PASSTHROUGH_OUT}{memlet_data}"
                if connector_name not in outer_map_entry.out_connectors:
                    new_in_connector = outer_map_entry.add_in_connector(connector)
                    new_out_connector = outer_map_entry.add_out_connector(connector_name)
                    assert new_in_connector == True
                    assert new_in_connector == new_out_connector

                if memlet_data in sdfg.arrays:
                    data_descriptor = sdfg.arrays[memlet_data]
                else:
                    _sdfg = self._parent_sdfg_with_array(memlet_data, sdfg)
                    data_descriptor = _sdfg.arrays[memlet_data]
                self._current_state.add_edge(
                    outer_map_entry,
                    connector_name,
                    map_entry,
                    connector,
                    Memlet.from_array(memlet_data, data_descriptor),
                )
            else:
                if isinstance(outer_map_entry, SDFG):
                    # Copy data descriptor from parent SDFG and add input connector
                    if memlet_data not in sdfg.arrays:
                        parent_sdfg = self._parent_sdfg_with_array(memlet_data, sdfg)

                        sdfg.add_datadesc(memlet_data, parent_sdfg.arrays[memlet_data].clone())
                        # Transients passed into a nested SDFG become non-transient inside that nested SDFG
                        if parent_sdfg.arrays[memlet_data].transient:
                            sdfg.arrays[memlet_data].transient = False

                        outer_to_connect["inputs"].add(memlet_data)

                else:
                    assert outer_map_entry is None

                # cache local read access
                assert memlet_data not in access_cache
                access_cache[memlet_data] = self._current_state.add_read(memlet_data)
                cached_access = access_cache[memlet_data]
                self._current_state.add_memlet_path(
                    cached_access,
                    map_entry,
                    dst_conn=connector,
                    memlet=Memlet.from_array(memlet_data, sdfg.arrays[memlet_data]),
                )

        if isinstance(outer_map_entry, nodes.EntryNode) and self._current_state.in_degree(map_entry) == 0:
            self._current_state.add_nedge(outer_map_entry, map_entry, Memlet())

        # scope exit
        # ----------
        map_exit = exit_node
        self._current_state.add_node(map_exit)

        # connect writes to map_exit node
        for name in to_connect:
            access_node, memlet = to_connect[name]
            # Special case: connect tasklets without outputs via an empty Memlet to the MapExit node.
            if isinstance(memlet, Memlet) and memlet.is_empty():
                if isinstance(access_node, nodes.AccessNode) and self._current_state.out_degree(access_node) > 0:
                    continue  # Local containers that are read within the scope reach its exit through their readers
                self._current_state.add_nedge(access_node, map_exit, memlet)
                continue

            in_connector_name = f"{PREFIX_PASSTHROUGH_IN}{name}"
            out_connector_name = f"{PREFIX_PASSTHROUGH_OUT}{name}"
            new_in_connector = map_exit.add_in_connector(in_connector_name)
            new_out_connector = map_exit.add_out_connector(out_connector_name)
            assert new_in_connector == new_out_connector
            out_connector_names = [out_connector_name]

            # connect "inside the map"
            if isinstance(access_node, nodes.NestedSDFG):
                self._current_state.add_edge(access_node, name, map_exit, in_connector_name, memlet)
            else:
                assert isinstance(access_node, nodes.AccessNode)
                remaining_writes = self._remaining_writes(scope_writes.get(name, []), access_node)
                edges = self._current_state.in_edges(access_node)
                if edges and self._current_state.out_degree(access_node) == 0:
                    # this access_node is not used for anything else.
                    # let's remove it and add direct connections from its writers instead
                    for edge in edges:
                        if edge is not edges[0]:
                            suffix = map_exit.next_connector(name)
                            in_connector_name = f"{PREFIX_PASSTHROUGH_IN}{suffix}"
                            out_connector_names.append(f"{PREFIX_PASSTHROUGH_OUT}{suffix}")
                            map_exit.add_in_connector(in_connector_name)
                            map_exit.add_out_connector(out_connector_names[-1])
                        if isinstance(edge.src, nodes.EntryNode):
                            self._stage_scope_copy(edge, access_node, map_exit, in_connector_name, sdfg)
                        else:
                            self._current_state.add_memlet_path(
                                edge.src,
                                map_exit,
                                src_conn=edge.src_conn,
                                dst_conn=in_connector_name,
                                memlet=edge.data,
                            )
                    self._current_state.remove_node(access_node)  # edges are removed automatically
                else:
                    self._current_state.add_memlet_path(
                        access_node, map_exit, dst_conn=in_connector_name, memlet=memlet
                    )
                for writer, subset in remaining_writes:
                    suffix = map_exit.next_connector(name)
                    out_connector_names.append(f"{PREFIX_PASSTHROUGH_OUT}{suffix}")
                    map_exit.add_in_connector(f"{PREFIX_PASSTHROUGH_IN}{suffix}")
                    map_exit.add_out_connector(out_connector_names[-1])
                    self._current_state.add_edge(
                        writer, None, map_exit, f"{PREFIX_PASSTHROUGH_IN}{suffix}", Memlet(data=name, subset=subset)
                    )

            if isinstance(outer_map_entry, SDFG):
                if name not in sdfg.arrays:
                    parent_sdfg = self._parent_sdfg_with_array(name, sdfg)

                    sdfg.add_datadesc(name, parent_sdfg.arrays[name].clone())
                    # Transients passed into a nested SDFG become non-transient inside that nested SDFG
                    if parent_sdfg.arrays[name].transient:
                        sdfg.arrays[name].transient = False

                # Add out connector in any case because we don't know who (if anyone)
                # is gonna read from it down the line.
                outer_to_connect["outputs"].add(name)

            # connect "outside the map"
            # only re-use cached write-only nodes, e.g. don't create a cycle for
            # map i=0:20:
            #  A[i] = tasklet(A[i])
            if (
                name not in access_cache
                or self._current_state.out_degree(access_cache[name]) > 0
                or id(access_cache[name]) in self._frozen_access_nodes
            ):
                # cache write access into access_cache
                write_access_node = self._current_state.add_write(name)
                access_cache[name] = write_access_node

            access_node = access_cache[name]
            if name in sdfg.arrays:
                data_descriptor = sdfg.arrays[name]
            else:
                _sdfg = self._parent_sdfg_with_array(name, sdfg)
                data_descriptor = _sdfg.arrays[name]
            for out_connector_name in out_connector_names:
                self._current_state.add_memlet_path(
                    map_exit, access_node, src_conn=out_connector_name, memlet=Memlet.from_array(name, data_descriptor)
                )

            if isinstance(outer_map_entry, nodes.EntryNode):
                self._record_scope_write(access_node)
                if name in self._local_containers[-1]:
                    # The value does not leave the outer scope
                    outer_to_connect[f"local_{id(access_node)}"] = (access_node, Memlet())
                else:
                    outer_to_connect[name] = (access_node, Memlet.from_array(name, data_descriptor))
            else:
                assert isinstance(outer_map_entry, SDFG) or outer_map_entry is None

        # Connect empty scopes
        if self._current_state.in_degree(map_exit) == 0:
            self._current_state.add_nedge(map_entry, map_exit, Memlet())

        if effectful:
            self._add_barrier()

    def _record_scope_write(self, access_node: nodes.AccessNode) -> None:
        """Records that an access node writes its container in the current dataflow scope."""
        writers = self._flat_scope_writes[-1].setdefault(access_node.data, [])
        if access_node not in writers:
            writers.append(access_node)

    def _remaining_writes(
        self, writers: list[nodes.AccessNode], latest: nodes.AccessNode
    ) -> list[tuple[nodes.AccessNode, subsets.Subset]]:
        """
        Finds the writes of a scope to a container that are visible after the scope, in addition to the latest one.

        If a scope reads a container between two writes (``x[0] += a; x[1] += b``), there are several access nodes. An
        earlier one must also be connected to the exit of the scope, unless later writes overwrite the same elements.

        :param writers: The access nodes that write the container in the scope, in order.
        :param latest: The last access node, whose last write is always connected to the exit of the scope.
        :return: Pairs of access node and written subset.
        """
        state = self._current_state
        remaining: list[tuple[nodes.AccessNode, subsets.Subset]] = []
        later: list[subsets.Subset] = []
        for writer in reversed(writers):
            for index, edge in enumerate(reversed(state.in_edges(writer))):
                if edge.data.is_empty():
                    continue
                subset = edge.data.get_dst_subset(edge, state)
                if subset is None:
                    subset = subsets.Range.from_array(self._ctx.root.containers[writer.data])
                connected = writer is latest and (index == 0 or state.out_degree(writer) == 0)
                if not connected and not any(other.covers(subset) for other in later):
                    remaining.append((writer, copy.deepcopy(subset)))
                # The memlets of nested scopes are not propagated yet, and may contain more than what is written
                if not edge.data.dynamic and not isinstance(edge.src, (nodes.ExitNode, nodes.NestedSDFG)):
                    later.append(subset)
        return remaining[::-1]

    def _stage_scope_copy(
        self,
        edge: MultiConnectorEdge[Memlet],
        target: nodes.AccessNode,
        scope_exit: nodes.ExitNode,
        connector: str,
        sdfg: SDFG,
    ) -> None:
        """
        Connects a copy whose source and target are both outside of the current dataflow scope through a transient,
        as the entry and exit nodes of a scope cannot be connected to each other.

        :param edge: The edge from the entry node to the access node of the target within the scope.
        :param target: The access node of the target within the scope, which is replaced.
        :param scope_exit: The exit node of the scope.
        :param connector: The input connector of the target on ``scope_exit``.
        :param sdfg: The SDFG that is currently being built.
        """
        source = edge.src_conn.removeprefix(PREFIX_PASSTHROUGH_OUT)
        read_subset, write_subset = edge.data.subset, edge.data.other_subset
        if edge.data.data != source:
            read_subset, write_subset = write_subset, read_subset
        if write_subset is None:
            write_subset = subsets.Range.from_array(self._ctx.root.containers[target.data])
        name, staged = sdfg.add_transient(
            f"staged_{target.data}", read_subset.size(), self._ctx.root.containers[source].dtype, find_new_name=True
        )
        staged_subset = subsets.Range.from_array(staged)
        access = self._current_state.add_access(name)
        read = Memlet(data=source, subset=copy.deepcopy(read_subset), other_subset=copy.deepcopy(staged_subset))
        write = Memlet(data=target.data, subset=copy.deepcopy(write_subset), other_subset=staged_subset)
        write.wcr = edge.data.wcr
        self._current_state.add_edge(edge.src, edge.src_conn, access, None, read)
        self._current_state.add_edge(access, None, scope_exit, connector, write)

    def _local_access_cache(self) -> dict[str, nodes.AccessNode]:
        """Returns the access node cache of the current state and tree scope."""
        cache_key = (self._current_state, id(self._ctx.current_scope))
        if cache_key not in self._ctx.access_cache:
            self._ctx.access_cache[cache_key] = {}
        return self._ctx.access_cache[cache_key]

    def _is_written_in_scope(self, name: str, subset: subsets.Subset | None) -> bool:
        """
        Returns whether the current dataflow scope may have written elements of a container before.

        :param name: The name of a container that the scope writes.
        :param subset: The elements, or None if they are not known.
        """
        state = self._current_state
        if subset is None or id(self._local_access_cache()[name]) in self._frozen_access_nodes:
            return True
        return any(
            subsets.intersects(subset, edge.data.get_dst_subset(edge, state)) is not False
            or edge.data.get_dst_subset(edge, state) is None
            for writer in self._flat_scope_writes[-1].get(name, [])
            for edge in state.in_edges(writer)
            if not edge.data.is_empty()
        )

    def _read_source(
        self, name: str, sdfg: SDFG, subset: subsets.Subset | None = None
    ) -> tuple[nodes.Node, str | None]:
        """
        Returns the node and output connector that provide the data container ``name`` for reading in the current
        state and dataflow scope. Creates access nodes, map pass-through connectors, and nested SDFG inputs as
        necessary.

        :param name: The name of the data container to read.
        :param sdfg: The SDFG that is currently being built.
        :param subset: The elements that are read, or None if they are not known. Elements that a dataflow scope did not
                       write come from outside of the scope, as they do not depend on its other writes.
        :return: A tuple of the source node and its output connector.
        """
        cache = self._local_access_cache()
        scope_node, to_connect = self._dataflow_stack[-1] if self._dataflow_stack else (None, None)

        # Views are materialized in the scope they are used in, viewing their (pass-through) source
        if name in self._views:
            return self._add_view_access(name, sdfg, is_write=False), None

        # connect to local access node if possible
        if name in cache and (
            not isinstance(scope_node, nodes.EntryNode)
            or name in self._local_containers[-1]
            or self._is_written_in_scope(name, subset)
        ):
            return cache[name], None

        if isinstance(scope_node, nodes.ConsumeEntry) and self._consume_streams.get(id(scope_node)) == name:
            # the consumed stream provides the current element
            return scope_node, "OUT_stream"

        if isinstance(scope_node, nodes.EntryNode) and name in self._local_containers[-1]:
            # read before any write in the scope that allocates the container
            cache[name] = self._current_state.add_read(name)
            self._current_state.add_nedge(scope_node, cache[name], Memlet())
            return cache[name], None

        if isinstance(scope_node, nodes.EntryNode):
            # get it from outside the map
            connector_name = f"{PREFIX_PASSTHROUGH_OUT}{name}"
            if connector_name not in scope_node.out_connectors:
                new_in_connector = scope_node.add_in_connector(f"{PREFIX_PASSTHROUGH_IN}{name}")
                new_out_connector = scope_node.add_out_connector(connector_name)
                assert new_in_connector == True
                assert new_in_connector == new_out_connector
            return scope_node, connector_name

        if isinstance(scope_node, SDFG):
            # Copy data descriptor from parent SDFG and add input connector
            if name not in sdfg.arrays:
                parent_sdfg = self._parent_sdfg_with_array(name, sdfg)

                sdfg.add_datadesc(name, parent_sdfg.arrays[name].clone())

                # Transients passed into a nested SDFG become non-transient inside that nested SDFG
                if parent_sdfg.arrays[name].transient:
                    sdfg.arrays[name].transient = False

                to_connect["inputs"].add(name)
        else:
            assert scope_node is None

        # cache local read access
        cache[name] = self._current_state.add_read(name)
        return cache[name], None

    def _connect_output(self, src: nodes.Node, src_conn: str | None, name: str, memlet: Memlet, sdfg: SDFG) -> None:
        """
        Connects a node in the current state to the data container ``name`` it writes to, creating access nodes and
        registering map / nested SDFG outputs as necessary.

        :param src: The node writing the data.
        :param src_conn: The output connector of ``src``.
        :param name: The name of the written data container.
        :param memlet: The memlet on the edge from ``src`` to the written container.
        :param sdfg: The SDFG that is currently being built.
        """
        cache = self._local_access_cache()
        scope_node, to_connect = self._dataflow_stack[-1] if self._dataflow_stack else (None, None)

        # Writes to views go through a new view access node that writes into the view's source
        if name in self._views:
            view_access = self._add_view_access(name, sdfg, is_write=True)
            self._current_state.add_edge(src, src_conn, view_access, None, memlet)
            return

        # only re-use cached write-only nodes, e.g. don't create a cycle for
        # A[1] = tasklet(A[1]) or A[1] = copy A[0]
        if (
            name not in cache
            or cache[name] is src
            or self._current_state.out_degree(cache[name]) > 0
            or id(cache[name]) in self._frozen_access_nodes
        ):
            # cache write access node
            write_access_node = self._current_state.add_write(name)
            cache[name] = write_access_node

        access_node = cache[name]
        self._current_state.add_memlet_path(src, access_node, src_conn=src_conn, memlet=memlet)

        if isinstance(scope_node, nodes.EntryNode):
            self._record_scope_write(access_node)
            if name in self._local_containers[-1]:
                # The value does not leave the scope
                to_connect[f"local_{id(access_node)}"] = (access_node, Memlet())
                return

            # copy the memlet since we already used it in the memlet path above
            if memlet.data == name:
                to_connect[name] = (access_node, copy.deepcopy(memlet))
            else:
                # Copy memlets refer to their source container, describe the written subset instead
                if memlet.other_subset is not None:
                    subset = copy.deepcopy(memlet.other_subset)
                else:
                    subset = subsets.Range.from_array(self._ctx.root.containers[name])
                to_connect[name] = (access_node, Memlet(data=name, subset=subset))
            return

        if isinstance(scope_node, SDFG):
            if name not in sdfg.arrays:
                parent_sdfg: SDFG = self._parent_sdfg_with_array(name, sdfg)

                sdfg.add_datadesc(name, parent_sdfg.arrays[name].clone())

                # Transients passed into a nested SDFG become non-transient inside that nested SDFG
                if parent_sdfg.arrays[name].transient:
                    sdfg.arrays[name].transient = False

            # Add out connector in any case because we don't know who (if anyone)
            # is gonna read from it down the line.
            to_connect["outputs"].add(name)
        else:
            assert scope_node is None

    def _add_view_access(self, name: str, sdfg: SDFG, is_write: bool) -> nodes.AccessNode:
        """
        Adds an access node of a view to the current state and connects it to the viewed container.

        Reading views get an incoming ``views`` edge, writing views an outgoing one. The viewed container is accessed
        like any other container, which resolves views of views and passes the container through surrounding maps
        and nested SDFGs. View access nodes are not cached, such that every access observes the latest write to the
        viewed container.

        :param name: The name of the view container.
        :param sdfg: The SDFG that is currently being built.
        :param is_write: True if the view is written to, False if it is read.
        :return: The new view access node.
        """
        view = self._views[name]
        if name not in sdfg.arrays:
            # The view is defined outside of the nested SDFG that is being built, re-create it in there
            sdfg.add_datadesc(name, view.view_desc.clone())
        view_access = self._current_state.add_access(name)
        if is_write:
            self._connect_output(view_access, "views", view.source, copy.deepcopy(view.memlet), sdfg)
        else:
            source, source_conn = self._read_source(view.source, sdfg, view.memlet.subset)
            self._current_state.add_edge(source, source_conn, view_access, "views", copy.deepcopy(view.memlet))
        return view_access

    def _add_code_node(
        self,
        code_node: nodes.CodeNode,
        in_memlets: dict[str, Memlet] | set[Memlet],
        out_memlets: dict[str, Memlet] | set[Memlet],
        sdfg: SDFG,
    ) -> None:
        """
        Adds a code node (tasklet or library node) to the current state and connects its inputs and outputs.

        :param code_node: The code node to add.
        :param in_memlets: The input memlets per connector, or a set of memlets for connector-less nodes.
        :param out_memlets: The output memlets per connector, or a set of memlets for connector-less nodes.
        :param sdfg: The SDFG that is currently being built.
        """
        # Code nodes that may do more than write their outputs (or write nothing at all) keep their order with respect
        # to the surrounding nodes, which the schedule tree only expresses through the order of its nodes
        effectful = not out_memlets or code_node.has_side_effects(sdfg)
        if effectful:
            self._add_barrier()

        self._current_state.add_node(code_node)
        scope_node, to_connect = self._dataflow_stack[-1] if self._dataflow_stack else (None, None)
        inputs = in_memlets.items() if isinstance(in_memlets, dict) else [(None, memlet) for memlet in in_memlets]
        outputs = out_memlets.items() if isinstance(out_memlets, dict) else [(None, memlet) for memlet in out_memlets]

        for name, memlet in inputs:
            source, source_conn = self._read_source(memlet.data, sdfg, memlet.subset)
            self._current_state.add_edge(source, source_conn, code_node, name, memlet)

        # Add empty memlet if this code node is a source node
        if isinstance(scope_node, nodes.EntryNode) and not in_memlets:
            self._current_state.add_nedge(scope_node, code_node, Memlet())

        for name, memlet in outputs:
            reference_set = self._code_reference_sets.get(_code_output_key(code_node, name, memlet))
            if reference_set is not None:
                self._set_reference(code_node, name, reference_set, sdfg)
            else:
                self._connect_output(code_node, name, memlet.data, memlet, sdfg)

        # Add empty memlet if this code node is a sink node
        if isinstance(scope_node, nodes.EntryNode) and not out_memlets:
            to_connect[f"tasklet_{id(code_node)}"] = (code_node, Memlet())

        if effectful:
            self._add_barrier()

    def visit_TaskletNode(self, node: tn.TaskletNode, sdfg: SDFG) -> None:
        self._add_code_node(node.node, node.in_memlets, node.out_memlets, sdfg)

    def visit_LibraryCall(self, node: tn.LibraryCall, sdfg: SDFG) -> None:
        self._add_code_node(node.node, node.in_memlets, node.out_memlets, sdfg)

    def visit_CopyNode(self, node: tn.CopyNode, sdfg: SDFG) -> None:
        source, source_conn = self._read_source(node.memlet.data, sdfg)
        memlet = node.memlet
        target_desc = self._ctx.root.containers.get(node.target)
        if isinstance(target_desc, data.Stream) and memlet.data != node.target:
            # Code generation pushes into streams only if the copy is described on the stream
            memlet = Memlet(
                data=node.target,
                subset=copy.deepcopy(memlet.other_subset)
                if memlet.other_subset is not None
                else subsets.Range.from_array(target_desc),
                other_subset=copy.deepcopy(memlet.subset),
                volume=memlet.volume,
                dynamic=memlet.dynamic,
            )
        self._connect_output(source, source_conn, node.target, memlet, sdfg)

    def visit_DynScopeCopyNode(self, node: tn.DynScopeCopyNode, sdfg: SDFG) -> None:
        # Connected to the entry node of the following dataflow scope, see ``visit_MapScope``
        self._dynamic_scope_inputs.append(node)

    def visit_ViewNode(self, node: tn.ViewNode, sdfg: SDFG) -> None:
        # Views are connected lazily: every read or write of ``node.target`` creates a view access node that is
        # connected to ``node.source`` in the state and scope of that access (see ``_add_view_access``).
        self._views[node.target] = node

    def visit_RefSetNode(self, node: tn.RefSetNode, sdfg: SDFG) -> None:
        if isinstance(node.src_desc, nodes.CodeNode):
            if not any(ref is node for ref in self._code_reference_sets.values()):
                raise ValueError(f"Cannot find the code node that sets reference '{node.target}'.")
            return  # Connected when the code node is added, see ``_add_code_node``

        source, source_conn = self._read_source(node.memlet.data, sdfg)
        self._set_reference(source, source_conn, node, sdfg)

    def _set_reference(self, source: nodes.Node, source_conn: str | None, node: tn.RefSetNode, sdfg: SDFG) -> None:
        """
        Connects the source of a reference set to a new access node of the reference.

        :param source: The node that provides the value of the reference.
        :param source_conn: The output connector of ``source``.
        :param node: The reference set node.
        :param sdfg: The SDFG that is currently being built.
        """
        if node.target not in sdfg.arrays:
            # The reference is set inside the nested SDFG that is being built
            sdfg.add_datadesc(node.target, self._ctx.root.containers[node.target].clone())

        ref_access = self._current_state.add_access(node.target)
        self._current_state.add_edge(source, source_conn, ref_access, "set", copy.deepcopy(node.memlet))

        # Subsequent reads of the reference in this state and scope depend on the reference set
        self._local_access_cache()[node.target] = ref_access

    def visit_StateBoundaryNode(self, node: tn.StateBoundaryNode, sdfg: SDFG) -> None:
        # Boundaries that do not precede control flow or perform assignments may be expressed within the state
        if (
            self._boundary_behavior == StateBoundaryBehavior.EMPTY_MEMLET
            and not node.due_to_control_flow
            and not self._interstate_symbols
        ):
            self._add_barrier()
            return

        # When creating a state boundary, include all inter-state assignments that precede it.
        pending = self._pending_interstate_assignments()

        self._current_state = _create_state_boundary(
            node,
            self._current_state,
            assignments=pending,
        )

    def _add_barrier(self) -> None:
        """
        Adds a happens-before barrier within the current state and dataflow scope: every node added after this point
        executes after all nodes that already exist in the scope. The empty memlet edges are added in
        ``connect_barriers``, once all nodes are known.
        """
        state = self._current_state
        scope_node = self._dataflow_stack[-1][0] if self._dataflow_stack else None
        scope_entry = scope_node if isinstance(scope_node, nodes.EntryNode) else None
        self._barriers.append((state, set(state.nodes()), scope_entry))

        # Writes after the barrier must use new access nodes, otherwise they would precede the nodes they follow
        self._frozen_access_nodes.update(id(n) for n in state.nodes() if isinstance(n, nodes.AccessNode))

    def connect_barriers(self) -> None:
        """
        Adds empty memlet edges for the happens-before barriers, from every sink of the barrier's scope before the
        barrier to every source of the scope after it. Nested scopes are represented by their exit node as a sink and
        by their entry node as a source.
        """
        # Later barriers first, such that nodes after a later barrier are no longer sources for an earlier one
        for state, before, scope_entry in reversed(self._barriers):
            scope_dict = state.scope_dict()
            in_scope = {n for n in state.nodes() if scope_dict[n] is scope_entry}
            in_scope |= {state.exit_node(n) for n in in_scope if isinstance(n, nodes.EntryNode)}
            preceding = in_scope & before
            following = in_scope - before

            # In the order of the state, so that the edges have the same order in every run
            sinks = [
                n
                for n in state.nodes()
                if n in preceding
                and not isinstance(n, nodes.EntryNode)
                and not any(e.dst in preceding for e in state.out_edges(n))
            ]
            sources = [
                n
                for n in state.nodes()
                if n in following
                and not isinstance(n, nodes.ExitNode)
                and not any(e.src in following for e in state.in_edges(n))
            ]
            for sink in sinks:
                for source in sources:
                    if not state.edges_between(sink, source):
                        state.add_nedge(sink, source, Memlet())

    def _flush_pending_assignments(self, label: str) -> None:
        """
        Performs pending inter-state assignments in a transition to a new state, e.g., at the end of a branch or loop
        body, where they would otherwise be lost or performed on the wrong path.

        :param label: The label of the new state.
        """
        if self._interstate_symbols:
            self._current_state = _insert_and_split_assignments(
                self._current_state, label=label, assignments=self._pending_interstate_assignments()
            )

    def _pending_interstate_assignments(self) -> dict[str, str]:
        """
        Return currently pending interstate assignments. Clears the cache.
        """
        assignments = {}

        for symbol in self._interstate_symbols:
            assignments[symbol.name] = symbol.value.as_string
        self._interstate_symbols.clear()

        return assignments


def from_schedule_tree(
    stree: tn.ScheduleTreeRoot,
    state_boundary_behavior: StateBoundaryBehavior = StateBoundaryBehavior.STATE_TRANSITION,
    max_nested_sdfgs: int = 1000,
    *,
    in_place: bool = True,
) -> SDFG:
    """
    Converts a schedule tree into an SDFG.

    :param stree: The schedule tree root to convert.
    :param state_boundary_behavior: Sets the behavior upon encountering a state boundary (e.g., write-after-write).
                                    See the ``StateBoundaryBehavior`` enumeration for more details.
    :param in_place: If True, the schedule tree is modified in-place. Otherwise, a copy is made. Note that the
                     schedule tree might not be usable after the conversion if ``in_place`` is True!
    :return: An SDFG representing the schedule tree.
    """
    if not in_place:
        stree = copy.deepcopy(stree)

    # Setup SDFG descriptor repository
    result = SDFG(stree.name, propagate=False)
    result.arg_names = copy.deepcopy(stree.arg_names)
    for key, container in stree.containers.items():
        result._arrays[key] = copy.deepcopy(container)
    result.constants_prop = copy.deepcopy(frontend_nodes.serializable_constants(stree))
    result.callback_mapping = copy.deepcopy(stree.callback_mapping)
    result.callback_objects = stree.materialize_callbacks()  # Live Python objects, which are shared with the tree
    result.callback_sources = dict(stree.callback_sources)
    result.callback_sources |= {
        node.outlined_function_name: node.outlined_function_code
        for node in stree.preorder_traversal()
        if isinstance(node, tn.PythonCodeNode)
    }
    result.symbols = {
        name: symbol.dtype if isinstance(symbol, symbolic.symbol) else copy.deepcopy(symbol)
        for name, symbol in stree.symbols.items()
    }
    for code, tree_code in (
        (result.global_code, stree.global_code),
        (result.init_code, stree.init_code),
        (result.exit_code, stree.exit_code),
    ):
        code.update(copy.deepcopy(tree_code))

    _add_missing_allocations(stree)
    allocations = _extract_allocations(stree)
    for scope, containers in allocations:
        if scope is None:
            for name, lifetime in containers.items():
                result.arrays[name].lifetime = lifetime

    # Restructure or nest the targets of forward gotos, such that they can be lowered to return blocks
    _lower_forward_gotos(stree)

    # Views only exist within states, code between states reads the viewed containers
    stpasses.inline_views_in_control_flow(stree)

    zeroed = set(stree.zero_initialized)

    # Insert artificial state boundaries after WAW, before label, etc.
    stree = _insert_state_boundaries_to_tree(stree, state_boundary_behavior)

    # Traverse tree and incrementally build SDFG, finally propagate memlets
    converter = _StreeToSDFG(
        boundary_behavior=state_boundary_behavior,
        max_nested_sdfg=max_nested_sdfgs,
        allocations={id(scope): containers for scope, containers in allocations if scope is not None},
    )
    converter.visit(stree, sdfg=result)
    converter.connect_barriers()
    frontend_nodes.disconnect_exit_blocks(result)
    frontend_nodes.lift_callback_symbols(result)
    result.reset_cfg_list()  # Regions are added without updating the list each time (quadratic in their number)

    # Containers that only nested SDFGs allocate do not exist in the top-level SDFG
    accessed = {node.root_data for state in result.states() for node in state.data_nodes()}
    for name in set().union(*(containers for scope, containers in allocations if scope is not None)) - accessed:
        result.remove_data(name, validate=False)

    # Memlet directions (src/dst subsets) are determined when edges are added. Scope pass-through edges are
    # connected later than the edges inside the scope, so re-initialize them before propagation.
    calls = set(converter._sdfg_calls)
    created = list(_created_sdfgs(result, calls))
    for nested_sdfg in created:
        for state in nested_sdfg.states():
            for edge in state.edges():
                edge.data.try_initialize(nested_sdfg, state, edge)
    for call in converter._sdfg_calls:
        call.integrate_into_parent()

    _declare_symbol_types(result)

    # Whether writes conflict is a property of the finished dataflow, and is decided on the subsets of one iteration
    if stree.resolve_write_conflicts:
        ResolveWriteConflicts().resolve(created)
    propagated = {call for call in calls if any(state.executions != 0 for state in call.sdfg.states())}
    propagation.propagate_memlets_sdfg(result, propagated=propagated)

    # Zero-initialized containers: code generation zeroes an array where it allocates it, at one of its access nodes
    if zeroed:
        for node, _ in result.all_nodes_recursive():
            if isinstance(node, nodes.AccessNode) and node.data in zeroed:
                node.setzero = True

    return result


def _created_sdfgs(sdfg: SDFG, calls: AbstractSet[nodes.NestedSDFG]) -> Iterable[SDFG]:
    """
    The SDFGs that the conversion created. Those of explicit SDFG calls are complete already: programs that call each
    other would otherwise process the innermost ones again at every level.

    :param sdfg: The SDFG, which is the first result.
    :param calls: The explicit SDFG calls.
    """
    yield sdfg
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG) and node not in calls:
                yield from _created_sdfgs(node.sdfg, calls)


def _declare_symbol_types(sdfg: SDFG, assigned_by_parent: AbstractSet[str] = frozenset()) -> None:
    """
    Gives each symbol in memlets, map ranges, shapes, and symbol mappings one type: the one that the SDFG declares.

    Symbols compare by name and type, and those in expressions that were created from strings have the default type.
    Without this, transformations consider ``0:N`` and the shape ``N`` to be different. Symbols that the SDFG assigns,
    such as loop variables, have the default type, because transformations look for them with it.

    :param sdfg: The SDFG, which is modified in-place, including its nested SDFGs.
    :param assigned_by_parent: Symbols that have the same name in the parent SDFG, which assigns them. Connectors of
                               nested SDFGs describe the containers of the parent, so these symbols have the same type.
    """
    maps = [node.map for state in sdfg.states() for node in state.nodes() if isinstance(node, nodes.MapEntry)]
    assigned = {*assigned_by_parent, *(parameter for each in maps for parameter in each.params)}
    assigned.update(name for edge in sdfg.all_interstate_edges() for name in edge.data.assignments)
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion):
            assigned.add(region.loop_variable)
            for statement in (region.init_statement, region.update_statement):
                assigned.update(loop_analysis.get_assignments(statement))
    types = {name: dtype for name, dtype in sdfg.symbols.items() if not isinstance(dtype, dtypes.callback)}
    types.update(dict.fromkeys(assigned, symbolic.DEFAULT_SYMBOL_TYPE))

    @functools.cache
    def retyped_symbols(expression: sympy.Basic) -> sympy.Basic:
        replacements = {}
        for symbol in expression.free_symbols:
            if isinstance(symbol, symbolic.symbol) and symbol.dtype != types.get(symbol.name, symbol.dtype):
                assumptions = {name: value for name, value in symbol.assumptions0.items() if name != "commutative"}
                replacements[symbol] = symbolic.symbol(symbol.name, types[symbol.name], **assumptions)
        return expression.xreplace(replacements) if replacements else expression

    def retyped(expression: symbolic.SymbolicType) -> symbolic.SymbolicType:
        """Returns an expression whose symbols have the chosen types."""
        if not isinstance(expression, sympy.Basic) or expression.is_Integer:
            return expression
        return retyped_symbols(expression)

    def retype_subset(subset: subsets.Subset | None) -> None:
        """Changes the types of the symbols in a subset."""
        if isinstance(subset, subsets.SubsetUnion):
            for part in subset.subset_list:
                retype_subset(part)
        elif isinstance(subset, subsets.Range):
            subset.ranges = [tuple(retyped(bound) for bound in dimension) for dimension in subset.ranges]
            subset.tile_sizes = [retyped(size) for size in subset.tile_sizes]

    for each in maps:
        retype_subset(each.range)
    for state in sdfg.states():
        for edge in state.edges():
            retype_subset(edge.data.subset)
            retype_subset(edge.data.other_subset)
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                mapping = {name: retyped(value) for name, value in node.symbol_mapping.items()}
                node.symbol_mapping = mapping
                _declare_symbol_types(node.sdfg, {name for name in assigned if str(mapping.get(name)) == name})
    for descriptor in sdfg.arrays.values():
        descriptor.shape = tuple(retyped(size) for size in descriptor.shape)
        if isinstance(descriptor, data.Array):
            descriptor.strides = tuple(retyped(stride) for stride in descriptor.strides)
            descriptor.offset = tuple(retyped(offset) for offset in descriptor.offset)
            descriptor.total_size = retyped(descriptor.total_size)


def _has_concurrent_iterations(scope: tn.ScheduleTreeScope) -> bool:
    """Whether several iterations of a scope may run at the same time."""
    if not isinstance(scope, tn.DataflowScope) or scope.node.schedule == dtypes.ScheduleType.Sequential:
        return False
    return not isinstance(scope, tn.MapScope) or scope.node.map.range.num_elements() != 1


def _add_missing_allocations(stree: tn.ScheduleTreeRoot) -> None:
    """
    Adds allocation nodes for containers that concurrent iterations of a dataflow scope cannot share. Trees that were not
    created from an SDFG may omit these nodes, e.g., for scalars that hold a condition in a parallel map.

    This only applies to transients with a single element and an ``Automatic`` lifetime that are only accessed within one
    such scope. All iterations access the same element, so that sharing it would be a race condition. In other cases, the
    accesses do not determine where a container is allocated: iterations may use different elements of an array, whose
    values a loop around the scope carries.

    :param stree: The schedule tree, which is modified in-place.
    """
    all_nodes = list(stree.preorder_traversal())
    candidates = {
        name
        for name, desc in stree.containers.items()
        if type(desc) in (data.Array, data.Scalar)
        and desc.transient
        and desc.lifetime.is_automatic
        and desc.total_size == 1
    }
    candidates -= {node.target for node in all_nodes if isinstance(node, tn.AllocNode)}
    if not candidates:
        return

    # Find the concurrent scopes around all uses of the containers, from the innermost to the outermost
    scopes_around_uses: dict[str, list[tn.ScheduleTreeScope]] = {}
    for node in all_nodes:
        for name in candidates & (names_read(node) | names_written(node)):
            if name not in scopes_around_uses:
                scopes_around_uses[name] = [scope for scope in _ancestors(node) if _has_concurrent_iterations(scope)]
            elif scopes_around_uses[name]:
                around_node = {id(scope) for scope in _ancestors(node)}
                scopes_around_uses[name] = [scope for scope in scopes_around_uses[name] if id(scope) in around_node]

    for name, scopes in scopes_around_uses.items():
        if scopes:
            allocation = tn.AllocNode(target=name)
            allocation.parent = scopes[0]
            scopes[0].children.insert(0, allocation)


def _extract_allocations(
    stree: tn.ScheduleTreeRoot,
) -> list[tuple[tn.DataflowScope | None, dict[str, dtypes.AllocationLifetime]]]:
    """
    Removes the allocation nodes from a schedule tree, and returns which containers every dataflow scope allocates.

    Passes may move or split scopes without regard to the allocation nodes. If a container that a scope allocates is also
    accessed outside of such scopes, its allocation nodes are ignored (with a warning), so that all accesses share it.

    :param stree: The schedule tree, which is modified in-place.
    :return: Pairs of a dataflow scope and the containers it allocates, with their lifetimes. Allocations that are not in
             a dataflow scope are returned with None instead of the scope.
    """
    owners: dict[int | None, tn.DataflowScope | None] = {}
    allocations: dict[tuple[int | None, str], list[tuple[int, tn.AllocNode]]] = defaultdict(list)
    names: set[str] = set()
    all_nodes = list(stree.preorder_traversal())
    for position, node in enumerate(all_nodes):
        if isinstance(node, tn.AllocNode) and node.target in stree.containers:
            owner = next((scope for scope in _ancestors(node) if isinstance(scope, tn.DataflowScope)), None)
            key = id(owner) if owner is not None else None
            owners[key] = owner
            allocations[key, node.target].append((position, node))
            names.add(node.target)
    if not allocations:
        return []

    # Find the scopes around all uses of the containers, from the outermost to the innermost, and the first use
    scopes_around_uses: dict[tuple[int | None, str], list[tn.ScheduleTreeScope]] = {}
    first_use: dict[tuple[int | None, str], int] = {}
    shared: set[str] = set()
    for position, node in enumerate(all_nodes):
        if isinstance(node, tn.AllocNode):
            continue
        for name in names & (names_read(node) | names_written(node)):
            path = _ancestors(node)[::-1]
            key = next((id(scope) for scope in reversed(path) if (id(scope), name) in allocations), None)
            if key is None and (None, name) not in allocations:
                shared.add(name)
                continue
            first_use.setdefault((key, name), position)
            previous = scopes_around_uses.get((key, name), path)
            scopes_around_uses[key, name] = [a for a, b in zip(previous, path) if a is b]

    for name in sorted(shared):
        warnings.warn(
            f'Container "{name}" is accessed outside of the dataflow scope that allocates it. It is allocated once '
            "instead, and shared by all iterations."
        )

    def lifetime_of(key: int | None, name: str) -> dtypes.AllocationLifetime:
        lifetime = stree.containers[name].lifetime
        if not lifetime.is_automatic and not lifetime.is_region:
            return lifetime
        if lifetime.is_automatic and isinstance(stree.containers[name], data.Scalar):
            return lifetime  # Code generation declares scalars and cannot allocate them in regions
        if len(allocations[key, name]) == 1 and (key, name) in first_use:
            ((position, allocation),) = allocations[key, name]
            # Control flow scopes between the allocating dataflow scope and the next inner one
            scopes = scopes_around_uses[key, name]
            if key is not None:
                scopes = scopes[_list_index(scopes, owners[key]) + 1 :]
            regions: list[tn.ControlFlowScope] = []
            for scope in scopes:
                if isinstance(scope, tn.DataflowScope):
                    break
                if isinstance(scope, tn.ControlFlowScope):
                    regions.append(scope)
            for levels_up, region in enumerate(reversed(regions)):
                if region is allocation.parent and position < first_use[key, name]:
                    return dtypes.AllocationLifetime.Region(levels_up=levels_up)
        if lifetime.is_region and lifetime.levels_up == -1:
            return lifetime  # Not in a region
        return dtypes.AllocationLifetime.Automatic

    result: dict[int | None, dict[str, dtypes.AllocationLifetime]] = defaultdict(dict)
    for key, name in allocations:
        if name not in shared:
            result[key][name] = lifetime_of(key, name)
    for node in all_nodes:
        if isinstance(node, tn.AllocNode):
            del node.parent.children[_list_index(node.parent.children, node)]
    return [(owners[key], containers) for key, containers in result.items()]


def _code_output_key(code_node: nodes.CodeNode, connector: str | None, memlet: Memlet) -> tuple[int, str | int]:
    """
    Returns the key that identifies an output of a code node: its connector, or the output memlet itself for
    connector-less nodes (e.g., library nodes without connectors), whose outputs would otherwise be indistinguishable.
    """
    return (id(code_node), connector if connector is not None else id(memlet))


def _code_reference_sets(stree: tn.ScheduleTreeRoot) -> dict[tuple[int, str | int], tn.RefSetNode]:
    """
    Finds the outputs of code nodes that set references.

    :param stree: The schedule tree.
    :return: A mapping of the output keys of code nodes (see ``_code_output_key``) to the reference set node of that
             output.
    """
    code_nodes = {id(n.node): n for n in stree.preorder_traversal() if isinstance(n, (tn.TaskletNode, tn.LibraryCall))}
    result = {}
    for ref in stree.preorder_traversal():
        if not isinstance(ref, tn.RefSetNode) or not isinstance(ref.src_desc, nodes.CodeNode):
            continue
        code = code_nodes.get(id(ref.src_desc))
        if code is None:
            raise ValueError(f"Reference '{ref.target}' is set by a code node that is not in the schedule tree.")
        outputs = (
            code.out_memlets.items() if isinstance(code.out_memlets, dict) else [(None, m) for m in code.out_memlets]
        )
        matches = [(name, memlet) for name, memlet in outputs if memlet is ref.memlet or memlet.data == ref.target]
        if len(matches) != 1:
            raise ValueError(f"Cannot determine the output of '{ref.src_desc}' that sets reference '{ref.target}'.")
        ((connector, memlet),) = matches
        result[_code_output_key(ref.src_desc, connector, memlet)] = ref
    return result


def _has_side_effects(node: tn.ScheduleTreeNode, sdfg: SDFG) -> bool:
    """
    Returns whether a node, or a node in a scope, may do more than write its outputs (e.g., call a stateful library),
    including code nodes that write nothing at all. Such nodes keep their order with respect to the surrounding nodes.
    """
    return any(
        isinstance(n, (tn.TaskletNode, tn.LibraryCall)) and (not n.out_memlets or n.node.has_side_effects(sdfg))
        for n in node.preorder_traversal()
    )


def _reads_of(node: tn.ScheduleTreeNode, name: str) -> list[Memlet]:
    """Returns the memlets that read the given data container in a node and its descendants (one per connector)."""
    result = []
    for n in node.preorder_traversal():
        if isinstance(n, (tn.TaskletNode, tn.LibraryCall)):
            memlets = n.in_memlets.values() if isinstance(n.in_memlets, dict) else n.in_memlets
            result.extend(memlet for memlet in memlets if memlet.data == name)
        elif isinstance(n, (tn.CopyNode, tn.DynScopeCopyNode, tn.RefSetNode)) and n.memlet.data == name:
            result.append(n.memlet)
    return result


def _rename_reads(node: tn.ScheduleTreeNode, old: str, new: str) -> None:
    """
    Replaces reads of a data container in a node and its descendants with reads of another container. Memlets are
    replaced rather than modified, since they may be shared with other nodes.

    :param node: The node to operate on.
    :param old: The name of the container to replace.
    :param new: The name of the container to read instead.
    """

    def renamed(memlet: Memlet) -> Memlet:
        if memlet.data != old:
            return memlet
        result = copy.deepcopy(memlet)
        result.data = new
        return result

    for n in node.preorder_traversal():
        if isinstance(n, (tn.TaskletNode, tn.LibraryCall)):
            if isinstance(n.in_memlets, dict):
                n.in_memlets = {connector: renamed(memlet) for connector, memlet in n.in_memlets.items()}
            else:
                n.in_memlets = type(n.in_memlets)(renamed(memlet) for memlet in n.in_memlets)
        elif isinstance(n, (tn.CopyNode, tn.DynScopeCopyNode, tn.RefSetNode)):
            n.memlet = renamed(n.memlet)


def _inline_element_views(node: tn.ConsumeScope, stream: str) -> None:
    """
    Replaces the views of the consumed element in a consume scope (with chunks of one element) by reads of the element
    itself. Operates in-place.

    Nested SDFGs that receive the consumed element view it inside (the element is the stream they are connected to).
    Once flattened into the consume scope, reading the view of the element is reading the element, which is how the
    consume scope provides it.

    :param node: The consume scope.
    :param stream: The name of the consumed stream.
    """
    element_views = [
        n
        for n in node.preorder_traversal()
        if isinstance(n, tn.ViewNode)
        and n.memlet.data == stream
        and n.memlet.subset.num_elements() == 1
        and n.view_desc.total_size == 1
        and len(n.view_desc.shape) == len(n.memlet.subset)
    ]
    for view in element_views:
        # Only views that are read alone are reads of the element
        written = any(
            memlet.data == view.target
            for n in node.preorder_traversal()
            if not isinstance(n, (tn.ScheduleTreeScope, tn.ViewNode))
            for memlet in n.output_memlets()
        )
        if written:
            continue
        view.parent.children.remove(view)
        _rename_reads(node, view.target, stream)


def _ancestors(node: tn.ScheduleTreeNode) -> list[tn.ScheduleTreeScope]:
    """Returns the scopes containing the given node, from the innermost to the root."""
    result = []
    scope = node.parent
    while scope is not None:
        result.append(scope)
        scope = scope.parent
    return result


def _find_label(goto: tn.GotoNode) -> tn.StateLabel | None:
    """
    Returns the label a goto jumps to, if the label is contained in one of the scopes that contain the goto.
    """
    for scope in _ancestors(goto):
        for child in scope.children:
            if isinstance(child, tn.StateLabel) and child.name == goto.target:
                return child
    return None


def _is_sdfg_end(label: tn.StateLabel) -> bool:
    """
    Returns True if nothing follows the given label in the SDFG it is converted into. This is the case at the end of
    the tree root and at the end of scopes that are converted into nested SDFGs.

    Dataflow scopes that contain a label are always converted into nested SDFGs, as a state boundary is inserted
    before the label.
    """
    scope = label.parent
    if not isinstance(scope, (tn.ScheduleTreeRoot, tn.DataflowScope, _NestedSDFGScope)):
        return False
    index = _list_index(scope.children, label)
    return all(isinstance(child, (tn.StateLabel, tn.StateBoundaryNode)) for child in scope.children[index + 1 :])


def _jumps_to_sdfg_end(goto: tn.GotoNode, label: tn.StateLabel) -> bool:
    """
    Returns True if the goto jumps to the end of the SDFG it is converted in, i.e., it can be lowered to a return block.
    """
    if not _is_sdfg_end(label):
        return False
    for scope in _ancestors(goto):
        if scope is label.parent:
            return True
        if isinstance(scope, (tn.DataflowScope, _NestedSDFGScope)):
            return False  # The goto is converted within another SDFG
    return False


def _lower_forward_gotos(stree: tn.ScheduleTreeRoot) -> None:
    """
    Prepares gotos outside of general blocks for their conversion into return blocks. Operates in-place.

    Exit gotos and gotos to labels that follow them in an enclosing scope (e.g., the end of an inlined nested SDFG)
    are handled in order of preference:

      1. Gotos in conditionals are removed by moving the subsequent statements into the other branches.
      2. Gotos that jump to the end of the SDFG being built are kept and later converted into return blocks.
      3. Otherwise, the statements from the first one containing a goto up to the label are wrapped in a scope that
         is converted into a nested SDFG, at whose end the label then is.

    :param stree: The schedule tree to operate on.
    """
    if _gotos_to(stree, None):
        stpasses.eliminate_forward_gotos(stree, len(stree.children), None)

    labels = [
        n for n in stree.preorder_traversal() if isinstance(n, tn.StateLabel) and not isinstance(n.parent, tn.GBlock)
    ]
    for label in labels:
        scope = label.parent
        index = _list_index(scope.children, label)
        gotos = _gotos_to(stree, label.name)
        if not gotos:
            continue

        preceding = {id(n) for child in scope.children[:index] for n in child.preorder_traversal()}
        for goto in gotos:
            if id(goto) not in preceding:
                raise ValueError(
                    f"Cannot convert '{goto.as_string().strip()}': gotos may only jump forward to a "
                    "label in an enclosing scope."
                )
            enclosed_by = _ancestors(goto)
            if any(isinstance(s, tn.DataflowScope) for s in enclosed_by[: _list_index(enclosed_by, scope)]):
                raise ValueError(f"Cannot convert '{goto.as_string().strip()}': gotos may not leave dataflow scopes.")

        if stpasses.eliminate_forward_gotos(scope, index, label.name):
            continue
        if all(_jumps_to_sdfg_end(goto, label) for goto in gotos):
            continue

        # Nest the statements from the first one containing a goto up to (and including) the label
        first = next(i for i, child in enumerate(scope.children) if _gotos_to(child, label.name))
        nested = [n for child in scope.children[first : index + 1] for n in child.preorder_traversal()]
        nested_labels = {n.name for n in nested if isinstance(n, tn.StateLabel)}
        for goto in (n for n in nested if isinstance(n, tn.GotoNode)):
            if goto.target is None or goto.target not in nested_labels:
                raise NotImplementedError(
                    f"Cannot convert '{goto.as_string().strip()}' within the nested SDFG that "
                    f"is required for the gotos to '{label.name}'."
                )
        scope.children[first : index + 1] = [_NestedSDFGScope(children=scope.children[first : index + 1], parent=scope)]


def _gotos_to(node: tn.ScheduleTreeNode, target: str | None) -> list[tn.GotoNode]:
    """Returns the gotos to the given target (``None`` for exit gotos) in the given node and its descendants."""
    return [n for n in node.preorder_traversal() if isinstance(n, tn.GotoNode) and n.target == target]


def _insert_state_boundaries_to_tree(
    stree: tn.ScheduleTreeRoot,
    boundary_behavior: StateBoundaryBehavior = StateBoundaryBehavior.STATE_TRANSITION,
) -> tn.ScheduleTreeRoot:
    """
    Inserts StateBoundaryNode objects into a schedule tree where more than one SDFG state would be necessary.
    Operates in-place on the given schedule tree.

    This happens when there is a:
      * write-after-write dependency;
      * write-after-read dependency that cannot be fulfilled via memlets;
      * control flow block (for/if); or
      * otherwise before a state label (which means a state transition could occur, e.g., in a gblock)

    :param stree: The schedule tree to operate on.
    :param boundary_behavior: The behavior of the conversion upon state boundaries. With
                              ``StateBoundaryBehavior.EMPTY_MEMLET``, boundaries that must start a new state (e.g.,
                              before nested SDFGs) are marked as due to control flow.
    """

    # Simple boundary node inserter for control flow blocks and state labels
    class SimpleStateBoundaryInserter(tn.ScheduleNodeTransformer):
        def visit_scope(self, scope: tn.ScheduleTreeScope):
            if isinstance(scope, tn.ControlFlowScope) and not isinstance(scope, (tn.ElifScope, tn.ElseScope)):
                return [tn.StateBoundaryNode(True), self.generic_visit(scope)]
            return self.generic_visit(scope)

        def visit_StateLabel(self, node: tn.StateLabel):
            return [tn.StateBoundaryNode(True), self.generic_visit(node)]

    # First, insert boundaries around labels and control flow
    stree = SimpleStateBoundaryInserter().visit(stree)

    # Then, insert boundaries after unmet memory dependencies or potential data races
    _insert_memory_dependency_state_boundaries(stree)

    # Insert a state boundary after every symbol assignment to ensure symbols are assigned before usage
    class SymbolAssignmentBoundaryInserter(tn.ScheduleNodeTransformer):
        def visit_AssignNode(self, node: tn.AssignNode):
            # We can assume that assignment nodes are at least contained in the root scope.
            assert node.parent, "Expected assignment nodes live a parent scope."

            # Find this node in the parent's children.
            node_index = _list_index(node.parent.children, node)

            # Don't add boundary if there's already one or for immediately following assignment nodes.
            if node_index < len(node.parent.children) - 1 and isinstance(
                node.parent.children[node_index + 1], (tn.StateBoundaryNode, tn.AssignNode)
            ):
                return self.generic_visit(node)

            return [self.generic_visit(node), tn.StateBoundaryNode()]

    stree = SymbolAssignmentBoundaryInserter().visit(stree)

    # Replacement calls are expanded to states, so the dataflow scopes around them must become nested SDFGs
    class ReplacementCallBoundaryInserter(tn.ScheduleNodeTransformer):
        def visit_ReplacementCallNode(self, node: tn.ReplacementCallNode):
            return [tn.StateBoundaryNode(True), node]

        visit_PythonCallbackNode = visit_ReplacementCallNode
        visit_RaiseNode = visit_ReplacementCallNode

    stree = ReplacementCallBoundaryInserter().visit(stree)

    # Hack: "backprop-insert" state boundaries from nested SDFGs
    class NestedSDFGStateBoundaryInserter(tn.ScheduleNodeTransformer):
        def visit_MapScope(self, scope: tn.DataflowScope):
            visited = self.generic_visit(scope)
            if any(isinstance(child, tn.StateBoundaryNode) for child in scope.children):
                # We can assume that map nodes are at least contained in the root scope.
                assert scope.parent is not None

                # Find this scope in its parent's children
                node_index = _list_index(scope.parent.children, scope)

                # If there's already a state boundary before the map, don't add another one
                if node_index > 0 and isinstance(scope.parent.children[node_index - 1], tn.StateBoundaryNode):
                    return visited

                # The nested SDFG starts a new state, even if other boundaries are converted within states
                return [tn.StateBoundaryNode(boundary_behavior == StateBoundaryBehavior.EMPTY_MEMLET), visited]
            return visited

        visit_ConsumeScope = visit_MapScope

    stree = NestedSDFGStateBoundaryInserter().visit(stree)

    return stree


def _unordered_access(
    accesses: mmu.MemletDict[list[tn.ScheduleTreeNode]], memlet: Memlet, ordered_before: set[int]
) -> bool:
    """
    Returns whether a previous access in the current state to the data in ``memlet`` might be performed in parallel
    with the node being registered.

    :param accesses: The reads or writes performed so far in the current state.
    :param memlet: The memlet accessed by the node being registered.
    :param ordered_before: IDs of the nodes ordered before the node being registered through the dataflow.
    :return: True if an access to ``memlet`` exists that is not ordered before the node.
    """
    return any(id(access) not in ordered_before for access in accesses.get(memlet, ()))


def _has_independent_outputs(node: tn.ScheduleTreeNode) -> bool:
    """
    Returns whether reading one output of a node does not order the reader after everything else that the node does.

    This is the case for a call of an SDFG with several outputs: once the nested SDFG is inlined, nothing connects the
    computation of one output to the readers of another one.
    """
    return isinstance(node, tn.SDFGCallNode) and len({memlet.data for memlet in node.output_memlets()}) > 1


def _references(memlets: Sequence[Memlet], containers: Mapping[str, data.Data]) -> set[str]:
    """Returns the names of the references among the containers of the given memlets."""
    names = {memlet.data for memlet in memlets}
    return {name for name in names if name in containers and isinstance(containers[name], data.Reference)}


def _insert_memory_dependency_state_boundaries(scope: tn.ScheduleTreeScope, views: dict[str, Memlet] | None = None):
    """
    Helper function that inserts boundaries after unmet memory dependencies.

    Accesses to views are treated as accesses to the entire viewed subset of their source containers, such that
    aliasing reads and writes are detected.

    :param scope: The scope to insert state boundaries in.
    :param views: Views defined before this scope, mapping view names to memlets on the viewed containers.
    """
    reads: mmu.MemletDict[list[tn.ScheduleTreeNode]] = mmu.MemletDict()
    writes: mmu.MemletDict[list[tn.ScheduleTreeNode]] = mmu.MemletDict()
    parents: dict[int, set[int]] = defaultdict(set)
    boundaries_to_insert: list[int] = []
    views = dict(views) if views is not None else {}
    root = scope.get_root()
    containers = root.containers
    references: set[str] = set()  # References that the current state accesses
    dynamic_inputs: list[Memlet] = []  # Reads of the entry node of the next dataflow scope

    for i, n in enumerate(scope.children):
        # Views do not move data, but define an alias for subsequent nodes
        if type(n) is tn.ViewNode:
            views[n.target] = Memlet(data=n.source, subset=copy.deepcopy(n.memlet.subset))
            continue

        # Dynamic scope inputs (e.g., map ranges) are read by the entry node of the next dataflow scope, i.e., before
        # anything that the scope writes
        if isinstance(n, tn.DynScopeCopyNode):
            dynamic_inputs.append(n.memlet)
            continue

        if isinstance(n, (tn.StateBoundaryNode, tn.ControlFlowScope)):  # Clear state
            reads.clear()
            writes.clear()
            parents.clear()
            references.clear()
            if isinstance(n, tn.ControlFlowScope):  # Insert memory boundaries recursively
                _insert_memory_dependency_state_boundaries(n, views)
            continue

        # If dataflow scope, insert state boundaries recursively and as a node
        scope_views = views
        if isinstance(n, tn.DataflowScope):
            _insert_memory_dependency_state_boundaries(n, views)

            # Views defined inside the scope may depend on its parameters, assume the entire source is accessed
            scope_views = dict(views)
            for child in n.preorder_traversal():
                if type(child) is tn.ViewNode and child.source in containers:
                    scope_views[child.target] = Memlet.from_array(child.source, containers[child.source])

        def accesses(memlets: Iterable[Memlet]) -> list[Memlet]:
            resolved = [tn.resolve_views(memlet, scope_views) for memlet in memlets]
            return [tn.whole_container(memlet, root) if memlet.subset is None else memlet for memlet in resolved]

        inputs = accesses(n.input_memlets())
        if isinstance(n, tn.DataflowScope):
            inputs += accesses(dynamic_inputs)
        outputs = accesses(n.output_memlets())

        # Nodes that write this node's inputs (transitively) are ordered before it in the state. In a dataflow scope, a
        # read may be connected to a write in the scope instead if they may access the same elements.
        connected_inputs = inputs
        if isinstance(n, tn.DataflowScope):
            output_names = {memlet.data for memlet in outputs}
            if any(inp.data in output_names and inp in writes for inp in inputs):
                connected_inputs = accesses(n.input_memlets(hide_possibly_written=True)) + accesses(dynamic_inputs)
            dynamic_inputs.clear()
        node_parents: set[int] = set()
        for inp in connected_inputs:
            for parent in writes.get(inp, ()):
                if _has_independent_outputs(parent):
                    continue
                node_parents.add(id(parent))
                node_parents.update(parents[id(parent)])

        if isinstance(n, tn.AssignNode):
            # Inter-state assignment nodes with reads necessitate a state transition if they were written to.
            hazard = any(inp in writes for inp in inputs)
        else:
            # Potential write/write or read/write data race: a previous write or read of the written data that is
            # not ordered before this node (i.e., this node does not depend on it through the dataflow)
            hazard = any(
                _unordered_access(writes, o, node_parents) or _unordered_access(reads, o, node_parents) for o in outputs
            )
            # References access the memory of containers with other names
            references |= _references(inputs + outputs, containers)
            if references and not isinstance(n, tn.RefSetNode):
                input_names, output_names = {m.data for m in inputs}, {m.data for m in outputs}
                hazard = (
                    hazard
                    or sdutil.references_may_alias(containers, output_names, reads.containers(), references)
                    or sdutil.references_may_alias(containers, output_names, writes.containers(), references)
                    or sdutil.references_may_alias(containers, input_names, writes.containers(), references)
                )

        if hazard:
            # Insert a state boundary before this node, which then starts a new state
            boundaries_to_insert.append(i)
            reads.clear()
            writes.clear()
            parents.clear()
            node_parents.clear()
            references = _references(inputs + outputs, containers)

        # Register the accesses of this node, also when it starts a new state: later nodes in that state must be
        # ordered with respect to them
        parents[id(n)] = node_parents
        for inp in inputs:
            reads.setdefault(inp, []).append(n)
        for out in outputs:
            writes.setdefault(out, []).append(n)

    # Insert memory dependency state boundaries in reverse in order to keep indices intact
    for i in reversed(boundaries_to_insert):
        scope.children.insert(i, tn.StateBoundaryNode())


#############################################################################
# SDFG content creation functions


def _create_state_boundary(
    boundary_node: tn.StateBoundaryNode,
    state: SDFGState,
    assignments: dict[str, str] | None = None,
) -> SDFGState:
    """
    Creates a boundary between two states

    :param boundary_node: The state boundary node to generate.
    :param state: The last state prior to this boundary.
    :return: The newly created state.
    """
    label = "cf_state_boundary" if boundary_node.due_to_control_flow else "state_boundary"
    assignments = assignments if assignments is not None else {}
    return _insert_and_split_assignments(state, label=label, assignments=assignments)


def _insert_and_split_assignments(
    before_state: ControlFlowBlock,
    after_state: ControlFlowBlock | None = None,
    *,
    label: str | None = None,
    assignments: dict[str, str] | None = None,
) -> ControlFlowBlock:
    """
    Insert given assignments splitting them in case of potential race conditions.

    The semantics of the SDFG dictates that we can not assume any order in the application
    of inter-state edge assignments. The only order is that conditions precede assignments.

    Since we just collect all inter-state assignments while parsing the schedule tree, we
    need to make sure to split problematic assignments over multiple state transitions.
    """
    assignments = assignments if assignments is not None else {}
    cf_region = before_state.parent_graph
    if after_state is not None and after_state.parent_graph != cf_region:
        raise ValueError("Expected before_state and after_state to be in the same control flow region.")

    has_potential_race = False
    for key, value in assignments.items():
        syms = symbolic.free_symbols_and_functions(value)
        also_assigned = (syms & assignments.keys()) - {key}
        if also_assigned:
            has_potential_race = True
            break

    if not has_potential_race:
        if after_state is not None:
            cf_region.add_edge(before_state, after_state, InterstateEdge(assignments=assignments))
            return after_state

        return cf_region.add_state_after(before_state, label=label, assignments=assignments)

    last_state = before_state
    for index, assignment in enumerate(assignments.items()):
        key, value = assignment
        is_last_state = index == len(assignments) - 1
        if is_last_state and after_state is not None:
            cf_region.add_edge(last_state, after_state, InterstateEdge(assignments={key: value}))
            last_state = after_state
        else:
            last_state = cf_region.add_state_after(last_state, label=label, assignments={key: value})

    return last_state


def _list_index(list: list[tn.ScheduleTreeNode], node: tn.ScheduleTreeNode) -> int:
    """Check if node is in list with "is" operator."""
    index = 0
    for element in list:
        # compare with "is" to get memory comparison. ".index()" uses value comparison
        if element is node:
            return index
        index += 1

    raise StopIteration
