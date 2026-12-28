# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Pass that places the thread-block barriers of GPU kernels as :class:`~dace.libraries.standard.nodes.sync.Sync` nodes."""

from collections.abc import Iterable
from collections.abc import Set as AbstractSet
from typing import Any

from ordered_set import OrderedSet

from dace import Memlet, dtypes, properties
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import AbstractControlFlowRegion, ConditionalBlock, ControlFlowBlock, LoopRegion
from dace.transformation import gpu_helpers, transformation
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import StateReachability
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import insert_sync_after

#: Storage that the threads of a block see in common
COMMON_STORAGES = (dtypes.StorageType.GPU_Shared, dtypes.StorageType.GPU_Global, dtypes.StorageType.CPU_Pinned)


def is_block_level_work(node: nodes.Node, state: SDFGState) -> bool:
    """Whether ``node`` runs code: a tasklet, nested SDFG, library node or map, or an access node a copy fills."""
    if isinstance(node, nodes.AccessNode):
        return any(isinstance(edge.src, nodes.AccessNode) and not edge.data.is_empty() for edge in state.in_edges(node))
    return isinstance(node, (nodes.CodeNode, nodes.EntryNode))


def touches_common_memory(unit: Iterable[nodes.Node], state: SDFGState, written: AbstractSet[str]) -> bool:
    """Whether the nodes of ``unit`` read or write shared memory, write global memory, or read global memory in
    ``written``: another thread can change what a late thread has yet to read, and read what it has yet to write."""

    def carries(edges: Iterable[MultiConnectorEdge[Memlet]], storages: tuple[dtypes.StorageType, ...]) -> bool:
        return any(not e.data.is_empty() and state.sdfg.arrays[e.data.data].storage in storages for e in edges)

    for node in unit:
        if any(e.data.data in written for e in state.in_edges(node)):
            return True
        if carries(state.all_edges(node), (dtypes.StorageType.GPU_Shared,)):
            return True
        if isinstance(node, (nodes.CodeNode, nodes.ExitNode)) and carries(state.out_edges(node), COMMON_STORAGES):
            return True
        if isinstance(node, nodes.AccessNode) and node.desc(state.sdfg).storage in COMMON_STORAGES:
            if any(not e.data.is_empty() for e in state.in_edges(node)):
                return True
        # Also shared memory that only the nested SDFG knows
        if isinstance(node, nodes.NestedSDFG) and any(
            isinstance(inner, nodes.AccessNode) and inner.desc(parent.sdfg).storage == dtypes.StorageType.GPU_Shared
            for inner, parent in node.sdfg.all_nodes_recursive()
        ):
            return True
    return False


def does_nothing(block: ControlFlowBlock) -> bool:
    return isinstance(block, SDFGState) and block.number_of_nodes() == 0


def transition_reads_data(edge: InterstateEdge) -> bool:
    return bool(edge.assignments) or not edge.is_unconditional()


def work_follows_state(state: SDFGState) -> bool:
    """Whether the SDFG of ``state`` evaluates a transition or runs a state after ``state``, or runs it again."""
    block, region = state, state.parent_graph
    while True:
        if isinstance(region, LoopRegion):
            return True
        if not isinstance(region, ConditionalBlock):
            seen, frontier = OrderedSet(), [block]
            while frontier:
                for edge in region.out_edges(frontier.pop()):
                    if transition_reads_data(edge.data) or not does_nothing(edge.dst):
                        return True
                    if edge.dst not in seen:
                        seen.add(edge.dst)
                        frontier.append(edge.dst)
        if isinstance(region, SDFG):
            return False
        block, region = region, region.parent_graph


def written_in(state: SDFGState) -> OrderedSet:
    return OrderedSet(node.data for node in state.data_nodes() if state.in_degree(node) > 0)


@properties.make_properties
@transformation.explicit_cf_compatible
class InsertBlockBarriers(ppl.Pass):
    """Places a block :class:`Sync` wherever the threads of a block must wait for each other.

    The code of a kernel outside its thread-block maps runs on every thread. Its units are the thread-block maps,
    tasklets and copies. The pass places a barrier

    * after a unit that touches memory the threads have in common (:func:`touches_common_memory`), if the block has
      more to do: work that depends on the unit, a later state or transition, or another iteration of a loop or
      sequential map around it.
    * before a state that overwrites what an earlier transition or loop condition read, which a late thread may still
      be evaluating.

    No barrier goes into a thread-block map, where the threads diverge.
    """

    CATEGORY: str = "Code Generation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """:returns: the number of barriers placed, or ``None``."""
        self.reachable = StateReachability().apply_pass(sdfg, {})
        self.placed = 0
        for _, state, kernel in gpu_helpers.gpu_kernels(sdfg):
            leaving = OrderedSet(e.data.data for e in state.out_edges(state.exit_node(kernel)) if not e.data.is_empty())
            self.synchronize_scope(state, kernel, leaving, work_follows=False)
        return self.placed or None

    def synchronize_scope(
        self, state: SDFGState, scope: nodes.EntryNode | None, written: AbstractSet[str], work_follows: bool
    ) -> None:
        """Places the barriers of the units directly in ``scope`` of ``state``.

        :param written: The global arrays of the SDFG of ``state`` that the kernel writes.
        :param work_follows: Whether the block has more to do after the scope.
        """
        exit_node = None if scope is None else state.exit_node(scope)
        for node in list(state.scope_children()[scope]):
            if node is exit_node or not is_block_level_work(node, state):
                continue
            last = state.exit_node(node) if isinstance(node, nodes.EntryNode) else node
            continues = work_follows or any(
                is_block_level_work(later, state) for later in self.nodes_after(state, last, exit_node)
            )
            if isinstance(node, nodes.EntryNode) and node.map.schedule == dtypes.ScheduleType.Sequential:
                self.synchronize_scope(state, node, written, work_follows=True)
            elif isinstance(node, nodes.NestedSDFG):
                self.synchronize_nested_sdfg(node.sdfg, node.out_connectors.keys(), continues)
            elif continues:
                unit = state.all_nodes_between(node, last) | {node, last} if last is not node else [node]
                if touches_common_memory(unit, state, written):
                    insert_sync_after(state, last, "sync_threads", SyncScope.BLOCK)
                    self.placed += 1

    @staticmethod
    def nodes_after(state: SDFGState, node: nodes.Node, exit_node: nodes.ExitNode | None) -> OrderedSet:
        """The nodes of the scope of ``node`` that depend on it."""
        seen, frontier = OrderedSet(), [node]
        while frontier:
            for successor in state.successors(frontier.pop()):
                if successor is not exit_node and successor not in seen:
                    seen.add(successor)
                    frontier.append(successor)
        return seen

    def synchronize_nested_sdfg(self, sdfg: SDFG, written: AbstractSet[str], work_follows: bool) -> None:
        overwriting = self.states_overwriting_control_data(sdfg)
        for state in sdfg.states():
            self.synchronize_scope(state, None, written, work_follows or work_follows_state(state))
        for state in overwriting:
            sync = Sync("sync_threads", scope=SyncScope.BLOCK)
            first = state.source_nodes()
            state.add_node(sync)
            for node in first:
                state.add_nedge(sync, node, Memlet())
            self.placed += 1

    def states_overwriting_control_data(self, sdfg: SDFG) -> list[SDFGState]:
        """The states that write data in common memory after a transition or a condition may have read it."""
        common = OrderedSet(name for name, desc in sdfg.arrays.items() if desc.storage in COMMON_STORAGES)
        readers = [
            (common & edge.data.read_symbols(), self.states_of(edge.src))
            for region in sdfg.all_control_flow_regions()
            if not isinstance(region, ConditionalBlock)
            for edge in region.edges()
        ]
        readers += [
            (common & code.get_free_symbols(), self.states_of(region))
            for region in sdfg.all_control_flow_regions()
            for code in region.get_meta_codeblocks()
        ]
        readers = [(names, states) for names, states in readers if names]
        if not readers:
            return []
        reachable = self.reachable[sdfg.cfg_id]
        return [
            state
            for state in sdfg.states()
            if any(
                names & written_in(state)
                and any(
                    state in reachable[earlier] or (earlier is state and isinstance(state.parent_graph, LoopRegion))
                    for earlier in states
                )
                for names, states in readers
            )
        ]

    @staticmethod
    def states_of(block: ControlFlowBlock) -> list[SDFGState]:
        return list(block.states()) if isinstance(block, AbstractControlFlowRegion) else [block]
