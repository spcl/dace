# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pass that inserts thread-block barriers (:class:`~dace.libraries.standard.nodes.sync.Sync`) around GPU shared-memory
accesses."""

import warnings
from typing import cast

from ordered_set import OrderedSet

import dace
from dace import SDFG, SDFGState, dtypes, properties
from dace.libraries.standard.nodes.copy.common import (
    MEMORY_ENGINE_BARRIER_INPUT_NAME,
    MEMORY_ENGINE_BARRIER_OUTPUT_NAME,
)
from dace.libraries.standard.nodes.sync import Sync, SyncScope, enclosing_kernel, has_grid_sync
from dace.libraries.tileops.expansions import TILE_THREADS_MAP
from dace.optionals import required
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.nodes import AccessNode, LibraryNode, MapEntry, MapExit, NestedSDFG, Node, Tasklet
from dace.sdfg.scope import is_in_scope
from dace.sdfg.state import LoopRegion
from dace.transformation import helpers, transformation
from dace.transformation import pass_pipeline as ppl


def is_shared_memory_write(node: Node, state: SDFGState) -> bool:
    """Whether ``node`` is a ``GPU_Shared`` access node with a non-empty incoming edge."""
    return (
        isinstance(node, AccessNode)
        and node.desc(state).storage == dtypes.StorageType.GPU_Shared
        and any(not edge.data.is_empty() for edge in state.in_edges(node))
    )


#: The code of a barrier tasklet.
BARRIER = "__syncthreads();"


def is_barrier(node: Node) -> bool:
    """Whether ``node`` is a block :class:`Sync` or a ``__syncthreads()`` tasklet."""
    if isinstance(node, Sync):
        return node.scope == SyncScope.BLOCK
    return isinstance(node, Tasklet) and node.language == dtypes.Language.CPP and node.code.as_string.strip() == BARRIER


def followed_by_barrier(node: Node, state: SDFGState) -> bool:
    """Whether a block barrier directly follows ``node`` (a staging pass placed one barrier for
    several shared-memory writes)."""
    return any(is_barrier(succ) for succ in state.successors(node))


@properties.make_properties
@transformation.explicit_cf_compatible
class DefaultSharedMemorySync(ppl.Pass):
    """Insert a block :class:`Sync` after ``GPU_ThreadBlock`` map exits that write shared memory or ask for one
    (``gpu_force_syncthreads``: a block lowering whose lanes publish global memory to the next one), and after
    collaborative writes of shared memory.

    Barriers stay outside thread-block maps, where thread divergence would deadlock them. So a shared-memory write in
    a sequential map or loop nested in a thread-block map only warns, a write-then-read inside one thread-block map
    is not synchronized, and nested thread-block maps sync at the outermost exit.

    Memory engine (TMA) writes get no barrier: a load completes on an mbarrier, whose wait makes the data visible to
    every waiting thread (and placing it is up to the copy or ``InsertAsyncWaits``), and the tasklets initializing
    or invalidating mbarriers synchronize themselves. They are recognized by their ``_tma_bar`` input and
    ``_tma_bar_out`` output connectors.
    """

    def apply_pass(self, sdfg: SDFG, _):
        tb_map_exits: dict[MapExit, SDFGState] = {}
        collaborative_smem_copies: dict[AccessNode, SDFGState] = {}
        # The producer of a kernel with a grid barrier placed every barrier of it
        synchronized = OrderedSet(
            n
            for n, state in sdfg.all_nodes_recursive()
            if isinstance(n, MapEntry) and n.map.schedule == dtypes.ScheduleType.GPU_Device and has_grid_sync(state, n)
        )
        for node, parent_state in sdfg.all_nodes_recursive():
            if isinstance(node, (MapExit, AccessNode)) and synchronized:
                kernel = enclosing_kernel(parent_state.sdfg, parent_state, node)
                if kernel is not None and kernel[1] in synchronized:
                    continue
            if isinstance(node, MapExit) and node.schedule == dtypes.ScheduleType.GPU_ThreadBlock:
                # The barriers of a tile node's threads are placed by InsertTileSync
                if not node.map.label.startswith(TILE_THREADS_MAP):
                    tb_map_exits[node] = parent_state
            elif isinstance(node, AccessNode) and self.is_collaborative_smem_write(node, parent_state):
                collaborative_smem_copies[node] = parent_state

        self.insert_synchronization_after_nodes(self.identify_synchronization_tb_exits(tb_map_exits))
        self.insert_synchronization_after_nodes(collaborative_smem_copies)

    def is_collaborative_smem_write(self, node: AccessNode, state: SDFGState) -> bool:
        """Whether ``node`` is shared memory written in a kernel but outside any thread-block map."""
        if node.desc(state).storage != dtypes.StorageType.GPU_Shared or followed_by_barrier(node, state):
            return False
        # The barriers of a tile node's threads are placed by InsertTileSync
        if all(
            isinstance(pred, NestedSDFG) and pred.sdfg.name.startswith(TILE_THREADS_MAP)
            for pred in state.predecessors(node)
        ):
            return False
        if all(
            isinstance(pred, MapExit) and pred.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock
            for pred in state.predecessors(node)
        ):
            return False
        if all(edge.data.is_empty() for edge in state.in_edges(node)):
            return False
        if all(is_memory_engine_write(edge, state) for edge in state.in_edges(node) if not edge.data.is_empty()):
            return False
        return is_in_scope(state.sdfg, state, node, [dtypes.ScheduleType.GPU_Device]) and not is_in_scope(
            state.sdfg, state, node, [dtypes.ScheduleType.GPU_ThreadBlock]
        )

    def identify_synchronization_tb_exits(self, tb_map_exits: dict[MapExit, SDFGState]) -> dict[MapExit, SDFGState]:
        """The thread-block exits that write shared memory or force a barrier, and need one after them."""
        sync_requiring_exits: dict[MapExit, SDFGState] = {}
        for map_exit, state in tb_map_exits.items():
            map_entry = state.entry_node(map_exit)
            writes_to_smem, race_cond_danger, has_tb_parent = self.tb_exits_analysis(map_entry, map_exit, state)
            forced = map_exit.map.gpu_force_syncthreads or publishes_to_later_work(state, map_entry, map_exit)
            if has_tb_parent or not (writes_to_smem or forced) or followed_by_barrier(map_exit, state):
                continue
            if race_cond_danger:
                warnings.warn(
                    f"Race condition danger: LoopRegion or Sequential Map inside ThreadBlock map {map_entry} "
                    "writes to GPU shared memory. No synchronization occurs for intermediate steps, "
                    "because '__syncthreads()' is only called outside the ThreadBlock map to avoid potential deadlocks."
                    "Please consider moving the LoopRegion or Sequential Map outside the ThreadBlock map."
                )
            sync_requiring_exits[map_exit] = state
        return sync_requiring_exits

    def tb_exits_analysis(self, map_entry: MapEntry, map_exit: MapExit, state: SDFGState) -> tuple[bool, bool, bool]:
        """``(writes shared memory, race danger, nested in another thread-block map)`` of a thread-block map.

        The race danger is a shared write inside a sequential map or loop, even a single-iteration one.
        """
        nested_sdfgs = [n.sdfg for n in state.all_nodes_between(map_entry, map_exit) if isinstance(n, NestedSDFG)]
        race_cond_danger = any(self.writes_to_smem_inside_loopregion(sd) for sd in nested_sdfgs) or any(
            cast(MapEntry, inner_scope).map.schedule == dtypes.ScheduleType.Sequential
            and self.map_writes_to_smem(inner_scope, inner_state)
            for inner_state, inner_scope in helpers.get_internal_scopes(state, map_entry)
        )
        return (
            self.map_writes_to_smem(map_entry, state),
            race_cond_danger,
            nested_in_threadblock_map(state, map_entry),
        )

    def writes_to_smem_inside_loopregion(self, sdfg: SDFG) -> bool:
        """Whether ``sdfg``, nested SDFGs included, writes shared memory inside a loop region."""
        for node in sdfg.nodes():
            if isinstance(node, LoopRegion):
                if any(is_shared_memory_write(subnode, parent) for subnode, parent in node.all_nodes_recursive()):
                    return True
            elif isinstance(node, NestedSDFG) and self.writes_to_smem_inside_loopregion(node.sdfg):
                return True
        return False

    def sdfg_writes_to_smem(self, sdfg: SDFG) -> bool:
        return any(is_shared_memory_write(node, state) for node, state in sdfg.all_nodes_recursive())

    def map_writes_to_smem(self, map_entry: MapEntry, state: SDFGState) -> bool:
        """Whether the map writes shared memory at its exit, in its scope or through a nested SDFG."""
        map_exit = state.exit_node(map_entry)
        if any(
            isinstance(edge.dst, AccessNode)
            and edge.dst.desc(state).storage == dtypes.StorageType.GPU_Shared
            and not edge.data.is_empty()
            for edge in state.out_edges(map_exit)
        ):
            return True
        return any(
            is_shared_memory_write(node, state)
            or (isinstance(node, NestedSDFG) and self.sdfg_writes_to_smem(node.sdfg))
            for node in state.all_nodes_between(map_entry, required(map_exit))
        )

    def insert_synchronization_after_nodes(self, nodes: dict[Node, SDFGState]):
        """Insert a block :class:`Sync` after each given node, ordered before the node's successors."""
        for node, state in nodes.items():
            sync = Sync("sync_threads", scope=SyncScope.BLOCK)
            state.add_node(sync)
            for succ in state.successors(node):
                state.add_edge(sync, None, succ, None, dace.Memlet())
            state.add_edge(node, None, sync, None, dace.Memlet())


def is_memory_engine_write(edge: MultiConnectorEdge[dace.Memlet], state: SDFGState) -> bool:
    """Whether ``edge`` is written by a memory engine load or an mbarrier initialization, which synchronize through
    their mbarriers and need no block barrier.

    :param edge: An edge writing an access node.
    :param state: The state holding ``edge``.
    """
    src = state.memlet_path(edge)[0].src
    if not isinstance(src, Tasklet):
        return False
    return (
        MEMORY_ENGINE_BARRIER_INPUT_NAME in src.in_connectors or MEMORY_ENGINE_BARRIER_OUTPUT_NAME in src.out_connectors
    )


def reads_arrays(node: Node, state: SDFGState, arrays: set[str]) -> bool:
    """Whether ``node`` consumes one of ``arrays``: a code node reading it, or an access node a copy fills from it."""
    if isinstance(node, (Tasklet, NestedSDFG, LibraryNode)):
        return any(not edge.data.is_empty() and edge.data.data in arrays for edge in state.in_edges(node))
    if isinstance(node, AccessNode):
        return any(
            not edge.data.is_empty()
            and isinstance(source := state.memlet_path(edge)[0].src, AccessNode)
            and source.data in arrays
            for edge in state.in_edges(node)
        )
    return False


def control_flow_reads_arrays(sdfg: SDFG, arrays: set[str]) -> bool:
    """Whether an interstate edge, or the condition of a loop or branch, of ``sdfg`` reads one of ``arrays``."""
    return any(not arrays.isdisjoint(edge.data.read_symbols()) for edge in sdfg.all_interstate_edges()) or any(
        not arrays.isdisjoint(code.get_free_symbols())
        for region in sdfg.all_control_flow_regions()
        for code in region.get_meta_codeblocks()
    )


def region_reads_arrays(region: LoopRegion | MapEntry, arrays: set[str], sdfg: SDFG, root: SDFG) -> bool:
    """Whether work inside ``region`` consumes one of ``arrays``.

    :param region: The enclosing loop or sequential map to inspect.
    :param arrays: Names of the arrays published by the writer, as ``sdfg`` names them.
    :param sdfg: The SDFG holding the writer.
    :param root: The outermost SDFG. A map entry reached through a nested SDFG boundary lives in an enclosing SDFG's
                 state, not the state holding the writer, so its scope is looked up in the state containing it.
    :return: True if a code node in the region reads one of ``arrays``, or the region lies outside ``sdfg``, where
             the arrays carry other names, or a map scope could not be located.
    """
    if isinstance(region, LoopRegion):
        if region.sdfg is not sdfg:
            # The enclosing SDFG names the arrays through the nested SDFG's connectors: keep the barrier.
            return True
        return any(reads_arrays(node, parent, arrays) for node, parent in region.all_nodes_recursive())
    state = next(
        (parent for node, parent in root.all_nodes_recursive() if node is region and isinstance(parent, SDFGState)),
        None,
    )
    if state is None or state.sdfg is not sdfg:
        # An unlocated map scope, or one in an enclosing SDFG, is a potential reader: keep the barrier.
        return True
    return any(
        reads_arrays(node, state, arrays)
        for node in state.scope_subgraph(region, include_entry=False, include_exit=False).nodes()
    )


def reads_after_nested_sdfg(sdfg: SDFG, published: set[str]) -> bool:
    """Whether kernel work after ``sdfg``'s nested SDFG node, in the enclosing state, reads one of ``published``.

    The enclosing state names the arrays through the nested SDFG node's out connectors. The walk stops at the
    kernel's exit: work after the kernel runs after every lane.

    :param sdfg: A nested SDFG whose top level holds the writer.
    :param published: Names of the published arrays inside ``sdfg``.
    :return: True if a later node in the kernel reads one of them, or no GPU_Device map of its state encloses the
             nested SDFG node, so the kernel lies further out and the walk cannot tell.
    """
    node, state = sdfg.parent_nsdfg_node, sdfg.parent
    scope = state.entry_node(node)
    while scope is not None and scope.map.schedule != dtypes.ScheduleType.GPU_Device:
        scope = state.entry_node(scope)
    if scope is None:
        # The kernel lies further out: later states of the enclosing SDFG still run in it.
        return True
    outer = {
        edge.data.data for edge in state.out_edges(node) if edge.src_conn in published and not edge.data.is_empty()
    }
    return read_later_in_kernel(state, node, outer)


def read_later_in_kernel(state: SDFGState, node: Node, arrays: set[str]) -> bool:
    """Whether work after ``node`` in its kernel, in ``state``, reads one of ``arrays``. The walk stops at the exit of the
    kernel: what follows runs in another launch, after every lane."""
    seen: OrderedSet[Node] = OrderedSet()
    frontier = [edge.dst for edge in state.out_edges(node)]
    while frontier:
        current = frontier.pop()
        if current in seen:
            continue
        seen.add(current)
        if isinstance(current, MapExit) and current.map.schedule == dtypes.ScheduleType.GPU_Device:
            continue
        if reads_arrays(current, state, arrays):
            return True
        frontier.extend(edge.dst for edge in state.out_edges(current))
    return False


def publishes_to_later_work(state: SDFGState, entry: MapEntry, exit_node: MapExit) -> bool:
    """Whether the thread-block map writes data that later work in the same kernel reads on another thread.

    A non-private write alone is not enough: a pipelined loop's lanes can write an output that no work in the kernel
    reads (the host reads it after the kernel), and its own slot barriers already order the iterations. A block barrier
    is only due when a consumer of the published data can run before the writing lanes have all finished.
    """
    sdfg = state.sdfg
    published = {
        edge.data.data
        for edge in state.out_edges(exit_node)
        if not edge.data.is_empty()
        and (
            not sdfg.arrays[edge.data.data].transient
            or sdfg.arrays[edge.data.data].storage == dtypes.StorageType.GPU_Global
        )
    }
    if not published:
        return False
    root = sdfg
    while root.parent_sdfg is not None:
        root = root.parent_sdfg
    for scope in helpers.get_parent_map_and_loop_scopes(sdfg, entry, state):
        if isinstance(scope, MapEntry) and scope.map.schedule == dtypes.ScheduleType.GPU_Device:
            break
        if isinstance(scope, LoopRegion) or (
            isinstance(scope, MapEntry) and scope.map.schedule == dtypes.ScheduleType.Sequential
        ):
            if region_reads_arrays(scope, published, sdfg, root):
                return True
    if (
        state.entry_node(entry) is None
        and sdfg.parent_nsdfg_node is not None
        and reads_after_nested_sdfg(sdfg, published)
    ):
        return True
    if state.entry_node(entry) is None and (
        any(
            parent is not state and reads_arrays(node, parent, published) for node, parent in sdfg.all_nodes_recursive()
        )
        or control_flow_reads_arrays(sdfg, published)
    ):
        return True
    return read_later_in_kernel(state, exit_node, published)


def nested_in_threadblock_map(state: SDFGState, map_entry: MapEntry) -> bool:
    """Whether another ``GPU_ThreadBlock`` map sits between the enclosing kernel and ``map_entry``."""
    parent = helpers.get_parent_map(state, map_entry)
    while parent:
        parent_map, parent_state = parent
        assert isinstance(parent_map, MapEntry)
        if parent_map.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock:
            return True
        if parent_map.map.schedule == dtypes.ScheduleType.GPU_Device:
            return False
        parent = helpers.get_parent_map(parent_state, parent_map)
    return False
