# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pass that inserts thread-block barriers (:class:`~dace.libraries.standard.nodes.sync.Sync`) around GPU shared-memory
accesses."""

import warnings
from collections.abc import Iterator
from typing import NamedTuple, cast

from ordered_set import OrderedSet

import dace
from dace import SDFG, SDFGState, dtypes, properties, subsets, symbolic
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
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.sdfg.utils import dfs_topological_sort
from dace.transformation import helpers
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
class DefaultSharedMemorySync(ppl.Pass):
    """Insert a block :class:`Sync` after ``GPU_ThreadBlock`` map exits that write shared memory or ask for one
    (``force_syncthreads``: a block lowering whose lanes publish global memory to the next one), and after
    collaborative writes of shared memory.

    Barriers stay outside thread-block maps, where thread divergence would deadlock them. So a shared-memory write in
    a sequential map or loop nested in a thread-block map only warns, a write-then-read inside one thread-block map
    is not synchronized, and nested thread-block maps sync at the outermost exit.

    A thread-block map reading shared or published data that another map or a collaborative write of its kernel writes
    later, or anywhere in a sequential loop or map around both, is followed by a barrier too, unless one always runs
    between the two or each thread only reads elements it writes itself: a fast thread would overwrite what a slow one
    still reads.

    Code and copies outside of thread-block maps that read shared memory, which such a write may overwrite, get the
    barrier before the write instead: they may run in some threads only, the write runs in all.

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
            if isinstance(node, MapExit) and dtypes.is_static_thread_block(node.schedule):
                # The barriers of a tile node's threads are placed by InsertTileSync
                if not node.map.label.startswith(TILE_THREADS_MAP):
                    tb_map_exits[node] = parent_state
            elif isinstance(node, AccessNode) and self.is_collaborative_smem_write(node, parent_state):
                collaborative_smem_copies[node] = parent_state

        self.insert_synchronization_after_nodes(self.identify_synchronization_tb_exits(tb_map_exits))
        self.insert_synchronization_after_nodes(collaborative_smem_copies)
        for node, state in list(sdfg.all_nodes_recursive()):
            if (
                isinstance(node, MapEntry)
                and node.map.schedule == dtypes.ScheduleType.GPU_Device
                and node not in synchronized
            ):
                self.insert_synchronization_after_nodes(overwritten_readers(state, node))
                while writer := unseparated_write(state, node):
                    insert_synchronization_before_write(writer)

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
            isinstance(pred, MapExit) and dtypes.is_static_thread_block(pred.map.schedule)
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
            forced = map_exit.map.schedule.force_syncthreads or publishes_to_later_work(state, map_entry, map_exit)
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
        if dtypes.is_static_thread_block(parent_map.map.schedule):
            return True
        if parent_map.map.schedule == dtypes.ScheduleType.GPU_Device:
            return False
        parent = helpers.get_parent_map(parent_state, parent_map)
    return False


class BlockStep(NamedTuple):
    """A thread-block map, a collaborative write, code that reads shared memory outside of maps, or a block barrier
    (no reads and writes) of a kernel."""

    entry: MapEntry | None
    state: SDFGState
    #: ``(data, subset per thread, None if unknown)`` of the shared or published data accessed
    reads: list[tuple[str, subsets.Subset | None]]
    writes: list[tuple[str, subsets.Subset | None]]
    #: the sequential maps, loops and branches around it
    around: frozenset
    #: the nodes that make the accesses
    nodes: tuple = ()


def block_steps(
    state: SDFGState, scope: MapEntry | None, names: dict[str, str], around: frozenset
) -> Iterator[BlockStep]:
    """The steps in ``scope`` of ``state`` in execution order. ``names`` maps the data other threads see to the name it
    has in the SDFG of the kernel."""
    scopes = state.scope_dict()
    for node in dfs_topological_sort(state, state.source_nodes()):
        if scopes[node] is not scope:
            continue
        if isinstance(node, MapEntry) and dtypes.is_static_thread_block(node.map.schedule):
            # The barriers of a tile node's threads are placed by InsertTileSync
            if node.map.label.startswith(TILE_THREADS_MAP):
                continue
            reads = [(state.memlet_path(e)[0].data, e.data) for e in state.out_edges(node)]
            writes = [
                (state.memlet_path(e)[-1].data, e.data)
                for e in state.in_edges(state.exit_node(node))
                if not is_memory_engine_write(e, state)
            ]
            # A memlet naming data local to the map does not say which elements of the outer data a thread accesses
            reads, writes = (
                [
                    (names[outer.data], inner.subset if inner.data == outer.data else None)
                    for outer, inner in accesses
                    if not inner.is_empty() and outer.data in names
                ]
                for accesses in (reads, writes)
            )
            yield BlockStep(node, state, reads, writes, around, (node,))
        elif isinstance(node, MapEntry):
            yield from block_steps(state, node, names, around | {node})
        elif isinstance(node, NestedSDFG) and not node.sdfg.name.startswith(TILE_THREADS_MAP):
            inner = {
                name: f"{node.sdfg.cfg_id}.{name}"
                for name, desc in node.sdfg.arrays.items()
                if desc.storage == dtypes.StorageType.GPU_Shared
            }
            for edge in (*state.in_edges(node), *state.out_edges(node)):
                connector = edge.dst_conn if edge.dst is node else edge.src_conn
                if connector is not None and edge.data.data in names:
                    inner[connector] = names[edge.data.data]
            yield from region_steps(node.sdfg, inner, around)
        elif is_barrier(node):
            yield BlockStep(None, state, [], [], around)
        elif isinstance(node, (Tasklet, LibraryNode)):
            if reads := shared_reads(state, node, names):
                yield BlockStep(None, state, reads, [], around, (node,))
        elif isinstance(node, AccessNode):
            # What maps and nested SDFGs write is part of their own steps
            written = [
                e
                for e in state.in_edges(node)
                if not e.data.is_empty()
                and not isinstance(e.src, (MapExit, NestedSDFG))
                and not is_memory_engine_write(e, state)
            ]
            reads = shared_reads(state, node, names)
            writes = [(names[node.data], None)] if written and node.data in names else []
            if reads or writes:
                writers = tuple(e.src for e in written if isinstance(e.src, (Tasklet, LibraryNode))) or (node,)
                yield BlockStep(None, state, reads, writes, around, writers if writes else (node,))


def shared_reads(state: SDFGState, node: Node, names: dict[str, str]) -> list[tuple[str, None]]:
    """The shared memory that code or a copy at ``node`` reads, run by each thread or by all of them together."""
    reads = []
    for edge in state.in_edges(node):
        source = state.memlet_path(edge)[0].src
        if edge.data.is_empty() or not isinstance(source, AccessNode) or source is node:
            continue
        if source.data in names and source.desc(state).storage == dtypes.StorageType.GPU_Shared:
            reads.append((names[source.data], None))
    return reads


def region_steps(region: ControlFlowRegion, names: dict[str, str], around: frozenset) -> Iterator[BlockStep]:
    if isinstance(region, LoopRegion):
        around = around | {region}
    for block in dfs_topological_sort(region, [region.start_block]):
        if isinstance(block, SDFGState):
            yield from block_steps(block, None, names, around)
        elif isinstance(block, ConditionalBlock):
            for _, branch in block.branches:
                yield from region_steps(branch, names, around | {branch})
        elif isinstance(block, ControlFlowRegion):
            yield from region_steps(block, names, around)


def own_elements(reader: BlockStep, read: subsets.Subset, writer: BlockStep, write: subsets.Subset) -> bool:
    """Whether both access the same single element per thread: maps over one range in one SDFG, equal indices once the
    parameters are renamed, and an index ``parameter + number`` for every parameter."""
    if (
        reader.entry is None
        or writer.entry is None
        or read is None
        or write is None
        or reader.state.sdfg is not writer.state.sdfg
    ):
        return False
    if reader.entry.map.range != writer.entry.map.range or read.num_elements() != 1 or write.num_elements() != 1:
        return False
    params = reader.entry.map.params
    rename = dict(zip(writer.entry.map.params, params, strict=True))
    first, second = (
        [
            index.subs({s: symbolic.symbol(renaming.get(s.name, s.name)) for s in index.free_symbols})
            for index in map(symbolic.pystr_to_symbolic, subset.min_element())
        ]
        for subset, renaming in ((read, {}), (write, rename))
    )
    return first == second and all(
        size == 1 or any((index - symbolic.symbol(param)).is_number for index in first)
        for param, size in zip(params, reader.entry.map.range.size(), strict=True)
    )


def separated(steps: list[BlockStep], reader: int, writer: int) -> bool:
    """Whether a barrier always runs after ``steps[reader]`` and before a ``steps[writer]`` that follows it, in the same
    iteration if the writer comes later, else in the next one of a loop around both. A barrier in a loop or a branch of
    its own may not run."""
    shared = steps[reader].around & steps[writer].around
    for index, step in enumerate(steps):
        if step.entry is not None or step.reads or step.writes or not shared <= step.around:
            continue
        with_reader, with_writer = step.around <= steps[reader].around, step.around <= steps[writer].around
        if reader < index < writer and (with_reader or with_writer):
            return True
        if writer < reader and ((index > reader and with_reader) or (index < writer and with_writer)):
            return True
    return False


def kernel_steps(state: SDFGState, kernel: MapEntry) -> list[BlockStep]:
    names = {
        name: name
        for name, desc in state.sdfg.arrays.items()
        if not desc.transient or desc.storage in (dtypes.StorageType.GPU_Shared, dtypes.StorageType.GPU_Global)
    }
    return list(block_steps(state, kernel, names, frozenset()))


def overwritten(steps: list[BlockStep], position: int, index: int) -> bool:
    """Whether ``steps[index]`` may overwrite what ``steps[position]`` reads, with no barrier between."""
    reader, writer = steps[position], steps[index]
    repeats = any(isinstance(scope, (LoopRegion, MapEntry)) for scope in reader.around & writer.around)
    return (
        (index > position or repeats)
        and any(
            data == other and not own_elements(reader, read, writer, write)
            for data, read in reader.reads
            for other, write in writer.writes
        )
        and not separated(steps, position, index)
    )


def overwritten_readers(state: SDFGState, kernel: MapEntry) -> dict[MapExit, SDFGState]:
    """The thread-block maps of ``kernel`` that need a barrier because another thread may overwrite what they read."""
    steps = kernel_steps(state, kernel)
    needed: dict[MapExit, SDFGState] = {}
    for position, reader in enumerate(steps):
        for index, writer in enumerate(steps):
            if reader.entry is not None and writer.entry is not reader.entry and overwritten(steps, position, index):
                needed[reader.state.exit_node(reader.entry)] = reader.state
    return needed


def unseparated_write(state: SDFGState, kernel: MapEntry) -> BlockStep | None:
    """A write of ``kernel`` that may overwrite what code or a copy outside of thread-block maps reads, and that no
    barrier precedes yet."""
    steps = kernel_steps(state, kernel)
    for position, reader in enumerate(steps):
        if reader.entry is not None:
            continue
        for index, writer in enumerate(steps):
            # A tasklet that writes what it reads itself cannot be separated from itself
            if set(reader.nodes) & set(writer.nodes) or not overwritten(steps, position, index):
                continue
            if not all(any(map(is_barrier, writer.state.predecessors(node))) for node in writer.nodes):
                return writer
    return None


def insert_synchronization_before_write(writer: BlockStep):
    """Insert a block :class:`Sync` before ``writer``: all threads of the block reach a write of shared memory, while the
    code that read it may be guarded to some of them."""
    state = writer.state
    sync = Sync("sync_threads", scope=SyncScope.BLOCK)
    scope = state.entry_node(writer.nodes[0])
    state.add_node(sync)
    for node in writer.nodes:
        for pred in state.predecessors(node):
            if pred is not sync:
                state.add_edge(pred, None, sync, None, dace.Memlet())
        state.add_edge(sync, None, node, None, dace.Memlet())
    if scope is not None and not state.in_edges(sync):
        state.add_edge(scope, None, sync, None, dace.Memlet())
