# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU stream scheduling strategies: each sets ``Node.gpu_stream_id`` on the root SDFG and later inserts its waits.

A strategy's ``assign_streams`` picks the stream of every node that issues GPU work (the per-component strategy stamps
every node of a GPU component, access nodes included); ``gpu_stream_id is None`` means the node is on no stream.
``insert_syncs``, which :class:`GPUStreamWiring` calls once the streams are wired, adds the host waits where the host
reads GPU results or overwrites data queued GPU work may still use. :class:`GPUStreamPipeline` runs everything; its
module shows the pass order and the strategies.
"""

from typing import Any

from ordered_set import OrderedSet

import dace
from dace import SDFG, SDFGState, data, dtypes, properties
from dace.config import Config
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.sync import GPU_STREAM, Sync, SyncScope
from dace.libraries.standard.nodes.sync import STREAM_CONNECTOR as SYNC_STREAM_CONNECTOR
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.graph import NodeT
from dace.sdfg.nodes import Node
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    LoopRegion,
    ReturnBlock,
    is_written,
)
from dace.sdfg.utils import dfs_topological_sort, reference_targets
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import (
    GPU_STREAM_ARRAY,
    STREAM_CONNECTOR,
    NodeKind,
    block_host_reads_and_writes,
    classify_node,
    classify_state_top_level,
    find_inner_gpu_consumers,
    fold_kinds,
    host_scratch_of_kernels,
    in_scope_of,
    is_already_lowered_gpu_runtime_call,
    is_gpu_array_libnode,
    is_gpu_copy_or_fill_libnode,
    is_gpu_relevant_node,
    is_stream_wiring_applied,
    persisted_stream_assignments,
    weakly_connected_node_sets,
    with_referenced,
)
from dace.transformation.passes.gpu_specialization.split_state_by_gpu_class import SplitStateByGPUClass
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies


class GPUStreamSchedulingStrategy(ppl.Pass):
    """Base of the GPU stream strategies; :class:`GPUStreamWiring` calls :meth:`insert_syncs`."""

    def depends_on(self) -> set[type[ppl.Pass] | ppl.Pass]:
        # Requires explicit GPU copies
        return {InsertExplicitCopies}

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[nodes.Node, int] | None:
        if sdfg.parent_sdfg is not None:
            raise ValueError(
                f"{type(self).__name__}: stream scheduling must run on the root SDFG. "
                f"Got nested SDFG '{sdfg.name}' (parent '{sdfg.parent_sdfg.name}'). "
                "Nested SDFGs share the root's decisions; do not invoke the strategy on them."
            )
        return self.assign_streams(sdfg)

    def assign_streams(self, sdfg: SDFG) -> dict[nodes.Node, int]:
        """Sets ``gpu_stream_id`` on the nodes the strategy puts on a stream; returns the assignment."""
        raise NotImplementedError(f"{type(self).__name__} did not implement assign_streams(sdfg).")

    def insert_syncs(self, sdfg: SDFG, assignments: dict[nodes.Node, int]):
        """Adds the :class:`Sync` nodes and sync states the strategy needs, after the streams are wired."""
        raise NotImplementedError(f"{type(self).__name__} did not implement insert_syncs(sdfg, assignments).")


def is_gpu_global_access(node, state: SDFGState) -> bool:
    """Whether ``node`` is an access node of a ``GPU_Global`` array."""
    return isinstance(node, nodes.AccessNode) and node.desc(state.parent).storage == dtypes.StorageType.GPU_Global


def is_non_gpu_accessible(node, state: SDFGState) -> bool:
    """Whether ``node`` is an access node of an array a GPU kernel cannot address."""
    return (
        isinstance(node, nodes.AccessNode)
        and node.desc(state.parent).storage not in dtypes.GPU_KERNEL_ACCESSIBLE_STORAGES
    )


def is_gpu_device_exit(node) -> bool:
    """Whether ``node`` ends a GPU kernel (a ``GPU_Device`` or ``GPU_Persistent`` scope)."""
    return isinstance(node, nodes.ExitNode) and node.schedule in dtypes.GPU_KERNEL_SCHEDULES


def both_within_gpu_kernel(state: SDFGState, src: nodes.Node, dst: nodes.Node) -> bool:
    """Whether ``src`` and ``dst`` are both inside a GPU scope, so the edge between them is device code."""
    return in_scope_of(state, src, dtypes.GPU_SCHEDULES) and in_scope_of(state, dst, dtypes.GPU_SCHEDULES)


@properties.make_properties
class PerComponentGPUStreamScheduler(GPUStreamSchedulingStrategy):
    """One stream per weakly connected component of a root state (wrapping at
    ``compiler.cuda.max_concurrent_streams``); nested SDFGs inherit it. Syncs follow :func:`edge_needs_state_end_sync`."""

    def __init__(self, max_concurrent_streams: int | None = None):
        # ``None`` reads ``compiler.cuda.max_concurrent_streams``; -1 puts every component on stream 0
        self._max_concurrent_streams = max_concurrent_streams

    def assign_streams(self, sdfg: SDFG) -> dict[nodes.Node, int]:
        """Sets ``gpu_stream_id`` on every node of each component that needs a stream; returns the assignment."""
        assignments: dict[nodes.Node, int] = dict()
        self.assign_in_states(sdfg, sdfg.states(), assignments)
        return assignments

    def assign_in_states(self, sdfg: SDFG, states, assignments: dict[nodes.Node, int]) -> None:
        """Assign the components of ``states``, root states of ``sdfg``, into ``assignments``."""
        for state in states:
            self.assign_in_state(sdfg, False, state, assignments, 0)

    def assign_in_state(
        self, sdfg: SDFG, in_nested_sdfg: bool, state: SDFGState, assignments: dict[nodes.Node, int], gpu_stream: int
    ):
        """Gives each GPU component of ``state`` the next stream; a nested SDFG's components inherit ``gpu_stream``."""
        for component in weakly_connected_node_sets(state):
            if not self.requires_gpu_stream(state, component):
                continue
            # A component with a stream id is settled; later components still move past that stream
            preassigned = next((n.gpu_stream_id for n in component if n.gpu_stream_id is not None), None)
            if preassigned is not None:
                for node in component:
                    assignments[node] = preassigned
                if not in_nested_sdfg:
                    gpu_stream = self.next_stream(max(gpu_stream, preassigned))
                continue
            assigned_before = len(assignments)
            for node in component:
                assignments[node] = gpu_stream
                node.gpu_stream_id = gpu_stream
                if isinstance(node, nodes.NestedSDFG):
                    for nested_state in node.sdfg.states():
                        self.assign_in_state(node.sdfg, True, nested_state, assignments, gpu_stream)
            if not in_nested_sdfg and len(assignments) > assigned_before:
                gpu_stream = self.next_stream(gpu_stream)

    def next_stream(self, gpu_stream: int) -> int:
        """The stream after ``gpu_stream``: unbounded (0), always 0 (-1), else wrapping at the configured maximum."""
        limit = self._max_concurrent_streams
        if limit is None:
            limit = int(Config.get("compiler", "cuda", "max_concurrent_streams"))
        if limit == 0:
            return gpu_stream + 1
        if limit == -1:
            # Every stream is the default (null) stream
            return 0
        return (gpu_stream + 1) % limit

    def requires_gpu_stream(self, state: SDFGState, component: set[NodeT]) -> bool:
        """Whether ``component`` issues GPU work or touches ``GPU_Global`` data, in nested SDFGs included."""
        sdfg = state.parent
        for node in component:
            if isinstance(node, nodes.NestedSDFG):
                if any(is_gpu_relevant_node(n, parent.sdfg, parent) for n, parent in node.sdfg.all_nodes_recursive()):
                    return True
            elif is_gpu_relevant_node(node, sdfg, state):
                return True
        return False

    def insert_syncs(self, sdfg: SDFG, assignments: dict[nodes.Node, int]):
        """Ends each state with a wait on its streams; a host read of a GPU-to-host copy waits right after it."""
        state_end, per_node = self.classify_sync_points(sdfg, assignments)
        insert_state_end_syncs(state_end, assignments)
        insert_per_node_syncs(per_node, assignments)
        insert_host_map_syncs(state for level in sdfg.all_sdfgs_recursive() for state in level.states())

    def classify_sync_points(
        self, sdfg: SDFG, assignments: dict[nodes.Node, int], blocks=None
    ) -> tuple[dict[SDFGState, OrderedSet], dict[nodes.Node, SDFGState]]:
        """Returns ``state_end``, the streams each state ends with a :class:`Sync` on, and ``per_node``, the nodes
        receiving a GPU-to-host copy that a host node of the same state reads, so a :class:`Sync` follows them.

        :param blocks: Root blocks of ``sdfg`` to look in, with everything nested in them; ``None`` for all of
            ``sdfg``."""
        state_end: dict[SDFGState, OrderedSet] = {}
        per_node: dict[nodes.Node, SDFGState] = {}
        scopes = [sdfg] if blocks is None else blocks
        for edge, parent in (pair for scope in scopes for pair in scope.all_edges_recursive()):
            if not isinstance(parent, SDFGState):
                continue
            if not edge_needs_state_end_sync(edge, parent):
                continue
            if edge.src not in assignments:
                raise NotImplementedError(
                    f"Cannot synchronize state {parent.label}: {edge.src} queues GPU work but has no stream"
                )
            state_end.setdefault(parent, OrderedSet()).add(assignments[edge.src])
            # GPU work wrote host memory (a copy, a kernel on pinned memory) that a node of this state reads next:
            # the host waits right after the write
            if (
                isinstance(edge.dst, nodes.AccessNode)
                and not edge.data.is_empty()  # an empty edge orders the stream chain, it writes no data
                and edge.dst.desc(parent).storage not in GPU_RESIDENT_STORAGES
                and not in_scope_of(parent, edge.dst, dtypes.GPU_SCHEDULES)
                and parent.out_degree(edge.dst) > 0
            ):
                per_node[edge.dst] = parent
        return state_end, per_node


def gpu_to_host_copy(edge, state: SDFGState) -> bool:
    """Whether ``edge`` copies a ``GPU_Global`` array to host memory outside a kernel."""
    return (
        is_gpu_global_access(edge.src, state)
        and is_non_gpu_accessible(edge.dst, state)
        and not both_within_gpu_kernel(state, edge.src, edge.dst)
    )


def edge_needs_state_end_sync(edge, state: SDFGState) -> bool:
    """Whether ``edge`` queues GPU work that the end of ``state`` must wait for, on the stream of ``edge.src``.

    Every node of a component shares its stream. The edges that need the wait: a GPU-to-host copy, a host-to-GPU copy,
    a kernel exit writing an array, a GPU copy or fill library node, or a lowered runtime call.
    """
    src, dst = edge.src, edge.dst
    return (
        gpu_to_host_copy(edge, state)
        # The async copy reads the host source later: the host must not overwrite it before the copy ends
        or (
            is_non_gpu_accessible(src, state)
            and is_gpu_global_access(dst, state)
            and not both_within_gpu_kernel(state, src, dst)
        )
        # The kernel may write ``GPU_Global`` or host memory it can address (``CPU_Pinned``)
        or (is_gpu_device_exit(src) and isinstance(dst, nodes.AccessNode) and not edge.data.is_empty())
        or (is_gpu_copy_or_fill_libnode(src, state.sdfg, state) and STREAM_CONNECTOR in src.in_connectors)
        or (is_gpu_array_libnode(src, state.sdfg, state) and STREAM_CONNECTOR in src.in_connectors)
        or is_already_lowered_gpu_runtime_call(src)
    )


def iedge_reads_gpu_array(edge_data: "dace.InterstateEdge", sdfg: SDFG, gpu_written: OrderedSet) -> bool:
    """Whether the host evaluation of an interstate edge reads a GPU-written array."""
    return bool(edge_data.read_symbols() & sdfg.arrays.keys() & gpu_written)


def meta_reads_gpu_written(block, sdfg: SDFG, gpu_written: OrderedSet) -> bool:
    """Whether ``block``'s own control-flow code (a branch condition, a loop's init / condition / update)
    reads a GPU-written array. That code runs on the host before anything inside ``block``."""
    reads = {str(sym) for code in block.get_meta_codeblocks() for sym in code.get_free_symbols()}
    return bool(reads & sdfg.arrays.keys() & gpu_written)


def block_reads_gpu_written(block, gpu_written: OrderedSet) -> bool:
    """Whether ``block`` reads a GPU-written array."""
    read_set, _ = block.read_and_write_sets()
    return bool(set(read_set) & gpu_written)


def classify_root_block(block) -> NodeKind:
    """Where a state or control-flow region computes, folded over its contents."""
    if isinstance(block, SDFGState):
        return classify_state_top_level(block)
    if isinstance(block, AbstractControlFlowRegion):
        return fold_kinds(classify_root_block(child) for child in block.nodes())
    if isinstance(block, (BreakBlock, ContinueBlock, ReturnBlock)):
        return NodeKind.NEUTRAL
    raise NotImplementedError(
        f"Cannot schedule GPU kernels and streams: unknown block type {type(block).__name__} ({block})"
    )


def leaves_gpu_work(block, sync_states=frozenset(), synced_edges=None) -> bool:
    """Whether GPU work ``block`` queues may still run when it ends: a GPU state, or a control-flow region one of
    whose ends a GPU state reaches without passing one of ``sync_states`` or ``synced_edges``. A ``MIXED`` state
    waits after itself, so it leaves none."""
    if block in sync_states:
        return False
    if isinstance(block, SDFGState):
        return classify_state_top_level(block) == NodeKind.GPU
    if isinstance(block, ConditionalBlock):
        return any(leaves_gpu_work(body, sync_states, synced_edges) for _, body in block.branches)
    if isinstance(block, AbstractControlFlowRegion):
        if any(
            leaves_gpu_work(sink, sync_states, synced_edges)
            or unsynced_gpu_predecessors(block, sink, sync_states, synced_edges)
            for sink in block.nodes()
            if block.out_degree(sink) == 0 and not isinstance(sink, ReturnBlock)
        ):
            return True
        if isinstance(block, LoopRegion):
            # A ``break``, or a ``continue`` in the last iteration, leaves the loop without reaching its normal sinks.
            for parent_reg, jump in loop_exit_blocks(block, (BreakBlock, ContinueBlock)):
                if pending_gpu_up_to(parent_reg, jump, block, sync_states, synced_edges):
                    return True
        return False
    return False


def block_writes_gpu_accessed(block, gpu_accessed: OrderedSet) -> bool:
    """Whether ``block`` writes an array GPU work touches: the stream may still be reading or writing it."""
    write_set = block.read_and_write_sets()[1]
    return bool(set(write_set) & gpu_accessed)


def arrays_accessed(blocks) -> OrderedSet:
    """Arrays that GPU states in ``blocks`` read or write."""
    out: OrderedSet[str] = OrderedSet()
    for block in blocks:
        for state in block_states(block):
            if classify_state_top_level(state) == NodeKind.GPU:
                read_set, write_set = state.read_and_write_sets()
                out |= with_referenced(state.sdfg, read_set)
                out |= with_referenced(state.sdfg, write_set)
    return out


def unsynced_gpu_predecessors(region, block, sync_states, synced_edges=None) -> list[Any]:
    """Blocks that reach ``block`` in ``region`` without passing a sync state, a ``synced_edges`` edge, or a
    ``MIXED`` state (which synchronizes stream 0 at its end) and may leave GPU work running."""
    if isinstance(region, ConditionalBlock):
        return []
    seen, pending, found = {block}, [block], []
    while pending:
        for edge in region.in_edges(pending.pop()):
            if synced_edges and edge in synced_edges:
                continue
            src = edge.src
            if src in seen or src in sync_states:
                continue
            seen.add(src)
            if isinstance(src, SDFGState) and classify_state_top_level(src) == NodeKind.MIXED:
                continue
            pending.append(src)
            if leaves_gpu_work(src, sync_states, synced_edges):
                found.append(src)
    return found


def _prepend_sync_state(parent_region, block) -> SDFGState:
    """Inserts a sync state as the predecessor (and start block, if ``block`` had no in-edges) of ``block``."""
    sync_state = make_state_end_sync_state(parent_region, label_hint=block.label)
    is_start = parent_region.start_block is block
    parent_region.add_edge(sync_state, block, dace.InterstateEdge())
    if is_start:
        parent_region.start_block = parent_region.node_id(sync_state)
    return sync_state


def loop_exit_blocks(
    loop: LoopRegion, block_type: type | tuple[type, ...]
) -> list[tuple[AbstractControlFlowRegion, Any]]:
    """Every ``(parent_region, block)`` of ``block_type`` targeting ``loop`` (walking into conditionals, stopping at
    inner loops)."""
    found: list[tuple[AbstractControlFlowRegion, Any]] = []

    def walk(region: AbstractControlFlowRegion) -> None:
        for block in list(region.nodes()):
            if isinstance(block, block_type):
                found.append((region, block))
            elif isinstance(block, AbstractControlFlowRegion) and not isinstance(block, LoopRegion):
                walk(block)

    walk(loop)
    return found


def pending_gpu_up_to(
    region: AbstractControlFlowRegion, block, stop_region: AbstractControlFlowRegion, sync_states, synced_edges=None
) -> list[Any]:
    """Unsynchronized GPU blocks reaching ``block`` inside ``region``, climbing through enclosing regions up to
    ``stop_region``."""
    pending: list[Any] = []
    cur_reg, cur_blk = region, block
    while True:
        pending.extend(unsynced_gpu_predecessors(cur_reg, cur_blk, sync_states, synced_edges))
        if cur_reg is stop_region or cur_reg.parent_graph is None:
            break
        # What the last iteration queued after ``block`` may still run
        if isinstance(cur_reg, LoopRegion) and leaves_gpu_work(cur_reg, sync_states, synced_edges):
            pending.append(cur_reg)
        cur_blk = cur_reg
        cur_reg = cur_reg.parent_graph
    return pending


def collect_gpu_written_arrays(sdfg: SDFG) -> OrderedSet:
    """Array names that a state queuing GPU work writes, at any depth of the control flow of ``sdfg``."""
    out: OrderedSet[str] = OrderedSet()
    for state in sdfg.states():
        if classify_state_top_level(state) in (NodeKind.GPU, NodeKind.MIXED):
            out |= with_referenced(sdfg, state.read_and_write_sets()[1])
    # A read through a reference to one of these reads it, too
    return out | [name for name in reference_targets(sdfg) if out & with_referenced(sdfg, [name])]


def make_state_end_sync_state(parent_region, label_hint: str) -> SDFGState:
    """A state of ``parent_region`` that synchronizes stream 0."""
    sync_state = parent_region.add_state(f"__gpu_sync_after_{label_hint}")
    add_stream_sync(sync_state, {0: sync_state.add_access(GPU_STREAM_ARRAY)})
    return sync_state


def splice_sync_state_on_edge(parent_region, edge):
    """Puts a sync state on ``edge``; its condition and assignments move after the sync."""
    src, dst, data = edge.src, edge.dst, edge.data
    sync_state = make_state_end_sync_state(parent_region, label_hint=src.label)
    parent_region.remove_edge(edge)
    parent_region.add_edge(src, sync_state, dace.InterstateEdge())
    parent_region.add_edge(sync_state, dst, data)
    return sync_state


def append_program_end_sync_state(parent_region, gpu_state):
    """A sync state after the sink block ``gpu_state``, so the program returns after its GPU work."""
    sync_state = make_state_end_sync_state(parent_region, label_hint=gpu_state.label)
    parent_region.add_edge(gpu_state, sync_state, dace.InterstateEdge())
    return sync_state


def sink_writes_host_visible_output(state) -> bool:
    """Whether ``state`` writes a non-transient host array: its exit sync ignores ``synchronize_on_exit``."""
    for node in state.data_nodes():
        if not is_written(state, node):
            continue
        for name in with_referenced(state.sdfg, [node.data]):
            desc = state.sdfg.arrays[name]
            if not desc.transient and desc.storage not in GPU_RESIDENT_STORAGES:
                return True
    return False


def host_value_of_launch(edge, state: SDFGState) -> str | None:
    """The host data on ``edge`` if a GPU kernel, a library call, or a nested SDFG that may launch one takes it from an
    earlier state, or if the range of a map outside kernels reads it. The host reads it at the launch or call (a coefficient of a BLAS call), so the order of the GPU stream
    does not cover that read. A copy reads its source on the stream. What the state of the launch writes itself, the
    generator waits for."""
    if edge.data.is_empty() or both_within_gpu_kernel(state, edge.src, edge.dst):
        return None
    launches = isinstance(edge.dst, nodes.EntryNode) and edge.dst.schedule in dtypes.GPU_KERNEL_SCHEDULES
    calls = isinstance(edge.dst, nodes.LibraryNode) and not isinstance(edge.dst, CopyLibraryNode)
    ranges = isinstance(edge.dst, nodes.EntryNode) and not edge.dst_conn.startswith("IN_")
    if not launches and not calls and not ranges and not isinstance(edge.dst, nodes.NestedSDFG):
        return None
    if isinstance(edge.src, nodes.AccessNode) and state.in_degree(edge.src) > 0:
        return None
    desc = state.sdfg.arrays[edge.data.data]
    if desc.dtype == dtypes.gpuStream_t or desc.storage in GPU_RESIDENT_STORAGES:
        return None
    # The kernel itself reads a pinned array, on the stream, but takes a pinned scalar by value. The host reads a range
    if not ranges and desc.storage == dtypes.StorageType.CPU_Pinned and not isinstance(desc, data.Scalar):
        return None
    return edge.data.data


def launches_read_gpu_written(block, gpu_written: OrderedSet) -> bool:
    """Whether launching the kernels of ``block`` reads host data that GPU work writes."""
    return any(
        host_value_of_launch(edge, state) in gpu_written for state in block_states(block) for edge in state.edges()
    )


def pin_to_stream_zero(stream_users: list[nodes.Node]) -> dict[nodes.Node, int]:
    """Assign stream 0 to every node without a persisted stream, and report every node on stream 0."""
    for node in stream_users:
        if node.gpu_stream_id is None:
            node.gpu_stream_id = 0
    return dict.fromkeys(stream_users, 0)


def block_states(block) -> list[SDFGState]:
    """The states of a root block: itself, or every state of a control-flow region, without nested SDFGs. A break,
    continue or return has none."""
    if isinstance(block, SDFGState):
        return [block]
    return list(block.states()) if isinstance(block, AbstractControlFlowRegion) else []


def nested_sdfgs_in(block) -> list[SDFG]:
    """Every SDFG nested in a root block, at any depth."""
    return [
        nested
        for state in block_states(block)
        for node in state.nodes()
        if isinstance(node, nodes.NestedSDFG)
        for nested in node.sdfg.all_sdfgs_recursive()
    ]


def host_queued_access_nodes(sdfg: SDFG) -> list[nodes.AccessNode]:
    """Access nodes the host queues stream work for: a ``GPU_Global`` array it allocates from the pool, or zeroes at
    its allocation (not every GPU access node)."""
    return [
        node
        for nsdfg in sdfg.all_sdfgs_recursive()
        for state in nsdfg.states()
        for node in state.data_nodes()
        if node.desc(nsdfg).storage == dtypes.StorageType.GPU_Global
        and (node.setzero or (isinstance(node.desc(nsdfg), data.Array) and node.desc(nsdfg).storage.pool))
    ]


@properties.make_properties
class AutoGPUStreamScheduler(GPUStreamSchedulingStrategy):
    """Stream 0 everywhere, with sync states where the host waits for GPU work.

    A ``MIXED`` state (host and GPU work in one state, a nested SDFG mixing them included) is synchronized by the
    per-state rule (:func:`per_state_stream_scheduler`): it ends with a wait on the GPU work it issued, and a host
    read of a GPU-to-host copy waits right after the copy. Every other block, control-flow regions holding both host
    and GPU states included, keeps the rule of waiting only before a host read or write hazard; a loop whose next
    iteration's host work reads or overwrites what its kernels touch also waits at the end of its body."""

    def __init__(self):
        self._state_kinds: dict[SDFGState, NodeKind] = {}
        self._gpu_written: OrderedSet[str] = OrderedSet()
        # The ``MIXED`` states, synchronized by ``_inside_mixed``
        self._mixed_blocks: list[Any] = []
        self._inside_mixed = per_state_stream_scheduler()

    def depends_on(self) -> set[type[ppl.Pass] | ppl.Pass]:
        return super().depends_on() | {SplitStateByGPUClass}

    def assign_streams(self, sdfg: SDFG) -> dict[nodes.Node, int]:
        """Classifies the root blocks and puts every GPU stream consumer on stream 0; returns the assignment."""
        self._state_kinds = {}
        self._gpu_written = OrderedSet()
        self._mixed_blocks = []
        # Already wired, e.g., before ``sdfg.compile()``: keep the streams and syncs
        if is_stream_wiring_applied(sdfg):
            return persisted_stream_assignments(sdfg)

        # Only root blocks are classified; nested SDFGs fold into their state, so syncs stay at the root.
        self._state_kinds = {block: classify_root_block(block) for block in sdfg.nodes()}
        self._gpu_written = collect_gpu_written_arrays(sdfg)
        # A ``MIXED`` state (a node mixing host and GPU work, or a state SplitStateByGPUClass refused) waits after
        # itself: every node of its GPU components gets stream 0, which its waits name. First, so that the pinning
        # below does not mark its components assigned before their nested SDFGs are
        self._mixed_blocks = [state for state in sdfg.states() if classify_state_top_level(state) == NodeKind.MIXED]
        assignments: dict[nodes.Node, int] = {}
        mixed_states = [s for block in self._mixed_blocks for s in block_states(block)]
        self._inside_mixed.assign_in_states(sdfg, mixed_states, assignments)
        # Pooled transients allocate and free on stream 0, and zeroed ones are zeroed there
        consumers = [node for node, _, _ in find_inner_gpu_consumers(sdfg)]
        assignments.update(pin_to_stream_zero(consumers + host_queued_access_nodes(sdfg)))
        return assignments

    def insert_syncs(self, sdfg: SDFG, assignments: dict[nodes.Node, int]):
        """Sync states on the edges where the host reads or overwrites GPU data, at loop ends when the next
        iteration's host work has a hazard, and after GPU sinks; waits inside each ``MIXED`` state."""
        if not self._state_kinds:  # already wired
            return

        if self._mixed_blocks:
            state_end, per_node = self._inside_mixed.classify_sync_points(sdfg, assignments, self._mixed_blocks)
            insert_state_end_syncs(state_end, assignments)
            insert_per_node_syncs(per_node, assignments)
            insert_host_map_syncs(
                state
                for block in self._mixed_blocks
                for state in [*block_states(block), *(s for n in nested_sdfgs_in(block) for s in n.states())]
            )

        # A nested SDFG holding ``gpu_streams`` launches and reads back on its own edges, like the root; one inside a
        # ``MIXED`` state already waits after each of its states
        inside_mixed = OrderedSet(nested for block in self._mixed_blocks for nested in nested_sdfgs_in(block))
        sync_states = OrderedSet()
        for level in sdfg.all_sdfgs_recursive():
            if level is sdfg or (GPU_STREAM_ARRAY in level.arrays and level not in inside_mixed):
                sync_states |= self.splice_host_reads(level, sdfg)
                sync_states |= self.end_iterations(level, sdfg, sync_states)
        self.append_exit_syncs(sdfg, sync_states)

    def splice_host_reads(self, level: SDFG, root: SDFG) -> OrderedSet:
        """Splice a sync state into every edge of ``level`` that follows GPU work the host waits on.

        The host waits for stream 0 before it (a) reads data GPU work wrote, in a host block, a kernel launch or an
        interstate condition or assignment, or (b) overwrites data queued GPU work still reads or writes. GPU work
        after GPU work needs no sync: stream 0 runs it in order. So an edge ``src -> dst`` gets a sync state when
        ``src`` leaves GPU work running and ``dst`` (or the edge) does (a) or (b), or when ``src`` leaves none,
        unsynchronized GPU work precedes it, and ``dst`` (or the edge) does (a) or (b).
        """
        gpu_written = self._gpu_written if level is root else collect_gpu_written_arrays(level)
        edges_to_splice: list[tuple[AbstractControlFlowRegion, Any]] = []
        synced_edges: set[Any] = set()
        # Process inner regions before enclosing regions so ``leaves_gpu_work`` on an enclosing edge sees edges
        # already queued for splicing inside the child region.
        regions = [r for r in level.all_control_flow_regions(recursive=True) if r.sdfg is level]
        for region in reversed(regions):
            if isinstance(region, ConditionalBlock):
                continue
            starts = (
                [region.start_block]
                if region.start_block is not None and region.start_block in region.nodes()
                else None
            )
            ordered_nodes = list(dfs_topological_sort(region, sources=starts))
            ordered_edges = [e for n in ordered_nodes for e in region.out_edges(n)]
            seen_edges = set(ordered_edges)
            ordered_edges.extend(e for e in region.edges() if e not in seen_edges)
            for edge in ordered_edges:
                src, dst = edge.src, edge.dst
                host_read = iedge_reads_gpu_array(edge.data, level, gpu_written) or meta_reads_gpu_written(
                    dst, level, gpu_written
                )
                dst_host_reads, dst_host_writes = block_host_reads_and_writes(dst, level)
                dst_reads_gpu = bool(dst_host_reads & gpu_written) or launches_read_gpu_written(dst, gpu_written)
                if not leaves_gpu_work(src, frozenset(), synced_edges):
                    if isinstance(src, SDFGState) and classify_state_top_level(src) == NodeKind.MIXED:
                        continue
                    # GPU work queued before a host/neutral block is still in flight: wait before the first host access
                    pending = unsynced_gpu_predecessors(region, src, set(), synced_edges)
                    if pending and (host_read or dst_reads_gpu or bool(dst_host_writes & arrays_accessed(pending))):
                        edges_to_splice.append((region, edge))
                        synced_edges.add(edge)
                    continue
                # GPU -> successor: only if host code reads GPU output or overwrites data queued GPU work touches
                if not (
                    host_read
                    or dst_reads_gpu
                    or bool(
                        dst_host_writes
                        & arrays_accessed([src, *unsynced_gpu_predecessors(region, src, set(), synced_edges)])
                    )
                ):
                    continue
                edges_to_splice.append((region, edge))
                synced_edges.add(edge)

        return OrderedSet(splice_sync_state_on_edge(region, edge) for region, edge in edges_to_splice)

    def end_iterations(self, level: SDFG, root: SDFG, sync_states: OrderedSet) -> OrderedSet:
        """A sync state at each loop exit-to-next-iteration point (body sinks and ``ContinueBlock``s) of ``level``
        that leaves GPU work running, where the next iteration's host work, kernel launches or loop
        header/condition read or overwrite what the kernels touch: no edge of the body leads there."""
        gpu_written = self._gpu_written if level is root else collect_gpu_written_arrays(level)
        added: OrderedSet = OrderedSet()
        loops = [
            r for r in level.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion) and r.sdfg is level
        ]
        # A host map around a nested level runs it again and again too, and its end frees its host scratch
        node = level.parent_nsdfg_node
        frees = node is not None and bool(host_scratch_of_kernels(level))
        if frees or (node is not None and level.parent.entry_node(node) is not None):
            loops.insert(0, level)
        for loop in reversed(loops):
            if not leaves_gpu_work(loop, sync_states | added):
                continue
            gpu_accessed: OrderedSet[str] = OrderedSet()
            for state in loop.states():
                if classify_state_top_level(state) == NodeKind.GPU:
                    read_set, write_set = state.read_and_write_sets()
                    gpu_accessed |= with_referenced(level, read_set)
                    gpu_accessed |= with_referenced(level, write_set)
            host_reads, host_writes = block_host_reads_and_writes(loop, level)
            if not (
                (host_reads & gpu_written)
                or launches_read_gpu_written(loop, gpu_written)
                or (host_writes & gpu_accessed)
                or (loop is level and frees)
            ):
                continue
            for sink in [block for block in loop.nodes() if loop.out_degree(block) == 0]:
                if sink in sync_states or sink in added or isinstance(sink, (BreakBlock, ContinueBlock, ReturnBlock)):
                    continue
                if leaves_gpu_work(sink, sync_states | added) or unsynced_gpu_predecessors(
                    loop, sink, sync_states | added
                ):
                    added.add(append_program_end_sync_state(loop, sink))
            for parent_reg, cont in loop_exit_blocks(loop, ContinueBlock):
                if not pending_gpu_up_to(parent_reg, cont, loop, sync_states | added):
                    continue
                in_edges = list(parent_reg.in_edges(cont))
                if in_edges:
                    for edge in in_edges:
                        if edge.src not in sync_states and edge.src not in added:
                            added.add(splice_sync_state_on_edge(parent_reg, edge))
                else:
                    added.add(_prepend_sync_state(parent_reg, cont))
        return added

    def block_kind(self, block) -> NodeKind:
        """A root block's cached class, else the class of a block below the root, computed the same way."""
        kind = self._state_kinds.get(block)
        return kind if kind is not None else classify_root_block(block)

    def append_exit_syncs(self, sdfg: dace.SDFG, sync_states):
        """Sync after each sink block that GPU work, its own or queued before it, leaves unfinished.

        At the end of the program the host returns to the caller. It must wait first if that GPU work wrote a
        non-transient host array (the caller reads it), or if ``compiler.cuda.synchronize_on_exit`` asks for
        synchronous SDFG calls.
        """
        sync_on_exit = Config.get_bool("compiler", "cuda", "synchronize_on_exit")
        for block in list(sdfg.nodes()):
            if sdfg.out_degree(block) > 0:
                continue
            own = [block] if leaves_gpu_work(block, sync_states) else []
            pending = own + unsynced_gpu_predecessors(sdfg, block, sync_states)
            if not pending:
                continue
            host_visible = any(
                sink_writes_host_visible_output(state)
                for b in pending
                for state in block_states(b)
                if classify_state_top_level(state) == NodeKind.GPU
            )
            if host_visible or sync_on_exit:
                if isinstance(block, ReturnBlock):
                    in_edges = list(sdfg.in_edges(block))
                    if in_edges:
                        for edge in in_edges:
                            splice_sync_state_on_edge(sdfg, edge)
                    else:
                        _prepend_sync_state(sdfg, block)
                else:
                    append_program_end_sync_state(sdfg, block)

        # Early ReturnBlocks inside nested control-flow regions bypass root sinks and return directly to the caller
        for region in sdfg.all_control_flow_regions(recursive=True):
            if region is sdfg or region.sdfg is not sdfg or isinstance(region, ConditionalBlock):
                continue
            for block in list(region.nodes()):
                if not isinstance(block, ReturnBlock):
                    continue
                pending = pending_gpu_up_to(region, block, sdfg, sync_states)
                if not pending:
                    continue
                host_visible = any(
                    sink_writes_host_visible_output(state)
                    for b in pending
                    for state in block_states(b)
                    if classify_state_top_level(state) == NodeKind.GPU
                )
                if host_visible or sync_on_exit:
                    in_edges = list(region.in_edges(block))
                    if in_edges:
                        for edge in in_edges:
                            splice_sync_state_on_edge(region, edge)
                    else:
                        _prepend_sync_state(region, block)


def host_map_needs_end_sync(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether the next iteration of the host map ``entry`` may access host memory that GPU work of this one still
    uses: its host work writes what that GPU work reads or writes, or reads what it writes."""
    reads: dict[NodeKind, OrderedSet] = {NodeKind.CPU: OrderedSet(), NodeKind.GPU: OrderedSet()}
    writes: dict[NodeKind, OrderedSet] = {NodeKind.CPU: OrderedSet(), NodeKind.GPU: OrderedSet()}
    for node in state.scope_children()[entry]:
        if isinstance(node, (nodes.AccessNode, nodes.ExitNode)):
            continue
        kind = classify_node(node, state.sdfg, state)
        exit_node = state.exit_node(node) if isinstance(node, nodes.EntryNode) else node
        for side in (NodeKind.CPU, NodeKind.GPU):
            if not kind & side:
                continue
            for accesses, edges in ((reads, state.in_edges(node)), (writes, state.out_edges(exit_node))):
                accesses[side] |= with_referenced(
                    state.sdfg,
                    [
                        edge.data.data
                        for edge in edges
                        if not edge.data.is_empty()
                        and state.sdfg.arrays[edge.data.data].storage not in GPU_RESIDENT_STORAGES
                        and state.sdfg.arrays[edge.data.data].dtype != dtypes.gpuStream_t
                    ],
                )
    return bool(
        writes[NodeKind.CPU] & (reads[NodeKind.GPU] | writes[NodeKind.GPU])
        or reads[NodeKind.CPU] & writes[NodeKind.GPU]
    )


def insert_host_map_syncs(states):
    """A :class:`Sync` at the end of the body of every host map in ``states`` that needs one
    (:func:`host_map_needs_end_sync`): no wait after the map covers its next iteration."""
    for state in states:
        for entry in [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]:
            if in_scope_of(state, entry, dtypes.GPU_SCHEDULES) or not host_map_needs_end_sync(state, entry):
                continue
            exit_node = state.exit_node(entry)
            last = list(OrderedSet(state.predecessors(exit_node)))
            stream = state.add_access(GPU_STREAM_ARRAY)
            state.add_nedge(entry, stream, Memlet())
            sync = add_stream_sync(state, {0: stream})
            for node in last:
                state.add_nedge(node, sync, Memlet())
            state.add_nedge(sync, exit_node, Memlet())


def per_state_stream_scheduler() -> PerComponentGPUStreamScheduler:
    """Every state waits for the GPU work it issued, all on stream 0: the per-component rule on one stream."""
    return PerComponentGPUStreamScheduler(max_concurrent_streams=-1)


def add_stream_sync(state: SDFGState, sources: dict[int, nodes.AccessNode]) -> Sync:
    """A :class:`Sync` in ``state`` that waits for each ``gpu_streams[stream]`` of ``sources``, read from its access
    node, on the connector ``__stream_<stream>``."""
    sync = Sync("gpu_stream_synchronization", scope=SyncScope.STREAM)
    state.add_node(sync)
    for stream, source in sources.items():
        conn = f"{SYNC_STREAM_CONNECTOR}_{stream}"
        sync.add_in_connector(conn, GPU_STREAM)
        state.add_edge(source, None, sync, conn, Memlet(f"{GPU_STREAM_ARRAY}[{stream}]"))
    return sync


def insert_state_end_syncs(sync_state: dict[SDFGState, OrderedSet], assignments: dict[Node, int]):
    """One :class:`Sync` per state on every stream the state waits on, after the other sinks of the state.

    The streams run asynchronously to the host and the next state may read their results, so the state ends by
    waiting for each stream it used. Edges from every other sink order the :class:`Sync` last in the state.
    """
    for state, streams in sync_state.items():
        # Each stream's chain ends in a ``gpu_streams`` access node the sync continues
        stream_sinks: dict[int, nodes.AccessNode] = {}
        for node in state.nodes():
            if not isinstance(node, nodes.AccessNode) or node.data != GPU_STREAM_ARRAY or state.out_degree(node) != 0:
                continue
            sid = stream_for_access_node(state, node, assignments)
            if sid is None:
                raise NotImplementedError(
                    f"Cannot synchronize the end of state {state.label}: the GPU stream access node {node} is not "
                    "written by a node with an assigned stream"
                )
            if sid not in stream_sinks:
                stream_sinks[sid] = node

        # Only top-level sinks: a sink inside a map scope (a register written in a kernel and never read) would pull
        # the host sync into the kernel.
        scope_dict = state.scope_dict()
        existing_sinks = [
            sink
            for sink in state.sink_nodes()
            if scope_dict[sink] is None
            and not (isinstance(sink, nodes.AccessNode) and sink.desc(state).dtype == dtypes.gpuStream_t)
        ]
        sync = add_stream_sync(
            state,
            {stream: stream_sinks.get(stream) or state.add_access(GPU_STREAM_ARRAY) for stream in sorted(streams)},
        )
        for sink in existing_sinks:
            state.add_nedge(sink, sync, Memlet())


def insert_per_node_syncs(sync_node: dict[Node, SDFGState], assignments: dict[Node, int]):
    """A sync of the stream of each ``node`` between it and its successors.

    ``node`` receives a GPU-to-host copy that a host node of the same state reads, so the wait cannot be deferred to
    the end of the state: the :class:`Sync` goes right after ``node``.
    """
    for node, state in sync_node.items():
        stream = assignments.get(node)
        if stream is None:
            raise NotImplementedError("Using the default 'nullptr' gpu stream is not supported yet.")
        source = state.add_access(GPU_STREAM_ARRAY)
        if (scope := state.entry_node(node)) is not None:
            state.add_nedge(scope, source, Memlet())
        sync = add_stream_sync(state, {stream: source})
        for succ in list(state.successors(node)):
            state.add_nedge(sync, succ, Memlet())
        state.add_nedge(node, sync, Memlet())


def stream_for_access_node(state: SDFGState, access: nodes.AccessNode, assignments: dict[Node, int]) -> int | None:
    """The stream of the node (or the kernel of the map exit) writing ``access``; ``None`` if no writer has one."""
    for e in state.in_edges(access):
        src = e.src
        if src in assignments:
            return assignments[src]
        if isinstance(src, nodes.MapExit):
            entry = state.entry_node(src)
            if entry in assignments:
                return assignments[entry]
    return None
