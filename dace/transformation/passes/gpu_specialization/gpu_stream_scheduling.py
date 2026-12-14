# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""GPU stream scheduling strategies, which set ``Node.gpu_stream_id`` on the root SDFG, and the wiring primitives
that :class:`GPUStreamWiring` applies afterwards.

A strategy's ``assign_streams`` picks the stream of every node that issues GPU work (the per-component strategy stamps
every node of a GPU component, access nodes included); ``gpu_stream_id is None`` means the node is on no stream. ``insert_syncs`` then adds the host waits where the host reads GPU results or
overwrites data queued GPU work may still use. :class:`PerComponentGPUStreamScheduler` gives each weakly connected
component its own stream; :class:`AutoGPUStreamScheduler` puts everything on stream 0 and syncs between states.
``compiler.cuda.gpu_stream_scheduler`` selects one; :func:`configured_stream_scheduler` builds it.
"""

import copy
from collections import defaultdict
from typing import Any

from ordered_set import OrderedSet

import dace
from dace import SDFG, SDFGState, data, dtypes, properties
from dace.config import Config
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.libraries.standard.nodes.sync import GPU_STREAM, Sync, SyncScope
from dace.libraries.standard.nodes.sync import STREAM_CONNECTOR as SYNC_STREAM_CONNECTOR
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.graph import NodeT
from dace.sdfg.nodes import AccessNode, Node
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import AbstractControlFlowRegion, BreakBlock, ContinueBlock, LoopRegion, ReturnBlock
from dace.sdfg.utils import dfs_topological_sort
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import (
    GPU_STREAM_ARRAY,
    STREAM_CONNECTOR,
    NodeKind,
    classify_state_top_level,
    enclosing_map_chain,
    find_inner_gpu_consumers,
    fold_kinds,
    has_stream_connector,
    in_scope_of,
    innermost_enclosing_map,
    is_already_lowered_gpu_runtime_call,
    is_gpu_copy_or_fill_libnode,
    is_gpu_relevant_node,
    is_gpu_stream_consumer,
    is_inside_gpu_device_kernel,
    is_stream_wiring_applied,
    persisted_stream_assignments,
    weakly_connected_node_sets,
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
@transformation.explicit_cf_compatible
class PerComponentGPUStreamScheduler(GPUStreamSchedulingStrategy):
    """One stream per weakly connected component of a root state (wrapping at
    ``compiler.cuda.max_concurrent_streams``); nested SDFGs inherit it. Syncs follow :func:`edge_needs_state_end_sync`."""

    def __init__(self, max_concurrent_streams: int | None = None):
        # ``None`` reads ``compiler.cuda.max_concurrent_streams``; -1 puts every component on stream 0
        self._configured_max_streams = max_concurrent_streams
        self._max_concurrent_streams = 0

    def assign_streams(self, sdfg: SDFG) -> dict[nodes.Node, int]:
        """Sets ``gpu_stream_id`` on every node of each component that needs a stream; returns the assignment."""
        assignments: dict[nodes.Node, int] = dict()
        self.assign_in_states(sdfg, sdfg.states(), assignments)
        return assignments

    def assign_in_states(self, sdfg: SDFG, states, assignments: dict[nodes.Node, int]) -> None:
        """Assign the components of ``states``, root states of ``sdfg``, into ``assignments``."""
        configured = self._configured_max_streams
        if configured is None:
            configured = int(Config.get("compiler", "cuda", "max_concurrent_streams"))
        self._max_concurrent_streams = configured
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
        if self._max_concurrent_streams == 0:
            return gpu_stream + 1
        if self._max_concurrent_streams == -1:
            # Every stream is the default (null) stream
            return 0
        return (gpu_stream + 1) % self._max_concurrent_streams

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
        insert_state_end_syncs(sdfg, state_end, assignments)
        insert_per_node_syncs(sdfg, per_node, assignments)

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


def block_writes_gpu_accessed(block, gpu_accessed: OrderedSet) -> bool:
    """Whether ``block`` writes an array GPU work touches: the stream may still be reading or writing it."""
    write_set = block.read_and_write_sets()[1]
    return bool(set(write_set) & gpu_accessed)


def queued_gpu_accessed(region, gpu_block) -> OrderedSet:
    """Arrays the GPU work queued up to ``gpu_block`` reads or writes: ``gpu_block`` and the GPU blocks
    reaching it (conservatively, as if no sync separated them)."""
    return arrays_accessed([gpu_block, *unsynced_gpu_predecessors(region, gpu_block, set())])


def arrays_accessed(blocks) -> OrderedSet:
    """Arrays that ``blocks`` read or write."""
    out: OrderedSet[str] = OrderedSet()
    for block in blocks:
        read_set, write_set = block.read_and_write_sets()
        out |= read_set
        out |= write_set
    return out


def unsynced_gpu_predecessors(region, block, sync_states) -> list[Any]:
    """GPU blocks that reach ``block`` in ``region`` without passing a sync state."""
    seen, pending, found = {block}, [block], []
    while pending:
        for edge in region.in_edges(pending.pop()):
            src = edge.src
            if src in seen or src in sync_states:
                continue
            seen.add(src)
            pending.append(src)
            if classify_root_block(src) == NodeKind.GPU:
                found.append(src)
    return found


def collect_gpu_written_arrays(sdfg: SDFG) -> OrderedSet:
    """The arrays that the GPU blocks of the root of ``sdfg`` write."""
    out: OrderedSet[str] = OrderedSet()
    for block in sdfg.nodes():
        if classify_root_block(block) != NodeKind.GPU:
            continue
        _, ws = block.read_and_write_sets()
        out |= ws
    return out


def make_state_end_sync_state(parent_region, gpu_streams_name: str, label_hint: str) -> SDFGState:
    """A state of ``parent_region`` that synchronizes stream 0."""
    sync_state = parent_region.add_state(f"__gpu_sync_after_{label_hint}")
    add_stream_sync(sync_state, {0: sync_state.add_access(gpu_streams_name)})
    return sync_state


def splice_sync_state_on_edge(parent_region, edge, sdfg: SDFG, gpu_streams_name: str):
    """Puts a sync state on ``edge``; its condition and assignments move after the sync."""
    src, dst, data = edge.src, edge.dst, edge.data
    sync_state = make_state_end_sync_state(parent_region, gpu_streams_name, label_hint=src.label)
    parent_region.remove_edge(edge)
    parent_region.add_edge(src, sync_state, dace.InterstateEdge())
    parent_region.add_edge(sync_state, dst, data)
    return sync_state


def append_program_end_sync_state(parent_region, gpu_state, gpu_streams_name: str):
    """A sync state after the sink block ``gpu_state``, so the program returns after its GPU work."""
    sync_state = make_state_end_sync_state(parent_region, gpu_streams_name, label_hint=gpu_state.label)
    parent_region.add_edge(gpu_state, sync_state, dace.InterstateEdge())
    return sync_state


def sink_writes_host_visible_output(state) -> bool:
    """Whether ``state`` writes a non-transient host array: its exit sync ignores ``synchronize_on_exit``."""
    for node in state.data_nodes():
        if state.in_degree(node) == 0:
            continue
        desc = node.desc(state.parent)
        if not desc.transient and desc.storage not in GPU_RESIDENT_STORAGES:
            return True
    return False


def pin_to_stream_zero(stream_users: list[nodes.Node]) -> dict[nodes.Node, int]:
    """Assign stream 0 to every node without a persisted stream, and report every node on stream 0."""
    for node in stream_users:
        if node.gpu_stream_id is None:
            node.gpu_stream_id = 0
    return dict.fromkeys(stream_users, 0)


def block_states(block) -> list[SDFGState]:
    """The states of a root block: itself, or every state of a control-flow region, without nested SDFGs."""
    return [block] if isinstance(block, SDFGState) else list(block.states())


def nested_sdfgs_in(block) -> list[SDFG]:
    """Every SDFG nested in a root block, at any depth."""
    return [
        nested
        for state in block_states(block)
        for node in state.nodes()
        if isinstance(node, nodes.NestedSDFG)
        for nested in node.sdfg.all_sdfgs_recursive()
    ]


def pooled_gpu_access_nodes(sdfg: SDFG) -> list[nodes.AccessNode]:
    """Access nodes of pool-allocated ``GPU_Global`` arrays (only these, not every GPU access node)."""
    return [
        node
        for nsdfg in sdfg.all_sdfgs_recursive()
        for state in nsdfg.states()
        for node in state.data_nodes()
        if isinstance(node.desc(nsdfg), data.Array)
        and node.desc(nsdfg).storage == dtypes.StorageType.GPU_Global
        and node.desc(nsdfg).pool
    ]


@properties.make_properties
@transformation.explicit_cf_compatible
class AutoGPUStreamScheduler(GPUStreamSchedulingStrategy):
    """Stream 0 everywhere, with sync states where the host waits for GPU work.

    A ``MIXED`` root block (host and GPU work in one state, or a control-flow region holding both) is synchronized
    inside itself by the per-state rule (:func:`per_state_stream_scheduler`): each of its states ends with a wait on
    the GPU work it issued, and a host read of a GPU-to-host copy waits right after the copy. Nothing GPU is pending when such a
    block ends, so every other block keeps the rule of waiting only before a host read."""

    def __init__(self):
        self._state_kinds: dict[SDFGState, NodeKind] = {}
        self._gpu_written: OrderedSet[str] = OrderedSet()
        # The ``MIXED`` root blocks, synchronized inside by ``_inside_mixed``
        self._mixed_blocks: list[Any] = []
        self._inside_mixed = per_state_stream_scheduler()

    def should_synchronize_on_exit(self) -> bool:
        """``compiler.cuda.synchronize_on_exit``: whether every GPU sink block waits before the program returns."""
        return bool(Config.get("compiler", "cuda", "synchronize_on_exit"))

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
        # A ``MIXED`` block (a node mixing host and GPU work, or a state SplitStateByGPUClass refused) is synchronized
        # inside: every node of its GPU components gets stream 0, which its waits name. First, so that the pinning
        # below does not mark its components assigned before their nested SDFGs are
        self._mixed_blocks = [block for block, kind in self._state_kinds.items() if kind == NodeKind.MIXED]
        assignments: dict[nodes.Node, int] = {}
        mixed_states = [s for block in self._mixed_blocks for s in block_states(block)]
        self._inside_mixed.assign_in_states(sdfg, mixed_states, assignments)
        # Pooled transients allocate and free on stream 0
        consumers = [node for node, _, _ in find_inner_gpu_consumers(sdfg)]
        assignments.update(pin_to_stream_zero(consumers + pooled_gpu_access_nodes(sdfg)))
        return assignments

    def insert_syncs(self, sdfg: SDFG, assignments: dict[nodes.Node, int]):
        """Sync states on the edges where the host reads or overwrites GPU data, and after GPU sinks; waits inside
        each ``MIXED`` block."""
        if not self._state_kinds:  # already wired
            return

        stream_array_name = GPU_STREAM_ARRAY
        if self._mixed_blocks:
            state_end, per_node = self._inside_mixed.classify_sync_points(sdfg, assignments, self._mixed_blocks)
            insert_state_end_syncs(sdfg, state_end, assignments)
            insert_per_node_syncs(sdfg, per_node, assignments)

        # A nested SDFG holding ``gpu_streams`` launches and reads back on its own edges, like the root; one inside a
        # ``MIXED`` block already waits after each of its states
        inside_mixed = OrderedSet(nested for block in self._mixed_blocks for nested in nested_sdfgs_in(block))
        sync_states = OrderedSet()
        for level in sdfg.all_sdfgs_recursive():
            if level is sdfg or (stream_array_name in level.arrays and level not in inside_mixed):
                sync_states |= self.splice_host_reads(level, sdfg, stream_array_name)
        self.append_exit_syncs(sdfg, sync_states, stream_array_name)

    def splice_host_reads(self, level: SDFG, root: SDFG, stream_array_name: str) -> OrderedSet:
        """Splice a sync state into every edge of ``level`` that follows GPU work the host waits on.

        The host waits for stream 0 before it (a) reads data GPU work wrote, in a block or in an interstate
        condition or assignment, or (b) overwrites data queued GPU work still reads or writes. GPU work after GPU work
        needs no sync: stream 0 runs it in order. So an edge ``src -> dst`` gets a sync state when ``src`` is GPU and
        ``dst`` (or the edge) does (a) or (b), or when ``src`` is host work, unsynchronized GPU work precedes it, and
        the edge or ``dst``'s condition reads GPU results.
        """
        gpu_written = self._gpu_written if level is root else collect_gpu_written_arrays(level)
        edges_to_splice: list[tuple[AbstractControlFlowRegion, Any]] = []
        sync_states: OrderedSet[SDFGState] = OrderedSet()
        for region in level.all_control_flow_regions(recursive=True):
            if region.sdfg is not level:
                continue  # a deeper SDFG is a level of its own, or device code
            for edge in list(region.edges()):
                src, dst = edge.src, edge.dst
                host_read = iedge_reads_gpu_array(edge.data, level, gpu_written) or meta_reads_gpu_written(
                    dst, level, gpu_written
                )
                if self.block_kind(src) != NodeKind.GPU:
                    # GPU work queued before a host block is still in flight: wait before the first host access
                    pending = unsynced_gpu_predecessors(region, src, set())
                    if pending and (
                        host_read
                        or (
                            self.block_kind(dst) != NodeKind.GPU
                            and (
                                block_reads_gpu_written(dst, gpu_written)
                                or block_writes_gpu_accessed(dst, arrays_accessed(pending))
                            )
                        )
                    ):
                        edges_to_splice.append((region, edge))
                    continue
                # GPU -> host: only if the host reads GPU output or overwrites data queued GPU work touches
                dst_kind = self.block_kind(dst)
                if dst_kind == NodeKind.GPU:
                    if not host_read:
                        continue
                elif not (
                    host_read
                    or block_reads_gpu_written(dst, gpu_written)
                    or block_writes_gpu_accessed(dst, queued_gpu_accessed(region, src))
                ):
                    continue
                edges_to_splice.append((region, edge))

        # The host evaluates a GPU loop's condition and update after each iteration's GPU work
        for loop in level.all_control_flow_regions(recursive=True):
            if not (isinstance(loop, LoopRegion) and loop.sdfg is level and self.block_kind(loop) == NodeKind.GPU):
                continue
            if not meta_reads_gpu_written(loop, level, gpu_written):
                continue
            for block in list(loop.nodes()):
                if loop.out_degree(block) > 0 or isinstance(block, (BreakBlock, ReturnBlock)):
                    continue
                if isinstance(block, ContinueBlock):
                    edges_to_splice.extend((loop, edge) for edge in loop.in_edges(block))
                else:
                    sync_states.add(append_program_end_sync_state(loop, block, stream_array_name))

        return sync_states | OrderedSet(
            splice_sync_state_on_edge(region, edge, level, stream_array_name) for region, edge in edges_to_splice
        )

    def block_kind(self, block) -> NodeKind:
        """A root block's cached class, else the class of a block below the root, computed the same way."""
        kind = self._state_kinds.get(block)
        return kind if kind is not None else classify_root_block(block)

    def append_exit_syncs(self, sdfg: dace.SDFG, sync_states, stream_array_name: str):
        """Sync after each sink block that GPU work, its own or queued before it, leaves unfinished.

        At the end of the program the host returns to the caller. It must wait first if that GPU work wrote a
        non-transient host array (the caller reads it), or if ``compiler.cuda.synchronize_on_exit`` asks for
        synchronous SDFG calls.
        """
        for block in list(sdfg.nodes()):
            if sdfg.out_degree(block) > 0:
                continue
            own = [block] if self._state_kinds.get(block) == NodeKind.GPU else []
            pending = own + unsynced_gpu_predecessors(sdfg, block, sync_states)
            if not pending:
                continue
            host_visible = any(sink_writes_host_visible_output(state) for b in pending for state in block_states(b))
            if host_visible or self.should_synchronize_on_exit():
                append_program_end_sync_state(sdfg, block, stream_array_name)


def per_state_stream_scheduler() -> PerComponentGPUStreamScheduler:
    """Every state waits for the GPU work it issued, all on stream 0: the per-component rule on one stream."""
    return PerComponentGPUStreamScheduler(max_concurrent_streams=-1)


#: ``compiler.cuda.gpu_stream_scheduler`` values and the strategies they build.
STREAM_SCHEDULERS = {
    "auto": AutoGPUStreamScheduler,
    "per_state": per_state_stream_scheduler,
    "per_component": PerComponentGPUStreamScheduler,
}


def configured_stream_scheduler() -> GPUStreamSchedulingStrategy:
    """The strategy ``compiler.cuda.gpu_stream_scheduler`` names.

    :raises ValueError: The setting names no strategy."""
    name = str(Config.get("compiler", "cuda", "gpu_stream_scheduler"))
    if name not in STREAM_SCHEDULERS:
        raise ValueError(
            f"compiler.cuda.gpu_stream_scheduler is {name!r}; choose one of {', '.join(sorted(STREAM_SCHEDULERS))}"
        )
    return STREAM_SCHEDULERS[name]()


def allocate_stream_array(sdfg: SDFG, num_streams: int):
    """Adds ``gpu_streams`` to the root and to every nested SDFG with a host-side stream consumer."""
    name = GPU_STREAM_ARRAY
    if name not in sdfg.arrays:
        add_stream_array(sdfg, name, num_streams, transient=True)
    elif sdfg.arrays[name].dtype is not dace.dtypes.gpuStream_t:
        raise NameError(f'Data descriptor name "{name}" is reserved for GPU stream scheduling.')

    for child_sdfg in find_child_sdfgs_requiring_gpu_stream(sdfg):
        if name in child_sdfg.arrays:
            continue
        propagate_stream_array_up(child_sdfg, name, num_streams)


def add_stream_array(target_sdfg: SDFG, stream_name: str, num_streams: int, *, transient: bool):
    """Adds the ``gpuStream_t`` array ``stream_name`` of ``num_streams`` streams to ``target_sdfg``."""
    desc = dace.data.Array(
        dtype=dace.dtypes.gpuStream_t,
        shape=(num_streams,),
        transient=transient,
        storage=dace.dtypes.StorageType.Register,
    )
    target_sdfg.add_datadesc(stream_name, desc)


def propagate_stream_array_up(child_sdfg: SDFG, stream_name: str, num_streams: int):
    """Adds ``stream_name`` to ``child_sdfg`` and its ancestors up to one that has it, connecting each level."""
    add_stream_array(child_sdfg, stream_name, num_streams, transient=False)
    slice_str = f"{stream_name}[0:{num_streams}]"

    cur = child_sdfg
    while stream_name not in cur.parent_sdfg.arrays:
        add_stream_array(cur.parent_sdfg, stream_name, num_streams, transient=False)
        wire_stream_into_parent(cur, stream_name, dace.Memlet(slice_str))
        cur = cur.parent_sdfg
    wire_stream_into_parent(cur, stream_name, dace.Memlet(slice_str))


def find_child_sdfgs_requiring_gpu_stream(sdfg: SDFG) -> OrderedSet:
    """Nested host-side SDFGs that need the stream array."""
    requiring = OrderedSet()
    for child_sdfg in sdfg.all_sdfgs_recursive():
        if child_sdfg is sdfg:
            continue
        if is_inside_gpu_device_kernel(child_sdfg):
            continue
        for state in child_sdfg.states():
            for node in state.nodes():
                if is_gpu_device_exit(node):
                    requiring.add(child_sdfg)
                    break
                if (
                    isinstance(node, AccessNode)
                    and node.desc(state).storage == dtypes.StorageType.GPU_Global
                    and is_devicelevel_gpu(state.sdfg, state, node)
                ):
                    continue
                if is_gpu_relevant_node(node, child_sdfg, state):
                    requiring.add(child_sdfg)
                    break
            if child_sdfg in requiring:
                break
    return requiring


def wire_stream_into_parent(level: SDFG, stream_name: str, memlet: dace.Memlet):
    """Connects ``stream_name`` to ``level``'s NestedSDFG node through every enclosing map scope."""
    nsdfg_node = level.parent_nsdfg_node
    parent_state = level.parent
    nsdfg_node.add_in_connector(stream_name, dtypes.pointer(dtypes.gpuStream_t))
    scopes = parent_state.scope_dict()
    entries = []
    entry = scopes[nsdfg_node]
    while entry is not None:
        entries.append(entry)
        entry = scopes[entry]
    # A scope another nested SDFG already threaded keeps its one incoming stream edge
    src, src_conn = None, None
    for entry in reversed(entries):
        if not any(e.dst_conn == f"IN_{STREAM_CONNECTOR}" for e in parent_state.in_edges(entry)):
            entry.add_in_connector(f"IN_{STREAM_CONNECTOR}")
            entry.add_out_connector(f"OUT_{STREAM_CONNECTOR}")
            parent_state.add_edge(
                src if src is not None else parent_state.add_access(stream_name),
                src_conn,
                entry,
                f"IN_{STREAM_CONNECTOR}",
                copy.deepcopy(memlet),
            )
        src, src_conn = entry, f"OUT_{STREAM_CONNECTOR}"
    parent_state.add_edge(
        src if src is not None else parent_state.add_access(stream_name), src_conn, nsdfg_node, stream_name, memlet
    )


def wire_stream_connectors(sdfg: SDFG, assignments: dict[Node, int]):
    """Connects each consumer to ``gpu_streams[i]``: a chain per stream, through ``Sequential`` scopes."""
    stream_array_name = GPU_STREAM_ARRAY

    for sub_sdfg in sdfg.all_sdfgs_recursive():
        if is_inside_gpu_device_kernel(sub_sdfg):
            continue
        for state in sub_sdfg.states():
            connect_streams_in_state(state, assignments, stream_array_name)


def connect_streams_in_state(state: SDFGState, assignments: dict[Node, int], stream_array_name: str):
    """Chains the host-level stream consumers and assigned library nodes of ``state``, one chain per stream, in
    topological order."""
    topo_index: dict[Node, int] = {
        n: i for i, n in enumerate(dfs_topological_sort(state, sources=state.source_nodes()))
    }

    per_stream: dict[int, list[Node]] = defaultdict(list)
    for node in topo_index:
        stream_id = assignments.get(node)
        if stream_id is None:
            continue  # on no stream: issues no GPU work
        # Inside a kernel: on the kernel's stream already
        if any(innermost_enclosing_map(state, node, kernel) is not None for kernel in dtypes.GPU_KERNEL_SCHEDULES):
            continue
        if is_gpu_stream_consumer(node, state.sdfg, state) or isinstance(node, nodes.LibraryNode):
            per_stream[stream_id].append(node)

    for stream_id, stream_users in per_stream.items():
        stream_users.sort(key=lambda n: topo_index[n])
        build_chain(state, stream_id, stream_users, stream_array_name)


def build_chain(state: SDFGState, stream_id: int, stream_users: list[Node], stream_array_name: str):
    """Connect the consumers of stream ``stream_id``, in topological order, through ``gpu_streams`` access nodes.

    Each consumer reads ``gpu_streams[stream_id]``, and its exit writes a new ``gpu_streams`` access node that the next
    consumer reads. The chain orders the consumers of one stream, so code generation issues them in that order.
    """
    accessed_slot = f"{stream_array_name}[{stream_id}]"
    # The ``gpu_streams`` access node the previous consumer wrote; ``None`` before the first consumer
    prev_access: nodes.AccessNode | None = None

    for node in stream_users:
        entry, exit_ = entry_exit(state, node)
        in_conn = STREAM_CONNECTOR

        if has_stream_connector(entry):
            continue  # already wired, e.g., the stream an expanded library node passed down

        entry.add_in_connector(in_conn, dtypes.gpuStream_t)

        scope_chain = enclosing_map_chain(state, entry, dtypes.ScheduleType.Sequential)
        if scope_chain:
            thread_stream_through_seq_scope(state, scope_chain, entry, in_conn, accessed_slot, stream_array_name)
            continue

        prev_access = link_top_level_consumer(
            state, entry, exit_, in_conn, accessed_slot, stream_array_name, prev_access
        )


def link_top_level_consumer(
    state: SDFGState,
    entry: Node,
    exit_: Node,
    in_conn: str,
    accessed_slot: str,
    stream_array_name: str,
    prev_access: nodes.AccessNode | None,
) -> nodes.AccessNode:
    """Feeds ``entry`` from ``prev_access``; returns the ``gpu_streams`` node its exit writes for the next one."""
    if prev_access is None:
        prev_access = state.add_access(stream_array_name)
    state.add_edge(prev_access, None, entry, in_conn, dace.Memlet(accessed_slot))
    next_access = state.add_access(stream_array_name)
    state.add_nedge(exit_, next_access, Memlet())
    return next_access


def thread_stream_through_seq_scope(
    state: SDFGState,
    scope_chain: list[nodes.MapEntry],
    target: Node,
    target_conn: str,
    accessed_slot: str,
    stream_array_name: str,
):
    """Threads ``gpu_streams[i]`` through the maps of ``scope_chain``, outermost first, into ``target``; a map
    already threaded is reused."""
    in_conn = f"IN_{STREAM_CONNECTOR}"
    out_conn = f"OUT_{STREAM_CONNECTOR}"
    outermost = scope_chain[0]
    outermost.add_in_connector(in_conn)
    outermost.add_out_connector(out_conn)
    if not any(e.dst_conn == in_conn for e in state.in_edges(outermost)):
        state.add_edge(state.add_access(stream_array_name), None, outermost, in_conn, Memlet(accessed_slot))
    for outer, inner in zip(scope_chain, scope_chain[1:]):
        inner.add_in_connector(in_conn)
        inner.add_out_connector(out_conn)
        if not any(e.dst_conn == in_conn for e in state.in_edges(inner)):
            state.add_edge(outer, out_conn, inner, in_conn, Memlet(accessed_slot))
    state.add_edge(scope_chain[-1], out_conn, target, target_conn, Memlet(accessed_slot))


def entry_exit(state: SDFGState, node: Node) -> tuple[Node, Node]:
    """The scope entry and exit of ``node``; a node that is not a map entry is both."""
    if isinstance(node, nodes.MapEntry):
        return node, state.exit_node(node)
    return node, node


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


def insert_state_end_syncs(sdfg: SDFG, sync_state: dict[SDFGState, OrderedSet], assignments: dict[Node, int]):
    """One :class:`Sync` per state on every stream the state waits on, after the other sinks of the state.

    The streams run asynchronously to the host and the next state may read their results, so the state ends by
    waiting for each stream it used. Edges from every other sink order the :class:`Sync` last in the state.
    """
    for state, streams in sync_state.items():
        if not streams:
            continue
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

        existing_sinks = [
            sink
            for sink in state.sink_nodes()
            if not (isinstance(sink, nodes.AccessNode) and sink.desc(state).dtype == dtypes.gpuStream_t)
        ]
        sync = add_stream_sync(
            state,
            {stream: stream_sinks.get(stream) or state.add_access(GPU_STREAM_ARRAY) for stream in sorted(streams)},
        )
        for sink in existing_sinks:
            state.add_nedge(sink, sync, Memlet())


def insert_per_node_syncs(sdfg: SDFG, sync_node: dict[Node, SDFGState], assignments: dict[Node, int]):
    """A sync of the stream of each ``node`` between it and its successors.

    ``node`` receives a GPU-to-host copy that a host node of the same state reads, so the wait cannot be deferred to
    the end of the state: the :class:`Sync` goes right after ``node``.
    """
    for node, state in sync_node.items():
        stream = assignments.get(node)
        if stream is None:
            raise NotImplementedError("Using the default 'nullptr' gpu stream is not supported yet.")
        sync = add_stream_sync(state, {stream: state.add_access(GPU_STREAM_ARRAY)})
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
