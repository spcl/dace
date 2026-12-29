# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Puts the GPU work of an SDFG on one stream and places the waits of the host.

:class:`AutoGPUStreamScheduler` sets ``Node.gpu_stream_id`` on every node that issues GPU work (``None``: the node is on
no stream) and, once :class:`GPUStreamWiring` has wired the stream, adds a wait where the host reads GPU results or
overwrites data queued GPU work may still use.
"""

from typing import Any

from ordered_set import OrderedSet

import dace
from dace import SDFG, SDFGState, data, dtypes, properties
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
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
)
from dace.sdfg.utils import dfs_topological_sort
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import (
    GPU_STREAM_ARRAY,
    STREAM_CONNECTOR,
    NodeKind,
    classify_state_top_level,
    find_inner_gpu_consumers,
    fold_kinds,
    in_scope_of,
    is_already_lowered_gpu_runtime_call,
    is_gpu_array_libnode,
    is_gpu_copy_or_fill_libnode,
    is_gpu_relevant_node,
    is_stream_wiring_applied,
    persisted_stream_assignments,
    weakly_connected_node_sets,
)
from dace.transformation.passes.gpu_specialization.split_state_by_gpu_class import SplitStateByGPUClass
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies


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


def assign_gpu_components(states: list[SDFGState], assignments: dict[nodes.Node, int]) -> None:
    """Puts every node of each weakly connected component of ``states`` with GPU work on stream 0, in ``assignments`` and
    in ``gpu_stream_id``, through host-level nested SDFGs."""
    for state in states:
        for component in weakly_connected_node_sets(state):
            if not requires_gpu_stream(state, component):
                continue
            for node in component:
                assignments[node] = node.gpu_stream_id = 0
                if isinstance(node, nodes.NestedSDFG):
                    assign_gpu_components(node.sdfg.states(), assignments)


def requires_gpu_stream(state: SDFGState, component: set[NodeT]) -> bool:
    """Whether ``component`` issues GPU work or touches ``GPU_Global`` data, in nested SDFGs included."""
    for node in component:
        if isinstance(node, nodes.NestedSDFG):
            if any(is_gpu_relevant_node(n, parent.sdfg, parent) for n, parent in node.sdfg.all_nodes_recursive()):
                return True
        elif is_gpu_relevant_node(node, state.sdfg, state):
            return True
    return False


def classify_sync_points(
    assignments: dict[nodes.Node, int], blocks: list[Any]
) -> tuple[dict[SDFGState, OrderedSet], dict[nodes.Node, SDFGState]]:
    """Returns ``state_end``, the streams each state in ``blocks`` ends with a :class:`Sync` on, and ``per_node``, the
    nodes receiving a GPU-to-host copy that a host node of the same state reads, so a :class:`Sync` follows them."""
    state_end: dict[SDFGState, OrderedSet] = {}
    per_node: dict[nodes.Node, SDFGState] = {}
    for edge, parent in (pair for block in blocks for pair in block.all_edges_recursive()):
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


def host_value_of_launch(edge, state: SDFGState) -> str | None:
    """The host data on ``edge`` if a GPU kernel, or a nested SDFG that may launch one, takes it. The host reads it when
    it launches the kernel, so the order of the GPU stream does not cover that read."""
    if edge.data.is_empty() or both_within_gpu_kernel(state, edge.src, edge.dst):
        return None
    launches = isinstance(edge.dst, nodes.EntryNode) and edge.dst.schedule in dtypes.GPU_KERNEL_SCHEDULES
    if not launches and not isinstance(edge.dst, nodes.NestedSDFG):
        return None
    desc = state.sdfg.arrays[edge.data.data]
    if desc.dtype == dtypes.gpuStream_t or desc.storage in GPU_RESIDENT_STORAGES:
        return None
    # The kernel itself reads a pinned array, on the stream, but takes a pinned scalar by value
    if desc.storage == dtypes.StorageType.CPU_Pinned and not isinstance(desc, data.Scalar):
        return None
    return edge.data.data


def launches_read_gpu_written(block, gpu_written: OrderedSet) -> bool:
    """Whether launching the kernels of ``block`` reads host data that GPU work writes."""
    return any(
        host_value_of_launch(edge, state) in gpu_written for state in block_states(block) for edge in state.edges()
    )


def copies_read_by_launches(block) -> dict[nodes.AccessNode, SDFGState]:
    """The access nodes of ``block`` that GPU work writes and that a launch in the same state reads on the host."""
    return {
        node: state
        for node, state in block.all_nodes_recursive()
        if isinstance(node, nodes.AccessNode)
        and any(host_value_of_launch(edge, state) for edge in state.out_edges(node))
        and any(edge_needs_state_end_sync(edge, state) for edge in state.in_edges(node))
    }


def iedge_reads_gpu_array(edge_data: "dace.InterstateEdge", sdfg: SDFG, gpu_written: OrderedSet) -> bool:
    """Whether the host evaluation of an interstate edge reads a GPU-written array."""
    return bool(edge_data.read_symbols() & sdfg.arrays.keys() & gpu_written)


def meta_reads_gpu_written(block, sdfg: SDFG, gpu_written: OrderedSet) -> bool:
    """Whether ``block``'s own control-flow code (a branch condition, a loop's init / condition / update)
    reads a GPU-written array. That code runs on the host before anything inside ``block``."""
    reads = {str(sym) for code in block.get_meta_codeblocks() for sym in code.get_free_symbols()}
    return bool(reads & sdfg.arrays.keys() & gpu_written)


def next_iteration_reads_gpu_written(loop: LoopRegion, sdfg: SDFG, gpu_written: OrderedSet) -> bool:
    """Whether control-flow code or a kernel launch anywhere in ``loop`` reads, on the host, an array the loop's GPU work
    writes: the next iteration reads it, and no edge leads there."""
    written = gpu_written & loop.read_and_write_sets()[1]
    regions = list(loop.all_control_flow_regions())
    return (
        any(meta_reads_gpu_written(region, sdfg, written) for region in regions)
        or any(
            iedge_reads_gpu_array(edge.data, sdfg, written)
            for region in regions
            if not isinstance(region, ConditionalBlock)
            for edge in region.edges()
        )
        or launches_read_gpu_written(loop, written)
    )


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


def arrays_accessed(blocks) -> OrderedSet:
    """Arrays that ``blocks`` read or write."""
    out: OrderedSet[str] = OrderedSet()
    for block in blocks:
        read_set, write_set = block.read_and_write_sets()
        out |= read_set
        out |= write_set
    return out


def unsynced_gpu_predecessors(region, block, sync_states, synced_edges=None) -> list[Any]:
    """GPU blocks that reach ``block`` in ``region`` without passing a sync state, a ``synced_edges`` edge, or a
    ``MIXED`` block (which synchronizes its own GPU work internally)."""
    seen, pending, found = {block}, [block], []
    while pending:
        for edge in region.in_edges(pending.pop()):
            if synced_edges and edge in synced_edges:
                continue
            src = edge.src
            if src in seen or src in sync_states:
                continue
            seen.add(src)
            kind = classify_root_block(src)
            if kind == NodeKind.MIXED:
                continue
            pending.append(src)
            if kind == NodeKind.GPU:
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


def _loop_continue_blocks(loop: LoopRegion) -> list[tuple[AbstractControlFlowRegion, ContinueBlock]]:
    """Every ``(parent_region, ContinueBlock)`` targeting ``loop`` (walking into conditionals, stopping at inner loops)."""
    found: list[tuple[AbstractControlFlowRegion, ContinueBlock]] = []

    def walk(region: AbstractControlFlowRegion) -> None:
        for block in list(region.nodes()):
            if isinstance(block, ContinueBlock):
                found.append((region, block))
            elif isinstance(block, AbstractControlFlowRegion) and not isinstance(block, LoopRegion):
                walk(block)

    walk(loop)
    return found


def pending_gpu_before(region: AbstractControlFlowRegion, block, root: SDFG, sync_states) -> list[Any]:
    """Unsynchronized GPU blocks reaching ``block`` inside ``region``, climbing through enclosing regions up to ``root``."""
    pending: list[Any] = []
    cur_reg, cur_blk = region, block
    while True:
        pending.extend(unsynced_gpu_predecessors(cur_reg, cur_blk, sync_states))
        if cur_reg is root:
            break
        cur_blk = cur_reg
        cur_reg = cur_reg.parent_graph
    return pending


def collect_gpu_written_arrays(sdfg: SDFG) -> OrderedSet:
    """The arrays that the GPU blocks of the root of ``sdfg`` write."""
    out: OrderedSet[str] = OrderedSet()
    for block in sdfg.nodes():
        if classify_root_block(block) != NodeKind.GPU:
            continue
        _, ws = block.read_and_write_sets()
        out |= ws
    return out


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
    """Whether ``state`` writes a non-transient host array."""
    for node in state.data_nodes():
        if state.in_degree(node) == 0:
            continue
        desc = node.desc(state.parent)
        if not desc.transient and desc.storage not in GPU_RESIDENT_STORAGES:
            return True
    return False


def pin_to_stream_zero(stream_users: list[nodes.Node]) -> dict[nodes.Node, int]:
    """Puts every node on stream 0; returns the assignment."""
    for node in stream_users:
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


def host_queued_access_nodes(sdfg: SDFG) -> list[nodes.AccessNode]:
    """Access nodes the host queues stream work for: a ``GPU_Global`` array it allocates from the pool, or zeroes at its
    allocation (not every GPU access node)."""
    return [
        node
        for nsdfg in sdfg.all_sdfgs_recursive()
        for state in nsdfg.states()
        for node in state.data_nodes()
        if node.desc(nsdfg).storage == dtypes.StorageType.GPU_Global
        and (node.setzero or (isinstance(node.desc(nsdfg), data.Array) and node.desc(nsdfg).pool))
    ]


@properties.make_properties
@transformation.explicit_cf_compatible
class AutoGPUStreamScheduler(ppl.Pass):
    """Stream 0 everywhere, with sync states where the host waits for GPU work.

    A ``MIXED`` root block (host and GPU work in one state, or a control-flow region holding both) is synchronized
    inside itself: each of its states ends with a wait on the GPU work it issued, and a host read of a GPU-to-host copy
    waits right after the copy. Nothing GPU is pending when such a block ends, so every other block keeps the rule of
    waiting only before a host read."""

    def __init__(self):
        self._state_kinds: dict[SDFGState, NodeKind] = {}
        self._gpu_written: OrderedSet[str] = OrderedSet()
        # The ``MIXED`` root blocks
        self._mixed_blocks: list[Any] = []

    def depends_on(self) -> set[type[ppl.Pass] | ppl.Pass]:
        return {InsertExplicitCopies, SplitStateByGPUClass}

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[nodes.Node, int]:
        if sdfg.parent_sdfg is not None:
            raise ValueError(
                f"Stream scheduling must run on the root SDFG, which decides for its nested SDFGs, not on {sdfg.name}"
            )
        return self.assign_streams(sdfg)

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
        assign_gpu_components(mixed_states, assignments)
        # Pooled transients allocate and free on stream 0, and zeroed ones are zeroed there
        consumers = [node for node, _, _ in find_inner_gpu_consumers(sdfg)]
        assignments.update(pin_to_stream_zero(consumers + host_queued_access_nodes(sdfg)))
        return assignments

    def insert_syncs(self, sdfg: SDFG, assignments: dict[nodes.Node, int]):
        """Sync states on the edges where the host reads or overwrites GPU data, and after GPU sinks; waits inside
        each ``MIXED`` block."""
        if not self._state_kinds:  # already wired
            return

        if self._mixed_blocks:
            state_end, per_node = classify_sync_points(assignments, self._mixed_blocks)
            insert_state_end_syncs(state_end, assignments)
            insert_per_node_syncs(per_node, assignments)

        # A state of GPU work alone needs no wait inside, unless a launch reads a value that the state copies back
        for block, kind in self._state_kinds.items():
            if kind == NodeKind.GPU:
                read_back = copies_read_by_launches(block)
                assignments.update(pin_to_stream_zero(list(read_back)))
                insert_per_node_syncs(read_back, assignments)

        # A nested SDFG holding ``gpu_streams`` launches and reads back on its own edges, like the root; one inside a
        # ``MIXED`` block already waits after each of its states
        inside_mixed = OrderedSet(nested for block in self._mixed_blocks for nested in nested_sdfgs_in(block))
        sync_states = OrderedSet()
        for level in sdfg.all_sdfgs_recursive():
            if level is sdfg or (GPU_STREAM_ARRAY in level.arrays and level not in inside_mixed):
                sync_states |= self.splice_host_reads(level, sdfg)
        self.append_exit_syncs(sdfg, sync_states)

    def splice_host_reads(self, level: SDFG, root: SDFG) -> OrderedSet:
        """Splice a sync state into every edge of ``level`` that follows GPU work the host waits on.

        The host waits for stream 0 before it (a) reads data GPU work wrote, in a block or in an interstate
        condition or assignment, or to launch a kernel, or (b) overwrites data queued GPU work still reads or writes. GPU work after GPU work
        needs no sync: stream 0 runs it in order. So an edge ``src -> dst`` gets a sync state when ``src`` is GPU and
        ``dst`` (or the edge) does (a) or (b), or when ``src`` is host work, unsynchronized GPU work precedes it, and
        the edge or ``dst``'s condition reads GPU results.
        """
        gpu_written = self._gpu_written if level is root else collect_gpu_written_arrays(level)
        edges_to_splice: list[tuple[AbstractControlFlowRegion, Any]] = []
        synced_edges: set[Any] = set()
        sync_states: OrderedSet[SDFGState] = OrderedSet()
        for region in level.all_control_flow_regions(recursive=True):
            if region.sdfg is not level:
                continue  # a deeper SDFG is a level of its own, or device code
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
                host_read = host_read or launches_read_gpu_written(dst, gpu_written)
                if self.block_kind(src) != NodeKind.GPU:
                    # GPU work queued before a host block is still in flight: wait before the first host access
                    pending = unsynced_gpu_predecessors(region, src, set(), synced_edges)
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
                        synced_edges.add(edge)
                    continue
                # GPU -> host: only if the host reads GPU output or overwrites data queued GPU work touches
                dst_kind = self.block_kind(dst)
                if dst_kind == NodeKind.GPU:
                    if not host_read:
                        continue
                elif not (
                    host_read
                    or block_reads_gpu_written(dst, gpu_written)
                    or block_writes_gpu_accessed(
                        dst, arrays_accessed([src, *unsynced_gpu_predecessors(region, src, set(), synced_edges)])
                    )
                ):
                    continue
                edges_to_splice.append((region, edge))
                synced_edges.add(edge)

        # The host evaluates a GPU loop's condition and update, and the next iteration's branches and launches, after each
        # iteration's GPU work
        for loop in level.all_control_flow_regions(recursive=True):
            if not (isinstance(loop, LoopRegion) and loop.sdfg is level and self.block_kind(loop) == NodeKind.GPU):
                continue
            if not next_iteration_reads_gpu_written(loop, level, gpu_written):
                continue
            for block in list(loop.nodes()):
                if loop.out_degree(block) > 0 or isinstance(block, (BreakBlock, ContinueBlock, ReturnBlock)):
                    continue
                sync_states.add(append_program_end_sync_state(loop, block))
            for parent_reg, cont in _loop_continue_blocks(loop):
                in_edges = list(parent_reg.in_edges(cont))
                if in_edges:
                    for edge in in_edges:
                        if edge not in synced_edges:
                            edges_to_splice.append((parent_reg, edge))
                            synced_edges.add(edge)
                else:
                    sync_states.add(_prepend_sync_state(parent_reg, cont))

        return sync_states | OrderedSet(splice_sync_state_on_edge(region, edge) for region, edge in edges_to_splice)

    def block_kind(self, block) -> NodeKind:
        """A root block's cached class, else the class of a block below the root, computed the same way."""
        kind = self._state_kinds.get(block)
        return kind if kind is not None else classify_root_block(block)

    def append_exit_syncs(self, sdfg: dace.SDFG, sync_states):
        """Sync after each sink block that GPU work, its own or queued before it, leaves unfinished.

        The program returns after its GPU work. An application that waits itself runs
        :class:`~dace.transformation.passes.gpu_specialization.drop_exit_stream_sync.DropExitStreamSync`.
        """
        for block in list(sdfg.nodes()):
            if sdfg.out_degree(block) > 0:
                continue
            own = [block] if self._state_kinds.get(block) == NodeKind.GPU else []
            pending = own + unsynced_gpu_predecessors(sdfg, block, sync_states)
            if not pending:
                continue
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
            if region is sdfg or region.sdfg is not sdfg:
                continue
            for block in list(region.nodes()):
                if not isinstance(block, ReturnBlock):
                    continue
                pending = pending_gpu_before(region, block, sdfg, sync_states)
                if not pending:
                    continue
                in_edges = list(region.in_edges(block))
                if in_edges:
                    for edge in in_edges:
                        splice_sync_state_on_edge(region, edge)
                else:
                    _prepend_sync_state(region, block)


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


def insert_per_node_syncs(sync_node: dict[Node, SDFGState], assignments: dict[Node, int]):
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
