# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""GPU stream scheduling strategies, which set ``Node.gpu_stream_id`` on the root SDFG, and the wiring primitives
that :class:`GPUStreamWiring` applies afterwards."""

import copy
import warnings
from collections import defaultdict
from typing import Any

import dace
from dace import SDFG, SDFGState, data, dtypes, properties
from dace.config import Config
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.libraries.standard.nodes.sync import GPU_STREAM, Sync, SyncScope
from dace.libraries.standard.nodes.sync import STREAM_CONNECTOR as SYNC_STREAM_CONNECTOR
from dace.memlet import Memlet
from dace.ordered import OrderedSet
from dace.sdfg import nodes
from dace.sdfg.graph import NodeT
from dace.sdfg.narrowing import config_int
from dace.sdfg.nodes import AccessNode, MapExit, Node
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import AbstractControlFlowRegion
from dace.sdfg.utils import dfs_topological_sort
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import (
    GPU_STREAM_ARRAY,
    STREAM_CONNECTOR,
    NodeKind,
    classify_node,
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

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        # Requires explicit GPU copies
        return [InsertExplicitCopies]

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _) -> dict[nodes.Node, int] | None:
        if sdfg.parent_sdfg is not None:
            raise ValueError(
                f"{type(self).__name__}: stream scheduling must run on the root SDFG. "
                f"Got nested SDFG '{sdfg.name}' (parent '{sdfg.parent_sdfg.name}'). "
                "Nested SDFGs share the root's decisions; do not invoke the strategy on them."
            )
        return self.assign_streams(sdfg)

    def assign_streams(self, sdfg: SDFG) -> dict[nodes.Node, int]:
        """Sets ``gpu_stream_id`` on every node that needs a stream; returns the assignment."""
        raise NotImplementedError(f"{type(self).__name__} did not implement assign_streams(sdfg).")

    def insert_syncs(self, sdfg: SDFG, assignments: dict[nodes.Node, int]):
        raise NotImplementedError(f"{type(self).__name__} did not implement insert_syncs(sdfg, assignments).")


def is_gpu_global_access(node, state: SDFGState) -> bool:
    return isinstance(node, nodes.AccessNode) and node.desc(state.parent).storage == dtypes.StorageType.GPU_Global


def is_non_gpu_accessible(node, state: SDFGState) -> bool:
    return (
        isinstance(node, nodes.AccessNode)
        and node.desc(state.parent).storage not in dtypes.GPU_KERNEL_ACCESSIBLE_STORAGES
    )


def is_gpu_device_exit(node) -> bool:
    return isinstance(node, nodes.ExitNode) and node.schedule == dtypes.ScheduleType.GPU_Device


def both_within_gpu_kernel(state: SDFGState, src: nodes.Node, dst: nodes.Node) -> bool:
    return in_scope_of(state, src, dtypes.GPU_SCHEDULES) and in_scope_of(state, dst, dtypes.GPU_SCHEDULES)


@properties.make_properties
@transformation.explicit_cf_compatible
class PerComponentGPUStreamScheduler(GPUStreamSchedulingStrategy):
    """One stream per weakly connected component of a root state (wrapping at
    ``compiler.cuda.max_concurrent_streams``); nested SDFGs inherit it. Syncs follow :func:`edge_sync_node`."""

    def assign_streams(self, sdfg: SDFG) -> dict[nodes.Node, int]:
        self._max_concurrent_streams = config_int("compiler", "cuda", "max_concurrent_streams")
        assignments: dict[nodes.Node, int] = dict()
        for state in sdfg.states():
            self.assign_in_state(sdfg, False, state, assignments, 0)
        return assignments

    def assign_in_state(
        self, sdfg: SDFG, in_nested_sdfg: bool, state: SDFGState, assignments: dict[nodes.Node, int], gpu_stream: int
    ):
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
        if self._max_concurrent_streams == 0:
            return gpu_stream + 1
        if self._max_concurrent_streams == -1:
            # Every stream is the default (null) stream
            return 0
        return (gpu_stream + 1) % self._max_concurrent_streams

    def requires_gpu_stream(self, state: SDFGState, component: set[NodeT]) -> bool:
        sdfg = state.parent
        for node in component:
            if isinstance(node, nodes.NestedSDFG):
                if any(is_gpu_relevant_node(n, parent.sdfg, parent) for n, parent in node.sdfg.all_nodes_recursive()):
                    return True
            elif is_gpu_relevant_node(node, sdfg, state):
                return True
        return False

    def insert_syncs(self, sdfg: SDFG, assignments: dict[nodes.Node, int]):
        state_end, per_node = self.classify_sync_points(sdfg, assignments)
        insert_state_end_syncs(sdfg, state_end, assignments)
        insert_per_node_syncs(sdfg, per_node, assignments)

    def classify_sync_points(
        self, sdfg: SDFG, assignments: dict[nodes.Node, int]
    ) -> tuple[dict[SDFGState, OrderedSet], dict[nodes.Node, SDFGState]]:
        state_end: dict[SDFGState, OrderedSet] = {}
        per_node: dict[nodes.Node, SDFGState] = {}
        for edge, parent in sdfg.all_edges_recursive():
            if not isinstance(parent, SDFGState):
                continue
            synced = edge_sync_node(edge, parent)
            if synced is None:
                continue
            state_end.setdefault(parent, OrderedSet()).add(assignments[synced])
            # The host must wait on the GPU stream before a non-sink host node reads the result.
            if gpu_to_host_copy(edge, parent) and parent.out_degree(edge.dst) > 0:
                per_node[edge.dst] = parent
        return {s: ids for s, ids in state_end.items() if ids}, per_node


def gpu_to_host_copy(edge, state: SDFGState) -> bool:
    return (
        is_gpu_global_access(edge.src, state)
        and is_non_gpu_accessible(edge.dst, state)
        and not both_within_gpu_kernel(state, edge.src, edge.dst)
    )


def edge_sync_node(edge, state: SDFGState) -> nodes.Node | None:
    """The node whose stream ``edge`` makes the state end synchronize, or ``None``; first match wins."""
    src, dst = edge.src, edge.dst
    is_sink = state.out_degree(dst) == 0
    if gpu_to_host_copy(edge, state):
        return dst
    if (
        is_non_gpu_accessible(src, state)
        and is_gpu_global_access(dst, state)
        and not both_within_gpu_kernel(state, src, dst)
    ):
        return dst  # The GPU must see the host write.
    if is_gpu_device_exit(src) and is_gpu_global_access(dst, state):
        return dst if is_sink else src  # A kernel's own stream.
    if is_gpu_copy_or_fill_libnode(src, state.sdfg, state) and STREAM_CONNECTOR in src.in_connectors:
        return src
    if is_already_lowered_gpu_runtime_call(src):
        return src
    return None


def iedge_reads_gpu_array(edge_data: "dace.InterstateEdge", sdfg: SDFG, gpu_written: OrderedSet) -> bool:
    """Whether the host evaluation of an interstate edge reads a GPU-written array."""
    return bool(edge_data.read_symbols() & sdfg.arrays.keys() & gpu_written)


def meta_reads_gpu_written(block, sdfg: SDFG, gpu_written: OrderedSet) -> bool:
    """Whether ``block``'s own control-flow code (a branch condition, a loop's init / condition / update)
    reads a GPU-written array. That code runs on the host before anything inside ``block``."""
    reads = {str(sym) for code in block.get_meta_codeblocks() for sym in code.get_free_symbols()}
    return bool(reads & sdfg.arrays.keys() & gpu_written)


def nested_sdfg_level_kind(node: nodes.Node, scope_dict: dict) -> NodeKind | None:
    """Classify a host-level nested SDFG whose states can be synchronized independently."""
    if not isinstance(node, nodes.NestedSDFG) or scope_dict[node] is not None:
        return None
    kinds = [classify_stream_state(inner) for inner in node.sdfg.states()]
    if any(kind == NodeKind.MIXED for kind in kinds):
        return None
    kind = fold_kinds(kinds)
    # Host control flow between GPU states does not make their containing SDFG one device state.
    return NodeKind.GPU if kind == NodeKind.MIXED else kind


def stream_node_kind(node: nodes.Node, state: SDFGState, scope_dict: dict) -> NodeKind:
    nested_kind = nested_sdfg_level_kind(node, scope_dict)
    return nested_kind if nested_kind is not None else classify_node(node, state.sdfg, state)


def classify_stream_state(state: SDFGState) -> NodeKind:
    scope_dict = state.scope_dict()
    return fold_kinds(stream_node_kind(node, state, scope_dict) for node in state.nodes())


def classify_root_block(block) -> NodeKind:
    """Where a state or control-flow region computes, folded over its contents."""
    if isinstance(block, SDFGState):
        return classify_stream_state(block)
    if isinstance(block, AbstractControlFlowRegion):
        return fold_kinds(classify_root_block(child) for child in block.nodes())
    return NodeKind.NEUTRAL


def block_host_read_and_write_sets(block) -> tuple[set[str], set[str]]:
    """Arrays accessed by host work in ``block``, excluding data accessed only by its GPU states.

    Nested-SDFG accesses are mapped back through their connectors so the returned names belong to
    ``block.sdfg``. A genuinely mixed state is conservatively included in full; the auto strategy
    falls back for that case. The mixed state that stays on this path wraps independently
    synchronized nested levels, whose host and GPU states can be separated exactly.
    """
    if isinstance(block, SDFGState):
        kind = classify_state_top_level(block)
        if kind == NodeKind.CPU:
            return block.read_and_write_sets()

        read_set: set[str] = set()
        write_set: set[str] = set()
        scope_dict = block.scope_dict()
        for node in block.nodes():
            if isinstance(node, nodes.AccessNode):
                continue
            if not isinstance(node, nodes.NestedSDFG):
                if kind == NodeKind.MIXED and stream_node_kind(node, block, scope_dict) in (
                    NodeKind.CPU,
                    NodeKind.MIXED,
                ):
                    return block.read_and_write_sets()
                continue
            if nested_sdfg_level_kind(node, scope_dict) is None:
                if kind == NodeKind.MIXED and classify_node(node, block.sdfg, block) in (
                    NodeKind.CPU,
                    NodeKind.MIXED,
                ):
                    return block.read_and_write_sets()
                continue
            nested_reads, nested_writes = block_host_read_and_write_sets(node.sdfg)
            for edge in block.in_edges(node):
                if not edge.data.is_empty() and edge.dst_conn in nested_reads:
                    read_set.add(edge.data.data)
            for edge in block.out_edges(node):
                if not edge.data.is_empty() and edge.src_conn in nested_writes:
                    write_set.add(edge.data.data)
        return read_set, write_set

    if isinstance(block, AbstractControlFlowRegion):
        read_set: set[str] = set()
        write_set: set[str] = set()
        array_names = block.sdfg.arrays.keys()
        for code in block.get_meta_codeblocks():
            read_set |= {str(sym) for sym in code.get_free_symbols()} & array_names
        for edge in block.edges():
            read_set |= edge.data.free_symbols & array_names
        for child in block.nodes():
            reads, writes = block_host_read_and_write_sets(child)
            read_set |= reads
            write_set |= writes
        return read_set, write_set
    return set(), set()


def block_has_unsynced_gpu_exit(block, sync_states) -> bool:
    """Whether GPU work queued inside ``block`` can reach its exit without crossing a sync state."""
    if isinstance(block, SDFGState):
        return block not in sync_states and classify_root_block(block) in (NodeKind.GPU, NodeKind.MIXED)
    if not isinstance(block, AbstractControlFlowRegion):
        return False
    if isinstance(block, dace.sdfg.state.ConditionalBlock):
        return any(block_has_unsynced_gpu_exit(branch, sync_states) for _, branch in block.branches)

    exit_types = (dace.sdfg.state.BreakBlock, dace.sdfg.state.ContinueBlock, dace.sdfg.state.ReturnBlock)
    exits = dict.fromkeys(
        child
        for child in block.nodes()
        if isinstance(child, exit_types)
        or not block.out_edges(child)
        or all(not edge.data.is_unconditional() for edge in block.out_edges(child))
    )
    for exit_block in exits:
        if exit_block in sync_states:
            continue
        if block_has_unsynced_gpu_exit(exit_block, sync_states):
            return True
        if unsynced_gpu_predecessors(block, exit_block, sync_states):
            return True
    return False


def block_gpu_read_and_write_sets(block) -> tuple[set[str], set[str]]:
    """Arrays accessed by GPU work in ``block``, excluding host-only nested-SDFG connectors."""
    if isinstance(block, SDFGState):
        kind = classify_state_top_level(block)
        if kind not in (NodeKind.GPU, NodeKind.MIXED):
            return set(), set()
        read_set: set[str] = set()
        write_set: set[str] = set()
        scope_dict = block.scope_dict()
        nested_levels = [
            node
            for node in block.nodes()
            if isinstance(node, nodes.NestedSDFG) and nested_sdfg_level_kind(node, scope_dict) is not None
        ]
        if not nested_levels:
            return block.read_and_write_sets()
        for node in block.nodes():
            if isinstance(node, nodes.AccessNode):
                continue
            if node not in nested_levels:
                return block.read_and_write_sets()  # Conservatively include inseparable dataflow.
            nested_reads, nested_writes = block_gpu_read_and_write_sets(node.sdfg)
            for edge in block.in_edges(node):
                if not edge.data.is_empty() and edge.dst_conn in nested_reads:
                    read_set.add(edge.data.data)
            for edge in block.out_edges(node):
                if not edge.data.is_empty() and edge.src_conn in nested_writes:
                    write_set.add(edge.data.data)
        return read_set, write_set
    if isinstance(block, AbstractControlFlowRegion):
        read_set: set[str] = set()
        write_set: set[str] = set()
        for child in block.nodes():
            reads, writes = block_gpu_read_and_write_sets(child)
            read_set |= reads
            write_set |= writes
        return read_set, write_set
    return set(), set()


def queued_gpu_accessed(region, gpu_block, sync_states) -> OrderedSet:
    """Arrays the GPU work queued up to ``gpu_block`` reads or writes without crossing a sync state."""
    out: OrderedSet[str] = OrderedSet()
    for block in [gpu_block, *unsynced_gpu_predecessors(region, gpu_block, sync_states)]:
        read_set, write_set = block_gpu_read_and_write_sets(block)
        out |= read_set
        out |= write_set
    return out


def unsynced_gpu_predecessors(region, block, sync_states) -> list[Any]:
    """GPU blocks that reach ``block`` in ``region`` without passing a sync state."""
    if block in sync_states:
        return []
    seen, pending, found = {block}, [block], []
    while pending:
        for edge in region.in_edges(pending.pop()):
            src = edge.src
            if src in seen or src in sync_states:
                continue
            seen.add(src)
            pending.append(src)
            if classify_root_block(src) in (
                NodeKind.GPU,
                NodeKind.MIXED,
            ) and block_has_unsynced_gpu_exit(src, sync_states):
                found.append(src)
    return found


def collect_gpu_written_arrays(sdfg: SDFG) -> OrderedSet:
    """Array names that a state queuing GPU work writes, at any depth of the control flow of ``sdfg``."""
    out: OrderedSet[str] = OrderedSet()
    for state in sdfg.states():
        if classify_state_top_level(state) in (NodeKind.GPU, NodeKind.MIXED):
            out |= block_gpu_read_and_write_sets(state)[1]
    return out


def can_reach_unsynchronized_sink(region, block, sync_states) -> bool:
    """Whether ``block`` has a finite path to a region sink that does not cross a synchronization."""
    pending = [node for node in region.nodes() if region.out_degree(node) == 0 and node not in sync_states]
    seen = dict.fromkeys(pending)
    while pending:
        node = pending.pop()
        for edge in region.in_edges(node):
            src = edge.src
            if src in seen or src in sync_states:
                continue
            seen[src] = None
            pending.append(src)
    return block in seen


def make_state_end_sync_state(parent_region, gpu_streams_name: str, label_hint: str) -> SDFGState:
    """A state of ``parent_region`` that synchronizes stream 0."""
    sync_state = parent_region.add_state(f"__gpu_sync_after_{label_hint}")
    add_stream_sync(sync_state, {0: sync_state.add_access(gpu_streams_name)})
    return sync_state


def splice_sync_state_on_edge(
    parent_region, edge, sdfg: SDFG, gpu_streams_name: str, synchronize_before_condition: bool = False
):
    """Put a sync state on ``edge`` without changing the source's outgoing-edge priority."""
    src, dst, data = edge.src, edge.dst, edge.data
    sync_state = make_state_end_sync_state(parent_region, gpu_streams_name, label_hint=src.label)
    outgoing = list(parent_region.out_edges(src))
    for out_edge in outgoing:
        parent_region.remove_edge(out_edge)

    if synchronize_before_condition:
        # All conditions now execute after the wait; retaining their order retains the original dispatch.
        parent_region.add_edge(src, sync_state, dace.InterstateEdge())
        for out_edge in outgoing:
            parent_region.add_edge(sync_state, out_edge.dst, out_edge.data)
        return sync_state

    for out_edge in outgoing:
        if out_edge is edge:
            before_sync = copy.deepcopy(data)
            before_sync.assignments = {}
            parent_region.add_edge(src, sync_state, before_sync)
        else:
            parent_region.add_edge(src, out_edge.dst, out_edge.data)
    parent_region.add_edge(sync_state, dst, dace.InterstateEdge(assignments=data.assignments))
    return sync_state


def append_program_end_sync_state(parent_region, gpu_state, gpu_streams_name: str):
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


def block_writes_host_visible_output(block) -> bool:
    """Whether any state in a block writes a non-transient host array."""
    if isinstance(block, SDFGState):
        return sink_writes_host_visible_output(block)
    if isinstance(block, AbstractControlFlowRegion):
        return any(sink_writes_host_visible_output(state) for state in block.states())
    return False


def pin_to_stream_zero(stream_users: list[nodes.Node]) -> dict[nodes.Node, int]:
    """Assign stream 0 to every node without a persisted stream, and report every node on stream 0."""
    for node in stream_users:
        if node.gpu_stream_id is None:
            node.gpu_stream_id = 0
    return dict.fromkeys(stream_users, 0)


def mixed_nodes(sdfg: SDFG) -> list[str]:
    """Descriptions of every node classified ``MIXED``, anywhere in the hierarchy."""
    offenders = []
    for nsdfg in sdfg.all_sdfgs_recursive():
        for state in nsdfg.states():
            scope_dict = state.scope_dict()
            offenders.extend(
                f"{type(node).__name__} '{node.label}' in state '{state.label}' (SDFG '{nsdfg.name}')"
                for node in state.nodes()
                if stream_node_kind(node, state, scope_dict) == NodeKind.MIXED
            )
    return offenders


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
    """Stream 0 everywhere, with sync states where the host waits for GPU work. Host-level nested SDFGs synchronize
    their own states when possible; a remaining ``MIXED`` node or state falls back to per-component scheduling."""

    def __init__(self, synchronize_on_exit: bool | None = None):
        # ``None`` reads ``compiler.cuda.synchronize_on_exit``
        self._synchronize_on_exit: bool | None = synchronize_on_exit
        self._per_component_fallback: PerComponentGPUStreamScheduler | None = None
        self._state_kinds: dict[Any, NodeKind] = {}
        self._gpu_written: OrderedSet[str] = OrderedSet()

    def should_synchronize_on_exit(self) -> bool:
        if self._synchronize_on_exit is not None:
            return self._synchronize_on_exit
        return bool(Config.get("compiler", "cuda", "synchronize_on_exit"))

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return [*super().depends_on(), SplitStateByGPUClass]

    def assign_streams(self, sdfg: SDFG) -> dict[nodes.Node, int]:
        self._per_component_fallback = None
        self._state_kinds = {}
        self._gpu_written = OrderedSet()
        # Already wired, e.g., before ``sdfg.compile()``: keep the streams and syncs
        if is_stream_wiring_applied(sdfg):
            return persisted_stream_assignments(sdfg)

        # Cache the root's own control flow, including its subregions; a NestedSDFG's parent state covers its exit.
        self._state_kinds = {
            block: classify_root_block(block)
            for region in sdfg.all_control_flow_regions(recursive=False)
            for block in region.nodes()
        }
        # Falls back on a ``MIXED`` node or a state SplitStateByGPUClass refused (``GPU -> CPU -> GPU``)
        offenders = mixed_nodes(sdfg) + [
            f"state '{block.label}'"
            for block, kind in self._state_kinds.items()
            if isinstance(block, SDFGState) and kind == NodeKind.MIXED
        ]
        if offenders:
            return self.assign_mixed_streams(sdfg, offenders)

        self._gpu_written = collect_gpu_written_arrays(sdfg)
        # Pooled transients allocate and free on stream 0
        consumers = [node for node, _, _ in find_inner_gpu_consumers(sdfg)]
        return pin_to_stream_zero(consumers + pooled_gpu_access_nodes(sdfg))

    def assign_mixed_streams(self, sdfg: SDFG, offenders: list[str]) -> dict[nodes.Node, int]:
        warnings.warn(
            f"AutoGPUStreamScheduler: {len(offenders)} top-level node(s) mix host and GPU work "
            f"(first: {offenders[0]}); falling back to PerComponentGPUStreamScheduler.",
            UserWarning,
            stacklevel=3,
        )
        self._per_component_fallback = PerComponentGPUStreamScheduler()
        return self._per_component_fallback.assign_streams(sdfg)

    def insert_syncs(self, sdfg: SDFG, assignments: dict[nodes.Node, int]):
        """Sync states on the edges where the host reads or overwrites GPU data, and after GPU sinks."""
        if self._per_component_fallback is not None:
            self._per_component_fallback.insert_syncs(sdfg, assignments)
            return
        if not self._state_kinds:  # already wired
            return

        stream_array_name = GPU_STREAM_ARRAY

        # A nested SDFG holding ``gpu_streams`` launches and reads back on its own edges, like the root
        sync_states = OrderedSet()
        for level in sdfg.all_sdfgs_recursive():
            if level is sdfg or stream_array_name in level.arrays:
                sync_states |= self.splice_host_reads(level, sdfg, stream_array_name, sync_states)
                sync_states |= self.splice_special_exit_edges(level, stream_array_name, sync_states)
                sync_states |= self.splice_implicit_exit_syncs(level, stream_array_name, sync_states)
        self.append_host_sink_exit_syncs(sdfg, sync_states, stream_array_name)
        self.add_sync_state(sdfg, stream_array_name, sync_states)

    def splice_host_reads(self, level: SDFG, root: SDFG, stream_array_name: str, sync_states) -> OrderedSet:
        """Splice a sync state into every edge of ``level`` that follows GPU work the host waits on."""
        gpu_written = self._gpu_written if level is root else collect_gpu_written_arrays(level)
        inserted = OrderedSet()
        for region in level.all_control_flow_regions(recursive=True):
            if region.sdfg is not level or isinstance(region, dace.sdfg.state.ConditionalBlock):
                continue  # a deeper SDFG/device level, or a branch container with no CFG edges
            for block in list(dfs_topological_sort(region)):
                while True:
                    hazard = None
                    for edge in list(region.out_edges(block)):
                        src, dst = edge.src, edge.dst
                        condition_read = iedge_reads_gpu_array(edge.data, level, gpu_written)
                        host_read = condition_read or meta_reads_gpu_written(dst, level, gpu_written)
                        host_reads, host_writes = block_host_read_and_write_sets(dst)
                        if block_has_unsynced_gpu_exit(src, sync_states):
                            gpu_predecessors = [src]
                        else:
                            # Work queued before a host block also hazards its successor's host accesses.
                            gpu_predecessors = unsynced_gpu_predecessors(region, src, sync_states)
                        if not gpu_predecessors:
                            continue
                        # Stream 0 orders GPU-only work. Wait only where host code accesses data it touches.
                        if not (host_read or host_reads & gpu_written) and not any(
                            host_writes & queued_gpu_accessed(region, predecessor, sync_states)
                            for predecessor in gpu_predecessors
                        ):
                            continue
                        hazard = edge, condition_read
                        break
                    if hazard is None:
                        break
                    edge, condition_read = hazard
                    sync_state = splice_sync_state_on_edge(
                        region, edge, level, stream_array_name, synchronize_before_condition=condition_read
                    )
                    inserted.add(sync_state)
                    sync_states.add(sync_state)

        return inserted

    def splice_special_exit_edges(self, level: SDFG, stream_array_name: str, sync_states) -> OrderedSet:
        """Drain pending GPU work before a break, continue, or return."""
        inserted = OrderedSet()
        exit_types = (dace.sdfg.state.BreakBlock, dace.sdfg.state.ContinueBlock, dace.sdfg.state.ReturnBlock)
        for region in level.all_control_flow_regions(recursive=True):
            if region.sdfg is not level or isinstance(region, dace.sdfg.state.ConditionalBlock):
                continue
            for block in list(region.nodes()):
                if not isinstance(block, exit_types):
                    continue
                for edge in list(region.in_edges(block)):
                    src = edge.src
                    if block_has_unsynced_gpu_exit(src, sync_states):
                        pending = [src]
                    else:
                        pending = unsynced_gpu_predecessors(region, src, sync_states)
                    if pending:
                        sync_state = splice_sync_state_on_edge(region, edge, level, stream_array_name)
                        inserted.add(sync_state)
                        sync_states.add(sync_state)
        return inserted

    def splice_implicit_exit_syncs(self, level: SDFG, stream_array_name: str, sync_states) -> OrderedSet:
        """Make the untaken conditional path explicit when it needs an exit synchronization."""
        inserted = OrderedSet()
        for region in level.all_control_flow_regions(recursive=True):
            if region.sdfg is not level or isinstance(region, dace.sdfg.state.ConditionalBlock):
                continue
            for block in list(region.nodes()):
                outgoing = list(region.out_edges(block))
                if not outgoing or any(edge.data.is_unconditional() for edge in outgoing):
                    continue
                pending = unsynced_gpu_predecessors(region, block, sync_states)
                if block_has_unsynced_gpu_exit(block, sync_states):
                    pending.insert(0, block)
                if not pending:
                    continue
                host_visible = any(block_writes_host_visible_output(b) for b in pending)
                if not host_visible and not self.should_synchronize_on_exit():
                    continue
                sync_state = make_state_end_sync_state(region, stream_array_name, label_hint=block.label)
                region.add_edge(block, sync_state, dace.InterstateEdge())
                inserted.add(sync_state)
                sync_states.add(sync_state)
        return inserted

    def block_kind(self, block) -> NodeKind:
        """A root block's cached class, else the class of a block below the root, computed the same way."""
        kind = self._state_kinds.get(block)
        return kind if kind is not None else classify_root_block(block)

    def append_host_sink_exit_syncs(self, sdfg: dace.SDFG, sync_states, stream_array_name: str):
        """Sync after a host sink that unsynchronized GPU work reaches."""
        for block in list(sdfg.nodes()):
            if block in sync_states:
                continue
            kind = self.block_kind(block)
            if kind == NodeKind.GPU or sdfg.out_degree(block) > 0:
                continue
            pending = unsynced_gpu_predecessors(sdfg, block, sync_states)
            if kind == NodeKind.MIXED and block_has_unsynced_gpu_exit(block, sync_states):
                pending.insert(0, block)
            if not pending:
                continue
            host_visible = any(block_writes_host_visible_output(b) for b in pending)
            if host_visible or self.should_synchronize_on_exit():
                sync_states.add(append_program_end_sync_state(sdfg, block, stream_array_name))

    def add_sync_state(self, sdfg: dace.SDFG, stream_array_name: str, sync_states):
        for state in list(sdfg.states()):
            kind = self.block_kind(state)
            if kind != NodeKind.GPU:
                scope_dict = state.scope_dict()
                for node in state.nodes():
                    if not isinstance(node, nodes.NestedSDFG):
                        continue
                    if scope_dict[node] is None or not in_scope_of(state, node, dtypes.GPU_SCHEDULES):
                        self.add_sync_state(node.sdfg, stream_array_name, sync_states)

            # A GPU containing state owns its nested SDFG's exit; the splicing above covers the other states.
            if kind != NodeKind.GPU:
                continue
            if state.parent_graph.out_degree(state) > 0:
                continue
            ancestor = state.parent_graph
            while ancestor is not sdfg:
                parent = ancestor.parent_graph
                if (
                    isinstance(parent, AbstractControlFlowRegion)
                    and not isinstance(parent, dace.sdfg.state.ConditionalBlock)
                    and not can_reach_unsynchronized_sink(parent, ancestor, sync_states)
                ):
                    break
                if self.block_kind(ancestor) == NodeKind.MIXED:
                    break
                ancestor = parent
            if ancestor is not sdfg:
                continue  # A synchronized ancestor boundary or an enclosing MIXED block owns the wait.
            if not sink_writes_host_visible_output(state) and not self.should_synchronize_on_exit():
                continue
            append_program_end_sync_state(state.parent_graph, state, stream_array_name)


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
                if isinstance(node, MapExit) and node.map.schedule == dtypes.ScheduleType.GPU_Device:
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
    src, src_conn = parent_state.add_access(stream_name), None
    for entry in reversed(entries):
        entry.add_in_connector(f"IN_{STREAM_CONNECTOR}")
        entry.add_out_connector(f"OUT_{STREAM_CONNECTOR}")
        parent_state.add_edge(src, src_conn, entry, f"IN_{STREAM_CONNECTOR}", copy.deepcopy(memlet))
        src, src_conn = entry, f"OUT_{STREAM_CONNECTOR}"
    parent_state.add_edge(src, src_conn, nsdfg_node, stream_name, memlet)


def wire_stream_connectors(sdfg: SDFG, assignments: dict[Node, int]):
    """Connects each consumer to ``gpu_streams[i]``: a chain per stream, through ``Sequential`` scopes."""
    stream_array_name = GPU_STREAM_ARRAY

    for sub_sdfg in sdfg.all_sdfgs_recursive():
        if is_inside_gpu_device_kernel(sub_sdfg):
            continue
        for state in sub_sdfg.states():
            connect_streams_in_state(state, assignments, stream_array_name)


def connect_streams_in_state(state: SDFGState, assignments: dict[Node, int], stream_array_name: str):
    topo_index: dict[Node, int] = {
        n: i for i, n in enumerate(dfs_topological_sort(state, sources=state.source_nodes()))
    }

    per_stream: dict[int, list[Node]] = defaultdict(list)
    for node in topo_index:
        stream_id = assignments.get(node)
        if stream_id is None:
            continue
        # Inside a kernel: on the kernel's stream already
        if innermost_enclosing_map(state, node, dtypes.ScheduleType.GPU_Device) is not None:
            continue
        if is_gpu_stream_consumer(node, state.sdfg, state) or isinstance(node, nodes.LibraryNode):
            per_stream[stream_id].append(node)

    for stream_id, stream_users in per_stream.items():
        stream_users.sort(key=lambda n: topo_index[n])
        build_chain(state, stream_id, stream_users, stream_array_name)


def build_chain(state: SDFGState, stream_id: int, stream_users: list[Node], stream_array_name: str):
    accessed_slot = f"{stream_array_name}[{stream_id}]"
    prev_access: nodes.AccessNode | None = None

    for node in stream_users:
        entry, exit_ = entry_exit(state, node)
        in_conn = STREAM_CONNECTOR

        if has_stream_connector(entry):
            continue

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
    """One :class:`Sync` per state on every stream the state waits on, after the other sinks of the state."""
    for state, streams in sync_state.items():
        if not streams:
            continue
        # Each stream's chain ends in a ``gpu_streams`` access node the sync continues
        stream_sinks: dict[int, nodes.AccessNode] = {}
        for node in state.nodes():
            if not isinstance(node, nodes.AccessNode) or node.data != GPU_STREAM_ARRAY or state.out_degree(node) != 0:
                continue
            sid = stream_for_access_node(state, node, assignments)
            if sid is not None and sid not in stream_sinks:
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


def insert_per_node_syncs(sdfg: SDFG, sync_node: dict[Node, SDFGState], assignments: dict[Node, int]):
    """A sync of the stream of each ``node`` between it and its successors."""
    for node, state in sync_node.items():
        stream = assignments.get(node)
        if stream is None:
            raise NotImplementedError("Using the default 'nullptr' gpu stream is not supported yet.")
        sync = add_stream_sync(state, {stream: state.add_access(GPU_STREAM_ARRAY)})
        for succ in list(state.successors(node)):
            state.add_nedge(sync, succ, Memlet())
        state.add_nedge(node, sync, Memlet())


def stream_for_access_node(state: SDFGState, access: nodes.AccessNode, assignments: dict[Node, int]) -> int | None:
    for e in state.in_edges(access):
        src = e.src
        if src in assignments:
            return assignments[src]
        if isinstance(src, nodes.MapExit):
            entry = state.entry_node(src)
            if entry in assignments:
                return assignments[entry]
    return None
