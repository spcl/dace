# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Wires the streams a :class:`GPUStreamSchedulingStrategy` assigned: allocates ``gpu_streams``, connects each
consumer to ``gpu_streams[i]`` and has the strategy insert its syncs. Applied once: see :func:`is_stream_wiring_applied`.
"""

import copy
from collections import defaultdict
from typing import Any

from ordered_set import OrderedSet

import dace
from dace import SDFG, SDFGState, dtypes
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.nodes import AccessNode, Node
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.utils import dfs_topological_sort
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.gpu_specialization.gpu_stream_scheduling import (
    GPUStreamSchedulingStrategy,
    is_gpu_device_exit,
)
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import (
    GPU_STREAM_ARRAY,
    STREAM_CONNECTOR,
    enclosing_host_scopes,
    enclosing_map_chain,
    has_stream_connector,
    is_gpu_relevant_node,
    is_gpu_stream_consumer,
    is_inside_gpu_device_kernel,
    is_stream_wiring_applied,
    persisted_stream_assignments,
)


@transformation.explicit_cf_compatible
class GPUStreamWiring(ppl.Pass):
    """Allocate ``gpu_streams``, wire the connectors and insert the strategy's syncs."""

    def __init__(self, strategy: GPUStreamSchedulingStrategy):
        self.strategy = strategy

    def depends_on(self) -> set[type[ppl.Pass] | ppl.Pass]:
        return {type(self.strategy)}

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.AccessNodes | ppl.Modifies.Memlets | ppl.Modifies.Tasklets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Wires the strategy's streams on the root SDFG once; returns the stream count, None if already wired."""
        if sdfg.parent_sdfg is not None:
            raise ValueError(
                f"GPUStreamWiring: must run on the root SDFG. Got nested SDFG "
                f"'{sdfg.name}' (parent '{sdfg.parent_sdfg.name}')."
            )
        if is_stream_wiring_applied(sdfg):
            return None
        assignments = persisted_stream_assignments(sdfg)
        num_streams = max(assignments.values(), default=-1) + 1
        if num_streams == 0:
            return 0

        allocate_stream_array(sdfg, num_streams)
        wire_stream_connectors(sdfg, assignments, num_streams)
        self.strategy.insert_syncs(sdfg, assignments)
        return num_streams


def allocate_stream_array(sdfg: SDFG, num_streams: int):
    """Adds ``gpu_streams`` to the root and to every nested SDFG with a host-side stream consumer."""
    if GPU_STREAM_ARRAY not in sdfg.arrays:
        add_stream_array(sdfg, num_streams, transient=True)
    elif sdfg.arrays[GPU_STREAM_ARRAY].dtype is not dace.dtypes.gpuStream_t:
        raise NameError(f'Data descriptor name "{GPU_STREAM_ARRAY}" is reserved for GPU stream scheduling.')

    for child_sdfg in find_child_sdfgs_requiring_gpu_stream(sdfg):
        if GPU_STREAM_ARRAY not in child_sdfg.arrays:
            propagate_stream_array_up(child_sdfg, num_streams)


def add_stream_array(target_sdfg: SDFG, num_streams: int, *, transient: bool):
    """Adds the ``gpuStream_t`` array ``gpu_streams`` of ``num_streams`` streams to ``target_sdfg``."""
    desc = dace.data.Array(
        dtype=dace.dtypes.gpuStream_t,
        shape=(num_streams,),
        transient=transient,
        storage=dace.dtypes.StorageType.Register,
    )
    target_sdfg.add_datadesc(GPU_STREAM_ARRAY, desc)


def propagate_stream_array_up(child_sdfg: SDFG, num_streams: int):
    """Adds ``gpu_streams`` to ``child_sdfg`` and its ancestors up to one that has it, connecting each level."""
    add_stream_array(child_sdfg, num_streams, transient=False)
    cur = child_sdfg
    while GPU_STREAM_ARRAY not in cur.parent_sdfg.arrays:
        add_stream_array(cur.parent_sdfg, num_streams, transient=False)
        wire_stream_into_parent(cur, num_streams)
        cur = cur.parent_sdfg
    wire_stream_into_parent(cur, num_streams)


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


def wire_stream_into_parent(level: SDFG, num_streams: int):
    """Connects ``gpu_streams`` to ``level``'s NestedSDFG node through every enclosing map scope."""
    nsdfg_node = level.parent_nsdfg_node
    parent_state = level.parent
    memlet = Memlet(f"{GPU_STREAM_ARRAY}[0:{num_streams}]")
    nsdfg_node.add_in_connector(GPU_STREAM_ARRAY, dtypes.pointer(dtypes.gpuStream_t))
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
                src if src is not None else parent_state.add_access(GPU_STREAM_ARRAY),
                src_conn,
                entry,
                f"IN_{STREAM_CONNECTOR}",
                copy.deepcopy(memlet),
            )
        src, src_conn = entry, f"OUT_{STREAM_CONNECTOR}"
    parent_state.add_edge(
        src if src is not None else parent_state.add_access(GPU_STREAM_ARRAY),
        src_conn,
        nsdfg_node,
        GPU_STREAM_ARRAY,
        memlet,
    )


def wire_stream_connectors(sdfg: SDFG, assignments: dict[Node, int], num_streams: int | None = None):
    """Connects each consumer to ``gpu_streams[i]``: a chain per stream, through host scopes."""
    if num_streams is None:
        num_streams = max(assignments.values(), default=-1) + 1
    for sub_sdfg in sdfg.all_sdfgs_recursive():
        if is_inside_gpu_device_kernel(sub_sdfg):
            continue
        for state in sub_sdfg.states():
            connect_streams_in_state(state, assignments, num_streams)


def connect_streams_in_state(state: SDFGState, assignments: dict[Node, int], num_streams: int | None = None):
    """Chains the host-level stream consumers and assigned library nodes of ``state``, one chain per stream, in
    topological order."""
    if num_streams is None:
        num_streams = max(assignments.values(), default=-1) + 1
    topo_index: dict[Node, int] = {
        n: i for i, n in enumerate(dfs_topological_sort(state, sources=state.source_nodes()))
    }

    per_stream: dict[int, list[Node]] = defaultdict(list)
    for node in topo_index:
        stream_id = assignments.get(node)
        if stream_id is None:
            continue  # on no stream: issues no GPU work
        # Inside a kernel: on the kernel's stream already
        if any(enclosing_map_chain(state, node, kernel) for kernel in dtypes.GPU_KERNEL_SCHEDULES):
            continue
        if is_gpu_stream_consumer(node, state.sdfg, state) or isinstance(node, nodes.LibraryNode):
            per_stream[stream_id].append(node)

    for stream_id, stream_users in per_stream.items():
        stream_users.sort(key=lambda n: topo_index[n])
        build_chain(state, stream_id, stream_users, num_streams)


def build_chain(state: SDFGState, stream_id: int, stream_users: list[Node], num_streams: int = 1):
    """Connect the consumers of stream ``stream_id``, in topological order, through ``gpu_streams`` access nodes.

    Each consumer reads ``gpu_streams[stream_id]``, and its exit writes a new ``gpu_streams`` access node that the next
    consumer reads. The chain orders the consumers of one stream, so code generation issues them in that order.
    """
    accessed_slot = f"{GPU_STREAM_ARRAY}[{stream_id}]"
    # The ``gpu_streams`` access node the previous consumer wrote; ``None`` before the first consumer
    prev_access: nodes.AccessNode | None = None

    for node in stream_users:
        entry, exit_ = entry_exit(state, node)
        in_conn = STREAM_CONNECTOR

        if has_stream_connector(entry):
            continue  # already wired, e.g., the stream an expanded library node passed down

        entry.add_in_connector(in_conn, dtypes.gpuStream_t)

        scope_chain = enclosing_host_scopes(state, entry)
        if scope_chain:
            thread_stream_through_seq_scope(state, scope_chain, entry, in_conn, accessed_slot, num_streams)
            continue

        prev_access = link_top_level_consumer(state, entry, exit_, in_conn, accessed_slot, prev_access)


def link_top_level_consumer(
    state: SDFGState,
    entry: Node,
    exit_: Node,
    in_conn: str,
    accessed_slot: str,
    prev_access: nodes.AccessNode | None,
) -> nodes.AccessNode:
    """Feeds ``entry`` from ``prev_access``; returns the ``gpu_streams`` node its exit writes for the next one."""
    if prev_access is None:
        prev_access = state.add_access(GPU_STREAM_ARRAY)
    state.add_edge(prev_access, None, entry, in_conn, dace.Memlet(accessed_slot))
    next_access = state.add_access(GPU_STREAM_ARRAY)
    state.add_nedge(exit_, next_access, Memlet())
    return next_access


def thread_stream_through_seq_scope(
    state: SDFGState,
    scope_chain: list[nodes.EntryNode],
    target: Node,
    target_conn: str,
    accessed_slot: str,
    num_streams: int = 1,
):
    """Threads ``gpu_streams`` through the host scopes of ``scope_chain``, outermost first, into ``target``; a scope
    already threaded is reused."""
    in_conn = f"IN_{STREAM_CONNECTOR}"
    out_conn = f"OUT_{STREAM_CONNECTOR}"
    outer_memlet = f"{GPU_STREAM_ARRAY}[0:{num_streams}]" if num_streams > 1 else accessed_slot
    outermost = scope_chain[0]
    outermost.add_in_connector(in_conn)
    outermost.add_out_connector(out_conn)
    if not any(e.dst_conn == in_conn for e in state.in_edges(outermost)):
        state.add_edge(state.add_access(GPU_STREAM_ARRAY), None, outermost, in_conn, Memlet(outer_memlet))
    for outer, inner in zip(scope_chain, scope_chain[1:]):
        inner.add_in_connector(in_conn)
        inner.add_out_connector(out_conn)
        if not any(e.dst_conn == in_conn for e in state.in_edges(inner)):
            state.add_edge(outer, out_conn, inner, in_conn, Memlet(outer_memlet))
    state.add_edge(scope_chain[-1], out_conn, target, target_conn, Memlet(accessed_slot))


def entry_exit(state: SDFGState, node: Node) -> tuple[Node, Node]:
    """The scope entry and exit of ``node``; a node that is not a map entry is both."""
    if isinstance(node, nodes.MapEntry):
        return node, state.exit_node(node)
    return node, node
