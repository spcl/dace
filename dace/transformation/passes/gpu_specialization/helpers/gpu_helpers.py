# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared utilities of the GPU-specialization passes."""

from enum import Flag
from functools import reduce
from operator import or_

from ordered_set import OrderedSet

from dace import data, dtypes
from dace import graphlib as nx
from dace.libraries.standard.helper import CURRENT_STREAM_NAME, GPU_RESIDENT_STORAGES
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.scope import is_devicelevel_gpu, is_in_scope
from dace.sdfg.state import AbstractControlFlowRegion
from dace.sdfg.utils import reference_targets

#: The stream connector: the legacy codegen's ambient stream name, which expanded code uses under both codegens
STREAM_CONNECTOR = CURRENT_STREAM_NAME


#: The array of the GPU streams of an SDFG
GPU_STREAM_ARRAY = "gpu_streams"


def is_stream_wiring_applied(sdfg: SDFG) -> bool:
    """Whether ``sdfg`` has ``gpu_streams``, which :class:`GPUStreamWiring` adds."""
    return GPU_STREAM_ARRAY in sdfg.arrays


def enclosing_host_scopes(state: SDFGState, node: nodes.Node) -> list[nodes.EntryNode]:
    """Outermost-first chain of the non-GPU-kernel scopes enclosing ``node`` in ``state``."""
    scope = state.scope_dict()
    chain = []
    entry = scope[node]
    while entry is not None:
        if not (isinstance(entry, nodes.MapEntry) and entry.map.schedule in dtypes.GPU_KERNEL_SCHEDULES):
            chain.append(entry)
        entry = scope[entry]
    return chain[::-1]


def enclosing_map_chain(state: SDFGState, node: nodes.Node, schedule: dtypes.ScheduleType) -> list[nodes.MapEntry]:
    """Outermost-first chain of the ``schedule`` maps enclosing ``node`` in ``state``."""
    scope = state.scope_dict()
    chain = []
    entry = scope[node]
    while entry is not None:
        if isinstance(entry, nodes.MapEntry) and entry.map.schedule == schedule:
            chain.append(entry)
        entry = scope[entry]
    return chain[::-1]


def is_inside_gpu_device_kernel(sub_sdfg: SDFG) -> bool:
    """Whether ``sub_sdfg`` is, transitively, the body of a GPU_Device map."""
    return is_in_scope(
        sub_sdfg.parent_sdfg, sub_sdfg.parent, sub_sdfg.parent_nsdfg_node, [dtypes.ScheduleType.GPU_Device]
    )


def in_scope_of(state: SDFGState, node: nodes.Node, schedules) -> bool:
    """Whether ``node`` is, or is enclosed by, a map with one of ``schedules``, across nested SDFGs."""
    if isinstance(node, nodes.MapEntry) and node.map.schedule in schedules:
        return True
    return is_in_scope(state.sdfg, state, node, schedules)


def weakly_connected_node_sets(graph) -> list[OrderedSet]:
    """Weakly connected components of ``graph``, in node order."""

    order = {node: index for index, node in enumerate(graph.nodes())}
    components = [sorted(c, key=order.__getitem__) for c in nx.weakly_connected_components(graph.nx)]
    return [OrderedSet(c) for c in sorted(components, key=lambda c: order[c[0]])]


def is_gpu_copy_or_fill_libnode(node, sdfg: SDFG, state: SDFGState) -> bool:
    """``CopyLibraryNode`` / ``FillLibraryNode`` whose storage involves GPU memory."""

    if isinstance(node, CopyLibraryNode):
        return (
            node.src_storage(state) in dtypes.GPU_KERNEL_ACCESSIBLE_STORAGES
            or node.dst_storage(state) in dtypes.GPU_KERNEL_ACCESSIBLE_STORAGES
        )
    if isinstance(node, FillLibraryNode):
        return any(
            not e.data.is_empty() and sdfg.arrays[e.data.data].storage in dtypes.GPU_KERNEL_ACCESSIBLE_STORAGES
            for e in state.out_edges(node)
        )
    return False


def is_gpu_stream_consumer(node, sdfg: SDFG, state: SDFGState) -> bool:
    """A kernel entry, a GPU copy or fill library node, a library node on GPU arrays, or a lowered runtime-call
    tasklet."""
    return (
        (isinstance(node, nodes.MapEntry) and node.map.schedule in dtypes.GPU_KERNEL_SCHEDULES)
        or is_gpu_copy_or_fill_libnode(node, sdfg, state)
        or is_gpu_array_libnode(node, sdfg, state)
        or is_already_lowered_gpu_runtime_call(node)
    )


def is_gpu_array_libnode(node, sdfg: SDFG, state: SDFGState) -> bool:
    """Whether a host-level library node computes on GPU arrays, so it needs a stream.

    Scalars are passed by value and may stay on the host (e.g., ``alpha``). Array operands are all ``GPU_Global`` or
    all host memory; a mix needs an explicit copy first. Copy and fill nodes, which move data between the two, are
    handled by :func:`is_gpu_copy_or_fill_libnode`.
    """
    if not isinstance(node, nodes.LibraryNode) or isinstance(node, (CopyLibraryNode, FillLibraryNode)):
        return False
    if is_devicelevel_gpu(sdfg, state, node):
        return False  # runs on its kernel's stream
    arrays = OrderedSet(e.data.data for e in state.all_edges(node) if not e.data.is_empty())
    # Scalars and length-1 arrays (e.g. Fortran/BLAS scale or result descriptors) are scalar-like host parameters.
    descs = {
        name: sdfg.arrays[name]
        for name in arrays
        if not (
            isinstance(sdfg.arrays[name], data.Scalar)
            or (isinstance(sdfg.arrays[name], data.Array) and sdfg.arrays[name].total_size == 1)
        )
    }
    on_gpu = [n for n, d in descs.items() if d.storage == dtypes.StorageType.GPU_Global]
    on_host = [n for n, d in descs.items() if d.storage not in dtypes.GPU_KERNEL_ACCESSIBLE_STORAGES]
    if on_gpu and on_host:
        raise NotImplementedError(
            f"Cannot schedule GPU kernels and streams: library node {node.label} mixes host arrays {on_host} and "
            f"GPU arrays {on_gpu}; insert explicit copies first"
        )
    return bool(on_gpu)


def is_already_lowered_gpu_runtime_call(node) -> bool:
    """A tasklet issuing a stream-bound runtime call: a ``gpuStream_t`` in-connector or :data:`STREAM_CONNECTOR` in its
    body."""
    return isinstance(node, nodes.Tasklet) and (has_stream_connector(node) or STREAM_CONNECTOR in node.code.as_string)


def is_gpu_relevant_node(node, sdfg: SDFG, state: SDFGState) -> bool:
    """Nodes implying the enclosing component involves GPU work: the stream consumers plus the
    AccessNodes of ``GPU_Global`` arrays."""
    if is_gpu_stream_consumer(node, sdfg, state):
        return True
    if isinstance(node, nodes.AccessNode):
        return sdfg.arrays[node.data].storage == dtypes.StorageType.GPU_Global
    return False


def has_stream_connector(node) -> bool:
    """Whether ``node`` carries an in-connector typed ``gpuStream_t``, whatever its name."""
    return dtypes.gpuStream_t in node.in_connectors.values()


def find_inner_gpu_consumers(sdfg: SDFG):
    """Yield ``(node, sdfg, state)`` for every GPU stream consumer in ``sdfg`` and its nested SDFGs."""
    for nsdfg in sdfg.all_sdfgs_recursive():
        for state in nsdfg.states():
            for node in state.nodes():
                if is_gpu_stream_consumer(node, nsdfg, state):
                    yield node, nsdfg, state


def persisted_stream_assignments(sdfg: SDFG) -> dict[nodes.Node, int]:
    """Every ``Node.gpu_stream_id`` set across the hierarchy; the per-node property is the durable record."""
    return {
        n: n.gpu_stream_id
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.Node) and n.gpu_stream_id is not None
    }


class NodeKind(Flag):
    """Where a node, state or control-flow block computes.

    :class:`AutoGPUStreamScheduler` needs a sync only where host work follows GPU work, so it classifies every root
    block. :func:`fold_kinds` combines the kinds of a block's parts: ``NEUTRAL`` parts are ignored, ``GPU`` with
    ``CPU`` gives ``MIXED``.
    """

    #: Computes nothing itself (an access node, a scope exit, break / continue / return): it takes the kind of what
    #: surrounds it, so it never forces a sync
    NEUTRAL = 0
    #: Issues GPU work: a kernel, a GPU copy or fill, or a library node on GPU arrays. Host work after it must wait for
    #: its stream
    GPU = 1
    #: Runs on the host only
    CPU = 2
    #: Holds both GPU and host work. :class:`SplitStateByGPUClass` splits such states into single-kind ones; a root
    #: block still ``MIXED`` after it waits inside itself, by the per-state rule
    MIXED = GPU | CPU


def fold_kinds(kinds) -> NodeKind:
    """The one non-neutral kind of ``kinds``, ``MIXED`` if there are two, else ``NEUTRAL``."""
    return reduce(or_, kinds, NodeKind.NEUTRAL)


def classify_node(node, sdfg: SDFG, state: SDFGState) -> NodeKind:
    """Where a top-level node computes; host scopes and nested SDFGs fold over their contents."""
    if isinstance(node, (nodes.AccessNode, nodes.MapExit, nodes.ConsumeExit)):
        return NodeKind.NEUTRAL
    if isinstance(node, (nodes.Tasklet, nodes.LibraryNode)):
        on_gpu = is_devicelevel_gpu(sdfg, state, node) or is_gpu_stream_consumer(node, sdfg, state)
        return NodeKind.GPU if on_gpu else NodeKind.CPU
    if isinstance(node, (nodes.MapEntry, nodes.ConsumeEntry)):
        scope_descriptor = node.map if isinstance(node, nodes.MapEntry) else node.consume
        if scope_descriptor.schedule in dtypes.GPU_KERNEL_SCHEDULES:
            return NodeKind.GPU
        # Direct children only: a nested scope folds over its own body
        return fold_kinds(classify_node(child, sdfg, state) for child in state.scope_children()[node])
    if isinstance(node, nodes.NestedSDFG):
        if is_inside_gpu_device_kernel(node.sdfg):
            return NodeKind.GPU
        return classify_sdfg(node.sdfg)
    raise NotImplementedError(
        f"Cannot schedule GPU kernels and streams: unknown node type {type(node).__name__} ({node})"
    )


def classify_state_top_level(state: SDFGState) -> NodeKind:
    """Where ``state`` computes, folded over its top-level nodes (each scope folds over its own body)."""
    sdfg = state.sdfg
    kind = fold_kinds(classify_node(n, sdfg, state) for n in state.nodes())
    # Nothing waits between two nodes of a GPU state
    return NodeKind.MIXED if kind == NodeKind.GPU and nested_host_work_shares_data(state) else kind


def classify_sdfg(sdfg: SDFG) -> NodeKind:
    """Where ``sdfg`` computes, folded over all its states. Host and GPU work in states of their own is scheduled inside
    ``sdfg``, on its own edges, so its parent only sees the GPU work it leaves running."""
    # Control-flow code (loop and branch conditions) runs on the host but counts as neutral
    kinds = [classify_state_top_level(state) for state in sdfg.states()]
    if NodeKind.GPU not in kinds or NodeKind.MIXED in kinds:
        return fold_kinds(kinds)
    # The level waits at its end for the scratch it frees there, but nothing waits where one of its parts ends
    lifetimes = {sdfg.arrays[name].lifetime for name in host_scratch_of_kernels(sdfg)}
    return (
        NodeKind.MIXED
        if any(not (l.is_automatic or l == dtypes.AllocationLifetime.SDFG) for l in lifetimes)
        else NodeKind.GPU
    )


def with_referenced(sdfg: SDFG, names) -> OrderedSet[str]:
    """``names`` and every container that an access through one of them may reach, for the references among them."""
    targets = reference_targets(sdfg)
    reached = OrderedSet(names)
    pending = list(reached)
    while pending:
        for target in sorted(targets.get(pending.pop(), ())):
            if target not in reached:
                reached.add(target)
                pending.append(target)
    return reached


def block_host_reads_and_writes(block, sdfg: SDFG) -> tuple[OrderedSet[str], OrderedSet[str]]:
    """Arrays read or written by host code inside ``block`` (non-GPU states, interstate edges, and meta headers)."""
    if isinstance(block, SDFGState):
        if classify_state_top_level(block) == NodeKind.GPU:
            return nested_host_reads_and_writes(block)
        rs, ws = block.read_and_write_sets()
        return with_referenced(sdfg, rs), with_referenced(sdfg, ws)
    if isinstance(block, AbstractControlFlowRegion):
        reads: OrderedSet[str] = OrderedSet()
        writes: OrderedSet[str] = OrderedSet()
        arrays = sdfg.arrays.keys()
        for sub in [block, *block.all_control_flow_regions(recursive=True)]:
            if sub.sdfg is not sdfg:
                continue
            for code in sub.get_meta_codeblocks():
                reads |= {str(sym) for sym in code.get_free_symbols()} & arrays
            for edge in sub.edges():
                reads |= edge.data.read_symbols() & arrays
        for state in block.states():
            rs, ws = block_host_reads_and_writes(state, sdfg)
            reads |= rs
            writes |= ws
        return with_referenced(sdfg, reads), writes
    return OrderedSet(), OrderedSet()


def nested_host_reads_and_writes(state: SDFGState) -> tuple[OrderedSet[str], OrderedSet[str]]:
    """Arrays of ``state`` that host work of the host-level SDFGs nested in it reads or writes."""
    reads: OrderedSet[str] = OrderedSet()
    writes: OrderedSet[str] = OrderedSet()
    for node in state.nodes():
        if isinstance(node, nodes.NestedSDFG) and not is_inside_gpu_device_kernel(node.sdfg):
            node_reads, node_writes = nested_host_accesses(state, node)
            reads |= node_reads
            writes |= node_writes
    return reads, writes


def nested_host_accesses(state: SDFGState, node: nodes.NestedSDFG) -> tuple[OrderedSet[str], OrderedSet[str]]:
    """Arrays of ``state`` that host work in the host-level nested SDFG ``node`` reads or writes."""
    reads, writes = block_host_reads_and_writes(node.sdfg, node.sdfg)
    return (
        OrderedSet(e.data.data for e in state.in_edges(node) if e.dst_conn in reads),
        OrderedSet(e.data.data for e in state.out_edges(node) if e.src_conn in writes),
    )


def host_scratch_of_kernels(level: SDFG) -> OrderedSet[str]:
    """Transients of ``level`` in memory the host frees (a pinned or heap buffer) that GPU states of ``level`` read or
    write, but those that live as long as the program. Device memory is freed in stream order, or by a call that waits."""
    accessed: OrderedSet[str] = OrderedSet()
    for state in level.states():
        if classify_state_top_level(state) == NodeKind.GPU:
            reads, writes = state.read_and_write_sets()
            # A kernel takes a host scalar by value when it is launched
            accessed |= writes | {name for name in reads if not isinstance(level.arrays[name], data.Scalar)}
    accessed = with_referenced(level, accessed)
    lasting = (
        dtypes.AllocationLifetime.Persistent,
        dtypes.AllocationLifetime.Global,
        dtypes.AllocationLifetime.External,
    )
    return OrderedSet(
        name
        for name in accessed & level.arrays.keys()
        if level.arrays[name].transient
        and not isinstance(level.arrays[name], (data.View, data.Reference))
        and level.arrays[name].storage not in GPU_RESIDENT_STORAGES
        and level.arrays[name].lifetime not in lasting
        and level.arrays[name].dtype != dtypes.gpuStream_t
    )


def nested_host_work_shares_data(state: SDFGState) -> bool:
    """Whether host work of a host-level SDFG nested in ``state`` has a data hazard that no wait on an edge resolves:
    with another node of ``state``, or with GPU work of its own SDFG that knows the same array by another name."""
    for node in state.nodes():
        if not isinstance(node, nodes.NestedSDFG) or is_inside_gpu_device_kernel(node.sdfg):
            continue
        reads, writes = nested_host_accesses(state, node)
        if not reads and not writes:
            continue
        names: dict[str, set[str]] = {}
        for edge in state.all_edges(node):
            if not edge.data.is_empty():
                names.setdefault(edge.data.data, set()).add(edge.dst_conn if edge.dst is node else edge.src_conn)
        if any(len(connectors) > 1 and name in reads | writes for name, connectors in names.items()):
            return True
        own = {hop for edge in state.all_edges(node) for hop in state.memlet_path(edge)}
        for edge in state.edges():
            written = isinstance(edge.dst, nodes.AccessNode)
            if edge not in own and (edge.data.data in writes or (written and edge.data.data in reads)):
                return True
    return False
