# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Shared utilities of the GPU-specialization passes."""

from enum import Enum

import networkx as nx
from ordered_set import OrderedSet

from dace import data, dtypes
from dace.libraries.standard.helper import CURRENT_STREAM_NAME
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.scope import is_devicelevel_gpu, is_in_scope
from dace.transformation.helpers import get_parent_maps

#: The stream connector: the legacy codegen's ambient stream name, which expanded code uses under both codegens
STREAM_CONNECTOR = CURRENT_STREAM_NAME


#: The array of the GPU streams of an SDFG
GPU_STREAM_ARRAY = "gpu_streams"


def is_stream_wiring_applied(sdfg: SDFG) -> bool:
    """Whether ``sdfg`` has ``gpu_streams``, which :class:`GPUStreamWiring` adds."""
    return GPU_STREAM_ARRAY in sdfg.arrays


def enclosing_map_chain(state: SDFGState, node: nodes.Node, schedule: dtypes.ScheduleType) -> list[nodes.MapEntry]:
    """Outermost-first chain of the ``schedule`` maps enclosing ``node`` in ``state``."""
    return [
        entry
        for entry, entry_state in reversed(get_parent_maps(state, node))
        if entry_state is state and isinstance(entry, nodes.MapEntry) and entry.map.schedule == schedule
    ]


def innermost_enclosing_map(state: SDFGState, node: nodes.Node, schedule: dtypes.ScheduleType) -> nodes.MapEntry | None:
    """Innermost ``MapEntry`` with ``schedule`` enclosing ``node``, or None."""
    chain = enclosing_map_chain(state, node, schedule)
    return chain[-1] if chain else None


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
        for e in state.out_edges(node):
            if e.data and e.data.data and sdfg.arrays[e.data.data].storage in dtypes.GPU_KERNEL_ACCESSIBLE_STORAGES:
                return True
    return False


def is_gpu_kernel_launcher(node) -> bool:
    """True for a ``GPU_Device`` or ``GPU_Persistent`` kernel entry, which binds the stream handle on entry."""
    return isinstance(node, nodes.MapEntry) and node.map.schedule in dtypes.GPU_KERNEL_SCHEDULES


def is_gpu_stream_consumer(node, sdfg: SDFG, state: SDFGState) -> bool:
    """A kernel entry, a GPU copy or fill library node, a library node on GPU arrays, or a lowered runtime-call
    tasklet."""
    return (
        is_gpu_kernel_launcher(node)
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
    descs = {name: sdfg.arrays[name] for name in arrays if not isinstance(sdfg.arrays[name], data.Scalar)}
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
    if not isinstance(node, nodes.Tasklet):
        return False
    if has_stream_connector(node):
        return True
    return STREAM_CONNECTOR in node.code.as_string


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
    return any(t is not None and t == dtypes.gpuStream_t for t in node.in_connectors.values())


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


class NodeKind(Enum):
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
    MIXED = 3


def fold_kinds(kinds) -> NodeKind:
    """The one non-neutral kind of ``kinds``, ``MIXED`` if there are two, else ``NEUTRAL``."""
    has_gpu = has_cpu = mixed = False
    for k in kinds:
        if k == NodeKind.MIXED:
            mixed = True
        elif k == NodeKind.GPU:
            has_gpu = True
        elif k == NodeKind.CPU:
            has_cpu = True
    if mixed or (has_gpu and has_cpu):
        return NodeKind.MIXED
    if has_gpu:
        return NodeKind.GPU
    if has_cpu:
        return NodeKind.CPU
    return NodeKind.NEUTRAL


def classify_node(node, sdfg: SDFG, state: SDFGState) -> NodeKind:
    """Where a top-level node computes; host scopes and nested SDFGs fold over their contents."""
    if isinstance(node, (nodes.AccessNode, nodes.MapExit, nodes.ConsumeExit)):
        return NodeKind.NEUTRAL
    if isinstance(node, nodes.Tasklet):
        if is_devicelevel_gpu(sdfg, state, node) or is_already_lowered_gpu_runtime_call(node):
            return NodeKind.GPU
        return NodeKind.CPU
    if isinstance(node, nodes.LibraryNode):
        if is_devicelevel_gpu(sdfg, state, node) or is_gpu_stream_consumer(node, sdfg, state):
            return NodeKind.GPU
        return NodeKind.CPU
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
    return fold_kinds(classify_node(n, sdfg, state) for n in state.nodes())


def classify_sdfg(sdfg: SDFG) -> NodeKind:
    """Where ``sdfg`` computes, folded over all its states."""
    # Control-flow code (loop and branch conditions) runs on the host but counts as neutral
    return fold_kinds(classify_state_top_level(state) for state in sdfg.states())


def stream_unaware_gpu_callbacks(top_sdfg: SDFG) -> list[tuple[SDFGState, nodes.Tasklet, OrderedSet]]:
    """Host callbacks that touch ``GPU_Global`` data without naming ``__dace_current_stream``, with that data."""
    found = []
    for sd in top_sdfg.all_sdfgs_recursive():
        for state in sd.states():
            for node in state.nodes():
                if not (isinstance(node, nodes.Tasklet) and node.side_effects) or is_devicelevel_gpu(sd, state, node):
                    continue
                touched = OrderedSet(
                    e.data.data
                    for e in state.all_edges(node)
                    if not e.data.is_empty() and sd.arrays[e.data.data].storage == dtypes.StorageType.GPU_Global
                )
                if touched and "__dace_current_stream" not in node.code.as_string:
                    found.append((state, node, touched))
    return found
