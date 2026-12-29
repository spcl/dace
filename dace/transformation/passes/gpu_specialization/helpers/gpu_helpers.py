# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Shared utilities of the GPU-specialization passes."""

from enum import Flag, auto

from ordered_set import OrderedSet

from dace import data, dtypes
from dace.libraries.standard.environments.cuda import CUDA
from dace.libraries.standard.helper import CURRENT_STREAM_NAME, GPU_RESIDENT_STORAGES
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.memlet import Memlet
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.scope import is_devicelevel_gpu, is_in_scope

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


class Side(Flag):
    HOST = auto()
    GPU = auto()


def operand_users(node: nodes.Node, desc: data.Data, connector: dtypes.typeclass | None, writes: bool = False) -> Side:
    """Who accesses the operand ``desc`` of a node that issues GPU work: the host when it launches the node, the queued
    work, or either.

    :param connector: The type of the connector that takes the operand.
    :param writes: Whether the node writes the operand.
    """
    if desc.storage in GPU_RESIDENT_STORAGES or isinstance(node, (CopyLibraryNode, FillLibraryNode)):
        return Side.GPU
    if isinstance(node, nodes.Tasklet):
        if CUDA.full_class_path() in node.environments:
            return Side.GPU  # An expanded copy or fill passes its operands on to the GPU runtime
        # The code of any other tasklet may use the pointer itself, or pass it on
        return Side.HOST | Side.GPU if isinstance(connector, dtypes.pointer) else Side.HOST
    # A kernel takes a host scalar, and an element of an array it cannot reach, as a value
    if desc.storage == dtypes.StorageType.CPU_Pinned and not isinstance(desc, data.Scalar):
        return Side.GPU
    if not writes:
        return Side.HOST
    return Side.GPU if isinstance(node, nodes.EntryNode) else Side.HOST | Side.GPU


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


#: What the C++ code of a tasklet calls to make the blocks of a grid, or the threads of a block, wait for each other
GRID_BARRIER_CALLS = ("this_grid().sync",)
BARRIER_CALLS = ("__syncthreads", *GRID_BARRIER_CALLS)


def calls_in_kernel(state: SDFGState, kernel: nodes.MapEntry, calls: tuple[str, ...]) -> bool:
    """Whether a C++ tasklet of ``kernel`` contains one of ``calls``."""
    return any(
        isinstance(node, nodes.Tasklet)
        and node.language == dtypes.Language.CPP
        and any(call in node.code.as_string for call in calls)
        for node, _ in state.scope_subgraph(kernel).all_nodes_recursive()
    )


def insert_sync_after(state: SDFGState, node: nodes.Node, label: str, scope: SyncScope) -> None:
    """Places a :class:`~dace.libraries.standard.nodes.sync.Sync` of ``scope`` between ``node`` and its successors."""
    successors = OrderedSet(state.successors(node))
    sync = Sync(label, scope=scope)
    state.add_node(sync)
    for successor in successors:
        state.add_nedge(sync, successor, Memlet())
    state.add_nedge(node, sync, Memlet())
