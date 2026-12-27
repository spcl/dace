# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The block-private lowerings of a :class:`~dace.libraries.standard.nodes.scatter_reduce.ScatterReduce` body.

The body is a GPU kernel whose map exit folds into a scatter target with a WCR::

    GPU_Device map (blocks):
        GPU_ThreadBlock map: copy[:] = identity            # the block's threads together
        __syncthreads()
        GPU_ThreadBlock map (the lanes): copy[...] (op)= v # the kernel's own writes, redirected
        __syncthreads()
        GPU_ThreadBlock map: A[:] (op)= copy[:]            # one atomic per element

The copy is a ``GPU_Shared`` array shaped like the target, or the block's slice of a ``[blocks, *shape]`` array in
global memory, for which the kernel is grid-strided first: a grid of at most the blocks the device holds resident, each
walking many iterations. A symbolic extent is sized at its capacity: the node's implementation is only chosen when the
extent fits.
"""

import copy
import math
from dataclasses import dataclass

from dace import SDFG, Memlet, dtypes, subsets, symbolic
from dace.codegen.common import gpu_warp_size
from dace.frontend import operations
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import SDFGState
from dace.transformation.dataflow.gpu_grid_stride_tiling import GPUGridStridedTiling
from dace.transformation.passes.analysis import scatter_privatization
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR
from dace.transformation.passes.gpu_specialization.grid_stride_kernels import (
    as_int,
    propagate_inside_scopes,
    strip_mined_pair,
    thread_block_child,
)
from dace.transformation.passes.gpu_specialization.resident_blocks import device_limits
from dace.transformation.passes.gpu_specialization.stage_thread_block_data import static_bound


@dataclass
class KernelShape:
    """A kernel of a scatter body: its device map, the thread-block map of its lanes, and the threads of a block."""

    state: SDFGState
    entry: nodes.MapEntry
    lanes: nodes.MapEntry
    dims: tuple[int, int, int]
    #: Whether the kernel already is a device-sized grid of blocks each walking the iteration space
    strided: bool

    @property
    def threads(self) -> int:
        return math.prod(self.dims)


def find_kernel(body: SDFG) -> tuple[SDFGState, nodes.MapEntry]:
    """The one ``GPU_Device`` map of ``body`` and its state."""
    kernels = [
        (state, node)
        for node, state in body.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_Device
    ]
    if len(kernels) != 1:
        raise ValueError(f"A scatter body holds one GPU_Device map, not {len(kernels)}")
    return kernels[0]


def block_dimensions(state: SDFGState, kernel: nodes.MapEntry) -> tuple[int, int, int] | None:
    """The threads of a block of ``kernel`` per axis when they are compile-time constants, else ``None``."""
    # The analysis imports the code generators, which import the pipeline that runs the passes of this module
    from dace.transformation.passes.analysis.infer_gpu_grid_and_block_size import InferGPUGridAndBlockSize

    dims = InferGPUGridAndBlockSize().infer_gpu_block_size(state, kernel)
    if dims is None:
        return None
    ints = [as_int(dim) for dim in dims]
    return None if None in ints else (ints[0], ints[1], ints[2])


def kernel_shape(state: SDFGState, entry: nodes.MapEntry) -> KernelShape | None:
    """The shape of the kernel ``entry``: a strip-mined or an already grid-strided pair of maps with block dimensions
    known at compile time, else ``None``."""
    lanes = strip_mined_pair(state, entry)
    strided = lanes is None
    if strided:
        lanes = thread_block_child(state, entry)
    dims = None if lanes is None else block_dimensions(state, entry)
    return None if lanes is None or dims is None else KernelShape(state, entry, lanes, dims, strided)


def tiling_options(shape: KernelShape) -> dict[str, int]:
    """The options of the grid-stride tiling of ``shape`` to the blocks the device holds resident."""
    return {"max_grid_dim": device_limits().resident_blocks(shape.threads), "block_dim": shape.threads}


def tiling_match(shape: KernelShape) -> dict[str, nodes.MapEntry]:
    return {"outer_map_entry": shape.entry, "inner_map_entry": shape.lanes}


def global_unsupported(shape: KernelShape) -> str | None:
    """Why the kernel of ``shape`` cannot take a slice of a global buffer per block, or ``None``."""
    if shape.strided:
        if static_bound(shape.entry.map.range.num_elements()) is None:
            return "the grid of the kernel has no constant bound"
        return None
    if not GPUGridStridedTiling.can_be_applied_to(
        shape.state.sdfg, options=tiling_options(shape), **tiling_match(shape)
    ):
        return "the kernel cannot be grid-strided"
    return None


def written_tree(state: SDFGState, edge: MultiConnectorEdge) -> list[MultiConnectorEdge]:
    """``edge``, an edge out of a scope exit, and every edge that feeds it from inside the scope."""
    tree = [edge]
    if isinstance(edge.src, nodes.ExitNode) and edge.src_conn is not None:
        for inner in state.in_edges_by_connector(edge.src, "IN_" + edge.src_conn[len("OUT_") :]):
            tree += written_tree(state, inner)
    return tree


def block_index(kernel: nodes.MapEntry) -> symbolic.SymbolicType:
    """The flat index of a block among the iterations of the kernel's map."""
    index: symbolic.SymbolicType = 0
    for param, (begin, end, step) in zip(kernel.map.params, kernel.map.range):
        begin, end = symbolic.symstr(begin), symbolic.symstr(end)
        count = symbolic.pystr_to_symbolic(f"int_ceil(({end}) - ({begin}) + 1, {step})")
        index = index * count + symbolic.pystr_to_symbolic(f"int_floor({param} - ({begin}), {step})")
    return index


def warp_index(lanes: nodes.MapEntry, dims: tuple[int, int, int]) -> symbolic.SymbolicType:
    """The warp of a block a lane of the thread-block map ``lanes``, of ``dims`` threads per axis, runs in. The last
    parameter is the fastest axis (``x``)."""
    flat, stride = 0, 1
    for param, (begin, unused_end, step), extent in zip(reversed(lanes.map.params), reversed(lanes.map.range), dims):
        offset = symbolic.pystr_to_symbolic(param) - begin
        flat += stride * (offset if step == 1 else symbolic.int_floor(offset, step))
        stride *= extent
    return symbolic.int_floor(flat, gpu_warp_size())


def thread_map(
    state: SDFGState, label: str, dims: tuple[int, int, int]
) -> tuple[nodes.MapEntry, nodes.MapExit, symbolic.SymbolicType]:
    """A ``GPU_ThreadBlock`` map spanning exactly the threads of a block, and the flat thread index it defines."""
    axes = max(axis for axis, extent in enumerate(dims) if extent > 1) + 1 if any(d > 1 for d in dims) else 1
    names = [f"{label}_{'xyz'[axis]}" for axis in range(axes)]
    entry, exit_node = state.add_map(
        label,
        {names[axis]: f"0:{dims[axis]}" for axis in reversed(range(axes))},
        schedule=dtypes.ScheduleType.GPU_ThreadBlock,
    )
    flat = names[axes - 1]
    for axis in reversed(range(axes - 1)):
        flat = f"({names[axis]} + {dims[axis]} * {flat})"
    return entry, exit_node, flat


def element_subset(k: str, desc, lead: list) -> subsets.Range:
    """The subset of the element the flat index ``k`` names in ``desc``, after the ``lead`` indices."""
    total = desc.total_size
    index = []
    for extent, stride in zip(desc.shape, desc.strides):
        cell = f"int_floor({k}, {stride})"
        index.append(symbolic.pystr_to_symbolic(cell if extent * stride == total else f"({cell}) % ({extent})"))
    return subsets.Range([(i, i, 1) for i in lead + index])


def elementwise(
    state: SDFGState, label: str, dims: tuple[int, int, int], total: symbolic.SymbolicType
) -> tuple[nodes.MapEntry, nodes.MapExit, nodes.MapEntry, nodes.MapExit, str]:
    """The two nested maps of a block-collective loop over ``total`` elements: the threads of the block, and each
    thread's strided walk, whose parameter is returned."""
    block, block_exit, tid = thread_map(state, label, dims)
    walk_param = f"{label}_k"
    walk, walk_exit = state.add_map(
        f"{label}_walk",
        {walk_param: f"{tid}:{symbolic.symstr(total)}:{math.prod(dims)}"},
        schedule=dtypes.ScheduleType.Sequential,
    )
    state.add_nedge(block, walk, Memlet())
    return block, block_exit, walk, walk_exit, walk_param


def add_copy(sdfg: SDFG, name: str, slices: int | None, per_warp: bool = False) -> str:
    """The block-private copy of the target ``name``: in shared memory, a ``[slices, *shape]`` global buffer, which
    is an argument of the kernel (:func:`hoist_buffer` allocates it), or with ``per_warp`` a ``[slices, *shape]``
    shared buffer of one slice per warp. A symbolic extent is capped: the node's implementation is only chosen when
    the target fits the capacity."""
    desc = sdfg.arrays[name]
    elements = desc.total_size
    if symbolic.issymbolic(elements, sdfg.constants):
        if slices is None:
            elements = scatter_privatization.SHARED_PRIVATE_ELEMENTS
        elif per_warp:
            elements = scatter_privatization.SHARED_PRIVATE_ELEMENTS // slices
        else:
            elements = scatter_privatization.GLOBAL_PRIVATE_ELEMENTS
    if per_warp:
        return sdfg.add_array(
            f"{name}_warp_private",
            [slices, *desc.shape],
            desc.dtype,
            strides=[elements, *desc.strides],
            total_size=slices * elements,
            storage=dtypes.StorageType.GPU_Shared,
            transient=True,
            lifetime=dtypes.AllocationLifetime.Automatic,
            find_new_name=True,
        )[0]
    if slices is None:
        return sdfg.add_array(
            f"{name}_block_private",
            desc.shape,
            desc.dtype,
            strides=desc.strides,
            total_size=elements,
            storage=dtypes.StorageType.GPU_Shared,
            transient=True,
            lifetime=dtypes.AllocationLifetime.Automatic,
            find_new_name=True,
        )[0]
    return sdfg.add_array(
        f"{name}_block_private",
        [slices, *desc.shape],
        desc.dtype,
        strides=[elements, *desc.strides],
        total_size=slices * elements,
        storage=dtypes.StorageType.GPU_Global,
        find_new_name=True,
    )[0]


def lower(shape: KernelShape, name: str, slices: int | None, per_warp: bool = False) -> str:
    """Rewrite the kernel to fold the writes of its lanes to ``name`` into a copy per block, or per warp of a block,
    committed at the end.

    :param slices: Blocks of the kernel for a buffer in global memory, warps of a block with ``per_warp``, ``None`` for
                   one copy per block in shared memory.
    :returns: The private array.
    """
    state, kernel, lanes, dims = shape.state, shape.entry, shape.lanes, shape.dims
    sdfg = state.sdfg
    desc = sdfg.arrays[name]
    total = desc.total_size
    lanes_exit, kernel_exit = state.exit_node(lanes), state.exit_node(kernel)
    writes = [e for e in state.out_edges(lanes_exit) if e.data.data == name]
    wcr = writes[0].data.wcr
    redtype = operations.detect_reduction_type(wcr)
    buffer = add_copy(sdfg, name, slices, per_warp)
    lead = [] if slices is None else [warp_index(lanes, dims) if per_warp else block_index(kernel)]
    storage = dtypes.StorageType.GPU_Shared if per_warp else dtypes.StorageType.GPU_Global
    # A block fills and commits the slice of every warp when they share the buffer, else only its own slice. The walk
    # covers the target's elements only: a slice of a symbolic extent is larger, at the capacity
    walked = slices * total if per_warp else total

    def walked_element(k: str) -> subsets.Range:
        if not per_warp:
            return element_subset(k, desc, lead)
        warp = symbolic.pystr_to_symbolic(f"int_floor({k}, {symbolic.symstr(total)})")
        return element_subset(f"(({k}) % ({symbolic.symstr(total)}))", desc, [warp])

    # The kernel's own writes fold into the buffer, a global one through a view of the block's slice, which is
    # shaped like the target so the writers (tasklets, nested SDFGs) address it as they did the target
    folded = buffer
    if slices is not None:
        folded = sdfg.add_view(
            f"{buffer}_slice",
            desc.shape,
            desc.dtype,
            strides=desc.strides,
            storage=storage,
            find_new_name=True,
        )[0]
    for edge in writes:
        for written in written_tree(state, edge):
            written.data.data = folded
    initialized = state.add_access(buffer)
    committed = state.add_access(buffer)
    init_sync = Sync("init_" + buffer, scope=SyncScope.BLOCK)
    fold_sync = Sync("fold_" + buffer, scope=SyncScope.BLOCK)
    state.add_nodes_from([init_sync, fold_sync])

    # Fill the buffer with the identity
    block, block_exit, walk, walk_exit, k = elementwise(state, f"{buffer}_init", dims, walked)
    identity = NormalizeWCR.identity_literal(dtypes.reduction_identity(desc.dtype, redtype), desc.dtype)
    fill = state.add_tasklet(f"{buffer}_identity", {}, {"__out"}, f"__out = {identity}")
    state.add_nedge(walk, fill, Memlet())
    state.add_memlet_path(
        fill,
        walk_exit,
        block_exit,
        initialized,
        src_conn="__out",
        memlet=Memlet(data=buffer, subset=walked_element(k)),
    )
    state.add_nedge(kernel, block, Memlet())
    state.add_edge(initialized, None, init_sync, None, Memlet())
    state.add_order(block_exit, init_sync)
    state.add_edge(init_sync, None, lanes, None, Memlet())

    # One atomic per element commits it
    block, block_exit, walk, walk_exit, k = elementwise(state, f"{buffer}_commit", dims, walked)
    move = state.add_tasklet(f"{buffer}_commit_move", {"__inp"}, {"__out"}, "__out = __inp")
    state.add_memlet_path(
        committed,
        block,
        walk,
        move,
        dst_conn="__inp",
        memlet=Memlet(data=buffer, subset=walked_element(k)),
    )
    (final,) = {e.dst_conn for e in writes}
    element = f"({k}) % ({symbolic.symstr(total)})" if per_warp else k
    state.add_memlet_path(
        move,
        walk_exit,
        block_exit,
        kernel_exit,
        src_conn="__out",
        dst_conn=final,
        memlet=Memlet(data=name, subset=element_subset(element, desc, []), wcr=wcr),
    )
    state.add_edge(lanes_exit, None, fold_sync, None, Memlet())
    state.add_edge(committed, None, fold_sync, None, Memlet())
    state.add_edge(fold_sync, None, block, None, Memlet())
    for edge in writes:
        if slices is None:
            state.add_edge(edge.src, edge.src_conn, committed, None, edge.data)
        elif per_warp:
            # The slice is picked by the lane's warp, so its view sits inside the thread-block map
            for written in list(state.in_edges_by_connector(lanes_exit, "IN_" + edge.src_conn[len("OUT_") :])):
                view = state.add_access(folded)
                state.add_edge(written.src, written.src_conn, view, None, written.data)
                slice_of = [(i, i, 1) for i in lead] + [(0, extent - 1, 1) for extent in desc.shape]
                state.add_edge(
                    view, None, lanes_exit, written.dst_conn, Memlet(data=buffer, subset=subsets.Range(slice_of))
                )
                state.remove_edge(written)
            whole = subsets.Range.from_array(sdfg.arrays[buffer])
            state.add_edge(edge.src, edge.src_conn, committed, None, Memlet(data=buffer, subset=whole))
        else:
            view = state.add_access(folded)
            state.add_edge(edge.src, edge.src_conn, view, None, edge.data)
            whole = [(i, i, 1) for i in lead] + [(0, extent - 1, 1) for extent in desc.shape]
            state.add_edge(view, None, committed, None, Memlet(data=buffer, subset=subsets.Range(whole)))
        state.remove_edge(edge)
    return buffer


def privatize_shared(body: SDFG, targets: list[str]) -> SDFG:
    """``body`` with each of ``targets`` folded into a copy per block in shared memory."""
    body = copy.deepcopy(body)
    shape = kernel_shape(*find_kernel(body))
    if shape is None:
        raise ValueError(f"The kernel of {body.name} has no thread-block map of known size to privatize in")
    for name in targets:
        lower(shape, name, None)
    return body


def privatize_warps(body: SDFG, targets: list[str]) -> SDFG:
    """``body`` with each of ``targets`` folded into a copy per warp of a block in shared memory."""
    body = copy.deepcopy(body)
    shape = kernel_shape(*find_kernel(body))
    if shape is None:
        raise ValueError(f"The kernel of {body.name} has no thread-block map of known size to privatize in")
    warps = -(-shape.threads // gpu_warp_size())
    for name in targets:
        lower(shape, name, warps, per_warp=True)
    return body


def privatize_global(body: SDFG, targets: list[str]) -> tuple[SDFG, list[str]]:
    """``body`` with each of ``targets`` folded into a slice per block of a global buffer, the kernel grid-strided,
    and the buffers, which are arguments of ``body``."""
    body = copy.deepcopy(body)
    shape = kernel_shape(*find_kernel(body))
    if shape is None:
        raise ValueError(f"The kernel of {body.name} has no thread-block map of known size to privatize in")
    reason = global_unsupported(shape)
    if reason is not None:
        raise NotImplementedError(f"ScatterReduce {body.name} cannot take block_private_global: {reason}")
    state = shape.state
    if shape.strided:
        slices = static_bound(shape.entry.map.range.num_elements())
        tiled = None
    else:
        options = tiling_options(shape)
        slices = options["max_grid_dim"]
        # Not one whole-SDFG propagation: only the scopes tiling changed propagate
        GPUGridStridedTiling.apply_to(body, options=options, save=False, annotate=False, **tiling_match(shape))
        # ``entry`` is now the sequential walk under the new device map's thread-block map
        lanes = state.entry_node(shape.entry)
        tiled = state.entry_node(lanes)
        shape = KernelShape(state, tiled, lanes, shape.dims, True)
    buffers = [lower(shape, name, slices) for name in targets]
    if tiled is not None:
        propagate_inside_scopes({state: [tiled]})
    return body, buffers


def hoist_buffer(body: SDFG, buffer: str, node: nodes.LibraryNode, state: SDFGState) -> None:
    """Make the argument ``buffer`` of ``body`` a persistent array of the root SDFG, so it is allocated once, and
    connect it to ``node`` through the SDFGs between: ``body`` is the expansion of ``node``, which is in ``state``."""
    chain = [state.sdfg]
    while chain[-1].parent_sdfg is not None:
        chain.append(chain[-1].parent_sdfg)
    name = buffer
    count = 0
    while any(name in level.arrays for level in chain):
        name = f"{buffer}_{count}"
        count += 1
    if name != buffer:
        body.replace(buffer, name)
    desc = body.arrays[name]
    for level in chain[:-1]:
        level.add_datadesc(name, copy.deepcopy(desc))
    root_desc = copy.deepcopy(desc)
    root_desc.transient = True
    root_desc.lifetime = dtypes.AllocationLifetime.Persistent
    chain[-1].add_datadesc(name, root_desc)
    level_state, consumer = state, node
    while True:
        # The kernel fills the buffer before it reads it: the data is an output of the node
        consumer.add_out_connector(name)
        scopes = level_state.scope_dict()
        entries = []
        entry = scopes[consumer]
        while entry is not None:
            entries.append(entry)
            entry = scopes[entry]
        level_state.add_memlet_path(
            consumer,
            *[level_state.exit_node(entry) for entry in entries],
            level_state.add_access(name),
            src_conn=name,
            memlet=Memlet.from_array(name, level_state.sdfg.arrays[name]),
        )
        parent = level_state.sdfg.parent_nsdfg_node
        if parent is None:
            return
        level_state, consumer = level_state.sdfg.parent, parent
