# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Turns the ``GPU_Device`` maps in persistent kernels into loops. See :class:`LowerPersistentGPUMaps`."""

from typing import Any

from ordered_set import OrderedSet

from dace import data, dtypes, nodes, subsets, symbolic
from dace.libraries.standard.environments.cuda import BlockShare
from dace.libraries.standard.nodes.compute_persistent_kernel_range import (
    RESIDENT_BLOCKS_CONNECTOR,
    ComputePersistentKernelRange,
    is_sizing_code,
)
from dace.memlet import Memlet
from dace.sdfg import SDFG, InterstateEdge, SDFGState, propagation
from dace.sdfg import utils as sdutil
from dace.sdfg.scope import is_in_scope
from dace.sdfg.state import StateSubgraphView
from dace.transformation import gpu_helpers, helpers
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.gpu_specialization.helpers.kernel_accesses import declares
from dace.transformation.passes.gpu_specialization.helpers.program_walk import UNKNOWN, Containers
from dace.transformation.passes.lower_dynamic_thread_block_maps import forward_symbols
from dace.transformation.passes.lower_nested_gpu_device_maps import has_device_map, is_gpu_device_map
from dace.transformation.passes.move_array_out_of_kernel import MoveArrayOutOfKernel, fits_registers
from dace.utils import find_new_name

#: C++ code for the linear thread index (``tid``) and the threads per block (``nthr``)
THREAD_POSITION = {
    "tid": "threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)",
    "nthr": "blockDim.x * blockDim.y * blockDim.z",
}

#: The symbol that holds the number of blocks, in the body of a persistent kernel and below
BLOCKS = "__dace_nblk"


def is_spread(gpu_map: nodes.Map) -> bool:
    """Whether threads share the iterations of a map. Else each thread runs all iterations of a sequential map."""
    return gpu_map.schedule != dtypes.ScheduleType.Sequential or BLOCKS in gpu_map.range.free_symbols


def is_spread_over_threads(graph: SDFG | StateSubgraphView) -> bool:
    """Whether ``graph`` or its nested SDFGs contain a map that :func:`is_spread`."""
    return any(isinstance(node, nodes.MapEntry) and is_spread(node.map) for node, _ in graph.all_nodes_recursive())


def is_run_by_every_thread(state: SDFGState, node: nodes.Node) -> bool:
    """Whether no map around ``node`` in ``state`` shares its iterations between threads."""
    scope = state.entry_node(node)
    while scope is not None:
        if not isinstance(scope, nodes.MapEntry) or is_spread(scope.map):
            return False
        scope = state.entry_node(scope)
    return True


def has_block_share(graph: SDFG | StateSubgraphView) -> bool:
    """Whether ``graph`` has a tasklet in which each thread of the block does a part of the work."""
    return any(
        isinstance(node, nodes.Tasklet) and declares(node, BlockShare) for node, _ in graph.all_nodes_recursive()
    )


class LowerPersistentGPUMaps(ppl.Pass):
    """Sets the number of blocks of each ``GPU_Persistent`` kernel and turns its ``GPU_Device`` maps into loops.

    A persistent kernel launches once and every block runs the whole body. A device map in the body cannot launch a
    grid of its own, so the running threads share its iterations (grid-stride loop)::

        map (GPU_Persistent):            blocks = ComputePersistentKernelRange(kernel)    # on the host
            map i in [b:e:s]       ->    map blk in [0:blocks] (GPU_Persistent):
                body(i)                      for i in range(b + (blk*nthr + tid)*s, e, blocks*nthr*s):  # inclusive e
                                                 body(i)

    ``tid`` is the thread index in the block and ``nthr`` the number of threads per block. If the device map contains
    thread-block maps, each block takes one iteration (``b + blk*s``, step ``blocks*s``) and the thread-block maps
    share it between the threads.

    All blocks must be resident on the device at once, because grid barriers wait for every block. Only
    one-dimensional device maps that are not nested in each other are supported.
    """

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        kernels = [
            (state, kernel)
            for _, state, kernel in gpu_helpers.gpu_kernels(sdfg)
            if kernel.map.schedule == dtypes.ScheduleType.GPU_Persistent
        ]
        labels = OrderedSet()
        lowered = 0
        for state, kernel in kernels:
            # The label names the host function that sizes the kernel, so it must be unique
            kernel.map.label = find_new_name(kernel.map.label, labels)
            labels.add(kernel.map.label)
            if not is_sized(state, kernel):
                size_persistent_map(state, kernel)
                lowered += 1
            lowered += lower_persistent_map(state, kernel)
        return lowered or None


def is_sized(state: SDFGState, kernel: nodes.MapEntry) -> bool:
    """Whether a state before ``state`` already sizes ``kernel``, with the library node or its expansion."""
    return any(
        (isinstance(node, ComputePersistentKernelRange) and node.kernel_handle == kernel.map.label)
        or (isinstance(node, nodes.Tasklet) and is_sizing_code(node.code.as_string, kernel.map.label))
        for edge in state.parent_graph.in_edges(state)
        if isinstance(edge.src, SDFGState)
        for node in edge.src.nodes()
    )


def size_persistent_map(state: SDFGState, kernel: nodes.MapEntry) -> None:
    """Sets the range of ``kernel`` to a new :class:`ComputePersistentKernelRange` node before ``state``."""
    if len(kernel.map.params) != 1:
        raise NotImplementedError(f"The persistent kernel {kernel.map.label} has more than one parameter")
    sdfg = state.sdfg
    value, _ = sdfg.add_scalar(
        f"__dace_blocks_{kernel.map.label}_value", dtypes.int32, transient=True, find_new_name=True
    )
    blocks = sdfg.add_symbol(f"__dace_blocks_{kernel.map.label}", dtypes.int32, find_new_name=True)
    sizing_state = state.parent_graph.add_state_before(
        state,
        f"{kernel.map.label}_size",
        is_start_block=state.parent_graph.start_block is state,
        assignments={blocks: value},
    )
    sizing = ComputePersistentKernelRange(f"{kernel.map.label}_size", kernel_handle=kernel.map.label)
    sizing_state.add_edge(sizing, RESIDENT_BLOCKS_CONNECTOR, sizing_state.add_write(value), None, Memlet(f"{value}[0]"))
    kernel.map.range = subsets.Range([(0, symbolic.pystr_to_symbolic(blocks) - 1, 1)])


def filled_by_threads(body: SDFG) -> OrderedSet:
    """The containers that threads fill together in spread maps, also through a view or a nested SDFG."""
    container = Containers()
    return OrderedSet(
        container(state.sdfg, edge.data.data, state)
        for node, state in body.all_nodes_recursive()
        if isinstance(node, nodes.MapExit) and is_spread(node.map)
        for edge in state.out_edges(node)
        if not edge.data.is_empty()
    )


def lower_persistent_map(state: SDFGState, kernel: nodes.MapEntry) -> int:
    """Lowers the device maps of one persistent kernel and returns their number."""
    inside = list(state.all_nodes_between(kernel, state.exit_node(kernel)))
    if not has_device_map(StateSubgraphView(state, inside)):
        return 0
    if len(inside) == 1 and isinstance(inside[0], nodes.NestedSDFG):
        call = inside[0]
    else:
        call = helpers.nest_state_subgraph(
            state.sdfg, state, StateSubgraphView(state, inside), name=f"{kernel.map.label}_body"
        )
    body = call.sdfg
    filled = filled_by_threads(body)
    shared = [
        name
        for sd, name, desc in body.arrays_recursive()
        if desc.transient
        and desc.storage == dtypes.StorageType.GPU_Global
        and isinstance(desc, data.Array)
        and not isinstance(desc, (data.View, data.Reference))
        # Each thread can have a copy of a small array that the threads do not fill together
        and not (
            UNKNOWN not in filled
            and (sd, name) not in filled
            and fits_registers(desc, MoveArrayOutOfKernel().register_limit)
        )
    ]
    if shared:
        raise NotImplementedError(
            f"The persistent kernel {kernel.map.label} allocates global memory that its blocks share: {shared}. Allocate "
            "it outside of the kernel"
        )

    lowered = stride_device_maps(body, add_grid_position(call, kernel.map))
    if has_device_map(body):
        raise NotImplementedError(f"The persistent kernel {kernel.map.label} has device maps nested in others")
    return lowered


def add_grid_position(call: nodes.NestedSDFG, kernel: nodes.Map) -> dict[str, str]:
    """Passes block index and count to the body. Returns the symbols of the thread position."""
    body = call.sdfg
    taken = OrderedSet(body.symbols) | OrderedSet(body.arrays) | OrderedSet(body.free_symbols)
    ids: dict[str, str] = {}
    for key in ("blk", "nblk", *THREAD_POSITION):
        ids[key] = find_new_name(f"__dace_{key}", taken)
        taken.add(ids[key])
        # 64 bits: ``(blk * nthr + tid) * step`` must not overflow
        body.add_symbol(ids[key], dtypes.int64)
    call.symbol_mapping[ids["blk"]] = symbolic.pystr_to_symbolic(kernel.params[0])
    call.symbol_mapping[ids["nblk"]] = kernel.range.size()[0]
    start = body.start_block
    id_state = body.add_state("persistent_ids", is_start_block=True)
    assignments = {ids[key]: f"{ids[key]}_value" for key in THREAD_POSITION}
    body.add_edge(id_state, start, InterstateEdge(assignments=assignments))
    tasklet = id_state.add_tasklet(
        "persistent_ids",
        {},
        {f"__{key}": None for key in THREAD_POSITION},
        "\n".join(f"__{key} = {position};" for key, position in THREAD_POSITION.items()),
        language=dtypes.Language.CPP,
    )
    for key, name in ((key, ids[key]) for key in THREAD_POSITION):
        body.add_scalar(f"{name}_value", dtypes.int64, storage=dtypes.StorageType.Register, transient=True)
        id_state.add_edge(tasklet, f"__{key}", id_state.add_write(f"{name}_value"), None, Memlet(f"{name}_value[0]"))
    return ids


def sequentialize_dynamic_thread_block_maps(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Makes dynamic thread-block maps below ``entry`` sequential. Returns whether static ones remain."""
    tblock = []
    for node, parent in state.scope_subgraph(entry).all_nodes_recursive():
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock:
            tblock.append((node, sdutil.has_dynamic_map_inputs(parent, node)))
    if any(dynamic for _, dynamic in tblock) and not all(dynamic for _, dynamic in tblock):
        raise NotImplementedError(
            f"The device map {entry.map.label} of a persistent kernel mixes thread-block maps with static and dynamic "
            "ranges"
        )
    for node, dynamic in tblock:
        if dynamic:
            node.map.schedule = dtypes.ScheduleType.Sequential
    return bool(tblock) and not tblock[0][1]


def stride_device_maps(body: SDFG, ids: dict[str, str]) -> int:
    """Turns the device maps of ``body`` and its nested SDFGs into grid-stride loops and returns their number."""
    blk, nblk, tid, nthr = (symbolic.pystr_to_symbolic(ids[k]) for k in ("blk", "nblk", "tid", "nthr"))
    lowered = 0
    for inner_state in body.states():
        # Includes device maps inside sequential maps, which every thread runs
        outermost = [
            node
            for node in inner_state.nodes()
            if not is_in_scope(body, inner_state, node, [dtypes.ScheduleType.GPU_Device])
        ]
        for call in [n for n in outermost if isinstance(n, nodes.NestedSDFG)]:
            if has_device_map(call.sdfg):
                forward_symbols(inner_state, call, list(ids.values()))
                lowered += stride_device_maps(call.sdfg, ids)
        for entry in [n for n in outermost if is_gpu_device_map(n)]:
            if len(entry.map.params) != 1:
                raise NotImplementedError(f"The device map {entry.map.label} of a persistent kernel is not 1D")
            begin, end, step = entry.map.range[0]
            if sequentialize_dynamic_thread_block_maps(inner_state, entry):
                # One iteration per block. The thread-block maps share it between the threads.
                first, stride = begin + blk * step, nblk * step
            else:
                first, stride = begin + (blk * nthr + tid) * step, nblk * nthr * step
            entry.map.range = subsets.Range([(first, end, stride)])
            entry.map.schedule = dtypes.ScheduleType.Sequential
            lowered += 1
        propagation.propagate_memlets_state(body, inner_state)
    return lowered
