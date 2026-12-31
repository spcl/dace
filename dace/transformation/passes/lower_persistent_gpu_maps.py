# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Lowers the ``GPU_Device`` maps of persistent GPU kernels to grid-stride loops."""

from typing import Any

from ordered_set import OrderedSet

from dace import dtypes, nodes, subsets, symbolic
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
from dace.transformation.passes.lower_dynamic_thread_block_maps import forward_symbols
from dace.transformation.passes.lower_nested_gpu_device_maps import has_map, is_gpu_device_map
from dace.utils import find_new_name

#: A thread's position in its block, linearized, by the key of the symbol that holds each. The position of the block in
#: the grid is the parameter of the kernel map.
THREAD_POSITION = {
    "tid": "threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)",
    "nthr": "blockDim.x * blockDim.y * blockDim.z",
}

#: The symbol that holds the number of blocks, in the body of a persistent kernel and below
BLOCKS = "__dace_nblk"


def is_spread(gpu_map: nodes.Map) -> bool:
    """Whether a map in a persistent kernel gives each thread its own iterations. Each thread that reaches any other
    sequential map runs all of it."""
    return gpu_map.schedule != dtypes.ScheduleType.Sequential or BLOCKS in gpu_map.range.free_symbols


def is_spread_over_threads(graph: SDFG | StateSubgraphView) -> bool:
    """Whether a map in ``graph``, also through NestedSDFGs, is spread over the threads of a persistent kernel."""
    return any(isinstance(node, nodes.MapEntry) and is_spread(node.map) for node, _ in graph.all_nodes_recursive())


def is_run_by_every_thread(state: SDFGState, node: nodes.Node) -> bool:
    """Whether each thread that reaches the scope around ``node`` runs all of it: only maps that are not spread over the
    threads surround the node in ``state``."""
    scope = state.entry_node(node)
    while scope is not None:
        if not isinstance(scope, nodes.MapEntry) or is_spread(scope.map):
            return False
        scope = state.entry_node(scope)
    return True


def is_shared_out(graph: SDFG | StateSubgraphView) -> bool:
    """Whether a tasklet in ``graph``, also through NestedSDFGs, needs all threads of the block, as each does a part."""
    return any(
        isinstance(node, nodes.Tasklet) and declares(node, BlockShare) for node, _ in graph.all_nodes_recursive()
    )


class LowerPersistentGPUMaps(ppl.Pass):
    """Sizes every ``GPU_Persistent`` kernel by occupancy and rewrites its ``GPU_Device`` maps into grid-stride loops.

    A persistent kernel's blocks run its whole body, so a device map in it cannot own the grid.
    ``map (GPU_Persistent) { map i in [b:e:s] (GPU_Device) { body(i) } }`` becomes::

        blocks = ComputePersistentKernelRange(kernel)         # host, a state before the kernel
        map blk in [0:blocks] (GPU_Persistent):               # one iteration per block
            nested SDFG (nblk = blocks):
                tid, nthr = thread in the block, threads per block
                map i in [b + (blk * nthr + tid) * s : e : nblk * nthr * s] (Sequential):
                    body(i)

    A device map with thread-block maps strides over the blocks instead (``b + blk * s``, step ``nblk * s``), its
    thread-block maps spreading each iteration over the threads of the block. Only one-dimensional device maps that
    are not nested in each other are lowered. Code generation launches the kernel with the blocks of its range, as
    many as are resident on the device at once, which its grid barriers need.
    """

    def modifies(self) -> ppl.Modifies:
        return (
            ppl.Modifies.Scopes
            | ppl.Modifies.Nodes
            | ppl.Modifies.Edges
            | ppl.Modifies.Descriptors
            | ppl.Modifies.Symbols
            | ppl.Modifies.NestedSDFGs
        )

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Scopes | ppl.Modifies.Nodes))

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        kernels = [
            (state, kernel)
            for _, state, kernel in gpu_helpers.gpu_kernels(sdfg)
            if kernel.map.schedule == dtypes.ScheduleType.GPU_Persistent
        ]
        # Names are fresh in the whole tree, so they are unique and the same on every run of the same SDFG
        taken = OrderedSet(name for nsdfg in sdfg.all_sdfgs_recursive() for name in (*nsdfg.symbols, *nsdfg.arrays))
        labels = OrderedSet()
        lowered = 0
        for state, kernel in kernels:
            # The label is the kernel's handle, which names its host sizing function
            kernel.map.label = find_new_name(kernel.map.label, labels)
            labels.add(kernel.map.label)
            if not is_sized(state, kernel):
                size_persistent_map(state, kernel, taken)
                lowered += 1
            lowered += lower_persistent_map(state, kernel)
        return lowered or None


def is_sized(state: SDFGState, kernel: nodes.MapEntry) -> bool:
    """Whether the state right before ``state`` sizes ``kernel``, by a node or by what it expands to."""
    return any(
        (isinstance(node, ComputePersistentKernelRange) and node.kernel_handle == kernel.map.label)
        or (isinstance(node, nodes.Tasklet) and is_sizing_code(node.code.as_string, kernel.map.label))
        for edge in state.parent_graph.in_edges(state)
        if isinstance(edge.src, SDFGState)
        for node in edge.src.nodes()
    )


def size_persistent_map(state: SDFGState, kernel: nodes.MapEntry, taken: OrderedSet[str]) -> None:
    """Ranges ``kernel`` over the blocks a :class:`ComputePersistentKernelRange` in a new state before ``state`` sizes,
    through a symbol assigned once, named fresh against ``taken`` (which it extends).

    :raises NotImplementedError: ``kernel`` has more than one parameter.
    """
    if len(kernel.map.params) != 1:
        raise NotImplementedError(f"The persistent kernel {kernel.map.label} has more than one parameter")
    sdfg = state.sdfg
    blocks = find_new_name(f"__dace_blocks_{kernel.map.label}", taken)
    value = find_new_name(f"{blocks}_value", taken | OrderedSet([blocks]))
    taken.update((blocks, value))
    sdfg.add_scalar(value, dtypes.int32, transient=True)
    sdfg.add_symbol(blocks, dtypes.int32)
    sizing_state = state.parent_graph.add_state_before(state, f"{kernel.map.label}_size", assignments={blocks: value})
    sizing = ComputePersistentKernelRange(f"{kernel.map.label}_size", kernel_handle=kernel.map.label)
    sizing_state.add_edge(sizing, RESIDENT_BLOCKS_CONNECTOR, sizing_state.add_write(value), None, Memlet(f"{value}[0]"))
    kernel.map.range = subsets.Range([(0, symbolic.pystr_to_symbolic(blocks) - 1, 1)])


def lower_persistent_map(state: SDFGState, kernel: nodes.MapEntry) -> int:
    """Lowers the device maps of one persistent kernel in place (see :class:`LowerPersistentGPUMaps`).

    :param state: The state that contains ``kernel``.
    :param kernel: The entry of the ``GPU_Persistent`` map.
    :returns: How many device maps were lowered.
    :raises NotImplementedError: A device map is not one-dimensional or is nested in another.
    """
    inside = list(state.all_nodes_between(kernel, state.exit_node(kernel)))
    if not has_map(StateSubgraphView(state, inside), (dtypes.ScheduleType.GPU_Device,)):
        return 0
    if len(inside) == 1 and isinstance(inside[0], nodes.NestedSDFG):
        call = inside[0]
    else:
        call = helpers.nest_state_subgraph(
            state.sdfg, state, StateSubgraphView(state, inside), name=f"{kernel.map.label}_body"
        )
    body = call.sdfg

    id_state, ids = add_grid_position(call, kernel.map)
    lowered = stride_device_maps(body, id_state, ids)
    if has_map(body, (dtypes.ScheduleType.GPU_Device,)):
        raise NotImplementedError(f"The persistent kernel {kernel.map.label} has device maps nested in others")
    return lowered


def add_grid_position(call: nodes.NestedSDFG, kernel: nodes.Map) -> tuple[SDFGState, dict[str, str]]:
    """Passes the block and the number of blocks of ``kernel`` to its body, and adds a start state that reads the
    :data:`THREAD_POSITION` once; returns that state and the symbols, by the keys ``blk``, ``nblk``, ``tid`` and
    ``nthr``."""
    body = call.sdfg
    taken = OrderedSet(body.symbols) | OrderedSet(body.arrays) | OrderedSet(body.free_symbols)
    ids: dict[str, str] = {}
    for key in ("blk", "nblk", *THREAD_POSITION):
        ids[key] = find_new_name(f"__dace_{key}", taken)
        taken.add(ids[key])
        # 64 bits, so that grid-stride products such as ``(blk * nthr + tid) * step`` cannot overflow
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
    return id_state, ids


def run_dynamic_thread_block_maps_per_thread(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Makes the thread-block maps with a dynamic range below the device map ``entry`` sequential, as codegen runs them
    in each thread; returns whether thread-block maps remain, which spread each iteration over a block.

    :raises NotImplementedError: Both kinds are below ``entry``: the block-strided loop the static ones need would run
                                 each dynamic one in every thread of the block.
    """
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


def stride_device_maps(body: SDFG, id_state: SDFGState | None, ids: dict[str, str]) -> int:
    """Turns the device maps of ``body``, and of its nested SDFGs, into sequential grid-stride loops; returns how many."""
    blk, nblk, tid, nthr = (symbolic.pystr_to_symbolic(ids[k]) for k in ("blk", "nblk", "tid", "nthr"))
    lowered = 0
    for inner_state in [s for s in body.states() if s is not id_state]:
        # Also those in sequential maps, which every thread runs
        outermost = [
            node
            for node in inner_state.nodes()
            if not is_in_scope(body, inner_state, node, [dtypes.ScheduleType.GPU_Device])
        ]
        for call in [n for n in outermost if isinstance(n, nodes.NestedSDFG)]:
            if has_map(call.sdfg, (dtypes.ScheduleType.GPU_Device,)):
                forward_symbols(inner_state, call, list(ids.values()))
                lowered += stride_device_maps(call.sdfg, None, ids)
        for entry in [n for n in outermost if is_gpu_device_map(n)]:
            if len(entry.map.params) != 1:
                raise NotImplementedError(f"The device map {entry.map.label} of a persistent kernel is not 1D")
            begin, end, step = entry.map.range[0]
            if run_dynamic_thread_block_maps_per_thread(inner_state, entry):
                # The thread-block maps of the map spread each iteration over the threads of a block
                first, stride = begin + blk * step, nblk * step
            else:
                first, stride = begin + (blk * nthr + tid) * step, nblk * nthr * step
            entry.map.range = subsets.Range([(first, end, stride)])
            entry.map.schedule = dtypes.ScheduleType.Sequential
            lowered += 1
        propagation.propagate_memlets_state(body, inner_state)
    return lowered
