# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Lowers the ``GPU_Device`` maps of persistent GPU kernels to grid-stride loops."""

from typing import Any

from ordered_set import OrderedSet

from dace import dtypes, nodes, subsets, symbolic
from dace.memlet import Memlet
from dace.sdfg import SDFG, InterstateEdge, SDFGState, propagation
from dace.sdfg import utils as sdutil
from dace.sdfg.state import StateSubgraphView
from dace.transformation import helpers, transformation
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.lower_nested_gpu_device_maps import has_map, is_gpu_device_map
from dace.utils import find_new_name

#: The CUDA/HIP registers holding a thread's position in the grid, by the key of the symbol that holds each.
GRID_POSITION = {"blk": "blockIdx.x", "nblk": "gridDim.x", "tid": "threadIdx.x", "nthr": "blockDim.x"}


def is_persistent_map(node: nodes.Node) -> bool:
    """Whether ``node`` opens a ``GPU_Persistent`` kernel."""
    return isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_Persistent


@transformation.explicit_cf_compatible
class LowerPersistentGPUMaps(ppl.Pass):
    """Rewrites the ``GPU_Device`` maps of every ``GPU_Persistent`` kernel into grid-stride loops.

    A persistent kernel's blocks run its whole body, so a device map in it cannot own the grid.
    ``map (GPU_Persistent) { map i in [b:e:s] (GPU_Device) { body(i) } }`` becomes::

        map (GPU_Persistent):
            nested SDFG:
                blk, nblk, tid, nthr = blockIdx.x, gridDim.x, threadIdx.x, blockDim.x
                map i in [b + (blk * nthr + tid) * s : e : nblk * nthr * s] (Sequential):
                    body(i)

    A device map with thread-block maps strides over the blocks instead (``b + blk * s``, step ``nblk * s``), its
    thread-block maps spreading each iteration over the threads of the block. Only one-dimensional device maps that
    are not nested in each other are lowered.
    """

    CATEGORY: str = "Code Generation"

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
        lowered = 0
        for nsdfg in list(sdfg.all_sdfgs_recursive()):
            for state in nsdfg.states():
                for kernel in [n for n in state.scope_children()[None] if is_persistent_map(n)]:
                    lowered += lower_persistent_map(state, kernel)
        return lowered or None


def lower_persistent_map(state: SDFGState, kernel: nodes.MapEntry) -> int:
    """Lowers the device maps of one persistent kernel in place (see :class:`LowerPersistentGPUMaps`).

    :param state: The state that contains ``kernel``.
    :param kernel: The entry of the ``GPU_Persistent`` map.
    :returns: How many device maps were lowered.
    :raises NotImplementedError: A device map is not one-dimensional or is nested in another.
    """
    inside = list(state.all_nodes_between(kernel, state.exit_node(kernel)))
    if not has_map(inside, (dtypes.ScheduleType.GPU_Device,)):
        return 0
    if len(inside) == 1 and isinstance(inside[0], nodes.NestedSDFG):
        body = inside[0].sdfg
    else:
        body = helpers.nest_state_subgraph(
            state.sdfg, state, StateSubgraphView(state, inside), name=f"{kernel.map.label}_body"
        ).sdfg

    id_state, ids = add_grid_position(body)
    lowered = stride_device_maps(body, id_state, ids)
    if has_map([n for s in body.states() for n in s.nodes()], (dtypes.ScheduleType.GPU_Device,)):
        raise NotImplementedError(f"The persistent kernel {kernel.map.label} has device maps nested in others")
    return lowered


def add_grid_position(body: SDFG) -> tuple[SDFGState, dict[str, str]]:
    """A start state of ``body`` that reads the thread's grid position once; returns it and the symbols holding the
    block, the number of blocks, the thread and the number of threads of a block, by the keys of
    :data:`GRID_POSITION`."""
    taken = OrderedSet(body.symbols) | OrderedSet(body.arrays) | OrderedSet(body.free_symbols)
    ids: dict[str, str] = {}
    for key in GRID_POSITION:
        ids[key] = find_new_name(f"__dace_{key}", taken)
        taken.add(ids[key])
    start = body.start_block
    id_state = body.add_state("persistent_ids", is_start_block=True)
    body.add_edge(id_state, start, InterstateEdge(assignments={ids[k]: f"{ids[k]}_value" for k in ids}))
    tasklet = id_state.add_tasklet(
        "persistent_ids",
        {},
        {f"__{k}": None for k in ids},
        "\n".join(f"__{k} = {GRID_POSITION[k]};" for k in ids),
        language=dtypes.Language.CPP,
    )
    for key, name in ids.items():
        body.add_scalar(f"{name}_value", dtypes.int32, storage=dtypes.StorageType.Register, transient=True)
        id_state.add_edge(tasklet, f"__{key}", id_state.add_write(f"{name}_value"), None, Memlet(f"{name}_value[0]"))
        body.add_symbol(name, dtypes.int32)
    return id_state, ids


def stride_device_maps(body: SDFG, id_state: SDFGState, ids: dict[str, str]) -> int:
    """Turns the device maps of ``body`` into sequential grid-stride loops; returns how many."""
    blk, nblk, tid, nthr = (symbolic.pystr_to_symbolic(ids[k]) for k in ("blk", "nblk", "tid", "nthr"))
    lowered = 0
    for inner_state in [s for s in body.states() if s is not id_state]:
        # Codegen runs a thread-block map with a dynamic range sequentially in each thread
        for node in inner_state.nodes():
            if (
                isinstance(node, nodes.MapEntry)
                and node.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock
                and sdutil.has_dynamic_map_inputs(inner_state, node)
            ):
                node.map.schedule = dtypes.ScheduleType.Sequential
        for entry in [n for n in inner_state.scope_children()[None] if is_gpu_device_map(n)]:
            if len(entry.map.params) != 1:
                raise NotImplementedError(f"The device map {entry.map.label} of a persistent kernel is not 1D")
            begin, end, step = entry.map.range[0]
            if has_map(inner_state.scope_subgraph(entry).nodes(), (dtypes.ScheduleType.GPU_ThreadBlock,)):
                # The thread-block maps of the map spread each iteration over the threads of a block
                first, stride = begin + blk * step, nblk * step
            else:
                first, stride = begin + (blk * nthr + tid) * step, nblk * nthr * step
            entry.map.range = subsets.Range([(first, end, stride)])
            entry.map.schedule = dtypes.ScheduleType.Sequential
            lowered += 1
        propagation.propagate_memlets_state(body, inner_state)
    return lowered
