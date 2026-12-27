# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The steps of the experimental CUDA preprocessing as pipeline passes."""

import warnings
from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, Memlet, dtypes, nodes, properties, symbolic
from dace.codegen.tile_kernels import expand_outside_tile_kernels
from dace.config import Config
from dace.libraries.standard.nodes.sync import Sync, SyncScope, has_grid_sync
from dace.sdfg import SDFGState, infer_types
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.validation import InvalidSDFGError
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.dataflow.add_threadblock_map import AddThreadBlockMap
from dace.transformation.dataflow.map_interchange import MapInterchange
from dace.transformation.passes.pattern_matching import CfgIds
from dace.transformation.passes.scalar_promotion import invalidate_array_connectors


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


@properties.make_properties
@transformation.explicit_cf_compatible
class InferDefaultSchedulesAndStorages(ppl.Pass):
    """:func:`~dace.sdfg.infer_types.set_default_schedule_and_storage_types`: the GPU passes read final schedules."""

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> None:

        infer_types.set_default_schedule_and_storage_types(sdfg, None)


@properties.make_properties
@transformation.explicit_cf_compatible
class ExpandLibraryNodesOutsideTileKernels(ppl.Pass):
    """Recursive :meth:`SDFG.expand_library_nodes`."""

    def modifies(self) -> ppl.Modifies:
        return (
            ppl.Modifies.States
            | ppl.Modifies.Nodes
            | ppl.Modifies.Edges
            | ppl.Modifies.Descriptors
            | ppl.Modifies.Symbols
        )

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> bool | None:
        # Expands the library nodes outside CUDA Tile C++ kernels, which emit their tile nodes themselves. Keeps the
        # stream Sync nodes, which codegen preprocessing expands after it binds the streams.
        expand_outside_tile_kernels(sdfg, predicate=is_not_stream_sync)
        # Sets the schedules of the ``Default``-scheduled maps the expansions add
        infer_types.set_default_schedule_and_storage_types(sdfg, None)
        return True


def is_not_stream_sync(node: nodes.LibraryNode) -> bool:
    """Whether ``node`` is anything but a stream :class:`Sync`."""
    return not (isinstance(node, Sync) and node.scope == SyncScope.STREAM)


def apply_thread_block_maps(sdfg: SDFG, xform: transformation.SingleStateTransformation, validate: bool = False) -> int:
    """``sdfg.apply_transformations_once_everywhere(AddThreadBlockMap)``, enumerating by walking.

    The matcher re-derives every match after each application: a multigraph collapse and a VF2 search per state, only
    to find map entries. A one-node pattern matches each ``MapEntry`` in ``state.nodes()`` order, so this walks the
    same regions, states and nodes in the matcher's order, asks the transformation (``can_be_applied``, under the same
    dtypes and with the same match setup) and applies the first accepted match, then restarts as the matcher does.
    The candidates, their order and every verdict are the matcher's; only the search is gone.

    :param validate: Validate the SDFG once after the applications (the matcher always did).
    :return: The number of applications.
    """
    applied = 0
    last = None
    while True:
        match = None
        cfg_ids = CfgIds(sdfg)
        for cfr in sdfg.all_control_flow_regions(recursive=True):
            for state_id, state in enumerate(cfr.nodes()):
                if not isinstance(state, SDFGState):
                    continue
                owner = cfr.sdfg
                for node_id, node in enumerate(state.nodes()):
                    if not isinstance(node, nodes.MapEntry):
                        continue
                    try:
                        xform.setup_match(
                            owner, cfg_ids.cfg_id(cfr), state_id, {type(xform).map_entry: node_id}, 0, options=None
                        )
                        xform._pipeline_results = {}
                        with symbolic.serialization_symbol_dtypes(owner.symbols, inherit=True):
                            found = xform.can_be_applied(state, 0, owner, permissive=False)
                    except Exception as e:
                        if Config.get_bool("optimizer", "match_exception"):
                            raise
                        print(
                            f"WARNING: {type(xform).__name__}::can_be_applied triggered a "
                            f"{e.__class__.__name__} exception: {e}"
                        )
                        continue
                    if found:
                        match = (owner, state)
                        break
                if match is not None:
                    break
            if match is not None:
                break
        if match is None:
            break
        owner, state = match
        xform._pipeline_results = {}
        xform.permissive = False
        with symbolic.serialization_symbol_dtypes(owner.symbols, inherit=True):
            xform.apply(state, owner)
        applied += 1
        last = xform
    if applied and validate:
        try:
            sdfg.validate()
        except InvalidSDFGError as err:
            raise InvalidSDFGError(
                f"Validation failed after applying {type(last).__name__} in {sdfg.cfg_list[last.cfg_id].label}.",
                sdfg,
                None,
            ) from err
    return applied


#: The thread-level schedules a map below a megakernel cannot keep: its body already runs per thread.
THREAD_LEVEL_MAP_SCHEDULES = (dtypes.ScheduleType.GPU_ThreadBlock, dtypes.ScheduleType.GPU_ThreadBlock_Dynamic)


def maps_below(kernel: nodes.MapEntry, state: SDFGState) -> list[nodes.MapEntry]:
    """Every map below ``kernel``, through nested SDFGs."""
    below: list[nodes.MapEntry] = []
    for node in state.scope_subgraph(kernel).nodes():
        if isinstance(node, nodes.MapEntry) and node is not kernel:
            below.append(node)
        elif isinstance(node, nodes.NestedSDFG):
            below.extend(n for n, parent in node.sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))
    return below


@properties.make_properties
@transformation.explicit_cf_compatible
class SequentialMegakernelBodies(ppl.Pass):
    """Keep the body of a kernel whose grid is final (one with a grid barrier, a megakernel) per thread.

    Such a kernel spans threads, each running its own grid-stride iterations, so it has no thread-block level: a
    thread-block map below it (the default schedule of a map in a ``GPU_Device`` scope, or a library node expanded
    inside it) runs sequentially in its thread instead. Left a thread-block map, it stops ``AddThreadBlockMaps`` from
    tiling the kernel, and the launch then takes the kernel's thread range for its grid (qe_vexx_k: 256 times more
    blocks than a cooperative launch holds).
    """

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        demoted = 0
        for node, state in sdfg.all_nodes_recursive():
            if (
                isinstance(node, nodes.MapEntry)
                and node.map.schedule == dtypes.ScheduleType.GPU_Device
                and has_grid_sync(state, node)
            ):
                for inner in maps_below(node, state):
                    if inner.map.schedule in THREAD_LEVEL_MAP_SCHEDULES:
                        inner.map.schedule = dtypes.ScheduleType.Sequential
                        inner.map.gpu_force_syncthreads = False
                        demoted += 1
        return demoted or None


@properties.make_properties
@transformation.explicit_cf_compatible
class AddThreadBlockMaps(ppl.Pass):
    """Tile every ``GPU_Device`` map without a ``GPU_ThreadBlock`` map and infer the ``(grid, block)`` dimensions.

    Returns the ``(grid, block)`` dimensions per kernel. Tiling comes late: earlier, the outer-loop symbol
    would leak into the host-side allocation sizes of the arrays lifted out of the kernel.
    """

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.States | ppl.Modifies.Nodes | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[nodes.MapEntry, tuple[list, list]]:
        # Import cycle: dace.codegen.targets imports this module
        from dace.transformation.passes.analysis.infer_gpu_grid_and_block_size import InferGPUGridAndBlockSize

        old_nodes = {node for node, _ in sdfg.all_nodes_recursive()}
        if sdfg.root_sdfg.using_explicit_control_flow and not AddThreadBlockMap.__explicit_cf_compatible__:
            # The matcher's own refusal; it warns and applies nothing.
            sdfg.apply_transformations_once_everywhere(AddThreadBlockMap)
        else:
            apply_thread_block_maps(sdfg, AddThreadBlockMap())
        new_nodes = {node for node, _ in sdfg.all_nodes_recursive()} - old_nodes
        # The tiling's new node is the GPU_Device map; the thread-block map is the one it wraps
        blocks = [
            (child, st)
            for n, st in sdfg.all_nodes_recursive()
            if n in new_nodes and isinstance(n, nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.GPU_Device
            for child in st.scope_children()[n]
            if isinstance(child, nodes.MapEntry)
        ]
        for node, state in blocks:
            hoist_block_uniform_reduction_loop(state, node)
        tb_inserted_kernels = {
            n for n in new_nodes if isinstance(n, nodes.MapEntry) and n.schedule == dtypes.ScheduleType.GPU_Device
        }
        return InferGPUGridAndBlockSize().infer(sdfg, tb_inserted_kernels) or {}


def hoist_block_uniform_reduction_loop(state, block_entry: nodes.MapEntry) -> bool:
    """Move a ``Sequential`` map that is the whole body of the thread-block map ``block_entry`` outside it, when the
    sequential map reduces into an element every thread of the block shares.

    A ``SMALL`` axis the offload keeps out of the grid (velocity_tendencies' ``max(axis=(1, 2))`` per cell block)
    becomes a loop in each thread; its write-conflict-resolved target, indexed by that loop alone, was then one global
    atomic per thread and iteration. Outside the thread-block map the loop runs in every thread alike, so the target
    is block-invariant per iteration and folds once per block (``collect_gpu_block_reductions``).

    :return: whether the maps were interchanged.
    """
    if block_entry.map.schedule != dtypes.ScheduleType.GPU_ThreadBlock:
        return False
    body = state.scope_children()[block_entry]
    inner = next((n for n in body if isinstance(n, nodes.MapEntry)), None)
    if (
        inner is None
        or inner.map.schedule != dtypes.ScheduleType.Sequential
        or set(body) != {inner, state.exit_node(block_entry)}
    ):
        return False
    block_params = set(block_entry.map.params)
    shared = any(
        edge.data.wcr is not None
        and not edge.data.is_empty()
        and not {str(s) for s in edge.data.subset.free_symbols} & block_params
        for edge in state.out_edges(state.exit_node(inner))
    )
    if not shared or not MapInterchange.can_be_applied_to(
        state.sdfg, outer_map_entry=block_entry, inner_map_entry=inner
    ):
        return False
    MapInterchange.apply_to(state.sdfg, outer_map_entry=block_entry, inner_map_entry=inner, verify=False, save=False)
    return True


@properties.make_properties
@transformation.explicit_cf_compatible
class ReinferConnectorTypes(ppl.Pass):
    """Re-derive NestedSDFG connector types from their inner descriptors.

    Passes such as ``PromoteScalarOutputsToArrays`` widen a ``Scalar`` to an ``Array``, leaving stale scalar-typed
    connectors that miscompile.
    """

    def modifies(self) -> ppl.Modifies:
        # Connector inference retypes any node, map entries and exits included.
        return ppl.Modifies.Nodes | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    @staticmethod
    def connector_types(sdfg: SDFG) -> dict[Any, Any]:
        """Every connector type, keyed by ``(node, direction, connector)``; inference does not report its changes."""
        snapshot: dict[Any, Any] = {}
        for node, _ in sdfg.all_nodes_recursive():
            if not isinstance(node, nodes.Node):
                continue
            for cname, ctype in node.in_connectors.items():
                snapshot[(node, "in", cname)] = ctype
            for cname, ctype in node.out_connectors.items():
                snapshot[(node, "out", cname)] = ctype
        return snapshot

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Returns the number of connectors whose type changed, or ``None``."""

        before = self.connector_types(sdfg)
        invalidate_array_connectors(sdfg)
        for nsdfg in sdfg.all_sdfgs_recursive():
            infer_types.infer_connector_types(nsdfg)
        after = self.connector_types(sdfg)

        # A sentinel, not ``None``: ``typeclass.__ne__(None)`` is False, so an added connector would not count.
        missing = object()
        changed = sum(
            1
            for key in before.keys() | after.keys()
            if before.get(key, missing) is not after.get(key, missing)
            and before.get(key, missing) != after.get(key, missing)
        )
        return changed or None


#: Label of the device-wide fence placed after a stream-unaware host callback.
DEVICE_SYNC_TASKLET_LABEL = "gpu_callback_device_synchronization"


@properties.make_properties
@transformation.explicit_cf_compatible
class SynchronizeStreamUnawareGPUCallbacks(ppl.Pass):
    """Fence host callbacks that touch GPU memory without being stream-aware.

    Such a callback issues device work on a stream the SDFG does not know, so a device-wide synchronization after it
    orders it against every stream. A callback naming the stream is left alone.
    """

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:

        targets = [
            (state, node)
            for state, node, _ in stream_unaware_gpu_callbacks(sdfg)
            if not any(succ.label == DEVICE_SYNC_TASKLET_LABEL for succ in state.successors(node))
        ]
        for state, node in targets:
            warnings.warn(
                f'Callback "{node.label}" accesses GPU memory but is not stream-aware, so a full device '
                'synchronization is emitted after it. Add a "dace.current_stream" argument to the callback '
                "and use it (e.g. cupy ExternalStream) to keep the work asynchronous.",
                UserWarning,
            )
            # Expanded in place: runs after ExpandLibraryNodesOutsideTileKernels
            fence = Sync(DEVICE_SYNC_TASKLET_LABEL, scope=SyncScope.DEVICE)
            state.add_node(fence)
            for succ in list(state.successors(node)):
                state.add_nedge(fence, succ, Memlet())
            state.add_nedge(node, fence, Memlet())
            fence.expand(state)
        return len(targets) or None
