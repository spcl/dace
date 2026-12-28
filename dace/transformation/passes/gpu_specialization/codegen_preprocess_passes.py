# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The steps of the new GPU codegen preprocessing as pipeline passes."""

import warnings
from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, Memlet, dtypes, nodes, properties
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.sdfg import SDFGState, infer_types
from dace.sdfg.scope import is_devicelevel_gpu
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.dataflow.add_threadblock_map import AddThreadBlockMap
from dace.transformation.passes.scalar_promotion import invalidate_array_connectors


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
class ExpandLibraryNodes(ppl.Pass):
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

        sdfg.expand_library_nodes(recursive=True)
        # Sets the schedules of the ``Default``-scheduled maps the expansions add
        infer_types.set_default_schedule_and_storage_types(sdfg, None)
        return True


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
        sdfg.apply_transformations_once_everywhere(AddThreadBlockMap)
        new_nodes = {node for node, _ in sdfg.all_nodes_recursive()} - old_nodes
        tb_inserted_kernels = {
            n for n in new_nodes if isinstance(n, nodes.MapEntry) and n.schedule == dtypes.ScheduleType.GPU_Device
        }
        return InferGPUGridAndBlockSize().apply_pass(sdfg, tb_inserted_kernels) or {}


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
            # Expanded in place: runs after ExpandLibraryNodes
            fence = Sync(DEVICE_SYNC_TASKLET_LABEL, scope=SyncScope.DEVICE)
            state.add_node(fence)
            for succ in list(state.successors(node)):
                state.add_nedge(fence, succ, Memlet())
            state.add_nedge(node, fence, Memlet())
            fence.expand(state)
        return len(targets) or None
