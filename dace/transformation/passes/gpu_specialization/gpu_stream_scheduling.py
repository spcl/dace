# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Puts the GPU work of an SDFG on one stream."""

from typing import Any

from dace import SDFG, data, dtypes, properties
from dace.sdfg import nodes
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import (
    find_inner_gpu_consumers,
    is_stream_wiring_applied,
    persisted_stream_assignments,
)
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies


def host_queued_access_nodes(sdfg: SDFG) -> list[nodes.AccessNode]:
    """Access nodes the host queues stream work for: a ``GPU_Global`` array it allocates from the pool, or zeroes at its
    allocation (not every GPU access node)."""
    return [
        node
        for nsdfg in sdfg.all_sdfgs_recursive()
        for state in nsdfg.states()
        for node in state.data_nodes()
        if node.desc(nsdfg).storage == dtypes.StorageType.GPU_Global
        and (node.setzero or (isinstance(node.desc(nsdfg), data.Array) and node.desc(nsdfg).pool))
    ]


@properties.make_properties
class AutoGPUStreamScheduler(ppl.Pass):
    """Puts every node that issues GPU work on stream 0, in ``Node.gpu_stream_id``. The stream runs the work in order, so
    only the host waits, see :class:`~dace.transformation.passes.gpu_specialization.insert_host_waits.InsertHostWaits`."""

    def depends_on(self) -> set[type[ppl.Pass] | ppl.Pass]:
        return {InsertExplicitCopies}

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[nodes.Node, int]:
        """Returns the stream of every node that has one."""
        if sdfg.parent_sdfg is not None:
            raise ValueError(f"Stream scheduling must run on the root SDFG, not on {sdfg.name}")
        if not is_stream_wiring_applied(sdfg):
            for node in [node for node, _, _ in find_inner_gpu_consumers(sdfg)] + host_queued_access_nodes(sdfg):
                node.gpu_stream_id = 0
        return persisted_stream_assignments(sdfg)
