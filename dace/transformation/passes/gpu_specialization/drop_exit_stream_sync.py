# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Lets a program return before its GPU work ends."""

from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, SDFGState
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.sdfg import nodes
from dace.sdfg.state import ReturnBlock
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.gpu_specialization.insert_host_waits import UNKNOWN, QueuedWork


def is_stream_wait(state: SDFGState) -> bool:
    """Whether ``state`` only waits for GPU streams."""
    work = [node for node in state.nodes() if not isinstance(node, nodes.AccessNode)]
    return bool(work) and all(isinstance(node, Sync) and node.scope == SyncScope.STREAM for node in work)


class DropExitStreamSync(ppl.Pass):
    """Empties the states that wait for the GPU stream right before the program returns, except after GPU work that uses
    host memory.

    For an application that shares one GPU stream across its SDFG calls (``__dace_gpu_set_all_streams``) and waits before
    its own host reads. Run it on the root SDFG after
    :class:`~dace.transformation.passes.gpu_specialization.gpu_stream_pipeline.GPUStreamPipeline`.
    """

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Returns the number of waits removed, or ``None`` if there was none."""
        waits = OrderedSet(state for state in sdfg.states() if is_stream_wait(state))
        work = QueuedWork(sdfg)
        dropped = 0
        for state in waits:
            region = state.parent_graph
            followers = region.successors(state)
            if not all(isinstance(block, ReturnBlock) for block in followers) or not (followers or region is sdfg):
                continue
            used = OrderedSet()
            for node in work.queue_before.get(state, ()):
                used |= work.queued[node].reads | work.queued[node].writes
            if UNKNOWN in used or any(owner.arrays[name].storage not in GPU_RESIDENT_STORAGES for owner, name in used):
                continue
            state.remove_nodes_from(list(state.nodes()))
            dropped += 1
        return dropped or None
