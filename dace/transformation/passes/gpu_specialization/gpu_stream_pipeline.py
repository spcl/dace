# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""GPU stream scheduling in one pipeline: pick a strategy, and :class:`GPUStreamPipeline` runs it and wires its streams.

The passes run in this order (``depends_on`` pulls in the first two)::

    InsertExplicitCopies           GPU copies become CopyLibraryNodes
    SplitStateByGPUClass           "auto" only: splits a state that mixes host and GPU work
    <strategy>.assign_streams      sets Node.gpu_stream_id on the root SDFG
    GPUStreamWiring                allocates gpu_streams, chains each stream's consumers,
                                   then calls <strategy>.insert_syncs (Sync nodes, sync states)

The strategies (``compiler.cuda.gpu_stream_scheduler`` picks one by name)::

    GPUStreamSchedulingStrategy (ppl.Pass)        assign_streams, insert_syncs
     |- PerComponentGPUStreamScheduler            "per_component": a stream per weakly connected
     |                                            component; each state waits for its streams
     |     `- "per_state": the same with max_concurrent_streams=-1, all on stream 0
     `- AutoGPUStreamScheduler                    "auto": stream 0; the host waits only before it
                                                  reads or overwrites data queued GPU work uses;
                                                  a MIXED block falls back to "per_state" inside

A new strategy subclasses :class:`GPUStreamSchedulingStrategy` and goes to ``GPUStreamPipeline(strategy)``. It
reuses, by file:

- ``helpers/gpu_helpers.py``: which nodes use a stream (``is_gpu_stream_consumer``) and where a node, state or SDFG
  computes (``classify_node``, :class:`NodeKind`).
- ``gpu_stream_scheduling.py``: which edges queue GPU work (``edge_needs_state_end_sync``) and the waits
  (``insert_state_end_syncs``, ``insert_per_node_syncs``, ``splice_sync_state_on_edge``).
- ``gpu_stream_wiring.py``: the stream array and connector chains, which every strategy shares unchanged.
"""

from dace.config import Config
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.gpu_specialization.gpu_stream_scheduling import (
    AutoGPUStreamScheduler,
    GPUStreamSchedulingStrategy,
    PerComponentGPUStreamScheduler,
    per_state_stream_scheduler,
)
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import GPUStreamWiring

#: The strategy names ``compiler.cuda.gpu_stream_scheduler`` and :class:`GPUStreamPipeline` accept.
STREAM_SCHEDULERS = {
    "auto": AutoGPUStreamScheduler,
    "per_state": per_state_stream_scheduler,
    "per_component": PerComponentGPUStreamScheduler,
}


class GPUStreamPipeline(ppl.Pipeline):
    """Schedules, then wires, the GPU streams of a root SDFG whose library nodes are expanded. ``passes[0]`` is the
    strategy.

    :param strategy: A strategy, a name from :data:`STREAM_SCHEDULERS`, or ``None`` for
        ``compiler.cuda.gpu_stream_scheduler``.
    :raises ValueError: ``strategy`` names no strategy.
    """

    def __init__(self, strategy: GPUStreamSchedulingStrategy | str | None = None):
        if not isinstance(strategy, GPUStreamSchedulingStrategy):
            name = strategy or str(Config.get("compiler", "cuda", "gpu_stream_scheduler"))
            if name not in STREAM_SCHEDULERS:
                raise ValueError(
                    f"Unknown GPU stream scheduler {name!r}; choose one of {', '.join(sorted(STREAM_SCHEDULERS))}"
                )
            strategy = STREAM_SCHEDULERS[name]()
        super().__init__([strategy, GPUStreamWiring(strategy)])
