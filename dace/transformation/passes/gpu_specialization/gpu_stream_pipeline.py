# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""GPU stream scheduling in one pipeline.

The passes run in this order (``depends_on`` pulls in the first two)::

    InsertExplicitCopies                     GPU copies become CopyLibraryNodes
    SplitStateByGPUClass                     splits a state that mixes host and GPU work
    AutoGPUStreamScheduler.assign_streams    sets Node.gpu_stream_id on the root SDFG
    GPUStreamWiring                          allocates gpu_streams, chains the consumers of the stream, then calls
                                             AutoGPUStreamScheduler.insert_syncs (Sync nodes, sync states)
"""

from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.gpu_specialization.gpu_stream_scheduling import AutoGPUStreamScheduler
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import GPUStreamWiring


class GPUStreamPipeline(ppl.Pipeline):
    """Schedules, then wires, the GPU stream of a root SDFG."""

    def __init__(self):
        scheduler = AutoGPUStreamScheduler()
        super().__init__([scheduler, GPUStreamWiring(scheduler)])
