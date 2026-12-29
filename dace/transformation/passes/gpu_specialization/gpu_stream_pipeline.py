# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""GPU stream scheduling in one pipeline.

The passes run in this order (``depends_on`` pulls in the first two)::

    InsertExplicitCopies                     GPU copies become CopyLibraryNodes
    AutoGPUStreamScheduler                   sets Node.gpu_stream_id
    GPUStreamWiring                          allocates gpu_streams and chains the consumers of the stream
    InsertHostWaits                          makes the host wait where it needs the results of GPU work
"""

from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.gpu_specialization.gpu_stream_scheduling import AutoGPUStreamScheduler
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import GPUStreamWiring
from dace.transformation.passes.gpu_specialization.insert_host_waits import InsertHostWaits


class GPUStreamPipeline(ppl.Pipeline):
    """Schedules, then wires, the GPU stream of a root SDFG."""

    def __init__(self):
        super().__init__([AutoGPUStreamScheduler(), GPUStreamWiring(), InsertHostWaits()])
