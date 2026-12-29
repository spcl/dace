# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Stream and host waits of the GPU work of a program, in one pipeline."""

from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import GPUStreamWiring
from dace.transformation.passes.gpu_specialization.insert_host_waits import InsertHostWaits
from dace.transformation.passes.gpu_specialization.read_range_elements_on_host import ReadRangeElementsOnHost
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies


class GPUStreamPipeline(ppl.Pipeline):
    """Makes every GPU copy of a root SDFG explicit, puts its GPU work on one stream, and makes the host wait where it
    needs the results. The new GPU code generator does the same for an SDFG that has no stream yet."""

    def __init__(self):
        super().__init__([ReadRangeElementsOnHost(), InsertExplicitCopies(), GPUStreamWiring(), InsertHostWaits()])
