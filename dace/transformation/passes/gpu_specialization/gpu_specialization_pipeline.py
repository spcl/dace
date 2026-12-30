# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The pipeline that prepares a root SDFG for the new GPU codegen."""

from dace.config import Config
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.gpu_specialization.codegen_preprocess_passes import (
    AddThreadBlockMaps,
    ExpandForKernelBarriers,
    InferDefaultSchedulesAndStorages,
    ReinferConnectorTypes,
)
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import GPUStreamWiring
from dace.transformation.passes.gpu_specialization.insert_debug_syncs import InsertDebugSyncs
from dace.transformation.passes.gpu_specialization.insert_host_waits import InsertHostWaits
from dace.transformation.passes.gpu_specialization.read_range_elements_on_host import ReadRangeElementsOnHost
from dace.transformation.passes.gpu_specialization.run_serial_work_once import RunSerialWorkOnce
from dace.transformation.passes.gpu_specialization.stride_unsized_thread_block_maps import StrideUnsizedThreadBlockMaps
from dace.transformation.passes.gpu_strided_maps import LowerStridedGPUMaps
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies
from dace.transformation.passes.length_one_array_scalar_conversion import ConvertLengthOneArraysToScalars
from dace.transformation.passes.move_array_out_of_kernel import MoveArrayOutOfKernel
from dace.transformation.passes.scalar_promotion import PromoteScalarOutputsToArrays


class GPUCodegenPreprocessPipeline(Pipeline):
    """Brings a root SDFG to the form the new GPU codegen emits. Expects the dynamic thread-block and
    nested ``GPU_Device`` maps lowered."""

    def __init__(self):
        # Order requirements:
        #   * ReadRangeElementsOnHost before InsertExplicitCopies, which lowers its reads of GPU memory
        #   * GPUStreamWiring and InsertHostWaits after both, which add copies; ExpandForKernelBarriers after them carries
        #     each library node's stream onto its expansion
        #   * LowerStridedGPUMaps before MoveArrayOutOfKernel: arrays get a slice per thread rather than per iteration
        #   * MoveArrayOutOfKernel before AddThreadBlockMaps: host-side allocation sizes take no thread-block symbols
        #   * ConvertLengthOneArraysToScalars before PromoteScalarOutputsToArrays, which turns the scalars in GPU
        #     memory back into arrays
        #   * ReinferConnectorTypes last
        scalar_promotion = PromoteScalarOutputsToArrays()
        scalar_promotion.gpu = True
        super().__init__(
            [
                InferDefaultSchedulesAndStorages(),
                RunSerialWorkOnce(),
                ConvertLengthOneArraysToScalars(),
                scalar_promotion,
                StrideUnsizedThreadBlockMaps(),
                LowerStridedGPUMaps(),
                MoveArrayOutOfKernel(),
                ReadRangeElementsOnHost(),
                InsertExplicitCopies(),
                GPUStreamWiring(),
                InsertHostWaits(),
                *([InsertDebugSyncs()] if Config.get_bool("compiler", "cuda", "syncdebug") else []),
                ExpandForKernelBarriers(),
                AddThreadBlockMaps(),
                ReinferConnectorTypes(),
            ]
        )
