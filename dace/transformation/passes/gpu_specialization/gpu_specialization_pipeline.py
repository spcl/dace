# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The pipeline that prepares a root SDFG for the new GPU codegen."""

from dace.config import Config
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.gpu_specialization.codegen_preprocess_passes import (
    AddThreadBlockMaps,
    ExpandLibraryNodes,
    InferDefaultSchedulesAndStorages,
    ReinferConnectorTypes,
    SynchronizeStreamUnawareGPUCallbacks,
)
from dace.transformation.passes.gpu_specialization.distribute_over_chiplets import DistributeOverChiplets
from dace.transformation.passes.gpu_specialization.gpu_stream_scheduling import AutoGPUStreamScheduler
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import GPUStreamWiring
from dace.transformation.passes.gpu_specialization.read_range_elements_on_host import ReadRangeElementsOnHost
from dace.transformation.passes.gpu_specialization.stride_unsized_thread_block_maps import StrideUnsizedThreadBlockMaps
from dace.transformation.passes.gpu_specialization.synchronize_gpu_operations import SynchronizeGPUOperations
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
        #   * AutoGPUStreamScheduler (with its dependency SplitStateByGPUClass) and GPUStreamWiring right after
        #     InsertExplicitCopies; ExpandLibraryNodes after them carries each library node's stream onto its expansion
        #   * LowerStridedGPUMaps before MoveArrayOutOfKernel: arrays get a slice per thread rather than per iteration
        #   * MoveArrayOutOfKernel before AddThreadBlockMaps: host-side allocation sizes take no thread-block symbols
        #   * ConvertLengthOneArraysToScalars before PromoteScalarOutputsToArrays, which turns the scalars in GPU
        #     memory back into arrays
        #   * SynchronizeStreamUnawareGPUCallbacks after GPUStreamWiring
        #   * DistributeOverChiplets after ExpandLibraryNodes, which expands grid barriers, and after AddThreadBlockMaps,
        #     which makes a new kernel map
        #   * ReinferConnectorTypes last
        scheduler = AutoGPUStreamScheduler()
        scalar_promotion = PromoteScalarOutputsToArrays()
        scalar_promotion.gpu = True
        super().__init__(
            [
                InferDefaultSchedulesAndStorages(),
                ConvertLengthOneArraysToScalars(),
                scalar_promotion,
                StrideUnsizedThreadBlockMaps(),
                LowerStridedGPUMaps(),
                MoveArrayOutOfKernel(),
                ReadRangeElementsOnHost(),
                InsertExplicitCopies(),
                scheduler,
                GPUStreamWiring(scheduler),
                *([SynchronizeGPUOperations()] if Config.get_bool("compiler", "cuda", "syncdebug") else []),
                ExpandLibraryNodes(),
                SynchronizeStreamUnawareGPUCallbacks(),
                AddThreadBlockMaps(),
                DistributeOverChiplets(),
                ReinferConnectorTypes(),
            ]
        )
