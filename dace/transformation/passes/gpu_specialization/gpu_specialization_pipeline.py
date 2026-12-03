# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The pipeline that prepares a root SDFG for the experimental CUDA codegen."""

from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.demote_kernel_internal_arrays_to_scalars import DemoteKernelInternalArraysToScalars
from dace.transformation.passes.gpu_specialization.codegen_preprocess_passes import (
    AddThreadBlockMaps,
    ExpandLibraryNodes,
    InferDefaultSchedulesAndStorages,
    ReinferConnectorTypes,
    SynchronizeStreamUnawareGPUCallbacks,
)
from dace.transformation.passes.gpu_specialization.gpu_stream_scheduling import AutoGPUStreamScheduler
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import GPUStreamWiring
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies
from dace.transformation.passes.move_array_out_of_kernel import MoveArrayOutOfKernel
from dace.transformation.passes.scalar_promotion import PromoteScalarOutputsToArrays


class GPUCodegenPreprocessPipeline(Pipeline):
    """Brings a root SDFG to the form the experimental CUDA codegen emits. Expects the dynamic thread-block and
    nested ``GPU_Device`` maps lowered."""

    def __init__(self):
        # Order requirements:
        #   * AutoGPUStreamScheduler (with its dependency SplitStateByGPUClass) and GPUStreamWiring right after
        #     InsertExplicitCopies; ExpandLibraryNodes after them carries each library node's stream onto its expansion
        #   * MoveArrayOutOfKernel before AddThreadBlockMaps: host-side allocation sizes take no thread-block symbols
        #   * DemoteKernelInternalArraysToScalars before ReinferConnectorTypes, which types the reset connectors
        #   * SynchronizeStreamUnawareGPUCallbacks after GPUStreamWiring
        #   * ReinferConnectorTypes last
        strategy = AutoGPUStreamScheduler()
        scalar_promotion = PromoteScalarOutputsToArrays()
        scalar_promotion.gpu = True
        super().__init__(
            [
                InferDefaultSchedulesAndStorages(),
                scalar_promotion,
                MoveArrayOutOfKernel(),
                InsertExplicitCopies(),
                strategy,
                GPUStreamWiring(strategy),
                ExpandLibraryNodes(),
                SynchronizeStreamUnawareGPUCallbacks(),
                AddThreadBlockMaps(),
                DemoteKernelInternalArraysToScalars(),
                ReinferConnectorTypes(),
            ]
        )
