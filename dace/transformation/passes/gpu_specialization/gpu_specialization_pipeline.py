# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The pipeline that prepares a root SDFG for the experimental CUDA codegen."""

from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.gpu_specialization.gpu_stream_scheduling import AutoGPUStreamScheduler
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import GPUStreamWiring


class GPUCodegenPreprocessPipeline(Pipeline):
    """One-shot GPU-codegen preparation: every transformation that brings an SDFG to a state the
    experimental CUDA codegen can emit. The constructor documents the sequencing constraints."""

    def __init__(self):
        # Local imports: avoid circular import in ``dace.transformation`` package init.
        from dace.transformation.passes.demote_kernel_internal_arrays_to_scalars import (
            DemoteKernelInternalArraysToScalars,
        )
        from dace.transformation.passes.gpu_specialization.codegen_preprocess_passes import (
            AddThreadBlockMaps,
            ExpandLibraryNodes,
            InferDefaultSchedulesAndStorages,
            ReinferConnectorTypes,
            SynchronizeStreamUnawareGPUCallbacks,
        )
        from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies
        from dace.transformation.passes.move_array_out_of_kernel import MoveArrayOutOfKernel
        from dace.transformation.passes.scalar_promotion import PromoteScalarOutputsToArrays

        # The codegen entry point has already lowered dynamic thread-block and nested device maps.
        # Order constraints:
        #   * scheduler after ExpandLibraryNodes -- it would miss opaque libnodes.
        #   * AddThreadBlockMaps after the MoveArrayOutOfKernel hoist -- tiling first leaks the
        #     inner-map outer-loop symbol into host-side cudaMalloc sizes.
        #   * DemoteKernelInternalArraysToScalars before ReinferConnectorTypes -- it resets the
        #     connectors that re-inference then re-derives as scalar references.
        #   * SynchronizeStreamUnawareGPUCallbacks after wiring -- its fence takes no stream connector.
        #   * ReinferConnectorTypes last -- earlier passes mutate NestedSDFG connector descriptors.
        strategy = AutoGPUStreamScheduler()
        scalar_promotion = PromoteScalarOutputsToArrays()
        scalar_promotion.gpu = True
        super().__init__(
            [
                InferDefaultSchedulesAndStorages(),
                scalar_promotion,
                MoveArrayOutOfKernel(),
                InsertExplicitCopies(),
                ExpandLibraryNodes(),
                strategy,
                GPUStreamWiring(strategy),
                SynchronizeStreamUnawareGPUCallbacks(),
                AddThreadBlockMaps(),
                DemoteKernelInternalArraysToScalars(),
                ReinferConnectorTypes(),
            ]
        )
