# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""GPU specialization pipelines, both acting on the root SDFG only:
:class:`GPUCodegenPreprocessPipeline` prepares an SDFG for the experimental codegen, and
:class:`GPUStreamPipeline` runs just the stream scheduler and wirer on a post-expansion SDFG.
:func:`gpu_specialize_offloaded` resolves the device schedules of an offloaded graph
(``finalize_for_target('gpu')`` calls it).
"""

from dace import SDFG
from dace.config import Config
from dace.sdfg import nodes
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.gpu_specialization.gpu_stream_scheduling import (
    AutoGPUStreamScheduler,
    GPUStreamSchedulingStrategy,
)
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import GPUStreamWiring


def gpu_specialize_offloaded(sdfg: SDFG) -> SDFG:
    """Resolve the device schedules of an offloaded ``sdfg``, in place.

    :param sdfg: An offloaded SDFG.
    :returns: The same ``sdfg`` instance.
    """
    from dace.transformation.interstate.move_map_invariant_if_up import hoist_invariant_guards
    from dace.transformation.passes.canonicalize.move_loop_into_map_gated import MoveLoopIntoMapGated
    from dace.transformation.passes.gpu_specialization.block_tile_kernels import BlockTileKernels
    from dace.transformation.passes.gpu_specialization.column_lane_kernels import ColumnLaneKernels
    from dace.transformation.passes.gpu_specialization.contiguous_axis_to_threads import ContiguousAxisToThreads
    from dace.transformation.passes.gpu_specialization.dynamic_row_kernels import DynamicRowKernels
    from dace.transformation.passes.gpu_specialization.kernel_loops_to_threads import KernelLoopsToThreads
    from dace.transformation.passes.gpu_specialization.promote_host_maps_to_kernels import PromoteHostMapsToKernels
    from dace.transformation.passes.gpu_specialization.sequentialize_nested_device_scopes import (
        SequentializeNestedDeviceScopes,
    )

    # A guard left between two maps splits the kernel, so it goes all the way up or stays.
    hoist_invariant_guards(sdfg, require_full_hoist=True)
    # A loop around a single-iteration kernel launches it once per trip; running the loop inside is one launch.
    MoveLoopIntoMapGated(target="gpu", single_iteration_only=True).apply_pass(sdfg, {})
    # A ``specialize`` node (MatMul) becomes the node it stands for during implementation selection;
    # becoming it here lets the promotion below see what will actually run.
    for node, state in list(sdfg.all_nodes_recursive()):
        if isinstance(node, nodes.LibraryNode) and (node.implementation or node.default_implementation) == "specialize":
            node.expand(state)
    # A host map that only launches device work is the kernel; everything below resolves its nesting.
    PromoteHostMapsToKernels().apply_pass(sdfg, {})
    # A kernel whose threads each walk a parallel loop alone (a level loop moved into its plane kernel) gives the
    # loop's iterations to the threads.
    KernelLoopsToThreads().apply_pass(sdfg, {})
    # For ``map JK { work; map JL }``, ContiguousAxisToThreads makes JL a thread dimension. It runs first
    # because SequentializeNestedDeviceScopes would otherwise pin JL sequential.
    ContiguousAxisToThreads().apply_pass(sdfg, {})
    # A column kernel (a level loop around maps over one column axis) runs a block per outer iteration, a lane per
    # column, before the general tiling below would stride its columns over a fixed block.
    ColumnLaneKernels().apply_pass(sdfg, {})
    # A row whose range is read from memory (CSR) is load-balanced at run time when gpu_dynamic_maps is set.
    DynamicRowKernels().apply_pass(sdfg, {})
    # What stays nested gets a block per outer iteration and its inner maps across the lanes, where
    # running the body once per lane is sound; the rest is pinned sequential below.
    BlockTileKernels().apply_pass(sdfg, {})
    SequentializeNestedDeviceScopes().apply_pass(sdfg, {})
    # An explicit thread block along the coalesced axis, each thread several points of an outer axis.
    factor = Config.get("optimizer", "canonicalization", "gpu_coarsen_factor")
    if factor > 1:
        from dace.transformation.passes.gpu_specialization.tile_kernels_coalesced import TileKernelsCoalesced

        TileKernelsCoalesced(factor=factor).apply_pass(sdfg, {})
    return sdfg


class GPUStreamPipeline(Pipeline):
    """Post-expansion GPU stream lowering: scheduling, then wiring.

    Expects libnodes already flattened via ``sdfg.expand_library_nodes(recursive=True)``. Each pass
    owns its re-entry semantics -- scheduling is idempotent, wiring is single-shot -- so the pipeline
    needs no guard of its own.
    """

    def __init__(self, scheduling_strategy: GPUStreamSchedulingStrategy | None = None):
        if scheduling_strategy is None:
            scheduling_strategy = AutoGPUStreamScheduler(
                synchronize_on_exit=Config.get("compiler", "cuda", "synchronize_on_exit")
            )
        elif not isinstance(scheduling_strategy, GPUStreamSchedulingStrategy):
            raise TypeError(
                f"scheduling_strategy must be a GPUStreamSchedulingStrategy instance, "
                f"got {type(scheduling_strategy).__name__}."
            )
        self._scheduling_strategy = scheduling_strategy
        super().__init__([scheduling_strategy, GPUStreamWiring(scheduling_strategy)])


class GPUCodegenPreprocessPipeline(Pipeline):
    """One-shot GPU-codegen preparation: every transformation that brings an SDFG to a state the
    experimental CUDA codegen can emit. The constructor documents the sequencing constraints."""

    def __init__(self, memory_engine_copies: bool | None = None):
        """
        :param memory_engine_copies: run ``InsertMemoryEngineBulkCopies``; ``None`` defers to
                                     ``compiler.cuda.memory_engine_copies``.
        """
        # Local imports: avoid circular import in ``dace.transformation`` package init.
        from dace.transformation.passes.demote_kernel_internal_arrays_to_scalars import (
            DemoteKernelInternalArraysToScalars,
        )
        from dace.transformation.passes.gpu_specialization.codegen_preprocess_passes import (
            AddThreadBlockMaps,
            ExpandLibraryNodes,
            InferDefaultSchedulesAndStorages,
            ReinferConnectorTypes,
            SequentialMegakernelBodies,
            SynchronizeStreamUnawareGPUCallbacks,
        )
        from dace.transformation.passes.gpu_specialization.grid_stride_kernels import GridStrideKernels
        from dace.transformation.passes.gpu_specialization.privatize_scatter_per_block import PrivatizeScatterPerBlock
        from dace.transformation.passes.gpu_specialization.promote_warp_tiles import PromoteWarpTiles
        from dace.transformation.passes.insert_async_waits import InsertAsyncWaits
        from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies
        from dace.transformation.passes.insert_memory_engine_bulk_copies import InsertMemoryEngineBulkCopies
        from dace.transformation.passes.lower_nested_gpu_device_maps import NestedGPUDeviceMapLowering
        from dace.transformation.passes.minimize_transients import MinimizeTransients
        from dace.transformation.passes.move_array_out_of_kernel import MoveArrayOutOfKernel
        from dace.transformation.passes.persistent_transients import MakeTransientsPersistent
        from dace.transformation.passes.scalar_promotion import PromoteScalarOutputsToArrays

        # Order constraints:
        #   * NestedGPUDeviceMapLowering first -- everything downstream assumes one-level kernels.
        #   * scheduler after ExpandLibraryNodes -- it would miss opaque libnodes.
        #   * SequentialMegakernelBodies after ExpandLibraryNodes and before AddThreadBlockMaps -- an expansion or the
        #     default schedule can put a thread-block map in a megakernel, which would then go untiled.
        #   * PromoteWarpTiles before AddThreadBlockMaps -- canonicalize promotes a pending ``is_warp_tile``
        #     before choosing a block size; a graph that reaches codegen with one still pending gets its
        #     thread-block level from the tile, not a second one on top of it.
        #   * MakeTransientsPersistent, MinimizeTransients right after MoveArrayOutOfKernel -- device buffers are decided once,
        #     the arrays hoisted out of kernels included (canon finalize leaves device reuse to this point).
        #   * AddThreadBlockMaps after the MoveArrayOutOfKernel hoist -- tiling first leaks the
        #     inner-map outer-loop symbol into host-side cudaMalloc sizes.
        #   * GridStrideKernels right after AddThreadBlockMaps -- it folds the (GPU_Device, GPU_ThreadBlock)
        #     pair that pass creates and keeps its block width.
        #   * DemoteKernelInternalArraysToScalars before ReinferConnectorTypes -- it resets the
        #     connectors that re-inference then re-derives as scalar references.
        #   * PrivatizeScatterPerBlock after GridStrideKernels and DemoteKernelInternalArraysToScalars -- it
        #     grid-strides the kernels it privatizes itself, and its buffers are only ever addressed by codegen.
        #   * SynchronizeStreamUnawareGPUCallbacks after wiring -- its fence takes no stream connector.
        #   * ReinferConnectorTypes last -- earlier passes mutate NestedSDFG connector descriptors.
        #   * InsertMemoryEngineBulkCopies (optional) between InsertExplicitCopies, which creates the copy
        #     nodes, and ExpandLibraryNodes; before AddThreadBlockMaps, whose thread-block map would enclose
        #     the copies, which the memory engine rejects. InsertAsyncWaits right after it, before expansion.
        strategy = AutoGPUStreamScheduler(synchronize_on_exit=Config.get("compiler", "cuda", "synchronize_on_exit"))
        scalar_promotion = PromoteScalarOutputsToArrays()
        scalar_promotion.gpu = True
        # The code generator validates the lowered SDFG when asked; the pass would validate it again.
        lower_nested_maps = NestedGPUDeviceMapLowering()
        lower_nested_maps.validate = False
        if memory_engine_copies is None:
            memory_engine_copies = Config.get_bool("compiler", "cuda", "memory_engine_copies")
        # Memory engine loads are asynchronous by default: Their waits are placed before expansion
        copy_selection = [InsertMemoryEngineBulkCopies(), InsertAsyncWaits()] if memory_engine_copies else []
        super().__init__(
            [
                InferDefaultSchedulesAndStorages(),
                lower_nested_maps,
                scalar_promotion,
                MoveArrayOutOfKernel(),
                MakeTransientsPersistent(),
                MinimizeTransients(),
                InsertExplicitCopies(),
                *copy_selection,
                ExpandLibraryNodes(),
                SequentialMegakernelBodies(),
                strategy,
                GPUStreamWiring(strategy),
                SynchronizeStreamUnawareGPUCallbacks(),
                PromoteWarpTiles(),
                AddThreadBlockMaps(),
                GridStrideKernels(),
                DemoteKernelInternalArraysToScalars(),
                PrivatizeScatterPerBlock(),
                ReinferConnectorTypes(),
            ]
        )
