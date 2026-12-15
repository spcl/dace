# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""GPU specialization of a root SDFG: :class:`GPUCodegenPreprocessPipeline` prepares it for the experimental CUDA
codegen; :func:`gpu_specialize_offloaded` resolves the device schedules of an offloaded graph
(``finalize_for_target('gpu')`` calls it)."""

from dace import SDFG
from dace.config import Config
from dace.sdfg import nodes
from dace.transformation.interstate.move_map_invariant_if_up import hoist_invariant_guards
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.canonicalize.move_loop_into_map_gated import MoveLoopIntoMapGated
from dace.transformation.passes.demote_kernel_internal_arrays_to_scalars import DemoteKernelInternalArraysToScalars
from dace.transformation.passes.gpu_specialization.auto_specialize_kernels import AutoSpecializeKernels
from dace.transformation.passes.gpu_specialization.block_tile_kernels import BlockTileKernels
from dace.transformation.passes.gpu_specialization.codegen_preprocess_passes import (
    AddThreadBlockMaps,
    ExpandLibraryNodes,
    InferDefaultSchedulesAndStorages,
    ReinferConnectorTypes,
    SequentialMegakernelBodies,
    SynchronizeStreamUnawareGPUCallbacks,
)
from dace.transformation.passes.gpu_specialization.column_lane_kernels import ColumnLaneKernels
from dace.transformation.passes.gpu_specialization.contiguous_axis_to_threads import ContiguousAxisToThreads
from dace.transformation.passes.gpu_specialization.dynamic_row_kernels import DynamicRowKernels
from dace.transformation.passes.gpu_specialization.gpu_stream_scheduling import configured_stream_scheduler
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import GPUStreamWiring
from dace.transformation.passes.gpu_specialization.grid_stride_kernels import GridStrideKernels
from dace.transformation.passes.gpu_specialization.kernel_loops_to_threads import KernelLoopsToThreads
from dace.transformation.passes.gpu_specialization.privatize_scatter_per_block import PrivatizeScatterPerBlock
from dace.transformation.passes.gpu_specialization.promote_host_maps_to_kernels import PromoteHostMapsToKernels
from dace.transformation.passes.gpu_specialization.promote_warp_tiles import PromoteWarpTiles
from dace.transformation.passes.gpu_specialization.sequentialize_nested_device_scopes import (
    SequentializeNestedDeviceScopes,
)
from dace.transformation.passes.gpu_specialization.tile_kernels_coalesced import TileKernelsCoalesced
from dace.transformation.passes.insert_async_waits import InsertAsyncWaits
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies
from dace.transformation.passes.insert_memory_engine_bulk_copies import InsertMemoryEngineBulkCopies
from dace.transformation.passes.minimize_transients import MinimizeTransients
from dace.transformation.passes.move_array_out_of_kernel import MoveArrayOutOfKernel
from dace.transformation.passes.persistent_transients import MakeTransientsPersistent
from dace.transformation.passes.scalar_promotion import PromoteScalarOutputsToArrays


def gpu_specialize_offloaded(sdfg: SDFG) -> SDFG:
    """Resolve the device schedules of an offloaded ``sdfg``, in place.

    :param sdfg: An offloaded SDFG.
    :returns: The same ``sdfg`` instance.
    """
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
    # Each thread one 16-byte word of every unit-stride array, before the thread blocks below are cut.
    if Config.get("optimizer", "canonicalization", "gpu_auto_specialize"):
        AutoSpecializeKernels().apply_pass(sdfg, {})
    # An explicit thread block along the coalesced axis, each thread several points of an outer axis.
    factor = Config.get("optimizer", "canonicalization", "gpu_coarsen_factor")
    if factor > 1:
        TileKernelsCoalesced(factor=factor).apply_pass(sdfg, {})
    return sdfg


class GPUCodegenPreprocessPipeline(Pipeline):
    """Brings a root SDFG to the form the experimental CUDA codegen emits. Expects the dynamic thread-block and
    nested ``GPU_Device`` maps lowered."""

    def __init__(self, memory_engine_copies: bool | None = None):
        """
        :param memory_engine_copies: run ``InsertMemoryEngineBulkCopies``; ``None`` reads
                                     ``compiler.cuda.memory_engine_copies``.
        """
        # Order requirements:
        #   * MakeTransientsPersistent and MinimizeTransients right after MoveArrayOutOfKernel, so the arrays hoisted
        #     out of kernels are among the device buffers they decide
        #   * InsertMemoryEngineBulkCopies (optional) and InsertAsyncWaits after InsertExplicitCopies, which creates
        #     the copy nodes, and before ExpandLibraryNodes and AddThreadBlockMaps: the memory engine rejects a copy
        #     inside a thread-block map
        #   * The configured stream scheduler (auto depends on SplitStateByGPUClass) and GPUStreamWiring right after
        #     InsertExplicitCopies; ExpandLibraryNodes after them carries each library node's stream onto its expansion
        #   * SequentialMegakernelBodies after ExpandLibraryNodes and before AddThreadBlockMaps: an expansion or the
        #     default schedule can put a thread-block map in a megakernel, which would then go untiled
        #   * SynchronizeStreamUnawareGPUCallbacks after GPUStreamWiring
        #   * PromoteWarpTiles before AddThreadBlockMaps: a kernel with a pending ``is_warp_tile`` takes its
        #     thread-block level from the tile
        #   * MoveArrayOutOfKernel before AddThreadBlockMaps: host-side allocation sizes take no thread-block symbols
        #   * GridStrideKernels right after AddThreadBlockMaps, whose (GPU_Device, GPU_ThreadBlock) pair it folds
        #   * DemoteKernelInternalArraysToScalars before ReinferConnectorTypes, which types the reset connectors
        #   * PrivatizeScatterPerBlock after GridStrideKernels and DemoteKernelInternalArraysToScalars: it
        #     grid-strides the kernels it privatizes, and only codegen addresses its buffers
        #   * ReinferConnectorTypes last
        strategy = configured_stream_scheduler()
        scalar_promotion = PromoteScalarOutputsToArrays()
        scalar_promotion.gpu = True
        if memory_engine_copies is None:
            memory_engine_copies = Config.get_bool("compiler", "cuda", "memory_engine_copies")
        copy_selection = [InsertMemoryEngineBulkCopies(), InsertAsyncWaits()] if memory_engine_copies else []
        super().__init__(
            [
                InferDefaultSchedulesAndStorages(),
                scalar_promotion,
                MoveArrayOutOfKernel(),
                MakeTransientsPersistent(),
                MinimizeTransients(),
                InsertExplicitCopies(),
                *copy_selection,
                strategy,
                GPUStreamWiring(strategy),
                ExpandLibraryNodes(),
                SequentialMegakernelBodies(),
                SynchronizeStreamUnawareGPUCallbacks(),
                PromoteWarpTiles(),
                AddThreadBlockMaps(),
                GridStrideKernels(),
                DemoteKernelInternalArraysToScalars(),
                PrivatizeScatterPerBlock(),
                ReinferConnectorTypes(),
            ]
        )
