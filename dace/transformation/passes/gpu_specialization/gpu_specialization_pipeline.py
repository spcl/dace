# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU specialization of a root SDFG: :class:`GPUCodegenPreprocessPipeline` prepares it for the experimental CUDA
codegen; :func:`gpu_specialize_offloaded` resolves the device schedules of an offloaded graph
(``finalize_for_target('gpu')`` calls it)."""

import dataclasses

from dace import SDFG
from dace.sdfg import nodes
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.canonicalize.guards import hoist_invariant_guards
from dace.transformation.passes.canonicalize.move_loop_into_map_gated import MoveLoopIntoMapGated
from dace.transformation.passes.demote_kernel_internal_arrays_to_scalars import DemoteKernelInternalArraysToScalars
from dace.transformation.passes.gpu_specialization.accumulate_in_registers import accumulate_in_registers
from dace.transformation.passes.gpu_specialization.auto_specialize_kernels import AutoSpecializeKernels
from dace.transformation.passes.gpu_specialization.block_tile_kernels import BlockTileKernels
from dace.transformation.passes.gpu_specialization.codegen_preprocess_passes import (
    AddThreadBlockMaps,
    ExpandLibraryNodesOutsideTileKernels,
    InferDefaultSchedulesAndStorages,
    ReinferConnectorTypes,
    SequentialMegakernelBodies,
    SynchronizeStreamUnawareGPUCallbacks,
)
from dace.transformation.passes.gpu_specialization.column_lane_kernels import ColumnLaneKernels
from dace.transformation.passes.gpu_specialization.contiguous_axis_to_threads import ContiguousAxisToThreads
from dace.transformation.passes.gpu_specialization.dynamic_row_kernels import DynamicRowKernels
from dace.transformation.passes.gpu_specialization.gpu_stream_scheduling import AutoGPUStreamScheduler
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import GPUStreamWiring
from dace.transformation.passes.gpu_specialization.grid_stride_kernels import GridStrideKernels
from dace.transformation.passes.gpu_specialization.kernel_loops_to_threads import KernelLoopsToThreads
from dace.transformation.passes.gpu_specialization.promote_host_maps_to_kernels import PromoteHostMapsToKernels
from dace.transformation.passes.gpu_specialization.read_range_elements_on_host import ReadRangeElementsOnHost
from dace.transformation.passes.gpu_specialization.scatter_reduce_passes import (
    ExpandScatterReduce,
    LiftScatterToScatterReduce,
    SpecializeScatterReduce,
)
from dace.transformation.passes.gpu_specialization.sequentialize_nested_device_scopes import (
    SequentializeNestedDeviceScopes,
)
from dace.transformation.passes.gpu_specialization.split_thread_loops import split_thread_loops
from dace.transformation.passes.gpu_specialization.tile_kernels_coalesced import TileKernelsCoalesced
from dace.transformation.passes.gpu_specialization.tile_unsized_thread_block_maps import TileUnsizedThreadBlockMaps
from dace.transformation.passes.insert_async_waits import InsertAsyncWaits
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies
from dace.transformation.passes.minimize_transients import MinimizeTransients
from dace.transformation.passes.move_array_out_of_kernel import MoveArrayOutOfKernel
from dace.transformation.passes.persistent_transients import MakeTransientsPersistent
from dace.transformation.passes.scalar_promotion import PromoteScalarOutputsToArrays


@dataclasses.dataclass(frozen=True)
class GPUSpecializationOptions:
    """The choices of :func:`gpu_specialize_offloaded`.

    :param auto_specialize: run ``AutoSpecializeKernels`` (each thread one 16-byte word of every unit-stride array).
    :param coarsen_factor: points of an outer axis per thread of the coalesced thread block; 1 leaves the kernels
                           untiled.
    :param dynamic_maps: load-balance a row whose range is read from memory (CSR) at run time.
    """

    auto_specialize: bool = True
    coarsen_factor: int = 4
    dynamic_maps: bool = False


def gpu_specialize_offloaded(sdfg: SDFG, options: GPUSpecializationOptions = GPUSpecializationOptions()) -> SDFG:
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
    # A row whose range is read from memory (CSR) is load-balanced at run time
    if options.dynamic_maps:
        DynamicRowKernels().apply_pass(sdfg, {})
    # What stays nested gets a block per outer iteration and its inner maps across the lanes, where
    # running the body once per lane is sound; the rest is pinned sequential below.
    BlockTileKernels().apply_pass(sdfg, {})
    SequentializeNestedDeviceScopes().apply_pass(sdfg, {})
    # Each thread one 16-byte word of every unit-stride array, before the thread blocks below are cut.
    if options.auto_specialize:
        AutoSpecializeKernels().apply_pass(sdfg, {})
    # An explicit thread block along the coalesced axis, each thread several points of an outer axis.
    if options.coarsen_factor > 1:
        TileKernelsCoalesced(factor=options.coarsen_factor).apply_pass(sdfg, {})
    # Every loop left in a kernel is a single thread's: independent parts of it share its cache only one at a time.
    split_thread_loops(sdfg)
    # A sum that stays one thread's loop accumulates in a register, not in the element it ends in
    accumulate_in_registers(sdfg)
    return sdfg


class GPUCodegenPreprocessPipeline(Pipeline):
    """Brings a root SDFG to the form the experimental CUDA codegen emits. Expects the dynamic thread-block and
    nested ``GPU_Device`` maps lowered."""

    def __init__(self):
        # Order requirements:
        #   * ReadRangeElementsOnHost after the scalar promotion, which turns device scalars into arrays, and after
        #     MinimizeTransients, which would fold the host scalar back into its array; before InsertExplicitCopies and
        #     InsertAsyncWaits, which place the copy of an element from the device and its wait
        #   * MakeTransientsPersistent and MinimizeTransients right after MoveArrayOutOfKernel, so the arrays hoisted
        #     out of kernels are among the device buffers they decide
        #   * InsertAsyncWaits after InsertExplicitCopies, which creates the copy nodes, and before ExpandLibraryNodesOutsideTileKernels and
        #     AddThreadBlockMaps; memory engine copies are selected beforehand by the user (InsertMemoryEngineBulkCopies)
        #   * The configured stream scheduler (auto depends on SplitStateByGPUClass) and GPUStreamWiring right after
        #     InsertExplicitCopies; ExpandLibraryNodesOutsideTileKernels after them carries each library node's stream onto its expansion
        #   * SequentialMegakernelBodies after ExpandLibraryNodesOutsideTileKernels and before AddThreadBlockMaps: an expansion or the
        #     default schedule can put a thread-block map in a megakernel, which would then go untiled
        #   * TileUnsizedThreadBlockMaps after SequentialMegakernelBodies, which leaves fewer thread-block maps, and
        #     before AddThreadBlockMaps, which infers the block sizes
        #   * SynchronizeStreamUnawareGPUCallbacks after GPUStreamWiring
        #   * MoveArrayOutOfKernel before AddThreadBlockMaps: host-side allocation sizes take no thread-block symbols
        #   * GridStrideKernels right after AddThreadBlockMaps, whose (GPU_Device, GPU_ThreadBlock) pair it folds
        #   * DemoteKernelInternalArraysToScalars before ReinferConnectorTypes, which types the reset connectors
        #   * LiftScatterToScatterReduce, SpecializeScatterReduce and ExpandScatterReduce after GridStrideKernels and
        #     DemoteKernelInternalArraysToScalars: the node holds the kernel in its final shape, and the expansion
        #     grid-strides the kernels it privatizes in global memory
        #   * ReinferConnectorTypes last
        strategy = AutoGPUStreamScheduler()
        scalar_promotion = PromoteScalarOutputsToArrays()
        scalar_promotion.gpu = True
        super().__init__(
            [
                InferDefaultSchedulesAndStorages(),
                scalar_promotion,
                MoveArrayOutOfKernel(),
                MakeTransientsPersistent(),
                MinimizeTransients(),
                ReadRangeElementsOnHost(),
                InsertExplicitCopies(),
                InsertAsyncWaits(),
                strategy,
                GPUStreamWiring(strategy),
                ExpandLibraryNodesOutsideTileKernels(),
                SequentialMegakernelBodies(),
                TileUnsizedThreadBlockMaps(),
                SynchronizeStreamUnawareGPUCallbacks(),
                AddThreadBlockMaps(),
                GridStrideKernels(),
                DemoteKernelInternalArraysToScalars(),
                LiftScatterToScatterReduce(),
                SpecializeScatterReduce(),
                ExpandScatterReduce(),
                ReinferConnectorTypes(),
            ]
        )
