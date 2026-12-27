# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Automatic optimization routines for SDFGs.

The optimizations are implemented by the passes of :class:`~dace.transformation.auto.pipeline.AutoOptimizePass`. The
functions in this module apply (parts of) that pipeline.
"""

from collections.abc import Callable

from dace import dtypes
from dace.sdfg import SDFG, nodes
from dace.sdfg.graph import SubgraphView
from dace.sdfg.state import ControlFlowRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation.auto.data_placement import ApplyGPUStorage, MoveSmallArraysToStack, interstate_read_names
from dace.transformation.auto.fusion import GreedySubgraphFusion, SimplifyAndFuseMaps, StencilFusion
from dace.transformation.auto.library_nodes import SetFastImplementations, find_fast_library
from dace.transformation.auto.pipeline import AutoOptimizePass
from dace.transformation.auto.wcr_tiling import TileWCRs
from dace.transformation.passes.full_map_fusion import FullMapFusion
from dace.transformation.passes.persistent_transients import MakeTransientsPersistent

GraphViewType = SDFG | SDFGState | SubgraphView | ControlFlowRegion

__all__ = [
    "apply_gpu_storage",
    "auto_optimize",
    "find_fast_library",
    "greedy_fuse",
    "interstate_read_names",
    "make_transients_persistent",
    "move_small_arrays_to_stack",
    "set_fast_implementations",
    "tile_wcrs",
]


def greedy_fuse(
    graph_or_subgraph: GraphViewType,
    validate_all: bool,
    device: dtypes.DeviceType = dtypes.DeviceType.CPU,
    recursive: bool = True,
    stencil: bool = False,
    stencil_tile=None,
    permutations_only: bool = True,
    expand_reductions: bool = False,
) -> None:
    """
    Greedily fuses maps of an SDFG or graph, operating in-place. SDFGs are also simplified.

    :param graph_or_subgraph: SDFG, SDFGState or Subgraph
    :param validate_all: Validate the SDFG after each fusion pass
    :param device: Device type to specialize for
    :param recursive: Fuse recursively within (fused and unfused) scopes
    :param stencil: Perform stencil fusion instead of regular fusion
    :param stencil_tile: StencilTiling Tile size, default if None
    :param permutations_only: Disallow splitting of maps during MultiExpansion stage
    :param expand_reductions: Expand all reduce nodes before fusion
    """
    if stencil:
        fusion = StencilFusion(
            tile_strides=stencil_tile or (1,), unroll_loops=device == dtypes.DeviceType.GPU, recursive=recursive
        )
    else:
        fusion = GreedySubgraphFusion(recursive, permutations_only, expand_reductions)

    if isinstance(graph_or_subgraph, SDFG):
        sdfg = graph_or_subgraph
        ppl.Pipeline([SimplifyAndFuseMaps(validate_all=validate_all), fusion]).apply_pass(sdfg, {})
    else:
        if isinstance(graph_or_subgraph, SubgraphView):
            sdfg = graph_or_subgraph.graph.sdfg
        else:
            sdfg = graph_or_subgraph.sdfg
            # Fuse the more trivial cases first
            FullMapFusion(
                strict_dataflow=True, validate=False, validate_all=validate_all, perform_horizontal_map_fusion=False
            ).apply_pass(sdfg, {})
        fusion.fuse(graph_or_subgraph)

    if validate_all:
        sdfg.validate()


def tile_wcrs(
    graph_or_subgraph: GraphViewType, validate_all: bool, prefer_partial_parallelism: bool | None = None
) -> None:
    """
    Tiles parallel write-conflict resolution maps in an SDFG, state,
    or subgraphs thereof. Reduces the number of atomic operations by tiling
    and introducing transient arrays to accumulate atomics on.

    :param graph_or_subgraph: The SDFG/state/subgraph to optimize within.
    :param validate_all: If True, validates the SDFG after tiling.
    :param prefer_partial_parallelism: If set, prefers extracting non-conflicted
                                       map dimensions over tiling WCR map (may
                                       not perform well if parallel dimensions
                                       are small).
    :note: This function operates in-place.
    """
    TileWCRs(prefer_partial_parallelism=prefer_partial_parallelism).tile(graph_or_subgraph)
    if validate_all:
        graph = graph_or_subgraph.graph if isinstance(graph_or_subgraph, SubgraphView) else graph_or_subgraph
        graph.sdfg.validate()


def move_small_arrays_to_stack(sdfg: SDFG) -> None:
    """
    Set all Default storage types that are constant sized and less than
    the auto-tile size to the stack (as StorageType.Register).

    :param sdfg: The SDFG to operate on.
    :note: Operates in-place on the SDFG.
    """
    MoveSmallArraysToStack().apply_pass(sdfg, {})


def set_fast_implementations(
    sdfg: SDFG,
    device: dtypes.DeviceType,
    blocklist: list[str] | None = None,
    find_fast_library_fn: Callable[[dtypes.DeviceType], list[str]] | None = None,
    selects: Callable[[nodes.LibraryNode, SDFGState], bool] | None = None,
) -> None:
    """
    Set fast library node implementations for the given device

    :param sdfg: The SDFG to optimize.
    :param device: the device to optimize for.
    :param blocklist: list of disallowed implementations.
    :param find_fast_library_fn: function that returns the prioritized list of
                                  implementations for the given device, which will take priority over
                                  the built-in ``find_fast_library`` function.
    :param selects: if given, only the library nodes it accepts (node, state) are touched.
    :note: Operates in-place on the given SDFG.
    """
    priority = find_fast_library_fn(device) if find_fast_library_fn is not None else None
    SetFastImplementations(device, priority, blocklist).set_implementations(sdfg, selects)


def make_transients_persistent(
    sdfg: SDFG, device: dtypes.DeviceType, toplevel_only: bool = True
) -> dict[int, set[str]]:
    """
    Helper function to change several storage and scheduling properties

        * Makes non-view array lifetimes persistent, with some restrictions depending on the device

    The promotion itself is :class:`~dace.transformation.passes.persistent_transients.MakeTransientsPersistent`:
    arrays outside every scope whose size reads only top-level parameters that are never reassigned.

    :param sdfg: SDFG
    :param device: Device type
    :param toplevel_only: If True, only converts access nodes that do not appear in any scope.
    :return: A dictionary mapping SDFG IDs to a set of transient arrays that were made persistent.
    """
    # The device is not passed on: the pass would reset the nonatomic WCR edges of a GPU, which the caller may have proven
    persistent = MakeTransientsPersistent(toplevel_only=toplevel_only).apply_pass(sdfg, {}) or {}
    # Callers may index any cfg_id; the pass returns None where nothing qualified
    return {nsdfg.cfg_id: persistent.get(nsdfg.cfg_id, set()) for nsdfg in sdfg.all_sdfgs_recursive()}


def apply_gpu_storage(sdfg: SDFG) -> None:
    """Changes the storage of the SDFG's input and output arrays to GPU global memory. Scalars stay on the host."""
    ApplyGPUStorage().apply_pass(sdfg, {})


def auto_optimize(
    sdfg: SDFG,
    device: dtypes.DeviceType,
    validate: bool = True,
    validate_all: bool = False,
    symbols: dict[str, int] | None = None,
    use_gpu_storage: bool = False,
    find_fast_library_fn: Callable[[dtypes.DeviceType], list[str]] | None = None,
    expand: bool = True,
) -> SDFG:
    """
    Optimizes a given SDFG to decent performance with the default heuristics of
    :class:`~dace.transformation.auto.pipeline.AutoOptimizePass`. Use that class directly to set other parameters or to
    skip parts of the pipeline.

    :param sdfg: The SDFG to optimize.
    :param device: the device to optimize for.
    :param validate: If True, validates the SDFG after all transformations
                     have been applied.
    :param validate_all: If True, validates the SDFG after every step.
    :param symbols: Optional dict that maps symbols (str/symbolic) to int/float
    :param use_gpu_storage: If True, changes the storage of non-transient data to GPU global memory.
    :param find_fast_library_fn: Optional function that returns the prioritized list of
                                 implementations for the given device, which will take priority over
                                 the existing set of fast libraries found using auto-optimize.
    :param expand: If True (default), select fast library implementations for the device. Library
                   nodes are left un-expanded either way -- codegen expands whatever remains -- so
                   this only decides whether ``implementation`` is set.
    :return: The optimized SDFG.
    :note: Operates in-place on the given SDFG.
    :note: This function is still experimental and may harm correctness in
           certain cases. Please report an issue if it does.
    """
    AutoOptimizePass(
        device=device,
        symbols=symbols,
        use_gpu_storage=use_gpu_storage,
        library_priority=find_fast_library_fn(device) if find_fast_library_fn is not None else None,
        skip=None if expand else {"SetFastImplementations", "ExpandLibraryNodes"},
        validate=validate,
        validate_all=validate_all,
    ).apply_pass(sdfg, {})
    return sdfg
