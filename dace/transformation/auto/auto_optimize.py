# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Automatic optimization routines for SDFGs.

The optimizations are implemented by the passes of :class:`~dace.transformation.auto.pipeline.AutoOptimizePass`. The
functions in this module apply (parts of) that pipeline.
"""

from collections.abc import Callable

from dace import dtypes
from dace.sdfg import SDFG
from dace.sdfg.graph import SubgraphView
from dace.sdfg.state import ControlFlowRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation.auto.data_placement import ApplyGPUStorage, MakeTransientsPersistent, MoveSmallArraysToStack
from dace.transformation.auto.fusion import GreedySubgraphFusion, SimplifyAndFuseMaps, StencilFusion
from dace.transformation.auto.library_nodes import SetFastImplementations, find_fast_library
from dace.transformation.auto.pipeline import AutoOptimizePass
from dace.transformation.auto.wcr_tiling import TileWCRs
from dace.transformation.passes.full_map_fusion import FullMapFusion

GraphViewType = SDFG | SDFGState | SubgraphView | ControlFlowRegion

__all__ = [
    "apply_gpu_storage",
    "auto_optimize",
    "find_fast_library",
    "greedy_fuse",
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
) -> None:
    """
    Set fast library node implementations for the given device

    :param sdfg: The SDFG to optimize.
    :param device: the device to optimize for.
    :param blocklist: list of disallowed implementations.
    :param find_fast_library_fn: function that returns the prioritized list of
                                  implementations for the given device, which will take priority over
                                  the built-in ``find_fast_library`` function.
    :note: Operates in-place on the given SDFG.
    """
    priority = find_fast_library_fn(device) if find_fast_library_fn is not None else None
    SetFastImplementations(device, priority, blocklist).apply_pass(sdfg, {})


def make_transients_persistent(
    sdfg: SDFG, device: dtypes.DeviceType, toplevel_only: bool = True
) -> dict[int, set[str]]:
    """
    Helper function to change several storage and scheduling properties

        * Makes non-view array lifetimes persistent, with some restrictions depending on the device
        * Reset nonatomic WCR edges on GPU

    The only arrays that are made persistent by default are ones that do not exist inside a scope (and thus may be
    allocated multiple times), and whose symbols are always given as parameters to the SDFG (so that they can be
    allocated in a persistent manner).

    :param sdfg: SDFG
    :param device: Device type
    :param toplevel_only: If True, only converts access nodes that do not appear in any scope.
    :return: A dictionary mapping SDFG IDs to a set of transient arrays that were made persistent.
    """
    return MakeTransientsPersistent(device, toplevel_only).apply_pass(sdfg, {})


def apply_gpu_storage(sdfg: SDFG) -> None:
    """Changes the storage of the SDFG's input and output data to GPU global memory."""
    ApplyGPUStorage().apply_pass(sdfg, {})


def auto_optimize(
    sdfg: SDFG,
    device: dtypes.DeviceType,
    validate: bool = True,
    validate_all: bool = False,
    symbols: dict[str, int] | None = None,
    use_gpu_storage: bool = False,
    find_fast_library_fn: Callable[[dtypes.DeviceType], list[str]] | None = None,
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
        validate=validate,
        validate_all=validate_all,
    ).apply_pass(sdfg, {})
    return sdfg
