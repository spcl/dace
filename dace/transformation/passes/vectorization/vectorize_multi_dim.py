# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``VectorizeMultiDim`` -- device-parameterized orchestrator for K-dim masked tile-op vectorization.

Threads locked knob config through prep/emit passes, runs ``expand_library_nodes()`` to lower tile
lib nodes to ``pure``; tail audit asserts no per-lane scalar leaked. ``device`` knob (CPU/GPU) picks
reduction-lift form (CPU horizontal SIMD fold vs GPU-placed ``Reduce``) + lifted-libnode finalize
target. Thin subclasses: :class:`VectorizeCPUMultiDim` (device=CPU), :class:`VectorizeGPUMultiDim`
(device=GPU, ``target_isa=ISA.CUDA``, K=1 ``remainder_strategy=BRANCHED_MASKED_TAIL``, GPU-schedules
first).

Locked knobs (constructor has full semantics):

* ``target_isa`` in ``{AUTO, AVX512, AVX2, ARM_SVE, ARM_NEON, SCALAR, CUDA}`` (K=1 backend; AUTO
  detects host ISA at expansion).
* ``widths`` -- innermost-last, len in ``{1,2,3}``, powers of 2.
* ``remainder_strategy`` -- ``MASKED_TAIL`` (base default), ``FULL_MASK``, ``SCALAR_POSTAMBLE``, and
  the GPU-only one-kernel pair ``BRANCHED_MASKED_TAIL`` (the GPU K=1 default) / ``BRANCHED_TAIL``.
* ``branch_mode`` -- ``BranchMode.MERGE`` (default) or ``BranchMode.FP_FACTOR``.

Every other combo -> ``NotImplementedError``.
"""

import copy
import dataclasses
import warnings
from collections.abc import Sequence
from typing import Any

import sympy

import dace
from dace import properties, symbolic
from dace.config import Config
from dace.dtypes import DeviceType
from dace.libraries.standard.nodes.reduce import Reduce
from dace.libraries.tileops.dispatch import CPU_SIMD_ISAS, TileGroup, select_tile_implementation
from dace.libraries.tileops.nodes import (
    MaskedCopyLibraryNode,
    TileBinop,
    TileFMA,
    TileGather,
    TileIota,
    TileITE,
    TileMaskGen,
    TileMMA,
    TileReduce,
    TileScatter,
    TileUnop,
)
from dace.optionals import required
from dace.ordered import OrderedSet
from dace.sdfg import infer_types
from dace.sdfg.nodes import LibraryNode
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.sdfg import scope_bound_names
from dace.sdfg.state import ControlFlowRegion
from dace.transformation import helpers
from dace.transformation import pass_pipeline as ppl
from dace.transformation.auto.auto_optimize import set_fast_implementations

# Walker-primary pipeline. The walker (InsertTileLoadStore + PreparePerLaneIndices) stages tile
# transients and emits the TileGather / TileScatter / TileMaskGen boundary; ConvertTaskletsToTileOps
# then rewrites the raw tasklets between staged tiles into TileBinop / TileITE / TileReduce.
from dace.transformation.dataflow import MapCollapse, WCRToAugAssign
from dace.transformation.interstate import InlineMultistateSDFG, InlineSDFG, StateFusionExtended
from dace.transformation.interstate.expand_nested_sdfg_inputs import ExpandNestedSDFGInputs
from dace.transformation.passes.analysis import scopes
from dace.transformation.passes.canonicalize import prune_and_inline_nested_sdfgs as prune_and_inline
from dace.transformation.passes.canonicalize.empty_state_elimination import EmptyStateElimination
from dace.transformation.passes.canonicalize.normalization.normalize_loops_and_maps import NormalizeStridedMaps
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR
from dace.transformation.passes.canonicalize.pipeline import disable_openmp_sections
from dace.transformation.passes.canonicalize.premises.assume_symbol_constraints import (
    insert_assumption_guards,
)
from dace.transformation.passes.complex_to_real_pairs import ComplexToRealPairs
from dace.transformation.passes.eliminate_branches import EliminateBranches
from dace.transformation.passes.equalize_symbol_dtypes import equalized
from dace.transformation.passes.fusion_inline import FixNestedSDFGReferences
from dace.transformation.passes.length_one_array_scalar_conversion import (
    ConvertLengthOneArraysToScalars,
)
from dace.transformation.passes.pattern_matching import collapse_multigraph_to_nx
from dace.transformation.passes.split_tasklets import SplitTasklets
from dace.transformation.passes.symbol_propagation import SymbolPropagation
from dace.transformation.passes.unique_names import rename_scope_params, sdfg_names
from dace.transformation.passes.vectorization.branch_normalization import BranchNormalization
from dace.transformation.passes.vectorization.bypass_trivial_assign_tasklets import BypassTrivialAssignTasklets
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.convert_tasklets_to_tile_ops import ConvertTaskletsToTileOps
from dace.transformation.passes.vectorization.demote_data_reading_interstate_symbols import (
    DemoteDataReadingInterstateSymbols,
)
from dace.transformation.passes.vectorization.enums import ISA, BranchMode, RemainderStrategy
from dace.transformation.passes.vectorization.fuse_branched_tail_remainder import FuseBranchedTailRemainder
from dace.transformation.passes.vectorization.fuse_multiply_add import FuseMultiplyAdd
from dace.transformation.passes.vectorization.generate_tile_iteration_mask import (
    GenerateTileIterationMask,
)
from dace.transformation.passes.vectorization.insert_tile_load_store import (
    InsertTileLoadStore,
    PruneUnreadConstantBridges,
)
from dace.transformation.passes.vectorization.lift_map_reduction import LiftMapReductionToReduce
from dace.transformation.passes.vectorization.lower_interstate_conditional_assignments_to_tasklets import (
    LowerInterstateConditionalAssignmentsToTasklets,
)
from dace.transformation.passes.vectorization.lower_ite_to_fp_factor import LowerITEToFpFactor
from dace.transformation.passes.vectorization.mark_tile_dims import MarkTileDims
from dace.transformation.passes.vectorization.nest_innermost_map_body import (
    NestInnermostMapBodyIntoNSDFG,
)
from dace.transformation.passes.vectorization.normalize_masked_write_tasklets import NormalizeMaskedWriteTasklets
from dace.transformation.passes.vectorization.propagate_index_subsets import PropagateIndexSubsets
from dace.transformation.passes.vectorization.reduction_scalar_local_prep import PrepareReductionForWidening
from dace.transformation.passes.vectorization.resolve_mixed_dtype_binops import (
    CastScalarIteLiteralArms,
    ResolveMixedDtypeBinops,
)
from dace.transformation.passes.vectorization.restore_untiled_map_stride import RestoreUntiledMapStride
from dace.transformation.passes.vectorization.same_write_set_if_else_to_ite_cfg import (
    SameWriteSetIfElseToITECFG,
)
from dace.transformation.passes.vectorization.split_map_for_tile_remainder import (
    SplitMapForTileRemainder,
    source_map_label,
)
from dace.transformation.passes.vectorization.stage_global_array_through_scalars import (
    StageGlobalArrayThroughScalars,
)
from dace.transformation.passes.vectorization.stride_map_by_tile_widths import (
    StrideMapByTileWidths,
)
from dace.transformation.passes.vectorization.tasklet_preprocessing_passes import (
    PowerOperatorExpansion,
    RemoveMathCall,
)
from dace.transformation.passes.vectorization.utils.arrays import demote_connector_views
from dace.transformation.passes.vectorization.utils.errors import VectorizeUnsupported
from dace.transformation.passes.vectorization.utils.map_predicates import (
    NO_VECTORIZE_MARKER,
    innermost_enclosing_map_label,
    is_gpu_resident_map,
    mark_maps_no_vectorize,
)
from dace.transformation.passes.vectorization.utils.mask_scaffold import thread_symbols_into_nsdfg
from dace.transformation.passes.vectorization.utils.pass_invariants import (
    lane_varying_interstate_guard,
    map_body_wcr_violations,
    nested_sdfg_wcr_violations,
    no_lane_collapsing_nested_sdfgs,
    no_widened_scalar_tasklets,
)

# Unified WidenAccesses pass (replaces InferBodyTransientShapes + WidenScalarsToTiles
# per user direction 2026-06-10). See the pass docstring for the 5-step algorithm.
from dace.transformation.passes.vectorization.widen_accesses import PruneUnreadLaneSymbols, WidenAccesses

#: Tile lib-node types -- all of them, used by the implementation selector.
TILE_NODE_TYPES: tuple[type[LibraryNode], ...] = (
    MaskedCopyLibraryNode,
    TileBinop,
    TileFMA,
    TileGather,
    TileIota,
    TileMaskGen,
    TileITE,
    TileReduce,
    TileScatter,
    TileUnop,
)

#: Every node the emit stage can produce, including the one the selector above does not stamp.
#: Used ONLY by the empty-emit audit, which must not report a kernel that did tile.
EMITTABLE_TILE_NODE_TYPES = TILE_NODE_TYPES + (TileMMA,)


def restore_sdfg_in_place(target: dace.SDFG, source: dace.SDFG) -> None:
    """Overwrite ``target``'s graph contents with ``source``'s while preserving ``target``'s Python
    identity (the caller still holds a reference to ``target``).

    Used to roll a caller-owned SDFG back to a pre-vectorization snapshot after a
    :class:`VectorizeUnsupported` refusal, so the caller's reference keeps pointing at a valid,
    correct SDFG. ``source`` is consumed (its blocks are re-parented onto ``target``); pass a
    throwaway deep copy. Mirrors the parent-pointer fix-up :meth:`dace.SDFG.__deepcopy__` performs
    (``reset_cfg_list`` + ``FixNestedSDFGReferences``) so nested-SDFG parent references stay coherent.

    :param target: The caller-owned SDFG to overwrite in place.
    :param source: A standalone (throwaway) SDFG whose contents ``target`` adopts.
    """
    # Keep ``target._sdfg`` pointing at itself: copying ``source``'s makes walkers that climb out of
    # nested SDFGs via ``parent_graph.sdfg`` run past the top.
    preserved = ("_parent", "_parent_sdfg", "_parent_nsdfg_node", "_cfg_list", "_sdfg", "guid")
    target.__dict__.update({k: v for k, v in source.__dict__.items() if k not in preserved})
    target._parent = None
    target._parent_sdfg = None
    target._parent_nsdfg_node = None
    target._cfg_list = []
    target._sdfg = target
    # Re-point every block at every nesting level at ``target``; a stale owner inside a LoopRegion
    # becomes ``sdfg=None`` after a later deepcopy (polybench lu / gramschmidt).
    for region in target.all_control_flow_regions():
        for block in region.nodes():
            block._sdfg = target
            block._parent_graph = region
    target.reset_cfg_list()
    FixNestedSDFGReferences().apply_pass(target, {})


def _expandable_during_vectorization(node: dace.nodes.Node) -> bool:
    # Library nodes the vectorizer's ``expand_library_nodes`` may lower: ONLY its own tile-op nodes
    # (:data:`TILE_NODE_TYPES`), nothing else.
    return isinstance(node, TILE_NODE_TYPES)


#: The GPU-only one-kernel strategies: ``SplitMapForTileRemainder`` peels a ``__tile_main``
#: interior + a tail, and ``FuseBranchedTailRemainder`` folds the pair into one branched map. They
#: differ only in the tail they peel (masked tile vs step-1 scalar), hence the shared handling.
_BRANCHED_REMAINDER: tuple[RemainderStrategy, ...] = (
    RemainderStrategy.BRANCHED_MASKED_TAIL,
    RemainderStrategy.BRANCHED_TAIL,
)
_VALID_SCALAR_REMAINDER = ("scalar", "tile_k1")


def expand_nested_sdfg_inputs_to_fixpoint(sdfg: dace.SDFG) -> int:
    """Apply :class:`ExpandNestedSDFGInputs` until no NestedSDFG matches, exactly as
    ``sdfg.apply_transformations_repeated(ExpandNestedSDFGInputs)`` does.

    The matcher restarts its enumeration after every application, so it re-probes every settled
    NestedSDFG once per apply. The probe reads only the node's ``no_inline`` flag, its boundary
    edges and the owning SDFG's descriptors; an apply writes only its own state (boundary edges,
    connectors, threaded index reads) and its nested subtree. A refusal anywhere else still holds,
    so only those two places are probed again, in the matcher's order (regions parent-first, states
    and nodes in graph order).

    :param sdfg: The SDFG to transform in place.
    :returns: The number of applications.
    """
    xform = ExpandNestedSDFGInputs()
    if sdfg.root_sdfg.using_explicit_control_flow and not xform.__explicit_cf_compatible__:
        return sdfg.apply_transformations_repeated(ExpandNestedSDFGInputs, permissive=False, validate=False)
    refused: OrderedSet[dace.nodes.NestedSDFG] = OrderedSet()
    applied = 0
    resume = 0
    while True:
        regions = control_flow_regions(sdfg)
        match = None
        for region_index in range(resume, len(regions)):
            region = regions[region_index]
            cfg_id = region.cfg_id
            for state_id, block in enumerate(region.nodes()):
                if not isinstance(block, dace.SDFGState):
                    continue
                for node in block.nodes():
                    if not isinstance(node, dace.nodes.NestedSDFG) or node in refused:
                        continue
                    try:
                        xform.setup_match(
                            region.sdfg, cfg_id, state_id, {ExpandNestedSDFGInputs.nested_sdfg: node}, 0, override=True
                        )
                        accepted = xform.can_be_applied(block, 0, region.sdfg, permissive=False)
                    except Exception as ex:  # The matcher downgrades a raising probe to a refusal
                        if Config.get_bool("optimizer", "match_exception"):
                            raise
                        print(
                            f"WARNING: ExpandNestedSDFGInputs::can_be_applied triggered a "
                            f"{ex.__class__.__name__} exception: {ex}"
                        )
                        accepted = False
                    if accepted:
                        match = (region_index, block, node)
                        break
                    refused.add(node)
                if match is not None:
                    break
            if match is not None:
                break
        if match is None:
            return applied
        resume, block, node = match
        xform.apply(block, block.sdfg)
        applied += 1
        for stale in block.nodes():
            refused.discard(stale)
        for stale, stale_parent in node.sdfg.all_nodes_recursive():
            refused.discard(stale)


def control_flow_regions(sdfg: dace.SDFG) -> list[ControlFlowRegion]:
    """Every control-flow region under ``sdfg`` in preorder. A root SDFG's ``cfg_list`` already holds
    exactly that list (adding and removing blocks keeps it current), so no walk is needed."""
    if sdfg.parent_nsdfg_node is None:
        return list(sdfg.cfg_list)
    return list(sdfg.all_control_flow_regions(recursive=True))


def in_map_body(sdfg: dace.SDFG, top: dace.SDFG, cache: dict[dace.SDFG, bool]) -> bool:
    """Whether ``sdfg`` is nested, at any depth below ``top``, inside a map scope.

    :param sdfg: The SDFG to test.
    :param top: The SDFG the pass runs on: what encloses it is not the pass's, so the walk stops there.
    :param cache: Memo of earlier answers, shared across calls.
    :returns: ``True`` iff some NestedSDFG node between ``top`` and ``sdfg`` sits in a map scope.
    """
    if sdfg not in cache:
        node = sdfg.parent_nsdfg_node
        cache[sdfg] = (
            sdfg is not top
            and node is not None
            and (sdfg.parent.entry_node(node) is not None or in_map_body(sdfg.parent.sdfg, top, cache))
        )
    return cache[sdfg]


def state_fusion_extended_to_fixpoint(sdfg: dace.SDFG) -> int:
    """Apply :class:`StateFusionExtended` inside map bodies until no state pair matches.

    Only map bodies: the caller's recipe already fused every other state, and branch lowering only
    splits the bodies the tiler widens.

    The matcher restarts after every fusion and so re-probes every settled pair. A probe reads the
    pair's own states (nested SDFGs included), the interstate edges around the first state and the
    owning SDFG's descriptors; a fusion rewrites the pair, the surviving state's neighborhood and,
    through the moved nodes, the states enclosing this SDFG. Refusals outside those are kept, and
    pairs are probed in the matcher's order (regions parent-first, edges of the collapsed region).

    :param sdfg: The SDFG to transform in place.
    :returns: The number of fusions.
    """
    xform = StateFusionExtended()
    if sdfg.root_sdfg.using_explicit_control_flow and not xform.__explicit_cf_compatible__:
        return sdfg.apply_transformations_repeated(StateFusionExtended, permissive=False, validate=False)
    refused: dict[dace.SDFGState, OrderedSet[tuple[dace.SDFGState, dace.SDFGState]]] = {}
    xform.side_effect_cache = {}
    body_cache: dict[dace.SDFG, bool] = {}
    applied = 0
    resume = 0
    while True:
        regions = control_flow_regions(sdfg)
        match = None
        for region_index in range(resume, len(regions)):
            region = regions[region_index]
            if not in_map_body(region.sdfg, sdfg, body_cache):
                continue
            digraph = collapse_multigraph_to_nx(region)
            cfg_id = -1
            for u, v in digraph.edges:
                first, second = digraph.nodes[u]["node"], digraph.nodes[v]["node"]
                if not isinstance(first, dace.SDFGState) or not isinstance(second, dace.SDFGState) or u is v:
                    continue
                pair = (first, second)
                if first in refused and pair in refused[first]:
                    continue
                if cfg_id < 0:
                    cfg_id = region.cfg_id
                try:
                    xform.setup_match(
                        region.sdfg,
                        cfg_id,
                        -1,
                        {StateFusionExtended.first_state: first, StateFusionExtended.second_state: second},
                        0,
                        override=True,
                    )
                    accepted = xform.can_be_applied(region, 0, region.sdfg, permissive=False)
                except Exception as ex:  # The matcher downgrades a raising probe to a refusal
                    if Config.get_bool("optimizer", "match_exception"):
                        raise
                    print(
                        f"WARNING: StateFusionExtended::can_be_applied triggered a "
                        f"{ex.__class__.__name__} exception: {ex}"
                    )
                    accepted = False
                if accepted:
                    match = (region_index, region, first, second)
                    break
                refused.setdefault(first, OrderedSet()).add(pair)
                refused.setdefault(second, OrderedSet()).add(pair)
            if match is not None:
                break
        if match is None:
            return applied
        resume, region, first, second = match
        xform.apply(region, region.sdfg)
        applied += 1
        survivor = first if first in region.nodes() else second
        touched = [first, second, survivor, *region.predecessors(survivor), *region.successors(survivor)]
        enclosing = region.sdfg
        # the states enclosing ``sdfg`` are not in ``regions``: the walk stops at the SDFG the pass runs on
        while (
            enclosing is not sdfg
            and enclosing.parent_nsdfg_node is not None
            and isinstance(enclosing.parent, dace.SDFGState)
        ):
            state = enclosing.parent
            touched.append(state)
            resume = min(resume, regions.index(state.parent_graph))
            enclosing = state.sdfg
        for state in touched:
            xform.side_effect_cache.pop((state, False), None)
            xform.side_effect_cache.pop((state, True), None)
            for pair in refused.pop(state, OrderedSet()):
                for endpoint in pair:
                    if endpoint in refused:
                        refused[endpoint].discard(pair)


class RunExpandNestedSDFGInputs(ppl.Pass):
    # Pipeline-embedded wrapper running :class:`ExpandNestedSDFGInputs` to fixed point.

    CATEGORY: str = "Vectorization Preparation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Edges | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> dict[str, Any] | None:
        """Widen body-NSDFG boundary memlets, then repair the widened connectors.

        :returns: The number of widenings applied; ``0`` when nothing widened but the two
                  repairs below still edited the graph; ``None`` only when the SDFG was left
                  untouched. ``apply_pass`` returning ``None`` means "did not modify the
                  SDFG" -- the pipeline then skips its per-stage ``validate()`` and leaves
                  ``self._modified`` alone (stale analyses, early ``FixedPointPipeline``
                  exit) -- and both repairs run unconditionally.
        """
        applied = expand_nested_sdfg_inputs_to_fixpoint(sdfg)
        # ``ExpandNestedSDFGInputs`` re-derives each widened connector descriptor by deep-copying
        # the outer array inward (``_replace_desc_and_uncollapse_dims``) and only clearing
        # ``transient`` -- so a frontend reshape/flatten ``View`` parent (e.g. ``C_0`` viewing
        # ``C``) re-introduces an invalid inner ``View`` connector (no viewing edge in the body).
        # Re-demote every connector ``View`` to a plain array so the widened bodies validate.
        demoted = 0
        for node, _parent in sdfg.all_nodes_recursive():
            if isinstance(node, dace.nodes.NestedSDFG):
                demoted += demote_connector_views(node)
        bound = self._bind_missing_free_symbols(sdfg)
        if applied:
            return applied
        return 0 if (demoted or bound) else None

    @staticmethod
    def _bind_missing_free_symbols(sdfg: dace.SDFG) -> int:
        # Identity-bind every body-NSDFG free symbol still absent from its ``symbol_mapping``.
        bound = 0
        resolver = scopes.ScopedSymbolResolver()
        for node, parent in sdfg.all_nodes_recursive():
            if not isinstance(node, dace.nodes.NestedSDFG) or node.sdfg is None:
                continue
            if not isinstance(parent, dace.SDFGState):
                continue
            inner = node.sdfg
            parent_sdfg = parent.sdfg
            connectors = set(node.in_connectors) | set(node.out_connectors)
            for sym in inner.free_symbols:
                sym_name = str(sym)
                if sym_name in connectors or sym_name in node.symbol_mapping:
                    continue
                sym_type = resolver.resolve_dtype(sym_name, parent_sdfg, state=parent, node=node)
                if sym_name not in inner.symbols:
                    inner.add_symbol(sym_name, sym_type)
                    resolver.invalidate_sdfg(inner)
                node.symbol_mapping[sym_name] = symbolic.pystr_to_symbolic(sym_name)
                bound += 1
        return bound


class AssertNoNestedSDFGWCR(ppl.Pass):
    """Vectorizer-entry guard: no write-conflict resolution survives inside a body NSDFG.

    The tile path assumes no inner WCR (design 3.5: WCR lives only at the outer ``AN -> MapExit``
    boundary, lifted to ``TileReduce``); the tile emitters would silently drop one. The allowed
    scalar-reduction-out form sits on the NSDFG -> MapExit edge in the PARENT state, so it is not
    flagged. A surviving WCR (an in-place RMW whose write is not provably lane-injective) is an
    un-tileable shape: raise :class:`VectorizeUnsupported` so the orchestrator restores the kernel
    un-tiled rather than crash. Read-only.
    """

    CATEGORY: str = "Vectorization Preparation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> dict[str, Any] | None:
        # Refuse only the maps around the violating edges, as ``AssertNoBodyWCR`` does: a map an earlier refusal
        # marked stays scalar, and only a violation outside every map refuses the kernel.
        violations = [
            (message, labels)
            for message, labels in nested_sdfg_wcr_violations(sdfg, allow_boundary_duplicates=True)
            if not labels or not all(label.endswith(NO_VECTORIZE_MARKER) for label in labels)
        ]
        if violations:
            maps = tuple(OrderedSet(label for message, labels in violations for label in labels))
            if any(not labels for message, labels in violations):
                maps = ()
            raise VectorizeUnsupported(
                f"unresolved WCR inside the body NSDFG before tiling: {violations[0][0]}", maps=maps
            )
        return None


class AssertNoBodyWCR(ppl.Pass):
    # Vectorizer-entry precondition: NO loose WCR survives in the region about to be tiled.

    CATEGORY: str = "Vectorization Preparation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> dict[str, Any] | None:
        # A loose WCR sits in one map's body: refuse that map and tile the rest. Only a violation outside every map
        # refuses the kernel.
        violations = [(message, (label,)) for message, label in map_body_wcr_violations(sdfg)]
        violations += list(nested_sdfg_wcr_violations(sdfg))
        # A map an earlier refusal marked stays scalar, so what its body holds is not in the region to be tiled
        violations = [
            (message, labels)
            for message, labels in violations
            if not labels or not all(label.endswith(NO_VECTORIZE_MARKER) for label in labels)
        ]
        if violations:
            maps = tuple(OrderedSet(label for _, labels in violations for label in labels))
            if any(not labels for _, labels in violations):
                maps = ()
            raise VectorizeUnsupported(f"loose WCR in the region to be tiled: {violations[0][0]}", maps=maps)
        return None


class _AssertTileOpsLowered(ppl.Pass):
    # Vectorizer EXIT precondition: every widened body tasklet became a tile lib node.

    CATEGORY: str = "Vectorization"

    def __init__(self, widths: Sequence[int]) -> None:
        super().__init__()
        self._widths = tuple(widths)

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> dict[str, Any] | None:
        found = no_widened_scalar_tasklets(sdfg, self._widths)
        if found is not None:
            raise VectorizeUnsupported(f"tasklet not lowered to a tile op: {found[1]}", maps=(found[0],))
        found = no_lane_collapsing_nested_sdfgs(sdfg, self._widths)
        if found is not None:
            raise VectorizeUnsupported(f"nested SDFG collapses the tile to one lane: {found[1]}", maps=(found[0],))
        found = lane_varying_interstate_guard(sdfg, self._widths)
        if found is not None:
            block, violation = found
            raise VectorizeUnsupported(
                f"lane-varying guard over an interstate assignment: {violation}",
                maps=innermost_enclosing_map_label(block.sdfg),
            )
        return None


def _promote_read_output_connectors_to_inout(sdfg: dace.SDFG) -> int:
    # Promote a single-state NestedSDFG output connector also read internally to a full inout.
    promoted = 0
    for node, parent in list(sdfg.all_nodes_recursive()):
        if not isinstance(node, dace.nodes.NestedSDFG) or not isinstance(parent, dace.SDFGState):
            continue
        if len(node.sdfg.nodes()) != 1:
            continue
        istate = node.sdfg.nodes()[0]
        for oc in list(node.out_connectors):
            if oc in node.in_connectors:
                continue
            read_internally = any(
                isinstance(n, dace.nodes.AccessNode) and n.data == oc and istate.out_degree(n) > 0
                for n in istate.nodes()
            )
            if not read_internally:
                continue
            out_edge = next((e for e in parent.out_edges(node) if e.src_conn == oc), None)
            if out_edge is None or out_edge.data.data is None:
                continue
            template = next(
                (
                    e
                    for e in parent.in_edges(node)
                    if e.data.data == out_edge.data.data and str(e.data.subset) == str(out_edge.data.subset)
                ),
                None,
            )
            if template is None:
                continue
            # ``force``: the name already exists as an OUT connector -- that is the point. An
            # inout connector IS the same name on both sides, and the un-forced call refuses it
            # (nodes.py:129) and would leave the in-edge below dangling.
            node.add_in_connector(oc, force=True)
            parent.add_edge(template.src, template.src_conn, node, oc, copy.deepcopy(out_edge.data))
            promoted += 1
    return promoted


class _RunInlineBranchLoweredNSDFGs(ppl.Pass):
    # Fuse the branch-lowered states, promote masked-write out-connectors to inout, then inline the now-straight-line
    # body NestedSDFGs into their map bodies.

    CATEGORY: str = "Vectorization Preparation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.States | ppl.Modifies.Nodes | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> dict[str, Any] | None:
        """Fuse, promote, then inline the branch-lowered body NestedSDFGs.

        :returns: The number of inlines applied; ``0`` when nothing inlined but the state
                  fusion or the inout promotion below still edited the graph; ``None`` only
                  when the SDFG was left untouched. ``apply_pass`` returning ``None`` means
                  "did not modify the SDFG" -- the pipeline then skips its per-stage
                  ``validate()`` and leaves ``self._modified`` alone (stale analyses, early
                  ``FixedPointPipeline`` exit) -- and both preprocess steps run
                  unconditionally.
        """
        fused = state_fusion_extended_to_fixpoint(sdfg)
        promoted = _promote_read_output_connectors_to_inout(sdfg)
        applied = sdfg.apply_transformations_repeated(
            [InlineSDFG, InlineMultistateSDFG], permissive=False, validate=False
        )
        if applied:
            return applied
        return 0 if (fused or promoted) else None


def _is_power_of_two(n: int) -> bool:
    # True iff ``n > 0`` and ``n`` is a power of 2.
    return n > 0 and (n & (n - 1)) == 0


def validate_knobs(
    widths: tuple[int, ...], target_isa: ISA, remainder_strategy: RemainderStrategy, scalar_remainder_emit: str
) -> None:
    # Reject unsupported knob combinations with one ``NotImplementedError``.
    # Checks list is built eagerly, so the AVX-512 ``widths[-1]`` access must be empty-safe:
    # ``widths=()`` (K=0) would raise IndexError before the ``1 <= len(widths) <= 3`` check
    # reports the real reason. Sentinel last-width 8 (valid AVX alignment) lets K=0 fall
    # through to the K-range check.
    last_w = widths[-1] if widths else 8
    checks = [
        (
            scalar_remainder_emit in _VALID_SCALAR_REMAINDER,
            f"scalar_remainder_emit {scalar_remainder_emit!r} not in {_VALID_SCALAR_REMAINDER}",
        ),
        (
            scalar_remainder_emit != "tile_k1" or remainder_strategy is RemainderStrategy.SCALAR_POSTAMBLE,
            f"scalar_remainder_emit='tile_k1' requires remainder_strategy=SCALAR_POSTAMBLE; "
            f"got remainder_strategy={remainder_strategy.name}",
        ),
        (1 <= len(widths) <= 3, f"K={len(widths)} not in {{1, 2, 3}}; got widths={widths!r}"),
        (all(_is_power_of_two(w) for w in widths), f"every width must be a power of 2; got {widths!r}"),
        (
            target_isa is not ISA.AVX512 or last_w % 8 == 0,
            f"AVX-512 requires widths[-1] % 8 == 0; got widths[-1]={last_w}",
        ),
        (
            target_isa is not ISA.CUDA or last_w % 2 == 0,
            f"CUDA (half2 FP16x2) requires widths[-1] % 2 == 0; got widths[-1]={last_w}",
        ),
    ]
    for ok, msg in checks:
        if not ok:
            raise NotImplementedError(f"VectorizeMultiDim: {msg}")


def mark_host_maps_no_vectorize(sdfg: dace.SDFG) -> None:
    """Mark every map that runs on the host, outside every GPU kernel, as no tile candidate: a device tile op cannot
    run there (sgs_pcg's row sum in its sequential sweep). Every tile pass reads the mark through the shared gate, so
    none splits or nests a map another pass refuses to tile."""
    for node, state in sdfg.all_nodes_recursive():
        if (
            isinstance(node, dace.nodes.MapEntry)
            and not node.map.label.endswith(NO_VECTORIZE_MARKER)
            and not is_gpu_resident_map(state, node)
        ):
            node.map.label += NO_VECTORIZE_MARKER


def normalize_loop_nests(sdfg: dace.SDFG) -> None:
    """Normalise loop-nest map bodies so a K-dim tile spans K genuine map dims.

    ``LoopToMap`` wraps each parallelised body in an NSDFG, so nested ``for j: for i:``
    becomes ``j-map -> NSDFG -> i-map`` -- non-adjacent maps ``MapCollapse`` cannot fuse. So:

    1. Inline the wrapper NSDFGs (and any single-state leaf body) via ``InlineSDFG`` /
       ``InlineMultistateSDFG`` so the maps become adjacent. A multi-state body, or one
       that reads and writes an inout connector through one access node (cloudsc ``zqlhs``
       RMW / ``vbor`` reused-scalar chains), is left intact for the walker -- the candidates
       are enumerated here rather than handed to the matcher, because ``InlineSDFG`` accepts
       such a body.
    2. ``MapCollapse`` the now-adjacent perfectly-nested single-param maps into one
       multi-param map.

    Memlet propagation is intentionally NOT run: ``ExpandNestedSDFGInputs`` later widens
    every body-NSDFG boundary memlet to the full source-array subset (design 2.4), so a
    tighten-here step would be undone. The inner classifier reads inner memlets directly.

    :param sdfg: SDFG to normalise in place.
    """
    inline_loop_nest_wrappers(sdfg)
    sdfg.apply_transformations_repeated(MapCollapse, permissive=False, validate=False)
    resolve_body_nsdfg_symbol_aliases(sdfg)


def rewrites_inout_through_one_access_node(nsdfg: dace.nodes.NestedSDFG) -> bool:
    """Whether an inout connector of ``nsdfg`` is read and written through one inner access node.

    That is the RMW chain body the tile descent walks (cloudsc ``zqlhs``). A loop-nest wrapper
    reads an inout container at a source node and writes it at a separate sink node, so it is
    not one.

    :param nsdfg: The nested SDFG node.
    :returns: True if some inner access node of an inout connector has both in- and out-edges.
    """
    inout = OrderedSet(nsdfg.in_connectors) & OrderedSet(nsdfg.out_connectors)
    return any(
        node.data in inout and state.in_degree(node) > 0 and state.out_degree(node) > 0
        for state in nsdfg.sdfg.states()
        for node in state.data_nodes()
    )


def inline_loop_nest_wrappers(sdfg: dace.SDFG) -> int:
    """Inline every body NestedSDFG except the RMW chain bodies the tile descent walks.

    ``InlineSDFG`` inlines a nested SDFG that reads and writes one container through a single
    access node (PR #2586), so handing the whole graph to the matcher now flattens the cloudsc
    ``zqlhs`` RMW body that :func:`normalize_loop_nests` has to keep. Enumerate the candidates
    instead and probe only the nodes the descent does not need
    (see :func:`rewrites_inout_through_one_access_node`).

    :param sdfg: SDFG to inline in place.
    :returns: The number of inlines applied.
    """
    probes = [(InlineSDFG(), InlineSDFG.nested_sdfg), (InlineMultistateSDFG(), InlineMultistateSDFG.nested_sdfg)]
    applied = 0
    inlined = True
    while inlined:
        inlined = False
        for node, parent in list(sdfg.all_nodes_recursive()):
            if not isinstance(node, dace.nodes.NestedSDFG) or not isinstance(parent, dace.SDFGState):
                continue
            if rewrites_inout_through_one_access_node(node):
                continue
            for xform, pattern_node in probes:
                if not prune_and_inline.accepts(xform, pattern_node, parent, node):
                    continue
                xform.permissive = False
                xform.apply(parent, parent.sdfg)
                applied += 1
                inlined = True
                break
            if inlined:
                break
    return applied


def resolve_body_nsdfg_symbol_aliases(sdfg: dace.SDFG) -> None:
    # Inline pure-rename symbol aliases carried on a body NSDFG's ``symbol_mapping``.
    resolver = scopes.ScopedSymbolResolver()
    for node, parent in sdfg.all_nodes_recursive():
        if not isinstance(node, dace.nodes.NestedSDFG) or not isinstance(parent, dace.SDFGState):
            continue
        inner = node.sdfg
        renames = {}
        for inner_sym, mapped in list(node.symbol_mapping.items()):
            mapped_expr = symbolic.pystr_to_symbolic(str(mapped))
            # A bare-symbol mapping to a DIFFERENT name is a pure rename; a literal /
            # offset / identity is not.
            if not isinstance(mapped_expr, sympy.Symbol) or str(mapped_expr) == inner_sym:
                continue
            renames[inner_sym] = str(mapped_expr)
        if not renames:
            continue
        # A target an inner map binds would capture the renamed accesses: give that map parameter a fresh name first.
        # A target an inner loop binds keeps its alias.
        captured = set(renames.values()) & scope_bound_names(inner)
        if captured:
            taken = (
                captured
                | sdfg_names(inner)
                | set(node.symbol_mapping)
                | set(symbolic.symlist(node.symbol_mapping.values()))
            )
            for state in inner.states():
                rename_scope_params(state, taken)
            bound = scope_bound_names(inner)
            renames = {inner_sym: outer_sym for inner_sym, outer_sym in renames.items() if outer_sym not in bound}
            if not renames:
                continue
        # Replace in nodes / edges only (``replace_keys=False``): the target already exists
        # in the table (its own identity mapping), so renaming the KEY would collide; the
        # stale source symbol is dropped explicitly below.
        inner.replace_dict(renames, replace_in_graph=True, replace_keys=False)
        for inner_sym, outer_sym in renames.items():
            if inner_sym in inner.symbols:
                inner.remove_symbol(inner_sym)
            node.symbol_mapping.pop(inner_sym, None)
            # Resolve the dtype against the owning SDFG and the NSDFG node's scope: one name at two dtypes is
            # two symbols, and a guessed int64 against an int32 map param leaves an unfoldable ``Min(i, i)``.
            if outer_sym not in inner.symbols:
                inner.add_symbol(outer_sym, resolver.resolve_dtype(outer_sym, parent.sdfg, state=parent, node=node))
            node.symbol_mapping[outer_sym] = symbolic.pystr_to_symbolic(outer_sym)
        resolver.invalidate_sdfg(inner)  # ``inner``'s symbol table just changed; a deeper node reads it as a parent


@properties.make_properties
class VectorizeMultiDim(ppl.Pipeline):
    """Drive the device-parameterized K-dim masked tile-op pipeline.

    The constructor validates the locked knob row (raises
    ``NotImplementedError`` on every unsupported combo) and assembles
    the prep + emit passes into a :class:`ppl.Pipeline`. Library-node
    expansion runs after the pipeline finishes; the audit fires last.

    The ``device`` knob selects CPU vs. GPU reduction/finalize behavior;
    :class:`VectorizeCPUMultiDim` / :class:`VectorizeGPUMultiDim` are the thin
    device-fixed entry points. ``target_isa=ISA.CUDA`` implies ``device=GPU``.

    **Input contract: the SDFG must already be canonical.** Run
    :func:`~dace.transformation.passes.canonicalize.pipeline.canonicalize` (or, where it suffices,
    :func:`~dace.transformation.passes.parallelize.parallelize`) first. This pass used to
    canonicalize at its own entry, which cost 98% of its runtime on CloudSC and re-ran a recipe the
    caller had already run. Both recipes close induction variables and parallelize every loop they
    can, so nothing here re-runs them: a loop left in a map body keeps that body un-tiled. Feeding it a raw front-end SDFG is out of contract: the tiler can widen an operand
    whose consumer never became a tile and fail validation on the tile-kind rule.
    """

    CATEGORY: str = "Vectorization"

    def __init__(self, config: VectorizeConfig, even_widths: tuple[int, ...] = ()) -> None:
        """Build the orchestrator from a :class:`VectorizeConfig`.

        :param config: Every vectorizer knob bundled into one dataclass -- tile ``widths``,
            ``target_isa`` (:class:`ISA`), ``remainder_strategy`` (:class:`RemainderStrategy`),
            ``branch_mode`` (:class:`BranchMode`), ``device``, and the behavioural flags
            (``scalar_remainder_emit``, ``expand_tile_nodes``,
            ``validate``, ``validate_all``, ``assume_even``). See
            :class:`VectorizeConfig` for the per-field documentation.
        :param even_widths: The widths the extent is a multiple of under ``assume_even``; empty: ``widths``. A block
            tile is wider than the lanes of one thread.
        :raises NotImplementedError: On any disallowed knob combination (a K=1-only knob at
            K>=2, or fp_factor with a masked remainder).
        """
        if config.remainder_strategy is None:
            config = dataclasses.replace(config, remainder_strategy=RemainderStrategy.MASKED_TAIL)
        self._config = config
        widths = config.widths
        target_isa = config.target_isa
        remainder_strategy = config.remainder_strategy
        branch_mode = config.branch_mode
        scalar_remainder_emit = config.scalar_remainder_emit
        expand_tile_nodes = config.expand_tile_nodes
        validate = config.validate
        validate_all = config.validate_all
        assume_even = config.assume_even
        fuse_multiply_add = config.fuse_multiply_add
        device = config.device
        validate_knobs(widths, target_isa, remainder_strategy, scalar_remainder_emit)
        # K-dependent knob support: K=1 and K>=2 both support every (branch, remainder)
        # combo -- the iter_mask only gates stores, and fp_factor lowering reduces to
        # single-op tile binops (after ``SplitTasklets``) classified the same for any K.

        widths_t = tuple(widths)
        # ``target_isa=ISA.CUDA`` implies the GPU device (mirrors ``self._device`` below);
        # compute now so ``MarkTileDims`` tiles only GPU-resident innermost maps (half2
        # __device__ intrinsics need a GPU kernel).
        is_gpu_device = device == DeviceType.GPU or target_isa is ISA.CUDA
        # Front passes (target-agnostic normalization):
        #   * ConvertLengthOneArraysToScalars -- length-1 arrays -> true Scalars so the per-tile
        #     classifier sees CONSTANT-only sources as the Scalar operand kind (6.2).
        #   * BypassTrivialAssignTasklets -- design 3.6: every staged copy is a direct AN -> AN edge,
        #     no ``_out = _in`` tasklet. Early so the classifier / staging see clean edges.
        passes = [
            # A symbol assigned from array data (``b_index = b[i]``) hides a per-lane read; demote it before
            # operand classification, or the converter refuses the whole SDFG (CloudSC).
            DemoteDataReadingInterstateSymbols(),
            ConvertLengthOneArraysToScalars(recursive=True),
            BypassTrivialAssignTasklets(),
            # The tile path must see NO inner-NSDFG WCR (design 3.5).
            AssertNoNestedSDFGWCR(),
        ]
        if branch_mode is BranchMode.FP_FACTOR:
            # FP-factor lowering: same-write-set conditionals -> ITE -> ``c*t + (1-c)*e``, split later into
            # single-op binops. ``EliminateBranches`` runs last as a safety net and non-permissive, so a direct
            # map-param guard (``i < N``) is left for the full-mask pass instead of fabricating OOB reads.
            passes += [
                SameWriteSetIfElseToITECFG(),
                BranchNormalization(),
                LowerITEToFpFactor(),
                EliminateBranches(),
                LowerInterstateConditionalAssignmentsToTasklets(),
            ]
        else:
            # Merge lowering: same-write-set if/else -> per-target ITE tasklets (TileITE select); BranchNormalization
            # flattens the residual single-arm / disjoint-write blocks. Demotion runs first so an arm's own
            # interstate binding is dataflow before the ITE passes look at it (npbench azimint_naive).
            passes += [
                LowerInterstateConditionalAssignmentsToTasklets(),
                SameWriteSetIfElseToITECFG(),
                BranchNormalization(),
            ]
        # Branch lowering left an else-operand read of an output-connector array inside the per-``if`` NSDFG;
        # promote it to inout and inline the NSDFG so its compute tiles with its siblings.
        passes.append(_RunInlineBranchLoweredNSDFGs())
        # Full prep before tiling: tidy the CFG, expand literal integer powers, split to one op per tasklet,
        # drop the ``math.`` prefix. InlineSDFGs is not run: it would flatten the body NSDFGs the walker needs.
        passes += [
            # Dtype casts stay as 1-input cast tasklets lowered to ``TileUnop(op='cast')``.
            # Expand a literal-integer power to repeated multiplies: ``**`` has no ISA form and falls back to the
            # per-lane pure loop, while the product lowers to SIMD multiplies. Other exponents stay ``**``.
            PowerOperatorExpansion(),
            SplitTasklets(),
            # After splitting each body into a single primitive op, unify any mixed-dtype
            # binop by inserting cast tasklets (NumPy promotion). The tile pipeline locks
            # one dtype per lib node (design 6.2), so no ``TileBinop`` may see operands of
            # differing dtype -- resolve it here rather than refusing at conversion.
            ResolveMixedDtypeBinops(),
            RemoveMathCall(),
            # Clean empty states from branch lowering + body rewrites so the tiling passes
            # see a tidy CFG. (``ppl.Pipeline`` forbids duplicate pass types, so this single
            # end-of-prep cleanup covers both the branch-front and AST-rewrite output.)
            EmptyStateElimination(),
        ]
        # ``assume_even`` (GPU half2): the caller guarantees every tiled map extent is an
        # exact multiple of its width, so NO remainder. Mark every eligible map ``__tile_main``
        # (no peel) -- the single ``0:N:W`` map covers the range, and the ``__tile_main`` marker
        # makes GenerateTileIterationMask skip its mask (no mismatched GPU thread-block sizes).
        if assume_even:
            passes.append(SplitMapForTileRemainder(widths=widths_t, assume_even=True, even_widths=even_widths))
        elif remainder_strategy in _BRANCHED_REMAINDER:
            # GPU-only branched remainder: split into a ``__tile_main`` interior plus a masked or scalar tail, then
            # a post pass fuses both into one kernel with an if/else body. Refused on CPU.
            name = remainder_strategy.name
            if not is_gpu_device:
                raise NotImplementedError(
                    f"VectorizeMultiDim: remainder_strategy={name} is GPU-only "
                    "(needs device=GPU / target_isa=ISA.CUDA)."
                )
            if len(widths_t) != 1:
                raise NotImplementedError(
                    f"VectorizeMultiDim: remainder_strategy={name} supports K=1 "
                    f"(one tiled dim); got widths={widths_t!r}."
                )
            tail_mode = "masked_branch" if remainder_strategy is RemainderStrategy.BRANCHED_MASKED_TAIL else "scalar"
            passes.append(SplitMapForTileRemainder(widths=widths_t, tail_mode=tail_mode))
        elif remainder_strategy in (RemainderStrategy.MASKED_TAIL, RemainderStrategy.SCALAR_POSTAMBLE):
            # Split each tile map into a divisible ``__tile_main`` interior (mask-free) plus boundary regions,
            # before MarkTileDims so the replicated boundary maps are tagged too.
            if remainder_strategy is RemainderStrategy.SCALAR_POSTAMBLE:
                tail_mode = "tile_k1" if scalar_remainder_emit == "tile_k1" else "scalar"
            else:
                tail_mode = "masked"
            passes.append(SplitMapForTileRemainder(widths=widths_t, tail_mode=tail_mode))
        # Rewrite bare-if masked writes to ``__out = IT(cond, value)`` in the tiled bodies only; scalar tails
        # keep the bare-if, so this must run after the remainder split.
        passes.append(NormalizeMaskedWriteTasklets())
        if fuse_multiply_add:
            # ``a*b + c`` -> ``fma(a, b, c)`` on the split single-op tasklets, BEFORE the body is
            # nested + tiled, so the converter later lowers it to a single ``TileFMA`` (a native
            # FMA per ISA). Opt-in: a fused single-rounding differs from the separate ``*`` then
            # ``+`` (and a NumPy reference) by up to one ULP.
            passes.append(FuseMultiplyAdd())
        # Nest every innermost map body in an NSDFG: the walker is the only emit path, and a flat body would
        # leave it idle under a W-strided map (wrong numerics).
        passes.append(NestInnermostMapBodyIntoNSDFG(nest_provably_divisible=True, tiled_dims=len(widths_t)))
        # Vectorizer-entry precondition: the just-nested region carries no loose WCR (in-place
        # RMW must already be an explicit aug-assign; genuine reductions are lifted). Asserts
        # BOTH checkers (flat-body + inside-NSDFG) so no stray WCR reaches the tile emitters.
        passes.append(AssertNoBodyWCR())
        # Embedded wrapper -- expands body NSDFG boundary memlets to the full source-array
        # subset (design 2.4). MUST run between Nest and the walker (see the class docstring).
        passes.append(RunExpandNestedSDFGInputs())
        # Stage every ``Tasklet -> non-transient -> Tasklet`` bridge through per-subset
        # transient scalars. Width-independent: one scalar per distinct
        # subset, RMW subsets fold onto one, sibling write/read pairs join via WxR dep edges.
        # After this, no global access node mediates intermediate computation -- every
        # non-transient is a boundary source or sink.
        passes.append(StageGlobalArrayThroughScalars())
        # The frontend promotes a computed index to a symbol used in the subset (``A[__sym]``),
        # hiding the iter-var from the classifier; propagate the symbol's definition back in
        # (PropagateIndexSubsets: test_index_subset_propagation::test_iplusoffset_kernel_emits_no_gather).
        passes += [SymbolPropagation(), PropagateIndexSubsets()]
        # Conceptual order:
        #   MarkTileDims              (tag the outer map with TileDimSpec)
        #   StrideMapByTileWidths     (map step 1 -> W; iter_var now means "tile start")
        #   WidenAccesses             (widen memlets + transient descriptors, AFTER stride)
        #   GenerateTileIterationMask (mask reflects the final tile shape, after stride+widen)
        passes += [
            # GPU: tile only innermost maps inside a kernel so half2 intrinsics never reach host code.
            # ``assume_even`` must match the remainder split, or a strided map wraps a scalar body.
            MarkTileDims(
                widths=widths_t,
                require_gpu_resident=is_gpu_device,
                assume_even=assume_even,
                even_widths=even_widths,
            ),
            StrideMapByTileWidths(widths=widths_t),
        ]
        # Walker-primary tiling: stage every non-transient AccessNode in tile bodies through TileGather /
        # TileScatter per the per-dim lattice (CONSTANT -> Scalar, affine kinds -> tile, GATHER -> index tile).
        passes += [
            # WidenAccesses widens boundary subsets and lane-dependent transients and materializes per-lane
            # index tiles for gathers and scatters; InsertTileLoadStore wires them into ``_idx_<k>``.
            WidenAccesses(widths=widths_t, seed_lane_symbols=not config.tile_programs),
            GenerateTileIterationMask(widths=widths_t),
            InsertTileLoadStore(widths=widths_t, as_tile_iota=config.tile_programs),
            # Converter sees the walker's lib nodes + the mask in scope; sets has_mask=True +
            # wires _mask onto Tile{Binop, Unop, ITE, Reduce}.
            ConvertTaskletsToTileOps(widths=widths_t, as_tile_iota=config.tile_programs),
            # A map the emitters skipped still carries the stride ``StrideMapByTileWidths`` gave
            # it, and a scalar body under ``step = W`` runs one iteration in W. The two select
            # through different predicates -- the shared gate reads ``all_nodes_between``, which
            # answers EMPTY for a body holding a dead-end node, while the emitters demand a single
            # body NSDFG -- so give the step back wherever no tile op was emitted.
            RestoreUntiledMapStride(widths=widths_t),
            # Exit gate: a body tasklet the converter could not classify now carries tile-shaped
            # connectors, so the kernel cannot be emitted -- refuse it instead of shipping a body
            # that would compile against a pointer (or not compile at all).
            _AssertTileOpsLowered(widths=widths_t),
            # A gather lowered to an index tile leaves the per-lane index symbols ``WidenAccesses`` seeded unread
            PruneUnreadLaneSymbols(),
            PruneUnreadConstantBridges(),
            # Type a literal/Symbol ITE arm left in a scalar tasklet (e.g. a branched remainder) so
            # codegen never emits a bare literal (fp16_ite_literal_arm_cudatest, branched_tail_remainder_cudatest).
            CastScalarIteLiteralArms(),
        ]
        # Branched (GPU-only) post-transform: after the tile emitters lowered the ``__tile_main``
        # interior mask-free and prepared the tail (masked tile ops, or left scalar), fuse each pair
        # into ONE GPU kernel with an if(full-tile)/else(remainder) ``ConditionalBlock`` body --
        # reusing both bodies UNCHANGED (no arithmetic-select flatten). Runs LAST so it sees the
        # fully-lowered tile ops. The GPU-only + K=1 preconditions were enforced at the split site.
        if remainder_strategy in _BRANCHED_REMAINDER:
            passes.append(FuseBranchedTailRemainder(widths=widths_t))
        super().__init__(passes)
        self._widths = widths_t
        self._target_isa = target_isa
        # ``target_isa=ISA.CUDA`` (GPU tile backend) implies device=GPU; an explicit
        # ``device=GPU`` also selects it. Everything else is CPU.
        self._device = DeviceType.GPU if (device == DeviceType.GPU or target_isa is ISA.CUDA) else DeviceType.CPU
        # The GPU entry point sets the group of its tiles; a CPU tile is one thread's (one core's) register tile
        self._tile_group = TileGroup.THREAD
        self._lanes_per_thread = 1
        self._num_warps = 4
        self._remainder_strategy = remainder_strategy
        self._branch_mode = branch_mode
        self._expand_tile_nodes = expand_tile_nodes
        self._validate = validate
        self._validate_all = validate_all
        self._tile_programs = config.tile_programs
        self._assume_even = assume_even

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> dict[str, Any] | None:
        """Run the prep + emit pipeline, then expand lib nodes + audit.

        The K-dim tile is taken over the last ``K`` params of one innermost map of the canonical
        input (see the class docstring for the input contract). Every pass of the pipeline parses names from text, so
        the whole run is under the dtypes the input declares, with the input rebuilt at them first.

        :param sdfg: SDFG to transform in place.
        :param pipeline_results: Carry-in from any enclosing pipeline.
        :returns: Whatever the inner pipeline returned.
        """
        with equalized(sdfg):
            return self.vectorize(sdfg, pipeline_results)

    def vectorize(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """The body of :meth:`apply_pass`, once the input is equalized."""
        # Snapshot the caller's SDFG BEFORE any mutation so a later ``VectorizeUnsupported``
        # refusal (an un-tileable body-WCR reduction, or a prep pass that could not lower the
        # kernel to a valid tileable form) can roll the caller-owned object back to this pristine,
        # correct input and leave it un-tiled -- a clean refusal instead of a crash or a
        # half-transformed SDFG. Cheap relative to the compile that follows; taken once per call.
        snapshot = copy.deepcopy(sdfg)
        # A ``VectorizeUnsupported`` naming maps marks those maps scalar and restarts from the snapshot; one
        # naming none refuses the kernel and restores the pristine input. Warned, never silent.
        while True:
            try:
                result = self._vectorize_once(sdfg, pipeline_results)
                break
            except VectorizeUnsupported as unsupported:
                marked = mark_maps_no_vectorize(snapshot, tuple(source_map_label(label) for label in unsupported.maps))
                if not marked:
                    warnings.warn(
                        f"VectorizeMultiDim: refusing to vectorize {sdfg.name!r}; leaving it "
                        f"un-tiled (correct, un-optimized): {unsupported}"
                    )
                    restore_sdfg_in_place(sdfg, snapshot)
                    return None
                warnings.warn(
                    f"VectorizeMultiDim: leaving map(s) {sorted(marked)} of {sdfg.name!r} un-tiled "
                    f"and tiling the rest: {unsupported}"
                )
                restore_sdfg_in_place(sdfg, copy.deepcopy(snapshot))
        # An empty emit is not a success: tile passes skip maps they refuse (e.g. an opaque library node),
        # so count it here, before tile nodes are expanded away. Not worded as a refusal.
        if not any(isinstance(node, EMITTABLE_TILE_NODE_TYPES) for node, _ in sdfg.all_nodes_recursive()):
            warnings.warn(
                f"VectorizeMultiDim: tiled nothing in {sdfg.name!r} -- no map passed the tile-candidate "
                f"gate, so the SDFG is correct but un-vectorized",
                stacklevel=2,
            )
        # Stamp ``target_isa`` + the concrete implementation on every tile lib node
        # UNCONDITIONALLY, even when expansion is deferred: a deferred SDFG
        # (``expand_tile_nodes=False``) is expanded later by the caller / ``compile()``, so its
        # nodes must already carry the chosen ISA (e.g. ``cuda``) to avoid the ``pure`` default.
        # Cheap + idempotent.
        self._select_tile_implementations(sdfg)
        self._align_tile_arrays(sdfg)
        # Finalize the lifted NON-tile lib nodes (Einsum, Reduce) UNCONDITIONALLY, even when
        # tile-node expansion is deferred: a deferred GPU SDFG must return with its ``Reduce``
        # GPU-placed + ``GPUAuto``/cub-stamped so the caller's later ``expand_library_nodes()``
        # lowers a real GPU reduction, not the host pure fallback. No-op with no non-tile node.
        self._finalize_lifted_library_nodes(sdfg)
        # ``expand_tile_nodes=False`` defers ``sdfg.expand_library_nodes()`` to the caller
        # (SDFG returns with tile lib nodes present).
        if self._expand_tile_nodes:
            sdfg.expand_library_nodes(predicate=_expandable_during_vectorization)
        # Runtime check of the declared nonnegativity of the symbols. parallelize() input has
        # no guard yet; on canonical input the existing guard makes this a no-op.
        insert_assumption_guards(sdfg)
        # Exit sweep + postcondition: passes above mint nested SDFGs (Nest, LoopToMap, lib-node
        # expansion) that take the property default, which follows the global config.
        disable_openmp_sections(sdfg)
        assert not any(nested.openmp_sections for nested in sdfg.all_sdfgs_recursive())
        # Final validate (gated on the ``validate`` knob, default on): the core passes
        # (WidenAccesses + tile-lib insertion) leave the SDFG transiently invalid, so the
        # per-subpass gate skips them; by here they've all completed (and, on the expand path,
        # lowered to tasklets), so the SDFG must be valid again. This is the whole-pipeline
        # validity check; ``validate_all`` additionally checks between subpasses.
        if self._validate:
            sdfg.validate()
        return result

    def _vectorize_once(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> int | None:
        # One attempt: structural prep, then the tile pipeline.
        # Taken AFTER the snapshot so a ``VectorizeUnsupported`` refusal hands the caller back
        # their input untouched.
        disable_openmp_sections(sdfg)
        # Give every map a concrete schedule before tiling so sequential and parallel reductions are told
        # apart. Idempotent; rerun after reduction lifts add library nodes.
        self._assign_default_schedules(sdfg)
        if self._device == DeviceType.GPU:
            mark_host_maps_no_vectorize(sdfg)
        # Rewrite an in-NSDFG reduction to the boundary shape the walker folds via ``TileReduce``; with
        # the ``WCRToAugAssign`` below this is what a non-canonical ``dace.map`` reduction still needs
        # (reduction_via_map_test::test_masked_reduce_via_map).
        # MarkTileDims requires unit-step maps; fold a non-unit step into the index (canonical TSVC
        # s111 / s122 / s172 still arrive strided: tsvc_canonicalize_vectorize_corpus_test).
        NormalizeStridedMaps().apply_pass(sdfg, {})
        # Scalar-localize an array-slot WCR (``s[3] += a[i]*b[i]``) so the widener can fold it
        # (reduction_scalar_local_prep_test::test_array_slot_dot_widens_with_or_without_the_prep).
        PrepareReductionForWidening().apply_pass(sdfg, {})
        NormalizeWCR().apply_pass(sdfg, {})
        # The pure-WCR boundary reduction (``acc = sum(A)`` -- scalar ``CR:op`` at MapExit, no
        # carry-in read) is kept as a map-exit WCR (not lifted to a buffer + ``Reduce``) so
        # codegen lowers it directly (CPU ``reduction(op:var)``; GPU block-reduce + one atomic
        # per block); ``LiftMapReductionToReduce(pure_wcr_only=True)`` is the opt-in buffer form.
        # ``vectorized`` selects the CPU horizontal-SIMD fold; the GPU path lifts UN-vectorized so
        # a lifted ``Reduce`` stays device-selectable.
        reduce_vectorized = self._device != DeviceType.GPU
        # Materialise nested pure-WCR reductions while the WCR is intact. A body-NSDFG map may fold
        # SEVERAL independent scalar accumulators (azimint ``s += a[j]; cnt += 1``); each is lifted
        # in place to a product buffer + WCR-free ``Reduce``, so no in-NSDFG WCR survives.

        # A tile program folds a reduction nested in its kernel in registers (``TileReduce`` into the carried
        # accumulator); it cannot hold a buffer the size of the reduced range with a ``Reduce`` over it.
        if not self._tile_programs:
            LiftMapReductionToReduce(
                vectorized=reduce_vectorized, pure_wcr_only=True, nested_only=True, wcr_free_output=True
            ).apply_pass(sdfg, {})
        # Canonicalization already parallelized every loop that can be (never re-parallelize here);
        # a loop left in a body keeps that body un-tiled.
        # Canonical form keeps an in-body reduction as a WCR edge; the tile emitters need it as an
        # explicit read-modify-write (polybench gramschmidt).
        sdfg.apply_transformations_repeated(WCRToAugAssign, permissive=False, validate=False)
        # Inline wrapper NSDFGs + collapse adjacent single-param maps so a K-dim tile spans K map dims
        # (test_nest_innermost_map_body::test_k2_broadcast_tile_k1_tail_stays_valid_through_nest).
        normalize_loop_nests(sdfg)
        # ExpandNestedSDFGInputs runs as an embedded Pass (see ``RunExpandNestedSDFGInputs``);
        # it fires after Nest and before MarkTileDims / the walker.
        return super().apply_pass(sdfg, pipeline_results)

    #: Passes after which the SDFG is intentionally TRANSIENTLY invalid (a later pass in the
    #: same structural sequence repairs it), so the per-subpass validate gate must NOT
    #: validate right after them: ``WidenAccesses`` onward widen memlets / insert tile lib
    #: nodes before the lib nodes consume them -- not valid again until
    #: ``ConvertTaskletsToTileOps`` completes. ``NestInnermostMapBodyIntoNSDFG`` is NOT
    #: listed: it clears the stale scalar-staging ``other_subset`` on its boundary edges, so
    #: it leaves a VALID SDFG. The final ``sdfg.validate()`` re-checks the end state.
    _SKIP_VALIDATE_AFTER: tuple[type[ppl.Pass], ...] = (
        WidenAccesses,
        GenerateTileIterationMask,
        InsertTileLoadStore,
        ConvertTaskletsToTileOps,
    )

    # ``Any``: a subpass result is whatever that pass returns; the base declares ``Optional[Any]``.
    def apply_subpass(self, sdfg: dace.SDFG, p: ppl.Pass, state: dict[str, Any]) -> Any:
        """Run a pipeline subpass, then ``sdfg.validate()`` for the cleaning / structural
        passes that leave a valid SDFG.

        Validate after each such pass so a malformation is reported RIGHT
        AFTER the pass that produced it -- with the pass name -- instead of surfacing as a
        cryptic failure in a later consumer. Skips the passes that deliberately leave the SDFG
        transiently invalid (:data:`_SKIP_VALIDATE_AFTER`); the final validate in
        :meth:`apply_pass` re-checks the end state.
        """
        r = super().apply_subpass(sdfg, p, state)
        if self._validate_all and not isinstance(p, self._SKIP_VALIDATE_AFTER):
            try:
                sdfg.validate()
            except Exception as ex:  # noqa: BLE001 - a prep pass left the SDFG un-tileable
                # A prep pass that cannot lower this kernel to a VALID form (e.g. the branch front
                # leaving a nested-if body NSDFG with an unbound staged-read symbol) is a capability
                # limit for this kernel, not a run-ending fault. Signal ``VectorizeUnsupported`` so
                # ``apply_pass`` refuses this one kernel -- restoring the pristine input un-tiled and
                # warning -- instead of aborting the sweep. The pass name rides along for the log.
                raise VectorizeUnsupported(
                    f"preprocessing pass {type(p).__name__!r} left the SDFG in a form that cannot be tiled: {ex}"
                ) from ex
        return r

    @staticmethod
    def _assign_default_schedules(sdfg: dace.SDFG) -> None:
        # Give every map a concrete schedule (Sequential / CPU_Multicore / GPU_Device), replacing
        # ``ScheduleType.Default``.

        # A map minted inside a kernel (ParallelizeLoops over a loop in a GPU_Device body) is a loop of
        # one thread: inferred, its Default would become GPU_ThreadBlock, and the kernel would carry
        # thread-block maps beside the gpu_block_size the offload chose, which the GPU code generator
        # refuses (CloudSC fp64 x 2, kernel ``for_1327_fis0_lanes``).
        for node, state in sdfg.all_nodes_recursive():
            if (
                isinstance(node, dace.nodes.MapEntry)
                and node.map.schedule == dace.ScheduleType.Default
                and is_devicelevel_gpu(state.sdfg, state, node)
            ):
                node.map.schedule = dace.ScheduleType.Sequential
        infer_types.set_default_schedule_and_storage_types(sdfg, None)

    def _finalize_lifted_library_nodes(self, sdfg: dace.SDFG) -> None:
        # Select native BLAS implementations for any NON-tile library node lifted during prep (``Einsum`` -> GEMM/GEMV,
        # ``Reduce``, ...) so it expands to a fast library call.

        has_nontile_libnode = any(
            isinstance(node, dace.nodes.LibraryNode) and not isinstance(node, TILE_NODE_TYPES)
            for node, _ in sdfg.all_nodes_recursive()
        )
        if not has_nontile_libnode:
            return
        # Finalize for the TARGET device, not always CPU: a GPU-path reduction must pick the
        # GPU ``Reduce`` expansion (cub / GPUAuto), else its expansion emits host code touching
        # GPU_Global buffers. CPU multi-dim stays CPU.
        device = self._device
        if device == DeviceType.GPU:
            self._gpu_place_reductions(sdfg)
        set_fast_implementations(sdfg, device)
        infer_types.infer_connector_types(sdfg)
        infer_types.set_default_schedule_and_storage_types(sdfg, None)

    def _gpu_place_reductions(self, sdfg: dace.SDFG) -> None:
        # GPU-place every lifted top-level ``Reduce`` so ``GPUAuto`` / cub applies.

        gpu = dace.dtypes.StorageType.GPU_Global
        host = (dace.dtypes.StorageType.CPU_Heap, dace.dtypes.StorageType.Default, dace.dtypes.StorageType.Register)
        for state in sdfg.states():
            for node in state.nodes():
                if not isinstance(node, Reduce):
                    continue
                node.schedule = dace.dtypes.ScheduleType.GPU_Device
                for e in state.in_edges(node):
                    if e.data is None or e.data.data is None:
                        continue
                    desc = sdfg.arrays[e.data.data]
                    if desc.transient and desc.storage in host:
                        desc.storage = gpu

    def _select_tile_implementations(self, sdfg: dace.SDFG) -> None:
        # Stamp ``target_isa`` on every emitted tile lib node and resolve its concrete implementation before expansion.

        host_isa = self._target_isa in CPU_SIMD_ISAS | {ISA.SCALAR}
        resolver = scopes.ScopedSymbolResolver()
        masked_kernels: dict[int, bool] = {}
        for node, parent in sdfg.all_nodes_recursive():
            if isinstance(node, TILE_NODE_TYPES):
                node.target_isa = self._target_isa
                # A host ISA's header backend is host functions, which device code cannot call; the
                # pure expansion is the loop the kernel runs per thread (CloudSC fp64 x 2 on the GPU).
                on_gpu = is_devicelevel_gpu(parent.sdfg, parent, node)
                if on_gpu and self._tile_group is not TileGroup.THREAD:
                    node.group, node.num_warps = self._tile_group, self._num_warps
                    node.lanes_per_thread = self._lanes_per_thread
                    for entry, entry_state in helpers.get_parent_maps(parent, node):
                        if entry.map.schedule == dace.ScheduleType.GPU_Device:
                            # The thread-block maps of its tiles size the block, not the size the offload chose
                            entry.map.gpu_block_size = None
                            node.lane_bounds = _block_tile_lane_bounds(
                                node, parent, entry, entry_state, resolver, masked_kernels
                            )
                if host_isa and on_gpu and node.group is TileGroup.THREAD:
                    node.implementation = "pure"
                else:
                    node.implementation = select_tile_implementation(node, parent)

    def _align_tile_arrays(self, sdfg: dace.SDFG) -> None:
        # Declare the natural vector alignment on every register tile a tile op touches.
        for sd in sdfg.all_sdfgs_recursive():
            for state in sd.states():
                for node in state.nodes():
                    if not isinstance(node, TILE_NODE_TYPES):
                        continue
                    for edge in state.in_edges(node) + state.out_edges(node):
                        if edge.data is None or edge.data.data is None:
                            continue  # empty memlet: an ordering edge, no array behind it
                        desc = sd.arrays.get(edge.data.data)
                        # Array only: a tile op also takes Scalar broadcast operands, and Scalar
                        # exposes ``alignment`` read-only -- it has no declaration to attribute.
                        if not isinstance(desc, dace.data.Array) or not desc.transient:
                            continue
                        if desc.storage != dace.dtypes.StorageType.Register:
                            continue
                        desc.alignment = tile_alignment_bytes(desc)


def tile_alignment_bytes(desc: dace.data.Data) -> int:
    """Alignment to declare for a register tile: its own byte size, rounded DOWN to a power of two
    and capped at 16 (the widest host/device vector access).

    The tile-op codegen reads this number back to decide how wide a reinterpret it may emit, so it
    must be something the DECLARATION really provides -- under-promising costs a narrower load,
    over-promising is a misaligned access that faults. A symbolic extent yields no provable size, so
    the element's own alignment is all that is claimed.
    """
    nbytes = desc.dtype.bytes
    for dim in desc.shape:
        if dace.symbolic.issymbolic(dim):
            return desc.dtype.bytes
        nbytes *= int(dim)
    if nbytes <= 0:
        return desc.dtype.bytes
    return min(16, 1 << (nbytes.bit_length() - 1))


def _block_tile_lane_bounds(
    node: LibraryNode,
    state: dace.SDFGState,
    kernel: dace.nodes.MapEntry,
    kernel_state: dace.SDFGState,
    resolver: scopes.ScopedSymbolResolver,
    masked_kernels: dict[int, bool],
) -> list[str]:
    """The ``lane_bounds`` of a block tile ``node`` in the ``kernel`` map its widths stride: the iterations each tiled
    dim has left from the tile start. A block tile is wider than the lanes the even extent is a multiple of, so the
    last tile of a dim may end past the map. The symbols of the bounds are threaded into the nested SDFGs around
    ``node``; no bounds for a map its widths do not stride, one they divide (the interior of a remainder split), or
    one whose iteration mask covers its last tile (``masked_kernels`` caches that per kernel)."""
    K = len(node.widths)
    params, ranges = kernel.map.params[-K:], kernel.map.range.ranges[-K:]
    if len(ranges) != K or any(step != width for (_, _, step), width in zip(ranges, node.widths, strict=True)):
        return []
    extents = [end + 1 - begin for begin, end, _ in ranges]
    if all(symbolic.simplify(sympy.Mod(e, w)) == 0 for e, w in zip(extents, node.widths, strict=True)):
        return []
    if id(kernel) not in masked_kernels:
        masked_kernels[id(kernel)] = _masks_its_iterations(kernel, kernel_state)
    if masked_kernels[id(kernel)]:
        return []
    bounds = [end + 1 - symbolic.symbol(param) for param, (_, end, _) in zip(params, ranges, strict=True)]
    names = sorted({str(sym) for bound in bounds for sym in bound.free_symbols})
    nested: list[dace.SDFG] = []
    sd = state.sdfg
    while sd is not kernel_state.sdfg:
        nested.append(sd)
        sd = required(sd.parent_sdfg)
    for inner in reversed(nested):
        nsdfg = required(inner.parent_nsdfg_node)
        thread_symbols_into_nsdfg(inner, nsdfg, names, required(inner.parent_sdfg), required(inner.parent), resolver)
        resolver.invalidate_sdfg(inner)
    return [symbolic.symstr(bound, cpp_mode=True) for bound in bounds]


def _masks_its_iterations(kernel: dace.nodes.MapEntry, kernel_state: dace.SDFGState) -> bool:
    """Whether ``kernel`` holds the iteration mask of a masked remainder: its masked tiles skip the lanes past the
    map, and the full-tile branch a fused remainder guards them with covers no such lane."""
    params = set(kernel.map.params)
    for node in kernel_state.scope_subgraph(kernel).nodes():
        inner = node.sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.NestedSDFG) else [(node, None)]
        if any(isinstance(n, TileMaskGen) and params & set(n.iter_vars) for n, _ in inner):
            return True
    return False


class VectorizeCPUMultiDim(VectorizeMultiDim):
    """CPU entry point for the K-dim masked tile-op pipeline.

    A thin wrapper that pins ``device=DeviceType.CPU`` on :class:`VectorizeMultiDim`;
    every other knob (``widths``, ``target_isa`` in the CPU ISA set, ``branch_mode``,
    ...) is forwarded unchanged. Kept as the stable public name / import path the
    corpus harness and tests use.
    """

    def __init__(self, config: VectorizeConfig) -> None:
        super().__init__(dataclasses.replace(config, device=DeviceType.CPU))


class VectorizeGPUMultiDim(VectorizeMultiDim):
    """GPU (CUDA half2 / FP16x2) entry point for the K-dim masked tile-op pipeline.

    A thin wrapper that fixes the GPU knob row on :class:`VectorizeMultiDim`:

    * ``device = DeviceType.GPU`` -- CPU horizontal folds are replaced by GPU-placed
      ``Reduce`` nodes; lifted library nodes finalize for the GPU.
    * ``target_isa = ISA.CUDA`` -- the innermost tile op lowers to ``dace/tile_ops/cuda.h``
      (native ``__hadd2`` / ``__hmul2`` / ... half2 intrinsics, 2 fp16 lanes per instruction).
    * ``widths = (2,)`` default -- half2 processes two fp16 lanes per instruction; a wider
      even width (4, 8) uses the SAME half2 fast path, looping ``i += 2`` (``#pragma unroll``)
      to emit ``width / 2`` consecutive half2 instructions per tile.
    * ``remainder_strategy = BRANCHED_MASKED_TAIL`` at K=1 -- a GPU kernel emits NO scalar
      remainder loop and no second kernel: ONE ``lb:ub:W`` strided map whose body branches on
      ``i + W - 1 <= ub`` into the mask-free (widened) tile body or the masked tile body. A
      second masked map would otherwise become a second GPU_Device kernel of a different
      thread-block size. ``assume_even=True`` opts out to the single unbranched strided map,
      with the caller guaranteeing the even extent.

    The tile ops must run inside a GPU kernel for the ``__device__`` half2 intrinsics to
    apply, so the target map must ALREADY be ``GPU_Device``-scheduled (or a ``Sequential`` map
    nested through scopes / NestedSDFG boundaries inside a ``GPU_Device`` scope). This pass does
    NOT offload / schedule: it assumes the caller -- the canonicalize-GPU pipeline
    (``finalize_for_target(sdfg, 'gpu')`` -> :func:`~dace.transformation.passes.canonicalize.finalize.offload_to_gpu`)
    -- moved the SDFG onto the device FIRST, and only vectorizes the already-resident maps
    (:class:`MarkTileDims` with ``require_gpu_resident=True`` skips host maps). It never calls
    ``apply_gpu_transformations`` -- device offload is the caller's job, never the vectorizer's,
    so running the vectorizer is idempotent w.r.t. offloading. On an un-offloaded (host) SDFG it
    finds no GPU-resident innermost map and no-ops.
    """

    def __init__(self, config: VectorizeConfig) -> None:
        """Build the GPU orchestrator from a :class:`VectorizeConfig`.

        The GPU row pins ``device=GPU`` and ``target_isa=CUDA``. The K=1 default remainder
        handling is ``branched_masked_tail`` (one kernel: if full-tile -> mask-free widened tile /
        else -> masked tile, no scalar loop), so a non-divisible extent works out of the box
        (``assume_even=False``); pass ``assume_even=True`` to opt into the even fast path (single
        strided map, no remainder). ``widths`` (innermost must be even) and the remaining flags come from
        ``config`` -- GPU callers typically pass ``VectorizeConfig(widths=(2,), expand_tile_nodes=False)``.

        The input SDFG must ALREADY be GPU-offloaded (its maps ``GPU_Device``-scheduled). This
        pass never offloads / schedules the SDFG itself (no ``apply_gpu_transformations``): the
        canonicalize-GPU pipeline offloads BEFORE the vectorizer runs.

        :param config: The vectorizer configuration; its ``device`` / ``target_isa`` are overridden with the GPU
            values, and ``assume_even`` is derived from the request and remainder strategy.
        """
        # GPU multidim DEFAULT (K=1): the ``branched_masked_tail`` remainder strategy -- one kernel
        # with ``if(full-tile) -> mask-free (widened) tile body / else -> MASKED tile body`` -- so
        # vectorization works out of the box on ANY extent (assume_even=False, no RAISE on a
        # provably-non-divisible extent, no second remainder kernel) and the remainder stays a tile:
        # no scalar lane loop is emitted at all. This is the ONLY place the device picks a strategy
        # for the caller: the base :class:`VectorizeMultiDim` default (``masked_tail``) stays
        # untouched, so the CPU path is unaffected. Applied only when the caller left that base
        # default and the tile is single-dim; the branched strategies are K=1-only, so a K>1 thread-block
        # request keeps the even-extent fast path. K>1 tile programs honor masked remainders instead.
        # Any explicitly requested strategy is honored as given -- ``branched_tail`` (scalar else-arm)
        # remains reachable by naming it.
        resolved = config
        if len(config.widths) == 1 and not config.assume_even and config.remainder_strategy is None:
            resolved = dataclasses.replace(config, remainder_strategy=RemainderStrategy.BRANCHED_MASKED_TAIL)
        elif resolved.remainder_strategy is None:
            resolved = dataclasses.replace(resolved, remainder_strategy=RemainderStrategy.MASKED_TAIL)
        # A branched strategy handles the non-divisible extent itself, so it must NOT run under
        # ``assume_even`` (which would instead RAISE on the provably-non-divisible case). Tile
        # programs also support full and boundary masks at K > 1. Their scalar postamble remains
        # even-only: the Python tile backend cannot emit a GPU map without tile ops.
        branched = resolved.remainder_strategy in _BRANCHED_REMAINDER
        tile_remainder = branched or resolved.remainder_strategy in (
            RemainderStrategy.FULL_MASK,
            RemainderStrategy.MASKED_TAIL,
        )
        assume_even = (resolved.assume_even or not tile_remainder) if resolved.tile_programs else not branched
        # A block tile: each thread takes the given innermost lanes, and the tile spans the block's threads
        lanes_per_thread = resolved.widths[-1]
        if resolved.tile_group is TileGroup.BLOCK:
            threads = 32 * resolved.num_warps
            resolved = dataclasses.replace(resolved, widths=(*resolved.widths[:-1], lanes_per_thread * threads))
        super().__init__(
            dataclasses.replace(resolved, device=DeviceType.GPU, target_isa=ISA.CUDA, assume_even=assume_even),
            even_widths=(*resolved.widths[:-1], lanes_per_thread),
        )
        self._tile_group = resolved.tile_group
        self._lanes_per_thread = lanes_per_thread
        self._num_warps = resolved.num_warps
        self._requested = config

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> dict[str, Any] | None:
        if self._requested.tile_programs:
            # A tile DSL has no complex type: complex data becomes float pairs before the tasklets are split
            ComplexToRealPairs().apply_pass(sdfg, pipeline_results)
        # Under the thread-block lowering the iteration of a block tile's map is a whole thread block, every thread
        # of which would reduce into the map's output, and a map inside a kernel runs on threads the kernel's own map
        # already took: an SDFG with either keeps one thread's register tiles. One program per tile does neither
        thread_lowered = self._tile_group is TileGroup.BLOCK and not self._requested.tile_programs
        if thread_lowered and (_has_kernel_reduction(sdfg) or _has_map_inside_kernel(sdfg)):
            thread_tiles = type(self)(dataclasses.replace(self._requested, tile_group=TileGroup.THREAD))
            return thread_tiles.apply_pass(sdfg, pipeline_results)
        return super().apply_pass(sdfg, pipeline_results)


def _has_map_inside_kernel(sdfg: dace.SDFG) -> bool:
    """Whether a map of ``sdfg`` (recursively) runs inside a ``GPU_Device`` map, i.e. per thread."""
    for sd in sdfg.all_sdfgs_recursive():
        for state in sd.states():
            scopes = state.scope_dict()
            for node in state.nodes():
                if not isinstance(node, dace.nodes.MapEntry):
                    continue
                parent = scopes[node]
                while parent is not None:
                    if parent.map.schedule == dace.dtypes.ScheduleType.GPU_Device:
                        return True
                    parent = scopes[parent]
                if node.map.schedule != dace.dtypes.ScheduleType.GPU_Device and _inside_kernel(sd):
                    return True
    return False


def _inside_kernel(sdfg: dace.SDFG) -> bool:
    """Whether ``sdfg`` is nested (at any depth) in a state scope under a ``GPU_Device`` map."""
    while sdfg.parent_nsdfg_node is not None:
        state = sdfg.parent
        parent = state.entry_node(sdfg.parent_nsdfg_node)
        while parent is not None:
            if isinstance(parent, dace.nodes.MapEntry) and parent.map.schedule == dace.dtypes.ScheduleType.GPU_Device:
                return True
            parent = state.entry_node(parent)
        sdfg = sdfg.parent_sdfg
    return False


def _has_kernel_reduction(sdfg: dace.SDFG) -> bool:
    """Whether a ``GPU_Device`` map of ``sdfg`` (recursively) writes its output through a write-conflict resolution."""
    return any(
        isinstance(node, dace.nodes.MapExit)
        and node.map.schedule == dace.dtypes.ScheduleType.GPU_Device
        and any(edge.data.wcr is not None for edge in state.in_edges(node))
        for node, state in sdfg.all_nodes_recursive()
    )


class VectorizeMap(ppl.Pass):
    """Vectorize the map ``entry`` of ``state`` by ``config`` (the device picks the CPU or the GPU vectorizer).

    :param config: The vectorizer configuration, as :class:`VectorizeMultiDim` takes it.
    :param state: The state that holds the map.
    :param entry: The map to vectorize; it must be top-level in ``state``.
    """

    CATEGORY: str = "Vectorization"

    def __init__(self, config: VectorizeConfig, state: SDFGState, entry: nodes.MapEntry) -> None:
        super().__init__()
        self.config = config
        self.state = state
        self.entry = entry

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def vectorizer(self) -> VectorizeMultiDim:
        """The device's vectorizer for :attr:`config`."""
        if self.config.device is dace.DeviceType.GPU:
            return VectorizeGPUMultiDim(self.config)
        return VectorizeCPUMultiDim(self.config)

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> nodes.NestedSDFG:
        """Nest the map and vectorize the nest.

        :returns: The nested SDFG node that now holds the vectorized map.
        :raises ValueError: The map is not top-level in its state, or not in ``sdfg``.
        """
        if self.state.sdfg is not sdfg:
            raise ValueError(f"VectorizeMap: the state of map {self.entry.map.label!r} is not in {sdfg.label!r}")
        if self.state.entry_node(self.entry) is not None:
            raise ValueError(f"VectorizeMap: map {self.entry.map.label!r} is inside another map; name the outer one")
        scope = self.state.scope_subgraph(self.entry, include_entry=True, include_exit=True)
        nest = helpers.nest_state_subgraph(sdfg, self.state, scope, name=f"{self.entry.map.label}_vectorized")
        self.vectorizer().apply_pass(nest.sdfg, {})
        return nest
