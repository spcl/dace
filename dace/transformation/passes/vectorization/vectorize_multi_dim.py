# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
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
import re
import warnings
from collections.abc import Sequence
from typing import Any

import sympy
from ordered_set import OrderedSet

import dace
from dace import properties, symbolic
from dace.codegen.common import gpu_max_shared_memory
from dace.config import Config
from dace.dtypes import DeviceType
from dace.libraries.standard.helper import get_parent_maps
from dace.libraries.standard.nodes.reduce import Reduce
from dace.libraries.tileops.dispatch import CPU_SIMD_ISAS, TileGroup, select_tile_implementation
from dace.libraries.tileops.expansions import share_tiles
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
from dace.sdfg import infer_types
from dace.sdfg.nodes import LibraryNode
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.sdfg import scope_bound_names
from dace.sdfg.state import ControlFlowRegion, is_read, is_written
from dace.transformation import helpers
from dace.transformation import pass_pipeline as ppl
from dace.transformation.auto.auto_optimize import set_fast_implementations

# Pipeline order: InsertTileLoadStore (the walker) stages tile
# transients and emits the TileGather / TileScatter / TileMaskGen boundary; ConvertTaskletsToTileOps
# then rewrites the raw tasklets between staged tiles into TileBinop / TileITE / TileReduce.
from dace.transformation.dataflow import MapCollapse, WCRToAugAssign
from dace.transformation.gpu_helpers import gpu_kernels
from dace.transformation.interstate import InlineMultistateSDFG, InlineSDFG, StateFusionExtended
from dace.transformation.interstate.expand_nested_sdfg_inputs import ExpandNestedSDFGInputs
from dace.transformation.passes.analysis import scopes
from dace.transformation.passes.canonicalize import prune_and_inline_nested_sdfgs as prune_and_inline
from dace.transformation.passes.canonicalize.empty_state_elimination import EmptyStateElimination
from dace.transformation.passes.canonicalize.expand_fill_copy import expand_transfer_nodes, expands_to_map
from dace.transformation.passes.canonicalize.normalization.normalize_loops_and_maps import NormalizeStridedMaps
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR
from dace.transformation.passes.canonicalize.pipeline import disable_openmp_sections
from dace.transformation.passes.complex_to_real_pairs import ComplexToRealPairs
from dace.transformation.passes.equalize_symbol_dtypes import equalized
from dace.transformation.passes.gpu_shared_memory import is_shared_container
from dace.transformation.passes.length_one_array_scalar_conversion import (
    ConvertLengthOneArraysToScalars,
)
from dace.transformation.passes.pattern_matching import collapse_multigraph_to_nx
from dace.transformation.passes.privatize_transients import privatize_interior_transients
from dace.transformation.passes.split_tasklets import SplitTasklets
from dace.transformation.passes.symbol_propagation import SymbolPropagation
from dace.transformation.passes.tile_synchronization import is_block_tile_node, kernel_nodes
from dace.transformation.passes.unique_names import rename_scope_params, sdfg_names
from dace.transformation.passes.vectorization.branch_normalization import BranchNormalization
from dace.transformation.passes.vectorization.bypass_trivial_assign_tasklets import BypassTrivialAssignTasklets
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.convert_tasklets_to_tile_ops import (
    ConvertTaskletsToTileOps,
    invariant_reduction_addend_violations,
    lane_id_const_assign_violations,
    unfoldable_reduction_violations,
    unlowerable_indexed_read_violations,
    unlowerable_tasklet_violations,
)
from dace.transformation.passes.vectorization.demote_data_reading_interstate_symbols import (
    DemoteDataReadingInterstateSymbols,
)
from dace.transformation.passes.vectorization.enums import ISA, BranchMode, RemainderStrategy
from dace.transformation.passes.vectorization.fuse_branched_tail_remainder import FuseBranchedTailRemainder
from dace.transformation.passes.vectorization.fuse_multiply_add import FuseMultiplyAdd
from dace.transformation.passes.vectorization.generate_tile_iteration_mask import (
    GenerateTileIterationMask,
)
from dace.transformation.passes.vectorization.inline_held_index_loads import InlineHeldIndexLoads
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
from dace.transformation.passes.vectorization.seed_scalar_partials import SeedScalarPartials
from dace.transformation.passes.vectorization.split_map_for_tile_remainder import (
    SplitMapForTileRemainder,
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
    tile_widths_state,
)
from dace.transformation.passes.vectorization.utils.mask_scaffold import thread_symbols_into_nsdfg
from dace.transformation.passes.vectorization.utils.pass_invariants import (
    carried_selection_violations,
    jointly_indexed_violations,
    lane_varying_interstate_guard,
    map_body_wcr_violations,
    nested_gather_violations,
    nested_sdfg_wcr_violations,
    no_lane_collapsing_nested_sdfgs,
    no_widened_scalar_tasklets,
    pair_gather_violations,
)

# Unified WidenAccesses pass.
from dace.transformation.passes.vectorization.widen_accesses import (
    PruneUnreadLaneSymbols,
    WidenAccesses,
    computed_symbol_violations,
    lane_varying_guard_violations,
)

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
    """Apply :class:`ExpandNestedSDFGInputs` until no NestedSDFG matches.

    Restarts enumeration after every apply; refusals are cached and only the
    apply's own state plus its nested subtree are re-probed.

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
    """Every control-flow region under ``sdfg`` in preorder (``cfg_list`` is already that list)."""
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


def is_transfer_loop_nest(node: Any, state: dace.SDFGState) -> bool:
    """Whether ``node`` is a fill or copy no map encloses, with no implementation chosen for it: in a map it is one
    operation of an iteration."""
    return expands_to_map(node, state) and node.implementation in (None, "Auto") and not get_parent_maps(state, node)


def state_fusion_extended_to_fixpoint(sdfg: dace.SDFG) -> int:
    """Apply :class:`StateFusionExtended` inside map bodies until no state pair matches.

    Only map bodies: the caller already fused every other state. Restarts after
    every fusion; refusals outside the fused pair and its neighborhood still hold.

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

        :returns: The number of widenings applied; ``0`` when only repairs edited the
                  graph; ``None`` when the SDFG was left untouched.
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


def refuse_or_leave_scalar(sdfg: dace.SDFG, violations: list[tuple[str, dace.nodes.Map | None]], what: str) -> None:
    """Decide a read-only gate's verdict before any tile pass mutates.

    Violations inside maps leave exactly those maps scalar (marked in place, warned), never another map of the same
    label: lowered loops share one. A violation no map holds cannot be confined, so the kernel is refused.

    :param sdfg: the SDFG the gate inspected.
    :param violations: ``(message, map)`` per violation, those in already-marked maps included.
    :param what: the gate's description of a violation.
    :raises VectorizeUnsupported: when a violation is in no map.
    """
    active = [
        (message, refused)
        for message, refused in violations
        if refused is None or not refused.label.endswith(NO_VECTORIZE_MARKER)
    ]
    if not active:
        return None
    maps = {id(refused): refused for _, refused in active if refused is not None}
    if any(refused is None for _, refused in active):
        raise VectorizeUnsupported(f"{what}: {active[0][0]}")
    marked = {refused.label for refused in maps.values()}
    for refused in maps.values():
        refused.label += NO_VECTORIZE_MARKER
    warnings.warn(
        f"VectorizeMultiDim: leaving map(s) {sorted(marked)} of {sdfg.name!r} un-tiled and tiling the rest: "
        f"{what}: {active[0][0]}"
    )
    return None


class AssertNoNestedSDFGWCR(ppl.Pass):
    """Vectorizer-entry guard: no write-conflict resolution survives inside a body NSDFG.

    The tile emitters would silently drop an inner WCR: its maps are left scalar before any tile pass runs.
    Read-only except for that marking.
    """

    CATEGORY: str = "Vectorization Preparation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> dict[str, Any] | None:
        # The maps around the violating edges stay scalar; only a violation outside every map refuses the kernel.
        return refuse_or_leave_scalar(
            sdfg,
            list(nested_sdfg_wcr_violations(sdfg, allow_boundary_duplicates=True)),
            "unresolved WCR inside the body NSDFG before tiling",
        )


class AssertNoUnsplattableAccesses(ppl.Pass):
    """Vectorizer-entry guard: no tile map holds an access the tile window or a splat cannot express.

    Eleven shapes, each decided on the graph as it enters, before the remainder split and the tile passes mutate it:

    * an array dim indexed JOINTLY by several tile iter-vars (``flat[N*i + j]`` under an ``(i, j)`` tile): its lane
      set is a strided box over one dim, which a per-dim tile window cannot express.
    * a zero-input assign ``_o = <expr>`` whose ``expr`` differs per lane (``_o = i``): a splat would write lane 0's
      value everywhere.
    * a gather or scatter whose index is read through an index that is itself a gather (``B[nl[igk[i]]]``).
    * a reduction whose addend is the same on every lane (``q *= 0.99``): no tile-op fold expresses it.
    * a conditional overwrite of an element all lanes share (``if c[i]: d = a[i]``): the last lane wins.
    * a gather or scatter of whole complex float pairs (``vc[i, i, 0:2]``): a pair tile moves as a window only.
    * a reduction by ``and``, ``or`` or ``^``: only ``+``, ``*``, ``min`` and ``max`` fold.
    * a tasklet that subscripts an array connector other than as the plain gather ``_o = _arr[_idx]``.
    * a conditional that branch lowering left, whose guard reads data that varies per lane.
    * a tasklet no tile-op detector and no composite split recognizes (``_o = erf(_a)``).
    * an index or loop bound taken from a scalar a tasklet computes per lane (``j = int(x[i]) + 1``, ``A[j]``).
    * an index chosen by a condition on per-lane data (``A[IfExpr(j > n - 1, n - 1, j)]``).

    The maps holding one stay scalar. Read-only except for that marking.
    """

    CATEGORY: str = "Vectorization Preparation"

    def __init__(self, widths: Sequence[int]) -> None:
        super().__init__()
        self.widths = tuple(widths)

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> dict[str, Any] | None:
        violations = [
            *jointly_indexed_violations(sdfg, self.widths),
            *nested_gather_violations(sdfg, self.widths),
            *pair_gather_violations(sdfg, self.widths),
            *carried_selection_violations(sdfg, self.widths),
            *lane_id_const_assign_violations(sdfg, self.widths),
            *invariant_reduction_addend_violations(sdfg, self.widths),
            *unfoldable_reduction_violations(sdfg, self.widths),
            *unlowerable_indexed_read_violations(sdfg, self.widths),
            *lane_varying_guard_violations(sdfg, self.widths),
            *unlowerable_tasklet_violations(sdfg, self.widths),
            *computed_symbol_violations(sdfg, self.widths),
        ]
        return refuse_or_leave_scalar(sdfg, violations, "an access the tile cannot express")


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
        violations = [*map_body_wcr_violations(sdfg), *nested_sdfg_wcr_violations(sdfg)]
        return refuse_or_leave_scalar(sdfg, violations, "loose WCR in the region to be tiled")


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
        tile_widths = tile_widths_state(pipeline_results)
        found = no_widened_scalar_tasklets(sdfg, self._widths, tile_widths)
        if found is not None:
            raise VectorizeUnsupported(f"tasklet not lowered to a tile op: {found[1]}", maps=(found[0],))
        found = no_lane_collapsing_nested_sdfgs(sdfg, self._widths, tile_widths)
        if found is not None:
            raise VectorizeUnsupported(f"nested SDFG collapses the tile to one lane: {found[1]}", maps=(found[0],))
        found = lane_varying_interstate_guard(sdfg, self._widths, tile_widths)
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
                isinstance(n, dace.nodes.AccessNode) and n.data == oc and is_read(istate, n) for n in istate.nodes()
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
        """Fuse, then promote masked-write out-connectors to inout before inlining."""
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
    """Mark every host map as no tile candidate: a device tile op cannot run there."""
    for node, state in sdfg.all_nodes_recursive():
        if (
            isinstance(node, dace.nodes.MapEntry)
            and not node.map.label.endswith(NO_VECTORIZE_MARKER)
            and not is_gpu_resident_map(state, node)
        ):
            node.map.label += NO_VECTORIZE_MARKER


def normalize_loop_nests(sdfg: dace.SDFG) -> None:
    """Normalise loop-nest map bodies so a K-dim tile spans K genuine map dims.

    Inlines wrapper NSDFGs so nested maps become adjacent, then ``MapCollapse``s
    them. Memlet propagation is NOT run: the later boundary widening covers the
    full source-array subset, so tightening here would be undone.

    :param sdfg: SDFG to normalise in place.
    """
    inline_loop_nest_wrappers(sdfg)
    sdfg.apply_transformations_repeated(MapCollapse, permissive=False, validate=False)
    resolve_body_nsdfg_symbol_aliases(sdfg)


def rewrites_inout_through_one_access_node(nsdfg: dace.nodes.NestedSDFG) -> bool:
    """Whether an inout connector of ``nsdfg`` is read and written through one inner access node."""
    inout = OrderedSet(nsdfg.in_connectors) & OrderedSet(nsdfg.out_connectors)
    return any(
        node.data in inout and is_written(state, node) and is_read(state, node)
        for state in nsdfg.sdfg.states()
        for node in state.data_nodes()
    )


def inline_loop_nest_wrappers(sdfg: dace.SDFG) -> int:
    """Inline every body NestedSDFG except the RMW chain bodies the tile descent walks.

    Enumerates candidates instead of handing the graph to the matcher, so the
    RMW bodies ``InlineSDFG`` would accept are kept.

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
            # A bare-symbol mapping to a DIFFERENT name is a pure rename.
            if not isinstance(mapped_expr, sympy.Symbol) or str(mapped_expr) == inner_sym:
                continue
            renames[inner_sym] = str(mapped_expr)
        if not renames:
            continue
        # A target an inner map binds would capture the renamed accesses: rename it first.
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
        # Replace in nodes / edges only (``replace_keys=False``): renaming the KEY would collide.
        inner.replace_dict(renames, replace_in_graph=True, replace_keys=False)
        for inner_sym, outer_sym in renames.items():
            if inner_sym in inner.symbols:
                inner.remove_symbol(inner_sym)
            node.symbol_mapping.pop(inner_sym, None)
            # Resolve the dtype against the owning SDFG and the node scope: one name at two
            # dtypes is two symbols.
            if outer_sym not in inner.symbols:
                inner.add_symbol(outer_sym, resolver.resolve_dtype(outer_sym, parent.sdfg, state=parent, node=node))
            node.symbol_mapping[outer_sym] = symbolic.pystr_to_symbolic(outer_sym)
        resolver.invalidate_sdfg(inner)


@properties.make_properties
class VectorizeMultiDim(ppl.Pipeline):
    """Drive the device-parameterized K-dim masked tile-op pipeline.

    The constructor validates the locked knob row and assembles the prep + emit
    passes. Library-node expansion runs after the pipeline finishes; the audit
    fires last. ``target_isa=ISA.CUDA`` implies ``device=GPU``.

    **Input contract: the SDFG must already be canonical.** Run
    :func:`~dace.transformation.passes.canonicalize.pipeline.canonicalize` (or, where it suffices,
    :class:`~dace.transformation.passes.parallelization.parallelize_loops.ParallelizeLoops`) first.
    Both recipes close induction variables and parallelize every loop they
    can, so nothing here re-runs them: a loop left in a map body keeps that body un-tiled.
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
        # K=1 and K>=2 both support every (branch, remainder) combo.

        widths_t = tuple(widths)
        # ``target_isa=ISA.CUDA`` implies the GPU device (mirrors ``self._device`` below);
        # compute now so ``MarkTileDims`` tiles only GPU-resident innermost maps (half2
        # __device__ intrinsics need a GPU kernel).
        is_gpu_device = device == DeviceType.GPU or target_isa is ISA.CUDA
        # Front passes (target-agnostic normalization):
        #   * ConvertLengthOneArraysToScalars -- length-1 arrays -> true Scalars for the Scalar operand kind.
        #   * BypassTrivialAssignTasklets -- every staged copy is a direct AN -> AN edge.
        passes = [
            # A symbol assigned from array data hides a per-lane read; demote it before operand classification.
            DemoteDataReadingInterstateSymbols(),
            ConvertLengthOneArraysToScalars(recursive=True),
            BypassTrivialAssignTasklets(),
            # The tile path must see no inner-NSDFG WCR.
            AssertNoNestedSDFGWCR(),
        ]
        if branch_mode is BranchMode.FP_FACTOR:
            # FP-factor lowering: same-write-set conditionals -> ITE -> ``c*t + (1-c)*e``.
            passes += [
                SameWriteSetIfElseToITECFG(),
                BranchNormalization(),
                LowerITEToFpFactor(),
                LowerInterstateConditionalAssignmentsToTasklets(),
            ]
        else:
            # Merge lowering: same-write-set if/else -> per-target ITE tasklets. Demotion runs first
            # so an arm's own interstate binding is dataflow before the ITE passes run.
            passes += [
                LowerInterstateConditionalAssignmentsToTasklets(),
                SameWriteSetIfElseToITECFG(),
                BranchNormalization(),
            ]
        # Branch lowering left an else-operand read of an output-connector array inside the per-``if`` NSDFG;
        # promote it to inout and inline the NSDFG so its compute tiles with its siblings.
        passes.append(_RunInlineBranchLoweredNSDFGs())
        # Full prep before tiling. InlineSDFGs is not run: it would flatten the body NSDFGs the walker needs.
        passes += [
            # Dtype casts stay as 1-input cast tasklets lowered to ``TileUnop(op='cast')``.
            # Expand a literal-integer power to repeated multiplies: ``**`` has no ISA form.
            PowerOperatorExpansion(),
            SplitTasklets(),
            # Unify mixed-dtype binops with cast tasklets: one dtype per lib node.
            ResolveMixedDtypeBinops(),
            RemoveMathCall(),
            # Clean empty states from branch lowering + body rewrites so the tiling passes see a tidy CFG.
            EmptyStateElimination(),
        ]
        # A map holding an access the tile cannot express stays scalar, decided before it is split.
        passes.append(AssertNoUnsplattableAccesses(widths=widths_t))
        # ``assume_even``: the caller guarantees every tiled map extent is an exact multiple of its
        # width, so no remainder; the ``__tile_main`` marker makes GenerateTileIterationMask skip its mask.
        if assume_even:
            passes.append(SplitMapForTileRemainder(widths=widths_t, assume_even=True, even_widths=even_widths))
        elif remainder_strategy in _BRANCHED_REMAINDER:
            # GPU-only branched remainder: split into interior plus tail, fused into one kernel below.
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
        # Rewrite bare-if masked writes to ``__out = IT(cond, value)`` in tiled bodies only; runs after
        # the remainder split so scalar tails keep the bare-if.
        passes.append(NormalizeMaskedWriteTasklets())
        if fuse_multiply_add:
            # ``a*b + c`` -> ``fma(a, b, c)`` before nesting; fused single-rounding may differ by 1 ULP.
            passes.append(FuseMultiplyAdd())
        # Nest every innermost map body in an NSDFG: the walker is the only emit path.
        passes.append(NestInnermostMapBodyIntoNSDFG(nest_provably_divisible=True, tiled_dims=len(widths_t)))
        # Vectorizer-entry precondition: the just-nested region carries no loose WCR.
        passes.append(AssertNoBodyWCR())
        # Embedded wrapper: expands body-NSDFG boundary memlets. MUST run between Nest and the walker.
        passes.append(RunExpandNestedSDFGInputs())
        # Stage every ``Tasklet -> non-transient -> Tasklet`` bridge through per-subset transient scalars.
        passes.append(StageGlobalArrayThroughScalars())
        # The frontend may hide the iter-var behind a computed-index symbol; propagate it back in.
        passes += [SymbolPropagation(), PropagateIndexSubsets()]
        # A gather or scatter index is read off its assignment: name the array there, before its load is staged.
        passes.append(InlineHeldIndexLoads())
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
        # Walker-primary tiling per the per-dim lattice (CONSTANT -> Scalar, affine kinds -> tile).
        passes += [
            WidenAccesses(widths=widths_t, seed_lane_symbols=not config.tile_programs),
            GenerateTileIterationMask(widths=widths_t),
            InsertTileLoadStore(widths=widths_t, as_tile_iota=config.tile_programs),
            ConvertTaskletsToTileOps(widths=widths_t, as_tile_iota=config.tile_programs),
            # A map the emitters skipped keeps the tiled stride; give the step back where no tile op was emitted.
            RestoreUntiledMapStride(widths=widths_t),
            # A body left scalar folds into the private partial its nesting made: nothing else starts it
            SeedScalarPartials(),
            # Exit gate: an unclassified body tasklet now carries tile-shaped connectors, so refuse it.
            _AssertTileOpsLowered(widths=widths_t),
            PruneUnreadLaneSymbols(),
            PruneUnreadConstantBridges(),
            # Type literal/Symbol ITE arms left in scalar tasklets so codegen never emits a bare literal.
            CastScalarIteLiteralArms(),
        ]
        # Branched (GPU-only) post-transform: fuse the lowered interior + prepared tail into one
        # kernel. Runs LAST so it sees the fully-lowered tile ops.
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
        self._expand_tile_nodes = expand_tile_nodes
        self._validate = validate
        self._validate_all = validate_all
        self._tile_programs = config.tile_programs

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> dict[str, Any] | None:
        """Run the prep + emit pipeline, then expand lib nodes + audit.

        The K-dim tile is taken over the last ``K`` params of one innermost map.

        :param sdfg: SDFG to transform in place.
        :param pipeline_results: Carry-in from any enclosing pipeline.
        :returns: Whatever the inner pipeline returned.
        """
        with equalized(sdfg):
            return self.vectorize(sdfg, pipeline_results)

    def vectorize(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """The body of :meth:`apply_pass`, once the input is equalized."""
        # The tiler widens map bodies, so a copy or fill that is a loop nest of its own becomes one. On the GPU the
        # offload has done that, and a top-level node left over is a device memcpy or memset.
        if self._device == DeviceType.CPU:
            expand_transfer_nodes(sdfg, is_transfer_loop_nest)
        result = self._vectorize_once(sdfg, pipeline_results)
        # An empty emit is not a success: count it here, before tile nodes are expanded away.
        if not any(isinstance(node, EMITTABLE_TILE_NODE_TYPES) for node, _ in sdfg.all_nodes_recursive()):
            warnings.warn(
                f"VectorizeMultiDim: tiled nothing in {sdfg.name!r} -- no map passed the tile-candidate "
                f"gate, so the SDFG is correct but un-vectorized",
                stacklevel=2,
            )
        # Stamp ``target_isa`` + implementation on every tile lib node, even when expansion is
        # deferred: deferred nodes must already carry the chosen ISA to avoid the ``pure`` default.
        self._select_tile_implementations(sdfg)
        self._align_tile_arrays(sdfg)
        # Finalize lifted NON-tile lib nodes even when tile-node expansion is deferred, so a deferred
        # GPU SDFG returns with GPU-placed ``Reduce`` nodes.
        self._finalize_lifted_library_nodes(sdfg)
        if self._expand_tile_nodes:
            sdfg.expand_library_nodes(predicate=_expandable_during_vectorization)
        # Exit sweep: minted nested SDFGs take the property default, which follows the global config.
        disable_openmp_sections(sdfg)
        assert not any(nested.openmp_sections for nested in sdfg.all_sdfgs_recursive())
        # Final validate (``validate`` knob): the SDFG must be valid again here.
        if self._validate:
            sdfg.validate()
        return result

    def _vectorize_once(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> int | None:
        # Structural prep, then the tile pipeline. A ``VectorizeUnsupported`` raised by a gate that cannot run before
        # the tile passes mutate propagates: the SDFG is not rolled back.
        disable_openmp_sections(sdfg)
        # Concrete schedules distinguish sequential from parallel reductions.
        self._assign_default_schedules(sdfg)
        if self._device == DeviceType.GPU:
            mark_host_maps_no_vectorize(sdfg)
        # Fold a non-unit step into the index; the tiler needs unit-step maps.
        NormalizeStridedMaps().apply_pass(sdfg, {})
        # Scalar-localize an array-slot WCR so the widener can fold it.
        PrepareReductionForWidening().apply_pass(sdfg, {})
        NormalizeWCR().apply_pass(sdfg, {})
        # A pure-WCR boundary reduction stays a map-exit WCR; ``pure_wcr_only`` is the opt-in buffer form.
        # CPU folds vectorized, GPU lifts un-vectorized so the ``Reduce`` stays device-selectable.
        reduce_vectorized = self._device != DeviceType.GPU
        # Materialise nested pure-WCR reductions while the WCR is intact, so no in-NSDFG WCR survives.

        # A tile program folds a nested reduction in registers; it cannot hold a range-sized buffer.
        if not self._tile_programs:
            LiftMapReductionToReduce(
                vectorized=reduce_vectorized,
                pure_wcr_only=True,
                nested_only=True,
                wcr_free_output=True,
                # Batched top-level per-slot folds only; scalar top-level lifts stay gated above.
                lift_batched=True,
            ).apply_pass(sdfg, {})
        # Never re-parallelize here; a loop left in a body keeps that body un-tiled.
        # Canonical form keeps an in-body reduction as a WCR edge; the emitters need an explicit read-modify-write.
        sdfg.apply_transformations_repeated(WCRToAugAssign, permissive=False, validate=False)
        # Inline wrapper NSDFGs + collapse adjacent single-param maps so a K-dim tile spans K map dims.
        normalize_loop_nests(sdfg)
        return super().apply_pass(sdfg, pipeline_results)

    #: Passes after which the SDFG is intentionally TRANSIENTLY invalid, so the per-subpass
    #: validate gate must NOT validate right after them. ``NestInnermostMapBodyIntoNSDFG``
    #: is NOT listed: it leaves a VALID SDFG.
    _SKIP_VALIDATE_AFTER: tuple[type[ppl.Pass], ...] = (
        WidenAccesses,
        GenerateTileIterationMask,
        InsertTileLoadStore,
        ConvertTaskletsToTileOps,
    )

    # ``Any``: a subpass result is whatever that pass returns; the base declares ``Optional[Any]``.
    def apply_subpass(self, sdfg: dace.SDFG, p: ppl.Pass, state: dict[str, Any]) -> Any:
        """Run a pipeline subpass, then ``sdfg.validate()`` where the SDFG is valid again.

        Reports the failure right after the pass that produced it. Skips the
        transiently-invalid passes (:data:`_SKIP_VALIDATE_AFTER`).
        """
        r = super().apply_subpass(sdfg, p, state)
        if self._validate_all and not isinstance(p, self._SKIP_VALIDATE_AFTER):
            try:
                sdfg.validate()
            except Exception as ex:  # noqa: BLE001 - a prep pass left the SDFG un-tileable
                # An un-tileable prep-pass result is a capability limit for this kernel: refuse it
                # instead of aborting the sweep.
                raise VectorizeUnsupported(
                    f"preprocessing pass {type(p).__name__!r} left the SDFG in a form that cannot be tiled: {ex}"
                ) from ex
        return r

    @staticmethod
    def _assign_default_schedules(sdfg: dace.SDFG) -> None:
        # Give every map a concrete schedule, replacing ``ScheduleType.Default``.

        # A map minted inside a kernel is a loop of one thread: force Sequential, or the kernel
        # would carry thread-block maps beside the offload-chosen block size, which codegen refuses.
        for node, state in sdfg.all_nodes_recursive():
            if (
                isinstance(node, dace.nodes.MapEntry)
                and node.map.schedule == dace.ScheduleType.Default
                and is_devicelevel_gpu(state.sdfg, state, node)
            ):
                node.map.schedule = dace.ScheduleType.Sequential
        infer_types.set_default_schedule_and_storage_types(sdfg, None)

    def _finalize_lifted_library_nodes(self, sdfg: dace.SDFG) -> None:
        # Select native implementations for any NON-tile library node lifted during prep.

        has_nontile_libnode = any(
            isinstance(node, dace.nodes.LibraryNode) and not isinstance(node, TILE_NODE_TYPES)
            for node, _ in sdfg.all_nodes_recursive()
        )
        if not has_nontile_libnode:
            return
        # Finalize for the TARGET device: a GPU-path reduction must pick the GPU expansion,
        # else it emits host code touching GPU_Global buffers.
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
            scopes_of = state.scope_dict()
            for node in state.nodes():
                # One inside a kernel already runs on the device, as the kernel lowered it (a block fold)
                if not isinstance(node, Reduce) or scopes_of[node] is not None:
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
                # Host headers are host functions, which device code cannot call: use ``pure`` on GPU.
                on_gpu = is_devicelevel_gpu(parent.sdfg, parent, node)
                if on_gpu and self._tile_group is not TileGroup.THREAD:
                    node.group, node.num_warps = self._tile_group, self._num_warps
                    node.lanes_per_thread = self._lanes_per_thread
                    for entry, entry_state in get_parent_maps(parent, node):
                        if entry.map.schedule == dace.ScheduleType.GPU_Device:
                            # The tile maps size the block, not the size the offload chose.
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
    """Alignment for a register tile: byte size rounded DOWN to a power of two, capped at 16.

    Under-promising costs a narrower load; over-promising faults. A symbolic extent
    yields no provable size, so only the element alignment is claimed.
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
    """The ``lane_bounds`` of a block tile ``node``: the iterations each tiled dim has left.

    Skipped for maps the widths do not stride, ones they divide, or ones an iteration
    mask covers (``masked_kernels`` caches that per kernel)."""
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
    """Whether ``kernel`` holds the iteration mask of a masked remainder."""
    params = set(kernel.map.params)
    for node in kernel_state.scope_subgraph(kernel).nodes():
        inner = node.sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.NestedSDFG) else [(node, None)]
        if any(isinstance(n, TileMaskGen) and params & set(n.iter_vars) for n, _ in inner):
            return True
    return False


class VectorizeCPUMultiDim(VectorizeMultiDim):
    """CPU entry point for the K-dim masked tile-op pipeline.

    Pins ``device=DeviceType.CPU``; every other knob is forwarded unchanged.
    """

    def __init__(self, config: VectorizeConfig) -> None:
        super().__init__(dataclasses.replace(config, device=DeviceType.CPU))


class VectorizeGPUMultiDim(VectorizeMultiDim):
    """GPU (CUDA half2 / FP16x2) entry point for the K-dim masked tile-op pipeline.

    Fixes the GPU knob row: ``device=GPU``, ``target_isa=CUDA`` (``__hadd2`` /
    ``__hmul2`` half2 intrinsics, 2 fp16 lanes per instruction; wider even widths
    loop ``i += 2``), K=1 default ``remainder_strategy=BRANCHED_MASKED_TAIL`` (one
    kernel branching on full-tile vs masked tail; ``assume_even=True`` opts out to
    the single strided map).

    The target map must ALREADY be ``GPU_Device``-scheduled (or nested inside one):
    this pass never offloads or schedules. On a host SDFG it finds no GPU-resident
    map and no-ops.
    """

    def __init__(self, config: VectorizeConfig) -> None:
        """Build the GPU orchestrator from a :class:`VectorizeConfig`.

        Pins ``device=GPU`` / ``target_isa=CUDA``; K=1 defaults to
        ``branched_masked_tail`` (``assume_even=False``), otherwise to the even fast
        path. The input SDFG must ALREADY be GPU-offloaded.

        :param config: The vectorizer configuration; ``device`` / ``target_isa`` are
            overridden and ``assume_even`` is derived from the remainder strategy.
        """
        # K=1 default ``branched_masked_tail`` keeps the remainder a tile (no scalar loop);
        # an explicit strategy is honored as given. Branched strategies are K=1-only.
        resolved = config
        if len(config.widths) == 1 and not config.assume_even and config.remainder_strategy is None:
            resolved = dataclasses.replace(config, remainder_strategy=RemainderStrategy.BRANCHED_MASKED_TAIL)
        elif resolved.remainder_strategy is None:
            resolved = dataclasses.replace(resolved, remainder_strategy=RemainderStrategy.MASKED_TAIL)
        # A branched strategy handles the non-divisible extent itself, so it must NOT run
        # under ``assume_even``. Scalar postamble stays even-only: no GPU map without tile ops.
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
            # No complex type in the tile DSL: lower to float pairs before splitting.
            ComplexToRealPairs().apply_pass(sdfg, pipeline_results)
        # A block tile iterates a whole block and a map inside a kernel reuses its threads:
        # either shape keeps one thread's register tiles.
        thread_lowered = self._tile_group is TileGroup.BLOCK and not self._requested.tile_programs
        if thread_lowered and (_has_kernel_reduction(sdfg) or _has_map_inside_kernel(sdfg)):
            thread_tiles = type(self)(dataclasses.replace(self._requested, tile_group=TileGroup.THREAD))
            return thread_tiles.apply_pass(sdfg, pipeline_results)
        if thread_lowered:
            fitting = self.lanes_that_fit(sdfg)
            if any(lanes != self._lanes_per_thread for lanes in fitting):
                return self.vectorize_each_kernel(sdfg, fitting)
        return super().apply_pass(sdfg, pipeline_results)

    def lanes_that_fit(self, sdfg: dace.SDFG) -> list[int | None]:
        """The lanes per thread of each kernel of ``sdfg``, in the order of
        :func:`~dace.transformation.gpu_helpers.gpu_kernels`: the requested ones, halved until the block tiles fit in
        the shared memory of a block; ``None`` when two lanes do not fit.

        The tiles of a kernel are known once it is vectorized, so a copy is, at the requested lanes. Their bytes are
        proportional to the lanes."""
        trial = copy.deepcopy(sdfg)
        # A nested SDFG is tried on its own
        trial.parent, trial.parent_sdfg, trial.parent_nsdfg_node = None, None, None
        trial.reset_cfg_list()
        kernels = gpu_kernels(trial)
        for index, entry in enumerate(kernels):
            # The remainder split makes several maps of one kernel, all new nodes with new maps: only the label, which
            # each extends, says which kernel it was
            entry[2].map.label = f"kernel{index}_{entry[2].map.label}"
        with warnings.catch_warnings():
            # The program itself warns again
            warnings.simplefilter("ignore")
            super().apply_pass(trial, {})
        needed = [0] * len(kernels)
        for owner, state, kernel in gpu_kernels(trial):
            index = int(required(re.match(r"kernel(\d+)_", kernel.map.label)).group(1))
            needed[index] = max(needed[index], block_tile_bytes(state, kernel))
        limit = gpu_max_shared_memory()
        fitting: list[int | None] = []
        for total in needed:
            lanes = self._lanes_per_thread
            while lanes > 2 and total * lanes > limit * self._lanes_per_thread:
                lanes //= 2
            fitting.append(lanes if total * lanes <= limit * self._lanes_per_thread else None)
        return fitting

    def vectorize_each_kernel(self, sdfg: dace.SDFG, fitting: list[int | None]) -> dict[str, int]:
        """Vectorize every kernel of ``sdfg`` alone, with its own lanes per thread (``None``: one-thread tiles of the
        requested width).

        :returns: The lanes of one thread, by kernel label."""
        chosen: dict[str, int] = {}
        for (owner, state, kernel), lanes in zip(gpu_kernels(sdfg), fitting, strict=True):
            label = kernel.map.label
            if not privatize_interior_transients(owner, state, kernel, (dace.StorageType.GPU_Global,)):
                # Nested alone, it would take the temporary for data of the other scope
                kernel.map.label += NO_VECTORIZE_MARKER
                warnings.warn(
                    f"VectorizeGPUMultiDim: leaving kernel {label!r} un-tiled and tiling the rest: the kernels take "
                    f"lanes of their own, and a value may pass between it and another scope through a temporary",
                    stacklevel=2,
                )
                continue
            if lanes is None:
                config = dataclasses.replace(self._requested, tile_group=TileGroup.THREAD)
            else:
                config = dataclasses.replace(self._requested, widths=(*self._requested.widths[:-1], lanes))
            if lanes != self._lanes_per_thread:
                warnings.warn(
                    f"VectorizeGPUMultiDim: the block tiles of kernel {label!r} at {self._lanes_per_thread} lanes per "
                    f"thread exceed the {gpu_max_shared_memory()} bytes of shared memory of a thread-block, so it "
                    + ("takes one-thread tiles" if lanes is None else f"takes {lanes} lanes per thread"),
                    stacklevel=2,
                )
            chosen[f"{state.label}/{label}"] = lanes or self._lanes_per_thread
            nested = vectorize_alone(state, kernel, type(self)(config), f"{label}_vectorized")
            if prune_and_inline.accepts(InlineSDFG(), InlineSDFG.nested_sdfg, state, nested):
                InlineSDFG.apply_to(owner, nested_sdfg=nested, save=False)
        return chosen


def block_tile_bytes(state: dace.SDFGState, kernel: dace.nodes.MapEntry) -> int:
    """The bytes of shared memory the block tiles of ``kernel`` take, which move there first (:func:`share_tiles`),
    with the shared containers the kernel had. One of symbolic size is left out: only the launch knows it."""
    inner = list(kernel_nodes(state, kernel))
    for node, parent in inner:
        if is_block_tile_node(node):
            share_tiles(node, parent)
    shared = OrderedSet(
        (id(parent.sdfg), node.data, parent.sdfg.arrays[node.data].total_size_in_bytes)
        for node, parent in inner
        if isinstance(node, dace.nodes.AccessNode) and is_shared_container(parent.sdfg.arrays[node.data])
    )
    return sum(int(size) for owner, name, size in shared if not symbolic.issymbolic(size))


def vectorize_alone(
    state: dace.SDFGState, kernel: dace.nodes.MapEntry, vectorizer: VectorizeMultiDim, name: str
) -> dace.nodes.NestedSDFG:
    """Run ``vectorizer`` on ``kernel`` alone, in a nested SDFG called ``name``.

    The vectorizer normalizes every map and WCR of the SDFG it runs on, so no other kernel changes.

    :returns: The nested SDFG node, for the caller to inline."""
    scope = state.scope_subgraph(kernel)
    nested = helpers.nest_state_subgraph(state.sdfg, state, scope, name=name)
    vectorizer.apply_pass(nested.sdfg, {})
    order_unread_inputs(state, nested)
    return nested


def order_unread_inputs(state: dace.SDFGState, nested: dace.nodes.NestedSDFG) -> None:
    """Turn each input of ``nested`` its body no longer reads into an ordering edge. A masked store the vectorizer
    made of a self-blend (``b = c ? v : b``) drops the read of ``b`` but still keeps the lanes it leaves at the value
    the outer writers stored, so the body stays ordered after them."""
    read = nested.sdfg.read_and_write_sets()[0]
    for conn in [conn for conn in nested.in_connectors if conn not in read]:
        edge = next(state.in_edges_by_connector(nested, conn))
        if not isinstance(edge.src, dace.nodes.AccessNode):
            raise NotImplementedError(
                f"The vectorized kernel {nested.label} no longer reads {conn}, which reaches it "
                f"through {edge.src} and not an access node: ordering it after the writers of {conn} is unsupported."
            )
        state.remove_edge(edge)
        nested.remove_in_connector(conn)
        state.add_nedge(edge.src, nested, dace.Memlet())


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

    def __init__(self, config: VectorizeConfig, state: dace.SDFGState, entry: dace.nodes.MapEntry) -> None:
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

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> dace.nodes.NestedSDFG:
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
