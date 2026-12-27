# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The CPU specialization stage: the one place a canonical parallel scope is made sequential.

Canonicalization and specialization are two stages, in that order, and this module is the second
one. The first produces the canonical parallel form: wherever the choice between
parallel and sequential is open, canonicalization takes parallel, because that form is the one a
GPU, a vectorizer and a CPU can all still specialize from. Only here, with the target known and the
map shapes final, is parallelism given back -- for a scope whose work cannot pay for a
``#pragma omp parallel``, or one that would fork a team per outer iteration.

The placement rule every pass below implements a part of, from the loop classes, symbolic trip counts, nesting and
the declared ``SMALL`` facts alone:

1. One fork per top-level nest. The region goes on the outermost proven-parallel loop whose trips, times those of
   the adjacent proven-parallel loops collapsed with it, reach ``ITERATIONS_PER_THREAD`` per core; a ``SMALL`` or
   few-trip outer loop collapses with, or hands the team to, the loop inside it (``DecideCpuParallelAxes``).
2. Nothing inside a parallel loop opens a region of its own: a reduction, scan or other library node there takes
   its sequential expansion (:func:`~dace.transformation.passes.canonicalize.libnode_parallelism.libnode_is_sequential`), and an
   expansion's own loops around its call share out once instead of forking per iteration (``ExpandReduceOpenMP``).
   On GPU the same node inside a kernel takes its block-collective lowering
   (:func:`~dace.libraries.standard.block_reduce.in_kernel_block_implementation`). A parallel loop under a
   sequential carry is hoisted: one region outside the carry, tiles of the parallel axis inside it
   (``StripMineInterchange``, ``HoistParallelRegion`` in ``finalize``).
3. The innermost unit-stride loop stays sequential for SIMD unless it is the only parallel loop: it never joins a
   collapse, and an innermost axis that must be cut is strip-mined in tiles of at least ``MIN_TILE``.
4. Thresholds live in one place: :mod:`~dace.transformation.passes.cpu_specialization.machine` (fork/join work per
   region, scaled to the host's cores).

A ``SMALL`` declaration is a fact the rule trusts: a form rendered with ``nblks`` small shares out the
other axes, and running it on data where ``nblks`` is large leaves threads idle by design.

The stage runs at the very end, AFTER cleanup and parallelization, for a reason the passes below
depend on: the verdict is read off the FINAL map shapes, and fusion and collapse change the work
per region by orders of magnitude. A schedule set earlier also blocks the map fusion stages, which
only fuse maps of equal schedule.

Order within the stage, and why:

0. :class:`~dace.transformation.passes.decide_index_widths.DecideIndexWidths` reads an
   ``int64`` index array a loop sweeps through an ``int32`` copy where a premise proves that every entry fits, on the
   canonical form, before any map or loop shape changes.
1. The fork/join thresholds are read from the config as they stand: the schema defaults unless pinned.
   Then map-invariant guards are hoisted
   (:func:`~dace.transformation.passes.canonicalize.guards.hoist_invariant_guards`),
   :class:`~dace.transformation.passes.cpu_specialization.fuse_iteration_chains.FuseIterationChains` joins the
   same-range maps the hoisted guards leave apart into one map (one region, intermediates per iteration), and
   :class:`~dace.transformation.passes.cpu_specialization.split_invariant_map_nests.SplitInvariantMapNests` splits
   off an outer map with enough trips to feed the team alone.
2. :class:`~dace.transformation.passes.cpu_specialization.chunk_anti_dependence.ChunkAntiDependence`
   -- trades the device-neutral anti-dependence snapshot for per-chunk seam buffers;
   sequential-within-chunk is a CPU scheduling decision (the matcher refuses GPU maps). Before the
   cost models so they read the chunked shape: the prologue and the seam-iteration map it emits are
   a 1-iteration and an ``nchunks``-iteration region, and sequentializing those is exactly the
   verdict the fork/join model exists to give.
3. :class:`~dace.transformation.passes.cpu_specialization.recompute_oversized_intermediates.RecomputeIntermediates`
   -- recomputes a producer map inside every consumer map and drops the intermediate, wherever legal.
   :class:`~dace.transformation.passes.cpu_specialization.recompute_index_tables.RecomputeIndexTables` -- then
   recomputes an integer index table (``idx + arange(n)``) at each element read, so a gather through it is affine.
   :class:`~dace.transformation.passes.cpu_specialization.fuse_scan_chains.FuseScanChains` -- then fuses an
   elementwise producer map into the top-level ``Scan`` it feeds: one tiled scan tasklet that evaluates the
   producer in both passes, so the buffer between them disappears.
4. :class:`~dace.transformation.passes.cpu_specialization.pad_transient_rows.PadTransientRows` -- pads each row of a
   transient one parallel iteration reads row by row (``sx[k, i]`` for every ``k``) by a cache line, so a
   power-of-two row length does not put all of them into one cache set.
5. :class:`~dace.transformation.passes.cpu_specialization.expand_loop_nest_einsums.ExpandLoopNestEinsums` -- expands
   a contraction no library serves into its map, so the decision below reads it like any other fold.
   :class:`~dace.transformation.passes.cpu_specialization.split_seeded_folds.SplitSeededFolds` -- splits a fold off
   the fill it was fused with, when it would walk its reduced axes across the array layout.
   :class:`~dace.transformation.passes.cpu_specialization.split_wrapping_maps.SplitWrappingMaps` -- splits the few
   iterations whose index wraps around (``a[(i + 1) % N]``) off a map, so the others need no division.
   :class:`~dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes.DecideCpuParallelAxes`
   -- the one decision on parallel axes, top-down, while the schedules are still unset: a one- or few-trip map
   hands the team to its body maps, a reducing map shares out the axes its outputs are indexed by and walks the
   reduced ones inside, small maps and data segments under a long loop run sequentially, and a map's leading
   ``SMALL`` axes are shared out with the first larger one. Schedule inference then resolves what it left unset.
   A copy or fill it sequentializes picks its single ``memcpy`` / ``memset`` itself, at implementation selection.
   :class:`~dace.transformation.passes.cpu_specialization.hoist_prefix_guards.HoistPrefixGuards` then tiles the last
   axis of a collapsed map whose body does nothing unless a test of the leading axes holds, and asks it once per tile.
6. :class:`~dace.transformation.passes.cpu_specialization.fold_symbol_clamps.FoldSymbolClamps` gives a clamped scatter
   index one definition, then :func:`~dace.transformation.passes.gpu_specialization.scatter_reduce_passes.privatize_cpu_scatters`
   -- after the schedules are final: every array fold of a parallel map goes into a copy per thread (a
   ``ScatterReduce``), of the whole array while the copies stay small, else of only the rows each thread writes.
7. :class:`~dace.transformation.passes.specialize_small_gemms.SpecializeSmallGemms` -- a small GEMM a map or
   loop repeats runs as the row-wise loop nest in the iteration's thread, not as a BLAS call per iteration.
8. :class:`~dace.transformation.passes.cpu_specialization.choose_omp_schedule.ChooseOmpSchedule` -- once the parallel
   maps are final: one whose iterations do data-dependent work (a loop over a CSR row) is scheduled ``guided``.
"""

from dace import SDFG, dtypes
from dace.sdfg import infer_types
from dace.transformation.passes.canonicalize.expand_fill_copy import expand_transfer_nodes
from dace.transformation.passes.canonicalize.guards import hoist_invariant_guards
from dace.transformation.passes.canonicalize.privatize_reduction_accumulator import privatize_slot_reductions
from dace.transformation.passes.cpu_specialization.choose_omp_schedule import ChooseOmpSchedule
from dace.transformation.passes.cpu_specialization.chunk_anti_dependence import ChunkAntiDependence
from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import DecideCpuParallelAxes
from dace.transformation.passes.cpu_specialization.expand_loop_nest_einsums import ExpandLoopNestEinsums
from dace.transformation.passes.cpu_specialization.fold_symbol_clamps import FoldSymbolClamps
from dace.transformation.passes.cpu_specialization.fuse_iteration_chains import FuseIterationChains
from dace.transformation.passes.cpu_specialization.fuse_scan_chains import FuseScanChains
from dace.transformation.passes.cpu_specialization.hoist_prefix_guards import HoistPrefixGuards
from dace.transformation.passes.cpu_specialization.pad_transient_rows import PadTransientRows
from dace.transformation.passes.cpu_specialization.recompute_index_tables import RecomputeIndexTables
from dace.transformation.passes.cpu_specialization.recompute_oversized_intermediates import (
    RecomputeIntermediates,
)
from dace.transformation.passes.cpu_specialization.split_invariant_map_nests import SplitInvariantMapNests
from dace.transformation.passes.cpu_specialization.split_seeded_folds import SplitSeededFolds
from dace.transformation.passes.cpu_specialization.split_segment_scatters import SplitSegmentScatters
from dace.transformation.passes.cpu_specialization.split_wrapping_maps import SplitWrappingMaps
from dace.transformation.passes.cpu_specialization.unroll_straight_line_maps import UnrollStraightLineMaps
from dace.transformation.passes.decide_index_widths import DecideIndexWidths
from dace.transformation.passes.finalize.beta_fold import BetaFold
from dace.transformation.passes.gpu_specialization.scatter_reduce_passes import privatize_cpu_scatters
from dace.transformation.passes.specialize_small_gemms import SpecializeSmallGemms
from dace.transformation.passes.vectorization.split_constant_indexed_buffers import SplitConstantIndexedBuffers


def cpu_specialize(sdfg: SDFG) -> SDFG:
    """Specialize a canonicalized ``sdfg`` for the CPU, in place.

    Run this AFTER :func:`~dace.transformation.passes.canonicalize.pipeline.canonicalize`, which
    leaves every open parallel/sequential choice on parallel. Idempotent: a second call re-confirms
    the same verdicts.

    :param sdfg: A canonicalized SDFG.
    :returns: The same ``sdfg`` instance, specialized.
    """
    # On the CPU a copy or fill is a map: the passes below chunk it, and share it out inside a team
    expand_transfer_nodes(sdfg)
    # An int64 index array a loop sweeps is read through an int32 copy where a premise proves that it fits, first, on
    # the canonical form
    DecideIndexWidths().apply_pass(sdfg, {})
    hoist_invariant_guards(sdfg, require_full_hoist=False)
    # Guarded per-element work between same-range maps joins them: its intermediates stay in the iteration
    FuseIterationChains().apply_pass(sdfg, {})
    # The canonical form keeps map nests whole; here an outer map with enough trips feeds the team alone.
    SplitInvariantMapNests().apply_pass(sdfg, {})
    ChunkAntiDependence().apply_pass(sdfg, {})
    RecomputeIntermediates().apply_pass(sdfg, {})
    RecomputeIndexTables().apply_pass(sdfg, {})
    FuseScanChains().apply_pass(sdfg, {})
    # Layout, before anything sizes the workspace: rows one iteration reads together do not share cache sets.
    PadTransientRows().apply_pass(sdfg, {})
    # Canonicalization leaves schedules unset (``Default``), which is not a decision but the absence
    # of one. The CPU maps' schedules are decided first, before inference would pin every nested map
    # ``Sequential``; inference then resolves the rest (library nodes, storage), so this stage's
    # output states its verdicts outright instead of leaving half of them implicit in a codegen rule.
    # A scatter whose rows segments of its iteration space own splits into them: the segments share out, no atomics
    SplitSegmentScatters().apply_pass(sdfg, {})
    # A contraction without a library form becomes the maps it is, with its scalings folded in first
    BetaFold().apply_pass(sdfg, {})
    ExpandLoopNestEinsums().apply_pass(sdfg, {})
    # A fold across the array layout leaves the fill it was fused with, so its contiguous axis can go innermost
    SplitSeededFolds().apply_pass(sdfg, {})
    # Where an index wraps in a few iterations only, those leave the map: the rest is a vector loop without a division
    SplitWrappingMaps().apply_pass(sdfg, {})
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    # A guard of the leading collapsed axes is asked once per tile of the last one
    HoistPrefixGuards().apply_pass(sdfg, {})
    infer_types.set_default_schedule_and_storage_types(sdfg, None)
    # Small loops of an iteration's own values unrolled, their buffers scalars: the enclosing loop vectorizes
    if UnrollStraightLineMaps().apply_pass(sdfg, {}) is not None:
        SplitConstantIndexedBuffers(scopes=True).apply_pass(sdfg, {})
    # A clamped scatter index (a histogram's last bin) has one definition
    FoldSymbolClamps().apply_pass(sdfg, {})
    # The array folds fold into a copy per thread: a ScatterReduce, expanded at once
    privatize_cpu_scatters(sdfg)
    # A reduction into one element accumulates in a scalar the OpenMP clause reduces, not by one atomic per iteration
    privatize_slot_reductions(sdfg)
    SpecializeSmallGemms(dtypes.DeviceType.CPU).apply_pass(sdfg, {})
    ChooseOmpSchedule().apply_pass(sdfg, {})
    return sdfg
