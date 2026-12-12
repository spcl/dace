<!-- Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved. -->
# Canonical pipeline performance gaps

This file tracks where the canonical pipeline (`canonicalize`, then `offload_to_gpu` on GPU, then
`finalize_for_target`) is slower than the best baseline, what causes each gap, and whether canonicalization closes
it or leaves it to an optimizing agent. Canonicalization does general work only: parallelization, fusion and
transient removal driven by structural facts. Time tiling, tile sizes, schedules and other tuning are the agent's
job, so the gaps they would close stay open by design and are listed for the evaluation.

Status values: **fixed** (commit named), **proposed** (design change, not implemented), **by design** (canon leaves
it to the agent), **hypothesis** (from static reading, not yet confirmed against the generated code).

## Data

Measured on MI300A, fuzzed preset, float64, 2026-11-17/18. Baselines are the best of `cc`, `cc_autopar`, `numba`
and `pluto` on CPU, and of `triton` and `ppcg_hip` on GPU (`baselines-rev-1117a2-5af033a76`). Canon runs:
`c1118s` (scicomp40 CPU), `vs1118l2` (llr40 CPU), `g1117s` (scicomp40 GPU), all at fix-1117 before the fixes below.

| suite | kernels | geomean canon / best |
|---|---|---|
| scicomp40 CPU | 37 | 0.59 |
| llr40 CPU | 40 | 0.34 |
| scicomp40 GPU | 35 | 1.34 |

## GPU

| kernel | canon / best | canon ms | best ms | status |
|---|---|---|---|---|
| gem | 64.0x | 165.5 | 2.58 triton | fixed, 1f9298431, untested (no GPU run; mapreduce_test passed once on the login node) |
| cloudsc | 45.7x | 73.9 | 1.62 triton | not yet analysed |
| cp2k_grid_integrate | 38.5x | 2203.4 | 57.2 triton | by design, hint 7fd2f6650 + 09f005b08, untested |
| qe_vloc_psi_k_acc | 20.2x | 21.2 | 1.05 triton | by design (not taken) |
| fv3_dycore | 10.9x | 256.0 | 23.6 triton | copies fixed, 6587cb40c, untested |
| lulesh | 9.4x | 40.8 | 4.36 triton | fixed, ce0afd4a4, not yet re-measured |
| cp2k_density_matrix_trs4 | 8.6x | 24.3 | 2.82 triton | by design (owned by the scan work) |
| lavamd | 4.9x | 198.2 | 40.4 triton | extent bound implemented, untested |
| minife | 2.6x | 645.9 | 251.5 triton | not yet analysed |

- **gem.** `MapReduceFusion` kept the reduction's identity write inside the block map because a write of the same
  output outside the map (the leftover points after the blocks) looked like a conflict, although it provably
  misses every tile. The blocked loop then ran as `npoints/1024` thread blocks with every lane adding atomically
  into one `phi` element. The fix skips a write outside the map whose subset does not intersect the tiles; the
  main kernel becomes one grid over every point with one block reduction and one atomic per block.
- **lulesh.** `TileKernelsCoalesced` read the selected `gpu_block_size`, which is in CUDA order (reversed map
  parameters), as if it were in map order. On the `numElem x 4 x 8` hourglass kernel the outer axis took the single
  thread of `z` and the tiled block shrank to 32 threads. Same commit: the coalesced axis of a domain-matched block
  now starts at half a warp of the backend (`gpu_warp_size() // 2`) instead of a configured 64.
- **cp2k_grid_integrate.** One thread per task (about 2.6M tasks) is right, but each thread holds about 72 KB of
  private scratch: the tensordot chain fills 1125 + 2025 + 3645 elements and the final gather into `hab` reads about
  100 of them. The full contraction is the canonical form of the numpy source. Narrowing it to the elements read is
  left to the agent; `AnnotateLoopKinds` now records a `specialization_hint` on a contraction whose transient output
  is read by fewer elements than it holds (both counts named, 7fd2f6650). The triton baseline also puts lanes over the 5^3 cube points, a width choice left to the agent.
- **qe_vloc_psi_k_acc.** The whole band map runs on the host: a task loop that encloses an FFT the kernel cannot
  call is pinned to the host with its subtree (`offload_to_accelerator.py`), so each band runs CPU FFTW on stack
  grids and the inputs are copied to the host and back. Proposal: a `BatchMapFFTs` pass in `offload_to_gpu`, beside
  `BatchMapProducts`, that splits the band map around its FFTs and emits one batched hipFFT over stacked grids.
  Expected 21 ms to 1-2 ms. Blocked on `MapFission` handling the scatter guard inside the band body. Not taken (user, 2026-11-18: too deep), so it stays a
  gap for the evaluation: an agent would stage all bands' grids at once and call the batched
  vendor FFT pair, as the triton baseline does with `cupy.fft`.
- **fv3_dycore.** Each time step issues about 204 device-to-device copies of `nk` elements, from `copy_corners_x/y`,
  which spell out 36 single-column copies per call; the frontend chains them as access nodes of `q` joined by copy
  edges. Fixed (6587cb40c): `FuseCopyChains`, run in `offload_to_gpu` before the device move, makes a chain whose
  copies move the same extents, no destination meeting another copy's source or destination, one map with a tasklet
  per copy: about 6 kernels per step instead of about 204 copies. The remaining 33 launches per step are a launch-only loop (a
  megakernel candidate).
- **cp2k_density_matrix_trs4.** Per iteration: 20 launches, 10 stream syncs and two whole-array copies to the host,
  which then runs the `cumsum(...)[-1]` reductions serially. The source keeps the left-to-right summation order on
  purpose (a reassociated `np.sum` fails validation, per the kernel's docstring), so canon keeps the scan, and
  its last element is computed by a serial host loop over `3 * bs^2 * nbr` elements (`canon_gpu.cpu.cpp:613`). Between the GEMMs, small elementwise kernels (`_convert_to_int64_`, `_Add_` on the
  3-element `c_pos` tables, `where`) are not fused. The host branches on convergence every iteration, so this is not
  a launch-only loop. What an agent would do: run the ordered reduction on the device in one pass (one thread per
  array, or a decoupled look-back scan), keep the iteration loop on the host, and fuse the elementwise chain.
- **lavamd.** One thread per box with the particle-pair loop serial in the thread and global atomics into `fv`.
  The index tables `pointers` and `neighbor_offsets` have data-dependent sizes, so a fold kernel, a copy to the host
  and a sync run before the main kernel can be allocated. The lift and the fold are `MoveArrayOutOfKernel`
  (`extent_bounds` / `compute_bound`, `move_array_out_of_kernel.py:480-560`): a per-thread array whose extent names a
  symbol read from data gets one global slot per thread, sized by a fold of that symbol's maximum.
  Implemented (untested; `BoundDataDependentExtents.access_bounds`, GPU offload only): bound the extent from the in-bounds rule that `BoundDataDependentExtents`
  already uses. `count = neighbor_counts[l]` ends the subset `neighbor_list[l, 0:count]`, and an out-of-bounds access
  is undefined, so `count <= max_neighbors`. Today `capacity()` accepts only a literal bound (up to
  `THREAD_CAPACITY`), and `max_neighbors` is a symbol of the signature. The change: let the bound be an expression in
  symbols that are defined before the launch, so `pointers` takes `total_size = 1 + max_neighbors` and
  `neighbor_offsets` takes `(1 + max_neighbors) * particles_per_box`. Shapes and subsets stay exact. Then
  `MoveArrayOutOfKernel` sizes the per-thread slot from `total_size` (`size_known_at_launch` already accepts such a
  size), so `extent_bounds` folds nothing: no fold kernel, no copy to the host, no sync. The capacity equals the fold's
  result whenever one box has a full neighbour list. Why this fits canonicalization: it is a structural fact (the
  rule on undefined out-of-bounds access), it removes transients and a host round trip, and it needs no cost model.
  Rejected alternative: recomputing `neighbor_offsets` at each read (`box_offsets[pointers[c]] + w` forwarded into
  `bj`). That removes the table, but it trades one load for a select and two gathers per particle pair. That is a
  recompute-or-store choice, so it is left to the agent. Separate, unconfirmed: which `BlockTileKernels` check keeps
  the particle-pair loop serial in one thread. The diagnosis job (751988) was cancelled.

### State scan: chunk count and bounded history (kmp), fixed

Found 2026-11-29 on the A/A renders (dace extended 5b74516f7): `StateScan.chunks` defaulted to 256, a count no
device fact set, and a FINITE scan simulated every chunk from all `count` start states, `(count + 1) * N` steps. kmp's
CPU form verified at 1.28x (preset S) with M times the sequential work, and the lean HIP form ran the whole text on
256 GPU threads. Both fixes are in since efd2d2b975 (2026-11-29); the second takes a different route from the halo
planned here.

- **(a) Device chunk count.** `ChooseStateScanChunks` sets `chunks` at specialization, as a symbolic `Min`:
  physical cores x `ITERATIONS_PER_THREAD` on the CPU, resident GPU threads on the GPU, capped by one chunk per
  256 iterations and by the fallback table size, and never below 2. The expansion only needs `chunks` to be a
  constant during the scan; it may be a symbol, so the form adapts to the machine it runs on.
- **(b) Bounded history, by speculation instead of a halo.** The CPU and GPU-device expansions of a FINITE scan
  run every chunk once from a guess (`_init` for the first, `base` for the others) and record its states. Then
  fix-up rounds run in parallel: chunk `c` reruns from the end state of chunk `c - 1` and stops at the first state
  that equals the one it recorded. If the state after a symbol depends only on the last `W` symbols (`W = M` for a
  KMP automaton), the two runs meet within `W` iterations. One round then moves no end state, and the scan costs
  `N + chunks * W` steps. A history longer than a chunk (a chunk shorter than the pattern) takes further rounds. A
  run that never forgets its start (a counter modulo `count`) still moves states after `count + 1` rounds, and the
  table form runs instead. The result is exact in every case.
- **Why no halo.** The halo planned as (b) starts chunk `c` at the guess `W` symbols before its own start. That
  costs the same `chunks * W` steps that the fix-up round spends. Without a proof of bounded history it also needs
  the same verifying round, so it saves no phase. A static proof is out of reach for the general step: kmp's state
  goes through the data-dependent `fail` array, and a DFA's goes through its transition table. The speculation
  checks bounded history at run time instead, without `W` or a proof. A halo would pay off only where a
  bounded-history proof lets the scan skip the verifying round, and no lifted kernel has one today.
- **Covered.** `tests/codegen/cpf/test_state_scan_chunk_counts.py` checks kmp at the machine's symbolic count, at
  a symbol bound at run time, and at constants 2, 7 and 4096, with chunks both shorter and longer than the pattern.
  It also checks a one-symbol history and a counter that falls back on the tables. A literal count of 1 expands
  to the plain sequential scan, without guess, fix-up or tables; it used to render an empty fix-up map under an
  OpenMP pragma that did not compile (`not enough nested loops`).

## CPU

No CPU code was generated for these kernels (the codegen job was cancelled), so every entry below comes from the
numpy sources, the pass code and the GPU code of the same canonical form (gem, trs4, cp2k_grid_integrate). Nothing
here is confirmed against generated CPU code or re-measured.

| kernel | canon / best | canon ms | best ms | status |
|---|---|---|---|---|
| cp2k_density_matrix_trs4 | 4.17x | 17.2 | 4.12 numba | by design |
| cp2k_grid_integrate | 1.98x | 322.4 | 162.9 numba | by design (see GPU) |
| jacobi_2d | 1.84x | 755.0 | 411.2 pluto | by design |
| warpx_field_gather | 1.84x | 229.7 | 125.1 numba | hypothesis, fusion; needs the CPU code |
| gem | 1.31x | 223.0 | 169.8 numba | fixed in `MarkSIMDMaps`, untested |
| ls3df_kleinman_bylander_nonlocal | 1.26x | 1107.0 | 875.5 cc_autopar | open; same OpenBLAS as the baseline |
| tsvc_2_s115 | 1.77x | 45.7 | 25.8 pluto | by design |
| tsvc_2_vag | 1.45x | 29.0 | 20.1 numba | no canon gap (one gather); needs the CPU code |
| wf_triangular | 1.40x | 55.0 | 39.2 pluto | by design |
| tsvc_2_s275 | 1.29x | 42.5 | 32.9 numba | accepted |
| tsvc_2_s233 | 1.23x | 26.2 | 21.3 pluto | by design |

- **Two OpenMP runtimes (measurement environment).** 11 of the 40 CPU runs map two `libgomp` copies in the grading
  process: the spack gcc-16 one, pulled in through OpenBLAS's RPATH, and `/usr/lib64/libgomp`. Affected:
  cp2k_grid_integrate, cp2k_density_matrix_trs4, ls3df_rayleigh_ritz_rotation, ls3df_scf, qe_cegterg, minife, nbody,
  qe_vexx_k, lulesh, seissol_tensor_contraction, quatrex_rgf. Two thread pools then compete for the cores; the CPU
  numbers of these kernels are suspect until a run with one runtime confirms them.
- **gem (fixed, untested).** The kernel is a points x atoms sum of `charge * exp(-kappa r) / (diel r)`; numba runs it
  as one scalar loop per point. Canon shares out blocks x points and walks atoms in an inner sequential map, and the
  3-element `d * d` sum is a map of its own inside it. `MarkSIMDMaps` marked only a map whose body holds no map, so
  the 3-trip map took the `simd` clause and the atom loop none; with reassociation off gcc then cannot vectorize the
  sum over atoms, and `exp` stays a scalar libm call (`-fno-math-errno` and the libmvec declarations are already in
  the flags). Fix: a nested map over a small literal domain (below `SMALL_CONSTANT_EXTENT`) whose every write lands in
  a scope-local transient is straight-line code of its parent (`is_straight_line_map`): it takes no clause of its
  own and the enclosing map takes it, so the atom loop gets `simd reduction(+:...)` and `exp` its vector form. A
  small map at the top level keeps its own clause. Test: `tests/codegen/simd_pragma_test.py`
  (`test_a_small_literal_inner_map_into_a_local_vectorizes_the_enclosing_loop`). Expected: from 223 ms to below
  numba's 170 ms. Not compiled or timed yet.
- **ls3df_kleinman_bylander_nonlocal (open).** `hpsi[:] = beta @ (dij @ (beta.T @ psi))`: three GEMMs, about
  5e11 flops at the fuzzed sizes, so every column is bound by its BLAS calls. Baseline medians on the same shapes
  (`fuzzed_shape` is seeded, identical across columns): numba 1118 ms, cc 1508 ms, cc_autopar 876 ms; canon 1107 ms,
  level with numba. cc and cc_autopar emit the same `cblas_dgemm` calls against the same spack OpenBLAS
  (`translators/numpyto_c/emit.py:1520`), so their 1.7x spread is threading or placement, not code. The transpose
  is already a BLAS flag (`transpose_into_blas_flag.py`, written for this kernel), so canon materializes no
  `beta.T`. What is left on the canon side: whether `hpsi` is the last GEMM's output or a temporary copied into it
  (2.7 GB at XL), and BLAS threading inside the dace process (OpenMP OpenBLAS under the generated code's own team).
  Needs the generated code and a per-call timing; recorded until a run is possible.
- **warpx_field_gather (diagnosed statically).** The per-order arms of `compute_shape_factor_into` fuse within each
  arm. Across arms, the 12 shape-factor planes `(o+1, n)` and the 12 index vectors `(n,)` stay materialized: each arm
  writes only the rows of its order, and fusing the gather into the arms would duplicate it five times, the cost trade
  canon does not make. The tap planes `ix/iy/iz`, `weight` and `gathered` fuse among themselves. The per-particle
  producers that feed the tap maps stay unfused, because `FuseMapsAtSharedAxes` splits a consumer only at its
  outermost axes and the particle axis is innermost (proposed, pending a ruling: `doc/design/fusion_audit.md`). On
  CPU, `RecomputeIntermediates` can still recompute them. Fixed, untested: when two producer axes share a range, the
  shared axis now follows the index the intermediate is read by. Needs a CPU codegen run.
- **tsvc_2_vag (hypothesis withdrawn).** The kernel is one gather, `a[i] = b[ip[i]]`, so there is nothing to fuse.
  The 1.45x is the cost of the gather loop itself: threading and fork/join, or a vector gather against numba's
  scalar loop. That is specialization and the measurement environment, not canonicalization. Needs the CPU code.
- **Megakernel for jfnk_bratu and bdf_newton_krylov (not taken).** Both iterate GMRES and Newton loops that exit on
  device data (`if rel < tol ... break`, `if fnow <= newton_rtol * f0: break`). Between their kernels sit host scalar
  Givens and Hessenberg updates. The approved megakernel rule takes only a sequential loop whose body is GPU kernels
  plus control flow on symbols alone, so neither loop qualifies. Taking them would need a grid-wide reduction, a
  broadcast exit flag and device-side scalar work: the "later" case of that rule, and specialization rather than
  canonicalization. Recorded as an evaluation gap: an agent would fuse each Arnoldi step into one kernel and keep
  the exit test on the host.
- **tsvc_2_s275 (accepted).** If-conversion turns every skipped column into an unconditional read, select and write,
  about twice the traffic on half the columns, in exchange for a vectorized loop. Accepted as the default.

Entries for the evaluation (canon leaves these gaps to the agent by design):

- **cp2k_density_matrix_trs4: 4.17x, 17.2 ms against numba's 4.12 ms.** Root cause: every block multiply is 8 to 10
  maps (GPU form: prod init, `row_of`/`row_cols`, the product with `c_pos`, the `sink` fill, the prefix memset, the
  scatter add, the prefix, the filter). Index setup on the loop-invariant `col_idx` is fused into the compute maps
  and redone every multiply, and `sink` is copied in and out each time. That is about 10 to 20 regions or barriers
  per TRS4 step against numba's 5. Why canon leaves it: loop-invariant code motion hoists whole states and top-level
  tasklets only (`loop_invariant_code_motion.py:239-321`, `:143-176`). Hoisting an invariant map out of a fused state
  would unfuse it, and the source rebuilds the pattern inside its multiply. An agent would compute the CSR
  pattern (`c_pos`, `valid`) once outside the TRS4 loop, write the product into `c_blocks` without `sink`, and fuse
  the block product, scatter and filter into one per-row loop, as numba does.
- **jacobi_2d: 1.84x, 755 ms against Pluto's 411 ms.** Root cause: one team around the time loop
  (`HoistParallelRegion`) with two `omp for` sweeps and their barriers per step; each sweep streams `A` and `B`
  once. `StripMineInterchange` refuses because the stencil reads distance 1 in both axes. Why canon leaves it: canon
  never tiles across time steps. An agent would time-tile (diamond or skewed tiles) as Pluto does, which needs a tile
  size.
- **tsvc_2_s115: 1.77x, 45.7 ms against Pluto's 25.8 ms.** Root cause: a triangular solve; the `i` sweep is
  parallel under the carried `j` loop, so the hoisted team pays one barrier per `j` trip: about 22.8k barriers at
  about 2 us is the measured 45.7 ms. `StripMineInterchange` refuses because `a[j]` is read by every tile and written
  by one. Why canon leaves it: removing the barriers needs a blocked solve, with a block size, or a doacross. An agent
  would block `j`: solve the diagonal block, then update the rest of `a` with one parallel matrix-vector product per
  block.
- **wf_triangular: 1.40x, 55.0 ms against Pluto's 39.2 ms.** Root cause: the wavefront skew already tiles the nest
  64 x 64 (`parallelization/wavefront/skew.py:73`), with a sequential tile diagonal and about 2N/64 barriers. The
  rest is the tile interior, a row recurrence that does not vectorize, and the tile size. Why canon leaves it: tile
  size and interior schedule are tuning. An agent would tune the tile and vectorize the interior across the tile's
  anti-diagonal.
- **tsvc_2_s233: 1.23x, 26.2 ms against Pluto's 21.3 ms.** Expected root cause (from the passes): the two `j` recurrences of each
  `i` become two nests: the `aa` column recurrence, strip-mined into `i` tiles, and the `bb` row recurrence, parallel over `j` with
  `i` inside. Each is one sweep with its own barrier, so the residual is cache reuse between the two sweeps over `cc`.
  Why canon leaves it: fusing the two nests back needs the tile shape Pluto picks. An agent would tile `(i, j)` and
  run both recurrences per tile.

## Tuning-style settings in the pipeline

Decided (user, 2026-11-18): keep all of them. Each is a fixed rule that does not adapt per kernel
(small work stays sequential, a strip-mine tile fits L2, a team is not wider than its work), which is the
"general, mostly working" specialization the paper describes. `calibrate_thresholds.py` is an offline tool that
records where the `machine.py` constants come from; the pipeline never runs it. The wavefront tile is part of the
wavefront implementation and is not split into specialization. Kept by decision: `ChooseOmpSchedule`, `SpecializeSmallGemms`,
thread coarsening by 4 (`tile_kernels_coalesced.py`, `coarsen_kernel_threads.py`), `CoarsenScatterKernels`,
`PrivatizeScatterPerBlock` and the grid-stride hint. Removed: `BoundMaskedMaps` from `cpu_specialize` (8a50409ba).

| where | what it tunes |
|---|---|
| `cpu_specialization/machine.py:34-38` | fork/join and memcpy thresholds measured on one host, scaled by core count |
| `cpu_specialization/calibrate_thresholds.py` | host calibration of those thresholds; not called by the pipeline |
| `machine.py:42`, `decide_cpu_parallel_axes.py:378` | `ITERATIONS_PER_THREAD = 4` picks the collapse depth |
| `decide_cpu_parallel_axes.py:312` | a map below `max(64, cores)` iterations runs sequentially |
| `machine.py:46-47`, `strip_mine_interchange.py:1215` | strip-mine tile sized to fit L2, between `MIN_TILE` and `MAX_TILE` |
| `hoist_parallel_region.py:809`, `codegen/targets/cpu.py:4475` | run-time `num_threads(work / 1024)` cap on hoisted teams |
| `parallelization/wavefront/skew.py:72-73` | wavefront tile 64 on CPU (measured at N = 768, 4 threads) and on GPU |
| `gpu_specialization/coarsen_scatter_kernels.py:23-25` | `COVERAGE = 16`, `MAX_FACTOR = 64` for scatter coarsening |
| `chunk_stream_compaction.py:39,43` | fixed compaction block, 16384 on CPU and 1024 on GPU |
