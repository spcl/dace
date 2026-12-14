<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->

# DaCe knowledge base (cleanup-driven)

Living notes from ticket implementation + blue review. Each entry names file:line at the base it was observed.
Blue-reviewed entries are marked [reviewed]; others are single-agent observations.

## Pipeline / canonicalize
- `PruneUnreferencedTransients` sites (ex-): `pipeline.py:98` import, `:311` StructuralCleanup tail after `ForwardCopies`, `:1040` FINISH between `DeadWriteElimination` and `InlineControlFlowRegions`. [01-A]
- Deleting a pass file: grep module path, not just class — `shrink_map_local_transients.py:24` imports `code_text` from `prune_unreferenced_transients.py`. [01-A]
- `LIFT_SEMANTICS` remains after LiftInv removal; the then-unused `lift` parameter of `normalize_statements` was deleted with its caller updated. [01-B reviewed]

## Frontend / Inv
- `np.linalg.inv` lowers directly to `Inv` (`frontend/python/replacements/linalg.py:280`); only `solve(A, eye(N))` needed LiftInv. External `solve(A, eye(N))` now stays `Solve`: correct but slower. [01-B reviewed]
- `_solve` builds `Solve`; LiftInv matched only inline identity-construction map (`out = 1 if p==q else 0`). Precomputed identity never matched. [01-B reviewed]

## Symbols / assumptions
- Symbol identity folds dtype + declared assumptions (`symbol._hashable_content`); `pystr_to_symbolic`-reparsed instance is a different variable, `simplify(bound-(shape-1))` refuses. Mint symbols with assumptions in guard tests. [01-B reviewed]
- `SDFGState.all_nodes_between` returns empty when walk hits no-out-edge node: write-only sink blinds body predicates. [01-B reviewed]

## Memlets / gotchas
- Empty memlets are ordering edges (never read fields, keep on rewire); WCR reads destination (never plain write). [01-B reviewed]

## Worktrees / env
- Fresh worktree needs `git submodule update --init dace/external/moodycamel` before compile tests. [01-B reviewed]
- Probe recipe for unneeded pass: raise-after-`remove_data` in `apply_pass`; direct-pass raises expected, canonicalize-path raise = stop. [01-A]
- Pre-existing failures at 7a35e18b37: `test_an_access_of_an_argument_bounds_a_data_read_extent`, `test_the_offload_bounds_a_data_read_extent_by_an_argument_extent` fail with `AssertionError: ['pointers']` on clean tree. [01-A]

## Helper unification candidates
- `code_text` (`prune_unreferenced_transients.py:15`) vs `named_in_text` (`shrink_map_local_transients.py:34-44`) — needs shared home. [01-A]
- `referenced_names` vs `uses_by_name` (`shrink_map_local_transients.py:51`) vs keep-test inline scan (`prune_unreferenced_transients_test.py:135-141`) — three spellings of referenced-names. [01-A]
- `data_sized` / `transient_extents` (`canon_transient_fixes_integration_test.py:48-58`) overlap keep-test inline check. [01-A]
- `is_square_matrix` duplicated in `triangular_solve.py:254` vs `lu.py:355`. [01-B reviewed]
- `full_range(desc)` ~ `Range.from_array(desc)` cf. `map_fusion_vertical.py:3071`, `remove_views.py:1200`. [01-B reviewed]
- `array_facts.nonnegative_containers` / `nonnegative_expr` reused for sign folding; recorded-signs lookup (`declared` incl. transients) + parent-translated assumed set (`data_facts_at`-based) candidates for extraction if 01-F re-scoped. [01-F]

## Premises / facts (01-F, integrated)
- `SignPremises` `clips` fold needs nested copies (`a_index`) proved from parent-passed premises, not local clips. Old: `nonnegative_containers(child, given={a,p})` proves 6 incl. copies; empty-assumed proves 2 clips only. [01-F]
- `data_assumptions` != `data_facts_at`: nested SDFGs see parent premises only via the latter. `InferSignFacts` now proves through `data_facts_at` and records `INFERRED` signs, so the local-only gap is closed. [01-F]
- `nonnegative_expr` handles Add/Mult/min/max/IfExp only; `x*x` (unknown x), `x**2`/Pow never proven. `t=x*x` fuses away under `simplify=True` (no `t`). Only `max(c,0)` clips and `u*u` with `u` assumed-nonneg (e.g. unsigned + `simplify=False`) provable. [01-F]
- Failure signature: `test_declared_sign_premises_fold_abs_clip_and_test: assert ({'_where_':1} is not None and 1==3)` — 1 fold vs 3 expected (abs + 2 clips/tests). [01-F]

## Shared-helper reuse catalog (agent-reported, blue-confirmed unless noted)
Shared helpers are imported, never copied:
- Forwarding: `reaching_writes` + `Copy/Fill/Store` + `forward()`; reuses `control_flow_reads` (forward↔fold shared), `same_extent` (delegates to `redundant_array.same_extent`), `ordering_moves` (delegates to `sdutil.ordering_can_move`). [10-A/B]
- Dead stores: `element_liveness` + `Liveness` consumed directly by 11-B's delete/shrink/guard rewrites + `DeadDataflowElimination` via `ppl.Pipeline`; reuses `drop_writer/remove_write/guard/guarded/shrink_map/shrink_fill/drop_fill/narrow_fill_map/fill_kept/narrow_to_kept`, `find_killed_store/LoopPeeling`, `scan_sink_stores`. Peel gap documented: analysis is transients-only so `peeled_edges` is empty until 11-S4 lifts the restriction. [11-A/B]
- Reduce/scan: `carried_values` + `classify`/`classify_scan` shared by 12-C/13-C (`LiftReductions`/`LiftScans`); reuses `chase_forward_to_accum`, `only_read_modify_written`, `reduction_fold`/`split_fold`, `candidate_loops`/`index_loops`, `recurrence` helpers, `tasklet_symbolic_output`. Sibling batching done once per loop (O(n²) trap documented). [12-A/B/C, 13-C]
- Contraction: moved `Axis/Point/Operand/Contraction/BodyMatcher` + matchers into `contraction.py`; S-tickets move `is_copy_tasklet/match_copy_chain` and scalar-nest helpers there too. `SpecializeEinsum` reads predicates (`is_permutation`, `symmetric_operand`, `rank_k_update`, `shared_batch_axis`). [14-A/B]
- Guards: `guard_facts` + 6 row methods consumed by S-switches; reuses member `apply_pass` + `matching_only` ConditionFusion. [17-A/B]
- Fusion/distribution: `dependences` + `components`/`splits_cleanly`/`tarjan_sccs` consumed by `DistributeLoops` + `FuseScopes`; surgery stays in `MapFusionVertical`/loop-fusion code (main-owned). [19-A/B/F]
- Premises: `array_facts.Fact` pair alias + `describe()`; `nonnegative_containers`/`nonnegative_expr` (real-only squares via `canonical_squares`); `recorded_signs`, `provenance_of`, `partial_binding`, `guard_is_opaque`, `keep_stronger`. [01-F', 22-C/D, redfix]
- Printers: `_printer_for` dispatch, `tile_expr`, `TileScopeQualifier`, `TILE_HELPERS` tables moved to `symbolic` (single source; `kernel.py` aliases). [20-B/C/D/E]
- Tile backends (source integrated): `TileOps` per node (Gemm/Batched/Gemv/Dot/Ger/Axpy/Reduce) implements one BLOCK-tile-op form for every dialect; `prepare.py` selects `TileOps`, and handwritten Triton is deleted. Device numerics and the Triton 15% timing rule remain acceptance gates. [21-B]
- Versioning: `Contract` rows + `VersionUnderPremises` one-walk with hoisted shared checks; first row GuardDisjointSegments (both modes). [16-A]
- NormalizeSymbols stage factory; `InferSignFacts` Gen + `data_facts_at` translation; `replace_iterator` + `replace_in_*` workers (memlets/tasklets/edges/maps, caller owns descriptors/headers). [15-B, 01-F', 18-B]

## Unification decisions (keep vs delete, with reasons)
- Kept (main-owned or explicit owner rule): `MapFusionVertical` surgery, MapReduce decision (`FuseMaps` driver until 19-F), `BranchElimination` (vectorizer), `UntileLoops/Maps` (dace-tactics), `WhileToFor`, MapWCRFusion (keep-with-reason: forced-collapse expansion semantics FuseScopes lacks).
- Deleted: LiftInv, PruneUnreferencedTransients, HoistInductionVariableUpdates, LiftEinsum (absorbed into LiftContractions), dead 1-D lane helpers (`code_rewrite.py`), `splice_blas_node`/`blas_coefficients`/`passed_through`, `_match` dead wrapper, FillThroughCopies, ForwardStoreToLoad, EliminateCopyBack, fold_identity_seed, FoldCombineIntoReduce, LoopToStreamCompaction, LoopToTranspose, LoopToRankKUpdate, LoopToSymm (moved out), ConjugateSymmetricFFT (lowering-owned), NarrowIndexArrays (cpu_specialization), DisjointSegments (→VersionUnderPremises row), SplitStatements/ConditionalLastValue/PerfectLoopNesting/DistributeProducer (→DistributeLoops), FuseLoops/FuseMapsAtSharedAxes (→FuseScopes).
- Open follow-ups: `PropagateIndexSubsets` double-run (canonicalize + vectorizer – document or fold into post-branch-lowering unit); `RewriteModuloToPyMod` home (vectorization pkg vs canonicalize FINISH); `SplitConstantIndexedBuffers` home; branch-lowering family home (task-17 vs cpu_specialization); Reduce lowering unification (Reduce pure/OpenMP vs tileops TileReduce vs vectorized); `bypass_trivial_assign_tasklets` vs `EliminateTrivialTasklets` vs ForwardCopies; classic `Vectorization` transform retirement; `LaneIdScheme` legacy API; value_forwarding int64 symbol default (needs `ScopedSymbolResolver` threading); carried 8-hop `computed_behind` cap (removal changes >8-hop behavior) (FuseScopes stricter than old FuseLoops).
