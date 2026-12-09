<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->

# DaCe knowledge base (cleanup-driven)

Living notes from ticket implementation + blue review. Each entry names file:line at the base it was observed.
Blue-reviewed entries are marked [reviewed]; others are single-agent observations.

## Pipeline / canonicalize
- `PruneUnreferencedTransients` sites (ex-): `pipeline.py:98` import, `:311` StructuralCleanup tail after `ForwardCopies`, `:1040` FINISH between `DeadWriteElimination` and `InlineControlFlowRegions`. [01-A]
- Deleting a pass file: grep module path, not just class — `shrink_map_local_transients.py:24` imports `code_text` from `prune_unreferenced_transients.py`. [01-A]
- `LIFT_SEMANTICS` still used 3x after LiftInv removal; `lift` param of `normalize_statements` now unused (dead param, follow-up micro-ticket). [01-B reviewed]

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

## Premises / facts (01-F blocker)
- `SignPremises` `clips` fold needs nested copies (`a_index`) proved from parent-passed premises, not local clips. Old: `nonnegative_containers(child, given={a,p})` proves 6 incl. copies; empty-assumed proves 2 clips only. [01-F]
- `data_assumptions` != `data_facts_at`: nested SDFGs see parent facts only via latter; local-only `InferSignFacts` cannot reproduce old proof. Needs parent-aware assumed facts — ticket underspecified. [01-F]
- `nonnegative_expr` handles Add/Mult/min/max/IfExp only; `x*x` (unknown x), `x**2`/Pow never proven. `t=x*x` fuses away under `simplify=True` (no `t`). Only `max(c,0)` clips and `u*u` with `u` assumed-nonneg (e.g. unsigned + `simplify=False`) provable. [01-F]
- Failure signature: `test_declared_sign_premises_fold_abs_clip_and_test: assert ({'_where_':1} is not None and 1==3)` — 1 fold vs 3 expected (abs + 2 clips/tests). [01-F]
