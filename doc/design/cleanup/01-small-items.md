<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->

# 01: small items

Six independent changes. Each is one commit. Paths are relative to `dace/transformation/passes/canonicalize/` unless
they start with `dace/` or `tests/`.

## 1. Delete PruneUnreferencedTransients (owner: yes)

- File: `prune_unreferenced_transients.py` (91 lines). Called at `pipeline.py:311` (end of the structural cleanup
  round) and `pipeline.py:1040` (finish). Test: `tests/passes/canonicalize/prune_unreferenced_transients_test.py`.
- Why: 0 fires in 2,483 calls (12-08). `ArrayElimination` (`dace/transformation/passes/array_elimination.py`) and
  `DeadDataflowElimination` remove the accesses, and an unreferenced descriptor is already dropped by them or by
  `SDFG.remove_data`.
- Steps: (1) before deleting, run its test file and the full canonicalize test directories with the pass replaced by a
  no-op that asserts nothing is left to prune; if an assertion fires, the case goes into ArrayElimination's
  descriptor cleanup instead. (2) Delete the file, both call sites, the import. (3) The test file: keep each case that
  checks program VALUES, run through `canonicalize`; drop the ones that only assert the descriptor is gone and say so.

## 2. Delete LiftInv (owner: delete unless a bench kernel needs it)

- File: `idiom_recognition/lift_inv.py` (265 lines), called at `pipeline.py:680` (`LIFT_SEMANTICS`). It lifts
  `solve(A, eye(N))` to `Inv`.
- Checked 12-09: no HPCAgent-Bench benchmark and no `tests/corpus` program writes `solve(A, eye)` or
  `solve(A, identity)`. Every inverse in the bench (`ls3df_rayleigh_ritz_rotation`, `rayleigh_ritz_rotation`,
  `quatrex_rgf`) calls `np.linalg.inv`, which the frontend turns into `Inv` directly.
- Steps: delete the file, the call site, the import, the mention in `idiom_recognition/__init__.py:6`. Tests:
  `tests/canonicalize/lift_inv_test.py` goes. `tests/symbolic_assumption_provenance_test.py:116` tests symbol
  assumptions through LiftInv: re-point it at another pass that reads a declared size (LoopToSymm takes the same
  square-shape test) or keep only its assumption check. `tests/passes/canonicalize/map_body_sink_visibility_test.py`
  (lines 15, 39, 159, 268) uses LiftInv as the example of a fail-safe site: replace it with another single-tasklet
  map matcher. `tests/passes/vectorization/vectorize_stage_order_test.py:83,97` lists LiftInv in a stage-order check:
  remove it from the list.

## 3. Unlink DeadStateEliminationEverywhere (owner: try unlinking)

- Class in `pipeline.py:251`, run at `pipeline.py:300` in the structural cleanup. 0 fires in 2,152 calls.
- Its docstring names the case it was added for: a nested SDFG whose guard the symbol phase folds (an unrolled
  species copy, `imelt[4] = -99`, cloudsc). cloudsc failed in the 12-08 sweep, so the zero is not proof.
- Steps: remove the call (keep the class for one commit), run the full sweep plus `tests/canonicalize` on ault, and
  look at cloudsc specifically. If nothing changes, delete the class. If cloudsc needs it, the right home is
  `SimplifyPass`'s own `DeadStateElimination` applied to nested SDFGs (one flag), not a canonicalize-only wrapper.

## 4. CascadeInterstateEdgeAssignmentsUp: one home (owner: should happen elsewhere?)

- File: `cascade_iedge_assignments_up.py` (488 lines) holds two passes. `CascadeInterstateEdgeAssignmentsUp` hoists
  loop-invariant interstate assignments out of every enclosing loop (loop-invariant code motion for symbols).
  `HoistAssignmentsToLoopBodyHead` moves a per-iteration assignment to the top of the body so the states it
  separated can fuse.
- Today Cascade runs three times (`pipeline.py:720` after SelectSameElementStores, `:809` after peeling with
  UniqueLoopIterators and SymbolSSA, `:999` before fusion). 0 fires on the 12-08 subset.
- Design: Cascade is symbol LICM. It belongs in the induction-variable and symbol stage of
  [15-induction-variables.md](15-induction-variables.md), next to SymbolSSA, run once per round of that stage, not at
  three ad hoc points. HoistAssignmentsToLoopBodyHead is a state-fusion enabler and belongs in the structural cleanup
  round right before `FuseStates`.
- Steps: (1) count fires per call site on the full sweep (instrument with the fire profiler in
  `~/Work/Plans/debloat/fire_profile.py`). (2) Move the call to the symbol stage; delete call sites that never fire.
  (3) Move HoistAssignmentsToLoopBodyHead into the cleanup round. (4) Sweep: same fires downstream (state fusion,
  LoopToMap), same outputs.

## 5. HoistInductionVariableUpdates: why 0 fires (owner: should fire, investigate)

- File: `hoist_iv_updates.py` (184 lines). It fissions an induction-variable update (`acc = acc OP const`) out of a
  compound loop body into a sibling loop, so `InductionVariableSubstitution` (which matches a single-tasklet body) can
  replace it by its closed form.
- It runs right before InductionVariableSubstitution at `pipeline.py:372` (the statement round:
  promote, SimplifyPass, Hoist, IVS, SplitStatements) and at `pipeline.py:617` (after EliminateCopyBack).
- Hypotheses to check, in order:
  1. The frontend writes `k = k + inc` as `t = k + inc; k = t`. The comment at `pipeline.py:612` says the IV
     matchers need the folded form. In the round at :372 nothing folds the copy before Hoist runs (PropagateAndPrune
     runs only at :617), so Hoist sees a two-tasklet update and refuses. Test: run
     `tests/canonicalize/canonicalize_hoist_iv_updates_test.py` with a print of each refusal reason.
  2. SplitStatements runs after Hoist in the same round and already splits the body, so the second round's IVS fires
     without Hoist. Then Hoist is redundant: check whether IVS fires the same with Hoist removed.
  3. `_is_iv_eligible_tasklet` requires a constant increment; TSVC-style updates often use a loop-invariant symbol.
- Done when: either Hoist fires on the kernels its tests model (tsvc s318-like) on the full sweep, or it is shown
  redundant with SplitStatements and deleted.

## 6. SignPremises into the facts mechanism (owner: fold it in)

- File: `premises/sign_premises.py` (289 lines), run by `PremiseRewrites` in `premises/__init__.py:45`. It does two
  things: it PROVES that some containers are nonnegative or positive (`array_facts.nonnegative_containers`: a clip at
  zero, a sum of squares, a declared NONNEGATIVE/POSITIVE/BOUNDED fact) and it FOLDS tasklet code those signs decide
  (`abs(x)`, `max(c, x)`, `x >= 0`).
- Design: (1) proof half becomes a subpass of `InferPremises` (`dace/transformation/passes/analysis/infer_premises.py`)
  named `InferSignFacts`, which records a NONNEGATIVE/POSITIVE fact for a transient or symbol whose every store is
  provably so. Note the current rule that input-value properties are never inferred: this only infers facts about
  values the program itself computes, which `infer_premises.py`'s docstring allows. (2) fold half reads ONLY recorded
  facts, no own analysis, and runs inside the tasklet simplification of `PremiseRewrites`. The same fold then works for
  any other pass that records a sign fact.
- Update `doc/design/premises.md` section 2 (NONNEGATIVE, POSITIVE): producer now includes InferSignFacts.
- Test: `tests/passes/canonicalize/value_range_premises_test.py` must pass unchanged, plus one new test where a sign
  proven by InferSignFacts is folded by a different consumer.

## Findings from 12-09 (no action)

- `NestToContraction` is not a duplicate of `LoopToEinsum`: it lifts nests AROUND library nodes (a map of gemms, a loop
  of dots); with it removed, 9 of `tests/canonicalize/nest_to_contraction_test.py` fail. It merges in task 14.
- `LiftLoopCarriedReduction` is not a duplicate of `CarriedAccumulationToWCR`: with it removed, 7 contour-integral
  tests of `tests/canonicalize/canonicalize_lift_loop_carried_reduction_test.py` fail. It merges in task 12.
- `FoldCombineIntoReduce` (ICON velocity `max_vcfl_dyn = MAX(max_vcfl_dyn, MAXVAL(vcflmax))`) and
  `FillThroughCopies` (warpx esirkepov `j_new = np.copy(np.zeros(n))`) showed 0 fires only because their kernels
  failed in the 12-08 sweep. They stay and merge in tasks 12 and 10.
