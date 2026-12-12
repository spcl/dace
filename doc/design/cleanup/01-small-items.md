<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->

# 01: small items (six tickets)

Read [00-agent-guide.md](00-agent-guide.md) first. Each ticket is one commit, independent of the others. `P` below is
`dace/transformation/passes/canonicalize/pipeline.py`; line numbers are at extended 93f218374c, so search for the
quoted text if they moved.

---

## Ticket 01-A: delete PruneUnreferencedTransients (owner approved)

Why: 0 fires in 2,483 calls (12-08 sweep). ArrayElimination and DeadDataflowElimination already remove unused
transients.

Files: `P`, `dace/transformation/passes/canonicalize/prune_unreferenced_transients.py`,
`tests/passes/canonicalize/prune_unreferenced_transients_test.py`.

Steps:
1. Prove it is unneeded. In `prune_unreferenced_transients.py`, make `apply_pass` raise when it would remove anything:
   at the point where it deletes descriptors, insert `raise AssertionError(f"would prune {names}")` (use the actual
   variable holding the names). Do NOT commit this.
2. Run these files one at a time (00-agent-guide section 2):
   `tests/passes/canonicalize/prune_unreferenced_transients_test.py`,
   `tests/canonicalize/canon_transient_fixes_integration_test.py`,
   `tests/passes/canonicalize/redundant_array_cleanup_test.py`,
   `tests/canonicalize/canonicalize_pipeline_stages_test.py`.
   Note which tests raise the AssertionError. The tests of the pass file itself that call the pass directly will
   raise; that is expected. Any OTHER test that raises means canonicalize still needs pruning: STOP and report.
3. Revert step 1. Delete `prune_unreferenced_transients.py`. In `P` delete the import (line 98), the call at line 311
   (`PruneUnreferencedTransients(),`) and the stage at line 1040 (`(FINISH, PruneUnreferencedTransients()),`).
4. The test file: `test_the_pipeline_leaves_no_unreferenced_transient` (line 123) runs canonicalize: keep it, change
   nothing else in it, and move it to `tests/canonicalize/canon_transient_fixes_integration_test.py` (add it to that
   file's `__main__` block). Delete the rest of the file (they test the deleted class directly).
5. Run `grep -rn "PruneUnreferencedTransients\|prune_unreferenced_transients" dace tests doc`: only doc mentions may
   remain.
6. Run the moved test and the four files of step 2. All pass.
7. Commit. Evidence: the step-2 result ("no canonicalize test needed pruning").

Stop if: step 2 shows another test needing it; the moved test fails.

---

## Ticket 01-B: delete LiftInv (owner approved: no bench kernel needs it)

Why: it lifts `solve(A, eye(N))` to `Inv`. No HPCAgent-Bench benchmark and no `tests/corpus` program writes that;
every inverse in the bench calls `np.linalg.inv`, which the frontend already makes an `Inv`.

Files: `P`, `dace/transformation/passes/canonicalize/idiom_recognition/lift_inv.py`,
`dace/transformation/passes/canonicalize/idiom_recognition/__init__.py`, `tests/canonicalize/lift_inv_test.py`,
`tests/symbolic_assumption_provenance_test.py`, `tests/passes/canonicalize/map_body_sink_visibility_test.py`,
`tests/passes/vectorization/vectorize_stage_order_test.py`.

Steps:
1. Re-check: `grep -rnE "solve\([^)]*(eye|identity)" ~/Work/hpcagent-bench/hpcagent_bench/benchmarks tests/corpus`
   must print nothing (`.cache` folders excluded). If it prints a benchmark file: STOP and report.
2. Delete `lift_inv.py`. In `P` delete the import (line 70) and `s += [(LIFT_SEMANTICS, LiftInv())]` (line 680) with
   the comment line above it if it only describes LiftInv. In `idiom_recognition/__init__.py` line 6 remove
   "``LiftInv`` before maps lower to loops," from the docstring.
3. Delete `tests/canonicalize/lift_inv_test.py` (it only tests the deleted pass).
4. `tests/symbolic_assumption_provenance_test.py`: delete `declared_solve_eye`, `test_lift_inv_recognises_a_declared_size_identity`,
   the `LiftInv` import, and its call in `__main__`. The commit body says: "the test exercised symbol identity through
   LiftInv; the pass is deleted, the other tests of the file cover assumption provenance."
5. `tests/passes/canonicalize/map_body_sink_visibility_test.py`: read the file's docstring (lines 1-40). LiftInv is
   one of its example "fail-safe sites". Remove the LiftInv example: the docstring bullet (line 15), the import
   (line 39), the program at line 159 and the test at line 268, and its `__main__` call. Keep every other test.
6. `tests/passes/vectorization/vectorize_stage_order_test.py`: remove `"LiftInv",` from the tuples at lines 83 and 97
   (they check the name is NOT in the vectorizer; the name no longer exists).
7. `grep -rn "LiftInv\b\|lift_inv" dace tests` prints nothing except unrelated `LiftInvariants` hits in
   `interstate/loop_to_map.py`.
8. Run the three edited test files. All pass. Commit.

Stop if: step 1 finds a benchmark; an edited test file fails.

---

## Ticket 01-C: unlink DeadStateEliminationEverywhere (owner: try it)

Why: 0 fires in 2,152 calls. Its docstring names one case (a nested SDFG guard folded dead, cloudsc's unrolled species
copy); cloudsc crashed in the 12-08 sweep, so the zero is not proof.

Files: `P`.

Steps:
1. In `P` delete the line `DeadStateEliminationEverywhere(),` (line 300). Keep the class.
2. Run locally: `tests/corpus/cloudsc_regression_test.py`, `tests/canonicalize/canonicalize_pipeline_stages_test.py`.
3. Commit locally; run tests.sbatch and sweep.sbatch on ault (guide section 4) with
   `--passes DeadStateEliminationEverywhere,DeadStateElimination`.
4. If no new failures and fire_compare exits 0: second commit deletes the class (`P` line 251 to its end) and push.
5. If cloudsc or any test fails: revert, and instead write in the report which test needs it. Do not try other fixes.

---

## Ticket 01-D: CascadeInterstateEdgeAssignmentsUp and HoistAssignmentsToLoopBodyHead, one home each

What they do: `CascadeInterstateEdgeAssignmentsUp` moves loop-invariant symbol assignments out of loops (loop-invariant
code motion for symbols). `HoistAssignmentsToLoopBodyHead` moves a per-iteration assignment to the top of a loop body
so the states around it can fuse. Both live in `canonicalize/cascade_iedge_assignments_up.py`.

Call sites today: Cascade at `P:720`, `P:809` (inside the peeling fixpoint, together with PropagateSymbols,
UniqueLoopIterators, SymbolSSA) and `P:999`; Hoist at `P:917` and `P:1001`.

Steps:
1. Measure first. On ault, run sweep.sbatch on unchanged extended (LABEL `cascade-base`). From
   `fire-cascade-base/all.json` read `calls` and `fires` of both passes. Write them in the commit body later.
2. Keep Cascade only at `P:809` (it sits with SymbolSSA there, which is its stage: see task 15). Delete the calls at
   `P:720` and `P:999`.
3. Keep Hoist only at `P:1001` (right before `EmptyStateElimination` and the fusion that needs it). Delete `P:917`.
4. Run locally: `tests/passes/cascade_iedge_assignments_up_test.py`,
   `tests/canonicalize/canonicalize_branchy_polybench_test.py`, `tests/canonicalize/canonicalize_compound_nest_test.py`,
   `tests/canonicalize/canonicalize_symbol_lifting_test.py`.
5. Commit locally; ault tests.sbatch and sweep.sbatch with
   `--passes CascadeInterstateEdgeAssignmentsUp,HoistAssignmentsToLoopBodyHead,FuseStates,LoopToMap`. Push if clean.

Stop if: a step-4 test fails (then restore the call site that test needs, rerun, and report which one).

---

## Ticket 01-E: why HoistInductionVariableUpdates never fires (investigation, owner: it should fire)

What it does (`canonicalize/hoist_iv_updates.py`, 184 lines): splits an induction-variable update
(`acc = acc OP const`) out of a loop body that holds other statements, into its own loop, so
`InductionVariableSubstitution` (which only matches a one-tasklet body) can replace it by a closed form. It runs right
before InductionVariableSubstitution at `P:372` and `P:617`.

This ticket writes a REPORT; it changes code only in step 4.

Steps:
1. Run `tests/canonicalize/canonicalize_hoist_iv_updates_test.py` with a print added at every `return False` /
   `return None` in `hoist_iv_updates.py` saying which check refused (do not commit the prints). Does the pass fire in
   these tests? Record per test.
2. Hypothesis A: the frontend writes `k = k + inc` as `t = k + inc; k = t` (comment at `P:612`), and nothing folds the
   copy before `P:372`. Check: in the test programs, print the loop body before Hoist runs
   (`for n, s in sdfg.all_nodes_recursive(): print(n)`). Two tasklets for one update means A holds.
3. Hypothesis B: `SplitStatements` (next in the same round at `P:374`) already splits the body, so the next round's
   IVS fires without Hoist. Check: delete Hoist from both call sites temporarily and run the test file of step 1 plus
   `tests/passes/canonicalize/loop_distribution_test.py`. All pass means B holds.
4. If B holds: commit the deletion of HoistInductionVariableUpdates (file, both call sites, its test file's tests that
   call it directly; keep tests that run canonicalize). If A holds: add `PropagateAndPrune()` before
   `HoistInductionVariableUpdates()` at `P:372` (as at `P:616`), show the pass now fires in step 1's tests, commit.
5. Report: which hypothesis, the evidence, the commit.

---

## Ticket 01-F: SignPremises records INFERRED premises (owner: fold it in; see task 22)

Today `canonicalize/premises/sign_premises.py` (289 lines) does two jobs inside `PremiseRewrites`
(`premises/__init__.py:44`): it PROVES containers nonnegative/positive (with `array_facts.nonnegative_containers`,
`dace/transformation/passes/analysis/array_facts.py:928`) and it FOLDS code those signs decide (`abs(x)`, `max(0, x)`,
`x >= 0`).

Target: the proof records INFERRED premises (task 22) in the repository at `InferPremises` time; the fold reads recorded premises only, whatever their source.

Steps:
1. Read `dace/transformation/passes/analysis/infer_premises.py`: `InferPremises` is a `ppl.Pipeline` of
   `InferInBoundsExtents()` and `InferDtypeBounds()` (line 195). Read how `InferDtypeBounds` records a NONNEGATIVE fact
   for unsigned arrays: copy that recording call.
2. Add `class InferSignFacts(ppl.Pass)` in `infer_premises.py`: for every container that
   `nonnegative_containers(...)` proves nonnegative (or positive), record the fact exactly like `InferDtypeBounds`.
   Append `InferSignFacts()` to the `InferPremises` pipeline list.
3. In `sign_premises.py`, replace the call that proves signs with a lookup of the recorded facts (the same lookup it
   already uses for declared NONNEGATIVE/POSITIVE/BOUNDED facts). Keep the folding code unchanged.
4. Test: `tests/passes/canonicalize/value_range_premises_test.py` passes unchanged. Add one test to
   `tests/passes/analysis/infer_premises_test.py`: a program with `t = x * x` (a transient of a sum of squares) gets a
   NONNEGATIVE fact on `t` after `InferPremises`. Add it to `__main__`.
5. `doc/design/premises.md`, sections NONNEGATIVE and POSITIVE: add "Producer: InferSignFacts (values the program
   computes: clips at zero, squares)".
6. Commit; ault tests.sbatch; push if clean.

Stop if: `value_range_premises_test.py` fails after step 3 (the fold needed a proof the facts do not carry: report
which container).
