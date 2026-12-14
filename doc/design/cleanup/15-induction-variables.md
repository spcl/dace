<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->

# 15: induction variables and symbols, one stage

## Normal form

Every loop has one unique iterator (`_loop_it_<N>`); every interstate symbol has one definition (SSA); every value a
loop updates by an affine recurrence is replaced by its closed form in the iterator, including its value after the
loop (the exit value); loop-invariant symbol assignments sit outside the loops; a while loop with a constant-step
counter is a for loop over that counter.

## Members today

Fire census on unchanged extended (`LABEL=census-15`, 708 cases, 3 timeouts of >1200 s each on
`cloudsc`, `warpx_field_gather`, `lulesh`): calls, fires, kernels firing.

| Pass | File (lines) | Call sites | Calls | Fires (kernels) | Role |
|---|---|---|---|---|---|
| ClosedFormSubstitution | `canonicalize/induction_variable_substitution.py` (1,782, with the next) | `pipeline.py:373`, `:617` | 746 | 16 (16) | `acc = acc OP const` in a single-tasklet body to closed form |
| LoopCarriedRotationSubstitution | same file | `:793` | 707 | 8 (8) | delay-line scalars (`prev = cur; cur = ...`) to the value one iteration back |
| HoistInductionVariableUpdates | `canonicalize/hoist_iv_updates.py` (184) | `:372`, `:617` | 746 | 0 (0) | fission IV updates out of compound bodies (0 fires: task 01 item 5) |
| WhileToFor | `canonicalize/while_to_for.py` (257) | `:653` | 708 | 8 (8) | counter-driven while to for (owner: keep, it is normalization) |
| DemoteNonStructuralSymbols | `passes/demote_non_structural_symbols.py` (274) | `:773` | 707 | 110 (110) | a symbol that only feeds data becomes a scalar |
| UniqueLoopIterators | `passes/unique_loop_iterators.py` (254) | `:640`, `:705`, `:731`, `:809`, `:905` | 2,873 | 934 (677) | unique iterator names |
| SymbolSSA | `passes/symbol_ssa.py` (333) | `:705`, `:765`, `:809` | 1,434 | 57 (50) | one definition per symbol web |
| CascadeInterstateEdgeAssignmentsUp | `canonicalize/cascade_iedge_assignments_up.py` (488, with the next) | `:720`, `:809`, `:999` | 1,433 | 0 (0) | symbol LICM (task 01 item 4) |
| HoistAssignmentsToLoopBodyHead | same file | `:917`, `:1001` | 2,041 | 3 (3) | state-fusion enabler; moves to the cleanup round (task 01 item 4) |

## Design

One `NormalizeSymbols` stage with a fixed order, run where UniqueLoopIterators and SymbolSSA run together today
(`:705`, `:809`) and nowhere else:

1. `WhileToFor` (structure first: a for loop has an iterator to substitute in).
2. `UniqueLoopIterators`, then `SymbolSSA` (names before analysis).
3. **Recurrence analysis** over every loop: for each symbol or scalar the body updates, its update as a function of
   its previous value. Shared with tasks 12 and 13 (`carried_values`): a recurrence whose closed form is affine in
   the iterator is THIS family's; one that is not is a reduction or scan.
4. **Closed-form rewrite**: one function covers IV substitution (`acc_k = acc_0 + k*c`), rotation (`prev_k = cur_{k-1}`)
   and the exit value (`acc_after = acc_0 + trip*c`, which MaterializeLoopExitSymbols did before it was deleted).
   A compound body needs no fission first: substitute in place, the other statements stay (this is what
   HoistInductionVariableUpdates' fission was for; check it is then redundant).
5. `CascadeInterstateEdgeAssignmentsUp` (symbol LICM), then `DemoteNonStructuralSymbols`.

Rows of the closed-form table: additive constant, additive loop-invariant symbol, multiplicative (geometric, only
when the trip count is bounded and the type cannot overflow: refuse otherwise), rotation by one, rotation by k.

## Tickets

Tickets follow the templates in [02-how-to-fuse-passes.md](02-how-to-fuse-passes.md#ticket-templates-families-10-19-refer-to-these); commands are in [00-agent-guide.md](00-agent-guide.md). One ticket = one commit. Line numbers are at extended 93f218374c: search for the quoted call if they moved.

Needs 01-D and 01-E done.

**15-A**: fire census. Run sweep.sbatch on unchanged extended; from `all.json` record `calls`/`fires` per member and
write them into the members table. Commit only the doc.

**15-B**: one `NormalizeSymbols` stage in `pipeline.py` (a `ppl.Pipeline` or a function returning the pass list, as
the neighbouring stages do) with today's passes in this order: WhileToFor, UniqueLoopIterators, SymbolSSA,
InductionVariableSubstitution, LoopCarriedRotationSubstitution, CascadeInterstateEdgeAssignmentsUp,
DemoteNonStructuralSymbols. It runs where `:705` and `:809` run today. Delete the other call sites of these passes
one per commit (UniqueLoopIterators `:640`, `:731`, `:905`; SymbolSSA `:765`; IVS `:373`, `:617`; rotation `:793`;
WhileToFor `:653`; Demote `:773`), each with ault tests + sweep (template S step 5). Stop at the first call site whose
removal loses a lift: restore it and report.

**15-C**: closed-form rewrite over `carried.carried_values` (needs 12-A): rows ADD_CONST, ADD_INVARIANT, GEOMETRIC
(refuse unbounded trip count or overflow), ROTATE_1, ROTATE_K, plus the exit value. Replaces IVS and rotation in the
stage (template S twice). Tests: `grep -rln "InductionVariableSubstitution\|LoopCarriedRotationSubstitution" tests`,
`tests/canonicalize/while_to_for_test.py`, `canonicalize_symbol_ssa_test.py`, `tests/passes/symbol_ssa_test.py`,
`tests/passes/cascade_iedge_assignments_up_test.py`.

15-C owner decision: `carried_values` drops an unconditional, pure-input write to a transient when `is_scratch` is
true (`carried.py:1197`). That is exactly the rotation candidate: direct probes of the one- and two-deep rotation
fixtures return no `Carried` rows. Additive and geometric rewrites consume the semantic records, but delay-line
rotation has different match/peel proof obligations and remains a distinct `LoopCarriedRotationSubstitution`
rewriting stage. Removing the scratch filter would reclassify unrelated scratch and delay lines, while delegating
back to the old rotation planner would only create a wrapper. This is a deliberate semantic-analysis boundary, not
unfinished absorption. The remaining correctness issue is separate: `s318_d_single` needs a closed-form invocation
after argument-reduction preparation exposes `inc`; that stage placement must be repaired and regression-tested.

## Done when

One `normalize_symbols` stage, called at most twice per canonicalization, owns additive/geometric closed forms and
exit values. `LoopCarriedRotationSubstitution` remains a separate semantic row because pure-input transient delay
lines are excluded from `carried_values` and require their own match/peel proofs. A later dataflow-required
closed-form invocation is allowed only where a recognizer exposes a new recurrence (currently `s318_d_single`).
Sweep: same loops lifted to maps per kernel (count maps), equal outputs.
