<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->

# 12: reductions, one recognizer

## Normal form

A loop or map that folds values into an accumulator with an associative, commutative operator becomes ONE `Reduce`
library node (or a WCR write when the accumulator is indexed by a parallel axis), with: the operator, its identity
(no seed store before it), an optional mask (no guard around it), and the accumulator's prior value folded in when
the program combines with it. Argmax/argmin is a `Reduce` over (value, index) pairs; find-first is the reduction
"minimum index where predicate holds", kept as its own node `FindFirst` because it exits early.

## Members today

| Pass | File (lines) | Where it runs | Case it adds |
|---|---|---|---|
| LoopToReduce | `passes/loop_to_reduce.py` (2,227, shared with the next) | `recognize.py:48` | scalar accumulator loop |
| AccumulatorCopyChainToWCR | same file | `pipeline.py:861` | the frontend's accumulator copy chains to one WCR write, then privatized accumulators |
| LoopToConditionalReduce | `idiom_recognition/loop_to_conditional_reduce.py` (672) | `recognize.py:52` | `if cond: acc = acc OP e` |
| MaskGuardedAccumulation | `idiom_recognition/mask_guarded_accumulation.py` (440) | `recognize.py:67` | a guard on a coefficient becomes a masked read |
| FuseChainedScalarReductions | `canonicalize/fuse_chained_scalar_reductions.py` (351) | `pipeline.py:860` | re-associate `acc += a; acc += b` into one |
| CarriedAccumulationToWCR | `canonicalize/carried_accumulation.py` (148) | `pipeline.py:876` | in-place `X[s] = X[s] + r` a refused loop carries, to WCR |
| LiftLoopCarriedReduction | `idiom_recognition/lift_loop_carried_reduction.py` (104) | `recognize.py:53` | loop-carried in-place ARRAY reduction to WCR (contour integral; refuses symbolic trip counts on cost) |
| FoldIdentitySeedIntoReduce | `idiom_recognition/fold_identity_seed.py` (89) | `pipeline.py:298` | a seed store of the operator's identity becomes the Reduce identity |
| FoldCombineIntoReduce | `idiom_recognition/fold_combine_into_reduce.py` (106) | `pipeline.py:1073` | `X[s] = op(X[s], Reduce(op, A))` folds onto `X[s]` (ICON velocity) |
| ConstantStoreToLogicalReduction | `idiom_recognition/constant_store_to_logical_reduction.py` (99) | `pipeline.py:785` | truth-constant stores become any/all |
| ArgMaxLift | `idiom_recognition/arg_max_lift.py` (2,408) | `recognize.py:51` | argmax/argmin (TSVC) |
| LiftBreakToFindFirst | `idiom_recognition/lift_break_to_find_first.py` (702) | `pipeline.py:656` | early-exit loop to FindFirst |

About 7,350 lines. Tests: 14 files name LoopToReduce, 10 ArgMaxLift; one or two per other member.

## Design

**Analysis** `carried_values(loop) -> list[Carried]` (shared with task 13, scan). For each value a loop carries
across iterations: the container and subset, the update expression as a SymPy/AST tree in terms of the previous value
(`acc' = f(acc, inputs)`), the guard under which the update runs, whether the value is read inside the loop other than
by the update (a scan reads it, a reduction does not), and the stores before the loop (seed) and after it (combine).

**Classification** of `f` into a case row:

| Row | Shape of `f` | Becomes |
|---|---|---|
| reduce | `acc OP e`, OP associative and commutative (`+ * min max and or xor`) | `Reduce(OP)` |
| masked reduce | `acc OP e` under guard `g` | `Reduce(OP)` over `where(g, e, identity)` |
| array reduce | `X[s] OP e` with `s` independent of the loop variable | WCR write, loop to map |
| arg reduce | pair `(best, idx)` updated when `e > best` (or `<`) | `Reduce` over pairs |
| logical | constant `True/False` store under a guard | `Reduce(or / and)` |
| find first | guarded break | `FindFirst` |
| not a reduction | `acc` read elsewhere in the body | hand to the scan recognizer (task 13) |

Normalization steps that today are separate passes become pre-steps of the ONE rewrite: drop an identity seed
(FoldIdentitySeed), fold a combine with the prior value (FoldCombine), re-associate chained updates of one
accumulator (FuseChainedScalarReductions), collapse the frontend's copy chain (AccumulatorCopyChainToWCR's first half).
A carried in-place update a refused loop keeps (CarriedAccumulationToWCR, LiftLoopCarriedReduction) is the
"array reduce" row; LiftLoopCarriedReduction's cost refusal on symbolic trip counts stays as that row's predicate.

## Tickets

Tickets follow the templates in [02-how-to-fuse-passes.md](02-how-to-fuse-passes.md#ticket-templates-families-10-19-refer-to-these); commands are in [00-agent-guide.md](00-agent-guide.md). One ticket = one commit. Line numbers are at extended 93f218374c: search for the quoted call if they moved.

**12-A** (template A). Module `idiom_recognition/carried.py` (shared with task 13 and 15).
```python
@dataclass(frozen=True)
class Carried:
    loop: LoopRegion
    container: str
    subset: subsets.Range          # the carried element(s)
    update: sympy.Basic            # acc' = update, with the symbol `acc_prev` for the previous value
    guard: sympy.Basic | None      # condition under which the update runs
    read_in_body: bool             # True = scan (task 13), False = reduction (this task)
    seed: MultiConnectorEdge | None    # store before the loop
    combine: MultiConnectorEdge | None # store after the loop that reads the result
def carried_values(loop: LoopRegion) -> list[Carried]: ...
```
Reuse `loop_to_reduce.chase_forward_to_accum` and `only_read_modify_written` (import, do not copy). Test: for the
test programs of each member in the table below, `carried_values` returns the accumulator the member lifts.

**12-B**: `classify(c: Carried) -> Row | None` with `class Row(enum.Enum)`: `REDUCE`, `MASKED_REDUCE`, `ARRAY_REDUCE`,
`ARG_REDUCE`, `LOGICAL`, `FIND_FIRST` (table in Design). Tests: one per row, plus `read_in_body=True` gives `None`.

**12-C**: `class LiftReductions(ppl.Pass)`: for every loop, `carried_values`, `classify`, the pre-steps (identity
seed, combine fold, chained re-association), the row's rewrite. No call site yet.

**12-S1 .. 12-S11** (template S), smallest first. LiftReductions runs at the `recognize.py` slot of the first
recognizer it replaces; pipeline call sites become pre-steps inside it:

| Ticket | Member | Row | Call site |
|---|---|---|---|
| S1 | FoldIdentitySeedIntoReduce | pre-step | `pipeline.py:298` |
| S2 | FoldCombineIntoReduce | pre-step | `pipeline.py:1073` (serves ICON velocity: that kernel must keep its lift) |
| S3 | ConstantStoreToLogicalReduction | LOGICAL | `pipeline.py:785` |
| S4 | FuseChainedScalarReductions | pre-step | `pipeline.py:860` |
| S5 | CarriedAccumulationToWCR | ARRAY_REDUCE | `pipeline.py:876` |
| S6 | LiftLoopCarriedReduction | ARRAY_REDUCE (keep its symbolic-trip-count refusal) | `recognize.py:53` |
| S7 | LoopToConditionalReduce | MASKED_REDUCE | `recognize.py:52` |
| S8 | MaskGuardedAccumulation | MASKED_REDUCE | `recognize.py:67` | **DONE:** the mask helper is `masked.py`; both the pre-contraction phase and the reduction family use `LiftReductions`, and the old pass class/module are deleted. |
| S9 | LoopToReduce + AccumulatorCopyChainToWCR | REDUCE | `recognize.py:48`, `pipeline.py:861` |
| S10 | ArgMaxLift | ARG_REDUCE (tie rule = a field of the row) | `recognize.py:51` | **BLOCKED / NOT ACCEPTED:** `LiftReductions` owns `tie_break` and the `ARG_REDUCTIONS` phase; the old pass class is deleted and its implementation is the internal `ArgReductionLift` mixed into `LiftReductions`. Blocked until the unchanged species-sort focused group is 143/143 and the current-byte gates pass on the final bytes. |
| S11 | LiftBreakToFindFirst | FIND_FIRST | `pipeline.py:656` | **DONE:** `FindFirstLift` is a helper of `LiftReductions`; the ingest phase and family default share it, and the old pass class/module are deleted. |

S10 re-points every direct pass use in `tests/canonicalize/arg_max_lift_index_offset_test.py`,
`canonicalize_arg_max_lift_test.py`, and `strengthen_arg_max_lift_test.py` to `LiftReductions` with the
`ARG_REDUCTIONS` phase. Matcher-only and static-helper assertions stay intact.
Warning for S6-S9: `recognize.recurrence_recognizers()` indexes its list by position (commenting one out raised
`IndexError` on `recurrences[5]` on 12-09). Replace entries, never only remove them, and fix the indices in the same
commit.

**12-D** (template D).

## Done when

One `LiftReductions` pass (target well under 3,000 lines), members deleted, all member tests pass through
`canonicalize`, sweep: same Reduce/WCR/FindFirst count per kernel, equal outputs, no kernel slower than the 15% rule
on ault L size for the TSVC and ICON velocity kernels.
