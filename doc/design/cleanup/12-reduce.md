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

## Steps

1. Build `carried_values` in a new `idiom_recognition/carried.py`, reusing `loop_to_reduce.chase_forward_to_accum`
   and `only_read_modify_written`. Test it on the test programs of every member: it must classify each the way that
   member lifts it today.
2. `LiftReductions` = classification + one rewrite per row. Order of switch-over (smallest first): FoldIdentitySeed,
   FoldCombine, ConstantStoreToLogical, FuseChainedScalarReductions, CarriedAccumulation, LiftLoopCarriedReduction,
   LoopToConditionalReduce, MaskGuardedAccumulation, LoopToReduce, ArgMaxLift, LiftBreakToFindFirst last.
3. ArgMaxLift (2,408 lines) is the size outlier: most of it handles index offsets and tie-breaking. Keep its
   semantics tests (`tests/canonicalize/arg_max_lift_index_offset_test.py`, `canonicalize_arg_max_lift_test.py`) and
   express the tie rule as a field of the arg-reduce row.
4. `recognize.py` then lists one recognizer where it lists six recurrence recognizers today; scan stays a sibling.

## Done when

One `LiftReductions` pass (target well under 3,000 lines), members deleted, all member tests pass through
`canonicalize`, sweep: same Reduce/WCR/FindFirst count per kernel, equal outputs, no kernel slower than the 15% rule
on ault L size for the TSVC and ICON velocity kernels.
