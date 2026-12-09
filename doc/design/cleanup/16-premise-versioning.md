<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->

# 16: premise-driven versioning, one table

## Normal form

A loop that is parallel (or simpler) only if a property of the input holds becomes
`if check: fast_version else: original`, where `check` is a declared fact (no run-time cost) or a run-time test
hoisted out of every loop and evaluated once. Every such property is a fact kind in `doc/design/premises.md`; every
rewrite reads facts, never re-derives them.

## Members today

| Pass | File (lines) | Call site | Premise | Rewrite |
|---|---|---|---|---|
| ScatterToGuardedMaps | `parallelization/contracts/guarded_scatter.py` (2,044) | `pipeline.py:848` | scatter targets injective per array | per-array run-time guards, then lift to maps |
| ParallelizeUnderConstraint | `parallelization/contracts/under_constraint.py` (782) | `:835` | a symbolic constraint (e.g. `N <= M`) | `if cond: map else: loop` |
| SegmentConfinedLoops | `canonicalize/segment_confined_loops.py` (735) | `:892` | writes confined to the loop's segment | lift behind an entry guard |
| ZeroTailLoopBound | `canonicalize/zero_tail_loop_bound.py` (638) | `:660` | ZERO_TAIL | cut the loop at the first zero (keep, owner) |
| LevelScheduledLoops | `canonicalize/level_scheduled_loops.py` (534) | `:895` | LEVEL_SCHEDULE | row doall per level |
| SymmetricScatterToGather | `parallelization/contracts/symmetric_gather.py` (502) | `:764` | SYMMETRIC_ADJACENCY | scatter to owner-computes gather (keep, owner) |
| GuardDisjointSegments | `parallelization/contracts/disjoint_segments.py` (337) | `:837`, `:891` | DISJOINT_SEGMENTS | version, lift with conflicts waived |
| InjectiveColumnScatters | `parallelization/contracts/injective_columns.py` (268) | `:833` | COLUMN_INJECTIVE | interchange the corner nest (95 s for 1 fire on 12-08) |
| EqualityGuardedAxisToIndex | `canonicalize/equality_guarded_axis.py` (241) | `:1067` | the guard `ityp[na] == nt` | bind the axis (keep, owner) |
| ConjugateSymmetricFFT | `idiom_recognition/conjugate_symmetric_fft.py` (524) | `:662` | HERMITIAN | mark the FFT node (keep; owner: the FFT lowering should read the premise) |
| NarrowIndexArrays | `canonicalize/premises/narrow_index_arrays.py` (195) | `PremiseRewrites` | BOUNDED | int64 index array read through an int32 copy (an optimization) |
| SignPremises | `canonicalize/premises/sign_premises.py` (289) | `PremiseRewrites` | NONNEGATIVE/POSITIVE | task 01 item 6 |
| InferPremises | `passes/analysis/infer_premises.py` (199) | `:992`, `:1525` | producer of facts | keep, grows (task 01 item 6) |

About 7,000 lines.

## Design

`specialize_loop_under_condition` already builds `if check: A else: B`. Every member repeats: (1) find a candidate
loop, (2) ask whether it is parallel under hypothesis H, (3) find or build the check for H, (4) version. Only (2)'s H
and the rewrite of the fast arm differ. So:

```python
@dataclass(frozen=True)
class Contract:
    fact: FactKind                 # premises.md kind
    hypothesis: Callable[...]      # what the dependence solver may assume under the fact
    check: Callable[...] | None    # run-time test when the fact is not declared; None = declared only
    rewrite: Callable[...]         # the fast arm: lift, gather, interchange, bound cut
```

One `VersionUnderPremises` pass walks candidate loops once, asks the dependence solver (LoopToMap's checks with the
hypothesis added) per contract in a fixed order, hoists the checks (one per container, shared by all loops that need
it, O(1) checks first, per the CPF rule), and applies the first contract that makes the loop parallel. Each member
becomes one `Contract` row; their candidate walking and check hoisting code goes.

Non-versioning members leave this family: EqualityGuardedAxisToIndex is a guard rewrite (task 17); NarrowIndexArrays
is a target optimization (move to `cpu_specialization/`, apply the 15% rule); ConjugateSymmetricFFT's marking
becomes the FFT lowering reading HERMITIAN, then the pass is deleted.

## Steps

1. Write `Contract` and `VersionUnderPremises` with ONE row (GuardDisjointSegments, small and self-contained) and
   the shared check hoisting; switch it over.
2. Add rows: InjectiveColumnScatters, LevelScheduledLoops, SegmentConfinedLoops, ZeroTailLoopBound,
   SymmetricScatterToGather, ParallelizeUnderConstraint, ScatterToGuardedMaps last (largest).
3. Time: InjectiveColumnScatters spent 95 s for one fire and ParallelizeUnderConstraint 80 s for 6 on the 12-08
   subset. One walk with cheap fact lookups first must cut this; record per-row time on the sweep.
4. Tests: `tests/canonicalize/smt_required_parallel_test.py`, `tsvc_loop_map_ratio_test.py`,
   `tests/corpus/measure_parallelization.py`, `tests/passes/disjoint_footprints_test.py`,
   `column_injective_facts_test.py`, `tests/passes/canonicalize/segment_confined_loops_test.py`,
   `zero_tail_loop_bound_test.py`. LevelScheduledLoops and EqualityGuardedAxisToIndex have NO test: write one each
   first (level schedule: a triangular solve over a declared LEVEL_SCHEDULE).

## Done when

One pass with a contract table, members reduced to rows, premises.md lists the contract per fact kind, sweep: same
loops versioned per kernel, checks hoisted (no check inside a loop), equal outputs, canonicalize time not higher.
