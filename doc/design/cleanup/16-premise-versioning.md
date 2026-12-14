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
| ParallelizeUnderConstraint (16-S7) | `parallelization/contracts/versioning.py` (`CONSTRAINT_ROW`; matchers stay in `under_constraint.py`) | `:730` site becomes `VersionUnderPremises(constraints=True, assume_constraints=…, lift_reductions=…)`, other sites cross-add `constraints=False` | a symbolic constraint (e.g. `N <= M`), a carried distance, a monotone pointer, an invariant storing branch | `if cond: map else: loop` (pinned fallback; zero-stride arm lifts to a reduction) |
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

## Tickets

Tickets follow the templates in [02-how-to-fuse-passes.md](02-how-to-fuse-passes.md#ticket-templates-families-10-19-refer-to-these); commands are in [00-agent-guide.md](00-agent-guide.md). One ticket = one commit. Line numbers are at extended 93f218374c: search for the quoted call if they moved.

**16-T**: write the two missing tests first (one commit): LevelScheduledLoops (a triangular solve over a declared
LEVEL_SCHEDULE fact becomes a doall per level, values equal to the loop) and EqualityGuardedAxisToIndex (`if ityp[na]
== nt` over the axis binds it). Files `tests/passes/canonicalize/level_scheduled_loops_test.py`,
`equality_guarded_axis_test.py`.

**16-A**: module `parallelization/contracts/versioning.py`:
```python
@dataclass(frozen=True)
class Contract:
    name: str
    fact: FactKind                                        # premises.md kind
    hypothesis: Callable[[LoopRegion, SDFG], list[sympy.Basic]]    # extra facts the dependence check may assume
    check: Callable[[LoopRegion, SDFG], str | None] | None # run-time condition, None = declared only
    rewrite: Callable[[LoopRegion, SDFG], bool]           # the fast arm
class VersionUnderPremises(ppl.Pass):
    contracts: tuple[Contract, ...]
```
One walk over candidate loops, contracts in order, checks hoisted per container (O(1) checks first) and shared, then
`specialize_loop_under_condition`. First row: GuardDisjointSegments (`pipeline.py:837`, `:891`), template S.

**16-S2 .. 16-S8** (template S): InjectiveColumnScatters (`:833`), LevelScheduledLoops (`:895`),
SegmentConfinedLoops (`:892`), ZeroTailLoopBound (`:660`, kept as a row), SymmetricScatterToGather (`:764`, kept as a
row), ParallelizeUnderConstraint (`:835`), ScatterToGuardedMaps (`:848`, largest, last). **S7 is DONE:** the constraint
row lives in `VersionUnderPremises`, its matchers remain in `under_constraint.py`, direct legacy consumers keep the
constraint behavior, and non-constraint pipeline sites explicitly disable that row. **S8 is DONE by an explicit
non-absorption decision:** `ScatterToGuardedMaps` is the sole owner of multi-array duplicate detection, sliced/rebuilt
and joint-key checks, sequential-versus-abort policies and their dispatcher emission. Those checks are inserted at
specific dataflow positions and are not the table's reusable hoisted predicate plus fast-arm rewrite. Making it a
row would either duplicate that machinery or turn the table into a second scatter orchestration framework, so the
distinct pass remains without an alias or wrapper. Extra check per ticket:
fire_compare `seconds` of the row is not above the member's (InjectiveColumnScatters was 95 s for 1 fire).
Tests to run in every ticket: `tests/canonicalize/smt_required_parallel_test.py`, `tsvc_loop_map_ratio_test.py`,
`tests/passes/disjoint_footprints_test.py`, `column_injective_facts_test.py`,
`tests/passes/canonicalize/segment_confined_loops_test.py`, `zero_tail_loop_bound_test.py`.

**16-O**: EqualityGuardedAxisToIndex moves to task 17 (row 6); NarrowIndexArrays moves to `cpu_specialization/`
(apply the 15% rule: measure, delete if below); ConjugateSymmetricFFT: the FFT expansion reads HERMITIAN, then
delete the pass. One commit each.

## Done when

One pass with a contract table for predicates that fit its common walk/hoist/fast-arm protocol; semantically
self-contained rewrites remain separate owners. In particular, `ScatterToGuardedMaps` retains its multi-guard and
collision-policy orchestration rather than duplicating it inside a contract row. `premises.md` lists the contract
per fact kind; sweep: same loops versioned per kernel, checks hoisted where the common protocol applies, equal
outputs, canonicalize time not higher.
