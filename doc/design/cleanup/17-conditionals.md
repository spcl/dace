<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->

# 17: conditionals, if-conversion and guard motion

## Normal form

(1) A guard sits at the outermost scope where its condition is invariant (hoisted out of maps and loops, or pushed
into them when it is not invariant there). (2) Guards with equal or opposite conditions are merged. (3) A guard
whose arms only store values becomes a select (masked write) inside one map. (4) A guard with a constant condition is
gone.

## Members today

| Pass | File (lines) | Call sites | Move |
|---|---|---|---|
| MoveMapInvariantIfUp | `dace/transformation/interstate/move_map_invariant_if_up.py` (983) | `pipeline.py:1031` | hoist out of a map |
| MoveIfIntoLoop | `passes/move_if_into_loop.py` (684) | `:730` | push into a loop |
| MoveIfIntoMap | `dace/transformation/interstate/move_if_into_map.py` (309) | `:682`, `:1005` | push into each inner map |
| DistributeIfIntoMaps | `canonicalize/distribute_if_into_maps.py` (224) | `:950`, `:1007` | push into the maps of both branches |
| MergeGuards | `canonicalize/merge_guards.py` (281) | `:946`, `recognize.py:74` | merge equal/opposite, fold nested |
| ConditionFusion | `dace/transformation/interstate/condition_fusion.py` (471) | `:570` | fuse nested or consecutive conditionals |
| SelectBranchMaps | `canonicalize/select_branch_maps.py` (335) | `:948` | if/else of same-range maps to one selecting map |
| SelectSameElementStores | `canonicalize/select_same_element_stores.py` (277) | `:709`, `:719` | arms storing one element to a select |
| LiftTrivialIf | `passes/lift_trivial_if.py` (512) | `:951` | constant condition (78 s for 13 fires on 12-08) |
| EqualityGuardedAxisToIndex | `canonicalize/equality_guarded_axis.py` (241) | `:1067` | `if ityp[na] == nt` over an axis binds the axis (keep, owner) |
| BranchElimination | `dace/transformation/interstate/branch_elimination.py` (2,437) | vectorizer | SIMT branches to SIMD form (not canonicalization: vectorization owns it) |

About 4,300 lines in canonicalization (without BranchElimination).

## Design

**Analysis** `guard_facts(region)`: for each ConditionalBlock, its condition as SymPy, the free symbols and containers
it reads, the innermost enclosing scope where all of them are defined and unchanged (its invariance level), and its
arms' effects (stores only, one element, maps only, mixed). One pass computes it for the whole tree.

**Moves as rows** of one `NormalizeGuards` pass, applied to a fixpoint in this order:
1. fold constant conditions (LiftTrivialIf; use the facts repository, which makes it cheap);
2. hoist each guard to its invariance level (MoveMapInvariantIfUp, the hoist half of MoveIfIntoLoop's inverse);
3. sink a guard whose arms are only maps into those maps (MoveIfIntoMap, DistributeIfIntoMaps: one rule, "maps only"
   arms, with the nested-guard case);
4. merge equal or opposite neighbours and fold a guard nested alone (MergeGuards, ConditionFusion);
5. if-convert arms that only store (SelectSameElementStores, SelectBranchMaps: one rule, "stores only" arms, element
   or map granularity);
6. EqualityGuardedAxisToIndex as the row "guard `axis_value == x` over the guarded axis".

MoveIfIntoLoop pushes a loop-invariant guard INTO a loop (to make a perfect nest for distribution). That conflicts
with (2) unless the stage knows why: keep it as a parameter of the loop-distribution stage (task 19), not here.

## Tickets

Tickets follow the templates in [02-how-to-fuse-passes.md](02-how-to-fuse-passes.md#ticket-templates-families-10-19-refer-to-these); commands are in [00-agent-guide.md](00-agent-guide.md). One ticket = one commit. Line numbers are at extended 93f218374c: search for the quoted call if they moved.

**17-A** (template A). Module `canonicalize/guards.py`.
```python
class ArmKind(enum.Enum):
    STORES_ONLY = 1; ONE_ELEMENT = 2; MAPS_ONLY = 3; MIXED = 4
@dataclass(frozen=True)
class GuardFact:
    block: ConditionalBlock
    condition: sympy.Basic
    reads: tuple[str, ...]                 # symbols and containers the condition reads
    invariant_up_to: ControlFlowRegion | nodes.MapEntry   # outermost scope where all reads are unchanged
    arms: tuple[ArmKind, ...]
def guard_facts(sdfg: SDFG) -> list[GuardFact]: ...
```
Test programs: `grep -rln MoveIfIntoLoop tests` (19 files), `tests/passes/lift_trivial_if_test.py`,
`tests/passes/canonicalize/select_branch_maps_test.py`, `tests/canonicalize/select_same_element_stores_test.py`,
`canonicalize_coexisting_guards_test.py`, `guarded_statement_split_merge_test.py`.

**17-B**: `class NormalizeGuards(ppl.Pass)`: the six rows of Design applied to a fixpoint, rows as methods.

**17-S1 .. 17-S6** (template S):

| Ticket | Members | Row | Call sites (`pipeline.py`) |
|---|---|---|---|
| S1 | LiftTrivialIf | 1 | `:951` |
| S2 | SelectSameElementStores, SelectBranchMaps | 5 | `:709`, `:719`, `:948` |
| S3 | MergeGuards, ConditionFusion (keep the `interstate/` class for main, stop calling it) | 4 | `:946`, `recognize.py:74`, `:570` |
| S4 | MoveIfIntoMap, DistributeIfIntoMaps | 3 | `:682`, `:1005`, `:950`, `:1007` |
| S5 | MoveMapInvariantIfUp | 2 | `:1031` |
| S6 | EqualityGuardedAxisToIndex (needs 16-T's test) | 6 | `:1067` |

MoveIfIntoLoop (`:730`) stays out: it becomes a parameter of task 19's distribution stage. BranchElimination belongs to
the vectorizer: untouched.

## Done when

One `NormalizeGuards` implementation owns the six canonicalization rows; members are deleted or retained only for
non-canonicalization/general-purpose consumers. Every construction must have a dataflow reason: the statement sites
run before/after the rewrites that recreate their preconditions; the fusion sites distinguish pre-fusion,
`any_chain` distribution, post-distribution cleanup and final hoisting; the GPU recognizer establishes its local
one-guard-per-nest precondition. An arbitrary call-site count is not an acceptance criterion because forcing these
modes and stages together would obscure ownership without removing duplicate implementations. Member tests pass
through `canonicalize`; sweep: same guard count inside maps per kernel or fewer, equal outputs.
