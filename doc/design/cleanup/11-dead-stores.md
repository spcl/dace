<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->

# 11: dead stores, one liveness analysis

## Normal form

No write to a transient (or an output only rewritten later) survives that no read observes: no whole-array fill
overwritten before a read, no element or row nobody reads, no loop store only the last iteration's value of which
is read, no state that does nothing.

## Members today

| Pass | File (lines) | Call sites | Granularity |
|---|---|---|---|
| DeadDataflowElimination | `passes/dead_dataflow_elimination.py` (705) | `pipeline.py:241`, `:593`, `:975` | whole nodes whose outputs nobody reads (main-owned, keep its interface) |
| DeadFillElimination | `passes/dead_fill_elimination.py` (832) | inside `DeadWriteElimination` (`canonicalize/dead_writes.py:274`) | a memset overwritten whole before any read: same state, later control flow, every iteration of a loop |
| DeadOverwrittenWrites | `canonicalize/dead_writes.py` (290) | inside `DeadWriteElimination`, which already chains it with DeadDataflowElimination and DeadFillElimination: start the new pass from that wrapper | a write a later write in its state overwrites whole |
| DeadRowElimination | `passes/dead_row_elimination.py` (529) | `:1015`, `:1059` | rows of a transient nobody reads: remove, shrink or guard the writes |
| DeadCarriedStoreElimination | `canonicalize/dead_carried_store.py` (702) | `:595`, `:774`, `:995`, `:1028`, `recognize.py:71` | loop stores nothing observes; a scan read only at its last element |
| PruneUnreferencedTransients | `canonicalize/prune_unreferenced_transients.py` (91) | `:311`, `:1040` | deleted by task 01 |
| DeadStateEliminationEverywhere | `pipeline.py:251` | `:300` | unlinked by task 01 |

About 3,000 lines excluding DeadDataflowElimination.

## Design

**Analysis** `element_liveness(sdfg) -> dict[(container, write edge), LiveSet]`: for each write, the part of its
subset some later read can observe. Backward over the control-flow tree (loops as fixpoints over one iteration plus
the exit), forward within a state over the memlet graph. Subsets are `subsets.Range`; the observed part of a write is
`write - union(later full overwrites before any read)`. A loop store is live only if a later iteration or the loop exit
reads it; a scan's carried store read only at the last element is live only at the last iteration.

Representation: rows matter (DeadRowElimination), so a live set is a list of `Range`s with symbolic bounds; when a
difference is not representable, the write is treated as live (sound).

**Rewrite** one function per outcome, chosen by the analysis result:
- nothing live: delete the write (and its producer if it has no other output; DeadDataflowElimination does that);
- a sub-range live: shrink the write's subset (rows, a loop's last iteration);
- live only under a condition: guard the write (DeadRowElimination's guard case).

Fills (DeadFillElimination) are writes like any other; overwritten-write is the same-state special case. WCR writes
READ their destination: a WCR write is never dead while its destination is live, and it makes the destination live
before it.

## Steps

1. `element_liveness` with unit tests from: `tests/passes/dead_fill_elimination_test.py`,
   `tests/passes/canonicalize/dead_writes_test.py`, `tests/passes/dead_row_elimination_test.py`,
   `tests/passes/dead_carried_store_test.py`, `dead_carried_store_last_only_scan_test.py`,
   `tests/passes/canonicalize/dead_loop_initialization_test.py`.
2. `EliminateDeadStores` = analysis + the three rewrites. Switch over: DeadOverwrittenWrites, DeadFillElimination,
   DeadRowElimination, DeadCarriedStoreElimination (keep its `peel=False` mode as a parameter: the recognizer stage
   needs the dead last-only store gone before LoopToScan, `recognize.py:71`).
3. DeadDataflowElimination stays the node-level cleaner (main owns it); the new pass calls it after deleting writes.
4. Measure time: the 12-08 sweep spent 297 s in DeadDataflowElimination over 5,895 calls; one liveness pass per round
   must not add to that. Cache the analysis per round, invalidate on mutation.

## Done when

Four members deleted, one `EliminateDeadStores` call per round, member tests pass through `canonicalize`, the sweep
shows no new surviving transient writes per kernel and equal outputs.
