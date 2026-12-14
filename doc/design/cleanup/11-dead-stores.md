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

## Tickets

Tickets follow the templates in [02-how-to-fuse-passes.md](02-how-to-fuse-passes.md#ticket-templates-families-10-19-refer-to-these); commands are in [00-agent-guide.md](00-agent-guide.md). One ticket = one commit. Line numbers are at extended 93f218374c: search for the quoted call if they moved.

**11-A** (template A). Module `canonicalize/dead_stores.py`.
```python
@dataclass(frozen=True)
class Liveness:
    container: str
    write: MultiConnectorEdge      # the write (access-node in-edge)
    live: list[subsets.Range]      # the part some later read observes; [] = dead; [whole] = keep
    guard: str | None              # live only under this condition (DeadRowElimination's guard case)
def element_liveness(sdfg: SDFG) -> list[Liveness]: ...   # transients only; non-representable difference = live
```
Rules: WCR writes are live while their destination is live and make it live before them; empty memlets are ignored.
Start from `DeadWriteElimination` in `canonicalize/dead_writes.py:274` (it already chains DeadOverwrittenWrites,
DeadDataflowElimination and DeadFillElimination). Test programs: `tests/passes/dead_fill_elimination_test.py`,
`tests/passes/canonicalize/dead_writes_test.py`, `tests/passes/dead_row_elimination_test.py`,
`tests/passes/dead_carried_store_test.py`, `tests/passes/dead_carried_store_last_only_scan_test.py`,
`tests/passes/canonicalize/dead_loop_initialization_test.py`.

**11-B**: `class EliminateDeadStores(ppl.Pass)`: three rewrites (delete, shrink subset, guard), then
`DeadDataflowElimination` once. Cache `element_liveness` per apply; recompute only after a rewrite. Parameter
`peel: bool = True` (DeadCarriedStoreElimination's `peel=False` mode, needed at `recognize.py:71` before `LiftScans`).

**11-S1 .. 11-S4** (template S):

| Ticket | Member | Call sites |
|---|---|---|
| 11-S1 | DeadOverwrittenWrites | inside `DeadWriteElimination` (`dead_writes.py:274`) |
| 11-S2 | DeadFillElimination | inside `DeadWriteElimination` |
| 11-S3 | DeadRowElimination | `pipeline.py:1015`, `:1059` |
| 11-S4 | DeadCarriedStoreElimination | `:595`, `:774`, `:995`, `:1028`, `recognize.py:71` (`peel=False`) |

Extra check for every 11-S ticket: the sweep's `seconds` for DeadDataflowElimination + EliminateDeadStores is not
above the base's DeadDataflowElimination + member (fire_compare prints both). DeadDataflowElimination itself stays
(main-owned).

## Done when

Four members deleted, one `EliminateDeadStores` call per round, member tests pass through `canonicalize`, the sweep
shows no new surviving transient writes per kernel and equal outputs.
