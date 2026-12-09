<!-- Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved. -->

# 13: scans, one recognizer over a carried value

## Normal form

A loop whose carried value is read inside the loop (each iteration needs the prefix) becomes ONE of: a `Scan` node
(associative operator, inclusive or exclusive), a `StateScan` node (finite or GF(2)-affine state), or a stream
compaction (mask, exclusive scan of the mask, guarded scatter). A counter `c = c + s(i)` is an exclusive scan of the
increments.

## Members today

| Pass | File (lines) | Where | Case |
|---|---|---|---|
| LoopToScan | `idiom_recognition/loop_to_scan.py` (5,348) | `recognize.py:49` | prefix-scan loops, many spellings |
| LiftCounterScan | `idiom_recognition/lift_counter_scan.py` (836) | `pipeline.py:658` | a carried counter as an exclusive scan of its increments |
| LoopToStateScan | `idiom_recognition/loop_to_state_scan.py` (204) | `recognize.py:50` | proven-finite or GF(2)-affine state (automata) |
| LoopToStreamCompaction | `idiom_recognition/loop_to_stream_compaction.py` (802) | `recognize.py:75` | conditional append: mask + exclusive scan + guarded scatter |
| LiftPreprocess | `idiom_recognition/lift_preprocess.py` | `recognize.py` before the scans | preparation the scans need |

About 7,200 lines; LoopToScan alone is the largest single file in canonicalization. Tests: 26 files name LoopToScan.

## Design

**Analysis**: the same `carried_values(loop)` as task 12 (`idiom_recognition/carried.py`). Task 12 takes the values
not read inside the loop; this task takes the ones that are.

**Classification**:

| Row | Update | Becomes |
|---|---|---|
| affine scan | `x' = x OP e` (associative) and `x` read in the body | `Scan(OP)`, inclusive if read after the update, exclusive if before |
| linear recurrence | `x' = a*x + b` with loop-invariant or per-iteration `a` | `Scan` over (a, b) pairs with the affine-compose operator |
| counter | `c' = c + s(i)`, `c` used as an index | exclusive `Scan(+)` of `s` (LiftCounterScan) |
| compaction | counter incremented under a guard and used as a write index | mask, exclusive scan, guarded scatter (StreamCompaction is the counter row plus a scatter) |
| finite state | `x' = T(x, in)` with `x` in a proven finite set, or GF(2)-affine | `StateScan` |

**Why LoopToScan is 5,348 lines**: it recognizes each SPELLING of a recurrence separately (temporaries, copies,
reversed loops, carried through a nested SDFG, multiple carried values) and lowers several variants itself. After the
normalization families (10 forwarding, 15 induction variables, 18 loop shape) run first, most spellings are gone:
the recognizer sees `x' = f(x, in)` in one tasklet. Make that a precondition and delete the spelling handlers whose
test programs pass through `canonicalize` without them.

## Tickets

Tickets follow the templates in [02-how-to-fuse-passes.md](02-how-to-fuse-passes.md#ticket-templates-families-10-19-refer-to-these); commands are in [00-agent-guide.md](00-agent-guide.md). One ticket = one commit. Line numbers are at extended 93f218374c: search for the quoted call if they moved.

Needs 12-A (`carried.py`).

**13-A**: branch census (no code change committed). Add a counter print at each `return` of the match functions in
`idiom_recognition/loop_to_scan.py`, run the files `grep -rln "LoopToScan" tests` lists (26 files, one at a time) and
record per branch: fired in which test. Write the table into this file under "Branch census" and commit only the doc.

**13-B**: delete branches that fire in no test AND not on the full sweep (run sweep.sbatch with a temporary
`fire_profile` counter, or ask the owner for a sweep). One commit per branch group, each with the census line as
evidence. Run the 26 files after each.

**13-C**: `classify_scan(c: Carried) -> ScanRow | None`, rows `AFFINE`, `LINEAR_RECURRENCE`, `COUNTER`, `COMPACTION`,
`FINITE_STATE` (table in Design). `class LiftScans(ppl.Pass)` with the parameters `interchange_carry_with_map` and
`target` of `recognize.recurrence_recognizers()`.

**13-S1 .. 13-S4** (template S): LiftCounterScan (`pipeline.py:658`), LoopToStreamCompaction (`recognize.py:75`),
LoopToStateScan (`recognize.py:50`), LoopToScan (`recognize.py:49`). Same positional-index warning as task 12.
GPU chunking stays in the `StateScan`/`Scan` expansions.

**13-D** (template D).

## Done when

One `LiftScans` pass, target under 2,500 lines for the four members together, member tests pass through
`canonicalize`, sweep: same Scan/StateScan/compaction count per kernel, equal outputs.
