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

## Steps

1. Run the 26 LoopToScan test files with a counter per internal match branch of `loop_to_scan.py` to find the
   branches that fire. Branches that never fire on tests or the full sweep go first.
2. Move the remaining spelling handlers out of the recognizer: each is either already covered by a normalization
   family or becomes a normalization step in front of the recognizer (and gets its own small test).
3. `LiftScans` = classification + one rewrite per row over `carried_values`. Switch over: LiftCounterScan,
   LoopToStreamCompaction (counter row + scatter), LoopToStateScan, then LoopToScan.
4. Keep `interchange_carry_with_map` and `target` parameters (`recognize.recurrence_recognizers()`); GPU chunking stays in the
   `StateScan` / `Scan` expansions (`doc/design/state_scan_chunks_handoff.md`).

## Done when

One `LiftScans` pass, target under 2,500 lines for the four members together, member tests pass through
`canonicalize`, sweep: same Scan/StateScan/compaction count per kernel, equal outputs.
