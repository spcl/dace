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
| LiftScans (all scan rows) | `idiom_recognition/lift_scans.py` (5,175) | `recognize.py` scan family, `pipeline.py` INGEST | affine/linear prefix scans, counter scans, stream compaction, finite/GF(2)-affine `StateScan`, residual shapes |
| Residual scan helpers | `idiom_recognition/loop_to_scan.py` (1,635) | called by `LiftScans` | composite-body, scalar-carry, map-interchange, affine-scan matchers/lowerers |
| LiftPreprocess | `idiom_recognition/lift_preprocess.py` | `recognize.py` before the scans | preparation the scans need |

At the census base, about 7,200 lines across four separate passes (`LiftCounterScan`, `LoopToStateScan`,
`LoopToStreamCompaction`, `LoopToScan`). Those four passes are now consolidated into the single `LiftScans` pass
(`lift_scans.py` + helper module `loop_to_scan.py`, combined 6,810 lines after 13-B deduplication). Everything from the
first branch census down records the pre-merge history, followed by the post-consolidation Ault census.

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

**Why the former `LoopToScan` pass was 5,348 lines**: it recognized each SPELLING of a recurrence separately
(temporaries, copies, reversed loops, carried through a nested SDFG, multiple carried values) and lowered several
variants itself. After the normalization families (10 forwarding, 15 induction variables, 18 loop shape) run first,
most spellings are gone: the recognizer sees `x' = f(x, in)` in one tasklet. Make that a precondition and delete the
spelling handlers whose test programs pass through `canonicalize` without them.

## Branch census (13-A, 12-09)

Method: throwaway `print("SCAN_BRANCH func:line", flush=True)` before each of the 75 `return`s in the
10 match functions of `idiom_recognition/loop_to_scan.py` (lines at census base `82510e4e5b`):
`_match_all`, `scan_candidates`, `_match_one_carrier`, `_match_multi_slot`, `_match`,
`_detect_carry_loop_with_inner_map`, `_match_composite_body`, `_match_scalar_carry`,
`_match_one_scalar_carry`, `match_affine_scan`. Ran the 26 files `grep -rln "LoopToScan" tests`
lists, one at a time on the laptop with the section-2 command plus `-s` (pytest captures stdout
otherwise), collected `SCAN_BRANCH` hits per file from the raw logs, then reverted the prints:
this commit is doc-only.

Scope: 26 files. 18 fire at least one branch (2,456 hits total, 47/75 return sites hit).
8 fire zero branches: `induction_variable_corpus` (19 passed, 1 failed:
`test_true_induction_variable_closes[s126_d_single]`, pre-existing on clean `82510e4e5b`,
`enclosing_map_params` unpack), `scan_device_batched` (4 passed, 9 failed: no CUDA/HIP device on
the laptop), `node_removal` (11 passed), `fold_identity` (15 passed), `cpu_specialization_fuse_scan_chains`
(9 passed), `loop_fission` (38 passed) — each named LoopToScan only in a comment/docstring and never
calls it — plus `codegen/cpf/conftest.py` and `corpus/tsvc_2_5/tsvc_2_5.py` (no tests collected,
exit 5). All other files pass.

Fire (success-return) branches — the only ones 13-B may keep without sweep evidence:

| Branch | Hits | Files | Fired in |
|---|---|---|---|
| `_match_all:1218` (matched list) | 112 | 14 | `canon_stats`, `canonicalize_map_structure`, `dace_strengths`, `loop_to_affine_scan`, `loop_to_reduce`, `loop_to_scan`, `loop_to_scan_direct_read`, `loop_to_scan_empty_trip`, `nonnegative_symbols`, `relift_after_split`, `s174_stride_guard_closure`, `strengthen2_loop_to_scan`, `terminal_cleanup_band`, `tsvc_carry_closure_gaps` |
| `_match_one_carrier:1395` (single candidate) | 135 | 14 | `canon_stats`, `canonicalize_map_structure`, `dace_strengths`, `loop_to_affine_scan`, `loop_to_reduce`, `loop_to_scan`, `loop_to_scan_direct_read`, `loop_to_scan_empty_trip`, `nonnegative_symbols`, `relift_after_split`, `s174_stride_guard_closure`, `strengthen2_loop_to_scan`, `terminal_cleanup_band`, `tsvc_carry_closure_gaps` |
| `_match_multi_slot:1449` (multi-slot list) | 3 | 1 | `loop_to_scan` |
| `_detect_carry_loop_with_inner_map:1569` (interchange shape) | 3 | 1 | `loop_to_scan` |
| `_match_composite_body:1909` (composite scan) | 1 | 1 | `loop_to_scan` |
| `_match_scalar_carry:2213` (scalar scan) | 12 | 2 | `canonicalize_iv_refusal`, `loop_to_scan` |
| `_match_one_scalar_carry:2333` (scalar RMW chain) | 13 | 2 | `canonicalize_iv_refusal`, `loop_to_scan` |
| `match_affine_scan:4870` (affine/linear recurrence) | 47 | 2 | `loop_to_affine_scan`, `loop_to_scan` |
| `scan_candidates:1378` (probe: per-write candidate list, empty or not) | 412 | 15 | `canon_stats`, `canonicalize_map_structure`, `close_guard_s1421_read_ahead_scan`, `dace_strengths`, `loop_to_affine_scan`, `loop_to_reduce`, `loop_to_scan`, `loop_to_scan_direct_read`, `loop_to_scan_empty_trip`, `nonnegative_symbols`, `relift_after_split`, `s174_stride_guard_closure`, `strengthen2_loop_to_scan`, `terminal_cleanup_band`, `tsvc_carry_closure_gaps` |

All fired branches (refuse/probe + fire): `Branch: hits in n files`.

| Branch | Hits | Files | Fired in |
|---|---|---|---|
| `_detect_carry_loop_with_inner_map:1505` (stride != 1) | 1 | 1 | `canonicalize_untile_loops` |
| `_detect_carry_loop_with_inner_map:1516` (body not one state) | 62 | 8 | `canon_stats`, `canonicalize_arg_max_lift`, `canonicalize_iv_refusal`, `canonicalize_map_structure`, `canonicalize_untile_loops`, `loop_to_reduce`, `loop_to_scan`, `relift_after_split` |
| `_detect_carry_loop_with_inner_map:1523` (not 1 map entry/exit/nsdfg) | 120 | 14 | `canon_stats`, `canonicalize_arg_max_lift`, `canonicalize_iv_refusal`, `canonicalize_map_structure`, `canonicalize_untile_loops`, `close_guard_s1421_read_ahead_scan`, `loop_to_affine_scan`, `loop_to_reduce`, `loop_to_scan`, `nonnegative_symbols`, `relift_after_split`, `s174_stride_guard_closure`, `terminal_cleanup_band`, `tsvc_carry_closure_gaps` |
| `_detect_carry_loop_with_inner_map:1569` (fire) | 3 | 1 | `loop_to_scan` |
| `_match_all:1004` (no content-state candidates) | 27 | 5 | `canonicalize_arg_max_lift`, `canonicalize_iv_refusal`, `canonicalize_untile_loops`, `loop_to_reduce`, `loop_to_scan` |
| `_match_all:1055` (no carrier matched) | 195 | 14 | `canon_stats`, `canonicalize_arg_max_lift`, `canonicalize_iv_refusal`, `canonicalize_map_structure`, `canonicalize_untile_loops`, `close_guard_s1421_read_ahead_scan`, `loop_to_affine_scan`, `loop_to_reduce`, `loop_to_scan`, `nonnegative_symbols`, `relift_after_split`, `s174_stride_guard_closure`, `terminal_cleanup_band`, `tsvc_carry_closure_gaps` |
| `_match_all:1058` (nested/vector stride guard) | 1 | 1 | `loop_to_scan` |
| `_match_all:1064` (loop-bound symbol in indices) | 1 | 1 | `loop_to_scan` |
| `_match_all:1077` (extra non-carrier write) | 2 | 1 | `loop_to_scan` |
| `_match_all:1167` (carrier read at >1 subset) | 1 | 1 | `loop_to_scan` |
| `_match_all:1190` (masked sibling holds refused) | 8 | 3 | `canon_stats`, `loop_to_scan`, `relift_after_split` |
| `_match_all:1209` (read survives rewrite) | 1 | 1 | `loop_to_scan` |
| `_match_all:1217` (carry read of own write) | 1 | 1 | `loop_to_scan` |
| `_match_all:1218` (fire) | 112 | 14 | see fire table |
| `_match_all:992` (stride != 1 / no bounds) | 1 | 1 | `canonicalize_untile_loops` |
| `_match_composite_body:1776` (stride != 1 / no bounds) | 1 | 1 | `canonicalize_untile_loops` |
| `_match_composite_body:1909` (fire) | 1 | 1 | `loop_to_scan` |
| `_match_composite_body:1922` (no carry-copy + accumulate pair) | 238 | 14 | `canon_stats`, `canonicalize_arg_max_lift`, `canonicalize_iv_refusal`, `canonicalize_map_structure`, `canonicalize_untile_loops`, `close_guard_s1421_read_ahead_scan`, `loop_to_affine_scan`, `loop_to_reduce`, `loop_to_scan`, `nonnegative_symbols`, `relift_after_split`, `s174_stride_guard_closure`, `terminal_cleanup_band`, `tsvc_carry_closure_gaps` |
| `_match_multi_slot:1449` (fire) | 3 | 1 | `loop_to_scan` |
| `_match_multi_slot:1450` (not multi-slot probe) | 203 | 15 | `canon_stats`, `canonicalize_map_structure`, `close_guard_s1421_read_ahead_scan`, `dace_strengths`, `loop_to_affine_scan`, `loop_to_reduce`, `loop_to_scan`, `loop_to_scan_direct_read`, `loop_to_scan_empty_trip`, `nonnegative_symbols`, `relift_after_split`, `s174_stride_guard_closure`, `strengthen2_loop_to_scan`, `terminal_cleanup_band`, `tsvc_carry_closure_gaps` |
| `_match_one_carrier:1395` (fire) | 135 | 14 | see fire table |
| `_match_one_carrier:1397` (zero candidates) | 71 | 6 | `canon_stats`, `close_guard_s1421_read_ahead_scan`, `loop_to_affine_scan`, `loop_to_scan`, `nonnegative_symbols`, `s174_stride_guard_closure` |
| `_match_one_scalar_carry:2261` (second write AN) | 4 | 2 | `loop_to_scan`, `tsvc_carry_closure_gaps` |
| `_match_one_scalar_carry:2276` (walk to RMW tasklet failed) | 349 | 12 | `canon_stats`, `canonicalize_arg_max_lift`, `canonicalize_iv_refusal`, `canonicalize_map_structure`, `canonicalize_untile_loops`, `loop_to_affine_scan`, `loop_to_reduce`, `loop_to_scan`, `nonnegative_symbols`, `relift_after_split`, `s174_stride_guard_closure`, `tsvc_carry_closure_gaps` |
| `_match_one_scalar_carry:2281` (acc input not single edge) | 6 | 2 | `loop_to_reduce`, `tsvc_carry_closure_gaps` |
| `_match_one_scalar_carry:2297` (no per-iter delta gather) | 7 | 5 | `canonicalize_iv_refusal`, `canonicalize_map_structure`, `loop_to_reduce`, `loop_to_scan`, `tsvc_carry_closure_gaps` |
| `_match_one_scalar_carry:2311` (per-iter write not single edge) | 2 | 2 | `canonicalize_arg_max_lift`, `loop_to_scan` |
| `_match_one_scalar_carry:2326` (in-place overlap refused) | 1 | 1 | `loop_to_scan` |
| `_match_one_scalar_carry:2333` (fire) | 13 | 2 | `canonicalize_iv_refusal`, `loop_to_scan` |
| `_match_scalar_carry:2184` (stride != 1 / no bounds) | 1 | 1 | `canonicalize_untile_loops` |
| `_match_scalar_carry:2188` (not flat single-state body) | 66 | 8 | `canon_stats`, `canonicalize_arg_max_lift`, `canonicalize_iv_refusal`, `canonicalize_map_structure`, `canonicalize_untile_loops`, `loop_to_reduce`, `loop_to_scan`, `relift_after_split` |
| `_match_scalar_carry:2191` (non-tasklet/access node in body) | 2 | 2 | `canonicalize_map_structure`, `loop_to_scan` |
| `_match_scalar_carry:2202` (accumulator count != 1) | 157 | 14 | `canon_stats`, `canonicalize_arg_max_lift`, `canonicalize_iv_refusal`, `canonicalize_map_structure`, `canonicalize_untile_loops`, `close_guard_s1421_read_ahead_scan`, `loop_to_affine_scan`, `loop_to_reduce`, `loop_to_scan`, `nonnegative_symbols`, `relift_after_split`, `s174_stride_guard_closure`, `terminal_cleanup_band`, `tsvc_carry_closure_gaps` |
| `_match_scalar_carry:2212` (extra non-transient write) | 1 | 1 | `loop_to_scan` |
| `_match_scalar_carry:2213` (fire) | 12 | 2 | `canonicalize_iv_refusal`, `loop_to_scan` |
| `match_affine_scan:4826` (stride != 1) | 1 | 1 | `canonicalize_untile_loops` |
| `match_affine_scan:4835` (inner loop or masked update) | 66 | 8 | `canon_stats`, `canonicalize_arg_max_lift`, `canonicalize_iv_refusal`, `canonicalize_map_structure`, `canonicalize_untile_loops`, `loop_to_reduce`, `loop_to_scan`, `relift_after_split` |
| `match_affine_scan:4839` (no carried array) | 94 | 11 | `canon_stats`, `canonicalize_arg_max_lift`, `canonicalize_iv_refusal`, `canonicalize_map_structure`, `canonicalize_untile_loops`, `loop_to_affine_scan`, `loop_to_reduce`, `loop_to_scan`, `relift_after_split`, `terminal_cleanup_band`, `tsvc_carry_closure_gaps` |
| `match_affine_scan:4842` (not 1-D array) | 11 | 2 | `canon_stats`, `loop_to_scan` |
| `match_affine_scan:4846` (no unique write edge) | 1 | 1 | `loop_to_scan` |
| `match_affine_scan:4849` (write not loop-axis offset) | 2 | 2 | `canon_stats`, `s174_stride_guard_closure` |
| `match_affine_scan:4853` (value walk failed) | 6 | 3 | `close_guard_s1421_read_ahead_scan`, `loop_to_scan`, `nonnegative_symbols` |
| `match_affine_scan:4857` (split recurrence failed) | 4 | 2 | `loop_to_affine_scan`, `loop_to_scan` |
| `match_affine_scan:4867` (read survives rewrite) | 2 | 1 | `loop_to_scan` |
| `match_affine_scan:4869` (wire not private) | 1 | 1 | `loop_to_scan` |
| `match_affine_scan:4870` (fire) | 47 | 2 | `loop_to_affine_scan`, `loop_to_scan` |
| `scan_candidates:1378` (probe) | 412 | 15 | see fire table |

Never fired in any of the 26 files (28 return sites; needs sweep evidence before 13-B deletes):

`_match_all:1112` (sibling writes carrier), `_match_all:1181` (multi-slot without allow;
dead: `apply_pass` passes `allow_multi_slot=True`), `_match_one_carrier:1407`
(multi-slot first-candidate), `_match_one_carrier:1410` (ambiguous multi recurrences),
`_match:1457` + `_match:1458` (legacy single-carrier wrapper, no in-repo caller),
`_detect_carry_loop_with_inner_map:1502` (no loop var), `:1509` (no bounds), `:1512`
(no parent), `:1526` (map entry/exit mismatch), `:1531`/`:1533` (nsdfg outside map scope),
`:1538` (inner sdfg not single-state), `:1554` (no inner carry binding), `:1561`
(inner carriers != 1), `:1568` (inner match None), `_match_composite_body:1779`
(no loop var), `_match_one_scalar_carry:2257` (second read AN), `:2267` (second sink AN),
`:2274` (read+write plus sink), `:2286` (acc input traces to read failed),
`:2288` (delta edge not single), `:2294` (delta gather None),
`:2300` (delta others None), `:2314` (per-iter write None),
`match_affine_scan:4830` (no bounds), `:4862` (reverse + second order),
`:4865` (carrier reads inadmissible).

Read for the owner: the multi-slot first-candidate success (`_match_one_carrier:1407`) and the
ambiguous-multi refusal (`:1410`) never fire because `_match_all` tries `_match_multi_slot`
first and skips `_match_one_carrier` on success; the legacy `_match` wrapper is dead;
`_match_all:1181` is dead under the current `allow_multi_slot=True` call. The interchange
refusals past `:1523` never fire in these tests — only the exact post-`LoopToMap` shape in
`loop_to_scan` reaches `:1569`.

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
LoopToStateScan and LoopToScan, now the FINITE_STATE and general/residual rows of `LiftScans`. Same
positional-index warning as task 12.
GPU chunking stays in the `StateScan`/`Scan` expansions.

**13-D** (template D).

## Post-consolidation full-sweep & AST branch census (13-B, 12-13, Ault job `936693`) — UNRATIFIED

Status: the figures below are **documentary evidence only, UNRATIFIED**. They describe a sweep reported to have run
(job `936693`); the sweep itself is not disputed, but none of its artifacts are retained in this repo, so 13-B/13-D
stay open pending owner ratification or a rerun. Ratification needs: (1) commit hashes of the exact instrumented tree
and the deduplicated tree (line counts must reference commits, never the working tree); (2) the instrumentation
harness plus its site manifest pinned to file:line at the base hash; (3) retained per-site hit table, sweep/test
logs and JSON with checksums; (4) `fire_compare.py` exit 0 per `00-agent-guide.md` §4. Until then the historical
`<2,500`-line target is not retired and no refusal guard is deleted for line count.

Method: instrumented every function entry and `return` site across `lift_scans.py` and `loop_to_scan.py` (705 sites
total) in a clean scratch copy on Ault (`ault18`, job `936693`) and ran all 29 scan-related test files plus a full
64/64-shard `fire_profile.py` sweep over `poly,tsvc,tsvc25,automata` and `loop_level_reasoning,scientific_computing`
(708 benchmark cases).

Result:
- `LiftScans` fired **75 times across 75 kernels** (2,706 calls, 125.8 s) on the 64/64-shard sweep.
- **526 / 705** instrumented entry/return sites fired; **179** never fired.
- **190 / 193** functions were entered live. The only 3 unentered functions are `LiftScans.modifies`,
  `LiftScans.should_reapply` (pass-pipeline interface hooks), and `declared_dtypes.declared` (nested helper); all 179
  unhit return sites are soundness refusal guards rather than dead spelling matchers.
- Dead-wrapper removal and helper deduplication (`nested_carrier_subset`, `_mutate_body_to_delta_buffer`,
  `prune_dead_producers`, `_scan_op_expression`, `_emit_seed_add_nested`, `counter_loop_recurrences`,
  `access_subsets_in_segment`, unified `match_carrier_slots`, `trace_copy_chain`, `copy_input_connector`) reduced
  `lift_scans.py` + `loop_to_scan.py` by **267 lines** to **6,810 lines** combined (5,175 + 1,635).
- Verdict for 13-B/13-D (pending ratification above): the historical `<2,500`-line target cannot be met by deleting dead branches without removing
  live soundness guards or supported `Scan`/`StateScan`/compaction lowerings. Consolidation into the single `LiftScans`
  pass is complete; further deletion stays declined unless ratified evidence shows a removable site, and 13-B/13-D
  remain open until the owner ratifies or reruns the sweep.

## Done when

One `LiftScans` pass (achieved; `lift_scans.py` + `loop_to_scan.py` = 6,810 lines after 13-B deduplication, with the
UNRATIFIED 64/64-shard Ault branch evidence above showing 190/193 functions live), member tests pass through
`canonicalize`, and the post-deduplication sweep preserves every `Scan`/`StateScan`/compaction lift. 13-B/13-D close
only on ratification (or a rerun) of that evidence, not on this section as written.
