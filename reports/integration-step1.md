# Integration step 1: WP1 (alias and value-identity model)

Merged `fix/wp1-alias-model` into `fix/integrated`, which contained WP3.

## Commits

- `c6520148b` the merge
- `53fbc843a` arrays that views in a loop still refer to; tests of WP1 and WP3 together
- `2144c99cd` references that get their first value in a loop
- this report, and one status in `expected_failures.txt`

## Conflicts

| File | Resolution |
| --- | --- |
| `mechanisms/loop_carried.py` | The loop of WP1 runs in the transactions of WP3, see below |
| `lowering/registry.py` | WP3. `live_names.during(statement)` of WP1 covers the attempt and its fallback |
| `lowering/dispatch.py` | WP3's attempt. WP1's second try with copies of reversed views is a nested `speculate`; if both fail, the first reason is reported |
| `lowering/call_dispatch.py`, `rules/assign.py` | WP3. WP1 only discarded nodes there, which the transactions include |
| `mechanisms/iteration.py`, `rules/control_flow.py` (loops) | WP3's structure with WP1's `forget_iterables` |
| `rules/control_flow.py` (`a is b`) | WP1 owns identity: WP3's `_ArrayIdentity` is removed. An undecided test is a callback, not a `DaceSyntaxError` |
| `lowering/emitter.py`, `rules/calls.py`, `semantics/context.py`, `__init__.py` | Both changes |
| `expected_failures.txt` | Without the lines that either side removed |

## WP1's state in the journal of WP3

- `AliasRegistry` is an `Observed` object with the revision of the context. The sources of a reference are a `frozenset`,
  because the journal does not see changes inside of values.
- `LiveNames._temporary` is recorded as well: a rollback frees container names, and an old entry would make a later
  container with the same name look dead.
- `_keep_allocated` records the lifetime of descriptors, and `_merge` records `reachable_arrays`.
- `test_rollback_restores_everything` now also compares the registry and the live names, with four more programs.

The registry stays out of `BindingSnapshot`. Under WP3, snapshots only separate the branches of an `if`, and relations of
one branch still hold after the merge. All discarding goes through transactions, which revert the registry.

WP1 relied on relations that survive a discarded loop. They are now reverted, so `LoopAliases` collects what an iteration
leaves to the next one (sources of references, views, pinned arrays) and records it again after the rollback. Checks
that need the relations of the discarded loop run before the rollback.

WP3 creates remembered containers of a loop early if a surrounding loop is lowered again. This skips WP1's check of the
initial copy, so it is not done if the array is captured, or if the loop exchanges references.

## Semantic conflicts and defects fixed

- **Endless lowering (merge).** A reference that gets its first value in a loop was not remembered after the rollback.
  `test_annotated_reference_swap` did not terminate and used all memory. A loop that learns nothing new now becomes a
  callback instead of being lowered again.
- **Wrong result (already in WP1).** `v = a[1:3]; for ...: v[0] += 1; s += a[1]; a = a * 2`: the loop wrote to a copy of
  `a` if nothing used `v` after the loop. It is a callback now.
- **Failure (already in WP1).** An undecided `a is b` in an `elif` put a callback between two branches (`ValueError`). Such
  an `elif` is now a nested `if`.

Tests: `tests/python_frontend/nextgen/wp_integration_test.py` (6 programs).

## Verification (code of `2144c99cd` unless noted)

- **Probes:** 279 `ok` (WP3 alone: 266, WP1 alone: 264, baseline: 250). Lost list empty, 0 regressed against the baseline,
  and no probe has more callbacks than on both branches. The final run shows 280, because the data race
  `scatter_duplicates_last_wins` passed once; it was `wrong` in the earlier full run and in five repetitions. It is now
  `flaky` in `expected_failures.txt` (WP10). No other line needed a change.
- **`tests/python_frontend/nextgen`:** 1364 passed, 13 failed, 1 xfailed. The failures are the 13 of the base.
- **`tests/schedule_tree`, `tests/transformations/interstate`, `tests/passes`:** 1556 passed, 7 failed, the same as the
  base. This run started on `53fbc843a`.
- **`tests/numpy`, `assignment_statements_test.py`, `loop_depth_test.py`** (WP1 had not run `tests/numpy`): 931 passed, 14
  failed with CMake configuration errors, the same 14 as on `fix/base`.
- `git diff fix/base -- dace/transformation` is empty.

## TODOs

- Resolved: none; no comment refers to WP1 or WP3.
- Left: `TODO(WP5)` in `rules/callbacks.py` (`_keep_allocated`): objects that outlive the program, and arrays in maps.

## For later steps and the maintainer

- WP5: `record_escape` still has no caller. If it is called in a loop, `LoopAliases` has to carry the escaped arrays to
  the next try, as it does for `pinned`.
- Every package: state that lowering changes must be recorded, including attributes of existing descriptors and nodes.
- Loops that exchange references are lowered twice at each depth. Nests of 11 such loops take 0.4 s to parse.
- `rebinding_types` and `rebinding_types__1` are still `wrong` (WP7), as in WP3.
