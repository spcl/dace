# WP3: Transactional fallback and loop re-lowering

Started from `16242854f` (branch `fix/wp3-transactional-fallback`).

## Target design

| Rule | State | Where |
| --- | --- | --- |
| 1 One transaction object | done | `LoweringState.transaction/speculate/attempt` in `lowering/registry.py`; journal in `semantics/revisions.py` |
| 2 Blanket catch, strict switch | done | `LoweringState.speculate`, `internal_error`; `frontend.strict_fallback`; `tests/conftest.py` |
| 3 Frame-local statement state | done | `lower_statement` |
| 4 Rules do not change canonical statements | done | `lower_for`; a test compares every statement before and after its rule |
| 5 Queries do not emit | not started | see "What remains" |
| 6 Exits in fallbacks | done | `fallback._fallback_with_exits`, `canonical/exits.py` |
| 7 Loop cost | partial | `LoopTypes` in `mechanisms/loop_carried.py` |
| 8 Late failures | done for located errors | `nextgen/late_failures.py`, `DaceProgram._retry_with_callbacks` |

How it works:

- **Journal instead of copies.** `ProgramContext`, `TreeEmitter` and the index symbols already recorded *that* they
  change (`Revision`). They now also record how to revert each change while a transaction is active, so the cost depends
  on the changes and not on the size of the program. Not reverted on purpose: the counter of generated names (caches may
  contain the names), the parse cache, and `recorded_calls` of the parallel dry run. Objects that exist already
  (descriptors, the previous callback node that `_merge` extends) must be registered with `record_attributes`.
- **`attempt(statement)`** lowers natively or creates the callback; **`speculate()`** only reports failure;
  **`transaction()`** has a `rollback` method for loops and trials. `emitter.checkpoint/rollback`,
  `forget_index_symbols_after` and all hand-written restores are gone. `ProgramContext.snapshot/restore` remains, but only
  as the *value* "meaning of names at a point" for branch merges and loops.
- **Types survive a rollback.** An attempt remembers the inferred type of the assigned name (calls) and of the return
  value, so callbacks keep typed results. Return types are only used if every `return` of the statement was lowered.
- **Internal errors.** Every exception except `DaceSyntaxError`, `CallbackNotAllowedError`, `InvalidProgram`, and errors
  from a user's `__sdfg__` becomes a callback with the category `internal-error` and the innermost frontend frame. Three
  `FrontendError` sites that report misuse of tasklets now raise `DaceSyntaxError`; `container_of` raises
  `UnsupportedFeatureError`.
- **Late failures.** Tree nodes and SDFG nodes carry the source range of their statement (`debuginfo`; messages now name
  the user's line instead of a line in `replacements/`). If conversion, validation, simplification or library expansion
  fails before the program starts, and the error refers to a statement, the program is parsed again with that statement as a callback, at most 8 times. It
  never runs again once it has started. Not used in strict mode or with `no_callbacks=True`.

Corrections to the plan's root causes:

- `rebinding_types` was not caused by missing rollback: `x = [x, x]` bound a compile-time list to elements that name the
  list itself. `bind_static` now keeps the previous meaning under another name (WP2 may replace this).
- The plan does not mention that callback merging changes a node *before* the checkpoint. A rollback left the merged
  part in place, so that its statements ran twice.
- Rollback now frees names, which exposed that a variable called `new` did not compile. `add_container` avoids C++
  keywords for transients.

## Loop cost

`loop_depth_parse_time.py`: depth 4 / 6 / 8 / 10 / 12 takes 0.18 / 0.22 / 0.30 / 0.44 / 0.73 s (before: 0.44 / 1.08 /
4.98 s for 4 / 6 / 8). Bodies are lowered d(d+3)/2 times instead of 2^(d+1) - 2 times: 90 instead of 8190 at depth 12. This
is **not linear** as the acceptance asks, since a loop still discovers its types by lowering once. Prediction from
`name_flow` alone gives the names but not the types.

Parse time of a synthetic straight-line program with 100 / 400 / 800 statements (CPU time, noisy machine): 1.05 / 3.54 /
7.24 s before, 0.74 / 2.55 / 7.52 s after. The largest sample (`polybench.py`) needs MPI, so it was not measured.

## Probes

All 497 probes ran once: 0 of the baseline-`ok` probes regressed, 16 changed to `ok` (250 to 266), 11 others changed (below).

Changed to `ok`: `promoted_scalar_after_branches_reviewer`, `loop_bound_from_callback_nested`,
`fallback_of_branch_containing_return_reviewer`, `lowering_rules_f6_break_in_fallback_if`,
`lowering_rules_f7_range_start_from_callback`, `rebinding_types__0`, `boolean_mask_read__2`, `ufunc_out_where_kwargs__3`,
`linalg_solvers__0`, `matmul_dot_einsum`, `matmul_dot_einsum__9`; and of other packages: `array_identity_test` (WP1),
`array_truthiness_error`, `lowering_core_f8_if_array`, `lowering_mechanisms_f6_size_one_axis`, `shape_attributes__10`
(WP10). Their lines are gone from `expected_failures.txt`. The loop depth test passes, and its expected failure is removed.

Other changes: `rebinding_types` and `rebinding_types__1` are now `wrong` (see "What remains"). `augassign_side_effect_index`
(and splits), `boolean_mask_read`, `linalg_solvers`, `list_ops`, `list_ops__4` and `shape_attributes` are still `rejected`,
with other callback counts. No baseline-`ok` probe has more callbacks.

## Verification

- **Probes:** complete run with `-j 1`, compared with `baseline.jsonl`. It ran on snapshots of the branch while the last
  commits were made: about half on `6173d2aea`, the rest on `7d83a2787`. For the final code, the
  schedule trees of all probes were compared with those of the earlier snapshot: they only differ in callback categories,
  one renamed container (`new`), and a probe that had timed out while parsing. `convergence_loop` regressed in the first
  half (the C++ keyword) and is `ok` in the final code.
- **`tests/python_frontend/nextgen`** (without `differential/`, strict mode): one complete run, on
  `6173d2aea`, before the last three code commits: 1291 passed, 15 failed, 1 xfailed.
  - 13 also fail at the base commit on this machine: 8 `callback_settings_test::test_force_callbacks` (no BLAS for CMake)
    and 5 in `object_receiver_test` (no MPI).
  - `parallel_parsing_test::test_nested_workers_share_the_limit[PROCESS]` failed once under load and passed when repeated.
  - `schedule_tree_lowering_test::..._optional_none_branch` was a real regression of this branch, fixed afterwards.
- **After the last code commit:** `schedule_tree_lowering_test`, `control_flow_semantics_test` and the new test file
  passed (97). The full directory was **not** repeated on the final commit.
- **`tests/schedule_tree`:** all run; only `test_input_is_copied_to_gpu` fails (no CUDA, also at the base commit).
- **`tests/python_frontend`:** only `callee_autodetect`, `callback_autodetect`, `loops`, `conditionals` and
  `device_annotations`: 105 passed, 4 failed because CuPy is not installed.
- **Without strict mode:** the 66 test functions in the nextgen directory that expect an exception pass, so the blanket
  catch does not hide an error that a test expects. `test_errors_are_the_same` failed first, and led to the exception for
  errors in a user's `__sdfg__`.
- **Not run:** `tests/numpy`, the rest of `tests/python_frontend`, `tests/passes`, and `probe_test.py`. Its list was
  compared with the statuses of the probe run instead.

Tests added: `tests/python_frontend/nextgen/wp3_transactional_fallback_test.py` (34 tests).


## Files outside of the package

- `semantics/context.py`: `bind_static` (WP2), `add_container` (C++ keywords), `container_of`.
- `rules/callbacks.py`: journal in `_merge` (WP5/WP11 own the rest). `rules/calls.py`: `_inline_nested_call` preparation,
  `create_callee_sdfg` (WP4). `rules/returns.py`: one journal line (WP9). `rules/assign.py`: handlers removed, and an
  undefined size is unsupported in `prepare_name_target` (WP1).
- `elementwise.emit_computation`: operators on tuples are unsupported (WP10).
- `rules/control_flow.py`: the truth value of an array is computed by a callback, and `a is b` for arrays is folded. This
  covers the probes of WP1 and WP10 with internal errors. If both arrays are arguments, `is` is a `DaceSyntaxError`.
- `dace/frontend/python/parser.py`: `_retry_with_callbacks`, `_parse_and_run`, `_parse_once` (WP4 changes `__call__` too).
- `dace/sdfg/sdfg.py`: location on expansion errors; "Failing SDFG saved" goes to stderr.
- `dace/sdfg/analysis/schedule_tree/frontend_nodes.py`: locations of nodes and errors.
- `run_probes.py` sets `DACE_frontend_strict_fallback=0`, because probes show what users see.

## Decisions

- `strict_fallback` is an environment variable in `tests/conftest.py`, so that it also applies to subprocesses.
- An `OpaqueStmt` that fails is not tried again; the surrounding statement becomes the callback.
- Errors while preparing a callee are still `inline-fallback:parse-failure`, except for exception types that preprocessing
  does not use for user errors (`KeyError`, `AttributeError`, ...), which are internal errors.

## What remains

- **Rule 5.** `resolve_access` still emits symbol definitions. Nothing remains after a *failed* attempt, but a successful
  statement can keep definitions that only a query needed. It needs a split into resolution and materialization at about
  nine call sites (listed in lowering-core F7), which WP1 and WP10 edit at the same time.
- **C++ compiler errors** are not mapped to a statement: the source map loses the location when `simplify` replaces a
  tasklet. The known case (operators on tuples) is now unsupported in lowering. WP4's program fallback covers the rest.
- **Programs with their own SDFG** (`inline=False`) are not retried for errors in the SDFG of the caller.
- The nine `NotImplementedError` sites of the converter are covered by rule 8 and were not moved into lowering.
- `toplevel_frontend_f2_pandas_callback` still ends in a `RecursionError`: it is raised by `call_analysis.py` before
  lowering (WP6).
- `rebinding_types` and `rebinding_types__1` changed from `rejected` to `wrong`. The `RecursionError` hid that
  `x = str(x)` stores a string in the `float64` container of `x`, the defect of
  `callback_result_keeps_its_type_reviewer` (WP7, semantics F7). `x = n * 0.5; x = str(x); return x` alone shows it.
- `scalar_extraction_types__1` still raises `AttributeError`: the callback runs `.item()` on a scalar that it receives as a
  Python `float`. This happens at run time, so no fallback applies (WP10). With the pandas probe, it is the only one left
  that the acceptance excludes by exception type.
- A program that is parsed again shows its callback warnings twice, which also raises the callback count of probes.

## Open questions

- Should a late failure also be retried in strict mode with a test-only warning? Now it is raised.
