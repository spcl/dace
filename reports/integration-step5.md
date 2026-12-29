# Integration step 5: WP8 (canonicalization that preserves evaluation order)

Merged `fix/wp8-canonicalization` into `fix/integrated`, which contained WP3, WP1, WP2, WP7 and WP9.

## Commits

- `cf540d361` the merge
- `65d6c1154` tests of WP8 together with WP1, WP2, WP3, WP7 and WP9
- `efdafdf5f` three tests in `tests/python_frontend`, see "Tests changed"
- this report

## Conflicts

| File | Resolution |
| --- | --- |
| `canonical/passes.py` | WP8. `_name_target_parts` replaces `_hoist_calls_in_index` of WP2, which only covered calls in an index |
| `lowering/rules/assign.py` | Both changes: `_create_list` (WP2) and `_lower_unpacking` (WP8), see below |
| `lowering/rules/callbacks.py` | WP8's in-place operators, and its removal of `_check_length`; WP1's `_separate_array`. `_CHANGING_SHAPES` stays deleted (WP7) |
| `semantics/context.py` | WP7's name facts. WP8's change moved to `summarize_definitions`, see below |
| `tree_to_sdfg.py` | WP8's rule, see below |
| `expected_failures.txt` | Without the lines that either side removed. `canonical_pipeline_f10_generator_header_call` now belongs to WP6 only |

- **`tree_to_sdfg.py`:** WP1 and WP8 fixed the same defect, the order of writes after a call with several results. WP8's
  `_has_independent_outputs` never treats such a call as ordered before its readers, so it starts a new state wherever
  WP1's `_accessed_by_call` did, and also for calls that write to several arguments. WP1's function is removed. A
  statement that reads and writes the same result (`d = d + 1`) now starts a new state as well.
- **Name facts (WP7):** `a, b = value` used to be element reads when the facts were computed. `summarize_definitions`
  now describes each target as an element of the value. Without this, the names would count as assigned by the
  interpreter: they would not be data-sourced, and their values would not be used in shapes.
- **Liveness and aliases (WP1):** the assignments that `_lower_unpacking` creates now have `live_after`, including the
  elements that are still to be read. Temporaries are removed from the bindings afterwards. Otherwise, they would count
  as other names of the arrays, which would then never be overwritten.
- **Journal (WP3), sequences (WP2):** unpacking uses `lower_statement` for each element, so that it needed no change.
  `test_rollback_restores_everything` has two more programs (unpacking, chained and separated updates).
- **Named regions:** their bodies are visible to traversals now. Special cases in `canonical/exits.py` (WP9) and
  `semantics/list_ownership.py` (WP2) that visited them a second time are removed.

## Semantic conflicts

No probe was lost, and no test failed because of a conflict in behavior. The changes for WP1 and WP7 above come from reading
the code.

## The cases named for this step

- `prev = cur = np.zeros(4)` rebound in a loop: correct now, with a test.
- `if ...: a, b = A[:2]` / `else: a, b = 1.0, 2.0`, then `return a - b`: correct now, with a test.
- `return C.shape, C.sum()`, and a call after other elements in a nested tuple: correct, with tests.
- Loop variable after a loop in `with dace.named(...)`: keeps its last value (F6), with a test.
- `test_representation_of_calls` passes in all configurations.

## Verification

- **Probes** (on the merge commit; later commits only change tests and reports): 403 of 497 `ok` (step 4: 386, baseline: 250).
  Lost list empty, 0 regressed against the baseline. All probes of WP8 are `ok` except f10, which needs WP6.
  `expected_failures.txt` needed no change after the run. More callbacks than in step 4, all with a result that was wrong
  or rejected before: `comprehensions` (4 to 8), f7 and f13 (0 to 2).
- **`tests/python_frontend/nextgen`:** 1701 passed, 13 failed, 1 xfailed. The failures are the 13 of the base.
- **`tests/schedule_tree`, `tests/transformations/interstate`, `tests/passes`:** 1556 passed, 7 failed, the same as the base.
- **`tests/numpy` and `tests/python_frontend` without `nextgen`** (the second one had not been run completely after earlier
  steps): 1721 passed, 38 failed. 35 fail because of the machine: 19 CMake configuration errors (BLAS, CUDA), 12 need
  `mpi4py`, and 4 need `cupy`. The other three are the tests below, which pass now.
- **Random programs** with calls that have effects, unpacking, chained and augmented assignments, aliases, loops with `else`,
  named regions and `try`, compared with CPython (results, arguments, order of calls): about 900 programs. One
  wrong result and one wrong log of calls, both from the first defect below, and 11 programs with an error. All 13 were
  run on step 4 as well, and fail there in the same way. The script is not in the repository.
- `git diff fix/base -- dace/transformation` is empty.

New tests: 12 programs in `wp_integration_test.py`.

## Tests changed

Three tests outside of `nextgen` expected behavior that the plan changes. They keep the old expectation for the classic
frontend, except for the third one, which only looked at a name:

- `test_multiple_targets_unpacking_invalid` (WP8): `b, c, d = np.square(a)` with two rows raises the `ValueError` of Python when
  the program runs, instead of a `DaceSyntaxError` when it is parsed.
- `test_reassign_retval` (failed since step 4, WP9): returns of different sizes give a Python object instead of an error.
- `test_descriptor_inference_numpy_split_structured_result` (failed since step 1, WP1): in `left, right = np.split(A, 2)`,
  `right` refers to the container of the result, which has a generated name.

## TODOs

- Resolved: `TODO(WP8)` in `canonical/passes.py`.
- Left: `TODO(WP5)` in `rules/callbacks.py` (`_keep_allocated`).

## For later steps and the maintainer

Defects that the random programs found. All are older than the merge, and are not fixed:

- **Wrong result:** a call whose arguments are literals (`f(3.0)`) also runs while the program is parsed, because
  preprocessing evaluates it (`flatten_callback`, `evalnode`). If `f` has effects, later results differ. This is
  the global folding of WP6, as in f10.
- **Compilation error:** a loop variable that a callback after the loop uses can lead to `no matching function for call to
  CopyND<long int, ...>::Copy(const int*, ...)`. The variable is an `int`, and its container an `int64`. Example:
  `for i in range(2): x = b[1]` / `else: z, x = two(x)`, then `t = (a * h, np.zeros(3) + tick(i))`.
- **`InvalidSDFGNodeError: Isolated node`** (3 programs): unused results of branches or loops, for example
  `a, c = A + c, A * b[1]` in a branch, where `a` is an argument of the `return` but `c` is not used again.
- **`Passing a numpy view "__g_x"`** (2 programs): both contain a call with a literal argument (`tick(tick(3.0))`), as in the
  first defect.

Not changed by this step: `Missing program argument "i"` after an eliminated loop, default values that are lists or tuples
(WP6), and `n = len(l); n = n + A[5]`.
