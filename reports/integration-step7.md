# Integration step 7: WP6 (folded globals and attributes)

Merged `fix/wp6-folded-globals` (`9ae254ac4`) into `fix/integrated`, which contained WP3, WP1, WP2, WP7, WP9, WP8 and WP5.

## Commits

- `92a6bf48e` the merge, including the fixes and tests below
- `f9b4b2fb2` removes `results.jsonl`
- this report

## Conflicts

| File | Resolution |
| --- | --- |
| `preprocessing.py` | WP7's `_remove_assigned_names` and `_assign_initial_values`, WP6's `_record_names` and import rules, see below |
| `expected_failures.txt` | Without the lines that either side removed. `canonical_pipeline_f10` was removed after the probe run |

- **Imports:** WP7 asked `ImportResolver` which names it had resolved; these are in `namespace.imported` now. An import that
  remains in the program is an assignment like any other. A constant parameter (`m=None`, then `import math as m` in a
  branch) keeps its value until the import runs; WP6 alone removed it. A name that only a nested function imports is still
  the global one outside of this function (`GlobalResolver.visit_alias`).
- **Cache key:** local variables do not add global variables with the same name to the key.

Read, and correct without a change: the retries of WP3 in `parser.py` with WP6's cache entries, the operators in `values.py`,
and the readers in `rebound_values.py` with WP5's checked types.

## Semantic conflicts and defects fixed

- **`canonical_pipeline_f10_generator_header_call`** is `ok`. Preprocessing evaluated the *function* of a call (`node.func`) in
  several visitors, which runs `make_box()` in `make_box().items()`. They use WP6's `evaluate` now, which only calls pure functions.
- **Calls with literal arguments (b):** WP6 fixed `f(3.0)`. `f(f(3.0))` (`flatten_callback`) and `values[f(0.0)]` still ran while
  parsing, and are fixed in the same way.
- **Default lists and tuples (a):** no `NameError` anymore. This came with WP6; there are tests now.
- As these calls are not folded anymore, three older defects became visible, and are fixed:
  - `make_function(2.0)(A)` raised an error in `astutils.rname`.
  - `A[i] += x` with an index that depends on data and an `x` of unknown type did not compile (`lower_indirect_write`).
  - `A[0] = f()`, where the inlined `f` returns a value of unknown type, did not compile (`_bind_call_results`). The interpreter
    runs `f` now.
- **`eval` in helpers:** WP6 does not compile functions that call `eval`, since it can use variables of the caller. This gave
  `callback_returns_its_argument` a second callback. A constant expression without variables is not affected anymore.
- **Two wrong results with `frontend.function_call_regions=False`.** `wp5_escaped_arrays_test.py::test_nested_sdfg` and
  `wp5_exceptions_test.py::test_nested_program` compare both settings with one program. Before WP6, the cache ignored the option,
  so the second comparison ran the first program again. The results were already wrong at step 6:
  - A callback did not access arrays that a callback in a *nested SDFG* had received, so writes to them were lost.
    `connect_reachable_arrays` includes these calls now.
  - A nested SDFG that returns from a loop (after an exception) was inlined. Simplification then merged the last state of
    the loop body with the first one, and ran it once more. The transformations must not change (ruling 5), so such nested
    SDFGs have the existing property `no_inline`, and start a new state (`frontend_nodes.py`).

Guards: a program with callbacks, `try`, loops, `while`, lists, tuples, exceptions and replaced arrays between reads of changed
values gives the results of CPython (12 programs, three calls each, not in the repository). `test_values_as_tasklet_inputs` passes.

## Verification

- **Probes:** 418 of 497 `ok` (step 6: 408, baseline: 250). Lost list empty, 0 regressed. Nine are WP6's (including f10), and
  `lowering_core_f4_slice_clamp` is flaky. They ran on the code of the merge commit.
  More callbacks in probes that were `ok`: `conditional_import_alias` (1 to 3) and `returns_function_result_object` (3 to 4), as on
  WP6 alone.
- **`tests/python_frontend/nextgen`:** 1908 passed, 13 failed, 2 xfailed. The failures are the 13 of the base.
- **`tests/schedule_tree`, `tests/transformations/interstate`, `tests/passes`:** 1556 passed, 7 failed, the same as the base.
- **`tests/numpy` and `tests/python_frontend` without `nextgen`:** 1724 passed, 35 failed, the same tests as in step 6.
- **Classic frontend** (`DACE_frontend_use_nextgen=0`), on the merge and on `3e60bc3f9`. Files in `tests/python_frontend`:
  `assignment_statements`, `callback_autodetect`, `callee_autodetect`, `conditional_assignment`, `context_manager`,
  `default_argument`, `constant_and_keyword_args`, `fields_and_global_arrays`, `defined_names_view`, `inline_preprocessing`,
  `global_folding`, `lambda`, `nested_name_accesses`, `method`, `preparse`, `sdfg_callback_replacement`, `return_value`, `scope`,
  `sdfg_convertible`, `unroll`. The same 10 tests fail on both. `test_ctxmgr_name_clash` also failed on the merge, but only
  because `.dacecache` contained its program from a run with the new frontend. It passes in an empty directory.
- `git diff fix/base -- dace/transformation` is empty.
- Not run: `tests/codegen`.

## Tests

- No expectation was changed. New in `wp_integration_test.py`: 11 programs that compare results, arguments and the order of
  calls with CPython, for two calls each.

## TODOs

No `TODO(WP...)` is left in `dace`.

## For later steps and the maintainer

Not fixed:

- **Context managers are created while parsing:** `with Timer(3.0):` creates the object once, and all calls and iterations use
  the same one, so that effects of the constructor are **silently missing**. With `@contextlib.contextmanager`, the second
  call of the program fails (`'_GeneratorContextManager' object has no attribute 'args'`). Both also happen at step 6. The cause
  is `ContextManagerInliner._add_entries`. Calling only pure functions there is a one-line change, but turns the bodies of all
  such statements into callbacks. The alternative is a callback that creates the object when the statement starts.
- **Compilation for each call:** if a called function appends objects to a global list (`history.append(Item())`), the contents of
  the list are in the cache key, so that every call compiles again (WP6, `AnalyzedValue`). If the list is empty at first and
  contains plain values, only the second call compiles again. Results are correct.
- With `function_call_regions=False`, callbacks *in* a nested SDFG do not access arrays that the caller passed to another
  callback before, unless they are arguments of the nested SDFG (from reading the code).
- State fusion in loops that became unstructured control flow is wrong in general, see above. Other SDFGs with a return in a
  loop of a nested SDFG are still affected (not from this frontend).
- `ScalarToSymbolPromotion` creates an assignment to an array from an empty memlet between two access nodes. The schedule tree
  converter adds such memlets around nodes with side effects. New states only avoid it for the nested SDFGs above.
- From the WP6 report: the program cache has no limit unless `size` is given.
