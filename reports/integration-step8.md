# Integration step 8: WP4 (function-level fallback)

Merged `fix/wp4-function-fallback` (`362f3a5c9`, the reworked version) into `fix/integrated`, which contained WP3, WP1, WP2,
WP7, WP9, WP8, WP5 and WP6. This was the last step.

## Commits

- `974703c89` the merge, including the fixes and tests below
- this report

## Conflicts

| File | Resolution |
| --- | --- |
| `parser.py` | `_Attempt` (WP4) also replaces the `started` event of WP3, see "Levels". `_failures` next to WP6's cache |
| `lowering/rules/calls.py` | WP3's transactions, see "Levels". WP4's checkpoint and its `TODO(WP3)` are removed |
| `lowering/rules/callbacks.py` | WP2's `_create_modified_lists`. `_replace_list_by_object` of WP4 (`TODO(WP2)`) and its helpers are removed |
| `lowering/rules/assign.py` | Both changes, without `_is_slice_of_object` of WP4, which WP2 covers |
| `canonical/passes.py` | WP8's `_name_target_parts`. `_name_called_indices` of WP4 (`TODO(WP8)`) and `_check_declarations` are removed |
| `canonical/cpa.py`, `call_dispatch.py`, `dataflow_explicit.py` | Both changes. Wrong uses are a `DaceUsageError` |
| `preprocessing.py` | Both changes. The code of WP4 evaluates expressions with WP6's `evaluate`, which only calls pure functions |
| `rebound_values.py` | WP6's logic. Numbers that the program itself assigns are read without a fixed type (WP4) |
| `tests/conftest.py`, `run_probes.py`, `harness.py` | The environment variable of WP3, with WP4's meaning: strict, unless `--fallback` is given |
| `python_semantics_test.py` | The integrated version |
| `expected_failures.txt` | Without the lines that either side removed. Six lines were added, see "Verification" |

- **Outer variables:** the dictionary of the module, the cells and the class of shared variables are entries of WP6's
  `Namespace.kept`, so that cached programs find them.
- **`dace.compiletime` parameters:** WP7 makes parameters that the program assigns local variables, so the usage error of WP4
  was never raised. Preprocessing checks this first now.

## Levels

1. **Statement and region (WP3).** An error of one statement is reverted by the journal, and the statement becomes a callback.
2. **Called function (WP4).** If the body cannot be lowered, `_inline_nested_call` raises an `UnsupportedFeatureError` with the
   reason. The attempt of the *calling* statement discards the code and creates the callback. There is only one place that
   reverts code, and the error is handled once.
3. **Late failures (WP3).** The program is parsed again with a callback for the responsible statement.
4. **Whole program (WP4).** Only if none of these helps, and only before the program or a hook runs. An exception in a
   callback is raised, and the function does not run again (`test_program_does_not_run_twice`).

`speculate` never catches `DaceUsageError`, even if a rule names `DaceSyntaxError` as unsupported (`raise` statements did). All
77 usage tests pass.

## Semantic conflicts and defects fixed

- **`self.count += self.next()`** (WP4, WP6 and WP8), if `next` changes `count`: the attribute was read after the call. WP8's
  rule did not apply, as it took attributes of objects outside of the program for constant. Naming the old value first was
  not enough, since inference then used the value from parse time. The interpreter reads the value first now. The same
  applies to `values[0] += f()` for a list of such an object.
- **Methods that cannot be inlined:** the callback contained `self.method(...)`, which is the compiled program. It was compiled
  again, failed again, and warned a second time; in strict mode, the call failed. The callback uses the original function
  now, as it did for functions. The first version of this fix passed `self` twice to methods such as `random.randint`,
  which the probe `time_and_random_are_live` found.

## Verification

- **Probes, strict** (at `974703c89`): 431 of 497 `ok` (step 7: 418, baseline: 250), 0 regressed against the baseline. All 20
  remaining probes of WP4 are `ok`. No probe that was `ok` before and still is has another number of callbacks.
- **The lost list is not empty.** It has five probes, and `ufunc_out_where_kwargs` changed for the same reason:

  | Probe | Error in strict mode |
  | --- | --- |
  | `matmul_dot_einsum`, `matmul_dot_einsum__9` | No OpenBLAS on this machine |
  | `linalg_solvers__0` | Validation of the `solve` node: `list index out of range` |
  | `lowering_mechanisms_f6_size_one_axis` | Invalid subscript in a tasklet (WP10) |
  | `ufunc_out_where_kwargs`, `ufunc_out_where_kwargs__3` | Map without parameters (WP10) |

  The cause is the mode and not the merge. Steps 1 to 7 ran the probes with `strict_fallback=0`, which allows the late retries
  of WP3 (level 3); strict mode does not. The code of step 7 (`61dad0afc`) rejects the five listed probes with the same errors
  in strict mode. On the merged code, all six are `ok` with `--fallback`, by a callback for one statement, without the
  whole-program fallback. They are in `expected_failures.txt` with a note.
- **`tests/python_frontend/nextgen`:** 2035 passed, 13 failed, 2 xfailed. The failures are the 13 of the base. This ran on the code
  of the merge commit, except for the description of an option in `config_schema.yml`.
- **`tests/schedule_tree`, `tests/transformations/interstate`, `tests/passes`:** 1556 passed, 7 failed, the same as the base.
- **`tests/numpy` and `tests/python_frontend` without `nextgen`:** 1724 passed, 35 failed, the same tests as in step 7.
- **Classic frontend**, the 20 files of step 7: 305 passed, 10 failed. These are the tests that failed before the merge of step 7
  as well.
- **24 handwritten programs** with global and nonlocal variables, attributes, generators, lists, aliases, exceptions and loops,
  two calls each with changed values in between, compared with CPython: no difference, in strict mode and without it. None
  of them used the whole-program fallback.
- `git diff fix/base -- dace/transformation` is empty.
- Not run: `tests/codegen`.

## What the whole-program fallback hides

Of the 32 probes that are rejected in strict mode, 12 are `ok` with `--fallback`. Six of them are those above. The other six
only pass because Python runs the entire program: `out_of_bounds_slice_clamps`, `__0` and `__1` (WP10), and `linalg_solvers`,
`__1` and `__3` (no LAPACK). The other 20 fail while the program runs, where no fallback is possible.

These known defects are **silently wrong in both modes**, so no fallback helps:

- `n = len(l); n = n + A[5]`.
- `with Timer(3.0):` creates its object while parsing.
- Writes to an array after the last callback that could see them, and arrays that Python keeps from a loop (WP5).

Small programs for `Missing program argument "i"`, `Isolated node` and the loop variable that does not compile passed in both
modes. I did not reproduce the original programs, so this does not show that the defects are gone.

## Tests changed

- `wp4_function_fallback_test.py::test_callee_that_cannot_be_inlined`: the function in it is compiled now. It uses a method that
  creates an attribute, and checks that there is one warning and one call.
- `wp4_usage_errors_test.py`: a message (WP6), and `test_invalid_cpp_falls_back`, since WP3 renames variables that are C++ keywords.
  The test uses a parameter with such a name, which still does not compile.
- New: 12 programs in `wp_integration_test.py` (`test_outer_variables`).

## TODOs

Resolved: `TODO(WP2)`, `TODO(WP3)` (two) and `TODO(WP8)` of WP4. No `TODO(WP...)` is left in `dace` or `tests`.

## For the maintainer

- **Late retries in strict mode** (an open question of WP3): should strict mode allow them? The six probes would pass, but tests
  would no longer show such defects, and some of the tests that need BLAS would pass without it.
- A parameter whose name is a C++ keyword (`double`) does not compile, so that Python runs the entire program.
- If a program is parsed again after a late failure, its warnings are created twice. Python shows them once by default.
- From WP4: a remembered failure is not retried if a global variable changes such that the program would compile.
- Programs whose callbacks append to a global list still compile again (WP6, see step 7).
