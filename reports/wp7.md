# WP7: Flow-sensitive facts inside a function

Started from `16242854f` (`fix/base`).

## Commits

- Compute facts about names from one summary of all definitions (rules 1, 2)
- Merge symbols by value, and treat assigned parameters and globals as local variables (rules 3, 4)
- Hints do not cast, callback results have their own containers, None tests of objects run in Python, replacements match
  the callee (rules 4 to 8)
- Update the test of a callback result with another size, and the documentation of annotations (`pysupport.rst`)
- A probe of WP3 passes without its merge; this report

## Target design

| Rule | State | What was built |
| --- | --- | --- |
| 1. One definition summary | done | `summarize_definitions` in `canonical/name_flow.py`; `NameFacts`/`name_facts` in `semantics/context.py` replace the four pre-analyses. It sees opaque statements, tasklets, consume scopes and named regions. The four old attribute names remain as read-only properties. |
| 2. Invalidate on opaque writes | done | `ProgramContext.record_value`, called by assignments, callbacks and explicit tasklets. `defined_view` ignores constants of names that were rebound. `branch_facts.assume` also considers names that opaque statements write. |
| 3. Merges compare meaning | done | `same_meaning` compares symbols, and constants by type and value. `joins.store_value` puts a symbol or number into a scalar, also at the end of a loop iteration. Names that nothing reads after the branches are not merged. |
| 4. None-ness | done | Unknown for Python objects; the interpreter evaluates it. `x = A is None` in other expressions is a callback instead of an error. A name that is None on one path and a number on another becomes a Python object through a callback for the chain, not a native optional. |
| 5. Hints | done | Only DaCe types (and objects with `__descriptor__`) declare a container. Others give a warning if they do not fit. |
| 6. Callback results | done | `_replace_container` in `rules/callbacks.py`. A container is kept only if it is declared, inferred for the same statement, a `pyobject`, or if all values in the statement have its type (`_names_with_same_type`). |
| 7. Replacements | done | An unqualified built-in replacement is used only if the callee is the function of Python, `math`, `numpy` or DaCe with this name, or unknown. |
| 8. Cycle guard | done, elsewhere | See below. |

## Where the plan was wrong or incomplete

- **`optional_argument`, `optional_rebound_under_none_test`.** The cause is not `none_tests.py`. `GlobalResolver` in
  `preprocessing.py` replaces a constant parameter (None, or an omitted default value) by its value everywhere, except in
  the block that assigns it. The same defect gave silent wrong results for ordinary programs:
  `def f(a, n=3): n = n + 1; return n + a` returned 2 for `a = 1` (CPython: 5), and a local variable with the name of a
  global one, assigned in both branches of an `if`, returned the global. Now `_remove_assigned_names` and
  `_assign_initial_values` make each assigned name local, and assign the constant at the start. Only the new frontend
  does this; the classic one is unchanged.
- **Cycle guard.** `_infer_name` does not recurse; the consumers of a `StaticSequence` do. `bind_static` therefore rejects
  a sequence that would contain itself (`UnsupportedFeatureError`), and `x = [x, x]` renames the previous `x`.

## Probes

Fixed: `scalar_assigned_inside_try`, `none_test_joined_over_branches`, `optional_rebound_under_none_test`,
`optional_argument`, `annotation_is_not_a_cast`, `callback_result_keeps_its_type_reviewer`, `rebinding_types`,
`rebinding_types__0`, `rebinding_types__1`, `semantics_f8_local_hint`, `semantics_f12_cmath_sqrt`,
`lowering_rules_f4_callback_result_array`. These are all lines of WP7; none is left in `expected_failures.txt`.

`lowering_rules_f6_break_in_fallback_if` (WP3) passes too, because its arrays of different shapes are not used after the
branches and no longer have to be merged. The defect behind it, a `break` in a fallback, still exists.

Full run of all 497 probes (`-j 1 --timeout 300 --compare baseline.jsonl`): 263 ok (baseline 250), 15 changed, 0
regressed.

Changed callback counts of other probes:

- `short_circuit_skips_callbacks` (ok, 4 to 10): each chain such as `value = A[0] > 5; if value: value = f() > 0` runs in
  Python, as the type of `f()` is not known. Its result was stored in the old Boolean container; it is an object now, so
  copies of it and `bool(...)` are callbacks as well.
- `for_else_break_in_handler` (still wrong, not owned by WP7; 1 to 2).
- `callback_result_keeps_its_type_reviewer`, `lowering_rules_f4_callback_result_array`, `rebinding_types*` and
  `semantics_f12_cmath_sqrt` need more callbacks for the correct result.

## Tests

- New: `tests/python_frontend/nextgen/wp7_flow_facts_test.py` (40 tests against CPython).
- Changed, because CPython agrees with the new behaviour: `numpy_style_programs_test.py`
  (`test_callback_result_with_wrong_size` expected a `ValueError` for valid Python; it now has a declared type, and
  `test_callback_result_with_another_size` is new), and `control_flow_semantics_test.py` (the text of the warning about
  `x: int = a[0] / 2`, which is no longer converted).

Verification:

- `tests/python_frontend/nextgen` without `differential`, once in full on `2ad44d2b1`: 1300 passed, 14 failed. 8 need
  BLAS for CMake (`test_force_callbacks`), 5 need `mpi4py` (`object_receiver_test.py`), and one was
  `test_callback_result_with_wrong_size`, changed as described above; that file passes since. The frontend code has not
  changed after this run.
- 22 other files of `tests/python_frontend` (default arguments, callbacks, optional arrays, global folding, methods,
  loops, unrolling, program cache, ...): 321 passed, 1 failed (`test_gpu_callback` needs `cupy`).
- Not run: `tests/numpy`, the remaining files of `tests/python_frontend`, `probe_test.py`, and baseline runs of the
  failing tests (their messages name the missing package or library).

## Files outside the ownership of WP7

- `dace/frontend/python/preprocessing.py` (WP4, WP6): two helper functions and two calls in `preprocess_dace_program`.
- `lowering/mechanisms/loop_carried.py` (WP3): `_write_back` stores symbols and numbers.
- `semantics/context.py`: `bind_static` (WP2 may replace the guard) and `inline_scope` (one attribute instead of four).
- `lowering/registry.py` (WP3): `typed_targets`, saved and restored in `lower_statement`.
- `lowering/rules/assign.py`: the call of `bind_static` (WP2). `prepare_name_target` (WP1) is unchanged; its two callers
  record the container in `typed_targets`.
- `lowering/replacement_calls.py`, `rules/dataflow_explicit.py`, `fallback.py` (category `null-test`).

## Decisions

- An annotation of a name also types later callback results of that name (`x: float = 0` ... `x, y = f()`). A value that
  does not fit is converted by ctypes and can still be wrong; checking it is WP5 (`semantics_f8_callback_return_hint`).
- `return` containers keep the old behaviour in callbacks (`TODO(WP9)`), as another type would be rejected there.
- A callback result that replaces an existing container is not marked as an untyped call result, so slicing it becomes a
  callback instead of the error for untyped results.
- Names bound by `import` statements that remain in the program are not made local (WP6).

## What remains

- A callback result without a hint that a loop carries (`x = 0.0`, then `x = f(x)` in the loop) makes the whole loop a
  callback, as `loop_carried` has no container for a number and an object. It was compiled before, with a possibly wrong
  type. An `x: float` hint keeps the loop native.
- A program that returns a number on one path and an object on another is still rejected (WP9). This now also concerns an
  optional parameter that a branch may assign; the result was wrong before.
- `symbolic_scalar_values` is not part of `snapshot`/`restore`, so a discarded attempt can leave an entry. All later writes
  replace it. WP3 should include it in its transaction.
