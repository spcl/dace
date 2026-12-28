# WP9: Return lowering

Started from `16242854f` (`fix/base`, after WP0).

## Commits

- `352b60855` Return lowering: join all return statements, and return other values as Python objects
- `ee40d3412` Infer attributes of NumPy type objects, and allow nested SDFGs to use some of the results
- `10c46abbf` Test return lowering against CPython, and document it
- `198b230da` Tests: masked selections can be returned
- `Return without a condition after statements that always return` (`canonical/exits.py`)
- This report, and the updated `expected_failures.txt`

## Target design

1. **The returned value is a join: done.** `semantics/return_form.py` (`ReturnForm`) records the number and kind of
   values, and which positions are Python objects. `add_missing_return` adds the implicit `return None`. If a later
   `return` disagrees with one that was already stored natively, `build_schedule_tree` lowers the program again with the
   form it found out. This is the way that run-time sizes already restarted lowering.
2. **One type and shape on all paths stays native: done.** Numbers of different types still use their common type, as
   before (`return 1` and `return 2.5`).
3. **Anything else is a Python object: done.** The program computes the value natively if it can, and a callback only
   creates the object. `None` needs no callback in the program itself (a null pointer in an object array is `None`).
4. **Tuples element by element: done.** Another length, or a list instead of a tuple, makes the whole result one object.
5. **One set of return containers: partial.** `extract_exits` keeps its private variables, because the value has to
   leave the callback before the program can return. Their type no longer matters: they are Python objects that take part
   in the join like any other value. Type hints of tuples now apply to each element, and are ignored if a path in the
   statement returns None.
6. **Inlined callees: done, but in another way.** If the `return` statements of a callee disagree, the whole call becomes
   a callback with a Python object as its result. The callee is not lowered again with widened results, so its other
   statements are not compiled in this case.

## The causes in the plan

- *Object attributes, mixed tuples:* the validation messages had one more cause than the plan names. If one element of a
  tuple had no native form, `dispatch.lower_computation` ran the fallback for the entire `return` statement in the middle
  of lowering the tuple, so containers were created twice or with other names. Each element now has its own fallback.
- *Objects that contain local arrays (not in the plan):* `b = np.zeros(1000); return {"b": b}` returned freed memory at
  the baseline (observed: other values after the call). `own_returned_arrays` copies such arrays before the program ends.
  It runs in the preceding callback if possible, and only if a callback receives a local array.
- *Type hints:* `-> dace.float64` with a value that only Python knows is now converted in a callback. Without the hint it
  is an object.

## Decisions

- A scalar that is returned as an object is a Python number, not an array with one element (`differences.rst`).
- `no_callbacks=True` now rejects programs with a missing `return`, which only caused a warning before.
- A type hint does not prevent an object: `-> dace.float64` on a path that falls through returns `None`.
- `a.dtype.name`, `.kind`, `.itemsize` and similar are inferred at compile time from the NumPy type. DaCe type objects do
  not have these attributes, which blocked several of the acceptance probes. No package in the plan owns this.
- Arrays in the attributes of a returned object (`return Obj(local_array)`) are not copied, and still refer to freed
  memory. This is documented in `differences.rst`, and belongs to WP5 or WP11.

## Files outside the ownership of WP9

- `dace/sdfg/validation.py`: only the outermost SDFG needs consecutive names of tuple results.
- `dace/sdfg/analysis/schedule_tree/treenodes.py`: `own_arrays`, which is available to every synthesized callback.
- `semantics/inference.py` (WP7): attributes of NumPy type objects.
- `semantics/context.py`: the field `return_form`.
- `lowering/rules/calls.py`: callback for callees that disagree; `return None` counts as no value.
- `lowering/fallback.py` (WP3): `_fallback_return` was replaced by `return_objects` in `rules/returns.py`.

## Tests

New: `tests/python_frontend/nextgen/wp9_return_lowering_test.py` (37 programs compared with CPython, each called three
times, and four tests of structure and loading from a file).

These tests expected an error for a program that now returns the result of CPython. They now compare the result:
`test_index_boolarr_rhs`, `test_returning_a_data_dependent_shape`, `test_return_arrays_of_different_types`,
`test_returning_a_mask_gather`, three tests in `advanced_index_lowering_test.py`, and `boolean_selection` in
`classic_differences_test.py`.

## Verification

- Full probe run, `--compare baseline.jsonl -j 1`: 497 probes, 57 fixed, 0 regressed. One of the 57 is the flaky
  `integer_array_assign_duplicates_last_wins`. `canonical/exits.py` changed after about 190 probes (return without a
  condition after a `try` that always returns). The five earlier probes that contain `try` and `return` ran again, with
  the same status as before.
- `tests/python_frontend/nextgen` without `differential` ran once, before the tests above were changed and before the
  last commits: 37 failed, 1237 passed. The files with failures ran again. What is left:
  - `callback_settings_test.py::test_force_callbacks` (8): BLAS is not installed here.
  - `object_receiver_test.py` (5): `mpi4py` is not installed here.
  - Tests that expected an error for valid Python, which were changed (see "Tests"), and most of `gap_closure_test.py`,
    which was edited during the run and passes now.
- Not run: the full directory on the final commit, all of
  `tests/numpy`, all of `tests/python_frontend`, and `tests/passes`.
- `return_value_test`, `callee_autodetect_test`, `callback_autodetect_test`, `type_statement_test`,
  `tests/numpy/advanced_indexing_test.py` and `tests/schedule_tree`: 694 passed, 2 failed (no `nvcc`). This run was also
  before the last change of `exits.py`.
- `wp9_return_lowering_test.py`, and `boolean_selection` in `classic_differences_test.py`, pass on the final code.

## Probes

Fixed: `return_none_or_array`, `return_none_paths`, `boolean_mask_read__0`, `canonical_pipeline_f8_return_in_try`, and of
the whole probes in the acceptance list all except `zero_dim_and_numpy_scalars`. Also `boolean_mask_2d_and_where`,
`concatenate_stack_dynamic`, `runtime_sized_creation`, and 35 other split probes. No probe fails with the three messages of
return lowering anymore.

Still failing, for a reason outside of return lowering (owners were changed in `expected_failures.txt`):

| Probe | Now | Reason | Owner |
| --- | --- | --- | --- |
| `zero_dim_and_numpy_scalars`, `__6` | wrong | `k * 2**30` has the type int64 instead of int32 | WP10 |
| `int8_wraparound`, `__3` | wrong | `A + 200` for int8 does not raise an `OverflowError` | WP10 |
| `reduction_result_dtypes` | wrong | `sum(dtype=...)` ignores the type | WP10 |
| `boolean_mask_keeps_rank` | wrong | `A[m]` loses a dimension of size 1 | WP10 |
| `shape_attributes` | rejected | C++ error in `B[0].shape == (m, )` | WP10 |
| `scalar_extraction_types`, `__0` | rejected, wrong | Callbacks receive Python numbers instead of NumPy scalars | WP11 |
| `slices_and_objects`, `__4` | rejected, wrong | Slice of a Python object; a `slice` is passed as a tuple | WP11 |
| `class_instances`, `__0`, `__1`, `__3`, `__6` | rejected | `Vec.__init__` is called without arguments | WP11 |
| `boolean_mask_read` | rejected | `A[~m].shape[0]` has an unknown size (`?`) | WP3 |
| `ufunc_out_where_kwargs` | rejected | Map without parameters, as in `__3` | WP3 |

Eight of these were `rejected` or `exc-mismatch` and are now `wrong`: the error of return lowering hid a wrong value that
the program computes.

## Callback counts

Two probes that were `ok` need one more callback (1 to 2): `nan_inf_semantics` and `integer_array_div_by_zero`. Both
return a tuple inside `with np.errstate(...)`. A context manager can suppress an exception, after which the function
returns None. The result can thus be a tuple or None, which is one object. Before, this path returned a tuple of None.

## Found, but not fixed

- `with contextlib.suppress(ZeroDivisionError): ... raise ZeroDivisionError` raises the exception: the `with` statement is
  lowered to calls of `__enter__` and `__exit__` that do not see it (WP8 or WP4).
- `a[:n]` with `n` larger than the array returns an array of size `n` (WP10, already in the plan).
- A nested tuple of numbers in a result (`return a, (x, y)`) is an array instead of a tuple, as before (WP2).

## Open questions for the maintainer

- Is an object the right result for `with np.errstate(...): return x` at the end of a program with a type hint? It is
  correct if an exception is suppressed, but the caller receives a Python number instead of an array.
