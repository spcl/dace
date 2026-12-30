# Integration, step 10: WP18, WP12, WP17 and WP13

The last step. `fix/integrated` contained WP1 to WP11 and WP14 to WP16 (`ac1f464c9`). This step merges

1. WP18, lists and tuples with mixed types (`6057c5774`): `f263b7ea8`
2. WP12, write-conflict resolution (`2cb035168`): `011f945d4`, and fixes in `9d561af21` and `c1b18bd16`
3. WP17, powers, updates and slice bounds (`8fdf1c83e`): `59cbee0b2`, and fixes in `17fde6086`
4. WP13, legacy syntax (`59b4c1466`): `c5ffd3088`, and a fix in `fd6f6d40c`

WP13 was finished when it was merged. Its head is one commit after the one in the brief, which only changes its report.

The merges were prepared in a second worktree while the probes ran, and `fix/integrated` was moved forward to each step before
its probe run. No history was rewritten.

## Merge 1: WP18

- **Textual conflicts:** none.
- **Semantic conflicts:** none. List and tuple arguments (one type, mixed numbers, with a hint, with a `Union` hint, optional) in an
  argument named `double` have the results of CPython, and callbacks receive Python numbers. In mixed lists that become arrays,
  the elements have the common type (`1` is `1.0`), as ruling 18 permits.
- **Probes:** 524 of 533 ok, 0 changed against step 9, none lost.

## Merge 2: WP12

- **Textual conflicts:** `nextgen/__init__.py` (the names of arguments of WP11, and `resolve_write_conflicts` of WP12: both),
  `expected_failures.txt`.
- **Semantic conflicts:**

| Packages | Problem | Fix |
| --- | --- | --- |
| WP10, WP12 | WP12 removed `//`, `**`, `<<` and `>>` from the table of conflict resolutions, which WP10 also used for updates of masks and indices. `A[mask] //= 2` became a callback, and `A[idx] //= 2.5` of an integer array no longer raised an error, but stored truncated values | These updates have their own table, which also contains `%`. `A[mask] %= x` no longer needs a callback |
| WP12's note | `A.flat[10:15][0:2] += 5` changed `A`, and so did `w = A.flat[3:6]; w[0] = 1` | A slice of `A.flat` is a copy |

- The second fix changes two tests: `chained_target_test.py`, and `tests/numpy/advanced_indexing_test.py::test_aug_implicit_attribute`,
  which is on `main` and expected DaCe's behaviour with a `FIXME`. It expects the result of NumPy with the new frontend, and is
  unchanged with the classic one.
- **Probes:** 525 of 533 ok, none lost. The two probes of WP12 are fixed. `non_frontend_f6_exception_in_map` is `flaky` (a documented
  difference) and was wrong this time.

## Merge 3: WP17

- **Textual conflicts:** `expected_failures.txt`.
- **Semantic conflicts and defects:**

| Packages | Problem | Fix |
| --- | --- | --- |
| WP10, WP12 | `A[idx] //= v[i]` in a map ran in parallel without a warning, although iterations update the same elements. WP12 did not see that the new value depends on `A`, because another map in the same scope computes it. The frontend used an (order-dependent) conflict resolution before WP12 | `_self_reads` in `write_conflict_resolution.py` follows values of other maps in the scope (2 lines). The map runs sequentially, with a warning |
| WP17 | `np.minimum.at`, `maximum.at`, `logical_and.at` and `logical_or.at` converted the values to the type of the array before the comparison (`200` is `-56` in an `int8` array) | Callback if the array cannot represent the values. Rounding to `float32` is allowed for minimum and maximum |
| WP16, WP17 | `np.mean(A[1:n])`, `float(len(A[1:n]))` and `int(len(...))` did not compile, because the code of the tasklet contains `pyindex`. This was already so in step 9, but ruling 21 uses `pyindex` for every bound that is not proven | The runtime has a function `pyindex` (`dace/math.h`) |

- **`ufunc.at` with WP12's rules** (43 programs of WP12, and new tests): only the nine order-independent functions are native. Other
  updates, resets or reads of the array in the same map make the map sequential, and `np.add.at` alone stays parallel. `subtract.at`
  and `floor_divide.at` are callbacks.
- **Callbacks with `pyindex`:** sizes, shapes, reversed views and negative steps work, for positive and negative bounds. The
  definitions of `Min` and `Max` in callbacks stay, since the size of a broadcast result contains `Max`; nothing else served the clamps.
  Two tests of step 9 read past the end of an array and now use bounds that are in range.
- **Ruling 19:** `True ** 2`, `(-2) ** 3`, `2 ** n`, `A ** 2`, `A ** B`, `abs()` of Booleans, and reductions of powers agree with it.
- **Probes:** 523 of 533 ok. Lost: `runtime_slice_bounds_clamp` and `lowering_core_f4_slice_clamp`, the two of ruling 21. `add_at_duplicates`
  needs no callback instead of one.

## Merge 4: WP13

- **Textual conflicts:** the imports in `rules/callbacks.py`.
- **Defect of WP13:** a memlet between two containers with conflict resolution in a map (`A >> B(1, lambda x, y: x + y)[:]`) overwrote
  `B` instead of adding to it, also on WP13's branch. The conversion to an SDFG inserts a transient and dropped the function. One line
  in `tree_to_sdfg.py` keeps it.
- The probe `toplevel_frontend_f9_legacy_shift_statement` does not exist, in the suite or in the review. The probes for this syntax are
  `tests_f1_array_shift` and `tests_f1_stream_shift`: both are ok without callbacks, which is the native support that WP13 chose.
- Memlets in loops, branches, `try`, with run-time bounds, index arrays and conversions, for objects with their own `<<`, and next to
  other updates in a map give the expected results.
- **Probes:** 526 of 533 ok. Lost: only the two of ruling 21. The three probes of WP13 are fixed.

The seven probes that are not ok are the seven lines of `expected_failures.txt`, all with owner `none`.

`scatter_duplicates_last_wins`, `integer_array_assign_duplicates_last_wins` and `add_at_duplicates` passed ten of ten runs after merge 3
and after merge 4.

## Callback comparison (`f8182bd4c` with the final code)

- More callbacks, both pass: `linalg_solvers__2`, `__4`, `__5`, `__6`, `__7` (LAPACK is not installed here).
- More callbacks, the reference is not ok: `int8_wraparound`, `int8_wraparound__3`, `out_of_bounds_read`, `out_of_bounds_write`. All are
  correct now, and come from WP10.
- Fewer: `out_of_bounds_slice_clamps__2`, `add_at_duplicates`, `for_else_break_in_handler`, `tests_f1_array_shift`.

`git diff f8182bd4c -- dace/transformation` contains only `passes/write_conflict_resolution.py`.

## Tests that ran

| Tests | Code | Result |
| --- | --- | --- |
| Files of WP18 | `f263b7ea8` | 108 passed |
| Files of WP12, and `wp10_numpy_fidelity_test.py` | `011f945d4`; the first fix was made while they ran | 209 passed |
| Files of WP17 and WP12, `wp_integration_test.py` | `59cbee0b2` and fixes, before the commit | 407 passed, 2 failed: the two tests that read past the end. Changed; the file passes (127) |
| Files of WP13, WP12's programs, `wp_integration_test.py`, `callback_autodetect_test.py` | `c5ffd3088`; the last fix was made while they ran | 269 passed, 12 failed: 11 need a GPU, `cupy` or CUDA, and `sve/application_filter_test.py::test_filter` is in the reference |
| Files of WP10, WP11, WP17, WP18, `map_writes`, `chained_target`, `write_conflict_resolution` | `fd6f6d40c` | 244 passed |
| Files of WP13 and WP12, `stream_method`, `wp_integration`, `schedule_tree/to_sdfg` | `fd6f6d40c` | 297 passed |
| Classic frontend: `result_types`, `callback_autodetect`, `transients`, `union_type_hints` and WP13's file | `c5ffd3088` and the last fix | 123 passed, 3 failed: tests of WP13 that are only for the new frontend |

**Not run**, as the brief asks: the full directories `tests/python_frontend/nextgen`, `tests/numpy`, `tests/python_frontend`,
`tests/schedule_tree`, `tests/transformations`, `tests/passes` and `tests/codegen`. This step changed shared code (`dace/runtime/include/dace/math.h`,
`tree_to_sdfg.py`, `write_conflict_resolution.py`), so the final run needs all of them. The two tests of
`constant_propagation_on_cloudsc_test.py` were not run here. On the branches, the system killed their compiler for lack of memory when other jobs ran.

New tests, all in `wp_integration_test.py`: `test_sequence_arguments`, `test_updates_with_ordered_operators`,
`test_type_of_update_with_ordered_operator`, `test_updates_at_indices_in_map`, `test_updates_with_values_of_wider_type`,
`test_memlets_between_containers`.

## Left

| Problem | Owner | Also on |
| --- | --- | --- |
| `return np.zeros(2 ** n)` and `return np.zeros(1 << n)` do not compile for an argument `n`, even with `assert n >= 0`: the bound of the OpenMP loop is `ceil(...)`, a floating-point number. `differences.rst` recommends this form | open | step 9, WP17 |
| `np.minimum.at` and `np.maximum.at` ignore NaN, as `np.min` and `np.max` do | open | WP17, WP16 |
| `v = A.flat; w = v[1:3]; w[0] = 1` still changes `A`: only a slice of `A.flat` itself is a copy | open | step 9 |
| `A[i, idx] //= v` in a map warns about a write conflict, although `i` separates the iterations. Only the map over `idx` becomes sequential | open | new |
| `2 ** abs(n)` is a floating-point number: the sign of `abs(n)` is not used as a proof | open | WP17 |
| `b ** 2` of a Boolean array is `int64` instead of `int8` | open | step 9, WP17 |
| `B[:] = A[0:4]` with eight elements in `B` reads past the slice; a `with dace.tasklet:` block in `try` fails; a memlet between two scalars in a callback does nothing | open | WP13's report |
| The list in `integration-step9.md`, except for `float(len(w))`, which is fixed | open | |

## Questions for the maintainer

1. WP18: Should `Optional[float]` and `Optional[int]` arguments be Python objects, at the cost of callbacks, or stay numbers?
2. WP12: Is it acceptable that a parallel sum of floating-point numbers differs from the Python loop in the last bits?
3. WP17: Is "nonnegative" in ruling 19 a condition on the exponent only, as implemented?
4. WP17: Is it acceptable that `np.zeros(2 ** n)` fails without `assert n >= 0`?
5. WP17: Slices past the end of an array, such as the incomplete last block of `for i in range(0, N, k): A[i:i+k] = ...`, are valid
   Python, but write out of bounds without a warning. Is this acceptable?
6. WP17: Should `A **= n` of an integer array with `n` of unknown sign be an error instead of truncating?
7. WP13: Are the intended changes for existing users acceptable? They are listed in `wp13.md`. The most important one: `argmin` and
   `argmax` return `int64`, so that SDFGs that are called with an `int32` buffer write past its end.
8. This step: `main` has a test that expects `A.flat[10:15][0:2] += 5` to change `A`. Is it right to follow NumPy in the new frontend?
