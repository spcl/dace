# Integration, step 9: WP11 and WP10

`fix/integrated` contained WP1 to WP9 and WP14 to WP16 (`7ad3ead3a`). This step merges

1. WP11, "Python objects inside callbacks" (`32e33835e`): `f7c32ba5b`, and one fix in `8125c19d8`
2. WP10, "NumPy and scalar fidelity" (`12f053919`): `6caa8e66f`, and fixes in `d194c8b09`

## Textual conflicts

- `expected_failures.txt`, both merges: only probes that are not `ok` on the merged code keep a line. After the second merge, no
  line of WP10 or WP11 is left, and none for LAPACK or OpenBLAS.
- `call_dispatch.py` (WP10 and WP16): a universal function writes to its output argument, and otherwise to the target. Both now go
  through WP16's `assigned_target`, so that `n = np.maximum(n, A)` still reads the previous `n`. The assignment of the
  output argument to the target (WP10) comes after it, with the original expression.
- `context.py`: WP16 moved the list of C++ keywords to `common.py`. The copy is removed.
- `nextgen/__init__.py`: both the types of arguments (WP10) and the names of lists (WP11) are passed to the context.

## Semantic conflicts and defects fixed

| Packages | Problem | Fix |
| --- | --- | --- |
| WP11, WP16 | A list in an argument named `double` has the container `double_`, but WP11 looked for `double`. Callbacks received `np.float64` elements instead of Python numbers | The names of lists are translated as well |
| WP10 | If a callback used the size of a clamped slice (`f(len(A[1:n]))`, or `v.shape` in a message), it failed with `NameError: name 'Max' is not defined`, also on the WP10 branch | `Min` and `Max` are defined in callbacks |
| WP10, WP16 | A reversed view with bounds that are only known at run time (`A[1:n][::-1]`) failed in callbacks with a similar `NameError` (`pyindex` before WP10) | The bounds are converted to Python code |
| WP10 | `abs(True)` failed after lowering, and `abs(flag)` of an argument returned `True` | It is an integer, as `+flag` |

The second fix defines `Min` and `Max` only if the program has no global object with this name. Otherwise, the callback would use that
object. Ruling 21 (no clamping with `min` and `max`) will make this fix unnecessary for slices; the size of a broadcast result still
contains `Max`.

## Points of the brief

- **Objects named `log`** that receive a NumPy scalar and an array, a **class used inside `with`**, and a **nested function in a
  callback that keeps an array** have the same results and argument types as in CPython.
- **`bool_arithmetic__2`** is `ok` with the strict harness after the second merge.
- **`A.sum(dtype=np.uint8)`**, `np.sum` of an integer scalar and over an axis of size one, also with `dtype` and `keepdims`, are
  correct. The result of `B.sum(axis=1)` for a `(1, N)` array reaches a callback as a scalar instead of an array with one element.
- **`np.split`:** kept elements in a loop are correct, for a new array in each iteration, for one array that all iterations use, for
  axis 1, and in branches.
- **NumPy scalars in callbacks:** of WP10's cases, those with array elements and variables are fixed: `s * 2**30` with an `int8` element
  raises the `OverflowError`. It still does not if the scalar is an *argument* of the program.
- **WP11's three remaining cases** are unchanged: NumPy scalars as arguments, variables with both kinds of values
  (`s = 0.0; s += A[i]`), and results of other programs. The last one includes inlined functions (`r = f(A[1])`).
  WP10 made the first one easier: NumPy scalars and Python numbers no longer share a cached program.
- **`return A[:n], 1`**, which WP11 left for WP10, works.
- **`np.max` with NaN** is not fixed. The cause is the maximum in the generated reduction (the `Reduce` node and the runtime), which
  WP10 did not change, and not the replacements of ufuncs.

## Checks

Reference: 431 of 497 probes `ok`. The suite has 533 probes with `probes_integration`.

| Check | After merge 1 (`8125c19d8`) | After merge 2 (`d194c8b09`) |
| --- | --- | --- |
| Probes, strict | 488 of 533 `ok` | 524 of 533 `ok`, 0 regressed |
| Lost probes | `bool_arithmetic__2` (expected), `integer_array_assign_duplicates_last_wins` | none |
| `tests/python_frontend/nextgen` | 2416 passed, 13 failed, exactly the reference | 2488 passed, 5 failed, all in the reference |
| `tests/numpy tests/python_frontend`, new frontend | three files: 63 passed, 1 failed (in the reference) | 1727 passed, 32 failed: 31 in the reference, and one test that is changed (see below) |
| The same, classic frontend | three files: 58 passed, 2 failed (in the reference) | **only nine files**, on `738b5ab9d`: 250 passed, 2 failed (in the reference) |
| `tests/schedule_tree`, `tests/transformations/interstate`, `tests/passes` | not run | **not run** |
| `tests/codegen` | not run | **not run** |
| `git diff f8182bd4c -- dace/transformation` | empty | empty |

- `integer_array_assign_duplicates_last_wins` is a data race and was listed as `flaky`. WP10 fixes the race.
- The three files after merge 1 are `callback_autodetect_test.py`, `callback_exception_test.py` and `fstring_test.py`, the only test
  files outside of `nextgen` that WP11 or WP16 changed.
- The nine probes that are not `ok` after merge 2 all have a line in `expected_failures.txt`: five of WP12 and WP13, and four
  documented differences.
- **Callbacks after merge 1:** no probe has another number. **After merge 2**, five probes that pass before and after have more:
  `linalg_solvers__2`, `__4`, `__5`, `__6` and `__7`. `solve` and `cholesky` are callbacks because LAPACK is not installed here
  (see `wp10.md`). Two have fewer: `out_of_bounds_slice_clamps__2` and `for_else_break_in_handler`.
- **`nextgen`, after merge 2:** the eight tests `callback_settings_test.py::test_force_callbacks` of the reference pass now. The five that
  remain are in `object_receiver_test.py`.
- **New frontend, after merge 2:** `test_linalg_cholesky`, `test_linalg_inv`, `test_linalg_solve` and `test_rgf` pass now. The new
  failure is `bitwise_symbol_test.py::test_wide_constant_with_narrow_scalar`. The test is changed, and its file passes with both
  frontends (7 tests each). The directory was not run again.
- **Classic frontend, after merge 2:** `result_types`, `ufunc_support` and `reductions` in `tests/numpy`; `bitwise_symbol`,
  `callback_autodetect`, `callback_exception`, `descriptor_inference`, `registry_parity` and `fstring` in `tests/python_frontend`.

**Not run after merge 2**, because no more full suites should run on this machine: `tests/numpy` and `tests/python_frontend` with the
classic frontend, `tests/schedule_tree`, `tests/transformations/interstate`, `tests/passes` and `tests/codegen`. WP10 ran them on its
branch with the results of the reference. The final branch needs them, as WP10 changed `dace/runtime`, `dace/codegen` and
`dace/sdfg`, and both packages changed code that the classic frontend uses.

The commits after `d194c8b09` only change a test and this report.

## Tests

- New in `wp_integration_test.py`: `test_types_in_callbacks` (4 programs) and `test_numpy_rules_and_objects` (6 programs).
- Changed: `test_wide_constant_with_narrow_scalar`, which is also on `main`, expected that `(7 << 40) | v` with an `int32` element `v`
  has the type `int64`. NumPy raises an `OverflowError`. WP10 runs such statements in Python, where `v` was a Python number, so that
  the test passed on its branch. With WP11, `v` is a NumPy scalar, and the program raises the error of NumPy. The test expects this
  with the new frontend. A second test converts `v` to `np.int64` first, which is correct in all three.

## Left

Found with small programs while checking the merges. None is caused by them; the last column shows where else it fails.

| Problem | Owner | Also on |
| --- | --- | --- |
| **`w = np.array(v)` of a view (`v = A[1:4]`) returns undefined memory**, or fails with `Isolated node`. `_define_literal_ex` copies the descriptor, so that the result is a view of nothing. It should be a normal array | open | base (`wp0`), WP10, WP16 |
| **A function `def f(*args)` that is inlined with one argument** receives the argument instead of a tuple | open | base, WP16 |
| **A nested function named like a replacement** (`def sqrt(x)` in the program) is ignored, and the square root is computed. WP16 fixed this for global objects only | open | base, WP11, WP16 |
| **A declared local array** (`t: dace.float64[4] = ...`) of which a function keeps a view in a loop, and that is assigned again in the loop, is overwritten in some programs (`a = t[:2]; b = t[2:]; keep(b); t = t + 1`) | open (WP16, A3) | WP16 |
| `type(n)` of a symbolic size in an inlined function is a class of SymPy | open | base, WP16 |
| `float(len(w))` does not compile if the size contains `pyindex` | open | WP16 |
| NumPy scalars as arguments of programs, variables with both kinds of values, results of inlined functions (see above) | open (WP11) | WP11 |
| `np.max` and `np.min` with NaN | open | WP16 |

Rulings 17 to 21 are not part of this step (WP17 and WP18).

## For the maintainer

Programs that combine a narrow NumPy integer with a Python integer that does not fit now raise the `OverflowError` of NumPy, whereas
DaCe on `main` computes a wider result. This follows NumPy, but existing programs can depend on it.
