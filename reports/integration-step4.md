# Integration step 4: WP9 (return lowering)

Merged `fix/wp9-return-lowering` into `fix/integrated`, which contained WP3, WP1, WP2 and WP7.

## Commits

- `22e277ef8` the merge
- `213b2be6e` returned constants are never elided; tests of WP9 together with WP1, WP2, WP3 and WP7
- this report

## Conflicts

| File | Resolution |
| --- | --- |
| `lowering/rules/returns.py` | WP9's join of all `return` statements. WP1 decides whether an inlined function returns an array that exists (`_alias_of`), so `_store_array` returns the name of the container |
| `lowering/fallback.py` | `return_objects` replaces `_fallback_return` and `_return_typed_values`, see below. The rest is WP3's |
| `canonical/exits.py` | Both changes. `_always_returns` also covers named regions and infinite loops, as `always_returns` in `returns.py` does, so that the callback of such a statement is followed by an unconditional `return` |
| `lowering/rules/calls.py` | Both changes. Results that occur twice stay separate elements (WP1) |
| `__init__.py` | Both changes. `restart` passes on `return_form` (WP9) and `interpreted` (WP3) |
| `semantics/context.py` | Both changes |
| `expected_failures.txt` | Without the lines that either side removed, and with WP9's new owners and statuses |

`semantics/inference.py` merged without a conflict, and both sides' changes work.

## WP9's state in the journal of WP3

- `ReturnForm` is an `Observed` object with the revision of the context. A discarded `return` thus does not count.
- `_store_result` tries the native form in `LoweringState.speculate`, instead of WP9's checkpoint and snapshot.
- `return_objects` runs if the entire rule fails, also because generating code failed before (`interpreted`). It must not
  compute parts natively again, as WP9's version did. One callback computes all values, with the types that WP3 knows from
  the failed attempt, and a `return` of these values is lowered like any other.
- Names of return containers are not special in `_names_with_same_type` anymore, since callbacks do not write them. The
  containers that WP9 creates for callbacks are declared instead.
- `test_rollback_restores_everything` also compares the form, with two more programs.

An inlined function that returns a Python object records that the result refers to it (WP1), so that callbacks that use
the result wait for writes to the arrays in the object.

## Semantic conflicts and defects fixed

No probe was lost in the merge. Handwritten programs showed:

- **Nested sequences** (named in WP9's report, owner WP2): `return a, (x, y)` returned an array. Lists and tuples in a
  result are now Python objects, also in inlined functions. This needs a callback.
- **Constant tuples** (`t = (1, 2); return t`) are now returned as a tuple, not as an array, and `return ()` as an empty tuple
  instead of `None`.
- **Wrong result (already on the base):** `t = [1, 2]; return t` returned freed memory from the second call on.
  `elide_return_copies` renamed the constant to the return container, which nothing then wrote. Constants are not elided now.

## Verification

- **Probes:** 386 of 497 `ok` (step 3: 327, baseline: 250). Lost list empty, 0 regressed against the baseline.
  `boolean_mask_read`, `shape_attributes` and `ufunc_out_where_kwargs`, which WP9 left to WP3 and WP10, pass now and are
  removed from `expected_failures.txt`. No other line needed a change.
- **`tests/python_frontend/nextgen`:** 1553 passed, 13 failed, 1 xfailed. The failures are the 13 of the base.
- **`tests/schedule_tree`, `tests/transformations/interstate`, `tests/passes`:** 1556 passed, 7 failed, the same as the base.
- **`tests/numpy`, and four files of `tests/python_frontend`** (return values, callees, callbacks, type statements), which WP9
  had not run completely: 998 passed, 15 failed. 14 are the CMake configuration errors in `tests/numpy` that step 1 found on
  `fix/base` as well, and `test_gpu_callback` needs `cupy`.
- **Random programs** with several `return` statements of different types, aliases, lists, callbacks, loops and `try`,
  compared with CPython: 400 programs on the final code without a difference. Earlier runs over about 210 other programs
  found nested empty tuples in a constant list (fixed) and the two older defects below. The script is not in the
  repository.
- `git diff fix/base -- dace/transformation` is empty.

Probes that were `ok` in step 3 and have more callbacks: `mixed_basic_advanced_axis_order` (0 to 3) and `swap_and_unpack` (0 to
1) return shapes or lists in a tuple, which were arrays before. `nan_inf_semantics` and `integer_array_div_by_zero` (1 to 2)
as on WP9 alone.

New tests: 17 programs in `wp_integration_test.py`, whose results also must have the same Python type, except that lists of
constants are arrays.

## TODOs

- Resolved: `TODO(WP9)` in `rules/callbacks.py` (`_names_with_same_type`).
- Left: `TODO(WP5)` in `rules/callbacks.py` (`_keep_allocated`), `TODO(WP8)` in `canonical/passes.py` (`_hoist_calls_in_index`).

## For later steps and the maintainer

Defects that are not from the merge, and are not fixed:

- **Wrong result, also on the base:** `l = [1, 3]; n = len(l); n = n + A[5]` computes `0 + A[5]`. The number `len(l)` is never
  stored in the container of `n`, which the next statement reads (WP7).
- **Silent casts of callback results:** `y: dace.int64[6] = f(A)` with floating-point values truncates them, and
  `y: dace.int64 = f(2.5)` stores garbage. Results that a type hint of the program declares (`-> dace.int64`) are now
  truncated in the same way. Ruling 1 asks for a `TypeError` for hints of callbacks (WP5 or WP11).
- **`Missing program argument "i"`:** as in step 3. The merge does not change it (two random programs, both also rejected
  before the merge; a third was rejected for its `return` before).

Decisions to look at:

- A tuple in a tuple needs a callback. Containers for nested results would avoid it.
- Lists of constants are still returned as arrays, and `return [a, b]` as a tuple of results.
- If generating code fails for one of several `return` statements with the same type, all of them return a Python object, as
  WP3 cannot tell whether the known type is from this statement.
