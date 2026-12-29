# Integration step 6: WP5 (callback runtime safety)

Merged `fix/wp5-callback-safety` (`5e3b98e41`, the reworked version) into `fix/integrated`, which contained WP3, WP1, WP2,
WP7, WP9 and WP8.

## Commits

- `1a0bf4b07` the merge, including the fixes and tests below
- this report

## Conflicts

| File | Resolution |
| --- | --- |
| `semantics/context.py` | WP1. WP5's `escaped_containers`, `record_escape` and `is_escaped_array` are replaced by `AliasRegistry.received`, see below. `unassigned_hints` is removed: since WP7, a hint such as `x: int` does not create a container |
| `lowering/rules/assign.py` | WP1's `_can_overwrite` instead of `_is_shared_array`. WP7's `apply_annotation_hint`, and WP5's `declarations_only`. There is one `is_declaration` now, in `type_hints.py`, which includes objects with `__descriptor__` (WP7) |
| `lowering/rules/callbacks.py` | WP7's result containers and WP5's result hints, see below. WP5's purity lists |
| `expected_failures.txt` | Without the lines that either side removed, and with WP5's new statuses. It needed no change after the probe run |

- **Arrays that callbacks receive:** `AliasRegistry` has two sets now. `escaped` contains arrays that are known to be in
  Python lists (WP2): a loop that creates one in each iteration becomes a callback. `received` contains arrays that any
  function received and may keep (WP5): a name must not overwrite them, but the loop stays compiled. One set for both would
  have turned every loop that passes a new array to a function into a callback. Views count for the arrays that they refer
  to, which resolves the `TODO(WP1)` of WP5. Functions that are known not to keep arguments (`print`, most NumPy functions)
  do not count.
- **`_keep_allocated` (`TODO(WP5)`)** is removed. The handles of WP5 keep the memory alive.
- **Type hints:** annotations of local variables only declare the type of a callback result if they are DaCe types
  (ruling 1). WP7 also used `x: float = 0` for later results. A declared variable has priority over the hint of the function
  in error messages.
- **Journal (WP3):** `received` is in the registry, so a rollback reverts it. `_merge` changed `result_hints` in place, which a
  rollback would have missed; it now records them and creates a new dictionary. `test_rollback_restores_everything` compares
  the hints, with one more program.

Read, and correct without a change: `tree_to_sdfg.py`, `treenodes.py` and `frontend_nodes.py`. The exit is only emitted when
the tree is converted, so a rolled-back statement leaves nothing behind. It follows the callback in a state of its own, so
that WP8's order of writes and WP9's `return` after a callback stay as they are.

## Semantic conflicts and defects fixed

No probe showed these. They come from reading the code, handwritten programs, and comparing the number of callbacks with
both branches:

- **Copies of returned arrays:** `own_arrays` (WP9) copied arrays in returned objects, since their memory was freed. With a
  handle, this is not necessary, and it separated the result from an array that Python kept. Memory without a handle (such as
  members of structures) is still copied.
- **Loops became callbacks:** `for ...: f(x); x = x + 1` ran in Python, but is compiled on both branches. There were two
  reasons. The check for copies before a loop included arrays that only callbacks *in* the loop receive. And the temporary
  name of the previous value (`__previous_x`) stayed bound, so that it counted as another name of the array.
- **Wrong result (also on WP5 alone):** `keep(x); for ...: g(); x = A + x`, where `g` modifies the array that `keep` stored. The
  loop used a copy of `x`. It is a callback now, see "To look at".

## Callback results with a declared type

The silent casts from step 4 are gone. `y: dace.int64 = f(2.5)`, `y: dace.int64[6] = f(A)` with fractional values,
`y = f()` after an earlier declaration, `y, z = f()`, and `-> dace.int64` of the program go through WP5's conversion and
raise a `TypeError`. For a declared scalar, `2.0` does not fit `int64` either; for arrays, floating-point values that are
integers do. Values that generated code computes are still converted, as before.

## Verification

On the merged code:

- **Probes:** 408 of 497 `ok` (step 5: 403, baseline: 250). Lost list empty, 0 regressed. The five new ones are those of WP5. No
  number of callbacks changed. `semantics_f8_callback_return_hint` is `rejected` as documented (ruling 1); `integ_check.py`
  does not list it. The exception probes, `callback_in_parallelizable_loop` and `callback_keeps_reference` also pass with
  `OMP_NUM_THREADS=4`.
- **`tests/python_frontend/nextgen`:** 1816 passed, 13 failed, 2 xfailed. The failures are the 13 of the base.
- **`tests/schedule_tree`, `tests/transformations/interstate`, `tests/passes`:** 1556 passed, 7 failed, the same as the base.
- **`tests/codegen`:** 985 passed, 92 failed, and the same 92 fail on `29f44a33b`.
- **`tests/numpy` and `tests/python_frontend` without `nextgen`:** 1724 passed, 35 failed. All 35 need BLAS, CUDA, `mpi4py` or `cupy`,
  the same number as in step 5.
- **Random programs** with functions that keep, modify or read arrays, exceptions, views, loops and inlined functions, compared
  with CPython: 360 programs. Six had differences. One is fixed (the third item above), and five are the first two defects below.
  They do not pass arrays to `keep` in loops, because of WP5's open defect. The scripts are not in the repository.
- `git diff fix/base -- dace/transformation` is empty.

The shared directories and `tests/codegen` ran before the last changes in `dace/frontend`; the others ran on the final code.

## Tests

- **No test had to be adapted to the exit on `__exception`**, apart from the 17 that WP5 changed itself.
- Changed: `test_annotation_types_later_callback_result` (WP7) is now `test_annotation_and_later_callback_result`, with a DaCe type and
  with a Python hint. `pysupport.rst` described the old rule and is updated.
- New in `wp_integration_test.py`: 11 programs with kept arrays and exceptions, one for returned objects, and four with declared
  types.

## TODOs

Resolved: `TODO(WP5)` in `rules/callbacks.py`, `TODO(WP1)` in `semantics/context.py`. No `TODO(WP...)` is left in `dace`.

## For later steps and the maintainer

Defects of WP5 that also occur on its branch alone, and are not fixed. The results are **silently wrong**:

- **Writes after the last callback are lost:** `B = A * 2; keep(B); B[0] = 5; return n`. Nothing in the program reads `B` afterwards,
  so simplification removes the write, although Python still has the array. It is correct if a later callback runs. The
  program needs an access to such arrays at its end.
- **Fused callbacks:** in `y = f(y); keep(y); y += 1`, where `f` returns a declared array type, one callback runs both functions.
  `keep` then receives the array that `f` returned, and not the one of the program. Not fusing them would be enough.
- **Arrays kept from a loop** share one buffer (the strict xfail test of WP5). The alias information does not make this fix
  small: the program has to allocate in each iteration.

To look at:

- **A loop that is a callback now:** `log(x); for ...: log(x); x = x + dt`, if `log` is not known. `log` could keep `x` and modify it in
  the loop, so a copy would be wrong. WP5 alone compiled the loop. A warning reports it, and `@dace.readonly` on the
  function avoids it. If this is too strict, remove `kept` in `_check_initial_copy`; this does not cover functions that receive
  the array itself in the loop.
- An array with the lifetime `Persistent` in a returned object is not copied anymore, so the next call overwrites it (from
  reading the code).
- Arrays on GPUs have no handle. Removing `_keep_allocated` means that they can be freed after their last use in the program,
  even if a Python object still refers to them (not tested, no GPU).
- `results.jsonl` in the root directory was committed by accident in step 1.
