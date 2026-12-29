# WP5: Callback runtime safety

Started from `16242854f` (`fix/base`).

## Commits

- `0257ff370` End the program directly after an exception in a callback or a raise statement
- `5798d0ccd` Arrays that callbacks receive belong to Python, so that functions can keep them
- `716aef6ed` Check the results of callbacks; callbacks may access all visible arrays and modify their arguments by default
- `45cbe9f67` A new value for a name does not overwrite an array that a callback received
- `8dec3abcb` Initialize arrays of objects before callbacks assign them; tests for the effects of callbacks
- This report and the statuses in `expected_failures.txt` (no code)

## Target design

1. **Failure flag: done.** `dace::ProgramException` has a flag `failed`. The trampoline sets it through
   `_CallbackErrors.append`, native `raise` through `record`. Generated code (`control_flow.py`, `cpu.py`):
   - A tasklet does not write the results of a callback that failed.
   - After a state with a callback, a raise, or a nested SDFG that contains one: free the arrays that the jump skips, then
     `goto __state_exit_<sdfg>`. The calling SDFG tests the flag after the nested SDFG, and so on.
   - Maps that contain a callback test the flag at the top of each iteration and leave a failed iteration with
     `continue`. Maps and programs without callbacks have no check (tested).
   - `StateFusion` does not append a non-empty state to one with a callback, since those nodes would run before the check.
     This also applies to the classic frontend.
   The cost is one relaxed atomic load after a callback. It was not benchmarked.
2. **Ownership: done for memory safety, partial for object identity.** `dace/codegen/python_arrays.py` finds the
   transients that callbacks receive (through views, references and nested SDFGs). They are allocated and released with
   `dace::PythonArrays` (`python_arrays.h`), whose functions `CompiledSDFG` sets. The NumPy views given to callbacks keep
   the owner alive; this includes parts of program arguments and of returned arrays. Programs that Python does not call
   use `operator new`. Persistent arrays of this kind get the default lifetime, as each call must create a new array.
   `record_escape` on the context is a local set (`TODO(WP1)`): assigning a new value to a name whose array escaped
   creates a new container.
3. **Conservative default: done.** `frontend.conservative_callbacks` is `true`. NumPy functions may modify their arguments
   unless they are in an allow-list; positional `out`, `copy=`, `key=`, `**kwargs` and `*args` are recognised.
4. **Checked results: done.** The trampoline raises `TypeError` for scalars that do not fit the declared type, and for
   array elements that would change their value. Loss of floating-point precision is accepted.

## Probes

Now `ok`: `callback_exception_stops_loop`, `callback_exception_stops_later_writes_reviewer`,
`non_frontend_f6_exception_in_map`, `callback_keeps_program_array`, `write_seen_by_later_callback`.

Changed from `wrong` to `rejected` (a `TypeError` instead of garbage or truncated values):

- `semantics_f8_callback_return_hint`: **an acceptance probe that is not `ok`.** The plan contradicts itself here: design
  item 4 asks for a `TypeError`, while the probe expects the value 2.5 despite the hint `-> int`. It could only pass if
  hints were not trusted, which turns every use of a hinted result into a callback.
- `callback_result_keeps_its_type_reviewer`, `lowering_rules_f4_callback_result_array` (WP7 owns the result container).

`lowering_core_f4_slice_clamp` (WP10) printed as FIXED in the full run, but it is not: it reads outside of an array, and
gave wrong, ok, wrong in three repetitions. It is marked `flaky` now.

No probe regressed and no callback count changed. `r6d.py` no longer crashes: NumPy released the uninitialized elements
of an array of objects when a callback assigned it. The trampoline now clears them first.

## What remains

- **Silently wrong: arrays kept from a loop.** `for i in range(3): B = A * i; keep(B)` keeps three valid arrays that all
  refer to one buffer, so that they have the values of the last iteration (also `B = B + A` in a loop). Before, they
  pointed to freed memory. A fix has to give the name a new buffer in each iteration; `AllocationLifetime.Region(0)` is
  not enough, because writes after the last callback of an iteration would be removed as dead. Maps are correct.
- A callback that assigns a name (`B = f(B)`) still writes into the previous array of `B`, also if it escaped
  (from reading `_separate_array`, not tested).
- GPU arrays and members of structures that callbacks keep are not owned by Python.
- Iterations of a parallel map that other threads already run are completed after an exception (documented).
- The objects in arrays of objects are never released (a leak, as before).

## Verification

On `8dec3abcb`, the last commit with code:

- Full probe suite, `--compare baseline.jsonl -j 1 --timeout 150`: 497 probes, 9 changed, 0 regressed.
- Exception probes and `callback_in_parallelizable_loop` with `OMP_NUM_THREADS=4`: all `ok`.
- 520 passed, 4 skipped: callback, allocation lifetime, state fusion, schedule tree, dead code and related tests outside
  of `nextgen` (GPU and MPI tests deselected).
- Related `nextgen` files (callbacks, raise, rebound values, calls, loops, views, and the new tests): 432 passed,
  1 xfailed, 8 failed. The 8 are `test_force_callbacks` cases that need BLAS and fail on the base commit as well, so they
  say nothing about this change.

On an earlier state (before `45cbe9f67`), 62 `nextgen` files that mention callbacks ran: 40 failures. 14 of them also fail
on the base commit (8 need BLAS, 5 need mpi4py, and `test_callbacks_are_exact_by_default`). The other 26 were fixed and
rerun. The complete `nextgen` directory and the complete `tests/numpy` were not run.

## Tests

New: `wp5_exceptions_test.py`, `wp5_escaped_arrays_test.py`, `wp5_callback_results_test.py`, `wp5_callback_effects_test.py`.

Changed: `rebound_values_test.py::test_contents_of_arrays` and `callback_settings_test.py::test_exact_callbacks` (renamed
from `test_callbacks_are_exact_by_default`) switch the option off, since they test the exact mode.

## Files outside of the ownership of WP5

`codegen/control_flow.py`, `codegen/codegen.py`, `codegen/targets/{framecode,cpu}.py`, `data/creation.py`, `sdfg/nodes.py`
(`Tasklet.calls_callback`), `transformation/interstate/state_fusion.py`, `semantics/context.py` (`record_escape`),
`rules/assign.py` (`_is_shared_array`, WP1).

## Decisions

- Every array that a callback receives belongs to Python, also for read-only functions: these can return views, and no
  marker says that a function does not keep its argument. The cost is one Python allocation per array.
- The conservative default instead of a precise escape rule: the caller can hold references to the arguments as well, and
  sees all arrays after an exception.

## Found on the way, not fixed

- `raise ValueError(f"{value} is too large")` in an inlined function prints the name of the caller's variable (`i is too
  large`). With `%` formatting, the message is right.
- `if f():` is folded at parse time if `f` returns an element of a global list, which can change later (WP6).

## Open question

- Should a plain Python hint such as `-> int` be a declaration at all (see the F8 probe)?
