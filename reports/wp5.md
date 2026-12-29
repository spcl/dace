# WP5: Callback runtime safety

Started from `16242854f` (`fix/base`).

## Commits

- `0257ff370` End the program directly after an exception in a callback or a raise statement
- `5798d0ccd` Arrays that callbacks receive belong to Python (**reverted** by `85e186307`)
- `716aef6ed` Check the results of callbacks; conservative effects and the allow-list of NumPy functions
- `45cbe9f67` A new value for a name does not overwrite an array that a callback received
- `8dec3abcb` Initialize arrays of objects before callbacks assign them; tests for the effects of callbacks
- `dae6f003e` First version of this report
- `85e186307` Rework after review: explicit exits, arrays stay in DaCe memory, hints advisory (`27f1d2bfe` revises the hints)
- `9a198d581` Adapt tests to the exits after callbacks and to advisory hints
- `983639414` Arrays that callbacks receive exist until the program and all views are done with them
- `27f1d2bfe` A return type hint defines the type of a callback result again, and Python checks the value
- `05f40ad32` Tests of folded conditions ignore the exit after a callback
- This report (no code)

## Rework after maintainer review

1. **No changes to core transformations.** `git diff fix/base -- dace/transformation` is empty. The exit is explicit
   control flow now, which the tree-to-SDFG converter emits (`frontend_nodes.py`, `tree_to_sdfg.py`):
   - After a callback: its tasklet writes the scalar `__exception`, and a `ConditionalBlock` with a `ReturnBlock` follows.
     State fusion cannot cross it, so no transformation has to know about callbacks.
   - After a native `raise`: a `ReturnBlock`.
   - After a nested SDFG with callbacks: the same condition, as a return only leaves the nested SDFG.
   Code generation still tests the flag where the SDFG has no such exit: in maps, after a state with a map or nested SDFG
   that contains a callback, and in SDFGs from other sources (such as the classic frontend).
   `side_effects` alone would not have been enough: `StateFusion` ignores it on tasklets outside of parallel components.
   `dont_fuse_callbacks` would be, but it also stops the frontend from merging consecutive callbacks.
2. **Arrays stay allocated and managed by DaCe.** See "Lifetime of arrays".
3. **Return type hints type and check the result of a callback** (revised ruling). Any hint (`-> float`, `-> np.float64`,
   item hints such as `Iterator[int]`) defines the type, so that the following computations compile. The trampoline checks
   the value and raises a `TypeError` with the function, the hint and the type of the value. Integers fit into `float` and
   `complex` if this keeps their value; `2.0` does not fit into `int`, and arrays never fit into the hint of a number.
   Lower precision is accepted within floating-point types (`-> np.float32`). Hints of local variables do not apply to
   callback results, unless they are DaCe types. The frontend passes the function and hint on in the documentation of the
   generated callback function (`PythonCodeNode.result_hints`), which `callback.get_trampoline` reads.

**Failures of the first rework.** The explicit exit (item 1) broke 17 tests in `constant_attributes_test.py` and
`call_analysis_test.py`, which I had not rerun. They count the `ConditionalBlock`s of the simplified SDFG to show that a
condition was folded, and each callback adds one now. All 17 are structural:

- I compared the SDFGs of these programs with those of `dae6f003e`, the version without explicit exits. The tasklets, maps,
  loops, states, callbacks and all other conditions are the same. The only additions are the condition on `__exception`
  with its `ReturnBlock`, and this scalar.
- `_conditions` ignores conditions that test `__exception` and only return, and checks that there is at most one per
  callback. `test_halo_exchange` requires that these are the only conditions. A value that is not folded still fails.

The exit does not defeat constant folding in these programs. Two programs with computations around a callback, one of them
in a loop, also had the same maps, loops and tasklets after `auto_optimize`. This is a small sample. One difference
remains: if a nested SDFG with a callback is inlined (`function_call_regions` disabled), the return becomes a condition
around the rest of its body, and the caller has a second check. Its loops stay loops.

## Target design

1. **Failure flag: done.** `dace::ProgramException` has a flag `failed`, which the trampoline and native `raise` set. A
   failed callback does not write its results. Maps with a callback test the flag at the top of each iteration. Maps and
   programs without callbacks have no check (tested). The cost of the branch was not benchmarked.
2. **Lifetime: done for CPU arrays**, see below. `record_escape` is a local set (`TODO(WP1)`): assigning a new value to a
   name whose array escaped creates a new container.
3. **Conservative default: done.** `frontend.conservative_callbacks` is `true`; NumPy functions may modify their arguments
   unless they are in an allow-list.
4. **Checked results: done**, see item 3 above.

## Lifetime of arrays

- `dace/codegen/shared_arrays.py` finds the transients whose memory callbacks receive. The program allocates them as
  before, and records them in `dace::SharedArrays` (`shared_arrays.h`), a small list with a mutex in the program state.
- When a callback receives such an array (or a part of it), `ArgumentObjects.view` creates one `ArrayHandle` for the
  allocation. The handle's Python reference count is the count: every view refers to it (`view.base.owner`), and so does
  the program, through a table in `CompiledSDFG`.
- Where the program frees the array, it calls `release`. If Python never received a view, this frees the memory directly.
  Otherwise the program drops its reference, and the handle calls DaCe's own deallocation (`__dace_free_array`) when no
  view exists, usually immediately. A handle keeps the library of the program loaded, so views survive the program object.
- Later callbacks receive the same view object of an array.
- Costs: programs without callbacks, and arrays that no callback receives, have the same allocation code as before. For the
  others: a list entry per allocation, a lookup per array argument of a callback, and one call into Python per array that
  had a view.
- Arrays that callbacks receive are moved from the stack (`Register`) to the heap.
- **Loops:** `for i in range(3): B = A * i; keep(B)` uses one buffer, so all kept views show the last iteration. This is
  **silently wrong**; a strict xfail test records it (`test_same_size_in_loop`). If the size changes in the loop, the
  program allocates in each iteration and every view keeps its own memory (`test_changing_size_in_loop`). Maps are correct.
- Open: GPU arrays (CuPy) behave as before, i.e., a kept view can refer to freed memory. The same applies to thread-local
  storage and members of structures. Persistent arrays are safe, but the next call overwrites them.

## Probes

Now `ok`: `callback_exception_stops_loop`, `callback_exception_stops_later_writes_reviewer`,
`non_frontend_f6_exception_in_map`, `callback_keeps_program_array`, `write_seen_by_later_callback`.

`semantics_f8_callback_return_hint` is `rejected` with a `TypeError`. This is a documented difference
(`doc/frontend/differences.rst`), so its owner is `none`.

`callback_result_keeps_its_type_reviewer` and `lowering_rules_f4_callback_result_array` changed from `wrong` to
`rejected`: a `TypeError` instead of garbage or truncated values. WP7 owns the type of the result container.

No baseline-`ok` probe regressed or has another number of callbacks. `integer_array_assign_duplicates_last_wins` is the
known data race. `scatter_duplicates_last_wins` (WP10) was `ok` in one of the full runs, but `wrong` in all others; it
seems to be the same race, and its line did not change. `lowering_core_f4_slice_clamp` (WP10) reads outside of an array and flips between runs, so it is marked
`flaky`. `r6d.py` no longer crashes (NumPy released uninitialized elements of an array of objects).

## What remains

- Arrays kept from a loop, as described above.
- A callback that assigns a name (`B = f(B)`) still writes into the previous array of `B` (from reading
  `_separate_array`, not tested).
- Classic frontend and hand-written SDFGs: the exit is after the state. If state fusion put later nodes into the state of
  the callback, they still run.
- A schedule tree with a `ReturnNode` in a `FunctionCallScope` is still not supported. The converter only adds
  `ReturnBlock`s to such regions, which leave the entire SDFG, as documented in `sdfg_to_tree.py`.
- Iterations of a parallel map that other threads already run are completed after an exception (documented).
- The objects in arrays of objects are never released (a leak, as before).

## Verification

On `05f40ad32`, the last commit with code or tests:

- Full `nextgen` directory (without `differential`): 1358 passed, 2 xfailed, 13 failed. The 13 are exactly those of the
  base branch (BLAS and mpi4py are missing).
- Full probe suite, `--compare baseline.jsonl -j 2 --timeout 150`: 497 probes, 9 changed, 0 regressed, all callback
  counts as in the baseline.

On `27f1d2bfe`, which has the same frontend and runtime code:

- The `nextgen` files `wp5_*`, `callback_*`, `iterator`, `rebound_values` and `declared_type`: 295 passed, 2 xfailed, 8
  failed (`test_force_callbacks`, which needs BLAS and also fails on the base commit).

On `983639414`, before the hints changed, and not repeated:

- Exception probes, `callback_in_parallelizable_loop` and `callback_keeps_reference` with `OMP_NUM_THREADS=4`: all `ok`.
- `tests/transformations/interstate`, the state fusion tests, and the callback, exception, allocation and schedule tree
  tests, with 20 or more related `nextgen` files: 1027 passed, 2 skipped, 2 xfailed, 8 failed. The 8 are
  `test_force_callbacks` cases that need BLAS and also fail on the base commit, so they say nothing about this change.
- 200 calls with arrays of 8 MB did not increase the peak memory, with views that were dropped and without.

Not run: the complete `tests/numpy`, and GPU or MPI tests.

## Tests

New: `wp5_exceptions_test.py`, `wp5_escaped_arrays_test.py`, `wp5_callback_results_test.py`, `wp5_callback_effects_test.py`.

Changed assertions:

- `constant_attributes_test.py` and `call_analysis_test.py::test_halo_exchange`: see "Failures of the first rework".
- `callback_autodetect_test.py`: three tests list the new scalar `__exception`; `test_inhibit_state_fusion` counts states
  instead of blocks.
- `rebound_values_test.py::test_contents_of_arrays` and `callback_settings_test.py::test_exact_callbacks` (renamed from
  `test_callbacks_are_exact_by_default`) switch the conservative option off.

## Files outside of the ownership of WP5

`codegen/control_flow.py`, `codegen/codegen.py`, `codegen/shared_arrays.py` (new), `codegen/targets/{framecode,cpu}.py`,
`runtime/include/dace/{dace,shared_arrays}.h`, `data/creation.py`, `sdfg/nodes.py` (`Tasklet.calls_callback`),
`schedule_tree/{frontend_nodes,tree_to_sdfg}.py`, `frontend/python/rebound_values.py` (one line), `semantics/context.py`,
`semantics/type_hints.py`, `rules/assign.py` (`_is_shared_array`, WP1; `apply_annotation_hint`, WP7).

## Found on the way, not fixed

- An untyped callback result as the bound of a loop, followed by a map with the same variable name, fails to compile in C++
  (`pyobject` to `int64_t`). This is so on the base commit too.
- `raise ValueError(f"{value} is too large")` in an inlined function prints the name of the caller's variable.
- A function with the hint `-> str` fails with an `AttributeError` in the trampoline, also on the base commit.
- `if f():` is folded at parse time if `f` returns an element of a global list, which can change later (WP6).
- The build cache can link a stale `dacestub` object if `dacestub.cpp` changes and `.dacecache` exists: the first build
  after the change had the old symbols, the second one the new ones.
