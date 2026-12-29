# Integration step 2: WP2 (lists and tuples with Python value semantics)

Merged `fix/wp2-sequences` into `fix/integrated`, which contained WP3 and WP1.

## Commits

- `c5b2ec0d8` the merge, with the connection to the alias registry
- `58f9ddeb3` arrays that one callback stores in several lists; lists in `dict(name=values)`
- `36747c1f3` tests of WP2 together with WP1 and WP3
- this report

## Conflicts

| File | Resolution |
| --- | --- |
| `lowering/fallback.py`, `parser.py` | Both changes |
| `mechanisms/iteration.py` (`collect_items`) | WP2's ownership check, then WP3's `speculate` instead of WP2's checkpoint |
| `rules/callbacks.py` (`lower_opaque`) | WP1's handling of captured arrays, then WP2's `_create_modified_lists` |
| `semantics/context.py` | WP1's `LiveNames` and WP2's `analyze_sequences` for each inlined function |
| `expected_failures.txt` | Without the lines that either side removed. No line had to be added again |

Merged without a textual conflict, but wrong:

- `rules/assign.py`: WP3 had removed the import of `fallback`, which `_create_list` of WP2 needs (`NameError`).
- WP2 copied elements of the results of nested SDFGs (`StaticSequence.is_node_result`), because `InlineSDFG` lost the order
  of writes. WP1 fixed that order in `tree_to_sdfg.py` and aliases these elements. The attribute is removed.
- `_lower_name_assign` of WP1 and `selected_element` of WP2 both resolved `b = arrays[0]`. WP2's version, which runs first
  and also covers nested sequences, remains.

## WP2's state in the journal of WP3

- `ProgramContext.sequences` is an attribute of an `Observed` object, so replacing it is recorded. The analyses only cache
  results that follow from the statements, and are not reverted.
- WP2's bindings, static values and `python_number_names` are in observed containers. No existing `StaticSequence` changes
  in place, now that `is_node_result` is gone.
- `test_rollback_restores_everything` also compares `sequences`, with two more programs (a modified list, a tuple).

## Arrays in lists (`record_escape`)

- Elements of a tuple or static list are names, which `is_captured` already follows. They need no entry in the registry.
- `rules/callbacks.py:_record_stored_arrays` (new) finds the arrays that a callback stores in Python lists, with WP2's
  analysis. The list becomes a reference to them, they escape, and they stay allocated.
- `LoopAliases` carries escaped arrays to the next try of a loop. A loop that stores an array that it creates in each
  iteration becomes a callback, because generated code would use the same memory each time.

## Semantic conflicts and defects fixed

All were silent wrong results on WP2 alone, unless noted:

- `values.append(a); a = a * 2`: the assignment overwrote the array in the list. The same for `values[1] = a`, tuples and
  views in lists, nested lists, and lists that an inlined program modifies.
- `values.append(a); a[1] = 50`: later callbacks that read the list did not wait for the write.
- `for ...: t = A * i; values.append(t)`: all elements were the same array.
- `dict(values=values)["values"].append(a)`: the list was not found to be modified (`IndexError`). This is a defect of WP2.

## Verification

- **Probes:** 317 of 497 `ok` (step 1: 280, WP2 alone: 291, WP1 alone: 264, WP3 alone: 266, baseline: 250). Lost list empty,
  0 regressed against the baseline. Run on the merge and again at `36747c1f3`, with the same result. In both runs, the data race
  `scatter_duplicates_last_wins` is among the `ok` ones. Nine probes have one more callback than in step 1, which creates the
  list that they append to, as on WP2 alone (`data_dependent_sizes__0` to `__3` and `__5` to `__7`,
  `callback_returns_varying_types__1` and `__2`).
- **`tests/python_frontend/nextgen`** (at `36747c1f3`): 1441 passed, 13 failed, 1 xfailed. The failures are the 13 of the base.
- **`tests/schedule_tree`, `tests/transformations/interstate`, `tests/passes`:** not run, as the merge changes no code
  outside of `dace/frontend`.
- `git diff fix/base -- dace/transformation` is empty.

Tests: 13 new programs in `wp_integration_test.py`. `python_semantics_test.py` called a test that WP2 had renamed.

## TODOs

- Resolved: none; no comment refers to WP1, WP2 or WP3.
- Left: `TODO(WP8)` in `canonical/passes.py` (`_hoist_calls_in_index`), `TODO(WP5)` in `rules/callbacks.py` (`_keep_allocated`).

## For later steps and the maintainer

- WP5: `record_escape` is only called for Python lists. Other objects and functions that keep an array still need it. In
  loops, `LoopAliases` now handles it.
- Escaping does not depend on how long the list is used, so some loops become callbacks although the list is dead.
- WP10: elements of `np.split(A, 2)` are copies, so writes to them do not reach `A`. This is also the case on WP1 and WP2.
- `T = (x, 2.0)` in a branch, with `x` assigned again later, is correct but a callback on WP2 as well: the merge of the
  branches does not know the copied element (`Use of undefined name "__element_x_0"`).
- `rebinding_types` and `rebinding_types__1` are still `wrong` (WP7), as expected.
