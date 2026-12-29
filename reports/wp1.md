# WP1: Alias and value-identity model

Started from `16242854f` (`fix/base`).

## State of the target design

| Item | State | Where |
| --- | --- | --- |
| Alias registry | done | `semantics/aliases.py` (`AliasRegistry`), `ProgramContext.aliases` |
| Rule 1, rebinding allocates | done | `ProgramContext.is_captured`, `rules/assign.py` `prepare_name_target`, `mechanisms/loop_carried.py` |
| Rule 2, constants do not fill arrays | done | `prepare_name_target`, also for `dace.ndarray(...)` and type hints |
| Rule 3, inlined calls return aliases | done for inlined calls | `rules/returns.py` `_alias_of`, `rules/calls.py` `_merge_returns`, `_bind_call_results` |
| Rule 4, reversed views | done | `access.translate`, `create_reversed_view`; `reversed_copies` and its error are deleted |
| Rule 5, overlap | done | `mechanisms/overlap.py`, `mechanisms/advanced_indexing.py` (index arrays and masks) |
| Rule 6, `np.asarray` | done | `replacements/array_creation_dace.py` |
| Rule 7, identity | done | `semantics/none_tests.py` `fold_identity`, `lowering/normalize.py` `materialize_identity_tests` |
| `record_escape` | API only, no caller | WP5 and WP2 have to call it |

## How it works

- The registry relates containers: views (with their memlet), references (all containers they were set to), views that are
  reversed, and callback results (a Python object can refer to every array the callback received).
- `semantics/liveness.py` finds the names that are still used after each statement. A dead name does not capture an array,
  so `x = x * 2` still reuses memory if only a dead temporary views `x`.
- `lower_loop` lowers a loop again if an iteration leaves an alias to the next one that was not known. It becomes a
  callback if every iteration would need a new array. References that a loop only exchanges (`u, v = v, u`) are known to
  be different, so double buffering needs no copy.
- A reversed view is a container that only the frontend knows. Accesses to elements are translated to the base; the
  emitter raises `UnsupportedFeatureError` if a node would contain it, and callbacks receive a NumPy view of the base.

## Deviations from the plan

- The registry is not part of `BindingSnapshot`. `restore` also runs between the branches of an `if`, and would forget
  references that a branch set. Relations are only added, which is conservative after a rollback.
- Rule 7: an identity that the registry cannot decide is a callback, but only for the test (`same = x is A`), and not for
  the whole `if` statement. The callback compares the memory of its arguments, as it receives new array objects.
- Not in the plan, but wrong for the same cause and fixed: `x += 1` on a name that branches merged, `x = A[0:5]; x = x * 2`
  wrote into `A`, `y += b` with another type on a view was lost, views of a reference that is set again, unpacked tuple
  results were copied, a view that depends on the variable of a finished loop (now a callback).

## Files outside the ownership

- `dace/sdfg/analysis/schedule_tree/tree_to_sdfg.py`: a state boundary keeps the order of writes to one of several
  results of a nested SDFG. `InlineSDFGs` lost it; unpacking copies had hidden this.
- `rules/callbacks.py` (WP2, WP5, WP7, WP11): inputs that are reversed views, an array with several names is passed once,
  results refer to inputs, `_keep_allocated`, a symbol that the callback assigns.
- `semantics/joins.py`, `lowering/dispatch.py`, `call_dispatch.py`, `registry.py`, `mechanisms/iteration.py`, `rules/control_flow.py`.

## Tests

New: `tests/python_frontend/nextgen/wp1_alias_model_test.py` (programs compared with CPython including callback counts,
unit tests of the registry and of liveness), two programs in `classic_differences_test.py`.

Changed assertions:

- `view_semantics_test.py`: `test_view_computation_writes_through` expected `y = a[0:2, :]; y = b * 2` to change `a`.
  CPython does not, so it now expects this (`test_view_computation_rebinds_name`).
- `index_order_test.py`: `test_modified_reversed_view` expected an error, and now compares the results.
- `inlining_test.py`: results no longer have a container of their own.
- `nextgen_reference_test.py`: counts the references that are set, as loops can be lowered more than once.

## Verification

- Full probe suite at `c43cf8100` (`-j 1 --compare baseline.jsonl`): 13 changed, 0 regressed, no callback count changed.
  263 `ok` (baseline 250).
- Full probe suite at `a3d5197ed`, the last code change: 14 changed, 0 regressed, no callback count
  changed. The 14th is the known data race `integer_array_assign_duplicates_last_wins`.
- `tests/python_frontend/nextgen` without `differential/`, at the earlier commit `f5e31dceb`: 1308 passed, 18 failed. 13
  also fail on the baseline (no BLAS: 8 in `callback_settings_test.py`; no mpi4py: 5 in `object_receiver_test.py`). The
  other 5 are fixed or were tests of the old error; their files pass since. The directory was not run again.
- At `a3d5197ed`: 17 related files in `nextgen` (callbacks, references, loops, joins, calls, index order), and
  `tests/sdfg/reference_test.py`, `tests/schedule_tree/{to_sdfg,nested_sdfg_roundtrip,nesting}_test.py`: 473 passed, only
  the 8 BLAS failures.
- 115 random programs with aliases, loops, branches and calls (not in the repository; some seeds only at earlier
  commits). The failures left are listed under "Remaining".
- Not run: `tests/numpy`, the rest of `tests/python_frontend`, `tests/schedule_tree`, `tests/passes`. These matter for the
  two shared passes and for `numpy.asarray`, which the classic frontend uses as well.
- Not measured: whether a baseline probe gains an array copy or allocation. Results of calls and unpacked tuples lose one.

## Probes

Now `ok`, and removed from `expected_failures.txt`: all 13 with the owner WP1, which includes the ten acceptance probes.

## Rework after maintainer review

1. No fill on rebinding. A constant always rebinds the name of an array, including declared arrays and arrays with one
   element. `Binding.defined` is removed. `b: dace.float64[5] = 0` therefore binds a number as well, as in Python. Type
   hints of scalars (`x: dace.float32 = 0`) still declare the type of the scalar.
   Programs changed to `[:]`, found with two scripts over `tests/`, `samples/`, `doc/` and `tutorials/`:
   - `tests/python_frontend/assignment_statements_test.py` (`single_target`)
   - `tests/passes/scalar_to_symbol_test.py` (`testprog8`)
   - `tests/python_frontend/nextgen/join_test.py` (`choose`)

   No sample, tutorial or document relied on the fill. The first two files also pass with the classic frontend.
2. `dace/transformation/` is unchanged. Two edits of `reference_reduction.py` are reverted:
   - Control flow no longer compares pointers, so references in conditions do not have to be protected.
   - `ReferenceToView` can leave an isolated node if one state sets a reference from another reference, which then fails
     validation. The frontend created this for `return` in a loop. It now binds the result to the first reference
     instead. Other programs with such a chain could still fail; 90 random programs did not.

The edit of `dace/sdfg/analysis/schedule_tree/tree_to_sdfg.py` is outside `dace/transformation` and remains.

Verification of the final code: full probe suite at `b55be859e` (`-j 2 --compare baseline.jsonl`): 13 changed (the 13 WP1 probes),
0 regressed, no callback count changed. The WP1 tests, the three changed files, `tests/sdfg/reference_test.py` (the only
file that covers `ReferenceToView`; `tests/passes` has none) and five related `nextgen` files pass: 323 passed. The
results under "Verification" are older.

## Commits

- `d48567fca` New Python frontend: alias registry, rebinding allocates new arrays, inlined calls return aliases
- `bb6b1e1f2` New Python frontend: overlap analysis uses the alias registry, numpy.asarray returns its operand
- `16f8f4fc8` New Python frontend: reversed slices are views
- `7899c96e5` New Python frontend: identity of arrays is decided from the registry
- `3503e8f4f` New Python frontend: reversed views in calls, transpositions and gathers
- `f5e31dceb` New Python frontend: tests of the alias model, liveness of names around jumps
- `0642dd440` New Python frontend: callbacks that assign names of captured arrays, order of SDFG results, documentation
- `26a66ff32` New Python frontend: callback results can refer to arrays, arrays with several names are one object in callbacks
- `c43cf8100` New Python frontend: arrays that Python objects refer to stay allocated
- `878f9cd61` Add the WP1 report
- `a3d5197ed` New Python frontend: references keep the layout of their arrays, callbacks access the arrays of their objects
- `b55be859e` New Python frontend: constants always rebind names, undecided identity is a callback, core transformations are unchanged

## Open questions

- None.

## Remaining

- Two objects that different callbacks created from the same array are different objects, so `obj1 is obj2` is False.
  In `x is A`, a reference to a view `A[:]` counts as `A`.
- More loops and branches with conflicting aliases become callbacks, whose results have no known type. Slicing such a
  result is still an error (WP11).

- `x` in `T = (x, A); x = A * 2; T[0]` is still the new `x`: elements of sequences are names (WP2).
- Calls to an SDFG (`inline=False`, `function_call_regions=False`) still return copies.
- Python functions that keep an array argument (`log.append(x)`) are not recorded (`record_escape`, WP5). Objects that
  outlive the program can refer to memory that was released.
- A callback that assigns a name bound to a captured array writes the result to a new array, so that it is not an alias
  of the array in the callback.
- A name bound to an argument, rebound in a loop that runs zero times, and then written: the write reaches a copy.
- `declared` references that a loop exchanges are not known to be different, so an overlapping operation copies.
