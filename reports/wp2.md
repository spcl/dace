# WP2: Lists and tuples with Python value semantics

Started from `16242854f` (`fix/base` after WP0).

## What was implemented

| Rule | State | How |
| --- | --- | --- |
| 1. Snapshot at creation | done | `static_values.with_current_values`: elements that can be rebound while the sequence is in use are copied (numbers) or get a second name (arrays, objects). `RebindingAnalysis` decides which ones, so `(i, j)` in a loop stays symbolic |
| 2. Pre-analysis | done | `semantics/list_ownership.py` (new), computed lazily by `ProgramContext.analyze_sequences` for the program and for each inlined function |
| 3. Interpreter-owned lists are `pyobject` containers | done | `rules/assign.py:_create_list`. `len` of an object is a typed `int64` result |
| 4. Everything else stays static | done | |
| 5. The callback rule never raises for sequences | done | The failure is deleted. `rules/callbacks.py:_create_modified_lists` creates the list in the interpreter if the analysis missed it |
| 6. List arguments | done | `DaceProgram._modified_lists`: a list argument that the program may modify is a `pyobject` argument. Others still become arrays |

The analysis is flow-insensitive. Each name has two properties (identity of the object, identity of its elements), which
assignments, displays, loops and calls connect. Calls of Python functions use the effect of the function, from its source
code. Calls of unknown functions modify all their arguments.

Defects that the plan does not mention and that the change made visible or that have the same cause:

- `row = t[0]` copied the array instead of referring to it, so that `row[0] = 1` was lost (`selected_element`).
- `for v in [x, y]:` was unrolled in preprocessing before its elements were evaluated, so that a body that assigns `y`
  changed the items. Such loops are now unrolled by the new frontend (`preprocessing.py:_changes_items`).
- `joins.py` stored a sequence with run-time elements after the branches, although its elements may only exist in a branch.
  It is now stored in the branch (`TreeEmitter.continued_scope`).
- Comparisons of sequences (`7 in (1, 7)`, `xs == [1, n]`) became symbolic expressions and failed in SymPy
  (`InferenceService._compare_sequences`).
- A slice of an opaque Python object was inferred as an array of objects, in which a list cannot be stored.
- `A[f()] += 1` called `f` twice (canonicalization, owned by WP8). Without a fix, `augassign_side_effect_index` would have
  changed from `rejected` to `wrong`.

## Decisions

- A list that is only returned or aliased, but never modified, stays static. The plan lists both as reasons for
  ownership, but the result is the same and there are no additional callbacks.
- `index` and `count` do not make a list interpreter-owned. `copy` only concerns the elements.
- A tuple that contains an interpreter-owned list stays static: its elements refer to the same objects. A list that
  contains one becomes a Python object.
- Functions that are not decorated but have source code are analyzed instead of treated as modifying.
- `xs += [1]` only requires a Python list if another name refers to the list.
- `Binding.version` was neither used nor deleted: `constant_integer_arguments` compares whole `Binding` objects and thereby
  reads it, and WP1 and WP7 change the class.
- `d = t[0]` still copies the array if `t` is the result of a call that becomes one node with several outputs (nested SDFGs
  and library calls such as `np.split`). With an alias, `test_representation_of_calls[False-True]` lost a write:
  `InlineSDFG` drops the order of a write to one output that only follows from another output of the node. This is a defect
  in `dace/transformation/interstate/sdfg_nesting.py`, which WP1 (rule 3) can also run into.
- A list that is only an argument of one call (`chain([1], [2, 3])`) is created by the callback for the call.

## Tests

- New: `tests/python_frontend/nextgen/wp2_sequences_test.py` (62 tests): programs compared with CPython, and unit tests of
  the two analyses. Programs that must stay native are checked for callbacks.
- Changed: `python_semantics_test.py::test_modified_sequence_is_an_error` expected the deleted error. It is now
  `test_modified_sequence` and compares the result with CPython.
- `expected_failures.txt`: removed all 36 lines of WP2 and the lines of
  `augassign_index_evaluated_once` (WP8), `shape_attributes__10` (WP10), `slices_and_objects__1` and `rebinding_types__0`,
  which pass now. `rebinding_types` and
  `rebinding_types__1` are now `wrong` instead of `rejected`.

## For other packages

- WP7: `rebinding_types` no longer recurses without bound. It now returns garbage, because the callback for `x = str(x)`
  writes a string into the container of the number `x`. This is the defect of `callback_result_keeps_its_type_reviewer`.
- WP8: `DesugarStatements._hoist_calls_in_index` only covers calls in the index of an augmented assignment. Replace it by
  the general solution (`TODO(WP8)`).
- WP1: no alias registry was needed. An array in a sequence that can be rebound gets a second name, which
  `is_shared_array` sees.
- WP3: `_create_modified_lists` replaces the assertion of rule 5. It does not need a transaction.

## Files outside of the ownership of WP2

| File | Change |
| --- | --- |
| `dace/frontend/python/parser.py` | `_modified_lists`, used by `_describe_argument` |
| `dace/frontend/python/preprocessing.py` | `_changes_items` in `LoopUnroller.visit_For` |
| `canonical/passes.py` | `_hoist_calls_in_index` |
| `semantics/context.py` | `sequences`, `ownership_analysis`, `analyze_sequences`; saved in `inline_scope` |
| `semantics/inference.py`, `semantics/accesses.py` | `_compare_sequences`; subscripts of opaque objects |
| `semantics/joins.py`, `lowering/emitter.py` | Sequences of a branch are stored in the branch |
| `lowering/mechanisms/iteration.py`, `rules/calls.py`, `lowering/replacement_calls.py` | Modified comprehensions, results of programs, node results |

## Known limits

- An object that the source code of a called function hides (C functions, decorated functions) counts as modifying.
- `DaceProgram` analyzes its parameters once. If a function that it calls is replaced later, the result can be outdated.
- List arguments that the program does not modify are still arrays, so `values + values` adds their elements.
- Programs return lists that never change as tuples or arrays, as before (WP9).

## Verification

Probe suite, all 497 probes, `-j 1`, `--compare baseline.jsonl`: 58 changed, **0 regressed**. 250 `ok` became 290.
This run used a snapshot of the branch from before `d20018f5f` ("Do not create lists separately ..."). With the final
frontend code, only the 17 acceptance probes, the 5 "stay ok" probes and 4 others were run again; all are `ok`.

Probes flipped to `ok` (40): all 17 of the acceptance list, all split probes of `list_ops`, `list_aliasing`,
`augassign_side_effect_index`, `python_objects_through_native_code`, `callback_returns_varying_types__0`,
`data_dependent_sizes__4`, and `augassign_index_evaluated_once`, `shape_attributes__10`, `slices_and_objects__1`,
`rebinding_types__0`.

Status got worse: `rebinding_types` and `rebinding_types__1`, `rejected` to `wrong` (silent garbage, see WP7 above). **WP7 has
to be merged to fix this.**

Callback count of probes that were `ok`: `callback_returns_varying_types__1`, `__2` and `data_dependent_sizes__0` to `__3` and
`__5` to `__7` have one more, which creates the list that the program appends to. The two others in the full run
(`dict_ops`, `itertools_functools`) have their previous count again with the final code.

Existing tests:

- `tests/python_frontend/nextgen` without `differential`, once, on the snapshot: 1318 passed, 17 failed.
  - 8 in `callback_settings_test.py` need BLAS and 6 in `object_receiver_test.py` need `mpi4py`, which are not installed here.
  - `function_call_region_test.py::test_representation_of_calls[False-True]` was a regression. It is fixed and passes.
  - `parallel_parsing_test.py::test_nested_workers_share_the_limit[WorkerKind.PROCESS]` passes when it runs alone. It
    compares how many workers overlap, so the load of the machine is the likely cause. This was not confirmed.
  - `test_modified_sequence_is_an_error` expected the deleted error (see "Tests").
- 18 files of `tests/python_frontend` and `tests/numpy` (loops, unrolling, methods, Python objects, assignments, indexing,
  array creation) with the final code: 301 passed, 5 skipped, 2 failed (`test_gpu_callback` needs `cupy`, `test_rgf` BLAS).
- `wp2_sequences`, `callback_budget`, `python_semantics`, `iterator` and `callback_execution` of the `nextgen` directory with the
  final code: 190 passed, 1 expected failure.

Not run: the complete `nextgen` directory with the final code, the other files of `tests/python_frontend` and `tests/numpy`,
`tests/schedule_tree`, `probe_test.py`, and the environment failures on the base commit. The first item is left to the lead.
