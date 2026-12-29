# WP8: Canonicalization that preserves evaluation order

Started from `16242854f` (`fix/base`).

## Design as built

- `canonical/effects.py` (new) holds the one rule: `may_have_effects(expr)` (walrus, `await`, `yield`, calls that are not
  known to be pure) and `is_settled(expr)` (what an effect of another expression cannot change: constants, names, views
  such as `a.T`, sizes of array arguments, attributes of modules).
- `PipelineContext.hide_globals` replaces globals and built-ins that a variable of the program hides by a marker. All
  passes resolve names in `context.global_vars`, so this is the single "resolves to builtin X here" answer.
- `ANFTransform._flatten_in_order` is used for all sibling expressions: if a later one may have effects, the flat form of
  each earlier one moves to a temporary, unless it is settled.

| Finding | Status | What was done |
| --- | --- | --- |
| F1 | done | `_LambdaInliner` binds arguments to names in call order (`(name := value, body)[-1]`, which ANF turns into assignments and Python can run as well). Arguments are only substituted as text if nothing has effects and they are used once. Comprehension variables that would capture a free variable are renamed; calls in nested functions that hide one stay calls. The pass was not deleted: calls to lambdas outside of it are callbacks, which maps do not support |
| F2 | done | See above; also call receivers, index parts, dictionaries, return tuples, assignment targets |
| F3 | done | Non-settled parts of an augmented target are named once. If the value has effects, the old value is read first; the update is then no accumulation anymore (`separate_update`), and callbacks use `operator.iadd` to keep in-place semantics. Chained assignment binds the value once |
| F4 | done | `cpa.loop_exit_lists` visits handlers, `match` cases, regions and the `else` of nested loops; `cpa.exits_loop` uses it too |
| F5 | done | `Assign(Tuple[Name], atom)` is canonical; `_lower_unpacking` in `rules/assign.py` |
| F6 | done | `NamedRegionStmt._fields = ("body",)`, `cpa.walk` for read-only traversals that need the other markers; memlet indices and tasklet code count as reads |
| F7 | done | `numba.prange` by identity, or `prange`/`parrange` if the program does not define the name (documented DaCe syntax) |
| F9 | done | |
| F10 | partial | `GeneratorInliner` and `iterators.closure_value` do not call anything anymore, and the compiled program runs `make_box()` once per call. The probe is still `wrong` (state 27 instead of 2), because the classic part of `preprocessing.py` evaluates `make_box().items` 25 times while it parses: `evalnode(node.func)` in five visitors (`visit_Call` and `visit_For`, near lines 1022, 1105, 1487, 1527, 1655 of `preprocessing.py`). That is the global folding of WP6, which co-owns the probe. Before the package the call was missing at run time |
| F13 | done | Marker above; variables that are called and named like a function that lowering resolves by name (`sum = f; sum(a)`) are renamed first, which also fixes a wrong result in lowering |
| F14 | done | Also: names that a pattern captures while they are the subject |
| F15 | done | |

Unpacking: static sequences and constants with a length check, arrays by element with a length check (at run time for
symbolic sizes, native `raise`), everything else in a callback that really unpacks. All elements are read before the first
name is assigned.

## Decisions

- In a map, `a[k] += f(i)` stays an accumulation, although Python reads `a[k]` before the call. Iterations have no order,
  and a separate read would turn a conflict resolution into a race. Documented in `pysupport.rst` (6.16).
- Methods of local variables count as effects, since their type is unknown (`B.sum()` may be any class). This costs a
  temporary, not a callback. Methods of array arguments are known.
- Unpacking an array of the wrong *known* length inside a map or an inlined function is a callback, elsewhere a native
  `raise`.

## Probes

Full run of all 497 probes at `fc4e24850` (`-j 1 --timeout 200`; later commits only change this report and
`expected_failures.txt`): 271 `ok` (baseline 250), **no regressions**, 28 changes.

- Flipped, WP8: `lambda_argument_evaluated_once`, `read_before_call_order`, `augassign_index_evaluated_once`,
  `chained_assignment_value`, `for_else_break_in_handler`, `unpacking_iterates`, and `canonical_pipeline_` f4, f5, f6, f7,
  f9, f13, f14, f15. The nine probes that had to stay `ok` did.
- Flipped, other owners: `comprehensions`, `comprehensions__5`, `__6`, `__7` (WP11), `arithmetic_broadcasting`,
  `dataclass_use`, `import_inside_function` (WP9). In a returned tuple with a call, earlier elements now have a name,
  which return lowering accepts (`return C.shape, D.sum()`). The cause in WP9 remains. Their lines are removed from
  `expected_failures.txt`, which will conflict trivially with those packages.
- Still failing: `canonical_pipeline_f10_generator_header_call` (see F10); its line is kept with the owner WP6.
- Callback counts: unchanged for all probes that were `ok` in the baseline. Now correct with more callbacks: f7 and f13
  (0 to 2, a user function provides the range), `comprehensions` (4 to 8, was rejected). Still rejected with other counts:
  `boolean_mask_2d_and_where` 8 to 9, `class_instances` 18 to 21, `reshape_transpose_views` 9 to 11,
  `scalar_extraction_types` 8 to 9, `reduction_result_dtypes` 6 to 1, `zero_dim_and_numpy_scalars` 11 to 6.

## Verification

- Run on the final code: both `wp8_*` files, `accumulation_wcr`, `anf_hoisting`, `callback_batching`, `chained_target`,
  `statements`, `native_forms`, `control_flow_semantics`, `multi_output_call`, `parsing_cost`, `classic_differences`,
  `closure`, `object_receiver`, `hoisted_index`, `python_semantics`, `named_region_lowering`, `explicit_dataflow`,
  `consume` tests, and `tests/numpy/map_syntax_test.py`: 479 passed, 5 failed. All 5 are in `object_receiver_test.py` and
  need `mpi4py`, which is not installed here.
- Run on an earlier commit of the branch only: `iterator`, `descriptor_property`, `nextgen_pipeline`, `callback_budget`,
  `join`, `map_writes` tests (passed).
- Not run: the full `tests/python_frontend/nextgen` directory (run by the lead), the
  rest of `tests/numpy` and `tests/python_frontend`, and `probe_test.py`.

## Files outside of `canonical/`

- `dace/sdfg/analysis/schedule_tree/tree_to_sdfg.py`: see the follow-up below.
- `lowering/rules/assign.py`: `_lower_unpacking` and its helpers, one line in `_updates_in_place`.
- `lowering/rules/callbacks.py`: `_check_length` removed; `_Restorer.visit_Assign` handles `separate_update`.
- `semantics/context.py`: `data_sourced_scalar_names` includes unpacked names.
- `dace/frontend/python/iterators.py`: `closure_value` only accepts names, constants, and attributes of them.
- `dace/frontend/python/preprocessing.py`: passes the argument names to `GeneratorInliner`.
- `nextgen/pipeline.py`: `hide_globals`.

## Tests

- `wp8_evaluation_order_test.py`: runs the canonical form of about 90 functions in CPython and compares results, arguments
  and the order of calls with the original (fast, no compilation).
- `wp8_evaluation_order_programs_test.py`: compiled programs against CPython.
- `accumulation_wcr_test.py`: the helper that runs one pass alone now gives it a context. No assertion changed.

## Follow-up: wrong result with nested SDFGs

`function_call_region_test.py::test_representation_of_calls[False-True]` (`frontend.function_call_regions=False`, with
simplification) returned a wrong result since `de266abd6`. F5 exposed it: `d, e = pair(c)` binds the names to the results
of the call, where element reads made copies before. The defect is older, in
`dace/sdfg/analysis/schedule_tree/tree_to_sdfg.py`: `_insert_memory_dependency_state_boundaries` assumed that a node that
reads one output of an SDFG call runs after everything in the call. After inlining, nothing orders it after the
computation of the *other* outputs, so that `store(d[1:3], e[2:4])` raced with the computation of `e`. The base branch
gives the same wrong result for a function that writes to two arguments, without any unpacking.

Fix: a call with several outputs does not order its readers (`_has_independent_outputs`), so conflicting writes start a new
state. Affected were calls that become nested SDFGs: `function_call_regions=False`, or `inline=False`.

- Test: `test_update_of_one_of_several_results` (12 configurations) in `wp8_evaluation_order_programs_test.py`.
- Run after the fix: `wp8_*`, `function_call_region`, `calls`, `inlining`, `multi_output_call`, `nested_call_semantics`,
  `nested_view_boundary`, `view_call`, `callback_execution`, `library_call`, `function_regions`, `named_region` tests and
  `tests/schedule_tree`: 822 passed, 2 skipped, 1 failed (`test_input_is_copied_to_gpu`, needs `nvcc`). The acceptance
  probes have the same statuses as before (all `ok` except f10). The full probe suite was not run again.

## Remaining, not caused by canonicalization

- An inlined function that unpacks an array of a symbolic size reads the elements before the exception is raised, like all
  other statements after a native `raise` in an inlined function.
- Found while testing, wrong at baseline too: `prev = cur = np.zeros(4)`, then `prev = cur; cur = prev + A` in a loop
  makes both names the same array (WP1). `if A[0] < 5: a, b = A[:2]` / `else: a, b = 1.0, 2.0` followed by
  `return a - b` returns an array of zeros (WP3/WP7).
- F11 and F12 (size of callbacks, canonical code in callbacks) are not part of the package.
