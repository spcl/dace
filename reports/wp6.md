# WP6: Folded globals and attributes

Started from `16242854f` (`fix/base` with WP0). All eight acceptance probes were reproduced first, with the statuses of
the baseline.

## What was implemented

| Rule | State | Mechanism |
| --- | --- | --- |
| 3. Cache keys | done | New module `dace/frontend/python/folding.py`. Every parse-time evaluation adds a `FoldedValue` (source text, live namespace, fingerprint) to `SDFGClosure.folded`; entries of called functions are included. Fingerprints: type and value of numbers and strings, type and length of folded containers, elements of unrolled iterables, outcome of conditions and assertions, identity and code object of functions, identity of other objects. Never the contents of arrays. All `frontend.*` options except cost and output options are part of `ProgramCacheKey`, which is also the key of loaded SDFGs |
| 1. Dynamic guard | done with the exception below | A call without a proof is a refresh point for all numbers, and a check for the rest |
| 2. Conservative analysis | done | See below |
| 4. Imports | done | Only unconditional top-level imports whose names have one definition are resolved. Their current values come from `sys.modules` and are in the key |
| 5. Rebound arrays and objects | done | Python-object reads instead of `DaceSyntaxError`. Numbers with different known types are objects too; otherwise the run-time `TypeError` remains |

Further causes found and fixed, which the plan does not name:

- The cache returned a program together with the callbacks and arrays of the program that was *parsed last*. An entry now
  stores its closure. A miss also tries the closures of up to 8 other entries, so alternating values are not recompiled.
- Closure arrays were looked up in a copy of the globals from parse time, so a rebound global array stayed the old one.
- Constants that a nested function folds were not in the key of its caller. A nested `@dace.program` used the globals from
  the time of its decoration.
- `if ready():` *called* `ready` while parsing and folded its result. Conditions, assertions, f-strings and arguments are
  now only folded if they call pure functions, and if no operand has special methods written in Python.
- Attributes of the objects in an unrolled list raised `NameError` at call time (`for o in cfg.objects: A += o.value`).
- `self.array += 1` in a method changed the array from parse time (semantics F10).

The analysis (rule 2):

- `_VALUE_LIBRARIES` is replaced by a short list of modules. Their functions return plain values only if they receive plain
  values. An attribute that is assigned to an object that was not found counts as a change of anything.
- Special methods of operators, conditions, loops, f-strings and built-in functions are analyzed, and methods that a library
  can call on an object it receives.
- Installed packages are not analyzed, unless the program belongs to them. An error, such as `RecursionError`, means "could
  change anything". Limits: 24 nested results, 5000 functions per question, 1000 callees.
- If a function replaces an object, later results that depend on this object count as "anything". The objects that a
  positive result depends on are in the cache key.

## Decisions

- Numbers that only the constructor assigns (`constant_attributes.py`) stay constants after an *opaque* call, and the
  existing check raises `RuntimeError` if they did change. Rule 1 read literally would re-read them, which would turn sizes
  and configuration branches into run-time values after each opaque call. If the opaque store names the attribute
  (`typing.cast(Model, m).scale = v`), the number is read again.
- Arrays and objects are checked, not re-read, after an opaque call that does not name them: a loud `RuntimeError`.
- The plan says "a short allow-list of functions"; this is a list of modules plus the condition on the arguments.
- "The program's own package" is everything outside of `site-packages` and the standard library, plus the program's package.
- `dace.inline(f())` and `dace.unroll(f())` still run `f` while parsing, since the user asks for it.

## Changed tests

- `rebound_values_test.py`: `test_replaced_values_are_errors` asserted the `DaceSyntaxError` that rule 5 removes. It now
  compares the same programs with CPython.
- `call_analysis_test.py`: `index_into_new_list` got a type hint. `len(x)` of an unknown object can run any code.

## Tests added

- `wp6_folded_values_test.py`: changes between calls; each program runs with the initial, changed and initial values.
- `wp6_changes_during_call_test.py`: changes during a call, through casts, containers, special methods and libraries.

## Files outside the ownership of WP6

`parser.py` (cache lookup, current globals), `common.py` (closure), `nextgen/lowering/rules/calls.py` (one argument),
`nextgen/semantics/values.py` (operators of objects with special methods become callbacks; WP2 owns this file).

## Cost of a cached call

Minimum over 400 calls, in microseconds, under load:

| Program | Key before | Key after | Call before | Call after |
| --- | --- | --- | --- | --- |
| One array argument | 14.8 | 17.6 | 137.8 | 133.6 |
| Method with an unrolled list, a helper, three attributes | 127.6 | 116.8 | 377.3 | 366.4 |

## Remaining

- `canonical_pipeline_f10_generator_header_call` (WP8, WP6): `GeneratorInliner` still evaluates the loop header. No change
  of the cache key is needed: the global objects in the original source are part of it.
- An attribute whose unknown new number has another type is still a `TypeError` at run time.
- `LimitedSizeDict(size_limit=size)` in `cached_program.py` ignores `frontend.cache_size` unless `size` is given, so the
  cache is not limited. Not changed; now that more values are in the key, this matters more.
- An inlined callee is preprocessed twice. A value that only the second time folds is not in the key.

## Probes

Flipped to `ok` (their lines are removed from `expected_failures.txt`): `attribute_set_by_callee`,
`folded_global_list_between_calls`, `global_function_rebound_between_calls`, `conditional_import_alias_reviewer`,
`toplevel_frontend_f2_pandas_callback`, `toplevel_frontend_f3_local_import_value`,
`toplevel_frontend_f7_rebound_array_attribute`, `architecture_f7_option_changed_between_calls`. No baseline-`ok` probe
changed its status.

Callback counts of baseline-`ok` probes that rose:

- `conditional_import_alias` 1 -> 3: imports in branches are callbacks now (rule 4). It was only `ok` for its one input.
- `returns_function_result_object` 3 -> 4: `Vec3(1, 2, 3).z` ran the constructor of the user's class while parsing.

## Verification

The last commit with frontend code is `e8b16bbc6`; later commits only change documentation and this report.

- Full probe suite against the baseline on `e8b16bbc6`: 497 probes, 10 changed, 0 regressed. During this run, `folding.py`
  had an additional check for data classes for a short time, which was then reverted. A few probes ran with it.
- 28 related files in `tests/python_frontend/nextgen`: 587 passed, 13 failed. Eight failures (`test_force_callbacks`, CMake
  configuration) also occur at the baseline, five need `mpi4py`, which is not installed.
- 17 related files in `tests/python_frontend`: 270 passed, 1 failed (needs `cupy`).
- The two new test files: 78 passed (one commit earlier; only expected failures and the order of one import changed since).
- Six files that cover preprocessing and the cache, with the classic frontend: 91 passed, as at the baseline.
- Not run: the full `tests/python_frontend/nextgen` directory, `tests/numpy`, and parallel parsing with threads.

## Follow-up: guard after tasklets in called functions

The full `nextgen` run of the lead failed in `explicit_dataflow_test.py::test_values_as_tasklet_inputs`: a program without
callbacks at the baseline got checks of the global constant `FILL_VALUE` after each call of `fill`.

- Cause: `fill` contains `with dace.tasklet: local << value`. The analysis of operators (rule 2) treated the memlet as a
  call of `__lshift__` of the unknown object `local`, so `fill` "could change anything". No Python code runs there, so the
  check was not needed. The test was right and is unchanged.
- Fix (`b1fde5dc3`, `call_analysis.py`): operators and calls within tasklets are ignored, including functions with the
  decorators `dace.map`, `dace.tasklet` and `dace.consume`. The parameters of these and of `dace.mapscope` and
  `dace.consumescope` functions are plain values.
- Test: `test_explicit_dataflow_changes_nothing`, with a tasklet, a map and a map scope. All three fail without the fix.

Verification on `b1fde5dc3`, which replaces the statements above about the final commit:

- Full probe suite against the baseline, without edits during the run: 497 probes, 10 changed, 0 regressed, with the same
  callback counts as before. No other baseline-`ok` probe has more callbacks.
- `explicit_dataflow_test.py`, `callback_budget_test.py`, `call_analysis_test.py`, `rebound_values_test.py` and both WP6
  test files: 227 passed, 1 expected failure. Afterwards only the new test was made stricter, and it was run again.
