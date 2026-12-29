# WP4: Function-level fallback

Started from `16242854f` (branch `fix/wp4-function-fallback`, frontend code identical to `73d56b1f8`).

## Commits

- Function-level fallback: outer variables, nested generators, double-starred calls, recursion, whole-program fallback
- Fall back to a callback of the function if inlining a program fails; strict fallback in tests
- Tests and documentation of the function-level fallback; statements that change the shape of an argument
- All names of a list see changes by callbacks
- Lists changed by methods in callbacks, and slices of lists, are Python objects
- Report and expected failures after the full probe run

## Target design

1. **Statement: done.** `find_disallowed_statements` ignores `yield`/`await` in nested functions and `**` arguments in
   nextgen mode. A call with `**` is an ordinary callback statement. `**kwargs` of the program itself is expanded to
   explicit keywords. A list that a nested function captures, or a callback modifies (`x[0] = 1`,
   `x.append(1)`), becomes a Python object, for all of its names (`_replace_list_by_object`, needed for `generator_laziness` and `augassign_side_effect_index`).
2. **Global and nonlocal assignment: done**, in the new module `nextgen/canonical/outer_variables.py`, before global names
   are resolved. Assigned globals are items of the real module dictionary, variables of an enclosing function are the
   contents of the real cell, and program variables that a nested function assigns live in a shared `Variable` object.
   Nested functions are never inlined if they contain a statement, so the "ordinary assignment" case of the plan does not
   occur. `ReboundValueReader` decides which later reads and callees see the new value. Attributes and items of objects
   (`self.count += 1`, finding F8) use the same path. Numbers that the program assigns are read as Python objects unless a
   type hint declares them, because their type can change.
   Not compiled: `import`, `def`, `class`, `:=`, `except ... as` and `match` captures that bind such a variable. They raise
   a `DaceSyntaxError`, so the program runs at level 4.
3. **Callee: done.** Errors while inlining the body roll back and call the original function in a callback. Programs that
   cannot be preprocessed, and self-calls of the top-level program, become callbacks in `CallTreeResolver`. The rollback is
   today's checkpoint; containers of the failed attempt remain (`TODO(WP3)`).
   A callee that changes the shape of an argument is excluded (`CallerVisibleError`): a callback would not change the shape
   in the caller. It propagates to level 4.
4. **Program: done.** `DaceProgram.__call__` runs the original function if parsing or compiling fails, and warns once per
   program with the construct. Failures are remembered by argument types, so later calls do not parse again. Never after
   the compiled program or an SDFG hook started. `to_sdfg()` still raises.

The async wrapper is removed for nextgen only. The classic frontend still uses it, as the plan forbids changing it.

## Where the plan or the code differs

- `global` in a callback cannot work by keeping the statement: each callback has its own globals dictionary.
- A recursive program would run its compiled library again while it runs. `__call__` therefore continues in Python if the
  same thread already runs this program.
- `return x` for the shared variable failed in return lowering (WP9: returned attributes). Reads are calls
  (`variable.get()`), which also keeps Python's evaluation order.
- `A[f()] += 1` evaluated `f()` twice (WP8, canonical-pipeline F3). With the list fix this turned a rejection into a wrong
  result, so results of functions in the index are named once (`_name_called_indices`, `TODO(WP8)`).

## Strict mode

`frontend.strict_fallback` is read with a default of false (`parser.is_fallback_strict`); the key is not added to the
schema. `tests/conftest.py` and the probe harness set it to true, so that whole-program fallback cannot hide a failure.
`run_probes.py --fallback` runs the probes as users do. WP3 also edits `conftest.py`; keep one of the two.
In strict mode, level 3 still catches `UnsupportedFeatureError` and `DaceSyntaxError`, but not internal errors
(and never `DaceUsageError`).

There is no program-level fallback if the interpreter cannot give the right result or the user forbids it: explicit
dataflow, symbols in the body, `no_callbacks`, `typed_callbacks_only`, arguments that do not match the signature.

## Probes

Full run on `8dc76634d`, the last commit with a frontend change, in strict mode: 301 ok, 116 rejected, 72 wrong, 5 exc-mismatch, 3 crash (baseline: 250 ok, 154 rejected,
84 wrong, 5 exc-mismatch, 4 crash). 50 probes are fixed (51 with the data race `integer_array_assign_duplicates_last_wins`), none regressed, and none became wrong. By family, with splits:

- `async_await`: 1 probe (was rejected)
- `augassign_index_evaluated_once`: 1 probe (was wrong)
- `augassign_side_effect_index`: 4 probes (was rejected)
- `call_binding`: 3 probes (was rejected)
- `callback_returns_varying_types`: 2 probes (was wrong)
- `closures_and_nonlocal`: 4 probes (was rejected)
- `data_dependent_sizes`: 2 probes (was wrong)
- `generator_laziness`: 4 probes (was rejected)
- `generators`: 6 probes (was rejected)
- `global_statement`: 1 probe (was rejected)
- `integer_array_assign_duplicates_last_wins`: 1 probe (was wrong)
- `list_accumulator`: 1 probe (was wrong)
- `list_alias_append`: 1 probe (was wrong)
- `list_aliasing`: 4 probes (was rejected)
- `list_append_then_use`: 1 probe (was wrong)
- `list_item_assignment`: 1 probe (was rejected)
- `list_of_varying_length`: 1 probe (was crash)
- `list_ops`: 9 probes (was rejected)
- `raise_and_catch_custom`: 1 probe (was wrong)
- `tests_f7_recursive_program`: 1 probe (was rejected)
- `try_except_finally`: 1 probe (was wrong)
- `with_statement`: 1 probe (was wrong)

Remaining: `toplevel_frontend_f7_rebound_array_attribute` is rejected in strict mode and `ok` with `--fallback` (level 4).
Its native form is design item 5 of WP6, so `rebound_values.py` still raises. `list_aliasing` as a whole is rejected
(its splits are `ok`).

Callback counts of `ok` probes: `data_dependent_sizes__0` to `__3` and `__5` to `__7` have one more callback (4 to 5, 5
to 6). It creates the list object that `append` then changes; without it, `append` in a callback changes a copy, which
was wrong in `list_append_then_use` and `list_accumulator`.

## Tests

- New: `tests/python_frontend/nextgen/wp4_function_fallback_test.py` (37 tests).
- Changed, because the behavior changed as intended: `callback_execution_test.py` (`test_nonlocal_assignment`,
  `test_global_variables`: now run and compare instead of expecting an error), `python_semantics_test.py`
  (`test_modified_sequence`: likewise), `callback_autodetect_test.py` (the two async tests expect the coroutine to run,
  which CPython does not do; they now select the classic frontend).

Run on `8dc76634d`: 43 related test files (the new one, the nextgen files about calls, callbacks, closures, rebound
values, statements, parsing and NumPy style, and `callback_autodetect`, `callee_autodetect`, `method`,
`fields_and_global_arrays`): 933 passed, 14 failed because of missing packages (mpi4py 5, BLAS 8, cupy 1). The complete
nextgen directory and `tests/numpy` were not run.

## Files outside the ownership of WP4

- `rebound_values.py` (WP6): numbers that the program assigns are read without a fixed type.
- `call_analysis.py` (WP6): an assignment to `cell_contents` counts as one to the nonlocal variable.
- `canonical/passes.py` (WP8): `_check_declarations` removed; `_name_called_indices` added.
- `rules/callbacks.py` (WP2, WP5, WP11): `_replace_list_by_object`; `_python_function` moved to `preprocessing.py`.
- `rules/assign.py` (WP1, WP2): one error has another class (`CallerVisibleError`); slices of lists that are
  Python objects are objects (`_is_slice_of_object`).
- `tests/conftest.py`, the probe harness, and `pysupport.rst`, `differences.rst`, `pipeline.rst`.

## Known limits

- Lists: a list that is passed to a function which changes it, or stored by a callback, is still copied (WP2).
- Reading a deleted or undefined global raises `KeyError` instead of `NameError`.
- A local variable or nested function whose name is a C++ keyword (`double`) does not compile. Not caused by this package;
  users now get level 4.
- An array global that is replaced between two calls is stale if the program does not assign it (WP6, same at baseline).
- A remembered failure is not retried if a global variable changes such that the program would compile.

## Decisions

- A failed C++ compilation also falls back, including a broken compiler installation. The warning contains the message.
- Undecorated and decorated callees that assign outer variables run as one callback instead of being inlined.

## Rework after maintainer review

Decision: wrong uses of DaCe constructs are errors and never fall back. Started from `fceedcb41`.

`DaceUsageError` (in `dace/frontend/python/common.py`) is a subclass of `DaceSyntaxError`. These handlers let it pass:
level 4 (`DaceProgram.__call__`), both handlers of inlined callees (`rules/calls.py`), and the preprocessing of callees
(`CallTreeResolver`). The handler of statements only catches `UnsupportedFeatureError`. C++ compile failures still fall
back.

The twelve sites of the architecture report were all confirmed as misuse:

| Site | Error |
| --- | --- |
| `rules/control_flow.py`, `_lower_map_loop` | `return` in a map |
| `rules/control_flow.py`, `_reject_in_dataflow_scope` | `break`, `continue` in a map or consume scope |
| `rules/dataflow_explicit.py` (7) | two intrinsic codes, symbol as memlet target, assignment to a symbol in a tasklet, container without a memlet, callback that returns an array, duplicate connector, unknown language |
| `rules/calls.py`, `_check_argument_sizes` | argument smaller than declared |
| `emitter.py`, `CallbackNotAllowedError` | `no_callbacks=True`; this class is now a subclass of `DaceUsageError` |
| `rules/callbacks.py`, `_report_untyped_result` | `frontend.typed_callbacks_only` |

Added sites:

- `canonical/cpa.py`, `check_scope_exits`: exits from maps and consume scopes, before canonicalization. Otherwise a callee
  with `return` in a map, or a map within `try`, became a callback before the check during lowering.
- `canonical/passes.py`: `@dace.map` and `@dace.mapscope` functions without matching ranges, and malformed consume
  functions. They became callbacks that defined the function without running it.
- `rules/control_flow.py`: `dace.map` without an upper bound.
- `rules/dataflow_explicit.py`: memlet without a local connector; consume scope of something that is not a stream.
- `call_dispatch.py`: invalid calls to `dace.*` functions (`dace.reduce`, `dace.atomic`, `dace.ai`, ...) and to stream
  methods; `replacements/reduction.py` (also a new check: a reduction lambda needs two parameters),
  `replacements/streams.py`, `replacements/misc.py`; `frontend_nodes.py` keeps the class of errors in the conversion.
- `memlet_parser.py`: number of accesses, two local variables, two containers.
- `preprocessing.py`: `dace.unroll` with `break`, `continue` or `else`; `dace.inline`; `dace.always_inline`; consume
  loops; fields of a `dace.struct`; assignment to a `dace.compiletime` parameter.
- `rebound_values.py`: a called function changes a `dace.compiletime` value, or a value that a tasklet or `dace.unroll`
  uses.
- `parser.py`: arguments whose shapes give one symbol different values (`InconsistentSymbolsError`, still a `ValueError`).

Not misuse, so these still fall back: unknown memlet containers (the interpreter may have them), `dace.map` with one
target for several ranges (valid Python), generic `type` aliases, `Union` hints, return shapes and types.

If a program also contains something that cannot be compiled and is found first (such as `yield`), the fallback runs
before the wrong use is found.

Tests: `tests/python_frontend/nextgen/wp4_usage_errors_test.py` (77 tests, with fallback enabled): each site in the program
itself and through two inlined callees, and two tests that C++ compile failures still fall back. Changed tests:
`consume_test.py` (a malformed consume function is an error instead of a callback that does nothing) and
`assignment_statements_test.py` (two tests expected an error for `self.scalar += 1`, which is supported since WP4).

Verification. The last frontend change is `f09b9576d`; later commits only change tests and documents.

- Full probe run on `8266181e1` (`--compare baseline.jsonl -j 2`, strict mode): 301 ok, 116 rejected, 72 wrong, 5
  exc-mismatch, 3 crash; 0 regressed, the same counts as before the rework.
- The strict run never uses level 4, so the 116 rejected probes were also run with `--fallback`. None of them raises
  `DaceUsageError`, so no probe relied on a misuse error that fell back. With fallback, 25 are `ok`; 75 count as `wrong`
  only because DaCe prints "Failing SDFG saved for inspection" to stdout before the fallback (return values and
  arguments agree); 16 fail while the compiled program runs, where level 4 must not start.
- 1450 tests in the related files, including both WP4 files: 1427 passed, 22 failed. Three of these were outdated
  expectations, which are fixed; those files and the usage tests were run again (100 passed). The other 19 need mpi4py,
  BLAS, cupy or CUDA. The complete nextgen directory was not run.
