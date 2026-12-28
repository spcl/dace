# WP4: Function-level fallback

Started from `16242854f` (branch `fix/wp4-function-fallback`, frontend code identical to `73d56b1f8`).

## Commits

- Function-level fallback: outer variables, nested generators, double-starred calls, recursion, whole-program fallback
- Fall back to a callback of the function if inlining a program fails; strict fallback in tests
- Tests and documentation of the function-level fallback; statements that change the shape of an argument
- All names of a list see changes by callbacks
- Report and results of the full probe run

## Target design

1. **Statement: done.** `find_disallowed_statements` ignores `yield`/`await` in nested functions and `**` arguments in
   nextgen mode. A call with `**` is an ordinary callback statement. `**kwargs` of the program itself is expanded to
   explicit keywords. A list that a nested function captures or a callback modifies becomes a Python object, for all of
   its names (`_replace_list_by_object`, needed for `generator_laziness` and `augassign_side_effect_index`).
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
In strict mode, level 3 still catches `UnsupportedFeatureError` and `DaceSyntaxError`, but not internal errors.

There is no program-level fallback if the interpreter cannot give the right result or the user forbids it: explicit
dataflow, symbols in the body, `no_callbacks`, `typed_callbacks_only`, arguments that do not match the signature.

## Probes

@@PROBES@@

## Tests

- New: `tests/python_frontend/nextgen/wp4_function_fallback_test.py` (36 tests).
- Changed, because the behavior changed as intended: `callback_execution_test.py` (`test_nonlocal_assignment`,
  `test_global_variables`: now run and compare instead of expecting an error), `python_semantics_test.py`
  (`test_modified_sequence`: likewise), `callback_autodetect_test.py` (the two async tests expect the coroutine to run,
  which CPython does not do; they now select the classic frontend).

## Files outside the ownership of WP4

- `rebound_values.py` (WP6): numbers that the program assigns are read without a fixed type.
- `call_analysis.py` (WP6): an assignment to `cell_contents` counts as one to the nonlocal variable.
- `canonical/passes.py` (WP8): `_check_declarations` removed; `_name_called_indices` added.
- `rules/callbacks.py` (WP2, WP5, WP11): `_replace_list_by_object`; `_python_function` moved to `preprocessing.py`.
- `rules/assign.py` (WP1, WP2): one error has another class (`CallerVisibleError`).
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

## Open questions

- Should level 4 also apply to `DaceSyntaxError`s about misuse of DaCe (for example, a changed `dace.compiletime` value)?
  It does now, because no type of error distinguishes them from valid Python that is rejected.
