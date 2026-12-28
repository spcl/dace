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
| F10 | done | The real cause was `iterators.closure_value`, which evaluated any expression below an attribute (`f().x` called `f`). Other passes had the same problem. Generator arguments are evaluated in call order |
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

## Files outside of `canonical/`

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

## Remaining, not caused by canonicalization

- An inlined function that unpacks an array of a symbolic size reads the elements before the exception is raised, like all
  other statements after a native `raise` in an inlined function.
- Found while testing, wrong at baseline too: `prev = cur = np.zeros(4)`, then `prev = cur; cur = prev + A` in a loop
  makes both names the same array (WP1). `if A[0] < 5: a, b = A[:2]` / `else: a, b = 1.0, 2.0` followed by
  `return a - b` returns an array of zeros (WP3/WP7).
- F11 and F12 (size of callbacks, canonical code in callbacks) are not part of the package.
