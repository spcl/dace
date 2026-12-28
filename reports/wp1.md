# WP1: Alias and value-identity model

Started from `16242854f` (`fix/base`).

## State of the target design

| Item | State | Where |
| --- | --- | --- |
| Alias registry | done | `semantics/aliases.py` (`AliasRegistry`), `ProgramContext.aliases` |
| Rule 1, rebinding allocates | done | `ProgramContext.is_captured`, `rules/assign.py` `prepare_name_target`, `mechanisms/loop_carried.py` |
| Rule 2, constants do not fill arrays | done | `prepare_name_target`; the fill remains for `dace.ndarray(...)` and type hints |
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
- Rule 7 says that undecided cases become callbacks. Each callback receives new array objects, so `is` would always be
  False there. Undecided cases compare pointers in generated code instead (also correct for `f(A, A)`). In maps, or if a
  reference can be a view of the other operand, the program is rejected with `DaceSyntaxError`.
- Not in the plan, but wrong for the same cause and fixed: `x += 1` on a name that branches merged, `x = A[0:5]; x = x * 2`
  wrote into `A`, `y += b` with another type on a view was lost, views of a reference that is set again, unpacked tuple
  results were copied, a view that depends on the variable of a finished loop (now a callback).

## Files outside the ownership

- `dace/transformation/passes/reference_reduction.py`: removes a node that `ReferenceToView` left isolated.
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

## Remaining

- `x` in `T = (x, A); x = A * 2; T[0]` is still the new `x`: elements of sequences are names (WP2).
- Calls to an SDFG (`inline=False`, `function_call_regions=False`) still return copies.
- Python functions that keep an array argument (`log.append(x)`) are not recorded (`record_escape`, WP5). Objects that
  outlive the program can refer to memory that was released.
- A name bound to an argument, rebound in a loop that runs zero times, and then written: the write reaches a copy.
- A callback that assigns a name bound to an array still copies the result into a new array, not an alias.
- `declared` references that a loop exchanges are not known to be different, so an overlapping operation copies.
