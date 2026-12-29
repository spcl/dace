# Integration step 3: WP7 (flow-sensitive facts inside a function)

Merged `fix/wp7-flow-facts` into `fix/integrated`, which contained WP3, WP1 and WP2.

## Commits

- `ec106a45e` the merge
- `219a79601` sequences with numbers and Python objects; tests of WP7 together with WP1, WP2 and WP3
- this report

## Conflicts

| File | Resolution |
| --- | --- |
| `lowering/registry.py`, `lowering/fallback.py` | WP3. `typed_targets` of WP7 is reset for each statement and restored by rollbacks. A rollback also removes the container that it names, so `_assign_new_container` registers the new one, and an attempt remembers the type if WP7 inferred it |
| `rules/callbacks.py` | See below |
| `mechanisms/loop_carried.py` (`_write_back`) | WP7 stores symbols and numbers at the end of an iteration. WP1's check of the copy and its registry entry apply to the stored container |
| `rules/assign.py` | WP2's binding of sequences, WP7's `record_value`. `reversed_copies` stays deleted (WP1) |
| `semantics/context.py`, `__init__.py` | `NameFacts` (WP7) next to `live_names` (WP1) and `sequences` (WP2) |
| `semantics/joins.py`, `semantics/none_tests.py` | Both changes |
| `expected_failures.txt` | Without the lines that either side removed (11 of WP7) |

- **`bind_static`:** WP3 and WP7 both handled `x = [x, x]`. WP3's renaming stays in `bind_static`. WP7's rejection of
  cycles follows it, for cycles through other sequences. WP7's renaming in `lower_assign` is not needed.
- **Callback results:** `_replace_container` of WP7 replaces `_replace_array_by_object` and its list of reasons.
  - Whether something else refers to the array comes from WP1's `is_captured`.
  - Reversed views only exist in the frontend, so a callback never writes to their container.
  - Lists of WP2 are created before names get new containers, so that other names of a list still refer to it.
  - All inputs are collected before a name refers to its result. The previous value gets another name everywhere, also
    in tuples and lists that contain it.
- **`symbolic_scalar_values`:** it is an attribute of `ProgramContext`, so WP3's journal already reverts it, as well as
  `name_facts`. `typed_targets` belongs to `LoweringState` and is part of `Transaction`.
  `test_rollback_restores_everything` compares all three, with two more programs.
- **Identity and None:** arrays are compared through the registry (WP1). None tests of Python objects run in the
  interpreter (WP7).

## Semantic conflicts fixed

- `static_values.py` (WP2) added a name to `python_number_names`, which is immutable in WP7. This merged without a textual
  conflict. It now calls `ProgramContext.record_python_number`.
- `if ...: pair = [n, x]`, where `x` is a Python object and `n` a number: storing the sequence after the branch raised an
  `AttributeError` in `result_type_of`. It is unsupported now, so the branches become a callback.

## Tests changed

- `wp3_transactional_fallback_test.py::test_fallback_with_break_and_continue` expected a callback, but WP7 no longer merges
  names that nothing reads after the branches. The program now reads the arrays, so that it tests the fallback again.
- New: 9 programs in `wp_integration_test.py`.

## Verification

- **Probes** (at `219a79601`): 327 of 497 `ok` (step 2: 317, WP7 alone: 263, baseline: 250). Lost list empty, 0 regressed
  against the baseline. All probes of WP7 are `ok`, with `rebinding_types` and `rebinding_types__1`. The data race
  `scatter_duplicates_last_wins`, which passed in step 2, is `wrong` this time. `expected_failures.txt` needed no other change.
- **`tests/python_frontend/nextgen`** (at `219a79601`): 1493 passed, 13 failed, 1 xfailed. The failures are the 13 of the base.
- **13 files of `tests/python_frontend`** that use `preprocessing.py` (arguments, default values, global folding, methods,
  loops, unrolling, ...): 214 passed, 1 failed (`test_gpu_callback` needs `cupy`).
- **Random programs** with aliases, lists, optional values, callbacks, loops, branches and `try`: 500 programs compared with
  CPython, no wrong result. 3 were rejected: one is the sequence above, now fixed, and two are the loop variable below.
  The scripts are not in the repository.
- **`tests/schedule_tree`, `tests/transformations/interstate`, `tests/passes`:** not run, as the merge changes no code
  outside of `dace/frontend`.
- `git diff fix/base -- dace/transformation` is empty.

More callbacks than in step 2: `short_circuit_skips_callbacks` (4 to 10, as on WP7 alone) and `rebinding_types__0` (1 to 3; 2
on WP7 alone, as WP2 also copies the element of the list). `lowering_rules_f6_break_in_fallback_if` needs none (1 before).

## TODOs

- Resolved: none; no comment refers to WP1, WP2, WP3 or WP7.
- Left: `TODO(WP9)` in `rules/callbacks.py` (`_names_with_same_type`), `TODO(WP5)` in `rules/callbacks.py`
  (`_keep_allocated`), `TODO(WP8)` in `canonical/passes.py` (`_hoist_calls_in_index`).

## Defects found that are not from the merge

- **Loop variable:** if a loop has no effect, and a later callback assigns its variable again, the program fails with
  `Missing program argument "i"`. The callback reads the previous value, but `EmptyLoopElimination` removes the loop that
  defines the symbol. This also happens on WP1 and WP7 alone. The pass must not be edited, so the frontend has to store the
  value in a container. WP7 makes it more frequent, as more loops are callbacks.
- **Default values:** any use of a parameter with a list or tuple as its default value (`xs=(1, 2)`) raises a `NameError` in
  `cached_program.py` when the cache key is created. This also happens on WP1, WP2 and WP7 alone (WP6).
- **Returns:** a function that returns a number on one path and an object on another is still rejected (WP9).
