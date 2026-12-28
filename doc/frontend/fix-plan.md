# Fix plan: DaCe PR #2352 STree frontend (handoff for Opus)

Dec 28, 2026 · @Tal

## Purpose and how to use this document

This document hands the correctness and completeness fixes for spcl/dace PR #2352 (branch `pyfrontend2`, the schedule-tree-based Python frontend) to engineering agents. It covers the 26 ranked issues of the review and the causes behind the 106 rejections of valid Python. Splitting the PR and removing bloat are out of scope and get a separate document.

The work is cut into 14 work packages, WP0 to WP13. WP0 is a short prerequisite; WP1 to WP13 are independent and can run in parallel, one agent session and one branch each. A final integration step merges them.

If you are an agent assigned a package:

1. Read this section, “Ground rules” and “Work-package map” in full, then only your own package. Read another package only where yours names it under “Boundaries”.
2. Treat line numbers as hints. They refer to commit `73d56b1f8`; search by the symbol name given next to them.
3. Reproduce every listed probe failure before changing code. If a probe already passes, say so in your report and find out why before assuming the issue is gone.
4. Fix the root cause described under “Target design”. A patch that makes the listed probes pass while leaving the described cause in place is not done.
5. Finish with the report described under “Ground rules”.

The design rule that decides every doubtful case, in this order: a correct result compiled natively; else a correct result through a callback into the interpreter; else the same exception CPython would raise. A silent wrong result is never acceptable, and an error for valid Python is acceptable only where this document says so.

Source material, all in `dace-pr2352-review.zip`:

- `findings/<slice>.md`: the nine line-level review reports. This document cites them as, for example, “semantics F2”. Each finding has evidence and a repro.
- `reviewer-repros/<slice>/`: the scripts behind those findings.
- `probes_*.py`, `harness.py`, `run_probes.py`: the differential probe suite. Probe names in this document are function names in those files.
- `results/*.jsonl`: probe results at `73d56b1f8`, the baseline.

## Ground rules

### Repository and build

- Repository `spcl/dace`, branch `pyfrontend2`, reviewed at `73d56b1f8`. If the branch has moved, work on its current head and note the commit in your report.
- Branch from `fix/base` (created by WP0) and name your branch `fix/wp<N>-<slug>`, for example `fix/wp1-alias-model`.
- Build: `pip install -e .`, then `git submodule update --init dace/external/moodycamel`. Without that submodule every compile fails on a missing header.
- Review environment: Python 3.13, NumPy 2.5, GCC, CPU only. With NumPy 2.5, `np.linspace(...)` returns a view that DaCe refuses as an argument; add `.copy()` in test inputs.
- The new frontend is selected by `frontend.use_nextgen` (default `true`). New code lives in `dace/frontend/python/nextgen/` (`canonical/`, `semantics/`, `lowering/`). Paths below are relative to that directory unless they start with `dace/`.
- Orientation: `doc/frontend/pipeline.rst`, then the “Architecture as built” section of the review, which lists three control loops and eight fix-up passes the design document omits.

### The probe suite

Each probe is an undecorated Python function. The harness runs the same function object under CPython and through `dace.program`, and compares return value, arguments after the call, stdout, declared global state and exception type. It records every callback and the reason the frontend gave for it.

```
python run_probes.py probes_reviewers -k inlined_call_returns_alias   # one probe
python run_probes.py probes_python probes_numpy probes_callbacks probes_reviewers -j 2 -o out.jsonl
python run_probes.py probes_numpy --classic                            # classic frontend
```

Statuses are `ok`, `wrong` (differs from CPython with no error), `rejected` (DaCe raised, CPython did not), `exc-mismatch`, and `crash` (process died or timed out). Every probe runs in its own process with a timeout, so memory-safety and hang probes are safe to run.

### Acceptance protocol for every package

1. Every probe listed under your package’s “Acceptance” has status `ok`.
2. No probe that is `ok` in the baseline changes status. Compare your full run against `results/*.jsonl`.
3. Many baseline probes return a tuple and are rejected only by return lowering (WP9). Until WP9 is merged, judge such a probe by its split probes, named `<probe>__<k>`, one per returned expression.
4. The callback count of a baseline-`ok` probe does not rise, unless the extra callback is what makes a wrong result correct. List every such case in your report.
5. The PR’s own tests pass: `pytest tests/python_frontend/nextgen -q` (about 10 minutes serial), plus `tests/numpy` and `tests/python_frontend` for files you touched. Where an existing test asserts on structure (node types, callback counts) and your fix legitimately changes it, change the assertion and say so in the report. Never change an expected value that CPython agrees with.
6. Each fixed defect gets a regression test that executes and compares against the same function run by CPython. Put new tests in a new file named after your package so branches do not collide.
7. Where behaviour described in `doc/frontend/differences.rst` or `pysupport.rst` changes, update the document in the same branch.

### Things not to do

- Do not make a probe pass by special-casing its shape. Each package names the mechanism to build.
- Do not widen `except Exception` blocks or add new ones outside the single transaction mechanism of WP3.
- Do not add `frontend.*` configuration options. WP3 adds exactly one; no other package adds any.
- Do not edit files owned by another package beyond what “Boundaries” allows. If you must, keep the edit minimal and list it in your report.
- Do not modify the classic frontend (`newast.py`) except in WP13.
- Do not delete subsystems (rebound-values analysis, parallel parsing, write-conflict pass). Removal belongs to the later cleanup.
- Do not commit to `pyfrontend2` or `fix/base` directly, and do not push or open pull requests unless the person running you asks.

### Report format

End your session by writing `reports/wp<N>.md` on your branch with: the commit you started from; commits made, one line each; probes flipped to `ok`; probes still failing and why; tests added; callback-count changes; files touched outside your ownership; decisions you made where this document left a choice; open questions for the maintainer.

## Work-package map

Issue numbers are those of the review’s Issues section. Size is a rough guide: S is a day of agent work or less, M is several sessions, L is a redesign of one subsystem.

| WP | Title | Issues | Rejection causes | Owns | Size |
| --- | --- | --- | --- | --- | --- |
| 0 | Baseline probes in the repo |  |  | `tests/python_frontend/nextgen/differential/` | S |
| 1 | Alias and value-identity model | 1, 2, 4, 5, 6 | Write through a reversed view | Alias registry in `semantics/context.py`; `lowering/mechanisms/overlap.py`; rebinding in `lowering/rules/assign.py`; call-result binding in `rules/returns.py` and `rules/calls.py`; `lowering/emitter.py` view tables | L |
| 2 | Lists and tuples with value semantics | 3, part of 7 and 22 | Lists as compile-time sequences (14) | `semantics/values.py`; sequence handling in `rules/assign.py` and `rules/callbacks.py` | L |
| 3 | Transactional fallback and loop re-lowering | 13, 22, 23 | Internal errors surfaced (15) | `lowering/registry.py`, `fallback.py`, `dispatch.py`; snapshot and restore in `semantics/context.py`; `mechanisms/loop_carried.py`; `rules/control_flow.py` | L |
| 4 | Function-level fallback |  | Whole function refused (11); global and nonlocal assignment (4) | `dace/frontend/python/preprocessing.py` disallowed-statement handling; `dace/frontend/python/parser.py` entry point; callee preparation in `rules/calls.py` | M |
| 5 | Callback runtime safety | 8, 9, 18 |  | `dace/dtypes.py` trampoline; `dace/codegen/compiled_sdfg.py`; `dace/runtime/include/dace/exception.h`; callback effect model in `treenodes.py`; `mechanisms/reachable_arrays.py` | M |
| 6 | Folded globals and attributes | 10, 24 |  | `dace/frontend/python/call_analysis.py`, `rebound_values.py`, `cached_program.py`; import and global resolution in `preprocessing.py` | L |
| 7 | Flow-sensitive facts inside a function | 7, 14, 19 |  | Pre-analyses and `same_meaning` in `semantics/context.py`; `semantics/none_tests.py`, `type_hints.py`, `inference.py` | M |
| 8 | Canonicalization | 11, 15, 16 |  | `canonical/` | M |
| 9 | Return lowering | 12 | Return of an object attribute (43); mixed tuples (2); `return A[mask]` (1) | Program-level returns in `rules/returns.py`; return conversion passes; `canonical/exits.py` return slots | M |
| 10 | NumPy and scalar fidelity | 17, 20 | Slice bounds (2); constant index out of range (2); NumPy internal errors | `lowering/access.py`, `call_dispatch.py`; `mechanisms/advanced_indexing.py`, `elementwise.py`; `dace/frontend/python/replacements/` | M |
| 11 | Python objects inside callbacks |  | Classes in callbacks (7); untyped result sliced (3); comprehension names | Callback construction in `rules/callbacks.py`; `mechanisms/opaque_values.py` | M |
| 12 | Write-conflict resolution and compiler flags | 21, 25 |  | `dace/transformation/passes/write_conflict_resolution.py`; its call in `tree_to_sdfg.py`; `dace/codegen/compiler_family.py` | M |
| 13 | Legacy syntax and shared-code regressions | 26 |  | `dace/frontend/python/memlet_parser.py`; shift-statement handling; `doc/frontend/differences.rst` | S |

### Conflict zones

The packages are independent in purpose but several touch the same files. Stay inside the functions named for your package.

| File | Packages | Who owns what |
| --- | --- | --- |
| `lowering/rules/assign.py` | 1, 2, 7, 8, 10 | WP1: `prepare_name_target` and rebinding. WP2: `bind_static`. WP7: annotated assignment. WP8: the tuple-target rule. WP10: advanced-index augmented assignment |
| `semantics/context.py` | 1, 3, 7 | WP1: `is_shared_array` and the new registry. WP3: `snapshot`, `restore`. WP7: `foldable_scalar_names` and `BindingSnapshot.same_meaning` |
| `lowering/rules/callbacks.py` | 2, 5, 7, 11 | WP2: static-sequence inputs. WP5: purity lists and the failure check. WP7: result containers. WP11: name resolution and objects |
| `lowering/rules/returns.py` | 1, 9 | WP1: `_materialize_return_value` for inlined calls. WP9: everything else |
| `dace/frontend/python/preprocessing.py` | 4, 6 | WP4: disallowed statements. WP6: `ImportResolver`, global folding, cache key inputs |
| `canonical/exits.py` | 8, 9 | WP8: break flags. WP9: return slots |

### Soft dependencies

No package needs another to be merged first. Where a package would benefit from another’s mechanism, it uses what exists today and leaves a comment `# TODO(WP<n>)` at the spot:

- WP1, WP2, WP9 and WP11 turn several hard errors into fallbacks. Use `raise UnsupportedFeatureError` and the existing checkpoint; WP3 later makes that path transactional.
- WP2 and WP5 need to know when an array or list escapes into Python. WP1 defines `record_escape` on the alias registry; until it is merged, WP2 and WP5 keep a local set with the same name.
- WP4’s program-level fallback and WP3’s internal-error fallback share one strict-mode switch. WP3 defines it; WP4 reads it with a default.

### Integration

Merge into `fix/base` in this order, running the full probe suite after each merge: WP3, WP1, WP2, WP7, WP9, WP11, WP8, WP10, WP5, WP6, WP4, WP12, WP13. The order puts the packages that own shared mechanisms first. After the last merge, resolve every `TODO(WP<n>)`, re-run all probes and the full `tests/python_frontend`, `tests/numpy`, `tests/schedule_tree` and `tests/passes` directories, and regenerate the baseline.

## WP0: Baseline probes in the repository

Put the probe suite into the repository as expected-failure tests, so that every later package proves its fix by deleting entries from one list.

### Steps

1. Create `fix/base` from `pyfrontend2`.
2. Copy `harness.py`, `run_probes.py`, `make_split.py`, `probes_python.py`, `probes_numpy.py`, `probes_callbacks.py` and `probes_reviewers.py` from the archive to `tests/python_frontend/nextgen/differential/`. Regenerate the split modules with `make_split.py` rather than copying them.
3. Port the reviewers’ failing programs that have no failing probe yet. Eight probes in `probes_reviewers.py` pass although the reviewer’s own program fails: `view_survives_rebinding_of_base`, `overlap_through_name_alias`, `index_array_aliases_target`, `promoted_scalar_after_branches`, `conditional_import_alias`, `callback_exception_stops_later_writes`, `callback_result_keeps_its_type`, `fallback_of_branch_containing_return`. For each, find the finding named in the probe’s docstring, take the program from `findings/` or `reviewer-repros/`, and add it as a second probe with the suffix `_reviewer`. Confirm that each new probe fails.
4. Add the remaining confirmed repros that have no probe: lowering-core F3, F4, F8; lowering-mechanisms F3, F5, F6; lowering-rules F4, F6, F7; canonical-pipeline F4 to F10 and F13 to F15; semantics F7, F8, F12; toplevel-frontend F2, F3, F7; non-frontend F4, F5, F6; tests F1, F7; architecture F7. One probe per finding, named `<slice>_f<k>_<slug>`.
5. Add `expected_failures.txt`: one line per failing probe with its status and the owning package, taken from the tables in this document. Change `probe_test.py` to mark those probes `xfail(strict=True)`, so that a probe that starts passing fails the run until its line is deleted.
6. Add `--compare <baseline.jsonl>` to `run_probes.py`: print every probe whose status or callback count changed and exit non-zero if a baseline-`ok` probe regressed. Commit the baseline as `baseline.jsonl`.
7. Add `loop_depth_parse_time.py` as a test that asserts a time bound, marked expected-failure for WP3.

### Acceptance

`pytest tests/python_frontend/nextgen/differential -q` passes with every known failure marked, and `run_probes.py ... --compare baseline.jsonl` reports no change on an untouched tree.

### Boundaries

Change no frontend code. If a ported repro passes, record that in `reports/wp0.md` with the finding it came from; do not drop it silently.

## WP1: Alias and value-identity model

Give the frontend one answer to “which storage can this name reach, and who else can reach it”, and route every write and every rebinding through it.

### Covers

Issues 1, 2, 4, 5 and 6. Findings: semantics F1, F7, F9; lowering-rules F1, F2; lowering-core F2; lowering-mechanisms F2, F3; toplevel-frontend F4.

### Root cause

Aliasing is represented five ways and no rule consults all of them:

- `ProgramContext.is_shared_array` (`semantics/context.py:550-561`) only asks whether another *name* is bound to the same container or the container is visible to the caller. It does not see views, references, tuple elements or objects held by callbacks.
- `emitter.views` records slices, and `mechanisms/overlap.py:_source` (lines 16-23, 78-84) follows only that table.
- `emitter.reversed_copies` with `_check_reversed_copies` (`lowering/emitter.py:103-105, 143-167`) treats `B = A[::-1]` as a copy and tries to detect misuse afterwards by emission order. It misses loops and raises `DaceSyntaxError` at line 161 for valid writes.
- Loop-carried names become references (`mechanisms/loop_carried.py:138-142`) that overlap analysis does not know.
- Inlined calls always copy their result into `__call_<f>_ret__return` (`rules/returns.py:224-254`, `_materialize_return_value`; `rules/calls.py:906-925`, `_bind_call_results`).

On top of that, `rules/assign.py:793-807` (`prepare_name_target`) reuses the old container when a name is rebound, including filling an array with a constant (`b = A; b = 0`).

### Target design

Add an alias registry to `ProgramContext`, included in `BindingSnapshot` so that it is saved and restored with bindings.

- For each container it records the set of storage roots the container may refer to, and how: the same storage, a view with a known index map (subset, stride, reversal), a reference that may point to one of several roots, an element of a tuple or list, or an object that escaped into Python.
- Queries: `roots(container)`, `may_alias(a, b)`, `is_captured(container)` (true if any other name, view, reference, sequence element, escaped object or the caller can reach the storage), and `index_map(container)` when the relation is exact.
- Updates: `record_alias`, `record_view`, `record_reference`, `record_escape`. WP2 and WP5 call `record_escape`.

Then apply these rules:

1. **Rebinding allocates by default.** `x = <expr>` binds a fresh container. Writing into the old container is an optimization allowed only when `not is_captured(old)`. Loop-carried rebinding such as `A = A + 1` in a loop must still reuse storage when nothing else can reach it.
2. **Rebinding to a constant never fills an array.** In `prepare_name_target`, when the name is bound to an array and the value is a compile-time scalar, bind a new scalar container. Keep the fill only for names that are `declared` (for example `b = dace.ndarray(...)` followed by `b = 0`).
3. **Inlined calls return aliases.** When the returned expression resolves to a whole container, a view or a reference, bind the result name as an alias of it and emit no copy. Copy only computed values. For several `return` statements that return different containers, use the existing reference merge in `semantics/joins.py`.
4. **Reversed and stepped views are views.** Bind `B = A[::-1]` as an alias with reversed axes; `DataAccess.reversed_axes` and `indexed_subset` (`lowering/access.py:915-918`) already translate such accesses. Delete `reversed_copies`, `_check_reversed_copies` and the error at `emitter.py:161`. Where an exact index map is not expressible, raise `UnsupportedFeatureError` for the binding so that the interpreter holds a real NumPy view.
5. **Overlap analysis asks the registry.** `_source` returns the root set. A reference overlaps every root it may point to. In `mechanisms/advanced_indexing.py:233-240` (`emit_scatter`), copy every index container that may alias the written container, as `lowering/dispatch.py:90-94` already does for gathers.
6. **`np.asarray` aliases.** In `dace/frontend/python/replacements/array_creation_dace.py:350-353, 409-414`, return the operand when no dtype or order conversion is requested.
7. **Identity is decided from the registry.** For `A is B` and `A is not B` on arrays (`semantics/none_tests.py:28-36`, `semantics/inference.py:354-361, 513-514`): same container with an identity index map gives `True`; two distinct fresh containers give `False`; everything else becomes a callback.

### Steps

1. Reproduce the acceptance probes and read the six findings.
2. Build the registry and its snapshot support, with unit tests on the registry alone.
3. Convert consumers one at a time in this order: `is_shared_array` callers, `overlap.py`, `emitter.views` users, loop-carried references, call results, reversed views. Run the `np.indexing` probes after each.
4. Apply rules 1 and 2, then measure: the callback budget tests and any test asserting in-place reuse show whether the optimization still fires.
5. Apply rules 6 and 7.

### Acceptance

Probes: `rebinding_alias_to_scalar_zero_fills_argument`, `rebinding_argument_to_scalar`, `inlined_call_returns_alias`, `view_survives_rebinding_of_base_reviewer`, `overlap_through_name_alias_reviewer`, `reversed_view_written_in_loop`, `asarray_is_not_a_copy`, `array_identity_test`, `index_array_aliases_target_reviewer`, `name_alias_is_same_array`. All `np.indexing` and `np.kernels` probes that are `ok` in the baseline stay `ok`, in particular `view_write_through`, `view_of_view_and_base`, `overlapping_slice_assign`, `overlapping_slice_augassign`, `same_array_passed_twice` and `stencil_2d_with_boundaries`.

### Boundaries and pitfalls

- Lists and tuples are WP2. Expose the registry API they need; do not change `StaticSequence`.
- Lifetime of arrays that escape into Python is WP5.
- Fresh containers on rebinding can add copies and allocations. Report any probe whose generated program gains an array copy.
- Arguments passed twice (`f(A, A)`) already work at run time; do not add compile-time assumptions that two arguments are distinct.

## WP2: Lists and tuples with Python value semantics

Make a tuple hold the values it was built from, and make a list behave as one mutable object shared by every name and callback that refers to it.

### Covers

Issue 3, the list half of issues 7 and 22, and the rejection cause “lists treated as compile-time sequences” (14 checks). Findings: architecture F1, F3a; semantics F3, F4; lowering-rules F5.

### Root cause

- `StaticSequence.elements` is a list of `ast.expr` (`semantics/values.py:23-28`). Every list or tuple literal is bound this way (`rules/assign.py:136-139`, `bind_static`). An element that is a name is looked up again at each use, so rebinding the name changes an existing tuple.
- Each callback receives a freshly built copy of the list (`rules/callbacks.py:341-352`). `append`, item assignment and aliases are lost. Where the frontend notices the mutation it raises `UnsupportedFeatureError` from inside the callback rule (line 346), which reaches the user. Where the mutation sits inside an opaque statement (`try`, `with`) it is not noticed and the list silently stays empty.
- `len(xs)` and loops over the list fold at compile time, so `while len(out) < n: out.append(...)` never terminates.

### Target design

1. **Snapshot at creation.** When a sequence is bound, each element that is a rebindable scalar name is copied into a fresh temporary. An element that is an array keeps referring to that array’s container, as in Python, and is registered with the alias registry as a sequence element. `Binding.version` exists and is never read; either use it or delete it.
2. **Decide before lowering which lists are real Python lists.** Add a pre-analysis next to the existing ones (`semantics/context.py:104-227`), computed from `name_flow` so that it sees inside opaque statements. A list is *interpreter-owned* if any of these holds: it is the base of a subscript store or `del`; it is the receiver of any method call; it is aliased by another name; it is passed to a call that is not inlined; a nested function or lambda captures it; any opaque statement mentions it; it is an argument of the program that is mutated; it is returned. When in doubt, it is interpreter-owned.
3. **Interpreter-owned lists are `pyobject` containers.** Their creation is a callback, and every later use (`len`, indexing, iteration, membership) is a callback or reads through one. This is slower and correct.
4. **Everything else stays static**, with snapshot semantics: literal lists iterated once, shape arguments such as `np.zeros([n, m])`, tuples. Tuples are always static unless they contain an interpreter-owned list.
5. **The callback rule never raises for sequences.** Delete the failure at `rules/callbacks.py:346`. If the pre-analysis missed a mutation, that is a bug in the pre-analysis; add an assertion that turns it into a callback for the whole enclosing statement under WP3’s mechanism.
6. **List arguments.** A list passed as a program argument and mutated in the program is a `pyobject` argument, so the caller’s list changes.

### Acceptance

Probes: `tuple_captures_values_not_names`, `list_literal_in_loop`, `list_append_then_use`, `list_alias_append`, `list_accumulator`, `list_item_assignment`, `list_of_varying_length`, `list_ops` and all its split probes, `list_aliasing`, `mutate_container_arguments`, `augassign_side_effect_index`, `try_except_finally`, `raise_and_catch_custom`, `with_statement`, `python_objects_through_native_code`, `callback_returns_varying_types`, `data_dependent_sizes`. Stay `ok`: `enumerate_zip_reversed`, `swap_and_unpack`, `late_binding_closures`, `higher_order`, `mutable_default_argument`.

### Boundaries and pitfalls

- Unpacking (`a, b = value`) is WP8.
- A native growable list is a feature, not part of this package. Do not build one.
- Many existing tests rely on static lists for loop unrolling over a literal list of arrays. Those must keep compiling natively; check the callback budget tests before and after.
- `rebinding_types` (`x = [x, x]`) recursed without bound in `semantics/inference.py:189`. Snapshot semantics should remove the cycle; confirm, and tell WP7 if it does not.

## WP3: Transactional fallback and loop re-lowering

Make “try to compile this statement natively, otherwise call back” a real transaction, so that a failed attempt leaves no trace and no frontend bug reaches the user as an error.

### Covers

Issues 13, 22 and 23, and the rejection cause “internal errors surfaced to the user” (15 checks). Findings: lowering-core F1, F5, F7; lowering-rules F6, F7, F9, F11; lowering-mechanisms F10; architecture F3, F5, F6; semantics F14.

### Root cause

- `lower_statement` (`lowering/registry.py:138-180`) catches only `UnsupportedFeatureError`. Any other exception from a rule aborts parsing.
- Rollback is partial. `ProgramContext.snapshot` (`semantics/context.py:622-634`) saves three fields: `bindings`, `static_values`, `constant_values`. Containers, symbols and the other side tables created by a discarded attempt remain. `emitter.rollback` (`lowering/emitter.py:269-279`) removes child nodes, warnings and rejected callbacks only. Eight handlers fall back with no rollback at all (listed in lowering-core F5).
- Per-statement state is shared across nesting. `state.promoted_scalars` and `state.index_arrays` are reset at the start of every statement, including nested ones, and the undo loop at `registry.py:165-169` replays a stale list after a compound statement. Result: issue 13.
- `resolve_access` is used as a query but emits nodes and defines symbols (`lowering/access.py:130, 246-286, 326-384`), so even a read-only question changes state.
- Rules mutate the canonical AST. `lower_for` rewrites `statement.iter.args` in place (`rules/control_flow.py:198-200`); after a rollback and retry the bound refers to a callback that no longer exists (`AttributeError`).
- Loop bodies are lowered, compared, rolled back and lowered again (`mechanisms/loop_carried.py:53-72`). With one rebinding per level the cost is exponential in depth: 236 s at depth 12.
- A compound statement that falls back at lowering time and contains `return`, `break` or `continue` becomes an invalid callback (`lowering/fallback.py:39-56`; only a bare `ast.Return` is handled).
- Some failures happen after lowering: nine `NotImplementedError` sites in `dace/sdfg/analysis/schedule_tree/frontend_nodes.py`, and SDFG validation errors.

### Target design

1. **One transaction object.** `with state.attempt(statement) as tx:` snapshots all mutable lowering state and restores all of it on failure. Either make `ProgramContext` and the emitter copy-on-write for the duration of an attempt, or lower into a scratch context and commit on success. Every existing fallback site uses it; there is no other rollback code.
2. **Blanket catch with a strict switch.** Inside an attempt, `UnsupportedFeatureError` means “not supported, call back”. Any other exception raised by frontend code also falls back, tagged `internal-error`, with a warning that carries the exception type, message and the innermost frontend frame. Add one option, `frontend.strict_fallback` (default `false`): when `true`, internal errors are re-raised. Set it to `true` for the repository’s own test runs through `conftest.py`, so that bugs stay visible in CI. Errors that describe genuinely invalid user code (misuse of DaCe constructs) still raise; the census in the architecture report under “Where native versus callback is decided” lists which raise sites are which.
3. **Frame-local statement state.** Save `promoted_scalars` and `index_arrays` on entry to `lower_statement` and restore them in a `finally`. Do this first; it fixes issue 13 by itself.
4. **Rules never mutate canonical statements.** Build a new `ast.For` in `lower_for`, as `_lower_iteration` already does. Audit the other rules for in-place edits of `statement`.
5. **Queries do not emit.** Split `resolve_access` into a pure resolution that returns the access plus the index reads that need symbols, and an explicit materialization step that rules call when they commit.
6. **Exits in fallbacks.** Route every compound fallback through `canonical/exits.extract_exits`, or escalate the fallback to the enclosing loop or function when the statement contains an exit.
7. **Loops lowered once in the common case.** Before lowering a loop, predict the rebound names from `name_flow(body).bound` (already used by `branch_facts.assume`) and create the carried containers up front. Keep the compare-and-retry as a safety net, and cache an inner loop’s result when the bindings on entry are unchanged.
8. **Late failures restart with the statement forced opaque.** When tree-to-SDFG conversion or validation fails, map the failure to its statement through provenance, mark that statement opaque and restart the pipeline, as the existing `RuntimeSizeError` restart does (`nextgen/__init__.py:153-171`). Bound the number of restarts. Move the preconditions of the nine `NotImplementedError` sites into lowering where that is simple.

### Acceptance

- Probes: `promoted_scalar_after_branches_reviewer`, `loop_bound_from_callback_nested`, `fallback_of_branch_containing_return_reviewer`, the lowering-rules F6 and F7 probes from WP0, `rebinding_types` (no `RecursionError`), `boolean_mask_read__2`, `ufunc_out_where_kwargs__3`, `linalg_solvers__0`, `matmul_dot_einsum__9`.
- After this package no probe is `rejected` with `RecursionError`, `KeyError`, `AttributeError`, `SyntaxError`, `InvalidSDFGNodeError` or `CompilationError`.
- `loop_depth_parse_time.py 12` finishes in under 2 seconds, and parse time grows linearly from depth 4 to 12.
- With `frontend.strict_fallback: true`, the repository’s nextgen tests still pass. Each test that now fails under strict mode is a real frontend bug: fix it or list it in the report.

### Boundaries and pitfalls

- Other packages remove specific causes of fallback; this package guarantees the fallback itself. Do not fix NumPy replacements here (WP10) or return lowering (WP9).
- A blanket catch can hide regressions. The strict switch in CI is part of the deliverable, not optional.
- Snapshot cost: semantics F14 notes quadratic snapshots. Measure parse time on the largest sample (`samples/`) before and after.

## WP4: Function-level fallback

Give the frontend a last resort above the statement: a callee, or the whole program, that cannot be compiled runs in the interpreter instead of raising.

### Covers

Rejection causes “whole function refused” (11 checks) and “assignment to an enclosing or global variable” (4 checks). Findings: toplevel-frontend F7, F8, F14; canonical-pipeline F16; tests F7; architecture F3.

### Root cause

- Shared preprocessing rejects whole functions that contain `yield`, `await` or a call with `**kwargs` (`dace/frontend/python/preprocessing.py:2057` `DISALLOWED_STMTS`, `:2069-2072`, `:2372-2383`). For a callee this converts the callee into a callback; for the top-level program there is nothing to convert to, so the user gets `TypeError: Converting function ... to callback`.
- Assigning a `global` or `nonlocal` name is a hard error (`canonical/passes.py:645-658`; `preprocessing.py:989-997` with `:1918-1934` for augmented assignment to a folded global). The check also fires on unrelated nested functions.
- A recursive `@dace.program` is rejected with `TypeError` although recursive callees work.
- A helper that rebinds an array attribute is a parse-time `DaceSyntaxError` (`dace/frontend/python/rebound_values.py:744-756`).
- `DaceProgram.__call__` has no fallback of any kind.

### Target design

Four levels, each used only when the one before cannot apply:

1. **Statement.** In nextgen mode (the flags from `next_frontend_options()`, `preprocessing.py:1969-1978`), leave these statements in the tree for the opaque path. A call with `**kwargs` is an ordinary callback statement. A nested `def` that contains `yield` is an opaque definition: the generator function lives in a `pyobject`, and calls to it are callbacks.
2. **Global and nonlocal assignment.** `global x; x += 1` becomes a callback executed against the function’s real module globals, so that the write is visible outside. For `nonlocal`: when the nested function is inlined, the enclosing variable is a local of the program and the assignment is an ordinary assignment to that binding; when the nested function is opaque, demote the enclosing variable to a `pyobject` cell shared by the program and the closure.
3. **Callee.** Any frontend error while preparing or inlining a callee (`rules/calls.py:167-191`) falls back to a callback that calls the Python function. A self-call of the top-level program falls back the same way.
4. **Program.** In `DaceProgram.__call__` (`dace/frontend/python/parser.py`): if the frontend fails with an unsupported-feature or internal error, warn once per program and run `self.f` in CPython. A top-level generator or `async def` program goes straight to this level. `to_sdfg()` still raises, because it has no SDFG to return. `frontend.strict_fallback` from WP3 disables this level; read it with a default of `false` if WP3 is not merged.

Remove the async wrapper at `preprocessing.py:586-611`; an `await`-containing function is handled by levels 1 and 4.

### Acceptance

Probes: `generators` and its split probes, `generator_laziness`, `async_await`, `call_binding` and its split probes, `closures_and_nonlocal` and its split probes, `global_statement` (including the global state comparison), `augassign_side_effect_index` (together with WP2), the tests F7 and toplevel-frontend F7 probes from WP0. Stay `ok`: `recursion_fib`, `mutual_recursion`, `decorated_callee`, `higher_order`, `eval_exec_locals`.

### Boundaries and pitfalls

- The program-level fallback must not hide failures in the repository’s tests; they run strict.
- Level 4 re-runs the function from the start. It is only safe if the failure happened before execution, at parse or compile time. Never fall back after the compiled program has begun to run.
- Do not change what the classic frontend rejects. Guard every change with the nextgen options.
- A warning that names the construct and the fallback level is part of the fix; users need to know why a program is slow.

## WP5: Callback runtime safety

Make the boundary between compiled code and the interpreter safe: an exception stops the program at once, memory handed to Python stays valid, and the compiler assumes nothing about a callback that it has not been told.

### Covers

Issues 8, 9 and 18. Findings: non-frontend F1, F2, F3, F6; lowering-rules F3, F8, F12; semantics F8 (callback half), F11; the trampoline segfault noted by the lowering-mechanisms reviewer (`reviewer-repros/lowering-mechanisms/r6d.py`).

### Root cause

- **Exceptions.** `guarded_trampoline` (`dace/dtypes.py:1327-1337`) records the first exception, returns a default value, and turns every later callback into a no-op that returns 0 or `None`. Generated code never looks at the error, so native code keeps running until the program ends; `fast_call` (`dace/codegen/compiled_sdfg.py:677-709`) re-raises only then. A loop whose condition comes from a callback never ends. Native `raise` has the same shape: `RaiseNode` “does not leave the program unless it is in a map” (`treenodes.py:1107-1114`, `dace/runtime/include/dace/exception.h:34-44`).
- **Lifetime.** A transient array passed to a callback is wrapped as a non-owning NumPy view of program memory (`dace/dtypes.py:1241-1251`, `_pyobject_converter`; `dace/data/creation.py:264-320`). If Python keeps the object, it points to freed memory after the program returns.
- **Effects.** With `frontend.conservative_callbacks: false` (the default, `dace/config_schema.yml:949-958`), a callback reads and writes only its arguments plus “reachable arrays” (`PythonCodeNode.read_containers`, `treenodes.py:1068-1078`; `mechanisms/reachable_arrays.py:22-51`). An array that an earlier callback kept is not in that set, so a later native write to it is removed as dead. The purity lists in `rules/callbacks.py:37-45, 274-295` treat all of `numpy.*` and `math.*` as non-mutating except nine names.
- **Return hints.** A callback whose result does not match its declared return type yields garbage and a ctypes “Exception ignored” message (`rules/callbacks.py:420-432`).

### Target design

1. **Failure flag checked by generated code.** The trampoline sets a flag in the program state when a callback raises. After every callback tasklet outside a parallel scope, generated code tests the flag and jumps to the program exit; the `goto __state_exit` mechanism that this PR added for `ReturnBlock` (`dace/codegen/control_flow.py:307`) is the jump to use. Inside a parallel map, test the flag at the top of each iteration and skip the body. Native `raise` uses the same flag and the same jump, so that no statement after the raise executes.
2. **Escaped arrays are owned by Python.** A transient that reaches a callback not proven non-capturing is allocated as a NumPy array owned by the interpreter: the program obtains the buffer through an allocation callback and holds a reference until it exits. Python objects that kept the array then keep valid memory. Use the alias registry’s `record_escape` from WP1 to mark such containers; keep a local set with that name until WP1 is merged. Arrays that never reach an unproven callback stay program-owned.
3. **Conservative by default, precise where proven.** Change the default of `conservative_callbacks` to `true`, or implement the precise rule and keep `false`: once an array has escaped, every later callback reads and writes it. Invert the purity default: a call may modify and may retain its array arguments unless an allow-list says otherwise. Keep `dace.readonly` and similar markers as the way to opt out.
4. **Checked conversion of results.** Convert a callback’s result to its declared type in Python inside the trampoline and raise `TypeError` when the value does not fit.

### Acceptance

Probes: `callback_exception_stops_loop`, `callback_exception_stops_later_writes_reviewer`, the non-frontend F6 probe from WP0, `callback_keeps_program_array`, `write_seen_by_later_callback`, the semantics F8 callback probe. All `cb.*` probes that are `ok` in the baseline stay `ok`, in particular `exception_from_callback_propagates`, `exception_from_callback_caught`, `callback_in_parallelizable_loop`, `callback_keeps_reference`. Run the exception probes with `OMP_NUM_THREADS=4` as well. Run `reviewer-repros/lowering-mechanisms/r6d.py` and confirm that the segfault is gone or explain it.

### Boundaries and pitfalls

- Changing the default of `conservative_callbacks` will change schedule-tree structure in many structural tests. Update those assertions and list the files.
- Measure the cost: one predictable branch after a callback is acceptable; a check inside every map iteration without callbacks is not.
- An exception must leave arrays exactly as CPython would: writes before the raise are visible, writes after it never happen. `raise_after_mutation` and `exception_from_callback_propagates` test this.
- Do not copy arrays in and out of callbacks as a shortcut for ownership; `callback_keeps_reference` requires that later native writes stay visible through the kept reference.

## WP6: Folded globals and attributes

Stop specializing a compiled program on values that Python may change, unless a cheap run-time guard confirms they have not changed.

### Covers

Issues 10 and 24, and the pandas half of issue 22. Findings: toplevel-frontend F1, F2, F3, F6; architecture F7; semantics F10; canonical-pipeline F10 (jointly with WP8).

### Root cause

- Shared preprocessing folds the current values of globals, closure variables and object attributes into the AST before the new stages run (`GlobalResolver`, `ConditionalCodeResolver` at `dace/frontend/python/preprocessing.py:313-358`, `LoopUnroller`). The program is specialized on values captured at parse time.
- The cache key (`dace/frontend/python/cached_program.py:74-80, 126-140`; lookup at `parser.py:659-684`) does not cover folded mutable values, resolved callee functions, or the `frontend.*` options that change results. A second call with a changed list, a rebound module function, or a flipped option reuses the stale program.
- To know when a folded attribute may have changed *during* a call, `call_analysis.py` (1,690 lines) analyses callee source statically. It is unsound: a store through `typing.cast(...)`, or through an implicit dunder such as `next(obj)`, is missed, and a stdlib-wide list `_VALUE_LIBRARIES` is trusted (`call_analysis.py:10, 34-57, 841-842, 911-912, 942-943, 1452-1453, 1551-1562`). It is fragile: it walks third-party source and a helper that calls pandas raises `RecursionError` (`:460, 883-950, 1215-1236`).
- `ImportResolver` executes imports at parse time (`preprocessing.py:1981-2050`), so two branches that import under one alias both get the first import, and imported names are dropped from the cache key (`:2446-2451`).
- An attribute that holds an array is captured as a closure array even though the program assigns it (`semantics/context.py:570-608`, `register_closure_array`).

### Target design

1. **The dynamic guard is the authority.** `rebound_values.py` already contains run-time readers and guards (`ReboundValueReader`, `rebound_guards`). Make every callback a refresh point: after a callback, a folded value that is not a declared constant is re-read through its reader before the next use. The static analysis may only *remove* a refresh when it proves, under the conservative rules below, that the callee cannot write the value.
2. **Conservative static analysis.** A store through an owner that is not a proven fresh local object counts as a write to anything. Replace `_VALUE_LIBRARIES` by a short allow-list of functions. Look up dunder methods for operators and builtins applied to non-library objects, or treat the call as opaque. Do not analyse source outside the program’s own package. Wrap the analysis of each call in a handler for `RecursionError` and other exceptions that yields “may write anything”, and give the recursion a depth and work budget.
3. **Cache keys record what was folded.** Every parse-time evaluation adds a key entry: the expression text and a cheap fingerprint of its value, including `len()` of unrolled containers, the outcome of folded conditions, and the identity and code object of each resolved callee. Check the entries at call time. Add the result-changing `frontend.*` options to `ProgramCacheKey` and to the saved-SDFG key.
4. **Imports.** Resolve an import at parse time only when it is an unconditional top-level statement of the function and the sole binding of its names. Keep imported names in the cache key by evaluating them through `sys.modules`. Everything else stays in the tree and becomes a callback.
5. **Rebound array attributes** are lowered as Python-object reads instead of the parse-time error at `rebound_values.py:744-756`. For numbers whose type changes, type the reader as the join of the assigned types or fall back to an object (`:113-118, 257-286`).

### Acceptance

Probes: `attribute_set_by_callee`, `folded_global_list_between_calls`, `global_function_rebound_between_calls`, `conditional_import_alias_reviewer`, the toplevel-frontend F2 (pandas, skipped when pandas is absent), F3 and F7 probes and the architecture F7 probe from WP0. Stay `ok`: `global_scalar_changes_between_calls`, `global_array_mutated_between_calls`, `global_dict_changes_between_calls`, `global_object_attribute_changes`, `closures_with_different_captures`, `callback_state_persists_across_calls`.

### Boundaries and pitfalls

- Do not delete `call_analysis.py` or `rebound_values.py`. Shrinking them is the later cleanup; here the analysis loses authority, not existence.
- Guards must be cheap. A call that hits the cache should cost a handful of identity or length comparisons, not a re-parse. Report the measured overhead of a cached call before and after.
- A fingerprint that hashes large arrays on every call is not acceptable. Arrays captured as closure arrays are passed by reference and need no fingerprint; lists and dicts need length and identity.
- `GeneratorInliner` evaluates loop headers at parse time (`canonical/generators.py:102-119`). WP8 owns that file; coordinate through the report if your cache-key work needs it changed.

## WP7: Flow-sensitive facts inside a function

Make every compile-time fact about a name (its constant value, its symbol, whether it is `None`, its type) respect all assignments on all paths, including those inside statements the frontend does not compile.

### Covers

Issues 7, 14 and 19, and the inference half of issue 22. Findings: semantics F2, F5, F8 (local half), F12, F13; lowering-rules F4.

### Root cause

- **Folding ignores opaque statements.** `foldable_scalar_names` and the three sibling pre-analyses (`semantics/context.py:104-227`) walk the canonical AST, but `OpaqueStmt._fields = ()` (`canonical/cpa.py:85`) hides opaque bodies from `ast.walk`. A scalar assigned inside `try` or `with` is still treated as its earlier constant (`rules/assign.py:354-361`, `semantics/accesses.py`). `k = 0; try: k = k + 3 ...; return A[k]` reads `A[0]`.
- **Branch merges.** `BindingSnapshot.same_meaning` (`semantics/context.py:47-57`) compares `kind` and `container` but not `symbol`, so two branches that bind a name to different symbols look equal and the first one wins (`semantics/joins.py:73-75`, `mechanisms/loop_carried.py:101`). Constants are compared by identity, so equal values in different objects fail to merge and push the chain into a callback.
- **None tests.** `x is None` folds to `False` for an opaque Python object (`semantics/none_tests.py:93-96`), and `if x is None: x = ...` leaves `x` bound to `None` afterwards. `x = A is None` is a hard error (`none_tests.py:59`).
- **Annotations as casts.** A local annotation such as `x: int = 0` makes later assignments cast to `int` (`rules/assign.py:629, 714-727, 788-791`; `semantics/type_hints.py:14-20, 41-51`).
- **Callback results forced into old containers.** A name that is already bound and is then assigned from a callback keeps its old container, type and shape (`rules/callbacks.py:83-87, 141-160`): a float becomes an int, a float array is truncated.
- **Replacement lookup by spelling.** A callee is matched to a registered replacement by the text of its name (`semantics/calls.py:107-167, 429-436`), so `from cmath import sqrt` hits the `math.sqrt` replacement.

### Target design

1. **One definition summary.** Compute the pre-analysis name sets from `canonical/name_flow.py`, which must look inside opaque statements, nested functions and comprehensions. A name assigned anywhere the frontend cannot see precisely is not foldable.
2. **Invalidate on opaque writes.** When a callback or tasklet writes a container, drop its entry from `symbolic_scalar_values` and from any other compile-time value table.
3. **Merges compare meaning.** `same_meaning` compares the symbol as well. Differing symbols merge into a run-time scalar. Constants compare by type and value.
4. **None-ness is a tri-state.** Known `None`, known not `None`, unknown. Unknown produces a run-time test, by callback for Python objects. After `if x is None: x = <value>`, `x` has the joined type of the two paths.
5. **Hints are hints.** Only DaCe types (`dace.float32`, `dace.float64[20]`) declare a container. A plain Python annotation (`int`, `float`, `np.ndarray`) is checked against the inferred type and otherwise ignored; a later assignment of another type rebinds the name.
6. **Callback results get their own containers.** Every name bound by a callback gets a new container typed by an annotation or return hint, otherwise a `pyobject`. Reuse the old container only for declared names. `_replace_array_by_object` (`rules/callbacks.py:163-188`) already does this for two reasons; make it the general path.
7. **Replacements are keyed on the resolved object** (module and qualified name). The written name is used only when the object is unknown.
8. Add a cycle guard to `_infer_name` (`semantics/inference.py:189`) so that a self-referential binding fails as `UnsupportedFeatureError` instead of recursing.

### Acceptance

Probes: `scalar_assigned_inside_try`, `none_test_joined_over_branches`, `optional_rebound_under_none_test`, `optional_argument`, `annotation_is_not_a_cast`, `callback_result_keeps_its_type_reviewer`, `rebinding_types`, the semantics F8 local probe and F12 probe from WP0. Stay `ok`: `type_change_branch`, `mixed_int_float_rebinding`, `truthiness`. (`return_none_paths` belongs to WP9.)

### Boundaries and pitfalls

- Lists and tuples are WP2; aliasing is WP1. This package covers scalars, symbols, `None` and types.
- Fewer foldable scalars means fewer compile-time shapes. Check that programs with shapes derived from scalar arguments (`np.zeros(n)`) still compile natively; `runtime_sized_creation__*` probes show regressions.
- Hint handling affects many existing tests that annotate locals with DaCe types. Those are declarations and must keep working.

## WP8: Canonicalization that preserves evaluation order

Every canonical rewrite must keep CPython’s order of evaluation and evaluate each subexpression exactly once.

### Covers

Issues 11, 15 and 16. Findings: canonical-pipeline F1 to F7, F9, F10, F13, F14, F15.

### Root cause and fix, pass by pass

All locations are in `canonical/passes.py` unless stated.

| Finding | Location | Defect | Fix |
| --- | --- | --- | --- |
| F1 | `InlineLambdas`, 339-368, 370-397, 449-467 | Argument expressions are substituted textually: `sq(tick())` calls `tick` twice, and a lambda’s free variable can be captured by an enclosing generator variable. | Bind each argument to a temporary in call order, then substitute the temporaries. Rename the lambda’s free variables or refuse when a nested scope rebinds one. Preferably delete the pass and route local lambdas and one-line `def`s through the function-inlining path. |
| F2 | A-normal form, 1536-1551, 1583-1584 | A later operand is hoisted while an earlier element or attribute read stays inline: `A[0] + bump(A)` calls `bump` first. | When a later sibling is hoisted and may have effects, also hoist every earlier sibling that is not a constant or a plain local name. |
| F3 | Augmented and chained assignment, 665-674, 684-690 | `A[nxt()] += 1` evaluates `nxt()` twice. `A[0] = x = 2.7` reads `x` back from the integer array. | Name the non-atomic parts of a target once (`__i = nxt(); A[__i] = A[__i] + 1`). For chained assignment bind the value to a temporary and assign each target from it, left to right. |
| F4 | `_flag_breaks`, 843-858 | The walk enumerates statement kinds and skips `Try.handlers` and `match` cases, so a `break` there does not suppress the loop’s `else`. | Walk all child statements except nested loops and function or class bodies, the traversal `cpa.exits_loop` uses (`canonical/cpa.py:466-475`). |
| F5 | `_desugar_sequence_unpack`, 784-820 | `a, b = value` becomes `value[0]`, `value[1]` with no knowledge of the type: dicts are indexed by key, lengths are not checked, generators fail. | Keep `Assign(Tuple, value)` as a canonical form. In lowering, an array or tuple of known length becomes element reads with a length check; anything else is a callback that really unpacks. This package owns that lowering rule. |
| F6 | Marker statements, `canonical/cpa.py:85, 132, 172, 209` | `_fields = ()` hides bodies from `ast.walk` and `NodeTransformer`; half the passes skip `with dace.named(...)` bodies. | Give `NamedRegionStmt` `_fields = ("body",)`. Provide one traversal helper for the other markers and use it in every pass. |
| F7 | 1093-1097, 1225-1240 | Any function named `prange` or `parrange` becomes a parallel map. | Match by object identity, as for `dace.map`. |
| F9 | `_ChainSplitter` 488-491, `_comprehension_loop` 1678-1688 | A chained comparison inside a generator expression raises a bare `NotImplementedError`. | Make `is_atomexpr` reject multi-operator `Compare` and run the chain splitter inside `_comprehension_loop`. |
| F10 | `canonical/generators.py:82-92, 102-119` | `GeneratorInliner` evaluates the loop header with `eval` at parse time and drops the call from the program. | Resolve only names and attribute chains. Bind a non-trivial receiver to a temporary that stays in the program. |
| F13 | 1261, 1276, 1390, 1662-1663; `cpa.py:422-436` | A local name that shadows `sum`, `any`, `all` or `range` is still treated as the builtin. | One helper “resolves to builtin X here” that consults parameters and local bindings. |
| F14 | 530-539 | A `match` capture pattern is bound only when its guard succeeds. | Emit the capture assignments before the guard test. |
| F15 | 1573-1579 | A dict display evaluates all keys before all values. | Flatten key and value pairs in interleaved order. |

### Target design

Introduce one predicate, `may_have_effects(expr)`, and one rule used by every pass: an expression that may have effects is evaluated exactly once, in source order relative to every other expression that may have effects or that reads mutable state (element reads, attribute reads). Each row above is an instance of that rule; implement the predicate first and express the fixes through it.

### Acceptance

Probes: `lambda_argument_evaluated_once`, `read_before_call_order`, `augassign_index_evaluated_once`, `chained_assignment_value`, `for_else_break_in_handler`, `unpacking_iterates`, and the canonical-pipeline F4 to F10 and F13 to F15 probes from WP0. Stay `ok`: `argument_evaluation_order`, `short_circuit_skips_callbacks`, `walrus`, `swap_and_unpack`, `array_swap_elements`, `match_statement`, `for_else_break`, `while_else`, `nested_break_continue`. The scripts `reviewer-repros/canonical-pipeline/canon*.py` print the canonical form without compiling and are the fastest way to check a rewrite.

### Boundaries and pitfalls

- More temporaries mean more statements and can split callbacks that used to be batched. Check the callback counts.
- `return` inside `try` (canonical-pipeline F8) is WP9. Assigned `global` and `nonlocal` names (F16) are WP4.
- Add an order test in the style of `argument_evaluation_order`: wrap operands in a logging function and compare the log with CPython for each rewritten construct.

## WP9: Return lowering

Let a program return whatever the Python function returns. This is the cheapest large gain in accepted programs: return lowering accounts for 46 of the 106 rejections, and most multi-value probes are blocked by it.

### Covers

Issue 12 and the rejection causes “return of an attribute or method result of a Python object” (43 checks), “tuples that mix compiled values and Python objects” (2 split checks, and about 15 whole probes), and “data-dependent return size” (1). Findings: architecture F2; lowering-rules F10; lowering-mechanisms F9; canonical-pipeline F8.

### Root cause

- **Object attributes.** `return z.real`, where `z` is a Python object, fails SDFG validation with `The return value __return can not be a transient` (`dace/sdfg/validation.py:335-339`). Binding the value to a name first (`y = z.real; return y`) works. A-normal form treats attribute chains as atoms (`canonical/passes.py:1583-1584`), so the return rule (`rules/returns.py`, `lower_return`) receives an expression it has no container for, and `convert_return_values` (`rules/returns.py:184`) leaves `__return` as a transient.
- **Mixed tuples.** A tuple whose elements are partly compiled values and partly Python objects yields `Tuple return values are not consecutively named` or `Ambiguous return values: an SDFG cannot have both a __return ...` from the same validation code.
- **`None` and missing returns.** A bare `return` emits a `ReturnNode` and nothing else (`rules/returns.py:32-34`). The warning at `:164-169` only looks for paths without a `return` statement. When one path returns `None` and another returns an array, the caller receives uninitialized memory; when a path falls off the end, the caller receives a stale value (`return_none_paths` returns 1, CPython returns `None`).
- **Differing shapes or types** on different paths are hard errors (`rules/returns.py:76, 86-100, 94, 111-136, 130`).
- **Data-dependent sizes.** `return A[mask]` raises `RuntimeSizeError`; the selected data already sits in a buffer with a run-time count (`mechanisms/advanced_indexing.py:395-438, 501-509`).
- **`return` inside `try` or `with`** next to a native `return` creates a separate, untyped return slot initialised with 0 (`canonical/exits.py:38-43`) and raises `DaceSyntaxError` unless a scalar return annotation is present.

### Target design

1. **The returned value is a join like any other name.** Collect the type of every `return` in the function, including the implicit `None` at the end of each path that can fall through.
2. **One array type and shape on all paths**: today’s native return.
3. **Anything else widens to a Python-object return.** That includes a value of unknown type, an attribute of a Python object, `None` on some paths, different shapes or dtypes, and data-dependent sizes. The value is materialized by a callback into a `pyobject` return container, the path that already works for `return {"a": 1}` and `return "text"`. For `A[mask]`, the callback builds the NumPy array from the buffer and count.
4. **Tuples are joined element by element.** Each element is native or `pyobject` by the same rule, with consecutive names. A tuple whose length differs between paths widens to one object.
5. **One set of return containers.** `extract_exits` writes to the program’s return containers, whose types come from the join, instead of a private slot.
6. **Inlined callees** follow the same join; when the join is a Python object, the call result is a `pyobject` binding.

### Acceptance

- Every split probe that fails in the baseline with `can not be a transient`, `not consecutively named` or `Ambiguous return values` is `ok` or fails for a different, listed reason. Filter `results/results_split.jsonl` for those three messages to get the list; there are 45.
- Whole probes that were blocked only by return lowering become `ok`: `complex_numbers`, `return_mixed_types`, `tuple_ops`, `import_inside_function`, `mutate_object_argument`, `dataclass_use`, `class_defined_inside`, `ellipsis_newaxis`, `arithmetic_broadcasting`, `integer_true_div_and_power`, `promotion_rules`, `complex_arrays`, `reshape_transpose_views`, `zero_dim_and_numpy_scalars`, `recompile_on_new_shape_and_dtype`. Some of these have a second failing element owned by another package; report which.
- `return_none_or_array`, `return_none_paths`, `boolean_mask_read__0`, the canonical-pipeline F8 probe from WP0.
- Stay `ok`: `returns_dict_and_string`, `early_return_nested`, `conditional_expression_chain`, all `np.kernels` probes.

### Boundaries and pitfalls

- Scalars returned natively come back as one-element arrays. That is a documented difference and stays. A scalar that travels through a Python-object return comes back as a Python scalar; this inconsistency is acceptable for now and must be noted in `differences.rst`.
- `_materialize_return_value` for inlined calls that return an alias is WP1. Do not copy where WP1 will alias; leave a `TODO(WP1)`.
- A Python-object return costs a callback per call. Never widen when all paths agree on one array type.

## WP10: NumPy and scalar fidelity

Where the frontend compiles a NumPy or scalar operation natively, the result must equal NumPy’s or CPython’s; where it cannot guarantee that, it must call back.

### Covers

Issues 17 and 20, the rejection causes about slice bounds and constant indices (4 checks), and the NumPy internal errors. Findings: lowering-mechanisms F1, F4, F5, F6, F7, F13; lowering-core F3, F4, F8; semantics F6; toplevel-frontend F5.

### Defects and fixes

| Defect | CPython or NumPy, then new frontend | Location | Fix |
| --- | --- | --- | --- |
| `A[idx] op= v` with repeated indices accumulates once per occurrence. | `[0,1,0,1,0,1]`; `[0,1,0,3,0,1]` | `rules/assign.py:584-585, 605-609, 620-622`; `mechanisms/advanced_indexing.py:218-246` | Delete the write-conflict branch for advanced-index targets and lower as `t = A[idx] op v; A[idx] = t`, the path `%=` already takes. Keep conflict resolution for loops and maps the user wrote (`hist[b[i]] += 1`). |
| `A[idx] = B` with repeated indices does not keep the last value. | 3.0; 2.0 | `mechanisms/advanced_indexing.py:242-246`; stance written at `lowering/access.py:776-777`, `rules/assign.py:538` | Give the scatter a sequential schedule unless the indices are provably unique (a constant index list can be checked at compile time). |
| A positional output argument is dropped when the call also has an assignment target: `C = np.add(A, B, D)`. | `D` written; `D` untouched | `lowering/call_dispatch.py:240, 268-280` | Compute the output access independently of the target. When both exist, write to the output and bind the target name to that container, as `replacement_calls.lower_replacement` does at 76-77. |
| Slice bounds are not clamped. Constant bounds past the end are rejected; run-time bounds read out of bounds. | Length 3; length 8 | `lowering/access.py:158, 172-201` (`_reject_out_of_range`); `dace/symbolic.py:1337-1341` (`pyindex`); `semantics/indexing.py:254-255` | Clamp as `slice.indices` does: fold for constants, `min` and `max` in the symbolic bound for run-time values unless range analysis proves them in range. |
| A constant element index out of range raises `DaceSyntaxError` at compile time, even if the statement never runs. | `IndexError` at run time | same function | Raise `UnsupportedFeatureError`, so the statement becomes a callback that raises `IndexError` if it executes. |
| Two differently named symbolic sizes are assumed equal in broadcasting; a run-time size of 1 reads out of bounds. | Broadcast; garbage | `semantics/inferred.py:175-198`; `mechanisms/elementwise.py:28-55, 399-420` | When sizes are not provably equal and neither is the literal 1, emit one run-time check before the map that raises as NumPy does, or call back. |
| A boolean mask over a `(6, 1)` array returns rank 1. | Rank 2 | `mechanisms/advanced_indexing.py:383-391, 430-436, 488-498` | Decide which axes the mask consumes from the `IndexPlan`, not from squeezed shapes. If the mask does not consume every kept axis, call back, as already done for `A[:, mask]`. |
| An advanced index on a size-1 dimension produces an invalid SDFG. | Result; `InvalidSDFGNodeError` | `mechanisms/advanced_indexing.py:168-174, 209, 243` | Drop the index expression of a dimension whose memlet range is a single element. |
| `if A:` on an array with more than one element compiles to a pointer test, or fails in C++. | `ValueError` | `lowering/access.py:641-649` | Raise `UnsupportedFeatureError` for arrays not provably of size 1, so the interpreter decides. |
| `A.sum(dtype=np.uint8)` does not wrap. | 44; 300 | reduction replacement in `dace/frontend/python/replacements/reduction.py` | Accumulate in the requested dtype. |
| Integer power with a negative exponent returns 0. The PR’s own `pysupport.rst` promises float64. | 0.125; 0 | `dace/frontend/python/replacements/operators.py:303-315`; casts in `mechanisms/elementwise.py:153-167` | For Python integer scalars with a signed exponent not provably non-negative, compute in float64 when the exponent is negative. For NumPy integer arrays NumPy raises `ValueError`; call back or check. |
| `True + True + 1` returns 2 and `-True` returns `True`. | 3 and -1 | `result_type` in `replacements/operators.py:173` | A Python `bool` scalar in arithmetic is an integer. NumPy boolean arrays keep NumPy’s rules. |
| Integer `//` or `%` by zero kills the process with SIGFPE; float `/` by zero returns `inf`. | `ZeroDivisionError` | elementwise lowering for scalars | For Python scalars, emit a zero check that raises `ZeroDivisionError` through the native raise mechanism. NumPy scalars and arrays keep NumPy’s behaviour (`inf`, or 0 with a warning). |

### Internal errors in NumPy calls

Each of these must compile or become a callback; none may raise. `A[~m].shape[0]` (`SyntaxError`), `B[0].shape == (m,)` (C++ compile error), `np.multiply.outer(a, b)` and `np.linalg.solve(S, b)` (`InvalidSDFGNodeError`), `np.tensordot` with the OpenBLAS implementation selected (`KeyError`). The records are in `results/results_split.jsonl` under categories starting with `np.` and status `rejected`. WP3 provides the general safety net; this package removes the specific causes.

### Acceptance

Probes: `integer_array_augassign_duplicates`, `scatter_duplicates_last_wins`, `positional_ufunc_output`, `runtime_slice_bounds_clamp`, `out_of_bounds_slice_clamps` and its split probes, `out_of_bounds_read`, `out_of_bounds_write`, `symbolic_broadcast_size_one`, `boolean_mask_keeps_rank`, `array_truthiness_error`, `reduction_result_dtypes__4`, `int_pow_negative`, `bool_arithmetic`, `int_div_by_zero`, `float_div_by_zero`, `int8_wraparound` (NumPy 2 raises `OverflowError` for a Python integer that does not fit the array dtype; match it or call back), the lowering-core F3, F4, F8 and lowering-mechanisms F5, F6 probes from WP0. Stay `ok`: `add_at_duplicates`, `integer_array_assign_duplicates_last_wins`, `boolean_mask_assign`, `mixed_basic_advanced_axis_order`, `integer_floor_div_mod_negative`, `nan_inf_semantics`, `integer_array_div_by_zero`, `histogram_indirect_accumulate`.

### Boundaries and pitfalls

- Fixed-width integer overflow and unchecked run-time out-of-bounds element reads are documented differences and stay as they are. `int_big_arithmetic`, `int_factorial_overflow` and `index_error_out_of_bounds` remain expected failures unless the maintainer decides otherwise.
- The repeated-index behaviour of `A[idx] += v` was a deliberate choice in the code. This plan follows NumPy. Note the change in `differences.rst` and flag it in the report for the maintainer.
- Run-time checks cost time in inner loops. Emit them once before a map, never per element, and skip them when the analysis proves the property.
- Distinguish Python scalars from NumPy scalars by the argument’s actual type at call time; an element read `A[i]` is a NumPy scalar.

## WP11: Python objects inside callbacks

Code that runs in the interpreter must see the same objects, names and types that CPython would give it.

### Covers

Rejection causes “classes and objects inside callbacks” (7 checks), “slicing an untyped callback result” (3), and the comprehension and scalar-type failures among the internal errors. Findings: lowering-mechanisms F8; the probe results for `dunder_protocols`, `class_instances`, `comprehensions`, `slices_and_objects`, `isinstance_dispatch`, `scalar_extraction_types`.

### Root cause

The first three causes were observed through probes and were not traced to a line during the review. Start by tracing each; the hypotheses below are unverified.

- **Classes.** A class defined inside the program loses its protocol methods: `len(b)` raises `object of type 'Box' has no len()` and `b[1]` raises `'Box' object is not subscriptable` (`dunder_protocols`). Calling a classmethod or staticmethod that constructs the class (`Vec.unit()`, `Vec.zero()`) raises `Vec.__init__() missing 2 required positional arguments` (`class_instances`). Hypothesis: classes are rewritten or re-created on the way into a callback, by `StructTransformer` (`dace/frontend/python/preprocessing.py:138`), by `Structure.from_class` (`dace/data/core.py:1245`), or by the source-level rebuild of callbacks (`treenodes.py:545-613`, `dace/codegen/compiled_sdfg.py:197-229`), instead of being passed as the original class object.
- **Comprehension variables.** `sum(i for i in range(n))`, `any(...)` and `all(...)` raise `A Python callback uses "__i_3", which has no value there` (`rules/callbacks.py:371`). Hypothesis: the callback’s input analysis treats the comprehension’s own iteration variable as a free name.
- **Tuple arguments.** A tuple passed as a program argument is typed as an array: `Passing an object (type tuple) to an array in argument "f"` (`isinstance_dispatch`).
- **Untyped results.** Slicing a callback result of unknown type is a deliberate `DaceSyntaxError` (`mechanisms/opaque_values.py:31-47`, called from `lowering/dispatch.py:42-47`).
- **NumPy scalar types.** A callback receives a Python `float` where CPython has `np.float64`, so `A[3].item()` raises `AttributeError` and `type(x).__name__` differs (`scalar_extraction_types`).

### Target design

1. **Objects cross by reference, unchanged.** A class, function, module or instance that a callback uses is the original Python object, captured in the callback’s namespace. Nothing is rebuilt from source or converted to a structure unless the program compiles its field accesses natively, and in that case the callback still receives the original object.
2. **Callback input analysis uses Python scoping.** Names bound inside a comprehension, generator expression, lambda or nested function within the callback are local to it. Use `canonical/name_flow.py` rather than a separate walk.
3. **Untyped results stay in the interpreter.** Remove the check in `opaque_values.py`; an operation on a value of unknown type is a callback. Keep the message as a performance warning.
4. **Scalars carry their NumPy type into callbacks.** A value whose container has a NumPy dtype is passed as the matching NumPy scalar, so methods and `type()` agree with CPython.
5. **Arguments of type `tuple` or `list` that are not homogeneous numeric sequences are Python objects.**

### Acceptance

Probes: `dunder_protocols` and its split probes, `class_instances` and its split probes, `comprehensions` and its split probes, `slices_and_objects` and its split probes, `isinstance_dispatch`, `scalar_extraction_types` and its split probes. Stay `ok`: `call_method_on_argument`, `namedtuple_use`, `sorting_keys_lambdas`, `itertools_functools`, `string_ops`, `dict_ops`, `set_ops`. Several of these return tuples; judge them by split probes until WP9 is merged.

### Boundaries and pitfalls

- Lists are WP2. Purity lists and the trampoline are WP5. Result containers of callbacks are WP7.
- Passing NumPy scalars costs a conversion per callback argument. Measure one callback-heavy probe before and after.
- If tracing shows that a cause lies in another package’s files, write the diagnosis in your report and make the smallest change that fixes the probe.

## WP12: Write-conflict resolution and compiler flags

The new `ResolveWriteConflicts` pass must only turn a statement into a parallel reduction when that is provably what the statement means, and must leave SDFGs it was not asked to change alone.

### Covers

Issues 21 and 25. Findings: non-frontend F4, F5, F7, F8, F9.

### Root cause

- **Wrong combiners.** The single-tasklet fast path decides the combiner from the operator alone. `_combiner_of` (`dace/transformation/passes/write_conflict_resolution.py:1689-1715`) and `_contribution_of` (`:1761-1764`) accept `x*0.5 + a`, `-x + a` and `x*x + a` as `x += a`.
- **Runs everywhere.** `from_schedule_tree` calls the pass unconditionally (`dace/sdfg/analysis/schedule_tree/tree_to_sdfg.py:1650-1651`) and drops its report. `enclosing_parallel_ranges` (`:250-274`) has no schedule check, so a map the user marked `Sequential` is treated as parallel. An SDFG converted to a tree and back changes its result (12.02 becomes 29.0).
- **Races are compiled anyway.** A detected, unresolved conflict produces a `UserWarning` and parallel code (`:210-237`).
- **Order-dependent operators** (`//`, `**`, `<<`, `>>`) are in the table of order-independent combiners (`WCR_OPERATORS`, `WCR_CALL_COMBINERS`, `:86-102`). The table is duplicated in `lowering/mechanisms/conflict.py:17-31`.
- **A compiler flag hides a race.** `-fno-predictive-commoning` is forced for every GCC build (`dace/codegen/compiler_family.py:26-33, 79`; `dace/codegen/targets/cuda.py:63`) because some generated maps write the same location from two places.

### Target design

1. Delete the fast path (`_extract_combiner`, `_combiner_of`, `_contribution_of`, `_apply_conflict_resolution`) and let `_compose_region` (`:1259`) handle the single-tasklet case, which it already does. If you keep it, require the accumulator to appear exactly once, as the bare left operand of the combiner.
2. Skip scopes whose schedule is sequential.
3. Make the pass an explicit step of the frontend pipeline, or a parameter of `from_schedule_tree` that defaults to off for trees that came from an SDFG. Return the report to the caller.
4. On an unresolved conflict that the analysis can decide, set the innermost conflicting map to `ScheduleType.Sequential`. The result then equals the Python loop order; keep the warning as a performance note.
5. Restrict the order-independent table to `+`, `*`, `&`, `|`, `^`, `min`, `max`. Treat the rest as order-dependent. Keep one table and import it in the frontend.
6. Find the maps that needed `-fno-predictive-commoning`, give them a sequential schedule or split the two writes into two maps, and remove the flag.

### Acceptance

- The non-frontend F4 and F5 probes from WP0 and `reviewer-repros/non-frontend/` scripts for F4, F5, F8.
- `tests/passes/write_conflict_resolution_test.py`, `tests/python_frontend/nextgen/accumulation_wcr_test.py`, `tests/schedule_tree/`.
- Stay `ok`: `manual_accumulations`, `accumulator_read_in_loop`, `non_associative_accumulation`, `histogram_indirect_accumulate`, `float_summation_order`, `gauss_seidel_in_place`.
- With the flag removed, the full `tests/python_frontend/nextgen` directory passes at `-O3` with `OMP_NUM_THREADS=4`, run three times.

### Boundaries and pitfalls

- This package changes shared SDFG infrastructure. Run `tests/transformations` and `tests/sdfg` as well.
- Floating-point sums reassociated by a parallel reduction differ from the sequential Python loop in the last bits. The review did not decide whether exact equality is promised; keep current behaviour and raise the question in your report.
- Do not move or split the pass into another PR; that belongs to the later cleanup.

## WP13: Legacy syntax and shared-code regressions

Close the places where the PR changed behaviour for existing DaCe programs without saying so.

### Covers

Issue 26. Findings: toplevel-frontend F9; tests F1.

### Work

1. **`memlet_parser` slice objects.** In `dace/frontend/python/memlet_parser.py`, the live branch for slice objects (lines 222-240) lost `offsets.append(idx)`, and an unreachable duplicate that still has it follows at 241-259. Delete the dead copy, add the append at the end of the live branch, and evaluate the index once. This affects the classic frontend; add a regression test that runs under both frontends.
2. **Statement-level memlet shifts.** On `main`, `A[i] >> ostream(-1)`, `ostream >> oarray`, `tmp << A` and `local[:] >> B(M, lambda x, y: x + y)[i, :]` were DaCe syntax. The PR rewrote seven existing test files to `push`, `pop` and slice assignment and deleted one test. The new frontend does not reject the old form: it becomes a callback that evaluates Python’s shift operator, and the pre-PR body of `transients_test.push_every_element` never returns. Default plan: reject an expression statement of the form `X >> Y` or `X << Y` whose operands are containers or streams with a `DaceSyntaxError` that names `push`, `pop` or slice assignment; add a test for the error; list the removal in `doc/frontend/differences.rst`, including the loss of the bulk conflict-resolving copy. Raise in your report whether the maintainer would rather restore the syntax through `rules/dataflow_explicit.py`.
3. **Audit of behaviour changes to shared code.** The non-frontend report classifies every changed file outside `dace/frontend` as required by the frontend, independent, or a behaviour change to shared infrastructure. For each file in the third class, run the directory of existing tests that covers it under the classic frontend (`frontend.use_nextgen: false`) and under the new one, and report differences. Fix regressions that are plain bugs; list the rest.

### Acceptance

The toplevel-frontend F9 and tests F1 probes from WP0; `tests/python_frontend`, `tests/numpy` and `tests/codegen` pass with `frontend.use_nextgen` set to `false`.

### Boundaries

Do not revert or move the shared-code changes themselves; deciding which of them belong in this PR is the later cleanup. This is the only package that may edit classic-frontend files.

## Coverage check

Every issue and every rejection cause of the review maps to a package.

| Review issue | Package |
| --- | --- |
| 1 Rebinding zero-fills the caller’s array | WP1 |
| 2 Inlined helper returns a copy | WP1 |
| 3 Tuples and lists hold expressions | WP2 |
| 4 Rebinding reuses a container a view aliases | WP1 |
| 5 Overlap analysis misses references and reversed views | WP1 |
| 6 `np.asarray` copies; `is` compares contents | WP1 |
| 7 Folding ignores assignments in `try` and `with` | WP7 for scalars, WP2 for lists |
| 8 Exception in a callback does not stop the program | WP5 |
| 9 Program arrays kept by a callback dangle | WP5 |
| 10 Stale folded attributes, globals and functions | WP6 |
| 11 Evaluation order and count in canonicalization | WP8 |
| 12 `return None` or a missing return gives garbage | WP9 |
| 13 Stale promoted scalars after `if`/`else` | WP3 |
| 14 Branch merge keeps the first branch’s meaning | WP7 |
| 15 Loop `else` after `break` in a handler | WP8 |
| 16 Unpacking rewritten to indexing | WP8 |
| 17 NumPy fidelity | WP10 |
| 18 Non-conservative callback default | WP5 |
| 19 Local type hints act as casts | WP7 |
| 20 Scalar semantics | WP10 |
| 21 Write-conflict pass changes meanings | WP12 |
| 22 Fallback paths that crash | WP3 for the loop retry and the safety net, WP6 for pandas, WP7 for inference recursion, WP2 for the list loop |
| 23 Exponential parse time in loop depth | WP3 |
| 24 Options missing from cache keys; parse-time imports | WP6 |
| 25 Compiler flag masking a race | WP12 |
| 26 Shared-code behaviour changes; `memlet_parser` | WP13 |

| Rejection cause | Checks | Package |
| --- | --- | --- |
| Return of an attribute or method result of a Python object | 43 | WP9 |
| Internal errors surfaced to the user | 15 | WP3 for the safety net; WP10, WP11 and WP7 for the specific causes |
| Lists as compile-time sequences | 14 | WP2 |
| Whole function refused | 11 | WP4 |
| Classes and objects inside callbacks | 7 | WP11 |
| Assignment to an enclosing or global variable | 4 | WP4 |
| Slicing an untyped callback result | 3 | WP11 |
| Constant slice bounds past the end | 2 | WP10 |
| Constant out-of-range index at compile time | 2 | WP10 |
| Tuples mixing compiled values and Python objects | 2 | WP9 |
| Data-dependent return size | 1 | WP9 |
| CMake configuration failure (`np.linalg.cholesky`, `np.linalg.inv`) | 2 | None. Check that LAPACK is installed on the machine; these stay expected failures otherwise |

### Deliberately not covered

Bloat removal and the PR split; restructuring the test suite beyond the differential probes; new native features (growable lists, native `with` and `try`, type specialization of callback results); the replacement protocol and layering changes from the design review; the interaction of run-time negative-index checks with existing passes (tests F5). Fixed-width integer overflow and unchecked run-time out-of-bounds reads stay documented differences.

### Decisions for the maintainer

The plan takes a default for each of these. An agent follows the default and lists the decision in its report.

| Decision | Default in this plan | Package |
| --- | --- | --- |
| `A[idx] += v` with repeated indices | Follow NumPy (apply once per unique index) | WP10 |
| Statement-level memlet shifts | Reject with a clear error and document the removal | WP13 |
| `frontend.conservative_callbacks` | Default `true`, or a precise escape rule with `false` | WP5 |
| Internal frontend errors | Fall back with a warning; strict mode in the repository’s tests through one new option | WP3 |
| Program that cannot be compiled at all | Run the Python function with a warning, unless strict | WP4 |
| Bit-exact floating-point reductions | Keep current behaviour | WP12 |

## Launching the sessions

This section is for the person starting the work, not for the agents.

### Preparation

1. Download this document as Markdown and commit it to the repository on a new branch `fix/base` cut from `pyfrontend2`, for example as `doc/frontend/fix-plan.md`. Unpack `dace-pr2352-review.zip` next to the repository, or commit it under `review/` on the same branch.
2. Run WP0 alone and merge it into `fix/base`. Every other package branches from there.
3. Give every package its own Python environment. `pip install -e .` binds `import dace` to one directory, so two worktrees that share an environment silently test the same code. Use one virtual environment per worktree, and run `git submodule update --init dace/external/moodycamel` in each.

### Claude Code in a terminal

One session per package, each in its own git worktree. Creating the worktree with git lets you choose the base branch and the branch name:

```
git worktree add ../dace-wp1 -b fix/wp1-alias-model fix/base
cd ../dace-wp1
claude
```

Select Opus in the session, then give it this prompt, with the number changed per package:

```
Read doc/frontend/fix-plan.md: the sections "Purpose and how to use this document",
"Ground rules" and "Work-package map", then "WP1". You are assigned WP1.
The review archive is at ../dace-pr2352-review. Set up the environment as the
ground rules say, reproduce the acceptance probes, implement the target design,
and finish with reports/wp1.md.
```

`claude --worktree <name>` does the same in one step, but it creates the worktree under `.claude/worktrees/<name>/` on a branch named `worktree-<name>`, and it branches from the repository’s default branch unless `worktree.baseRef` is set to `"head"` in settings. With that setting, start it from a checkout of `fix/base`. See [Run parallel sessions with worktrees](https://code.claude.com/docs/en/worktrees.md).

To drive several packages from one session instead, define a project subagent in `.claude/agents/` with `model: opus` and `isolation: worktree` in its frontmatter and ask the main session to run one per package. Subagent worktrees use the same base-branch rule. See [Subagents](https://code.claude.com/docs/en/sub-agents.md).

Every probe compiles C++, so the number of useful parallel sessions is bounded by cores, not by the tool. Three or four at a time is a reasonable start on a workstation.

### Claude Code on the web

Push `fix/base` to a fork you can write to, connect GitHub, and start one task per package with the same prompt. How cloud sessions run and how to review their branches is described in the [web quickstart](https://code.claude.com/docs/en/web-quickstart.md).

### Integration

When the reports are in, start one more session on `fix/base` with the “Integration” paragraph of the work-package map as its task. Read the “open questions” and “decisions” parts of every report before merging; they are where the packages disagree.
