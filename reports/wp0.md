# WP0: Baseline probes in the repository

Started from `2e014f2d4` (`fix/base`; frontend code identical to `73d56b1f8`). No frontend code was changed.

## Commits

- Add the differential probe suite of the review, with the reviewers' programs as new probes
- Add the baseline, the expected failures and this report

## What exists

All in `tests/python_frontend/nextgen/differential/`:

- `harness.py`, `run_probes.py`, `make_split.py` and the four probe modules from the review archive.
- `probes_findings.py`: 42 new probes (8 `_reviewer`, 34 `<slice>_f<k>_<slug>`).
- `probes_split_*.py`: 225 generated probes, the same set as in the archive.
- `baseline.jsonl`: one full run of all 497 probes (`-j 2 --timeout 150`), in order of definition.
- `expected_failures.txt`: 247 lines (`name status owner`). The file is force-added, because `tests/.gitignore` ignores `*.txt`.
- `probe_test.py`: one test per probe with strict expected failures.
- `run_probes.py --compare baseline.jsonl`: prints changed status or callback counts; exit code 1 if an `ok` probe regressed.
- `loop_depth_parse_time.py`, `loop_depth_test.py`: depth 10 in under 5 s, strict expected failure for WP3 (about 30 s now).

## Baseline

| Status | Probes |
| --- | --- |
| ok | 250 |
| rejected | 154 |
| wrong | 84 |
| exc-mismatch | 5 |
| crash | 4 |
| total | 497 |

Expected failures by main owner: WP1 13, WP2 36, WP3 11, WP4 20, WP5 6, WP6 8, WP7 12, WP8 15, WP9 67, WP10 27, WP11 21,
WP12 2, WP13 3, none 6. No probe has the owner `WP?`.

Differences from the results in the archive (455 probes in common):

- `integer_array_assign_duplicates_last_wins`: `ok` in the archive, `wrong` in the full run, and `ok` in five repeated
  runs. It is a data race: the scatter is a parallel map (lowering-mechanisms F7, WP10). The plan lists it as "stay
  `ok`". It has the status `flaky` in `expected_failures.txt`, which is not strict, and `wrong` in `baseline.jsonl`, so
  `--compare` usually prints it as `FIXED` on an untouched tree. WP10 should delete the line.
- `global_statement`: `wrong` in the archive, `rejected` now. The archive's record has the same DaCe exception.

## Ported probes

All 42 fail at baseline; none passes. All were run once alone before the full run, with the same status.

| Probe | Status | Owner | Observed |
| --- | --- | --- | --- |
| `view_survives_rebinding_of_base_reviewer` | wrong | WP1 | return: CPython 0.0, DaCe 3.0 |
| `overlap_through_name_alias_reviewer` | wrong | WP1 | argument 0 after call: CPython array([ 0., 0., 10., 11., 12., 13.]), DaCe array([ 0., 0., 10., 11., 12., 12.]) |
| `index_array_aliases_target_reviewer` | wrong | WP1 | argument 0 after call: CPython array([7, 7, 7, 7, 7]), DaCe array([1, 7, 3, 7, 7]) |
| `promoted_scalar_after_branches_reviewer` | wrong | WP3 | call 0: return: CPython 2, DaCe 0 |
| `conditional_import_alias_reviewer` | wrong | WP6 | call 1: argument 0 after call: CPython array([0.87758256, 0.5 , 0.5 , 0.5 ]), DaCe array([0.47942554, 0.5 , 0. |
| `callback_exception_stops_later_writes_reviewer` | wrong | WP5 | state: CPython [array([0., 1., 2., 3., 4., 5., 6., 7., 8., 9.])], DaCe [array([-1., -1., -1., -1., -1., -1., - |
| `callback_result_keeps_its_type_reviewer` | wrong | WP7 | return: CPython 5.0, DaCe 280843382057296 |
| `fallback_of_branch_containing_return_reviewer` | rejected | WP3 | DaCe raised TypeError: 'float' object is not iterable |
| `lowering_core_f3_positional_out` | wrong | WP10 | argument 2 after call: CPython array([ 0., 11., 22., 33.]), DaCe array([0., 0., 0., 0.]) |
| `lowering_core_f4_slice_clamp` | wrong | WP10 | call 1: return: CPython 42.0, DaCe nan; call 2: return: CPython 24.0, DaCe nan |
| `lowering_core_f8_if_array` | wrong | WP10 | CPython raises ValueError(The truth value of an array with more than one element is am) but DaCe returned 1.0 |
| `lowering_mechanisms_f3_index_view_aliases_target` | wrong | WP1 | argument 0 after call: CPython array([5, 5, 5, 5, 5, 5]), DaCe array([1, 5, 3, 5, 5, 5]) |
| `lowering_mechanisms_f5_mask_rank` | wrong | WP10 | argument 2 after call: CPython 2.0, DaCe 1.0 |
| `lowering_mechanisms_f6_size_one_axis` | rejected | WP10 | DaCe raised InvalidSDFGNodeError: Node validation failed: Subscript expression "__arr[__inp0 + 1 if __inp0 < 0 |
| `lowering_rules_f4_callback_result_array` | wrong | WP7 | return: CPython array([1., 3., 5., 7.]), DaCe array([0, 2, 4, 6]) |
| `lowering_rules_f6_break_in_fallback_if` | rejected | WP3 | DaCe raised SyntaxError: 'break' outside loop (<dace callback: __nextgen_callback_probes_findings_lowering_rul |
| `lowering_rules_f7_range_start_from_callback` | rejected | WP3 | DaCe raised AttributeError: 'NoneType' object has no attribute 'desc' |
| `canonical_pipeline_f4_break_in_match_case` | wrong | WP8 | return: CPython 102, DaCe -1 |
| `canonical_pipeline_f5_unpack_generator` | rejected | WP8 | DaCe raised TypeError: 'generator' object is not subscriptable |
| `canonical_pipeline_f6_loop_variable_in_region` | wrong | WP8 | return: CPython 4.0, DaCe 5.0; argument 0 after call: CPython array([0., 1., 2., 3., 4., 0., 0., 0., 0., 4.]), |
| `canonical_pipeline_f7_user_prange` | wrong | WP8 | return: CPython 0.0, DaCe 2.0; argument 1 after call: CPython array([1., 0., 3., 0., 5., 0.]), DaCe array([1., |
| `canonical_pipeline_f8_return_in_try` | rejected | WP9 | DaCe raised DaceSyntaxError: Return value "0.0" has type double, but an earlier return in the same program has |
| `canonical_pipeline_f9_chain_in_generator` | rejected | WP8 | DaCe raised NotImplementedError:  |
| `canonical_pipeline_f10_generator_header_call` | wrong | WP8, WP6 | state: CPython 2, DaCe 1 |
| `canonical_pipeline_f13_shadowed_range` | wrong | WP8 | argument 0 after call: CPython array([1., 0., 1., 0., 1., 0.]), DaCe array([1., 1., 1., 1., 1., 1.]) |
| `canonical_pipeline_f14_match_guard_capture` | wrong | WP8 | return: CPython 3, DaCe -1 |
| `canonical_pipeline_f15_dict_display_order` | wrong | WP8 | state: CPython [1, 2, 3, 4], DaCe [1, 3, 2, 4] |
| `semantics_f7_view_of_overwritten_local` | wrong | WP1 | return: CPython array([1., 2., 3., 4., 5.]), DaCe array([0., 2., 4., 6., 8.]) |
| `semantics_f8_local_hint` | wrong | WP7 | return: CPython 2.25, DaCe 2 |
| `semantics_f8_callback_return_hint` | wrong | WP5 | return: CPython 2.5, DaCe 140619140830376.0 |
| `semantics_f12_cmath_sqrt` | wrong | WP7 | return: CPython 2j, DaCe nan |
| `toplevel_frontend_f2_pandas_callback` | rejected | WP6 | DaCe raised RecursionError: maximum recursion depth exceeded |
| `toplevel_frontend_f3_local_import_value` | wrong | WP6 | call 1: argument 0 after call: CPython array([5., 5., 5., 5.]), DaCe array([2., 2., 2., 2.]) |
| `toplevel_frontend_f7_rebound_array_attribute` | rejected | WP6, WP4 | DaCe raised DaceSyntaxError: The program uses "SIMULATION.cur" after a function call that changes it: "Simulat |
| `toplevel_frontend_f9_slice_object_classic` | wrong | WP13 | return: CPython array([4., 5., 6., 7.]), DaCe 4.0 |
| `non_frontend_f4_combiner_in_tasklet` | wrong | WP12 | argument 1 after call: CPython 12.01953125, DaCe 29.0 |
| `non_frontend_f5_schedule_tree_roundtrip` | wrong | WP12 | argument 1 after call: CPython 12.01953125, DaCe 29.0 |
| `non_frontend_f6_exception_in_map` | wrong | WP5 | state: CPython [0.0, False], DaCe [4.0, True] |
| `tests_f1_stream_shift` | crash | WP13 | timeout after 150s |
| `tests_f1_array_shift` | wrong | WP13 | CPython raises DaceSyntaxError(Memlet shifts are not supported as statements encountered in) but DaCe returned |
| `tests_f7_recursive_program` | rejected | WP4 | DaCe raised TypeError: Parsing failed due to recursion in a data-centric context called from this function |
| `architecture_f7_option_changed_between_calls` | wrong | WP6 | call 1: CPython raises AssertionError(n too small) but DaCe returned 1.0 |

No finding of steps 3 and 4 had to be left out. Choices made while porting:

- semantics F8 and tests F1 have two probes each (local hint and callback hint; stream shift and array shift).
- toplevel-frontend F9 is not in step 4, but the acceptance of WP13 needs it. It always runs the classic frontend.
- lowering-rules F7, lowering-mechanisms F3 and canonical-pipeline F4 are variants of a reviewer's program that is
  already a probe. F4 uses a `match` statement that becomes a callback.
- lowering-core F8 compiles and returns 1.0, while `array_truthiness_error` fails in the C++ compiler.
- non-frontend F4 uses `x * 0.5 + a` instead of `x * x + a`, in a parallel map. The expected value is that of the Python
  loop, which is what WP12, design item 4, asks for.
- non-frontend F6 compares only `A[3]` and whether `A[0]` is -1. Other elements depend on the schedule of the map, also
  after a fix.
- The tests F1 probes expect a `DaceSyntaxError`, the default of WP13. If the maintainer restores the syntax, change the
  probes to the copied values.
- toplevel-frontend F2 needs pandas (3.0.5 is installed here) and is skipped without it.

## Deviations from the plan

- `harness.py` has two new options. `requires=` skips a probe if a package is missing (status `skipped`). `program=`
  builds the DaCe side separately, for programs that CPython cannot run (tasklets, legacy shifts, a hand-written SDFG,
  a recursive `@dace.program`).
- The owner column may name several packages, main owner first (`WP2,WP4`); the last one to merge deletes the line.
- `make_split.py` only splits the Python, NumPy and callback modules, and writes in the order of definition.
- `linalg_solvers` (whole probe) has the owner `none`, like its two CMake/LAPACK splits, because it contains both calls.

## Notes for later packages

- 43 split probes fail with one of the three return-lowering messages, in the archive too. The plan (WP9) says 45.
- The harness does not compare arguments when both sides raise. `callback_exception_stops_later_writes` passes for that
  reason; its `_reviewer` probe compares the argument through `state=`. Exception probes of WP5 need the same.
- `harness.same` compares a `bool` with an `int` by truth value, so `-1` equals `True`. `bool_arithmetic__2` is `ok` for
  that reason although `-t` gives `True`. WP10 should test this value separately. The harness was left as in the archive.
- The full run took 11 minutes with `-j 2`, and longer in pytest, where the probes run one by one. Decide
  whether CI should run all of it.

## Verification

- `probe_test.py` was run on two subsets with `-k` (about 20 tests each, including a crash, the pandas probe and the loop
  depth test), not in full. A listed probe that passed failed the run as intended (`XPASS(strict)`).
- `--compare` was run on 28 unchanged probes (no change, exit code 0), and against a modified baseline (one regression and
  one callback change reported, exit code 1). It was not run on the full suite.

## Open questions

- Should the suite run in CI, or behind the `long` marker?
