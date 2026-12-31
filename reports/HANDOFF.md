# Handoff: fix branch of DaCe pull request #2352 (schedule-tree Python frontend)

State on 2026-12-30. This file is for the engineer or agent who continues the work in a local checkout. Read it after
`reports/DECISIONS.md` (the maintainer's rules, which override everything else here).

## What this branch is

- `fix/integrated` is cut from `pyfrontend2` at `73d56b1f8` (the head of pull request #2352 that was reviewed) and holds
  a fix plan of 13 work packages (`doc/frontend/fix-plan.md`) plus nine follow-up packages (WP14 to WP22), about 250
  commits. Each package also exists as its own branch (`fix/wp1-...` to `fix/wp22-...`); those are history, the work
  continues on `fix/integrated`.
- Nothing was pushed anywhere. The branches came out of a cloud workspace as a git bundle.
- Size against `73d56b1f8`: about 15,000 lines added and 2,500 removed under `dace/`, 21,000 added under `tests/`.

## Where things are

| Path | Content |
| --- | --- |
| `reports/DECISIONS.md` | The maintainer's rules by topic, current state. Binding |
| `reports/RULINGS.md` | The same 30 rulings in the order given, with the maintainer's words. Read when a rule is unclear |
| `reports/HANDOFF.md` | This file |
| `reports/handoff/` | Reproductions of the two remaining items, and the prompt for the next session |
| `reports/wp*.md`, `reports/integration-step*.md` | What each package and each merge did, decided and left |
| `reports/verification/reference/` | Results of the last full verification on the cloud machine: failing test ids per suite, probe results of both frontends |
| `reports/verification/callback-report-*.txt` | Callbacks of the classic frontend against the new one, for tests and probes |
| `doc/frontend/fix-plan.md` | The original plan (written before any fix; line numbers and some causes are outdated) |
| `doc/frontend/differences.rst` | Documented differences from Python and NumPy |
| `tests/python_frontend/nextgen/differential/` | The probe suite: 535 small programs run under CPython and DaCe and compared (`run_probes.py`, `harness.py`, `probes_*.py`, `expected_failures.txt`, `baseline.jsonl` = the state of `73d56b1f8`) |
| `tests/callback_report.py` | Compares generated callbacks between two recordings (`DACE_TESTING_CALLBACK_REPORT=<file>`) or two probe result files |

## Verified state

Run on the cloud machine (Linux x86-64, 2 cores, Python 3.13.18, NumPy 2.5.3, SymPy 1.14, GCC 13.3, CMake 4.5; no GPU,
CUDA or `cupy`, no `mpi4py`, no BLAS or LAPACK development libraries, no `arm_sve.h`, no `pytest-xdist`).

| Check | Result | On `73d56b1f8` |
| --- | --- | --- |
| Probe suite, strict mode | 523 of 535 pass | 250 of the original 497 |
| `tests/python_frontend/nextgen` (without `differential`) | 2,734 passed, 5 failed | 13 failed |
| `tests/schedule_tree`, `tests/transformations/interstate`, `tests/passes` | 1,563 passed, 7 failed | the same 7 |
| `tests/numpy`, `tests/python_frontend` (without `nextgen`), new frontend | 1,729 passed, 31 failed | 35 failed |
| The same, `DACE_frontend_use_nextgen=0` | 1,670 passed, 45 failed | 46 failed |
| `tests/codegen` | 985 passed, 92 failed | the same 92 |

Every failure is also a failure of `73d56b1f8` on that machine and comes from a missing dependency (the lists are in
`reports/verification/reference/*_fails.txt`). On a machine with BLAS, MPI or a GPU the lists will be shorter and
tests that never ran there will run for the first time: treat new failures in those as unknown, not as regressions,
until compared with `73d56b1f8` on the same machine.

The twelve probes that fail are documented differences (`expected_failures.txt`, owner `none`): seven slices that
Python clamps and DaCe refuses, two integer overflows, one unchecked out-of-bounds read, the callback return hint, and
one flaky probe (`non_frontend_f6_exception_in_map`). `time_and_random_are_live` and
`integer_array_assign_duplicates_last_wins` have been flaky under load.

The full suites ran on `be20b34e4`; after it came one fix (memlet subsets in tasklets) and report commits. On the
fixed code the probe suite, `tests/codegen` and every test file that uses `dace.tasklet` or `dace.map` were rerun.

NOT run anywhere: the rest of `tests/` (among them `tests/transformations` as a whole, `tests/sdfg`,
`tests/library`, `tests/autooptimize`, `tests/npbench`), GPU, MPI, BLAS and LAPACK paths (the native path of `solve`,
`inv`, `cholesky` never executed), larger applications, benchmarks, and the CI job `callback-report` itself.

### After the handoff: the final code, on a second machine

Run once on `f6f7e40364` (both remaining items done), on the maintainer's machine: Linux x86-64 under WSL2, 6 cores,
Python 3.14.2, NumPy 2.4.1, SymPy 1.14.0, GCC, with `mpi4py`, LAPACK and `cupy` installed, the GPU not accessible from
the sandbox, and a personal `~/.dace.conf` (`-O3` in the compiler arguments, a default GPU block size of 64). Suites
ran with `pytest -n 4 --timeout=300`, each with its own build folder; probes with `-j 4` and `DACE_debugprint=0`.

| Check | Result | Compared with the reference lists |
| --- | --- | --- |
| Probe suite, strict mode | 520 ok, 10 rejected, 4 wrong, 1 skipped of 535 | Identical to a run on `c45bed853a` on this machine (0 changed). Against the cloud reference: `linalg_solvers` and `linalg_solvers__0` are rejected (the `Getrs` defect below, LAPACK is installed here), one probe is skipped (no `pandas`) |
| `tests/python_frontend/nextgen` (without `differential`) | 2,766 passed, 3 failed | The 5 of the reference pass here (`mpi4py`). 2 of the 3 pass when run alone; the third is `wp10_numpy_fidelity_test.py::test_linear_algebra`, the `Getrs` defect |
| `tests/schedule_tree`, `tests/transformations/interstate`, `tests/passes` | 1,551 passed, 19 failed | The 7 of the reference, and 12 that pass when run alone |
| `tests/numpy`, `tests/python_frontend` (without `nextgen`), new frontend | 1,729 passed, 19 failed | All 19 are among the 31 of the reference |
| The same, `DACE_frontend_use_nextgen=0` | 1,675 passed, 28 failed | All 28 are among the 45 of the reference |
| `tests/codegen` | 927 passed, 66 failed, 21 errors | 58 ids of the reference, and 10 others: 3 in `build_type_flags_test.py` (the personal `-O3`), 6 GPU tests (block size of the personal configuration, no GPU access), and one test file that is not part of the branch |

The tests that only fail with `-n 4` share a build folder between workers, as several programs have the same name
(`tests/passes/loop_local_memory_reduction_test.py`, `condition_map_interchange_test.py`,
`loop_to_map_test.py::test_rotated_loop_to_map`, `parallel_parsing_test.py`, `wp7_flow_facts_test.py`); all were rerun
alone and pass. The GPU tests that fail only here were not compared with `73d56b1f8` on this machine: unknown, not
regressions. The reference lists are those of the cloud machine and were not replaced.

Not run on the final code: the probe suite with `--classic` and `--fallback`, the callback report, and everything
listed as not run above.

## How to run things

From the repository root, with this checkout importable (`pip install -e .` or `PYTHONPATH=$PWD`), and the submodules
initialised (`git submodule update --init --recursive`; `dace/external/moodycamel` is needed to compile).

```
# Probe suite, strict mode, compared with the reference (about 20 minutes with -j 1)
D=tests/python_frontend/nextgen/differential
python $D/run_probes.py $(cd $D && ls probes_*.py | sed 's/\.py$//') -j 4 --timeout 150 \
    -o /tmp/probes.jsonl --compare reports/verification/reference/probes_strict.jsonl
#   --fallback : user mode (late retries and whole-program fallback allowed)    --classic : the classic frontend
#   -k NAME    : only probes whose name contains NAME

# Test suites (compare the failing ids with reports/verification/reference/*_fails.txt)
pytest tests/python_frontend/nextgen --ignore=tests/python_frontend/nextgen/differential -q
pytest tests/schedule_tree tests/transformations/interstate tests/passes -q
pytest tests/numpy tests/python_frontend --ignore=tests/python_frontend/nextgen -q
DACE_frontend_use_nextgen=0 pytest tests/numpy tests/python_frontend --ignore=tests/python_frontend/nextgen -q
pytest tests/codegen -q

# Callback report: classic against new
DACE_frontend_use_nextgen=0 DACE_TESTING_CALLBACK_REPORT=/tmp/classic.jsonl pytest tests/numpy tests/python_frontend --ignore=tests/python_frontend/nextgen -q
DACE_frontend_use_nextgen=1 DACE_TESTING_CALLBACK_REPORT=/tmp/new.jsonl     pytest tests/numpy tests/python_frontend --ignore=tests/python_frontend/nextgen -q
python tests/callback_report.py /tmp/classic.jsonl /tmp/new.jsonl
```

Things that cost time in the cloud workspace:

- A stale `.dacecache` makes tests fail after switching commits or frontends. Give long runs their own build folder
  (`DACE_default_build_folder=...`) or delete the cache.
- Never run two runs that share a build folder at the same time.
- The agents' own targeted tests missed regressions five times; each was caught only by a full-suite run
  (`tests/python_frontend/nextgen`, the shared suites, `tests/codegen`). Run the full suites once on the final code.
- Tests and probes run in strict mode (`tests/conftest.py`). A program that "works" only with the whole-program
  fallback is not fixed; check with strict mode.

## Remaining work: none

Both items of ruling 30 are done.

### 1. A run-time slice check must not prevent `LoopToMap` (SpMV): done

- Was: `python reports/handoff/spmv_looptomap.py` printed that `LoopToMap` applies with
  `frontend.runtime_slice_checks` off and does not with it on. It applies in both cases now. The program is `spmv` in
  `tests/python_frontend/indirections_test.py`: `cols = A_col[A_row[i]:A_row[i + 1]]` inside a `for` loop.
- Cause: the bounds are read from an array in each iteration, so the check could not be hoisted and stayed in the
  loop: a branch with a tasklet that records the `IndexError` (no call into Python) and a `return`. `LoopToMap`
  refuses a loop with a `return`, and, by a rule that this pull request added, a loop with side effects whose order
  must not change. A third obstacle was only visible in a prototype: `LoopToMap.apply` does not pass callback
  symbols into the nested SDFG that it creates.
- Decision of the maintainer (ruling 31): the two rules of `LoopToMap` are right, and the check should not be in the
  loop to begin with. A change to `LoopToMap` (diff proposed, not applied) and a second loop that checks all
  iterations first were not taken.
- Fix: `hoist_checks` in `dace/frontend/python/nextgen/lowering/mechanisms/slice_bounds.py` removes the checks that
  remain in a loop or map after hoisting. A slice whose bounds cannot be checked before the loop is not checked and
  accesses other memory if it is out of range, as on `main`. Checks outside of loops, and the hoisted ones, are
  unchanged. Documented in `doc/frontend/differences.rst` and in the description of `frontend.runtime_slice_checks`.
- Tests (`tests/python_frontend/nextgen/wp20_slices_and_integers_test.py`): `test_loop_to_map_with_bounds_from_data`
  (SpMV becomes a map with checks on, same result), `test_no_checks_in_loops` (was `test_checks_that_stay_in_loops`:
  the six loops that kept a check, and a `while` loop, have none), `test_hoisted_check_of_element` (the element that
  the loop changes is not checked). The two changed tests asserted the behaviour that the ruling replaces.
- Not covered: with `frontend.function_call_regions=False`, a function is parsed on its own, so that a check in a
  function that is called in a loop stays and prevents `LoopToMap` (see the table of known defects).
- Also fixed (ruling 31): an index array of an unsigned type (`x[cols]`, `cols` of `uint32`) was tested for negative
  indices in the gather and scatter tasklets, and the performance warning recommended an unsigned type
  (`index_expressions` in `advanced_indexing.py`; `numpy_indexing_test.py::test_unsigned_index_array_is_not_checked`).

### 2. Wrong result with `frontend.function_call_regions=False`: done (`59b962b7db`)

- Was: `python reports/handoff/fcr_false_repro.py` exited with 1. A function with a callback and a `return` inside a
  loop, called through one more function, ran the loop three times instead of once when
  `frontend.function_call_regions` is `False`. The script exits with 0 now.
- Cause, found by applying the steps of simplification one at a time: the SDFG of the frontend is valid and correct
  without simplification. The result is wrong after the first step, `InlineSDFGs`. The middle function has a return
  of its own (the exit after a failed callback), so `InlineMultistateSDFG.apply` calls
  `inline_control_flow_regions(nsdfg, lower_returns=True)` (`dace/sdfg/utils.py`). That function collects the regions
  with `all_nodes_recursive()` and so also replaces the loop of the inner SDFG by states, in which the return is a
  state whose only edge has the condition `False`. `ControlFlowRaising` then raises loops before returns, the state
  ends up inside a `LoopRegion`, where it only ends the body, and the loop continues. This is a defect of shared code:
  `reports/handoff/inline_return_core.py` shows it with the SDFG API alone, also on `main`.
- The callback is not needed (any return in the middle function has the same effect), the `return` in a loop is.
  The default setting was wrong as well for functions with `@dace.program(inline=False)`.
- Fix, in the converter (`dace/sdfg/analysis/schedule_tree/frontend_nodes.py`): a called SDFG is marked `no_inline`
  if it has a return and it, or an SDFG nested in it, returns from a loop (`_inlining_loses_returns`). Functions
  without a return of their own are inlined as before. A call that is marked this way in a map or consume scope no
  longer starts a new state, which failed with `StopIteration` (also before, for a direct call in a map).
- Tests: `tests/python_frontend/nextgen/nested_return_test.py`, 31 cases (one to three call levels, `for` and `while`,
  with and without a value, both settings; `inline=False`; a return without a callback; calls in a map). 11 of them
  fail with the old marking.
- Not fixed, for a pull request against `main`: `inline_control_flow_regions` with `lower_returns=True` should only
  lower the regions of the SDFG it is called for (`blocks = [b for b in blocks if b.sdfg is sdfg]` before the loop).
  Tried without the frontend fix: the tests above pass with it. The shared suites did not run with it. It does not
  repair `ControlFlowRaising`, which also loses returns in loops of SDFGs without structured control flow.


## Known defects that are NOT part of the remaining work

Reported by the agents of the last rounds, not reproduced independently unless noted. The maintainer has seen the
list; none blocks "done". They belong in the description of the pull request or in later work.

| Defect | Effect | Source |
| --- | --- | --- |
| `w = np.array(v)` of a view (`v = A[1:4]`) returns undefined memory, or is rejected with "Isolated node" | Silently wrong; also on `73d56b1f8` | `integration-step9.md` |
| A nested function named like a replacement (`def sqrt(x)` inside the program) is ignored and the square root is computed (fixed for global objects only) | Silently wrong; also on `73d56b1f8` | `integration-step9.md` |
| A declared local array of which a function keeps a view in a loop, and that is assigned again in the loop, is overwritten in some programs | Silently wrong | `integration-step9.md`, `wp16.md` |
| `B[:] = A[0:4]` with eight elements in `B` reads past the slice; NumPy raises a shape error | Silently wrong | `wp13.md` |
| `v = A.flat; w = v[1:3]; w[0] = 1` changes `A` (only a slice of `A.flat` itself is a copy) | Silently wrong | `integration-step10.md` |
| `np.max`, `np.min`, `np.minimum.at`, `np.maximum.at` ignore NaN | Wrong with NaN | `wp16.md`, `integration-step10.md` |
| `def f(*args)` inlined with one argument receives the argument, not a tuple | Wrong or error; also on `73d56b1f8` | `integration-step9.md` |
| Callbacks get Python numbers instead of NumPy scalars for NumPy scalar arguments of the program, results of other DaCe programs, and variables such as `s = 0.0; s += A[i]` | Type differs | `wp11.md` |
| `b ** 2` of a Boolean array is `int64` (NumPy: `int8`); some accumulations and `np.where` results are wider than in NumPy | Type differs | `wp10.md` |
| Integer `A // A[0]` fails inside `state_fission` (core) | Error | `wp16.md` |
| A `with dace.tasklet:` block inside `try` fails | Error | `wp13.md` |
| `type(n)` of a symbolic size in an inlined function is a SymPy class | Wrong type | `integration-step9.md` |
| `A[i, idx] //= v` in a map warns about a write conflict although `i` separates the iterations | Needless warning, slower | `integration-step10.md` |
| Callbacks appending to nested global lists recompile the program on every call; preprocessing warnings repeat after a late failure | Slow, noisy | `wp16.md` |
| `from_schedule_tree` does not return the conflict report of the write-conflict pass | Missing information | `wp12.md` |
| `-fno-predictive-commoning` could not be removed: without it GCC 13.3 gave wrong results in 43 of 20,000 runs of a loop the agent considers race-free | Unexplained; needs a second look | `wp12.md` |
| Arrays on GPUs that Python keeps have no handle | Untested, no GPU | `integration-step6.md` |
| `InlineSDFG` can lose the order of writes between outputs of one node (frontend works around it) | Core; separate pull request | `wp2.md` |
| A function defined through `exec` (no source file) fails in preprocessing with `AttributeError: 'Import' object has no attribute 'body'` | Unhelpful error | seen once by the lead |
| Inlining an SDFG that has a return replaces the loops of the SDFGs nested in it by states, and a return in such a loop is lost (shared code, also on `main`; the frontend avoids it since `59b962b7db`) | Silently wrong for SDFGs built with the API | `handoff/inline_return_core.py`, reproduced |
| `@dace.program(use_explicit_cf=False)` (a debug mode) with a `return` in a loop: the loop does not run | Silently wrong; the same cause in `ControlFlowRaising` | `handoff/known_defects_repro.py` (1), reproduced |
| With `frontend.function_call_regions=False`, a function with a callback that is called in a `dace.map` fails in `_release_connectors` with `AttributeError: 'tuple' object has no attribute 'discard'` | Error | `handoff/known_defects_repro.py` (2), reproduced |
| `np.linalg.solve(S, b)` with a vector `b` fails in `Getrs.validate` (`shape_rhs[1]`) on a machine with LAPACK, with both frontends. Without LAPACK it is a callback, which is why the cloud machine did not show it | Error; probes `linalg_solvers` and `linalg_solvers__0` | `handoff/known_defects_repro.py` (3), reproduced |
| With `frontend.function_call_regions=False`, a run-time slice check in a function that is called in a loop or map stays in the nested SDFG of the function, as the function is parsed on its own; the loop does not become a map | Slower; non-default setting | `handoff/known_defects_repro.py` (4), reproduced |

Differences between the frontends that stay by decision: the classic frontend copies for `tmp << A` outside a
tasklet, truncates `A **= n`, and supports only some of the integer outlets.

## After "done"

- A separate document on splitting the pull request into several (the maintainer: "The cleanup to multiple PRs would
  be after this"). The first review estimated about 5,700 deletable lines and about 8,000 lines that belong in other
  pull requests; the fix work has since added about 15,000 lines under `dace/`.
- Ten commits of `main` are not merged into `pyfrontend2`; PR #2903 (loop variable after the loop, classic frontend)
  conflicts only in two schedule-tree test files.
- A real benchmark: six small programs showed parse time up to a third higher and run time within 15 percent of
  `73d56b1f8`, which is too small a sample to conclude anything.
- The first CI run of the job `callback-report`.
