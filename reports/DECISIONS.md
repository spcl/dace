# Decisions of the maintainer, by topic

This file states the rules as they stand on 2026-12-30. It is the compact form of `reports/RULINGS.md`, which keeps
all 31 rulings in the order they were given, including the ones that later rulings replaced. The numbers in brackets
are the rulings each rule comes from. Where this file and a report or the fix plan disagree, this file wins.

## Scope and process

- Nothing is pushed by an agent. The maintainer decides what goes where.
- Core transformations are not edited: nothing that exists on `main` under `dace/transformation/` may be changed.
  States and nodes have properties for such needs (side effects, do-not-fuse); otherwise express the requirement as
  explicit control flow in the frontend or in the tree-to-SDFG converter. If that is not enough, stop and ask. The one
  file under `dace/transformation` that may be edited is `passes/write_conflict_resolution.py`, because this pull
  request adds it. [5, 16 note]
- The classic frontend is left as it is unless a rule below names it. Its treatment of `tmp << A` outside a tasklet is
  wrong and stays; pull requests of others against the classic frontend are fine. [9, 26]
- CI prints every difference in the number of generated callbacks between the two frontends
  (`tests/callback_report.py`, job `callback-report`). [12]
- Callbacks must not be stricter than correctness needs. A guard is kept only where a test shows a program that goes
  wrong without it. [12, 25]
- Do not run every test suite after every change. Targeted tests and the probe suite while working; every full suite
  once, on the code that is delivered.
- The pull request is large and the maintainer is concerned about its size. No new configuration entries, public API
  or documentation pages unless a rule asks for them. The split into several pull requests is a later, separate task.

## Fallbacks and errors

- A program that cannot be compiled, including a failure of the C++ compiler, runs as the Python function with a
  warning (whole-program fallback). [2]
- Misuse of DaCe constructs raises `DaceUsageError`. No fallback level may catch it. [2]
- Strict mode (`frontend.strict_fallback`; tests and probes use it) turns off the whole-program fallback and the
  one-statement retries after a late failure: an invalid SDFG is a defect that tests must show. [14]
- The exit after a failed callback is an explicit branch on the `__exception` scalar in the SDFG. Tests that count
  conditional blocks ignore only that branch. [13]
- A constructor-only value that changed after an opaque call may raise `RuntimeError` for now. [4]

## Types and hints

- Only DaCe types declare the container of a local variable. A plain Python hint on a local is advisory: no cast, no
  `TypeError`. [1]
- A plain hint on the return value of a callback types the result and is checked: a lossless conversion (int to float)
  passes, anything else raises `TypeError`. Never a silent cast. A callback result stored into a DaCe-typed local
  follows the same check. [1]
- A program with a return hint: a `return` that does not fit the hint is an error (`DaceUsageError` when known at
  compile time, `TypeError` when known only at run time). The element type follows the lossless rule. Without a return
  hint, returns of different shapes or types give a Python object through a callback. [10, 25]
- Mixed element types are not supported; fuller support is a future pull request. A hint that gives the element type is
  trusted and a mismatch is undefined behaviour (no checks, no callbacks). A `Union` of different types is a Python
  object. `Optional` of one numeric type has that type, and `None` is a compile-time value. Numeric sequences without a
  hint behave as before WP11 (`(1, 2.5)` an array, `(1, 2)` a Python object). [18, 25, 28]
- `b = dace.ndarray(...); b = 0` rebinds `b`. Programs that mean a fill write `b[:] = 0`. [6]
- A `for` loop variable keeps its last value after the loop. [9]

## Integers, powers, sizes

- The result of a power follows Python and is floating point unless both operands are provably integral and the
  exponent is provably nonnegative ("nonnegative" applies to the exponent). This holds for arrays and for both
  frontends. Proof comes from literals, unsigned types, symbols declared `nonnegative` or `positive`, array sizes, loop
  ranges, `abs(...)`, and `assert n >= 0`. [19, 24, 25]
- A power whose exponent is an external symbol without assumptions gives one warning that says the result is floating
  point and how to annotate the symbol. [27]
- A floating-point value where an integer is required (size, shape, index, slice bound, `range` bound), including
  `N / 2`, is a `DaceUsageError` whose message names the outlets: `N // 2` for a true division, an explicit cast
  (`int(...)`, `dace.int64(...)`, `np.int64(...)`), or a variable declared integral (`m: dace.int64 = ...`). [24, 29]
- This integer rule is about Python code. Memlet subsets inside tasklets and the ranges of `@dace.map` functions keep
  their symbolic meaning as on `main`. [22, 30]
- `A **= n` on an integer array with an exponent of unproven sign is a `DaceUsageError`. [25]
- `argmin` and `argmax` return `int64`, as in NumPy. [25]
- A constant too wide for a narrow integer scalar raises NumPy's `OverflowError`. Two places wrap instead and are
  documented: `a[0] = 200` on `int8`, and an `int8` argument plus 200. [25, 28]
- Fixed-width integer overflow and unchecked out-of-bounds element reads are documented differences.

## Arrays, slices, indexing

- Transient arrays are allocated and owned by DaCe and exposed to Python zero-copy (NumPy on the CPU, CuPy on GPUs).
  When Python keeps a view, a DaCe-side handle keeps the allocation alive until the last view is gone. The only
  Python-owned arrays are those inside a custom Python object of the user. [3]
- Python keeping arrays that DaCe manages is rare. The frontend stays correct and is verbose about every cost
  (`KeptArrayWarning` names the function, the array, the call, the loop or region affected, and the remedies). The
  remedies: `@dace.readonly` on the function, `dace.readonly(f)(...)` at the call site, and
  `frontend.callbacks_may_keep_arrays: false`. `dace.readonly` means the function neither modifies nor keeps its
  arguments. [11, 15, 25]
- Slices out of range are an error, also where Python clamps (`A[-3:]` on two elements included): `DaceUsageError`
  when provable at compile time, otherwise a run-time `IndexError` from a check that runs once per evaluation of the
  slice, behind `frontend.runtime_slice_checks` (default on). Checks that do not depend on the loop variable are
  hoisted out of the loop; linear ones become a check of the first and last iteration. No clamping with `min`/`max`.
  [23, 29; replaces 21]
- A run-time slice check must not prevent `LoopToMap`. SpMV must stay parallelizable. No loop or map contains a
  check: a slice whose check cannot be hoisted (bounds read from an array in each iteration, changed by the loop or
  not linear in its variable, a slice in a branch or in a loop that can end early) is not checked and accesses other
  memory if it is out of range, as on `main`. `LoopToMap` rightly refuses loops with a `return` or with side effects
  and is not changed. [30a, 31]
- An index array of an unsigned type is not tested for negative indices. [31]
- `A[idx] op= v` with repeated indices follows NumPy (each index once). The accumulating form is `np.add.at(A, idx, v)`
  and eight other `ufunc.at` forms, lowered to the parallel scatter. [20]
- Slices of `A.flat` are copies, as in NumPy. [25]
- Parallel sums of floating-point numbers may differ from the Python loop in the last bits. `-` and `/` accumulations
  are parallel reductions too. [25]

## Callbacks and Python objects

- In a callback, `1 / x` with `x` a NumPy scalar that is zero gives `inf`, as in CPython. [17]
- Outside a tasklet an operator on a Python object calls the object's method as Python does, once, with its side
  effects, including the reflected and in-place shift methods. [26]

## Explicit dataflow

- Memlet syntax (`a << A[...]`, `b >> B[...]`, with or without conflict resolution) is DaCe syntax only inside
  tasklets (`with dace.tasklet`, `@dace.tasklet`, tasklet-style map and consume bodies), with `main`'s meaning. Outside
  a tasklet `<<` and `>>` are Python's shift operators. No `DaceUsageError` for the old forms. [22]
- Streams are read and written outside tasklets through their methods (`push`, `append`, `pop`). Stream arrays
  (`streams[0].push(x)`) are deferred to a separate pull request. [22, 28]

## Accepted as they are

- WP9's relaxation in `dace/sdfg/validation.py` (nested SDFGs may use only some return values). [8]
- `tests/schedule_tree/nesting_test.py::test_dealias_memlet_composition` compares views and memlets, not node counts.
  [30]
- A hoisted slice check raises before the loop starts, so iterations before the failing one do not run. [30]
- In strict mode, a nested function that assigns an attribute of a captured object and is passed to an opaque function
  raises `DaceSyntaxError`. [30]
- `for i in dace.map[0:N/2]` is a `DaceUsageError` (it generates C++ that does not compile on `main`). [30]

## Open

Nothing.

## Closed after the handoff

- [30a, 31] SpMV and `LoopToMap`. The maintainer on 2026-12-30, about the two rules of `LoopToMap` that refuse the
  loop (a `return` in the loop, and side effects whose order must not change): "the first two reasons make sense
  actually. The solution is not to have that check in there to begin with." And: "Let's avoid any further feature
  creep in this pr. We already achieve parity". Therefore the checks that hoisting leaves in a loop or map are
  removed (`hoist_checks` in `slice_bounds.py`), instead of a change to `LoopToMap` or a second loop that checks all
  iterations first. This holds for every loop, also `while` loops and loops that can end early, so that the rule has
  no cases. Not covered: with `frontend.function_call_regions=False` a function is parsed on its own, and a check in
  it stays if the function is called in a loop.

- [30b] With `frontend.function_call_regions=False`, a function with a callback and a `return` inside a loop gave wrong
  results. Fixed in the tree-to-SDFG converter (`59b962b7db`): a called SDFG stays nested if inlining it would lose a
  return in a loop. The cause is in shared code (`inline_control_flow_regions`, `ControlFlowRaising`), also occurs on
  `main` for SDFGs built with the API, and is not fixed there; see `reports/HANDOFF.md`.
