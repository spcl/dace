# Maintainer rulings (28 December) - binding for every agent working on the fix plan

1. Type hints. Only DaCe types (`dace.float64`, `dace.float64[20]`, ...) declare the container of a LOCAL
   variable; a plain Python hint on a local (`x: int = 0`) is advisory: no cast, no `TypeError`.
   On the RETURN VALUE OF A CALLBACK, a plain hint (`-> float`, `-> int`, `-> np.float64`) still types the result,
   as on `main`, so that code computing with it compiles natively. The returned value is checked: a lossless
   conversion (int to float) passes, anything else raises `TypeError`; never a silent cast.
2. Program-level fallback (run the Python function with a warning) applies to programs that cannot be compiled,
   including C++ compile failures. Misuse of DaCe constructs (for example `return` inside `dace.map`) must raise;
   it has its own error class and no fallback level may catch it.
3. Transient arrays are allocated, owned and managed by DaCe and are exposed to Python zero-copy through the array
   interfaces (NumPy for CPU, CuPy for GPU). No Python-side allocation of transients. The only Python-owned arrays
   are those wrapped in a custom Python object created by the user (for example a `Quantity` in NDSL). When Python
   keeps a view of a transient, a DaCe-side handle keeps the allocation alive until the last view is gone.
4. A constructor-only value that changed after an opaque call may raise `RuntimeError` for now (interim).
5. NO CHANGES TO CORE TRANSFORMATIONS: nothing under `dace/transformation/` may be edited. States and nodes have
   properties for such needs (side effects, do-not-fuse); use them, or express the requirement as explicit control
   flow in the frontend or the tree-to-SDFG converter. If that is not enough, stop and report; do not edit the pass.
6. No workarounds for bad Python: `b = dace.ndarray(...); b = 0` rebinds `b`. Programs that meant a fill are fixed
   to `b[:] = 0`.
7. WP1 to WP9 are integrated into one branch before WP10 to WP13 start.
8. WP9's relaxation in `dace/sdfg/validation.py` (nested SDFGs may use only some return values) is accepted.
9. A `for` loop iterator keeps its last value after the loop, as in Python (the new frontend already does this;
   the classic frontend gets it through PR #2903). Changes to the classic frontend by other PRs are fine.

## Rulings of 2026-12-29 (during integration)

10. Returns of different shapes or types in one program. If the program has a type hint for its return value, a `return`
    that does not fit the hint is an error (raise; no fallback level may hide it). Without a return hint, the rules are
    those of JIT compilation: returning a Python object (through a callback) is fine.
11. Python keeping arrays that DaCe manages (through callbacks) is a rare case. The frontend stays correct, but must be
    as verbose as possible about every such risk and about every cost it causes: when a whole loop or region becomes a
    callback because an opaque function may keep an array, the warning must name the function, the array and the loop,
    say what happens (it runs in the Python interpreter) and say how to annotate the program to avoid it. Functions
    such as `log` may be code the user cannot decorate, so there must be a way that does not need access to the
    function: an inline read-only hint at the call site in the program and/or configuration entries that make the
    frontend less conservative about what callbacks do to transient data.
12. CI must print a report of every difference in the number of generated callbacks between the two frontends (next to
    checking that both are correct), in the CI logs, so that overly strict callback generation is visible.

## Rulings of 2026-12-29 (after integration)

13. The exit after a failed callback stays an explicit branch on the `__exception` scalar in the SDFG (WP5's design).
14. Strict mode (`frontend.strict_fallback`, used by tests and probes) keeps turning off both the whole-program
    fallback and the one-statement retries after a late failure: an invalid SDFG is a defect that tests must show.
15. `dace.readonly` means that the function neither modifies nor keeps its arguments.
16. WP10 to WP13 and a defects package (WP16) go ahead on top of `fix/integrated`.
Note on item 5 (no edits under `dace/transformation`): `dace/transformation/passes/write_conflict_resolution.py` is a
file this pull request itself adds. WP12, and only WP12, may edit that one file; every transformation that exists on
`main` stays untouched. (Lead's reading of the ruling; reported to the maintainer.)

## Rulings of 2026-12-29, evening (answers to the questions of WP10 and WP11)

17. In a callback, `1 / x` with `x` a NumPy scalar that is zero gives `inf` as in CPython. Accepted.
18. Lists with mixed element types are a topic for a future pull request; DaCe does not support mixed types. If a type
    hint gives the element type and the list holds more than one type, the behaviour is undefined (the frontend treats
    the list as the hinted type and adds no checks and no callbacks for it). If the type is known to be a `Union`, the
    value is a Python object.
19. The result type of power operations ALWAYS follows Python and is floating point, unless the frontend can prove that
    both operands are integral and the exponent is nonnegative. This holds for the classic frontend too ("This should
    have also been the case in Classic"). (Maintainer's words: "unless we can prove both are integral and nonnegative";
    the lead reads "nonnegative" as a condition on the exponent, because Python gives an integer for `(-2) ** 3`.)
20. `A[idx] op= v` with repeated indices follows NumPy (each index updated once), although that is slower. DaCe must
    also offer an update function for the accumulating form (every occurrence counts), so that the fast parallel
    lowering stays reachable.
21. Slice bounds follow the treatment of negative indices: the frontend tries to prove that a bound is in range and
    nonnegative; if it cannot, it uses the `pyindex` function (the fast negative offset) for the bound. No run-time
    clamping with `min`/`max`.

## Rulings of 2026-12-30

22. Legacy memlet syntax (`a << A`, `b >> B`, and the forms with write-conflict resolution) is DaCe syntax ONLY inside a
    `with dace.tasklet` region (and the other explicit-dataflow regions that are tasklets). Outside such a region the
    operators behave as in Python (shifts). Streams have methods (`push`, `pop`, ...) for reads and writes. No
    `DaceUsageError` for the old forms.
23. Slices whose bounds are out of range: a compile-time error when the frontend can prove it statically. When it can
    be neither proven in range nor proven out of range, a run-time check is wanted if it is not added too often
    (the maintainer asked how often it would be added: measure before deciding the default).
24. A power whose integrality cannot be proven is floating point (ruling 19). A symbol has an integer dtype and
    assumptions (positive, nonnegative), which count as proof. A scalar of unknown sign gives a floating-point value,
    and using it where an integer is required (a size, an index, a range bound) is an error whose message offers the
    outlets: an explicit cast (`int(...)`, `dace.int32(...)`, `np.int64(...)`) or assignment to a variable declared
    integral (`a: dace.int64 = ...`). Model: "expecting integer, got float. If integer either use an explicit cast
    (int(...), dace.int32(...), np.int64(...)) or assign to another variable that is integral (a: dace.int64 = ...)",
    less verbose.
25. The remaining questions of the second phase go with the lead's recommendations (review doc, "Questions waiting for
    the maintainer"): "nonnegative" in ruling 19 applies to the exponent only; `A **= n` on an integer array with an
    exponent of unknown sign is a `DaceUsageError` (a lossy store), with the outlets of ruling 24 in the message;
    `Optional` of one numeric type is treated as that type (not a Python object); `argmin`/`argmax` keep returning
    `int64` as in NumPy (the lead's decision); parallel sums of floating-point numbers may differ from the Python loop
    in the last bits, documented; `-` and `/` stay parallel reductions; `A.flat[...]` slices are copies as in NumPy;
    a constant too wide for a narrow scalar raises NumPy's `OverflowError`; `(1, 2)` without a hint stays as it is
    until the pull request on mixed types; WP14's element-type rule for return hints and both remedies for kept
    arrays stay; the tests and probes where the new frontend generates more callbacks than the classic one get a
    small package.
26. Addition to ruling 22: the classic frontend's treatment of `tmp << A` outside a tasklet is wrong and stays as it
    is; the tests were adapted adequately in the pull request. An object that implements the shift methods
    (`__lshift__`, `__rshift__`, `__rlshift__`, `__rrshift__`, and the in-place forms) with side effects must have
    them called: outside a tasklet the new frontend lowers `A >> x` to the call `A.__rshift__(x)` as Python does.
27. Addition to ruling 24: another pull request adds `positive=True` to symbols wherever that is known, so exponents
    will usually be annotated. When the exponent of a power is an external symbol (a free symbol or a symbolic
    argument of the program) without assumptions, the frontend warns that the expression becomes floating point
    because no assumptions were given, and says how to give them.
28. Accepted as built (2026-12-30): `None` for an `Optional` number is a compile-time value (WP21); the two places
    where a too-wide value wraps instead of raising (`a[0] = 200` on `int8`, an `int8` argument plus 200) stay and are
    documented; WP19 as delivered. Stream arrays (`streams[0].push(x)`) are deferred to a separate pull request.
29. Run-time slice checks (ruling 23): the default stays ON, and checks that do not depend on the loop variable are
    hoisted out of the loop so that they do not prevent `LoopToMap` (the "middle way"). `A[-3:]` on an array of two
    elements (a negative bound beyond the start) is an error like any other out-of-range bound: "DaCe programs are
    more restricted and it's ok". A floating-point value such as `N / 2` cannot be used as a size: that is exactly
    right, and it is an error with the outlets of ruling 24.
30. Closing decisions of 2026-12-30. Two items remain until the work counts as done:
    (a) SpMV must stay parallelizable: a run-time slice check inside a loop must not prevent `LoopToMap`. "There is
        absolutely no reason for the transformation not to work. At worst there is a RAR hazard and the checks are
        simple to do."
    (b) With `frontend.function_call_regions=False`, a function with a callback and a `return` inside a loop gives
        wrong results: that needs to be fixed.
    Accepted as they are: the `DaceSyntaxError` in strict mode for a nested function that assigns an attribute of a
    captured object and is passed to an opaque function; `for i in dace.map[0:N/2]` as a `DaceUsageError`; the
    adapted `test_dealias_memlet_composition`; a hoisted slice check raising before the loop starts; the classic
    frontend left unchanged; memlet subsets inside tasklets keeping their symbolic meaning.
31. After the handoff (2026-12-30), on 30a: the two rules of `LoopToMap` that refuse the SpMV loop (a `return` in the
    loop, and side effects whose order must not change) "make sense actually. The solution is not to have that check
    in there to begin with." `LoopToMap` is not changed. The fix of the test for negative indices on index arrays of
    an unsigned type is wanted. "Let's avoid any further feature creep in this pr. We already achieve parity". The
    fix of 30b in the converter was accepted ("ok").
32. On the same day, replacing ruling 29 and the removal of checks of ruling 31: "I am concerned that there is some
    special-casing involved in this hoist_checks and, e.g., function_call_regions. Maybe we should just have a strict
    Python mode that has those checks everywhere." Confirmed: "I agree with runtime_slice_checks and to erase
    hoist_checks. Ruling 29 is ok to be reversed now. Unfortunate but ultimately DaCe is an HPC framework so codes
    are assumed to be optimizable". `frontend.runtime_slice_checks` is that mode: off by default; if on, every
    unproven slice is checked where the program uses it, also in loops, maps and called functions. No hoisting. All
    files are to be formatted according to the pre-commit settings.
