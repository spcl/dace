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
