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
