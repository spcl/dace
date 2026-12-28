# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the optional BreakAntiDependence pass (snapshot-rename to break a
loop-carried WAR so LoopToMap can parallelize). SDFGs via the Python frontend."""

import contextlib
import os

import numpy as np

import dace
from dace.codegen import cppunparse
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate.loop_to_map import LoopToMap
from dace.transformation.passes.break_anti_dependence import BreakAntiDependence

N = dace.symbol("N")
#: An int64 extent, so the frontend infers an int64 iterator and casts it to meet an int32 index array.
N_INT64 = dace.symbol("N", dace.int64)


def _nmaps(sdfg):
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))


def _nloops(sdfg):
    return len([r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable])


def _sequential_only_as_fallback(sdfg) -> bool:
    """Every loop left is the fallback arm of a versioning."""
    loops = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable]
    return all(loop.pinned_by for loop in loops)


def _l2m(sdfg):
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        sdfg.apply_transformations_repeated(LoopToMap)


def test_break_anti_dependence_read_ahead_parallelizes():
    """``a[i] = a[i+1] + b[i]`` is a read-ahead WAR: renaming snapshots ``a`` so the
    loop maps, value-preserving (TSVC s121)."""

    @dace.program
    def s121(a: dace.float64[N], b: dace.float64[N]):
        for i in range(N - 1):
            a[i] = a[i + 1] + b[i]

    base = s121.to_sdfg(simplify=True)
    _l2m(base)
    assert _nmaps(base) == 0  # LoopToMap alone refuses the anti-dependence

    sdfg = s121.to_sdfg(simplify=True)
    assert BreakAntiDependence().apply_pass(sdfg, {}) == 1
    _l2m(sdfg)
    sdfg.validate()
    assert _nmaps(sdfg) >= 1 and _nloops(sdfg) == 0

    a = np.arange(1, 9, dtype=np.float64)
    b = np.arange(8, dtype=np.float64) * 0.5
    ref = a.copy()
    for i in range(7):
        ref[i] = a[i + 1] + b[i]  # reads ORIGINAL a (read-ahead)
    out = a.copy()
    sdfg(a=out, b=b.copy(), N=8)
    assert np.allclose(out, ref)


def test_break_anti_dependence_read_behind_refused():
    """``a[i] = a[i-1] + b[i]`` is a read-behind RAW recurrence: renaming would be
    unsound, so the pass refuses and the loop stays sequential (TSVC s112)."""

    @dace.program
    def s112(a: dace.float64[N], b: dace.float64[N]):
        for i in range(1, N):
            a[i] = a[i - 1] + b[i]

    sdfg = s112.to_sdfg(simplify=True)
    assert BreakAntiDependence().apply_pass(sdfg, {}) is None  # refused
    _l2m(sdfg)
    assert _nloops(sdfg) >= 1  # recurrence stays a sequential loop

    a = np.arange(1, 9, dtype=np.float64)
    b = np.arange(8, dtype=np.float64) * 0.5
    ref = a.copy()
    for i in range(1, 8):
        ref[i] = ref[i - 1] + b[i]
    out = a.copy()
    sdfg(a=out, b=b.copy(), N=8)
    assert np.allclose(out, ref)


def test_a_read_past_every_written_index_needs_no_snapshot():
    """Reproducer: ``a[i] = a[i + N // 2] + b[i]`` for ``i < N // 2`` reads only what no iteration writes, so there
    is no anti-dependence to break; the pass snapshotted ``a`` anyway (an extra copy map once copies became maps)."""

    @dace.program
    def read_past(a: dace.float64[N], b: dace.float64[N]):
        for i in range(N // 2):
            a[i] = a[i + N // 2] + b[i]

    sdfg = read_past.to_sdfg(simplify=True)
    assert BreakAntiDependence().apply_pass(sdfg, {}) is None
    _l2m(sdfg)
    assert _nmaps(sdfg) == 1 and _nloops(sdfg) == 0
    a = np.arange(1, 10, dtype=np.float64)
    b = np.arange(9, dtype=np.float64) * 0.5
    ref = a.copy()
    ref[:4] = a[4:8] + b[:4]
    out = a.copy()
    sdfg(a=out, b=b.copy(), N=9)
    assert np.allclose(out, ref)


def test_break_anti_dependence_out_of_place_noop():
    """An out-of-place shifted read ``c[i] = a[i+1] + b[i]`` is already parallel
    (distinct arrays); the pass leaves it alone."""

    @dace.program
    def shift(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
        for i in range(N - 1):
            c[i] = a[i + 1] + b[i]

    sdfg = shift.to_sdfg(simplify=True)
    assert BreakAntiDependence().apply_pass(sdfg, {}) is None  # nothing to break
    sdfg.validate()


def test_break_anti_dependence_symbolic_offset_positive_by_the_facts_renames_without_a_trap():
    """``a[i] = a[i + inc] + b[i]`` (TSVC s175) with ``inc`` known positive: a read-ahead the rename needs no runtime
    check for. (Known only nonnegative, ``inc == 0`` would alias a sibling write; see the versioned tests.)"""
    inc = dace.symbol("inc")

    @dace.program
    def s175_nonnegative_offset(a: dace.float64[N], b: dace.float64[N]):
        for i in range(N - inc):
            a[i] = a[i + inc] + b[i]

    sdfg = s175_nonnegative_offset.to_sdfg(simplify=True)
    sdfg.set_symbol_predicates("inc", frozenset({dace.symbolic.Predicate.POSITIVE}))
    assert BreakAntiDependence().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    _l2m(sdfg)
    assert _nmaps(sdfg) >= 1 and _nloops(sdfg) == 0
    assert not [
        n for st in sdfg.states() for n in st.nodes() if isinstance(n, nodes.Tasklet) and "abort()" in n.code.as_string
    ]
    n = 32
    rng = np.random.default_rng(3)
    for inc_value in (1, 3):
        a0, b = rng.random(n), rng.random(n)
        got, expected = a0.copy(), a0.copy()
        sdfg(a=got, b=b, N=n, inc=inc_value)
        for i in range(n - inc_value):
            expected[i] = a0[i + inc_value] + b[i]
        assert np.allclose(got, expected), inc_value


def test_break_anti_dependence_unknown_sign_offset_is_versioned_through_full_canonicalize():
    """``a[i] = a[i + inc] + b[i]`` with ``inc`` of unknown sign: the loop is versioned on ``inc >= 0`` (renamed and
    parallel) and keeps its original form otherwise; both branches compute the reference."""
    from dace.sdfg.state import ConditionalBlock
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    inc = dace.symbol("inc")

    @dace.program
    def s175_unknown_sign_offset(a: dace.float64[N + 8], b: dace.float64[N + 8]):
        for i in range(4, N):
            a[i] = a[i + inc] + b[i]

    sdfg = s175_unknown_sign_offset.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    conditions = [
        c.as_string
        for r in sdfg.all_control_flow_regions()
        if isinstance(r, ConditionalBlock)
        for c, branch in r.branches
        if c is not None
    ]
    assert any("inc" in c for c in conditions), conditions
    assert _nmaps(sdfg) >= 1

    n = 40
    rng = np.random.default_rng(1)
    for inc_value in (-3, -1, 0, 1, 4):
        a0, b = rng.random(n + 8), rng.random(n + 8)
        got, expected = a0.copy(), a0.copy()
        sdfg(a=got, b=b, N=n, inc=inc_value)
        for i in range(4, n):
            expected[i] = expected[i + inc_value] + b[i]
        assert np.allclose(got, expected), inc_value


def test_break_anti_dependence_versions_a_difference_offset_on_its_sign():
    """``a[i] = a[i + K - M] + b[i]``: the offset ``K - M`` has no known sign. It is a read-ahead exactly when
    ``K - M >= 0``, so the loop is renamed under that condition and kept as the read-behind recurrence otherwise --
    never renamed unconditionally (``K < M`` renamed computes the wrong result)."""
    from dace.sdfg.state import ConditionalBlock

    K, M = dace.symbol("K"), dace.symbol("M")

    @dace.program
    def diff_offset_versioned(a: dace.float64[N + 8], b: dace.float64[N + 8]):
        for i in range(M, N):
            a[i] = a[i + K - M] + b[i]

    sdfg = diff_offset_versioned.to_sdfg(simplify=True)
    assert BreakAntiDependence().apply_pass(sdfg, {}) == 1
    versions = [r for r in sdfg.all_control_flow_regions() if isinstance(r, ConditionalBlock)]
    assert len(versions) == 1
    assert sum(1 for c, branch in versions[0].branches if c is not None) == 1
    sdfg.validate()

    rng = np.random.default_rng(7)
    for n, k, m in ((16, 2, 5), (16, 5, 2), (16, 3, 3)):
        a = rng.random(n + 8)
        b = rng.random(n + 8)
        ref_a = a.copy()
        for i in range(m, n):
            ref_a[i] = ref_a[i + k - m] + b[i]
        a_run = a.copy()
        sdfg(a=a_run, b=b, N=n, K=k, M=m)
        assert np.allclose(a_run, ref_a), (k, m)


def test_break_anti_dependence_sum_of_symbols_offset_renames():
    """``a[i] = a[i + K + P] + b[i]`` -- the carried offset ``K + P`` is a sum of
    nonnegative symbols, hence provably ``>= 0`` (the soundness condition for the
    snapshot rename). It must still be renamed and parallelized, confirming the
    nonnegative-difference refusal does not over-reject genuine read-ahead WARs."""
    K, P = dace.symbol("K"), dace.symbol("P")

    @dace.program
    def sum_offset(a: dace.float64[N], b: dace.float64[N]):
        for i in range(N - K - P):
            a[i] = a[i + K + P] + b[i]

    sdfg = sum_offset.to_sdfg(simplify=True)
    sdfg.set_symbol_predicates("K", frozenset({dace.symbolic.Predicate.POSITIVE}))
    sdfg.set_symbol_predicates("P", frozenset({dace.symbolic.Predicate.NONNEGATIVE}))
    assert BreakAntiDependence().apply_pass(sdfg, {}) == 1
    assert any(name.endswith("_antidep_snap") for name in sdfg.arrays), list(sdfg.arrays)
    _l2m(sdfg)
    assert _nmaps(sdfg) >= 1 and _nloops(sdfg) == 0
    sdfg.validate()

    # Numerical correctness with nonnegative symbol values K=1, P=2 (read-ahead).
    n, k, p = 32, 1, 2
    rng = np.random.default_rng(11)
    a = rng.random(n)
    b = rng.random(n)
    ref_a = a.copy()
    for i in range(n - k - p):
        ref_a[i] = ref_a[i + k + p] + b[i]
    a_run = a.copy()
    sdfg(a=a_run, b=b, N=n, K=k, P=p)
    assert np.allclose(a_run, ref_a), f"max-diff {np.abs(a_run - ref_a).max()}"


def test_break_anti_dependence_data_indirected_offset_via_runtime_check():
    """``a[i + idx[i]] -> a[i]`` -- the SDFG splits the index computation into a
    separate state binding a free symbol (e.g. ``__sym_i_plus_idx_slice := i +
    idx[i]``); the read subset of ``a`` is that symbol. The carried offset
    ``__sym - i`` is resolved by walking back through interstate-edge
    assignments + the producing tasklet to the array read ``idx[i]``. Renaming
    is sound iff every element of ``idx`` is positive, so the pass plants a
    per-element ``std::abort`` guard tasklet (one input edge reading
    ``idx`` whole, CPP body with a tight ``for`` loop checking each slot)."""
    idx_dtype = dace.int32

    @dace.program
    def indirect_break_anti_dependence_data_indirected_offset_via_runtime_check(
        a: dace.float64[N_INT64], b: dace.float64[N_INT64], idx: idx_dtype[N_INT64]
    ):
        # Bound at N-1 so a[i + idx[i]] with idx[i] == 1 stays in range.
        for i in range(N - 1):
            a[i] = a[i + idx[i]] + b[i]

    sdfg = indirect_break_anti_dependence_data_indirected_offset_via_runtime_check.to_sdfg(simplify=True)
    assert BreakAntiDependence().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    _l2m(sdfg)
    assert _nmaps(sdfg) >= 1 and _sequential_only_as_fallback(sdfg)

    # One scan of ``idx`` before the loop picks the renamed loop or the original one; nothing aborts.
    checks = [
        n
        for st in sdfg.states()
        for n in st.nodes()
        if isinstance(n, nodes.Tasklet) and n.label.startswith("antidep_positive_")
    ]
    assert len(checks) == 1, [c.label for c in checks]
    # PARALLEL, not a serial scan: it delegates to the omp/simd min-reduction in dace/runtime/include/dace/detect.h
    assert "dace::detect_all_positive" in cppunparse.py2cpp(checks[0].code.as_string)
    assert not any(isinstance(n, nodes.Tasklet) and "abort()" in n.code.as_string for st in sdfg.states() for n in st)

    # Numerical correctness with a permutation that satisfies idx[i] > 0
    # for the in-range positions.
    n = 16
    rng = np.random.default_rng(0)
    a = rng.random(n)
    b = rng.random(n)
    idx = np.array([1] * n, dtype=np.int32)
    ref = a.copy()
    for i in range(n - 1):
        ref[i] = a[i + idx[i]] + b[i]
    out = a.copy()
    sdfg(a=out, b=b.copy(), idx=idx.copy(), N=n)
    assert np.allclose(out, ref)


# Reproducer (never remove): an indirected offset that is not positive aborted a valid program, which reads its own
# element here (review arrays-motion-4)
def test_an_indirected_offset_of_zero_runs_the_original_loop():
    @dace.program
    def indirect(a: dace.float64[N], idx: dace.int64[N], out: dace.float64[N]):
        for i in range(N):
            j = i + idx[i]
            out[i] = a[j]
            a[i] = out[i] + 1.0

    sdfg = indirect.to_sdfg(simplify=True)
    assert BreakAntiDependence().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    a, out = np.arange(5.0), np.zeros(5)
    sdfg(a=a, idx=np.zeros(5, np.int64), out=out, N=5)
    assert np.array_equal(out, np.arange(5.0))
    assert np.array_equal(a, np.arange(5.0) + 1)


def test_break_anti_dependence_read_ahead_by_the_iteration_variable():
    """``a[2*i+1]`` is written by iteration ``2*i+1`` only, after ``i`` read it: a pure anti-dependence over
    ``i < N // 2``, which the snapshot breaks, the values unchanged."""

    @dace.program
    def ahead(a: dace.float64[N], b: dace.float64[N]):
        for i in range(N // 2):
            a[i] = a[2 * i + 1] + b[i]

    sdfg = ahead.to_sdfg(simplify=True)
    assert BreakAntiDependence().apply_pass(sdfg, {})
    rng = np.random.default_rng(0)
    a, b = rng.random(17), rng.random(17)
    ref = a.copy()
    for i in range(17 // 2):
        ref[i] = ref[2 * i + 1] + b[i]
    sdfg(a=a, b=b, N=17)
    assert np.allclose(a, ref)


def test_break_anti_dependence_post_normalize_negative_stride_reverse_scan():
    """Reverse-stride scan (TSVC s112-reversed: ``for i in range(N-2, -1, -1):
    a[i+1] = a[i] + b[i]``) is a WAR pattern in iteration time -- iter 0 reads
    ``a[N-2]`` before iter 1 writes ``a[N-2]``.

    Pipeline: ``NormalizeNegativeStride`` rewrites the loop to positive stride
    with an iedge ``i := LEN_1D - _loop_pos_0 - 2`` and the loop variable
    becomes ``_loop_pos_0``. After NNS the write expression in terms of the
    new iterator ``k`` is ``a[N-1-k]`` (coefficient ``-1``).

    BAD must (a) inline the iedge binding into the memlet subsets so the
    matcher sees ``wb = N-1-k``, and (b) recognise the ``alpha = -1`` write-
    coefficient case and flip the iteration-time direction of
    ``carried_offset`` accordingly. The snapshot-and-redirect rewrite is
    direction-agnostic; only the matcher needed the extension. Numerics
    match the sequential reverse-scan oracle.
    """
    from dace.transformation.passes.canonicalize.normalization.normalize_negative_stride import NormalizeNegativeStride

    @dace.program
    def rev_scan(a: dace.float64[N], b: dace.float64[N]):
        for i in range(N - 2, -1, -1):
            a[i + 1] = a[i] + b[i]

    sdfg = rev_scan.to_sdfg(simplify=True)
    # NNS first -- BAD operates on the positive-stride form.
    nns = NormalizeNegativeStride().apply_pass(sdfg, {})
    assert nns == 1, "NormalizeNegativeStride must rewrite the negative-stride loop"
    # BAD now recognises the alpha=-1 WAR.
    bad = BreakAntiDependence().apply_pass(sdfg, {})
    assert bad == 1, "BAD must recognise the reverse-scan WAR post-NNS"
    _l2m(sdfg)
    sdfg.validate()
    assert _nmaps(sdfg) >= 1 and _nloops(sdfg) == 0, "after NNS + BAD + L2M the reverse scan must be lifted"

    # Numerics: reverse-iteration scan produces a SPECIFIC value pattern
    # (different from the forward-iteration scan because of the WAR).
    n = 8
    a = np.arange(1, n + 1, dtype=np.float64)
    b = np.arange(n, dtype=np.float64) * 0.5
    ref = a.copy()
    for i in range(n - 2, -1, -1):
        ref[i + 1] = ref[i] + b[i]  # reads ORIGINAL a[i] thanks to reverse iteration
    out = a.copy()
    sdfg(a=out, b=b.copy(), N=n)
    assert np.allclose(out, ref), f"got {out}, expected {ref}"


def test_break_anti_dependence_refuses_a_backward_read_behind():
    """``for i in range(N - 2, -1, -1): a[i] = a[i + 1] + b[i]`` reads what the previous iteration wrote: a
    true RAW, whether the loop still counts down or ``NormalizeNegativeStride`` has rewritten it. Snapshotting
    ``a[i + 1]`` as a read-ahead would read the stale original."""
    from dace.transformation.passes.canonicalize.normalization.normalize_negative_stride import NormalizeNegativeStride

    @dace.program
    def back_rec(a: dace.float64[N], b: dace.float64[N]):
        for i in range(N - 2, -1, -1):
            a[i] = a[i + 1] + b[i]

    sdfg = back_rec.to_sdfg(simplify=True)
    assert BreakAntiDependence().apply_pass(sdfg, {}) is None
    assert BreakAntiDependence(forward_reads=True).apply_pass(sdfg, {}) is None
    assert NormalizeNegativeStride().apply_pass(sdfg, {}) == 1
    assert BreakAntiDependence().apply_pass(sdfg, {}) is None
    assert BreakAntiDependence(forward_reads=True).apply_pass(sdfg, {}) is None


def test_break_anti_dependence_alpha_minus_one_with_larger_offset():
    """``alpha = -1`` with carried offset of magnitude > 1: the post-NNS
    shape of ``a[i+3] = a[i] + b[i]`` iterating in reverse.

    Sequential: at iter ``i``, writes ``a[i+3]``, reads ``a[i]``. Reverse
    iteration: iter k=0 (= original i=N-4) reads ``a[N-4]`` and writes
    ``a[N-1]``; iter k=1 (= original i=N-5) reads ``a[N-5]`` and writes
    ``a[N-2]``; ... Iter 0's read at a[N-4] doesn't overlap with iter k>0's
    writes (which go to ``a[N-1-k]`` for k=0..N-4, never reaching N-4).
    Actually a[N-4] is reached by k=3 (write at N-1-3 = N-4). So iter 0 reads
    a[N-4], iter 3 writes a[N-4] -- WAR with offset > 1 in iteration time.

    Post-NNS, BAD must classify this as WAR with offset = +3 (after the
    alpha=-1 sign flip), not RAW. Snapshot + redirect + parallelize.
    """
    from dace.transformation.passes.canonicalize.normalization.normalize_negative_stride import NormalizeNegativeStride

    @dace.program
    def kernel(a: dace.float64[N + 3], b: dace.float64[N]):
        for i in range(N - 1, -1, -1):
            a[i + 3] = a[i] + b[i]

    sdfg = kernel.to_sdfg(simplify=True)
    NormalizeNegativeStride().apply_pass(sdfg, {})
    bad = BreakAntiDependence().apply_pass(sdfg, {})
    assert bad == 1
    _l2m(sdfg)
    sdfg.validate()
    assert _nmaps(sdfg) >= 1 and _nloops(sdfg) == 0

    n = 8
    a = np.arange(1, n + 4, dtype=np.float64)
    b = np.arange(n, dtype=np.float64) * 0.5
    ref = a.copy()
    for i in range(n - 1, -1, -1):
        ref[i + 3] = ref[i] + b[i]
    out = a.copy()
    sdfg(a=out, b=b.copy(), N=n)
    assert np.allclose(out, ref)


# Reproducer: vectorize: multi-dim tile refactor + cleanup + xfail/robustness fixes (snapshot) (8342237c8d)
def test_break_anti_dependence_cast_wrapped_iterator_in_indirected_chain():
    """Regression: the frontend emits the index tasklet as ``__out = dace.int32(i) + idx_index``
    -- the iterator ``i`` is wrapped in a type-cast CALL, not a bare ``Name``. The indirected
    recogniser (:meth:`_try_recognize_indirected`) must STRIP the cast to match ``i``; otherwise
    ``a[i + idx[i]]`` mis-classifies as ``complex`` and the WAR is never broken (the loop stays
    sequential). This asserts the whole chain resolves through the cast to the ``idx`` array."""

    @dace.program
    def cast_indirect(a: dace.float64[N_INT64], b: dace.float64[N_INT64], idx: dace.int32[N_INT64]):
        for i in range(N - 1):
            a[i] = a[i + idx[i]] + b[i]

    sdfg = cast_indirect.to_sdfg(simplify=True)
    # Must recognise the indirection (renamed == 1) despite the ``dace.int32(i)`` cast.
    assert BreakAntiDependence().apply_pass(sdfg, {}) == 1
    assert any(name.endswith("_antidep_snap") for name in sdfg.arrays), list(sdfg.arrays)
    # A check over ``idx`` must be planted (idx[i] > 0 soundness).
    guards = [
        n
        for st in sdfg.states()
        for n in st.nodes()
        if isinstance(n, nodes.Tasklet) and n.label.startswith("antidep_positive_")
    ]
    assert len(guards) == 1 and guards[0].label.endswith("idx")
    _l2m(sdfg)
    sdfg.validate()
    assert _nmaps(sdfg) >= 1 and _sequential_only_as_fallback(sdfg)

    n = 16
    rng = np.random.default_rng(2)
    a, b = rng.random(n), rng.random(n)
    idx = np.ones(n, dtype=np.int32)  # idx[i] == 1 > 0, in range for i < n-1
    ref = a.copy()
    for i in range(n - 1):
        ref[i] = a[i + idx[i]] + b[i]
    out = a.copy()
    sdfg(a=out, b=b.copy(), idx=idx.copy(), N=n)
    assert np.allclose(out, ref)


# Reproducer: vectorize: multi-dim tile refactor + cleanup + xfail/robustness fixes (snapshot) (8342237c8d)
def test_break_anti_dependence_loop_invariant_array_offset_refused():
    """``a[i + idx[0]]`` -- a LOOP-INVARIANT offset read from an ARRAY (``idx[0]``, not the
    iterator). The value is not known at compile time and, being array-sourced, is NOT assumed
    nonnegative (only pure symbols get that assumption); it also is not the ``idx[i]`` per-element
    indirection shape. So the pass conservatively REFUSES it (leaves the loop sequential) rather
    than renaming under an unchecked assumption -- ``idx[0] < 0`` would be a read-behind RAW
    recurrence. (An opt-in guarded rename -- trap unless ``idx[0] > 0`` -- is a possible future
    enhancement; today's contract is safe-refuse.)"""

    @dace.program
    def inv_array(a: dace.float64[N_INT64], b: dace.float64[N_INT64], idx: dace.int32[N_INT64]):
        for i in range(N - 1):
            a[i] = a[i + idx[0]] + b[i]

    sdfg = inv_array.to_sdfg(simplify=True)
    assert BreakAntiDependence().apply_pass(sdfg, {}) is None  # refused, no rename
    assert not any(name.endswith("_antidep_snap") for name in sdfg.arrays), list(sdfg.arrays)
    _l2m(sdfg)
    assert _nloops(sdfg) >= 1 and _nmaps(sdfg) == 0  # stays a sequential loop

    # Numerical correctness with idx[0] = 1 (an in-bounds read-ahead the pass STILL refuses,
    # because it cannot prove the array-sourced offset is nonnegative). The refused loop runs
    # sequentially and reads the ORIGINAL a[i+1] (not yet written at iteration i).
    n = 12
    rng = np.random.default_rng(5)
    a, b = rng.random(n), rng.random(n)
    idx = np.ones(n, dtype=np.int32)  # idx[0] = 1 -> a[i+1], in-bounds read-ahead
    ref = a.copy()
    for i in range(n - 1):
        ref[i] = a[i + 1] + b[i]  # sequential reads ORIGINAL a[i+1]
    out = a.copy()
    sdfg(a=out, b=b.copy(), idx=idx.copy(), N=n)
    assert np.allclose(out, ref), f"max-diff {np.abs(out - ref).max()}"


def test_break_anti_dependence_pure_positive_subs_doesnt_break_indirected():
    """Regression for the iedge-substitution fix. The indirected-gather case
    (``a[i + idx[i]] = ...``) MUST still be recognised as ``WAR_indirected``
    even with the new substitution path active. The ``_collect_iedge_substitutions``
    helper specifically refuses to inline bindings whose RHS does not
    reference the loop iterator (the indirected chain
    ``__sym := i_plus_idx_slice`` would otherwise erase the chain that
    ``_try_recognize_indirected`` walks to identify the indirection array).
    """

    @dace.program
    def indirect_break_anti_dependence_pure_positive_subs_doesnt_break_indirected(
        a: dace.float64[N], b: dace.float64[N], idx: dace.int32[N]
    ):
        for i in range(N - 1):
            a[i] = a[i + idx[i]] + b[i]

    sdfg = indirect_break_anti_dependence_pure_positive_subs_doesnt_break_indirected.to_sdfg(simplify=True)
    assert BreakAntiDependence().apply_pass(sdfg, {}) == 1
    _l2m(sdfg)
    sdfg.validate()
    assert _nmaps(sdfg) >= 1 and _sequential_only_as_fallback(sdfg)


# forward_reads: break ONE read-ahead edge of an array whose other reads are true
# dependences. The loop stays sequential; what it buys is that the read-ahead no
# longer binds two otherwise-independent statements, so fission can distribute them.
K = dace.symbol("K")


@dace.program
def _mixed_carry_and_read_ahead(a: dace.float64[N], d: dace.float64[N], x: dace.float64[N]):
    """``a`` carries a recurrence AND is read ahead by a second, independent statement."""
    for i in range(1, N - 1):
        a[i] = a[i - 1] + x[i]
        d[i] = a[i + 1]


def _snaps(sdfg):
    return sorted(nm for nm in sdfg.arrays if "_split_snap" in nm)


def test_forward_reads_breaks_what_the_whole_array_policy_refuses():
    """``a[i]=a[i-1]+x[i]; d[i]=a[i+1]``: one read of ``a`` is a true recurrence, the other is a
    read-ahead. The whole-array policy disqualifies the array on the first RAW pair, because its
    goal is a loop that maps. ``forward_reads`` breaks the read-ahead edge alone."""
    whole = _mixed_carry_and_read_ahead.to_sdfg(simplify=True)
    assert BreakAntiDependence().apply_pass(whole, {}) is None
    assert not _snaps(whole)

    sdfg = _mixed_carry_and_read_ahead.to_sdfg(simplify=True)
    assert BreakAntiDependence(forward_reads=True).apply_pass(sdfg, {}) == 1
    assert len(_snaps(sdfg)) == 1
    sdfg.validate()


def test_forward_reads_preserves_values():
    n = 12
    rng = np.random.default_rng(11)
    a0, x = rng.random(n), rng.random(n)

    ref_a, ref_d = a0.copy(), np.zeros(n)
    _mixed_carry_and_read_ahead.to_sdfg(simplify=True)(a=ref_a, d=ref_d, x=x.copy(), N=n)

    sdfg = _mixed_carry_and_read_ahead.to_sdfg(simplify=True)
    assert BreakAntiDependence(forward_reads=True).apply_pass(sdfg, {}) == 1
    got_a, got_d = a0.copy(), np.zeros(n)
    sdfg(a=got_a, d=got_d, x=x.copy(), N=n)
    assert np.array_equal(got_a, ref_a)
    assert np.array_equal(got_d, ref_d)


def test_forward_reads_is_idempotent():
    """Once the read-ahead edge sits on the snapshot there is no read-ahead of the live array
    left, so a second application finds nothing and adds no second copy."""
    sdfg = _mixed_carry_and_read_ahead.to_sdfg(simplify=True)
    assert BreakAntiDependence(forward_reads=True).apply_pass(sdfg, {}) == 1
    before = sdfg.hash_sdfg()
    assert BreakAntiDependence(forward_reads=True).apply_pass(sdfg, {}) is None
    assert sdfg.hash_sdfg() == before
    sdfg.validate()


def test_forward_reads_leaves_a_same_index_read_on_the_live_array():
    """``a[i]=x[i]; d[i]=a[i]+a[i+1]`` -- only ``a[i+1]`` moves.

    ``a[i]`` is the value the SIBLING statement just wrote this iteration; redirecting it to the
    pre-loop snapshot would read the stale original.
    """

    @dace.program
    def s1244(a: dace.float64[N], d: dace.float64[N], x: dace.float64[N]):
        for i in range(N - 1):
            a[i] = x[i] * 2.0
            d[i] = a[i] + a[i + 1]

    n = 12
    rng = np.random.default_rng(12)
    x = rng.random(n)
    ref_a, ref_d = np.zeros(n), np.zeros(n)
    s1244.to_sdfg(simplify=True)(a=ref_a, d=ref_d, x=x.copy(), N=n)

    sdfg = s1244.to_sdfg(simplify=True)
    assert BreakAntiDependence(forward_reads=True).apply_pass(sdfg, {}) == 1
    got_a, got_d = np.zeros(n), np.zeros(n)
    sdfg(a=got_a, d=got_d, x=x.copy(), N=n)
    assert np.array_equal(got_a, ref_a)
    assert np.array_equal(got_d, ref_d)


def test_forward_reads_symbolic_offset_is_versioned_strictly_positive():
    """The mixed shape needs ``offset >= 1``, not the ``offset >= 0`` the whole-array policy needs.

    A sibling statement writes ``a[i]`` earlier in the SAME iteration, so an offset that turns out
    to be 0 at runtime aliases that just-written live value; redirecting it to the stale snapshot
    would be a silent miscompile. The break is versioned on exactly ``K >= 1``.
    """
    from dace.sdfg.state import ConditionalBlock

    @dace.program
    def sym_mixed(a: dace.float64[N], d: dace.float64[N], x: dace.float64[N]):
        for i in range(N - K - 1):
            a[i] = x[i] * 2.0
            d[i] = a[i] + a[i + K]

    sdfg = sym_mixed.to_sdfg(simplify=True)
    # Left to the whole-array policy, which renames it under the same condition and maps it
    BreakAntiDependence(forward_reads=True).apply_pass(sdfg, {})
    assert BreakAntiDependence().apply_pass(sdfg, {}) == 1
    conditions = [
        c.as_string
        for r in sdfg.all_control_flow_regions()
        if isinstance(r, ConditionalBlock)
        for c, branch in r.branches
        if c is not None
    ]
    assert conditions == ["(1 <= K)"], conditions


# Snapshot window: the copy covers the elements the redirected reads touch, not
# the whole array. Proportional, so it only shows where the loop sweeps a slice.
B = dace.symbol("B")
NB = dace.symbol("NB")


def _snapshot_copies(sdfg):
    """Every ``name -> snap`` copy memlet the pass planted, in state order."""
    return [
        e.data
        for st in sdfg.states()
        for e in st.edges()
        if isinstance(e.dst, nodes.AccessNode)
        and "_snap" in e.dst.data
        and e.data is not None
        and not e.data.is_empty()
    ]


def test_snapshot_copies_only_the_block_a_nested_loop_reads():
    """A blocked inner sweep ``a[i] = a[i+1] + b[i]`` over ``a[t*B : (t+1)*B]``.

    The snapshot state sits inside the outer loop, so a whole-array copy is paid once per
    outer iteration -- O(NB x N) of memcpy for an O(N) sweep. Only the block is ever read
    off the snapshot, so only the block is copied and ``N`` does not appear in the copy."""

    @dace.program
    def blocked(a: dace.float64[N], b: dace.float64[N]):
        for t in range(NB):
            for i in range(t * B, (t + 1) * B - 1):
                a[i] = a[i + 1] + b[i]

    sdfg = blocked.to_sdfg(simplify=True)
    assert BreakAntiDependence().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    copies = _snapshot_copies(sdfg)
    assert len(copies) == 1
    assert "N" not in {str(s) for s in copies[0].subset.free_symbols}, copies[0].subset

    n, b_, nb = 16, 4, 4
    rng = np.random.default_rng(21)
    a0, b0 = rng.random(n), rng.random(n)
    ref = a0.copy()
    for t in range(nb):
        for i in range(t * b_, (t + 1) * b_ - 1):
            ref[i] = ref[i + 1] + b0[i]
    got = a0.copy()
    sdfg(a=got, b=b0.copy(), N=n, B=b_, NB=nb)
    assert np.array_equal(got, ref)


def test_forward_reads_snapshot_copies_only_the_swept_window():
    """The per-edge policy shrinks the same way: a sweep of ``[4, N-4)`` reading ``a[i+1]``
    copies the ``N - 8`` elements it reads, not the array."""

    @dace.program
    def windowed(a: dace.float64[N], d: dace.float64[N], x: dace.float64[N]):
        for i in range(4, N - 4):
            a[i] = x[i] * 2.0
            d[i] = a[i] + a[i + 1]

    sdfg = windowed.to_sdfg(simplify=True)
    assert BreakAntiDependence(forward_reads=True).apply_pass(sdfg, {}) == 1
    sdfg.validate()
    copies = _snapshot_copies(sdfg)
    assert len(copies) == 1
    assert copies[0].subset.num_elements() == dace.symbolic.pystr_to_symbolic("N - 8")

    n = 16
    rng = np.random.default_rng(22)
    x = rng.random(n)
    ref_a, ref_d = np.zeros(n), np.zeros(n)
    windowed.to_sdfg(simplify=True)(a=ref_a, d=ref_d, x=x.copy(), N=n)
    got_a, got_d = np.zeros(n), np.zeros(n)
    sdfg(a=got_a, d=got_d, x=x.copy(), N=n)
    assert np.array_equal(got_a, ref_a)
    assert np.array_equal(got_d, ref_d)


def test_smt_fallback_breaks_a_guarded_indirected_read_ahead():
    """``A[i] = A[IDX[i] * IDX[i-1]] + 1`` under the guard ``IDX[i] * IDX[i-1] > i``.

    The product is non-linear and the guard lives in a branch, so the affine matcher gets no
    carried offset at all and returns ``complex``. The guard is nevertheless decisive: it forces
    every read strictly above the reading iteration, so no iteration up to and including this one
    has written the element -- a pure anti-dependence, and a pre-loop snapshot of ``A`` breaks it.

    The frontend is what makes this hard: it materializes ``IDX[i]`` once for the condition and
    again for the subscript, under different names, so the guard and the read only line up after
    their interstate bindings are expanded."""

    @dace.program
    def guarded_indirect(A: dace.float64[N], IDX: dace.int64[N]):
        for i in range(1, N):
            if IDX[i] * IDX[i - 1] > i:
                A[i] = A[IDX[i] * IDX[i - 1]] + 1.0
            else:
                A[i] = 0.0

    base = guarded_indirect.to_sdfg(simplify=True)
    _l2m(base)
    assert _nmaps(base) == 0, "LoopToMap alone must refuse the guarded indirection"

    sdfg = guarded_indirect.to_sdfg(simplify=True)
    assert BreakAntiDependence().apply_pass(sdfg, {}) == 1, "the SMT fallback should break exactly one array"
    assert any(name.endswith("_antidep_snap") or "_antidep_snap" in name for name in sdfg.arrays), (
        f"no snapshot transient was added: {sorted(sdfg.arrays)}"
    )

    n = 16
    rng = np.random.default_rng(1)
    a = rng.random(n)
    idx = np.full(n, 3, dtype=np.int64)
    expected = a.copy()
    for i in range(1, n):
        p = int(idx[i]) * int(idx[i - 1])
        expected[i] = expected[p] + 1.0 if p > i else 0.0

    got = a.copy()
    sdfg(A=got, IDX=idx.copy(), N=n)
    assert np.allclose(got, expected), "breaking the guarded anti-dependence must preserve values"


def test_smt_fallback_refuses_the_same_shape_without_the_guard():
    """Fail-closed twin of the test above: drop the branch and the read can land anywhere,
    including on an element an EARLIER iteration wrote. That is a true recurrence, and the
    snapshot would feed it stale values -- so the pass must decline, guard or no solver."""

    @dace.program
    def unguarded_indirect(A: dace.float64[N], IDX: dace.int64[N]):
        for i in range(1, N):
            A[i] = A[IDX[i] * IDX[i - 1]] + 1.0

    sdfg = unguarded_indirect.to_sdfg(simplify=True)
    before = sdfg.to_json()
    assert BreakAntiDependence().apply_pass(sdfg, {}) is None, "an unguarded indirect read is not read-ahead"
    assert sdfg.to_json() == before, "a refusing pass must leave the SDFG bit-identical"


def test_smt_fallback_refuses_when_the_indirection_array_is_written_in_the_loop():
    """The oracle models ``IDX`` as one immutable array, so the same guard means nothing once the
    loop writes ``IDX`` -- ``IDX[i]`` at the reading iteration is not ``IDX[i]`` at the writing
    one. The gate is in the pass, not in the solver, because only the pass knows the loop."""

    @dace.program
    def mutating_indirect(A: dace.float64[N], IDX: dace.int64[N]):
        for i in range(1, N):
            if IDX[i] * IDX[i - 1] > i:
                A[i] = A[IDX[i] * IDX[i - 1]] + 1.0
            else:
                A[i] = 0.0
            IDX[i - 1] = IDX[i] + 1

    sdfg = mutating_indirect.to_sdfg(simplify=True)
    before = sdfg.to_json()
    assert BreakAntiDependence().apply_pass(sdfg, {}) is None, "a loop-written indirection array must refuse"
    assert sdfg.to_json() == before, "a refusing pass must leave the SDFG bit-identical"


@dace.program
def indirected_offset_the_loop_rewrites(a: dace.float64[N + 8], idx: dace.int64[N + 8], b: dace.float64[N]):
    for i in range(N):
        a[i] = a[i + idx[i]] + b[i]
        idx[i + 1] = 0 - idx[i + 1]


def test_an_offset_array_the_loop_rewrites_is_not_renamed():
    """The positive check runs before the loop; a later iteration reads through the rewritten, negative offset."""
    sdfg = indirected_offset_the_loop_rewrites.to_sdfg(simplify=True)
    assert BreakAntiDependence().apply_pass(sdfg, {}) is None


def test_a_versioned_loop_takes_the_loops_nested_in_it_along():
    """Versioning ``i`` on the unknown sign of ``K`` replaces it, and the ``j`` loop inside it, with copies; the
    ``j`` loop of the replaced original is no longer in the SDFG and is not analyzed, and the values are kept."""
    from dace.sdfg import SDFG
    from dace.sdfg.state import ConditionalBlock

    K, M, L = dace.symbol("K"), dace.symbol("M"), dace.symbol("L")

    @dace.program
    def versioned_around_an_inner_loop(a: dace.float64[L], b: dace.float64[N], c: dace.float64[N, M + 1]):
        for i in range(N):
            for j in range(M):
                c[i, j] = c[i, j + 1] + 1.0
            a[i] = a[i + K] + b[i]

    def in_sdfg(region) -> bool:
        while not isinstance(region, SDFG):
            parent = region.parent_graph
            if isinstance(parent, ConditionalBlock):
                if all(branch is not region for _, branch in parent.branches):
                    return False
            elif parent is None or region not in parent.nodes():
                return False
            region = parent
        return True

    analyzed = []

    class Recording(BreakAntiDependence):
        def _renamable_arrays(self, loop, sdfg):
            analyzed.append(in_sdfg(loop))
            return super()._renamable_arrays(loop, sdfg)

        def forward_read_plans(self, loop, sdfg):
            analyzed.append(in_sdfg(loop))
            return super().forward_read_plans(loop, sdfg)

    sdfg = versioned_around_an_inner_loop.to_sdfg(simplify=True)
    Recording(forward_reads=True).apply_pass(sdfg, {})
    Recording().apply_pass(sdfg, {})
    assert any(isinstance(r, ConditionalBlock) for r in sdfg.all_control_flow_regions())
    assert analyzed and all(analyzed)
    sdfg.validate()

    rng = np.random.default_rng(11)
    n, m, k = 12, 5, 3
    a, b, c = rng.random(n + k), rng.random(n), rng.random((n, m + 1))
    ref_a, ref_c = a.copy(), c.copy()
    for i in range(n):
        for j in range(m):
            ref_c[i, j] = ref_c[i, j + 1] + 1.0
        ref_a[i] = ref_a[i + k] + b[i]
    sdfg(a=a, b=b, c=c, N=n, M=m, K=k, L=n + k)
    assert np.allclose(a, ref_a) and np.allclose(c, ref_c)


# Reproducer (never remove): a redirected read into a map kept the old array on the memlets inside the map
def test_a_redirected_read_into_a_map_renames_the_memlets_inside():
    @dace.program
    def map_in_loop(a: dace.float64[16], b: dace.float64[16, 3], c: dace.float64[16]):
        for i in range(15):
            for k in dace.map[0:3]:
                b[i, k] = a[i + 1] + k
            a[i] = c[i]

    for forward_reads in (False, True):
        sdfg = map_in_loop.to_sdfg(simplify=True)
        BreakAntiDependence(forward_reads=forward_reads).apply_pass(sdfg, {})
        sdfg.validate()
        a, b, c = np.arange(16.0), np.zeros((16, 3)), -np.ones(16)
        sdfg(a=a, b=b, c=c)
        assert np.array_equal(b[:15], np.arange(1.0, 16.0)[:, None] + np.arange(3.0))
        assert np.array_equal(a[:15], c[:15])


if __name__ == "__main__":
    test_break_anti_dependence_refuses_a_backward_read_behind()
    test_break_anti_dependence_read_ahead_parallelizes()
    test_break_anti_dependence_read_behind_refused()
    test_break_anti_dependence_out_of_place_noop()
    test_break_anti_dependence_symbolic_offset_positive_by_the_facts_renames_without_a_trap()
    test_break_anti_dependence_unknown_sign_offset_is_versioned_through_full_canonicalize()
    test_break_anti_dependence_versions_a_difference_offset_on_its_sign()
    test_break_anti_dependence_sum_of_symbols_offset_renames()
    test_break_anti_dependence_data_indirected_offset_via_runtime_check()
    test_break_anti_dependence_read_ahead_by_the_iteration_variable()
    test_break_anti_dependence_post_normalize_negative_stride_reverse_scan()
    test_break_anti_dependence_alpha_minus_one_with_larger_offset()
    test_break_anti_dependence_cast_wrapped_iterator_in_indirected_chain()
    test_break_anti_dependence_loop_invariant_array_offset_refused()
    test_break_anti_dependence_pure_positive_subs_doesnt_break_indirected()
    test_forward_reads_breaks_what_the_whole_array_policy_refuses()
    test_forward_reads_preserves_values()
    test_forward_reads_is_idempotent()
    test_forward_reads_leaves_a_same_index_read_on_the_live_array()
    test_forward_reads_symbolic_offset_is_versioned_strictly_positive()
    test_snapshot_copies_only_the_block_a_nested_loop_reads()
    test_forward_reads_snapshot_copies_only_the_swept_window()
    test_smt_fallback_breaks_a_guarded_indirected_read_ahead()
    test_smt_fallback_refuses_the_same_shape_without_the_guard()
    test_smt_fallback_refuses_when_the_indirection_array_is_written_in_the_loop()
    test_an_offset_array_the_loop_rewrites_is_not_renamed()
    test_a_read_past_every_written_index_needs_no_snapshot()
    test_a_versioned_loop_takes_the_loops_nested_in_it_along()
    test_a_redirected_read_into_a_map_renames_the_memlets_inside()
    test_an_indirected_offset_of_zero_runs_the_original_loop()
