# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Canonicalize's parallelization of loops ``LoopToMap`` alone refuses, end-to-end through the
pipeline: the always-on anti-dependence breaking (snapshot-rename a read-ahead WAR) and the
``peel_limit`` knob (best-effort loop peeling, modulo band split). Each peeling test pins the OFF baseline
(``peel_limit=0``); the ON case asserts the loop becomes a Map AND stays value-preserving."""

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")


def _nmaps(sdfg):
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))


def _nloops(sdfg):
    return sum(1 for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion))


def _modular_map_accesses(sdfg):
    """Memlets in a state holding a map whose subset still wraps through a modulo (``%`` / ``Mod`` / ``py_mod``)."""
    return sum(
        1
        for g in sdfg.all_sdfgs_recursive()
        for st in g.states()
        if any(isinstance(n, nodes.MapEntry) for n in st.nodes())
        for e in st.edges()
        if e.data.subset is not None and any(m in str(e.data.subset) for m in ("%", "Mod", "py_mod"))
    )


@dace.program
def _s121(a: dace.float64[N], b: dace.float64[N]):
    for i in range(N - 1):
        a[i] = a[i + 1] + b[i]


def test_break_anti_dependence_parallelizes():
    """``a[i] = a[i+1] + b[i]`` is a pure read-ahead WAR (TSVC s121) that LoopToMap refuses; the array is
    snapshot-renamed so the loop becomes a Map, value-preserving."""
    on = _s121.to_sdfg(simplify=True)
    canonicalize(on, validate=True, peel_limit=0)
    assert _nmaps(on) >= 1 and _nloops(on) == 0, "anti-dependence breaking must parallelize the WAR loop"

    a = np.arange(1, 9, dtype=np.float64)
    b = np.arange(8, dtype=np.float64) * 0.5
    ref = a.copy()
    for i in range(7):
        ref[i] = a[i + 1] + b[i]  # reads the ORIGINAL a (read-ahead)
    got = a.copy()
    on(a=got, b=b.copy(), N=8)
    assert np.allclose(got, ref)


@dace.program
def _front_conflict(A: dace.float64[N], B: dace.float64[N]):
    for i in range(N):
        A[i] = B[i] * 2.0
        if i == 0:
            A[N - 1] = A[N - 1] + 1.0


def test_loop_peeling_front_conflict_knob_parallelizes():
    """A first-iteration guard writes a conflicting extra location
    (``if i==0: A[N-1]+=1``): off by default the write-write conflict keeps the
    loop sequential; with ``peel_limit>0`` the front iteration is peeled off and
    the now-dead guard pruned, leaving a disjoint-write remainder that maps,
    value-preserving."""
    off = _front_conflict.to_sdfg(simplify=True)
    canonicalize(off, validate=True, peel_limit=0)
    assert _nmaps(off) == 0 and _nloops(off) == 1, "boundary-conflict loop must stay sequential without the knob"

    on = _front_conflict.to_sdfg(simplify=True)
    canonicalize(on, validate=True, peel_limit=8)
    assert _nmaps(on) >= 1 and _nloops(on) == 0, "peeling must unblock the boundary-conflict loop"

    A = np.arange(1, 9, dtype=np.float64)
    B = np.arange(8, dtype=np.float64) + 0.5
    ref_A = A.copy()
    _front_conflict.to_sdfg(simplify=True)(A=ref_A, B=B.copy(), N=8)
    got = A.copy()
    on(A=got, B=B.copy(), N=8)
    assert np.allclose(got, ref_A)


@dace.program
def _back_conflict(A: dace.float64[N], B: dace.float64[N]):
    for i in range(N):
        # The guard runs before the body writes ``A[0]`` at ``i = 0``: an earlier iteration of the later statement,
        # so distribution cannot split the two and only peeling parallelizes the loop
        if i == N - 1:
            A[0] = A[0] + 1.0
        A[i] = B[i] * 2.0


# Reproducer: feat(canonicalize): peeling-driven parallelization — back-peel fix, range-aware LiftTrivia... (eb99dcf5a5)
def test_loop_peeling_back_conflict_knob_parallelizes():
    """A last-iteration guard writes a conflicting extra location
    (``if i==N-1: A[0]+=1``) before the body: off by default the write-write conflict, which runs backward
    from the guard to the body's ``i = 0`` store and so also blocks distribution, keeps the loop sequential; with ``peel_limit>0`` the final iteration is peeled off
    (anchored on the concrete loop end, not the loop variable) and the now-dead
    guard pruned, leaving a disjoint-write remainder that maps, value-preserving.
    Exercises the back-peel path, which must substitute ``end - k*stride`` so no
    loop-defined symbol survives past the loop to block LoopToMap."""
    off = _back_conflict.to_sdfg(simplify=True)
    canonicalize(off, validate=True, peel_limit=0)
    assert _nmaps(off) == 0 and _nloops(off) == 1, "boundary-conflict loop must stay sequential without the knob"

    on = _back_conflict.to_sdfg(simplify=True)
    canonicalize(on, validate=True, peel_limit=8)
    assert _nmaps(on) >= 1 and _nloops(on) == 0, "peeling must unblock the boundary-conflict loop"

    A = np.arange(1, 9, dtype=np.float64)
    B = np.arange(8, dtype=np.float64) + 0.5
    ref_A = A.copy()
    _back_conflict.to_sdfg(simplify=True)(A=ref_A, B=B.copy(), N=8)
    got = A.copy()
    on(A=got, B=B.copy(), N=8)
    assert np.allclose(got, ref_A)


@dace.program
def _multi_front(A: dace.float64[N], B: dace.float64[N]):
    for i in range(N):
        A[i] = B[i] * 2.0
        if i == 0:
            A[N - 1] = A[N - 1] + 1.0
        elif i == 1:
            A[N - 2] = A[N - 2] + 1.0


# Reproducer: feat(canonicalize): peeling-driven parallelization — back-peel fix, range-aware LiftTrivia... (eb99dcf5a5)
def test_loop_peeling_multi_front_iter_knob_parallelizes():
    """Two first-iteration guards each write a conflicting extra location
    (``if i==0: A[N-1]+=1 elif i==1: A[N-2]+=1``): peeling must take off the first
    *two* iterations and prune both now-dead boundary guards (the if/elif lowers to
    nested conditionals) so the disjoint-write remainder maps. Exercises peeling at
    count>1 plus the multi-branch dead-guard collapse."""
    off = _multi_front.to_sdfg(simplify=True)
    canonicalize(off, validate=True, peel_limit=0)
    assert _nmaps(off) == 0 and _nloops(off) == 1, "multi-iteration boundary conflict must stay sequential off"

    on = _multi_front.to_sdfg(simplify=True)
    canonicalize(on, validate=True, peel_limit=8)
    assert _nmaps(on) >= 1 and _nloops(on) == 0, "peeling two front iterations must unblock the loop"

    A = np.arange(1, 9, dtype=np.float64)
    B = np.arange(8, dtype=np.float64) + 0.5
    ref_A = A.copy()
    _multi_front.to_sdfg(simplify=True)(A=ref_A, B=B.copy(), N=8)
    got = A.copy()
    on(A=got, B=B.copy(), N=8)
    assert np.allclose(got, ref_A)


@dace.program
def _multi_front_else(A: dace.float64[N], B: dace.float64[N]):
    for i in range(N):
        if i == 0:
            A[N - 1] = B[i] + 1.0
        elif i == 1:
            A[N - 2] = B[i] + 1.0
        else:
            A[i] = B[i] * 2.0


# Reproducer: feat(canonicalize): peeling-driven parallelization — back-peel fix, range-aware LiftTrivia... (eb99dcf5a5)
def test_loop_peeling_multi_front_else_iter_knob_parallelizes():
    """The if/elif/**else** form (``if i==0 ... elif i==1 ... else: A[i]=...``): after
    peeling two front iterations the special-cased arms are dead contradictions and
    the else body is a range tautology -- the guards collapse, leaving the bare
    ``A[i]=B[i]*2`` remainder that maps. Exercises tautology unwrapping of the else
    arm, not just dead-branch removal."""
    off = _multi_front_else.to_sdfg(simplify=True)
    canonicalize(off, validate=True, peel_limit=0)
    assert _nmaps(off) == 0 and _nloops(off) == 1, "if/elif/else boundary conflict must stay sequential off"

    on = _multi_front_else.to_sdfg(simplify=True)
    canonicalize(on, validate=True, peel_limit=8)
    assert _nmaps(on) >= 1 and _nloops(on) == 0, "peeling must collapse the if/elif/else and map the remainder"

    A = np.arange(1, 9, dtype=np.float64)
    B = np.arange(8, dtype=np.float64) + 0.5
    ref_A = A.copy()
    _multi_front_else.to_sdfg(simplify=True)(A=ref_A, B=B.copy(), N=8)
    got = A.copy()
    on(A=got, B=B.copy(), N=8)
    assert np.allclose(got, ref_A)


@dace.program
def _multi_back(A: dace.float64[N], B: dace.float64[N]):
    for i in range(N):
        A[i] = B[i] * 2.0
        if i == N - 1:
            A[0] = A[0] + 1.0
        elif i == N - 2:
            A[1] = A[1] + 1.0


# Reproducer: feat(canonicalize): peeling-driven parallelization — back-peel fix, range-aware LiftTrivia... (eb99dcf5a5)
def test_loop_peeling_multi_back_iter_knob_parallelizes():
    """The final-iterations analogue (``if i==N-1 ... elif i==N-2 ...``): peeling must
    take off the last *two* iterations (anchored on the loop end, no loop symbol
    leaking) and prune both dead guards so the remainder maps."""
    off = _multi_back.to_sdfg(simplify=True)
    canonicalize(off, validate=True, peel_limit=0)
    assert _nmaps(off) == 0 and _nloops(off) == 1, "multi-iteration tail conflict must stay sequential off"

    on = _multi_back.to_sdfg(simplify=True)
    canonicalize(on, validate=True, peel_limit=8)
    assert _nmaps(on) >= 1 and _nloops(on) == 0, "peeling two tail iterations must unblock the loop"

    A = np.arange(1, 9, dtype=np.float64)
    B = np.arange(8, dtype=np.float64) + 0.5
    ref_A = A.copy()
    _multi_back.to_sdfg(simplify=True)(A=ref_A, B=B.copy(), N=8)
    got = A.copy()
    on(A=got, B=B.copy(), N=8)
    assert np.allclose(got, ref_A)


@dace.program
def _fixed_read(a: dace.float64[N], b: dace.float64[N]):
    for i in range(N):
        a[i] = a[0] + b[i]


# Reproducer: fix(loop-to-map, licm): parallelize the peeled fixed-read pattern (762cb2b9d4)
def test_loop_peeling_fixed_read_first_iter_knob_parallelizes():
    """``a[i] = a[1] + b[i]`` (textbook): every iteration reads the fixed ``a[1]``,
    which iteration 1 itself writes -- a loop-carried flow dependence (0-indexed:
    iteration 0 writes ``a[0]``, the rest read it). Off by default it stays a
    sequential loop; with ``peel_limit>0`` iteration 0 is peeled off and the
    remainder reads a now-fixed ``a[0]`` (disjoint from the ``a[1:N]`` writes), so
    it maps and runs, value-preserving. Exercises the LoopToMap conflict-analysis
    fix (a loop-invariant read disjoint from the ranged write is not a conflict)
    plus the LICM map-scope fix (the read of a map-written array is not hoisted)."""
    off = _fixed_read.to_sdfg(simplify=True)
    canonicalize(off, validate=True, peel_limit=0)
    assert _nmaps(off) == 0 and _nloops(off) == 1, "the carried fixed-read loop must stay sequential without the knob"

    on = _fixed_read.to_sdfg(simplify=True)
    canonicalize(on, validate=True, peel_limit=8)
    assert _nmaps(on) >= 1 and _nloops(on) == 0, "peeling iteration 0 must unblock the fixed-read remainder"

    a = np.arange(1, 9, dtype=np.float64)
    b = np.arange(8, dtype=np.float64) + 0.5
    ref_a = a.copy()
    _fixed_read.to_sdfg(simplify=True)(a=ref_a, b=b.copy(), N=8)
    got = a.copy()
    on(a=got, b=b.copy(), N=8)
    assert np.allclose(got, ref_a)


@dace.program
def _mod_wrap_plus1(A: dace.float64[N], B: dace.float64[N]):
    for i in range(N):
        A[(i + 1) % N] = B[i] * 2.0


@dace.program
def _mod_wrap_minus1(A: dace.float64[N], B: dace.float64[N]):
    for i in range(N):
        A[(i - 1) % N] = B[i] * 2.0


@dace.program
def _mod_wrap_plus3(A: dace.float64[N], B: dace.float64[N]):
    for i in range(N):
        A[(i + 3) % N] = B[i] * 2.0


@pytest.mark.parametrize("prog,offset", [(_mod_wrap_plus1, 1), (_mod_wrap_minus1, -1), (_mod_wrap_plus3, 3)])
# Reproducer: feat(canonicalize): peeling-driven parallelization — back-peel fix, range-aware LiftTrivia... (eb99dcf5a5)
def test_loop_peeling_modulo_wraparound_knob_parallelizes(prog, offset):
    """A wrap-around write ``A[(i + k) % N] = ...`` is non-affine (the ``% N`` wraps
    at the boundary): without the knob it maps only as a scatter through ``% N``, once
    the dependence proof shows the index a permutation. With ``peel_limit>0`` the wrapping
    iterations are peeled off (the back for a positive offset, the front for a
    negative one) and the modulo over the remainder is folded to the plain affine
    index ``i + k`` -- so the body maps. The fold (band reduction) makes both the
    remainder and the peeled iterations affine, so the result never depends on C's
    truncated ``%`` (correct for any sign of ``k`` and symbolic ``N``)."""
    off = prog.to_sdfg(simplify=True)
    canonicalize(off, validate=True, peel_limit=0)
    # Without the knob the dependence proof still maps the wrap, as a scatter through ``% N``.
    assert _modular_map_accesses(off) >= 1, "without the knob the wrap maps only as a modular scatter"

    on = prog.to_sdfg(simplify=True)
    canonicalize(on, validate=True, peel_limit=8)
    # Only the pinned original is left, for an ``N`` shorter than the peel.
    unpinned = [
        r for r in on.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion) and not r.pinned_sequential
    ]
    assert _nmaps(on) >= 1 and not unpinned, "peeling + modulo fold must parallelize the wrap-around write"
    assert _modular_map_accesses(on) == 0, "with the knob every mapped access is affine"

    B = np.arange(8, dtype=np.float64) + 0.5
    ref = np.zeros(8)
    for i in range(8):
        ref[(i + offset) % 8] = B[i] * 2.0
    for sdfg in (off, on):
        got = np.zeros(8)
        sdfg(A=got, B=B.copy(), N=8)
        assert np.allclose(got, ref), sdfg.name


@dace.program
def _mod_read_wrap_minus1(A: dace.float64[N], B: dace.float64[N]):
    for i in range(N):
        A[i] = (B[i] + B[(i - 1) % N]) * 0.5


@dace.program
def _mod_read_wrap_plus1(A: dace.float64[N], B: dace.float64[N]):
    for i in range(N):
        A[i] = (B[i] + B[(i + 1) % N]) * 0.5


@pytest.mark.parametrize("prog,offset", [(_mod_read_wrap_minus1, -1), (_mod_read_wrap_plus1, 1)])
# Reproducer: fix(parallelize): peel a wrapping READ modulo to its floor-correct affine form (22517cb677)
def test_loop_peeling_modulo_read_wraparound_knob_is_correct(prog, offset):
    """A wrap-around READ ``A[i] = (B[i] + B[(i + k) % N]) * 0.5`` (TSVC s291) already
    maps as-is -- the modulo is a pure read, no parallelization blocker -- but the
    surviving ``% N`` lowers to C's truncated ``%``, which reads the wrong element at
    the wrapping boundary (``(0 - 1) % N`` is ``-1`` in C, ``N - 1`` in Python): the
    no-knob result is WRONG. With ``peel_limit>0`` the wrapping boundary iteration is
    peeled off (front for a negative offset, back for a positive one) and the modulo
    folded to the plain affine index over both the remainder and the peeled iteration,
    so no C ``%`` survives and the result is floor-correct -- without changing the
    global modulo codegen. The correctness peel runs even though LoopToMap already
    maps the loop."""
    on = prog.to_sdfg(simplify=True)
    canonicalize(on, validate=True, peel_limit=8)
    assert _nmaps(on) >= 1 and _nloops(on) == 0, "peeling + modulo fold must keep the wrap-around read mapped"

    B = np.arange(8, dtype=np.float64) + 0.5
    ref = np.zeros(8)
    for i in range(8):
        ref[i] = (B[i] + B[(i + offset) % 8]) * 0.5  # Python floor-mod oracle
    got = np.zeros(8)
    on(A=got, B=B.copy(), N=8)
    assert np.allclose(got, ref)  # the OFF (no-knob) result is pre-existing-WRONG; only the peeled form is correct


K = dace.symbol("K")


@dace.program
def _mod_wrap_symK(A: dace.float64[N], B: dace.float64[N]):
    for i in range(N):
        A[(i + K) % N] = B[i] * 2.0


def _specialize_conditionals(sdfg):
    return [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]


# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_loop_peeling_modulo_symbolic_offset_specializes_if_par_else_seq():
    """A wrap-around write with a SYMBOLIC offset ``A[(i + K) % N]`` wraps at the
    boundary ``i = N - K`` -- a symbolic index no constant-count peel can reach. The
    ``peel_limit`` knob instead *specializes* the loop into ``if (K < N) { band split
    } else { original modular loop }``: the true branch index-set-splits at the band
    crossing into ``[0, N-K)`` (fold ``% N`` -> ``i + K``) and ``[N-K, N)`` (fold ->
    ``i + K - N``), two disjoint affine writes that both map; the far half's fold is
    sound only below the modulus, so the untouched modular loop -- correct for any
    nonnegative offset via C's floor-mod -- is the sequential fallback for ``K >= N``.
    No trap: a violated condition degrades to the sequential path, not an abort."""
    off = _mod_wrap_symK.to_sdfg(simplify=True)
    canonicalize(off, validate=True, peel_limit=0)
    assert _modular_map_accesses(off) >= 1, "without the knob the wrap maps only as a modular scatter"
    assert not _specialize_conditionals(off), "no specialization without the knob"

    on = _mod_wrap_symK.to_sdfg(simplify=True)
    canonicalize(on, validate=True, peel_limit=8)

    # Specialized into if (K < N): parallel band-split, else: the sequential loop.
    cbs = _specialize_conditionals(on)
    assert len(cbs) == 1, f"expected one if/else specialization, got {len(cbs)}"
    (cond, par_region), (else_cond, seq_region) = cbs[0].branches
    assert cond is not None and else_cond is None
    assert "K < N" in cond.as_string, f"true branch must be guarded by K < N: {cond.as_string!r}"
    assert any(isinstance(n, nodes.MapEntry) for n, _ in par_region.all_nodes_recursive()), (
        "the K < N branch must be the band split lifted to Maps"
    )
    assert _modular_map_accesses(on) == 0, "the band split maps affine accesses only"
    seq_loops = [
        r for r in seq_region.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion) and r.loop_variable
    ]
    assert seq_loops and all(l.pinned_sequential for l in seq_loops), (
        "the else branch must keep the original (pinned) sequential modular loop"
    )

    # Value-exact for every offset -- including K >= N, which takes the sequential
    # fallback and must still compute correctly (no abort).
    for kval in (0, 1, 3, 5, 8, 12):
        B = np.arange(8, dtype=np.float64) + 0.5
        ref = np.zeros(8)
        for i in range(8):
            ref[(i + kval) % 8] = B[i] * 2.0
        for sdfg in (off, on):
            got = np.zeros(8)
            sdfg(A=got, B=B.copy(), N=8, K=kval)
            assert np.allclose(got, ref), f"{sdfg.name} K={kval}"


@dace.program
def _interior_guard(A: dace.float64[N], B: dace.float64[N]):
    for i in range(N):
        # Guard first: the body's ``A[0]`` store at ``i = 0`` precedes it, so distribution cannot split the two
        if i == 4:
            A[0] = A[0] + 1.0
        A[i] = B[i] * 2.0


# Reproducer: feat(canonicalize): peeling-driven parallelization — back-peel fix, range-aware LiftTrivia... (eb99dcf5a5)
def test_index_set_split_interior_guard_knob_parallelizes():
    """An interior special-case iteration (``if i == 4: A[0] += 1``) writes a
    conflicting fixed location, so the loop is not parallel and -- being interior --
    no bounded boundary peel reaches it. With ``peel_limit>0`` the loop is index-set
    split into ``[0, 3] + {4} + [5, N-1]``; the guard is a contradiction in the two
    range segments (which map) and a tautology in the single middle iteration.
    Value-preserving."""
    off = _interior_guard.to_sdfg(simplify=True)
    canonicalize(off, validate=True, peel_limit=0)
    assert _nmaps(off) == 0 and _nloops(off) == 1, "interior-guard loop must stay sequential without the knob"

    on = _interior_guard.to_sdfg(simplify=True)
    canonicalize(on, validate=True, peel_limit=8)
    assert _nmaps(on) >= 1 and _nloops(on) == 0, "index-set split must parallelize the range segments"

    A = np.arange(1, 11, dtype=np.float64)
    B = np.arange(10, dtype=np.float64) + 0.5
    ref_A = A.copy()
    _interior_guard.to_sdfg(simplify=True)(A=ref_A, B=B.copy(), N=10)
    got = A.copy()
    on(A=got, B=B.copy(), N=10)
    assert np.allclose(got, ref_A)


@dace.program
def _interior_guard_surrounded(A: dace.float64[N], B: dace.float64[N]):
    for i in range(N):
        A[i] = B[i] * 2.0  # body before the guard
        if i == 3:
            # The special-iteration body: body1 stores ``A[N - 1]`` in a later iteration and body3 ``A[0]`` in an
            # earlier one, so distribution can split neither side away
            A[N - 1] = A[N - 1] + 5.0
            A[0] = A[0] + 5.0
        A[i] = A[i] + 1.0  # body after the guard


# Reproducer: feat(canonicalize): peeling-driven parallelization — back-peel fix, range-aware LiftTrivia... (eb99dcf5a5)
def test_index_set_split_body_around_guard_knob_parallelizes():
    """The ``body1; if i == x: body2; body3`` shape: unconditional work surrounds an
    interior special-case guard. The index-set split puts ``body1; body3`` in the two
    range segments (guard-free, mapping) and ``body1; body2; body3`` in the single
    middle iteration. Value-preserving."""
    off = _interior_guard_surrounded.to_sdfg(simplify=True)
    canonicalize(off, validate=True, peel_limit=0)
    assert _nmaps(off) == 0 and _nloops(off) == 1, "surrounded interior-guard loop must stay sequential off"

    on = _interior_guard_surrounded.to_sdfg(simplify=True)
    canonicalize(on, validate=True, peel_limit=8)
    assert _nmaps(on) >= 1 and _nloops(on) == 0, "index-set split must parallelize the surrounding work"

    A = np.arange(1, 11, dtype=np.float64)
    B = np.arange(10, dtype=np.float64) + 0.5
    ref_A = A.copy()
    _interior_guard_surrounded.to_sdfg(simplify=True)(A=ref_A, B=B.copy(), N=10)
    got = A.copy()
    on(A=got, B=B.copy(), N=10)
    assert np.allclose(got, ref_A)


@dace.program
def _front_range_guard(A: dace.float64[N], B: dace.float64[N]):
    for i in range(N):
        A[i] = B[i] * 2.0
        if i < 2:
            A[N - 1] = A[N - 1] + 1.0


# Reproducer: test(tsvc): full 151-kernel corpus + numpy oracle; canonicalize/l2map fixes (a2ce24f4af)
def test_loop_peeling_front_range_guard_knob_parallelizes():
    """A *range* guard firing only on the first iterations (``if i < 2``) -- LLVM's
    canonical 'peel to eliminate the comparison' case (distinct from the ``i == x``
    equality split). With ``peel_limit>0`` the front iterations are peeled and the
    now-dead ``i < 2`` guard pruned (a range contradiction over the remainder), so
    the disjoint-write body maps. Value-preserving."""
    off = _front_range_guard.to_sdfg(simplify=True)
    canonicalize(off, validate=True, peel_limit=0)
    assert _nmaps(off) == 0 and _nloops(off) == 1, "range-guard loop must stay sequential without the knob"

    on = _front_range_guard.to_sdfg(simplify=True)
    canonicalize(on, validate=True, peel_limit=8)
    assert _nmaps(on) >= 1, "peeling must map the remainder"
    assert not [b for b in on.all_control_flow_blocks() if isinstance(b, ConditionalBlock)], (
        "the i<2 guard must be pruned: it is a contradiction over the remainder"
    )
    # The guarded run stays ONE loop rather than an iteration per segment. ``ShortLoopUnroll`` runs
    # at the `reduce` stage, before `peel`, so nothing unrolls it afterwards -- whether to is a
    # separate decision, deliberately not made here.
    survivors = [r for r in on.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    assert len(survivors) == 1, f"expected only the guarded prefix loop, got {[r.label for r in survivors]}"
    # Its bound is clamped to the loop's own: a bare ``i < 2`` would run past an ``N < 2`` loop.
    stride = int(loop_analysis.get_loop_stride(survivors[0]))
    for extent, expected in ((1, 1), (2, 2), (8, 2)):
        at_extent = {"N": extent}
        last = dace.symbolic.evaluate(loop_analysis.get_loop_end(survivors[0]), at_extent)
        first = dace.symbolic.evaluate(loop_analysis.get_init_assignment(survivors[0]), at_extent)
        trip = (int(last) - int(first)) // stride + 1
        assert trip == expected, f"the prefix loop must cover exactly the guarded iterations i<2, got {trip}"

    A = np.arange(1, 9, dtype=np.float64)
    B = np.arange(8, dtype=np.float64) + 0.5
    ref_A = A.copy()
    _front_range_guard.to_sdfg(simplify=True)(A=ref_A, B=B.copy(), N=8)
    got = A.copy()
    on(A=got, B=B.copy(), N=8)
    assert np.allclose(got, ref_A)

    got, ref_A = A.copy(), A.copy()
    _front_range_guard.to_sdfg(simplify=True)(A=ref_A, B=B.copy(), N=1)
    on(A=got, B=B.copy(), N=1)
    assert np.array_equal(got, ref_A), "a loop shorter than the guard must gain no iteration"


if __name__ == "__main__":
    test_break_anti_dependence_parallelizes()
    test_loop_peeling_front_range_guard_knob_parallelizes()
    test_loop_peeling_front_conflict_knob_parallelizes()
    test_loop_peeling_back_conflict_knob_parallelizes()
    test_loop_peeling_multi_front_iter_knob_parallelizes()
    test_loop_peeling_multi_front_else_iter_knob_parallelizes()
    test_loop_peeling_multi_back_iter_knob_parallelizes()
    test_loop_peeling_fixed_read_first_iter_knob_parallelizes()
    for _p, _o in [(_mod_wrap_plus1, 1), (_mod_wrap_minus1, -1), (_mod_wrap_plus3, 3)]:
        test_loop_peeling_modulo_wraparound_knob_parallelizes(_p, _o)
    for _p, _o in [(_mod_read_wrap_minus1, -1), (_mod_read_wrap_plus1, 1)]:
        test_loop_peeling_modulo_read_wraparound_knob_is_correct(_p, _o)
    test_index_set_split_interior_guard_knob_parallelizes()
    test_index_set_split_body_around_guard_knob_parallelizes()
