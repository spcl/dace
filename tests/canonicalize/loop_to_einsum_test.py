# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for the scalar contraction lift (``LiftContractions``' scalar row).

The pass lifts a contraction loop nest (matvec / transposed matvec / matmul) to a
single ``Einsum`` library node, and a pure matrix-transpose nest to a
``Transpose`` node, by probing a disposable copy of the loop and mapping the
lifted node's spec back onto the original arrays. A non-contraction loop is left
untouched (opt-in, safe).

BIT-EXACTNESS: the transpose (a pure copy) and the non-contraction no-op are
bit-exact vs numpy. A contraction lift necessarily REORDERS its floating-point
reduction (that is what parallelising / BLAS-lowering a sum is), so it agrees
with numpy only to a tight tolerance (~1 ULP), matching the repo's existing
``lift_einsum_matmul_test`` convention.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")

import numpy as np
import pytest

import dace
from dace.libraries.blas.nodes.einsum import Einsum
from dace.libraries.linalg.nodes.transpose import Transpose
from dace.sdfg.state import LoopRegion
from dace.transformation.dataflow.map_for_loop import MapToForLoop
from dace.transformation.dataflow.wcr_conversion import WCRToAugAssign
from dace.transformation.passes.canonicalize.idiom_recognition.lift_contractions import LiftContractions
from dace.transformation.passes.canonicalize.symmetrize import LiftSymmetrize
from dace.transformation.passes.pattern_matching import PatternMatchAndApplyRepeated

N = dace.symbol("N")
M = dace.symbol("M")


@dace.program
def matvec(A: dace.float64[N, N], x: dace.float64[N], y: dace.float64[N]):
    for i in range(N):
        for j in range(N):
            y[i] += A[i, j] * x[j]


@dace.program
def transposed_matvec(A: dace.float64[N, N], x: dace.float64[N], y: dace.float64[N]):
    for i in range(N):
        for j in range(N):
            y[j] += A[i, j] * x[i]


@dace.program
def matmul(A: dace.float64[N, N], B: dace.float64[N, N], C: dace.float64[N, N]):
    for i in range(N):
        for j in range(N):
            for k in range(N):
                C[i, j] += A[i, k] * B[k, j]


@dace.program
def matrix_transpose(A: dace.float64[N, N], B: dace.float64[N, N]):
    for i in range(N):
        for j in range(N):
            B[i, j] = A[j, i]


@dace.program
def elementwise(x: dace.float64[N], y: dace.float64[N]):
    for i in range(N):
        y[i] = x[i] + 1.0


@dace.program
def reset_then_transposed_matvec(A: dace.float64[N, N], t: dace.float64[N], y: dace.float64[N]):
    """atax's compute_y shape at source level: reset y, then accumulate the
    transposed matvec (reduction over the OUTER i axis) onto the zeroed y."""
    for k in range(N):
        y[k] = 0.0
    for i in range(N):
        for j in range(N):
            y[j] += A[i, j] * t[i]


@dace.program
def outer_axis_accumulate(A: dace.float64[N, N], t: dace.float64[N], y: dace.float64[N]):
    """The harder no-prior-writer variant of atax's compute_y: ``y[j] += A[i,j]*t[i]``
    accumulates over the OUTER i axis as a ``@dace.map`` WCR, and y has NO in-SDFG
    reset/writer (the caller provides the prior value)."""
    for i in range(N):

        @dace.map
        def acc(j: _[0:N]):
            a << A[i, j]
            tt << t[i]
            o >> y(1, lambda p, q: p + q)[j]
            o = a * tt


@dace.program
def alpha_matmul(A: dace.float64[N, N], B: dace.float64[N, N], C: dace.float64[N, N]):
    """Matmul with a compile-time coefficient: must lift with ``alpha == 2.5``."""
    for i in range(N):
        for j in range(N):
            for k in range(N):
                C[i, j] += 2.5 * A[i, k] * B[k, j]


@dace.program
def tensor_contraction(A: dace.float64[N, N, N], B: dace.float64[N, N], C: dace.float64[N, N, N]):
    """A 4-D nest contracting one axis: ``ijl,lk->ijk``."""
    for i in range(N):
        for j in range(N):
            for k in range(N):
                for l in range(N):
                    C[i, j, k] += A[i, j, l] * B[l, k]


@dace.program
def map_matmul(A: dace.float64[N, N], B: dace.float64[N, N], C: dace.float64[N, N]):
    """MAP-form contraction: the iteration space is one MapEntry with three params and
    the accumulation is a WCR sum, not a read/add/write."""
    for i, j, k in dace.map[0:N, 0:N, 0:N]:
        with dace.tasklet:
            a << A[i, k]
            b << B[k, j]
            c >> C(1, lambda x, y: x + y)[i, j]
            c = a * b


@dace.program
def mixed_loop_map_matmul(A: dace.float64[N, N], B: dace.float64[N, N], C: dace.float64[N, N]):
    """MIXED nest: an outer ``LoopRegion`` wrapping a 2-param map scope."""
    for i in range(N):
        for j, k in dace.map[0:N, 0:N]:
            with dace.tasklet:
                a << A[i, k]
                b << B[k, j]
                c >> C(1, lambda x, y: x + y)[i, j]
                c = a * b


@dace.program
def triangular_matvec(A: dace.float64[N, N], x: dace.float64[N], y: dace.float64[N]):
    """A parameter-dependent (triangular) inner bound. Lifting it to a dense einsum would
    contract over the FULL rectangle, so it must be refused -- this is also what keeps the
    generic matcher off the triangular shapes ``LiftContractions``' rank-k row owns."""
    for i in range(N):
        for j in range(i):
            y[i] += A[i, j] * x[j]


@dace.program
def self_referential_matmul(C: dace.float64[N, N], B: dace.float64[N, N]):
    """The output feeds its own contraction -- a genuine loop-carried dependence, not a
    matmul. Must be refused."""
    for i in range(N):
        for j in range(N):
            for k in range(N):
                C[i, j] += C[i, k] * B[k, j]


@dace.program
def subtracting_matmul(A: dace.float64[N, N], B: dace.float64[N, N], C: dace.float64[N, N]):
    """``C -= A @ B``: a ``Sum`` of the negated product, so a contraction with ``alpha = -1``."""
    for i in range(N):
        for j in range(N):
            for k in range(N):
                C[i, j] -= A[i, k] * B[k, j]


def _n_einsum(sdfg):
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Einsum))


def _n_transpose(sdfg):
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Transpose))


def _n_loops(sdfg):
    return sum(
        1 for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion) and r.loop_variable
    )


def test_matvec_lifts():
    """``y[i] += A[i,j]*x[j]`` lifts to one Einsum (``ij,j->i`` = A@x); the loop
    nest is gone and the result matches numpy."""
    sdfg = matvec.to_sdfg(simplify=True)
    LiftContractions().apply_pass(sdfg, {})
    assert _n_einsum(sdfg) == 1, "the matvec nest must lift to exactly one Einsum node"
    assert _n_loops(sdfg) == 0, "no sequential loop should remain"
    sdfg.validate()

    n = 12
    rng = np.random.default_rng(0)
    A, x, y = rng.random((n, n)), rng.random(n), np.zeros(n)
    sdfg(A=A, x=x, y=y, N=n)
    assert np.allclose(y, A @ x, rtol=1e-9, atol=1e-12)


def test_transposed_matvec_lifts():
    """``y[j] += A[i,j]*x[i]`` lifts to one Einsum (``ij,i->j`` = A^T@x)."""
    sdfg = transposed_matvec.to_sdfg(simplify=True)
    LiftContractions().apply_pass(sdfg, {})
    assert _n_einsum(sdfg) == 1, "the transposed-matvec nest must lift to exactly one Einsum node"
    assert _n_loops(sdfg) == 0, "no sequential loop should remain"
    sdfg.validate()

    n = 12
    rng = np.random.default_rng(1)
    A, x, y = rng.random((n, n)), rng.random(n), np.zeros(n)
    sdfg(A=A, x=x, y=y, N=n)
    assert np.allclose(y, A.T @ x, rtol=1e-9, atol=1e-12)


def test_matmul_lifts():
    """``C[i,j] += A[i,k]*B[k,j]`` lifts to one Einsum (``ij,jk->ik`` = A@B)."""
    sdfg = matmul.to_sdfg(simplify=True)
    LiftContractions().apply_pass(sdfg, {})
    assert _n_einsum(sdfg) == 1, "the matmul nest must lift to exactly one Einsum node"
    assert _n_loops(sdfg) == 0, "no sequential loop should remain"
    sdfg.validate()

    n = 10
    rng = np.random.default_rng(2)
    A, B, C = rng.random((n, n)), rng.random((n, n)), np.zeros((n, n))
    sdfg(A=A, B=B, C=C, N=n)
    assert np.allclose(C, A @ B, rtol=1e-9, atol=1e-12)


def test_transpose_lifts():
    """``B[i,j] = A[j,i]`` lifts to one Transpose node; result is bit-exact vs A.T
    (a pure copy reorders nothing)."""
    sdfg = matrix_transpose.to_sdfg(simplify=True)
    LiftContractions().apply_pass(sdfg, {})
    assert _n_transpose(sdfg) == 1, "the transpose nest must lift to exactly one Transpose node"
    assert _n_einsum(sdfg) == 0, "a transpose is not a contraction -- no Einsum"
    assert _n_loops(sdfg) == 0, "no sequential loop should remain"
    sdfg.validate()

    n = 11
    rng = np.random.default_rng(3)
    A, B = rng.random((n, n)), np.zeros((n, n))
    sdfg(A=A, B=B, N=n)
    assert np.array_equal(B, A.T)


def test_non_contraction_noop():
    """A plain elementwise ``y[i] = x[i] + 1`` loop is NOT a contraction: no Einsum
    / Transpose is emitted, the loop is left intact, and it still runs correctly."""
    sdfg = elementwise.to_sdfg(simplify=True)
    loops_before = _n_loops(sdfg)
    LiftContractions().apply_pass(sdfg, {})
    assert _n_einsum(sdfg) == 0, "an elementwise loop must not lift to an Einsum"
    assert _n_transpose(sdfg) == 0, "an elementwise loop must not lift to a Transpose"
    assert _n_loops(sdfg) == loops_before, "the non-contraction loop must be left unchanged"
    sdfg.validate()

    n = 12
    rng = np.random.default_rng(4)
    x, y = rng.random(n), np.zeros(n)
    sdfg(x=x, y=y, N=n)
    assert np.array_equal(y, x + 1.0)


def test_reset_then_transposed_matvec_lifts():
    """atax's compute_y shape: y is reset by a separate loop (prior in-SDFG writer),
    then ``y[j] += A[i,j]*t[i]`` accumulates over the OUTER i axis. The matvec must
    lift to one Einsum giving A^T@t. The reset loop stores zeros over all of y just
    before it, so the sum folds them (beta=0) and the reset is dead."""
    sdfg = reset_then_transposed_matvec.to_sdfg(simplify=True)
    LiftContractions().apply_pass(sdfg, {})
    einsums = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Einsum)]
    assert len(einsums) == 1, "the transposed matvec must lift to exactly one Einsum node"
    assert einsums[0].einsum_str == "ij,i->j"
    assert float(einsums[0].beta) == 0.0, "the sum folds the reset zeros (beta=0)"
    sdfg.validate()

    n = 13
    rng = np.random.default_rng(5)
    A, t = rng.random((n, n)), rng.random(n)
    y = rng.random(n)  # garbage on entry -- the reset loop must zero it before the fold
    sdfg(A=A, t=t, y=y, N=n)
    assert np.allclose(y, A.T @ t, rtol=1e-9, atol=1e-12)


def test_atax_style_outer_axis_accumulate_lifts():
    """The harder no-prior-writer case (the coordinator's flagged shape). Canonicalize
    DE-WCRs the ``@dace.map`` accumulation (``WCRToAugAssign``) and lowers maps to loops
    (``MapToForLoop``) before ``loop_to_x``, leaving the multiply feeding the add via a
    DIRECT tasklet->tasklet edge inside a ``for i: for j`` nest -- the shape that a naive
    fuse-after-WCR probe fails to lift. It must still lift to one Einsum (``ij,i->j``)
    that FOLDS onto y's caller-provided prior (beta=1) even though y has NO in-SDFG
    writer -- that is the correct ``+=`` semantics (beta=0 would drop a nonzero caller y)."""
    sdfg = outer_axis_accumulate.to_sdfg(simplify=True)
    # Reproduce the reduce-stage de-WCR (-> direct tasklet->tasklet edge) and the
    # map->loop lowering that precede the lift stage the scalar row runs in.
    PatternMatchAndApplyRepeated([WCRToAugAssign()]).apply_pass(sdfg, {})
    sdfg.apply_transformations_repeated(MapToForLoop, validate=False, validate_all=False)
    LiftContractions().apply_pass(sdfg, {})
    einsums = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Einsum)]
    assert len(einsums) == 1, "the outer-axis transposed matvec must lift to exactly one Einsum node"
    assert einsums[0].einsum_str == "ij,i->j"
    assert float(einsums[0].beta) == 1.0, "no in-SDFG writer -> fold onto the caller-provided prior (beta=1)"
    sdfg.validate()

    n = 11
    rng = np.random.default_rng(6)
    A, t = rng.random((n, n)), rng.random(n)
    y = rng.random(n)  # NONZERO caller prior, no in-SDFG writer: beta=1 must fold onto it
    y_prior = y.copy()
    sdfg(A=A, t=t, y=y, N=n)
    assert np.allclose(y, y_prior + A.T @ t, rtol=1e-9, atol=1e-12)


def test_alpha_scaled_matmul_lifts():
    """``C[i,j] += 2.5*A[i,k]*B[k,j]``: the numeric coefficient becomes the Einsum's
    ``alpha``, collected across the SPLIT product tasklets the frontend emits
    (``__tmp0 = 2.5*A``; ``__tmp1 = __tmp0*B``) rather than one fused tasklet."""
    sdfg = alpha_matmul.to_sdfg(simplify=True)
    LiftContractions().apply_pass(sdfg, {})
    einsums = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Einsum)]
    assert len(einsums) == 1, "the alpha-scaled matmul must lift to exactly one Einsum node"
    assert einsums[0].einsum_str == "ij,jk->ik"
    assert float(einsums[0].alpha) == 2.5, "the 2.5 coefficient must land on the Einsum alpha"
    assert _n_loops(sdfg) == 0
    sdfg.validate()

    n = 10
    rng = np.random.default_rng(7)
    A, B, C = rng.random((n, n)), rng.random((n, n)), np.zeros((n, n))
    sdfg(A=A, B=B, C=C, N=n)
    assert np.allclose(C, 2.5 * (A @ B), rtol=1e-9, atol=1e-12)


def test_4d_tensor_contraction_lifts():
    """A 4-D nest whose contracted axis is the INNERMOST of four: ``ijl,lk->ijk``."""
    sdfg = tensor_contraction.to_sdfg(simplify=True)
    LiftContractions().apply_pass(sdfg, {})
    einsums = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Einsum)]
    assert len(einsums) == 1, "the 4-D contraction must lift to exactly one Einsum node"
    assert einsums[0].einsum_str == "ijk,kl->ijl"
    assert _n_loops(sdfg) == 0
    sdfg.validate()

    n = 7
    rng = np.random.default_rng(8)
    A, B, C = rng.random((n, n, n)), rng.random((n, n)), np.zeros((n, n, n))
    sdfg(A=A, B=B, C=C, N=n)
    assert np.allclose(C, np.einsum("ijl,lk->ijk", A, B), rtol=1e-9, atol=1e-12)


def test_map_form_contraction_lifts():
    """A contraction written as ONE map with three params and a WCR-sum accumulation --
    no LoopRegion anywhere. The nest is still recognised and the map scope is replaced
    in place."""
    sdfg = map_matmul.to_sdfg(simplify=True)
    LiftContractions().apply_pass(sdfg, {})
    einsums = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Einsum)]
    assert len(einsums) == 1, "the map-form contraction must lift to exactly one Einsum node"
    assert einsums[0].einsum_str == "ij,jk->ik"
    assert not [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.sdfg.nodes.MapEntry)], (
        "the contraction map scope must be gone"
    )
    sdfg.validate()

    n = 9
    rng = np.random.default_rng(9)
    A, B, C = rng.random((n, n)), rng.random((n, n)), np.zeros((n, n))
    sdfg(A=A, B=B, C=C, N=n)
    assert np.allclose(C, A @ B, rtol=1e-9, atol=1e-12)


def test_mixed_loop_and_map_contraction_lifts():
    """A loop wrapping a map: the axes come from BOTH constructs and form one nest."""
    sdfg = mixed_loop_map_matmul.to_sdfg(simplify=True)
    LiftContractions().apply_pass(sdfg, {})
    einsums = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Einsum)]
    assert len(einsums) == 1, "the mixed loop+map nest must lift to exactly one Einsum node"
    assert einsums[0].einsum_str == "ij,jk->ik"
    assert _n_loops(sdfg) == 0
    sdfg.validate()

    n = 8
    rng = np.random.default_rng(10)
    A, B, C = rng.random((n, n)), rng.random((n, n)), np.zeros((n, n))
    sdfg(A=A, B=B, C=C, N=n)
    assert np.allclose(C, A @ B, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    "program,reason",
    [
        (triangular_matvec, "a parameter-dependent (triangular) bound is not a dense contraction"),
        (self_referential_matmul, "the output feeding its own contraction is a loop-carried dependence"),
    ],
)
def test_refused_shapes(program, reason):
    """Shapes that look like a contraction but must NOT be lifted. The triangular case
    doubles as the guard that keeps this generic lift off the shapes the dedicated
    ``LiftContractions``' rank-k row claims earlier in the pipeline."""
    sdfg = program.to_sdfg(simplify=True)
    loops_before = _n_loops(sdfg)
    LiftContractions().apply_pass(sdfg, {})
    assert _n_einsum(sdfg) == 0, reason
    assert _n_transpose(sdfg) == 0, reason
    assert _n_loops(sdfg) == loops_before, "the refused nest must be left untouched"
    sdfg.validate()


def test_a_subtracting_contraction_is_lifted_with_a_negative_alpha():
    sdfg = subtracting_matmul.to_sdfg(simplify=True)
    LiftContractions().apply_pass(sdfg, {})
    assert _n_einsum(sdfg) == 1
    rng = np.random.default_rng(0)
    A, B, C = (rng.random((7, 7)) for name in "ABC")
    expected = C - A @ B
    sdfg(A=A, B=B, C=C, N=7)
    assert np.allclose(C, expected)


# Reproducer: Fix ordering-edge, WCR and View handling across the simplify and canonicalize passes (4d46aa8edf)
def test_ordering_memlet_is_not_a_prior_writer():
    """An empty memlet on the accumulator must not turn ``beta`` into 1 -- that folds the
    contraction onto uninitialized transient memory."""
    n, k, m = 8, 6, 5

    @dace.program
    def k2(A: dace.float64[n, k], B: dace.float64[k, m], C: dace.float64[n, m]):
        Eacc = dace.define_local([n, m], dace.float64)
        for i in range(n):
            for j in range(m):
                for kk in range(k):
                    Eacc[i, j] += A[i, kk] * B[kk, j]
        C[:] = Eacc

    sdfg = k2.to_sdfg(simplify=True)
    # An ordering-only AccessNode for the accumulator: legal SDFG, transfers nothing.
    last = list(sdfg.states())[-1]
    last.add_edge(next(iter(last.data_nodes())), None, last.add_access("Eacc"), None, dace.Memlet())

    assert LiftContractions().apply_pass(sdfg, {}) == 1
    betas = [nd.beta for nd, _ in sdfg.all_nodes_recursive() if isinstance(nd, Einsum)]
    assert betas == [0.0], f"ordering memlet was read as a prior writer: beta={betas}"
    sdfg.validate()

    rng = np.random.default_rng(7)
    a = rng.random((n, k))
    b = rng.random((k, m))
    ref = a @ b
    csdfg = sdfg.compile()
    for _ in range(3):  # the transient keeps its previous contents, so beta=1 would compound
        c = np.zeros((n, m))
        csdfg(A=a, B=b, C=c)
        assert np.allclose(c, ref), f"max diff {np.abs(c - ref).max()}"


# Reproducer: Fix ordering-edge, WCR and View handling across the simplify and canonicalize passes (4d46aa8edf)
def test_map_form_lift_refuses_a_boundary_ordering_memlet():
    """Replacing a map scope deletes it whole, so an empty memlet crossing its boundary would
    lose a happens-before constraint. Refuse instead of dropping it."""
    n = 9
    sdfg = map_matmul.to_sdfg(simplify=True)
    state = next(s for s in sdfg.states() if any(isinstance(nd, dace.sdfg.nodes.MapEntry) for nd in s.nodes()))
    me = next(nd for nd in state.nodes() if isinstance(nd, dace.sdfg.nodes.MapEntry))
    anchor = state.add_access("C")
    state.add_edge(anchor, None, me, None, dace.Memlet())
    sdfg.validate()

    assert LiftContractions().apply_pass(sdfg, {}) is None, "the lift must decline"
    assert _n_einsum(sdfg) == 0
    assert state.edges_between(anchor, me), "the ordering memlet must survive the refusal"
    sdfg.validate()

    rng = np.random.default_rng(21)
    A, B, C = rng.random((n, n)), rng.random((n, n)), np.zeros((n, n))
    sdfg(A=A, B=B, C=C, N=n)
    assert np.allclose(C, A @ B, rtol=1e-9, atol=1e-12)


@dace.program
def symmetrize4(X: dace.float64[4, 4]):
    for i in range(3):
        for j in range(i + 1, 4):
            X[j, i] = X[i, j]


@dace.program
def transpose4(A: dace.float64[4, 4], B: dace.float64[4, 4]):
    for i in range(4):
        for j in range(4):
            B[i, j] = A[j, i]


@pytest.mark.parametrize("prog, lift", [(symmetrize4, LiftSymmetrize), (transpose4, LiftContractions)])
def test_a_nest_in_a_nested_sdfg_is_lifted_over_the_nested_sdfgs_own_arrays(prog, lift):
    """The lift reads the nested SDFG's descriptors, not same-named ones of its parent. The connectors bind
    differently named outer containers (No-View lets only the name differ), so a parent lookup finds nothing."""
    inner = prog.to_sdfg(simplify=True)
    outer = dace.SDFG("outer_a_nest_in_a_nested_sdfg_is_lifted_over_the_nested_sdfgs_own_arrays")
    state = outer.add_state()
    names = [n for n, d in inner.arrays.items() if not d.transient]
    call = state.add_nested_sdfg(inner, dict.fromkeys(names), dict.fromkeys(names), symbol_mapping={})
    for n in names:
        outer.add_array(f"{n}_outer", inner.arrays[n].shape, inner.arrays[n].dtype)
        state.add_edge(state.add_read(f"{n}_outer"), None, call, n, dace.Memlet(f"{n}_outer[0:4, 0:4]"))
        state.add_edge(call, n, state.add_write(f"{n}_outer"), None, dace.Memlet(f"{n}_outer[0:4, 0:4]"))
    arrays = {n: np.arange(16.0).reshape(4, 4) * (k + 1) for k, n in enumerate(names)}
    expected = {n: a.copy() for n, a in arrays.items()}
    prog.f(**expected)

    lift().apply_pass(outer, {})

    assert [
        str(e.data.subset)
        for n, st in outer.all_nodes_recursive()
        if isinstance(n, dace.nodes.LibraryNode)
        for e in st.all_edges(n)
    ] == ["0:4, 0:4", "0:4, 0:4"]
    outer(**{f"{n}_outer": a for n, a in arrays.items()})
    assert all(np.array_equal(arrays[n], expected[n]) for n in names)


@dace.program
def leading_block_transpose(A: dace.float64[M, M], B: dace.float64[M, M]):
    for i in range(N):
        for j in range(N):
            B[i, j] = A[j, i]


def test_a_transpose_of_the_leading_block_is_not_lifted_to_a_whole_matrix_transpose():
    sdfg = leading_block_transpose.to_sdfg(simplify=True)
    A, B = np.arange(25.0).reshape(5, 5).copy(), -np.ones((5, 5))
    expected = B.copy()
    expected[:3, :3] = A[:3, :3].T

    LiftContractions().apply_pass(sdfg, {})

    assert _n_transpose(sdfg) == 0
    sdfg(A=A, B=B, N=3, M=5)
    assert np.array_equal(B, expected)


def test_a_contraction_over_part_of_its_output_keeps_the_rest():
    """A sub-rectangle of ``C`` keeps ``C``'s row pitch: the GEMM must not write it packed."""

    @dace.program
    def partial_matmul(C: dace.float64[N, M], A: dace.float64[N, N], B: dace.float64[N, M]):
        for i in range(N - 1):
            for j in range(M - 1):
                for k in range(N - 1):
                    C[i, j] += A[i, k] * B[k, j]

    rng = np.random.default_rng(0)
    A, B, C = rng.random((5, 5)), rng.random((5, 4)), rng.random((5, 4))
    expected = C.copy()
    expected[:4, :3] += A[:4, :4] @ B[:4, :3]

    sdfg = partial_matmul.to_sdfg(simplify=True)
    LiftContractions().apply_pass(sdfg, {})

    assert _n_einsum(sdfg) == 1
    sdfg(C=C, A=A, B=B, N=5, M=4)
    assert np.allclose(C, expected)


def test_a_coefficient_read_from_the_output_is_no_contraction():
    """``C[0, 0]`` changes under the sweep, so it cannot be read once as the einsum's alpha."""

    @dace.program
    def self_scaled(C: dace.float64[3, 3], A: dace.float64[3, 3], B: dace.float64[3, 3]):
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    C[i, j] += C[0, 0] * A[i, k] * B[k, j]

    sdfg = self_scaled.to_sdfg(simplify=True)
    LiftContractions().apply_pass(sdfg, {})
    assert _n_einsum(sdfg) == 0


def test_a_copy_above_the_innermost_map_keeps_the_nest():
    """``tmp = B[i, :]`` beside ``for j: y[i] += C[i, j] * tmp[j]`` must not vanish with the lift."""
    sdfg = dace.SDFG("einsum_outer_copy")
    for name, shape in (("B", [3, 3]), ("C", [3, 3]), ("y", [3])):
        sdfg.add_array(name, shape, dace.float64)
    sdfg.add_transient("tmp", [3], dace.float64)
    loop = LoopRegion("outer", "i < 3", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    tmp = body.add_access("tmp")
    body.add_edge(body.add_read("B"), None, tmp, None, dace.Memlet("B[i, 0:3] -> [0:3]"))
    body.add_mapped_tasklet(
        "contract",
        {"j": "0:3"},
        {"a": dace.Memlet("C[i, j]"), "b": dace.Memlet("tmp[j]")},
        "o = a * b",
        {"o": dace.Memlet("y[i]", wcr="lambda x, y: x + y")},
        external_edges=True,
        input_nodes={"tmp": tmp},
    )
    assert not LiftContractions().apply_pass(sdfg, {})


@dace.program
def matvec_in_a_time_loop(A: dace.float64[N, N], x: dace.float64[N], y: dace.float64[N]):
    for _ in range(M):
        x[0] = x[0] + 1
        for i in range(N):
            for j in range(N):
                y[i] += A[i, j] * x[j]


def test_a_contraction_under_an_enclosing_loop_lifts_and_keeps_accumulating():
    n, m = 3, 2
    A, x = np.arange(9.0).reshape(3, 3).copy(), np.arange(3.0)
    y, x_ref = np.ones(3), x.copy()
    want = y.copy()
    for _ in range(m):
        x_ref[0] += 1
        want += A @ x_ref
    sdfg = matvec_in_a_time_loop.to_sdfg(simplify=True)
    assert LiftContractions().apply_pass(sdfg, {}) == 1
    sdfg(A=A, x=x, y=y, N=n, M=m)
    assert np.allclose(y, want)


@dace.program
def conjugate_left_overlap(A: dace.complex128[N, M], B: dace.complex128[N, M], C: dace.complex128[N, N]):
    for i in range(N):
        for j in range(N):
            for l in range(M):
                C[i, j] += np.conj(A[i, l]) * B[j, l]


@dace.program
def conjugate_right_overlap(A: dace.complex128[N, M], B: dace.complex128[N, M], C: dace.complex128[N, N]):
    for i in range(N):
        for j in range(N):
            for l in range(M):
                C[i, j] += A[i, l] * np.conj(B[j, l])


@dace.program
def conjugate_transpose(A: dace.complex128[N, N], B: dace.complex128[N, N]):
    for i in range(N):
        for j in range(N):
            B[i, j] = np.conj(A[j, i])


def complex_operands(n: int, m: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    a = rng.standard_normal((n, m)) + 1j * rng.standard_normal((n, m))
    b = rng.standard_normal((n, m)) + 1j * rng.standard_normal((n, m))
    return a, b


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_contraction_of_a_conjugated_operand_lifts_to_one_einsum(side: str):
    """QE cegterg's overlap ``hc = psi^H hpsi``, spelled ``conj(A[i, l]) * B[j, l]``: one ``Einsum`` over a conjugated
    copy of the operand, not a loop nest around a complex multiply."""
    prog = conjugate_left_overlap if side == "left" else conjugate_right_overlap
    sdfg = prog.to_sdfg(simplify=True)
    assert LiftContractions().apply_pass(sdfg, {}) == 1
    assert sum(isinstance(n, Einsum) for n, owner in sdfg.all_nodes_recursive()) == 1
    assert not any(isinstance(r, LoopRegion) for r in sdfg.all_control_flow_regions(recursive=True))
    n, m = 5, 9
    a, b = complex_operands(n, m)
    c = np.ones((n, n), dtype=np.complex128)
    sdfg(A=a, B=b, C=c, N=n, M=m)
    want = 1 + (np.conj(a) @ b.T if side == "left" else a @ np.conj(b).T)
    assert np.allclose(c, want, rtol=1e-13, atol=1e-13)


def test_a_conjugate_transpose_is_no_transpose():
    """``B[i, j] = conj(A[j, i])`` is not a ``Transpose``: lifting it as one would drop the conjugate."""
    sdfg = conjugate_transpose.to_sdfg(simplify=True)
    LiftContractions().apply_pass(sdfg, {})
    assert not any(isinstance(n, Transpose) for n, owner in sdfg.all_nodes_recursive())
    a, other = complex_operands(4, 4)
    b = np.zeros((4, 4), dtype=np.complex128)
    sdfg(A=a, B=b, N=4)
    assert np.array_equal(b, np.conj(a).T)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
