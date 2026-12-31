# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Canonicalize on manually-unrolled (lane-chain) loops -- TSVC ``s353`` shape.

A loop with step ``S != 1`` whose body is ``S`` manually-unrolled lanes (the
lane-``k`` statement is lane 0 with every index shifted by ``+k``) should be
re-rolled (un-tiled) to a step-1 loop so ``LoopToMap`` can parallelize it. Two
forms are covered:

* **dense** -- ``a[i+k] += alpha * b[i+k]``
* **indirect** (TSVC ``s353``) -- ``a[i+k] += alpha * b[ip[i+k]]`` (gather)

Canonicalize is value-correct on both, and the re-roll now reaches a parallel
Map: the step-``S`` loop is normalized to step 1, the ``S`` lanes are merged onto
lane 0, and ``LoopToMap`` lifts the result. The structural tests below assert
that end state directly.
"""

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.canonicalize.reroll_unrolled_loops import RerollUnrolledLoops
from dace.transformation.passes.parallelization_prep import ShortLoopUnroll

N = dace.symbol("N")


def _nmaps(sdfg):
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))


@dace.program
def unrolled_dense(a: dace.float64[N], b: dace.float64[N], alpha: dace.float64):
    for i in range(0, N - 3, 4):
        a[i] = a[i] + alpha * b[i]
        a[i + 1] = a[i + 1] + alpha * b[i + 1]
        a[i + 2] = a[i + 2] + alpha * b[i + 2]
        a[i + 3] = a[i + 3] + alpha * b[i + 3]


@dace.program
def unrolled_indirect(a: dace.float64[N], b: dace.float64[N], ip: dace.int32[N], alpha: dace.float64):
    for i in range(0, N - 3, 4):
        a[i] = a[i] + alpha * b[ip[i]]
        a[i + 1] = a[i + 1] + alpha * b[ip[i + 1]]
        a[i + 2] = a[i + 2] + alpha * b[ip[i + 2]]
        a[i + 3] = a[i + 3] + alpha * b[ip[i + 3]]


def test_unrolled_dense_value_preserving():
    n = 16
    rng = np.random.default_rng(0)
    a0, b = rng.standard_normal(n), rng.standard_normal(n)
    alpha = np.float64(2.5)
    sdfg = unrolled_dense.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    got = a0.copy()
    sdfg(a=got, b=b, alpha=alpha, N=n)
    assert np.allclose(got, a0 + alpha * b)


def test_unrolled_indirect_value_preserving():
    n = 16
    rng = np.random.default_rng(1)
    a0, b = rng.standard_normal(n), rng.standard_normal(n)
    ip = rng.permutation(n).astype(np.int32)
    alpha = np.float64(1.3)
    sdfg = unrolled_indirect.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    got = a0.copy()
    sdfg(a=got, b=b, ip=ip, alpha=alpha, N=n)
    assert np.allclose(got, a0 + alpha * b[ip])


def test_unrolled_dense_becomes_map():
    n = 16
    sdfg = unrolled_dense.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert _nmaps(sdfg) >= 1, "expected the re-rolled loop to parallelize into a map"


def test_unrolled_indirect_becomes_map():
    n = 16
    sdfg = unrolled_indirect.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert _nmaps(sdfg) >= 1, "expected the re-rolled gather loop to parallelize into a map"


M = dace.symbol("M")


@dace.program
def unrolled_unit_step2(a: dace.float64[M], b: dace.float64[M]):
    """Step 2, lanes at offsets {0, 1} (spacing 1) -- re-rolls to step 1."""
    for i in range(0, M, 2):
        a[i] = b[i] * 2.0
        a[i + 1] = b[i + 1] * 2.0


@dace.program
def unrolled_strided(a: dace.float64[M], b: dace.float64[M]):
    """Step 2, lanes at offsets {0, 2} (spacing 2, overlapping pure writes) --
    re-rolls to step 2 (the offset spacing), not step 1."""
    for i in range(0, M - 2, 2):
        a[i] = b[i] * 3.0
        a[i + 2] = b[i + 2] * 3.0


def test_unrolled_unit_step2_value_and_map():
    n = 12
    rng = np.random.default_rng(5)
    b = rng.standard_normal(n)
    a0 = rng.standard_normal(n)
    sdfg = unrolled_unit_step2.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    got = a0.copy()
    sdfg(a=got, b=b, M=n)
    exp = a0.copy()
    for i in range(0, n, 2):
        exp[i] = b[i] * 2.0
        exp[i + 1] = b[i + 1] * 2.0
    assert np.allclose(got, exp)
    assert _nmaps(sdfg) >= 1, "step-2 / offset-spacing-1 unroll should re-roll to a step-1 map"


def test_unrolled_strided_value_and_map():
    n = 12
    rng = np.random.default_rng(6)
    b = rng.standard_normal(n)
    a0 = rng.standard_normal(n)
    sdfg = unrolled_strided.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    got = a0.copy()
    sdfg(a=got, b=b, M=n)
    exp = a0.copy()
    for i in range(0, n - 2, 2):
        exp[i] = b[i] * 3.0
        exp[i + 2] = b[i + 2] * 3.0
    assert np.allclose(got, exp)
    assert _nmaps(sdfg) >= 1, "step-2 / offset-spacing-2 unroll should re-roll to a step-2 map"


@dace.program
def unrolled_dot_product(a: dace.float64[N], b: dace.float64[N], c: dace.float64[2]):
    """TSVC ``s352``: a single-expression ``m``-term dot product with manual unroll.

    The body's ``m=5`` lanes share a left-folded ``_Add_`` reduction tree -- the
    associative-merge generalization of :class:`RerollUnrolledLoops` allows that
    overlap and collapses the tree to lane 0, leaving a step-1 dot product that
    ``LoopToReduce`` / ``LoopToMap`` can parallelize."""
    dot = 0.0
    for i in range(0, N - 4, 5):
        dot = dot + (
            a[i] * b[i] + a[i + 1] * b[i + 1] + a[i + 2] * b[i + 2] + a[i + 3] * b[i + 3] + a[i + 4] * b[i + 4]
        )
    c[0] = dot


@pytest.mark.parametrize("n", [25, 27])
def test_unrolled_dot_product_covers_exactly_the_source_positions(n):
    """``n=25`` is a whole number of 5-lane groups; ``n=27`` is not, so ``range(0, 23, 5)`` stops at
    20 and positions 25, 26 are never visited. The re-rolled step-1 loop must cover the same set --
    a naive ``end + m*g`` bound would run over the skipped tail and add spurious reduction terms
    (the s352 corpus miscompile)."""
    rng = np.random.default_rng(7)
    a, b = rng.standard_normal(n), rng.standard_normal(n)
    sdfg = unrolled_dot_product.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    c = np.zeros(2)
    sdfg(a=a.copy(), b=b.copy(), c=c, N=n)
    ref = 0.0
    for i in range(0, n - 4, 5):
        ref += sum(a[i + k] * b[i + k] for k in range(5))
    assert np.isclose(c[0], ref), f"got {c[0]} expected {ref} (the re-roll changed which positions contribute)"


def test_unrolled_dot_product_becomes_map_or_reduce():
    """After re-roll, the body is a single-lane dot accumulator; canonicalize
    should turn the loop into either a parallel reduction map or a ``Reduce``."""
    from dace.sdfg.state import LoopRegion

    sdfg = unrolled_dot_product.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    n_maps = _nmaps(sdfg)
    n_reduces = sum(
        1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.LibraryNode) and "Reduce" in type(n).__name__
    )
    n_loops = sum(1 for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable)
    assert (n_maps + n_reduces) >= 1 and n_loops == 0, (
        f"expected a map or reduce, got maps={n_maps}, reduces={n_reduces}, loops={n_loops}"
    )


# Manual-unroll variants with an explicit remainder loop (the unrolled main
# body covers the largest multiple-of-K prefix; a step-1 remainder handles the
# up-to-(K-1) trailing elements). ``(N // K) * K`` makes the tiling exact for
# any N, so the re-rolled result must cover every position exactly once.
@dace.program
def unroll_body_plus_remainder(a: dace.float64[N], b: dace.float64[N]):
    """Elementwise square, unrolled by 4 with a scalar remainder loop."""
    for i in range(0, N - 3, 4):
        a[i] = b[i] * b[i]
        a[i + 1] = b[i + 1] * b[i + 1]
        a[i + 2] = b[i + 2] * b[i + 2]
        a[i + 3] = b[i + 3] * b[i + 3]
    for i in range((N // 4) * 4, N):
        a[i] = b[i] * b[i]


@dace.program
def unroll_partial_5_then_12(a: dace.float64[N], b: dace.float64[N], s: dace.float64):
    """Elementwise scale, a 17-wide unrolled body expressed as 5 lanes then 12
    lanes, with a scalar remainder."""
    for i in range(0, N - 16, 17):
        a[i] = b[i] * s
        a[i + 1] = b[i + 1] * s
        a[i + 2] = b[i + 2] * s
        a[i + 3] = b[i + 3] * s
        a[i + 4] = b[i + 4] * s
        a[i + 5] = b[i + 5] * s
        a[i + 6] = b[i + 6] * s
        a[i + 7] = b[i + 7] * s
        a[i + 8] = b[i + 8] * s
        a[i + 9] = b[i + 9] * s
        a[i + 10] = b[i + 10] * s
        a[i + 11] = b[i + 11] * s
        a[i + 12] = b[i + 12] * s
        a[i + 13] = b[i + 13] * s
        a[i + 14] = b[i + 14] * s
        a[i + 15] = b[i + 15] * s
        a[i + 16] = b[i + 16] * s
    for i in range((N // 17) * 17, N):
        a[i] = b[i] * s


@dace.program
def unroll_prime_17_uniform(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    """Elementwise add, uniformly unrolled by the prime 17 with a remainder."""
    for i in range(0, N - 16, 17):
        a[i] = b[i] + c[i]
        a[i + 1] = b[i + 1] + c[i + 1]
        a[i + 2] = b[i + 2] + c[i + 2]
        a[i + 3] = b[i + 3] + c[i + 3]
        a[i + 4] = b[i + 4] + c[i + 4]
        a[i + 5] = b[i + 5] + c[i + 5]
        a[i + 6] = b[i + 6] + c[i + 6]
        a[i + 7] = b[i + 7] + c[i + 7]
        a[i + 8] = b[i + 8] + c[i + 8]
        a[i + 9] = b[i + 9] + c[i + 9]
        a[i + 10] = b[i + 10] + c[i + 10]
        a[i + 11] = b[i + 11] + c[i + 11]
        a[i + 12] = b[i + 12] + c[i + 12]
        a[i + 13] = b[i + 13] + c[i + 13]
        a[i + 14] = b[i + 14] + c[i + 14]
        a[i + 15] = b[i + 15] + c[i + 15]
        a[i + 16] = b[i + 16] + c[i + 16]
    for i in range((N // 17) * 17, N):
        a[i] = b[i] + c[i]


@dace.program
def unroll_reduction_11_accs(a: dace.float64[N], out: dace.float64[1]):
    """Sum reduction unrolled by 11 into 11 independent partial accumulators,
    combined at the end; plus a scalar remainder into the first accumulator."""
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0
    s4 = 0.0
    s5 = 0.0
    s6 = 0.0
    s7 = 0.0
    s8 = 0.0
    s9 = 0.0
    s10 = 0.0
    for i in range(0, N - 10, 11):
        s0 = s0 + a[i]
        s1 = s1 + a[i + 1]
        s2 = s2 + a[i + 2]
        s3 = s3 + a[i + 3]
        s4 = s4 + a[i + 4]
        s5 = s5 + a[i + 5]
        s6 = s6 + a[i + 6]
        s7 = s7 + a[i + 7]
        s8 = s8 + a[i + 8]
        s9 = s9 + a[i + 9]
        s10 = s10 + a[i + 10]
    for i in range((N // 11) * 11, N):
        s0 = s0 + a[i]
    out[0] = s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8 + s9 + s10


def test_unroll_body_plus_remainder_value_and_map():
    n = 18  # remainder 2
    rng = np.random.default_rng(20)
    b = rng.standard_normal(n)
    sdfg = unroll_body_plus_remainder.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    got = np.zeros(n)
    sdfg(a=got, b=b.copy(), N=n)
    assert np.allclose(got, b * b)
    assert _nmaps(sdfg) >= 1, "the re-rolled unrolled body must parallelize into a map"


def test_unroll_partial_5_then_12_value_and_map():
    n = 39  # remainder 5
    rng = np.random.default_rng(21)
    b = rng.standard_normal(n)
    s = np.float64(1.7)
    sdfg = unroll_partial_5_then_12.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    got = np.zeros(n)
    sdfg(a=got, b=b.copy(), s=s, N=n)
    assert np.allclose(got, b * s)
    assert _nmaps(sdfg) >= 1, "the re-rolled unrolled body must parallelize into a map"


def test_unroll_prime_17_uniform_value_and_map():
    n = 39  # remainder 5
    rng = np.random.default_rng(22)
    b, c = rng.standard_normal(n), rng.standard_normal(n)
    sdfg = unroll_prime_17_uniform.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    got = np.zeros(n)
    sdfg(a=got, b=b.copy(), c=c.copy(), N=n)
    assert np.allclose(got, b + c)
    assert _nmaps(sdfg) >= 1, "the re-rolled unrolled body must parallelize into a map"


def _nreduces(sdfg):
    return sum(
        1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.LibraryNode) and "Reduce" in type(n).__name__
    )


def test_unroll_reduction_11_accs_value_and_reduce():
    """A sum reduction hand-unrolled into 11 partial accumulators (over a
    strided main body) plus a step-1 remainder is a *tiled reduction*: re-roll
    collapses the 11-lane main body to a single-accumulator unit-stride loop,
    and the loop fusion re-joins that loop with its adjacent remainder
    so the whole thing lifts to ONE ``Reduce`` over ``a[0:N]`` -- exact, not the
    former half-sum (two un-chained reduces writing the same accumulator)."""
    n = 25  # remainder 3
    rng = np.random.default_rng(23)
    a = rng.standard_normal(n)
    sdfg = unroll_reduction_11_accs.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    out = np.zeros(1)
    sdfg(a=a.copy(), out=out, N=n)
    assert np.isclose(out[0], np.sum(a)), f"got {out[0]} expected {np.sum(a)}"
    assert (_nmaps(sdfg) + _nreduces(sdfg)) >= 1, "the multi-accumulator unrolled reduction must lift to a map/reduce"


# rerolled reductions reach an OpenMP reduction clause, and the unsound folds are refused
#
# Both hand-unrolled reduction shapes re-roll into the SAME single-accumulator loop:
#   (a) one dependent chain    -- ``dot = dot + (a[i]*b[i] + a[i+1]*b[i+1] + ...)`` (TSVC s352)
#   (b) k partial accumulators -- ``s0 += a[i]*b[i]; s1 += a[i+1]*b[i+1]; ...; c = s0 + s1 + ...``
# Shape (b) is only sound because the dropped lanes keep their pre-loop value and re-enter through
# the post-loop fold; the refusal tests below pin the cases where that does not hold.
#
# Value gates use rtol 1e-12: re-rolling reassociates WITHIN the reduction's combining op, which is
# the sanctioned FP-reordering scope (bit-exactness is kept everywhere else).
_RTOL = 1e-12


def _has_reduction_clause(sdfg):
    return any("reduction(" in c.clean_code for c in sdfg.generate_code())


@dace.program
def unrolled_dot_partial_accumulators(a: dace.float64[N], b: dace.float64[N], c: dace.float64[1]):
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0
    s4 = 0.0
    for i in range(0, N - 4, 5):
        s0 = s0 + a[i] * b[i]
        s1 = s1 + a[i + 1] * b[i + 1]
        s2 = s2 + a[i + 2] * b[i + 2]
        s3 = s3 + a[i + 3] * b[i + 3]
        s4 = s4 + a[i + 4] * b[i + 4]
    c[0] = s0 + s1 + s2 + s3 + s4


@dace.program
def unrolled_max_partial_accumulators(a: dace.float64[N], c: dace.float64[1]):
    m0 = a[0]
    m1 = a[1]
    for i in range(0, N - 1, 2):
        m0 = max(m0, a[i])
        m1 = max(m1, a[i + 1])
    c[0] = max(m0, m1)


@dace.program
def partial_accumulators_read_out_separately(a: dace.float64[N], c: dace.float64[2]):
    s0 = 0.0
    s1 = 0.0
    for i in range(0, N - 1, 2):
        s0 = s0 + a[i]
        s1 = s1 + a[i + 1]
    c[0] = s0
    c[1] = s1


@dace.program
def partial_accumulators_combined_with_another_op(a: dace.float64[N], c: dace.float64[1]):
    s0 = 1.0
    s1 = 1.0
    for i in range(0, N - 1, 2):
        s0 = s0 + a[i]
        s1 = s1 + a[i + 1]
    c[0] = s0 * s1


def test_dot_chain_reduction_reaches_a_reduction_clause():
    """Shape (a): the collapsed dependent chain must reach an OpenMP ``reduction(...)`` clause.

    Left as a plain carried accumulator the loop is latency-bound (one serialized FP add per
    element); the clause is what buys per-thread partial accumulators.
    """
    n = 255  # 5 | n, so the lanes cover every element
    rng = np.random.default_rng(41)
    a, b = rng.standard_normal(n), rng.standard_normal(n)
    sdfg = unrolled_dot_product.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    c = np.zeros(2)
    sdfg(a=a.copy(), b=b.copy(), c=c, N=n)
    assert np.allclose(c[0], float(np.dot(a, b)), rtol=_RTOL, atol=0)
    assert _has_reduction_clause(sdfg) or _nreduces(sdfg) >= 1, "the rerolled chain stayed a serial accumulator"


def test_partial_accumulator_reduction_reaches_a_reduction_clause():
    """Shape (b): ``k`` partial accumulators re-roll onto lane 0 and reach the same clause."""
    n = 253  # not a multiple of 5 -- the unaligned tail must stay outside the loop
    rng = np.random.default_rng(42)
    a, b = rng.standard_normal(n), rng.standard_normal(n)
    sdfg = unrolled_dot_partial_accumulators.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    c = np.zeros(1)
    sdfg(a=a.copy(), b=b.copy(), c=c, N=n)
    assert np.allclose(c[0], float(np.dot(a[:250], b[:250])), rtol=_RTOL, atol=0)
    assert _has_reduction_clause(sdfg) or _nreduces(sdfg) >= 1, "the partial accumulators stayed serial"


def test_partial_accumulator_max_reduction_is_rerolled():
    """Shape (b) over ``max``: the frontend names a ``max`` call's inputs ``__in_a``/``__in_b``,
    not the ``__in1``/``__in2`` of a binop, so the fold must be recognized by connector."""
    n = 64
    rng = np.random.default_rng(43)
    a = rng.standard_normal(n)
    sdfg = unrolled_max_partial_accumulators.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    c = np.zeros(1)
    sdfg(a=a.copy(), c=c, N=n)
    assert np.allclose(c[0], float(np.max(a)), rtol=_RTOL, atol=0)


def test_partial_accumulators_read_out_separately_are_not_rerolled():
    """Each lane's accumulator is its OWN result here, not a term of one fold.

    Collapsing onto lane 0 would make ``c[0]`` the whole sum and leave ``c[1]`` at its
    initializer -- the re-roll must refuse.
    """
    n = 16
    rng = np.random.default_rng(44)
    a = rng.standard_normal(n)
    sdfg = partial_accumulators_read_out_separately.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    c = np.zeros(2)
    sdfg(a=a.copy(), c=c, N=n)
    assert np.allclose(c, [np.sum(a[0::2]), np.sum(a[1::2])], rtol=_RTOL, atol=0), (
        f"lane accumulators were folded into one: {c}"
    )


def test_partial_accumulators_combined_with_another_op_are_not_rerolled():
    """The lanes accumulate with ``+`` but are combined with ``*``.

    Moving lane 1's additions into lane 0 changes the product, so the re-roll must refuse.
    """
    n = 16
    rng = np.random.default_rng(45)
    a = rng.standard_normal(n)
    sdfg = partial_accumulators_combined_with_another_op.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    c = np.zeros(1)
    sdfg(a=a.copy(), c=c, N=n)
    assert np.allclose(c[0], (1.0 + np.sum(a[0::2])) * (1.0 + np.sum(a[1::2])), rtol=_RTOL, atol=0), (
        f"a non-fold combine was treated as a reduction: {c[0]}"
    )


@dace.program
def unrolled_lanes_read_different_arrays(
    a: dace.float64[N], b: dace.float64[N], d: dace.float64[N], c: dace.float64[N]
):
    for i in range(0, N, 2):
        c[i] = a[i] * b[i]
        c[i + 1] = a[i + 1] * d[i + 1]


@dace.program
def unrolled_lanes_write_different_arrays(a: dace.float64[N], c: dace.float64[N], e: dace.float64[N]):
    for i in range(0, N, 2):
        c[i] = a[i] * 2.0
        e[i + 1] = a[i + 1] * 2.0


def test_lanes_differing_only_by_array_are_not_rerolled():
    """Two lanes whose tasklet text matches but whose ARRAYS differ are not interchangeable.

    Both lanes here read ``__out = __in1 * __in2``, so comparing lane bodies by tasklet code alone
    calls them identical and drops lane 1 -- after which every odd element of ``c`` is computed from
    ``b`` instead of ``d``.
    """
    n = 16
    rng = np.random.default_rng(31)
    a, b, d = rng.standard_normal(n), rng.standard_normal(n), rng.standard_normal(n)
    expected = np.zeros(n)
    expected[0::2] = a[0::2] * b[0::2]
    expected[1::2] = a[1::2] * d[1::2]

    sdfg = unrolled_lanes_read_different_arrays.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    got = np.zeros(n)
    sdfg(a=a, b=b, d=d, c=got, N=n)
    assert np.allclose(got, expected), f"odd lane took the wrong source array: {got} != {expected}"


def test_lanes_writing_different_arrays_are_not_rerolled():
    """Same tasklet text and same READ array, but the lanes write different destinations.

    Collapsing onto lane 0 would leave ``e`` entirely unwritten.
    """
    n = 16
    rng = np.random.default_rng(32)
    a = rng.standard_normal(n)
    exp_c, exp_e = np.zeros(n), np.zeros(n)
    exp_c[0::2] = a[0::2] * 2.0
    exp_e[1::2] = a[1::2] * 2.0

    sdfg = unrolled_lanes_write_different_arrays.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    got_c, got_e = np.zeros(n), np.zeros(n)
    sdfg(a=a, c=got_c, e=got_e, N=n)
    assert np.allclose(got_c, exp_c)
    assert np.allclose(got_e, exp_e), f"the second lane's destination was dropped: {got_e} != {exp_e}"


# Read-ahead lane chains (TSVC ``s116``): lane ``k`` STORES at ``i + k`` and
# READS at ``i + k + 1``, so the lane offsets a per-edge classifier sees are
# ``{0..m}`` -- one more than the ``m`` lanes there actually are. A lane is a
# value component here, keyed on the offset it stores at, and the read-ahead is
# just one more boundary edge of that component.
#
# The re-roll is only sound while the lanes RUN in ascending offset order (lane
# ``k``'s read-ahead must see the value from BEFORE lane ``k+1`` stored), every
# lane must agree on the relative offsets it touches, and the lanes must cover
# the step exactly. The three refusal tests below pin one violation each.


@dace.program
def read_ahead_chain(a: dace.float64[N]):
    for i in range(0, N - 4, 4):
        a[i] = a[i + 1] * a[i]
        a[i + 1] = a[i + 2] * a[i + 1]
        a[i + 2] = a[i + 3] * a[i + 2]
        a[i + 3] = a[i + 4] * a[i + 3]


@dace.program
def read_ahead_descending(a: dace.float64[N]):
    for i in range(0, N - 4, 4):
        a[i + 3] = a[i + 4] * a[i + 3]
        a[i + 2] = a[i + 3] * a[i + 2]
        a[i + 1] = a[i + 2] * a[i + 1]
        a[i] = a[i + 1] * a[i]


@dace.program
def read_ahead_uneven(a: dace.float64[N]):
    for i in range(0, N - 4, 4):
        a[i] = a[i + 1] * a[i]
        a[i + 1] = a[i + 3] * a[i + 1]
        a[i + 2] = a[i + 3] * a[i + 2]
        a[i + 3] = a[i + 4] * a[i + 3]


@dace.program
def read_ahead_gap(a: dace.float64[N]):
    for i in range(0, N - 8, 8):
        a[i] = a[i + 1] * a[i]
        a[i + 1] = a[i + 2] * a[i + 1]
        a[i + 2] = a[i + 3] * a[i + 2]
        a[i + 3] = a[i + 4] * a[i + 3]


def _reroll_only(program):
    """Run ``RerollUnrolledLoops`` alone. :returns: ``(rerolled count or None, sdfg)``."""
    sdfg = program.to_sdfg(simplify=True)
    return RerollUnrolledLoops().apply_pass(sdfg, {}), sdfg


def _loop_steps(sdfg):
    return sorted(
        str(loop_analysis.get_loop_stride(r))
        for sd in sdfg.all_sdfgs_recursive()
        for r in sd.all_control_flow_regions(recursive=True)
        if isinstance(r, LoopRegion)
    )


def _read_ahead_ref(a0, n, step, lanes, read_at):
    exp = a0.copy()
    for i in range(0, n - step, step):
        for k, r in zip(lanes, read_at):
            exp[i + k] = exp[i + r] * exp[i + k]
    return exp


def test_read_ahead_chain_rerolls_to_one_lane():
    count, sdfg = _reroll_only(read_ahead_chain)
    assert count == 1, "the s116 read-ahead chain must re-roll"
    assert _loop_steps(sdfg) == ["1"], "the step-4 chain must become a step-1 loop"
    # One lane left: one multiply, storing at the loop variable and reading one position ahead.
    muls = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.Tasklet) and "*" in n.code.as_string]
    assert len(muls) == 1, f"expected the 4 lanes to collapse to 1 multiply, got {len(muls)}"
    subsets = sorted(
        {str(e.data.subset) for st in sdfg.states() for e in st.edges() if e.data is not None and e.data.data == "a"}
    )
    assert subsets == ["i", "i + 1"], f"the surviving lane must touch only i and i + 1, got {subsets}"


def test_read_ahead_chain_value_and_map():
    n = 21
    rng = np.random.default_rng(11)
    a0 = rng.random(n) + 0.5
    sdfg = read_ahead_chain.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    got = a0.copy()
    sdfg(a=got, N=n)
    assert np.allclose(got, _read_ahead_ref(a0, n, 4, (0, 1, 2, 3), (1, 2, 3, 4)))
    assert _nmaps(sdfg) >= 1, "the re-rolled read-ahead chain must reach a map"


def test_read_ahead_descending_is_refused():
    # Lane 3 runs first, so lane 2 reads the value lane 3 just stored -- the ascending re-rolled
    # loop would read the pre-store value instead.
    count, _ = _reroll_only(read_ahead_descending)
    assert count is None, "a descending lane chain must not re-roll"


def test_read_ahead_descending_value_preserving():
    n = 21
    rng = np.random.default_rng(12)
    a0 = rng.random(n) + 0.5
    sdfg = read_ahead_descending.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    got = a0.copy()
    sdfg(a=got, N=n)
    exp = a0.copy()
    for i in range(0, n - 4, 4):
        for k in (3, 2, 1, 0):
            exp[i + k] = exp[i + k + 1] * exp[i + k]
    assert np.allclose(got, exp)


def test_read_ahead_uneven_relative_offset_is_refused():
    # Lane 1 reads two positions ahead while every other lane reads one: the lanes are not copies
    # of each other, so no single-position body reproduces them.
    count, _ = _reroll_only(read_ahead_uneven)
    assert count is None, "lanes that disagree on their relative offsets must not re-roll"


def test_read_ahead_gap_is_refused():
    # 4 lanes of spacing 1 under a step of 8: positions i+4..i+7 are never stored, and a step-1
    # loop would store them.
    count, _ = _reroll_only(read_ahead_gap)
    assert count is None, "a chain that does not cover its step must not re-roll"


def test_read_ahead_gap_value_preserving():
    n = 29
    rng = np.random.default_rng(13)
    a0 = rng.random(n) + 0.5
    sdfg = read_ahead_gap.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    got = a0.copy()
    sdfg(a=got, N=n)
    assert np.allclose(got, _read_ahead_ref(a0, n, 8, (0, 1, 2, 3), (1, 2, 3, 4)))


@dace.program
def unrolled_strength_reduced_sum(a: dace.float64[4 * N], out: dace.float64[1]):
    partial = 0.0
    k = -1
    for i in range(N):
        k = k + 1
        partial = partial + a[k]
        k = k + 1
        partial = partial + a[k]
        k = k + 1
        partial = partial + a[k]
        k = k + 1
        partial = partial + a[k]
    out[0] = partial


def test_unrolled_reduction_through_a_strength_reduced_counter_lifts():
    """An unrolled sum whose index is a counter bumped before each copy becomes one ``Reduce``.

    Induction-variable substitution closes ``k`` to ``a[4*i + c]``; the re-roll then reads the scaled iterator as a
    step-4 loop over ``a[i + c]`` and folds the four copies. Before, the counter stayed a carried symbol and the loop
    stayed sequential."""
    from dace.libraries.standard.nodes import Reduce

    sdfg = unrolled_strength_reduced_sum.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert not [
        r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion) and r.loop_variable
    ]
    assert sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Reduce)) == 1

    for n in (1, 10, 257):
        a = np.random.default_rng(n).random(4 * n)
        out = np.zeros(1)
        sdfg(a=a, out=out, N=n)
        assert np.isclose(out[0], a.sum())


@dace.program
def reroll_counter_beside_lanes(a: dace.float64[20], b: dace.float64[20], n: dace.int64):
    k = 0
    for i in range(0, n, 2):
        a[i] = b[i]
        a[i + 1] = b[i + 1]
        k = k + 1
    a[19] = k


@dace.program
def reroll_constant_reads_differ(a: dace.float64[20], b: dace.float64[20], c: dace.float64[2], n: dace.int64):
    for i in range(0, n, 2):
        a[i] = b[i] * c[0]
        a[i + 1] = b[i + 1] * c[1]


@dace.program
def reroll_step_not_a_multiple_of_spacing(a: dace.float64[20]):
    for i in range(0, 9, 3):
        a[i] = 1.0
        a[i + 2] = 1.0


@dace.program
def reroll_alternating_sum(b: dace.float64[20], o: dace.float64[1], n: dace.int64):
    acc = 0.0
    for i in range(0, n, 2):
        acc += b[i] - b[i + 1]
    o[0] = acc


@dace.program
def reroll_decay_per_iteration(b: dace.float64[20], o: dace.float64[1], n: dace.int64):
    acc = 1.0
    for i in range(0, n, 2):
        acc = acc * 0.5 + b[i] + b[i + 1]
    o[0] = acc


@dace.program
def reroll_operands_swapped(a: dace.float64[20], x: dace.float64[20], y: dace.float64[20], n: dace.int64):
    for i in range(0, n, 2):
        a[i] = x[i] - y[i]
        a[i + 1] = y[i + 1] - x[i + 1]


@dace.program
def reroll_scratch_read_after(a: dace.float64[20], b: dace.float64[20], o: dace.float64[2], n: dace.int64):
    x = 0.0
    y = 0.0
    for i in range(0, n, 2):
        x = b[i] * 2.0
        a[i] = x
        y = b[i + 1] * 2.0
        a[i + 1] = y
    o[0] = x
    o[1] = y


@dace.program
def reroll_iterator_in_tasklet(a: dace.float64[20], n: dace.int64):
    for i in range(0, n, 2):
        a[i] = i
        a[i + 1] = i


@dace.program
def reroll_chain_constant_reads_differ(a: dace.float64[20], c: dace.float64[2], n: dace.int64):
    for i in range(0, n, 2):
        a[i] = a[i + 1] * c[0]
        a[i + 1] = a[i + 2] * c[1]


@dace.program
def reroll_chain_counter(a: dace.float64[20], n: dace.int64):
    k = 0
    for i in range(0, n, 2):
        a[i] = a[i + 1] * 2.0
        a[i + 1] = a[i + 2] * 2.0
        k = k + 1
    a[19] = k


NOT_LANES = [
    reroll_counter_beside_lanes,
    reroll_constant_reads_differ,
    reroll_step_not_a_multiple_of_spacing,
    reroll_alternating_sum,
    reroll_decay_per_iteration,
    reroll_operands_swapped,
    reroll_scratch_read_after,
    reroll_iterator_in_tasklet,
    reroll_chain_constant_reads_differ,
    reroll_chain_counter,
]


@pytest.mark.parametrize("program", NOT_LANES)
def test_statements_that_only_look_like_lanes_stay(program):
    """Each differs from equally-spaced copies of one statement in a way no name, code or offset multiset shows."""
    assert RerollUnrolledLoops().apply_pass(program.to_sdfg(simplify=True), {}) is None


@dace.program
def overlapping_lane_accumulators(a: dace.float64[N], c: dace.float64[1]):
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    for i in range(0, N - 2, 2):
        s0 = s0 + a[i]
        s1 = s1 + a[i + 1]
        s2 = s2 + a[i + 2]
    c[0] = s0 + s1 + s2


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_overlapping_lane_accumulators_keep_their_count():
    """Step 2 over lanes ``{0, 1, 2}``: every interior even ``a[i]`` is summed by two lanes, once per lane."""
    n = 13
    a = np.random.default_rng(31).random(n)
    exp = sum(a[i] + a[i + 1] + a[i + 2] for i in range(0, n - 2, 2))
    sdfg = overlapping_lane_accumulators.to_sdfg(simplify=True)
    RerollUnrolledLoops().apply_pass(sdfg, {})
    sdfg.validate()
    c = np.zeros(1)
    sdfg(a=a, c=c, N=n)
    assert np.isclose(c[0], exp, rtol=_RTOL), f"got {c[0]} expected {exp}"


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_declined_scaled_iterator_loop_keeps_its_states():
    """``a[2*i] = ...`` then ``b[2*i + 1] = ...`` in two states: the iterator unscales, no matcher accepts the
    two different statements, and the body must keep both states."""
    sdfg = dace.SDFG("declined_scaled_iterator")
    sdfg.add_symbol("N", dace.int32)
    for name in ("a", "b", "x", "y"):
        sdfg.add_array(name, [2 * N], dace.float64)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    first = loop.add_state("first", is_start_block=True)
    second = loop.add_state_after(first, "second")
    for st, src, dst, sub, code in (
        (first, "x", "a", "2*i", "out = inp * 2.0"),
        (second, "y", "b", "2*i + 1", "out = inp + 1.0"),
    ):
        t = st.add_tasklet("t", {"inp"}, {"out"}, code)
        st.add_edge(st.add_read(src), None, t, "inp", dace.Memlet(f"{src}[{sub}]"))
        st.add_edge(t, "out", st.add_write(dst), None, dace.Memlet(f"{dst}[{sub}]"))
    before = sdfg.hash_sdfg()
    assert RerollUnrolledLoops().apply_pass(sdfg, {}) is None
    assert len(loop.nodes()) == 2, "a declined re-roll must not leave the body states fused"
    assert sdfg.hash_sdfg() == before


@dace.program
def tile_loop_with_short_lanes(a: dace.float64[4 * N], b: dace.float64[4 * N]):
    for i in range(N):
        for k in range(4):
            a[4 * i + k] = a[4 * i + k] + b[4 * i + k]


@dace.program
def short_loop_without_tile_loop(a: dace.float64[4], b: dace.float64[4]):
    for k in range(4):
        a[k] = a[k] + b[k]


@dace.program
def constant_tile_loop(a: dace.float64[8], b: dace.float64[8]):
    for i in range(0, 8, 4):
        a[i] = a[i] + b[i]
        a[i + 1] = a[i + 1] + b[i + 1]
        a[i + 2] = a[i + 2] + b[i + 2]
        a[i + 3] = a[i + 3] + b[i + 3]


def alternate_until_stable(sdfg: dace.SDFG, reroll_first: bool, unroll_limit: int) -> list[str]:
    """Alternate reroll and short-loop unroll until neither changes the SDFG, returning the passes that did."""
    passes = [("reroll", RerollUnrolledLoops()), ("unroll", ShortLoopUnroll(unroll_limit))]
    if not reroll_first:
        passes.reverse()
    applied = []
    for _ in range(4):
        changed = [name for name, p in passes if p.apply_pass(sdfg, {})]
        if not changed:
            return applied
        applied += changed
    raise AssertionError(f"reroll and unroll keep undoing each other: {applied}")


@pytest.mark.parametrize("reroll_first", [True, False], ids=["reroll_first", "unroll_first"])
@pytest.mark.parametrize(
    "program, size, unroll_limit, loops_left",
    [
        # Unrolled lanes inside the tile loop reroll into one untiled loop
        (tile_loop_with_short_lanes, 3, 4, (1, 1)),
        # Lanes with no enclosing loop stay unrolled
        (short_loop_without_tile_loop, 1, 4, (0, 0)),
        # Reroll first (pipeline order): the 0:8 loop is above the limit and stays. Unroll first: the 2-trip tile
        # loop unrolls to straight-line code, which does not reroll.
        (constant_tile_loop, 2, 4, (1, 0)),
        # Above the limit no more: reroll, then unroll to straight-line code that does not reroll
        (constant_tile_loop, 2, 8, (0, 0)),
    ],
    ids=["tile_loop", "no_tile_loop", "rerolled_above_limit", "rerolled_then_unrolled"],
)
def test_reroll_and_unroll_reach_one_fixpoint(program, size, unroll_limit, loops_left, reroll_first):
    n = 4 * size
    rng = np.random.default_rng(0)
    a0, b = rng.standard_normal(n), rng.standard_normal(n)
    sdfg = program.to_sdfg(simplify=True)
    alternate_until_stable(sdfg, reroll_first, unroll_limit)
    sdfg.validate()
    assert (
        sum(1 for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion))
        == loops_left[0 if reroll_first else 1]
    )
    # A second alternation in either order is a no-op
    assert alternate_until_stable(sdfg, not reroll_first, unroll_limit) == []
    got = a0.copy()
    sdfg(a=got, b=b, N=size)
    assert np.allclose(got, a0 + b)


@dace.program
def overlapping_lanes(A: dace.float64[32], B: dace.float64[32], s0: dace.int32, N: dace.int32):
    for i in range(s0, N, 2):
        B[i] = 2.0 * A[i]
        B[i + 1] = 2.0 * A[i + 1]
        B[i + 2] = 2.0 * A[i + 2]


@dace.program
def overlapping_lanes_from_zero(A: dace.float64[32], B: dace.float64[32], N: dace.int32):
    for i in range(0, N, 2):
        B[i] = 2.0 * A[i]
        B[i + 1] = 2.0 * A[i + 1]
        B[i + 2] = 2.0 * A[i + 2]


# Reproducer (never remove): lanes wider than the step gave a zero-trip loop a bound above its start, so it ran.
@pytest.mark.parametrize("through_canonicalize", [False, True])
@pytest.mark.parametrize("program, starts", [(overlapping_lanes, (0, 1, 5)), (overlapping_lanes_from_zero, (0,))])
def test_overlapping_lanes_keep_a_zero_trip_loop_empty(program, starts, through_canonicalize):
    sdfg = program.to_sdfg(simplify=True)
    if through_canonicalize:
        canonicalize(sdfg, validate=True)
    else:
        assert RerollUnrolledLoops().apply_pass(sdfg, {}) is not None
    for s0 in starts:
        for n in (0, s0 - 3, s0, s0 + 1, s0 + 2, s0 + 7):
            if n < 0:
                continue
            a, b = np.arange(1.0, 33.0), np.zeros(32)
            want = np.zeros(32)
            for i in range(s0, n, 2):
                want[i : i + 3] = 2.0 * a[i : i + 3]
            symbols = {"s0": s0} if program is overlapping_lanes else {}
            sdfg(A=a, B=b, N=n, **symbols)
            assert np.array_equal(b, want), (s0, n, np.flatnonzero(b != want))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
