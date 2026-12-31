# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Two-output loop-carried recurrences: independent prefix scans lift, coupled shapes refuse in place."""

import numpy as np

import dace
from dace.libraries.standard.nodes.scan import Scan
from dace.transformation.passes.canonicalize.idiom_recognition.lift_scans import LiftScans

N = 8


@dace.program
def two_independent_prefixes(p: dace.float64[N], q: dace.float64[N], x: dace.float64[N], y: dace.float64[N]):
    for j in range(1, N):
        with dace.tasklet:
            pjm1 << p[j - 1]
            qjm1 << q[j - 1]
            xx << x[j]
            yy << y[j]
            po >> p[j]
            qo >> q[j]
            po = pjm1 + xx
            qo = qjm1 * yy


@dace.program
def shared_readonly_denominator(p: dace.float64[N], q: dace.float64[N], d: dace.float64[N]):
    for j in range(1, N):
        with dace.tasklet:
            pjm1 << p[j - 1]
            qjm1 << q[j - 1]
            den << d[j]
            po >> p[j]
            qo >> q[j]
            po = pjm1 + den
            qo = qjm1 * den


@dace.program
def coupled_reads_other_carry(p: dace.float64[N], q: dace.float64[N], x: dace.float64[N]):
    for j in range(1, N):
        with dace.tasklet:
            pjm1 << p[j - 1]
            qjm1 << q[j - 1]
            xx << x[j]
            po >> p[j]
            qo >> q[j]
            po = pjm1 + xx
            qo = po + qjm1


@dace.program
def muxed_same_carrier(p: dace.float64[N], x: dace.float64[N]):
    for j in range(1, N):
        with dace.tasklet:
            pjm1 << p[j - 1]
            xx << x[j]
            po >> p[j]
            qo >> p[j]
            po = pjm1 + xx
            qo = pjm1 * xx


@dace.program
def nonlinear_update(p: dace.float64[N], q: dace.float64[N], x: dace.float64[N]):
    for j in range(1, N):
        with dace.tasklet:
            pjm1 << p[j - 1]
            qjm1 << q[j - 1]
            xx << x[j]
            po >> p[j]
            qo >> q[j]
            po = pjm1 * pjm1 + xx
            qo = qjm1 * qjm1 + xx


@dace.program
def strided_two_output(p: dace.float64[N], q: dace.float64[N], x: dace.float64[N], y: dace.float64[N]):
    for j in range(1, N - 1, 2):
        with dace.tasklet:
            pjm1 << p[j - 1]
            qjm1 << q[j - 1]
            xx << x[j]
            yy << y[j]
            po >> p[j]
            qo >> q[j]
            po = pjm1 + xx
            qo = qjm1 * yy


@dace.program
def masked_two_output(p: dace.float64[N], q: dace.float64[N], x: dace.float64[N], y: dace.float64[N]):
    for j in range(1, N):
        if x[j] > 0:
            with dace.tasklet:
                pjm1 << p[j - 1]
                qjm1 << q[j - 1]
                xx << x[j]
                yy << y[j]
                po >> p[j]
                qo >> q[j]
                po = pjm1 + xx
                qo = qjm1 * yy
        else:
            with dace.tasklet:
                pjm1 << p[j - 1]
                qjm1 << q[j - 1]
                po >> p[j]
                qo >> q[j]
                po = pjm1
                qo = qjm1


@dace.program
def adi_like_coupled(p: dace.float64[N, N], q: dace.float64[N, N]):
    a = dace.define_local([1], dace.float64)
    b = dace.define_local([1], dace.float64)
    c = dace.define_local([1], dace.float64)
    with dace.tasklet:
        oa >> a
        ob >> b
        oc >> c
        oa = 1.0
        ob = 2.0
        oc = 3.0
    for i in range(1, N):
        for j in range(1, N):
            with dace.tasklet:
                aa << a
                bb << b
                cc << c
                pjm1 << p[i, j - 1]
                qjm1 << q[i, j - 1]
                pij >> p[i, j]
                qij >> q[i, j]
                pij = -cc / (aa * pjm1 + bb)
                qij = (pjm1 - qjm1) / (aa * pjm1 + bb)


@dace.program
def hoisted_denominator_wrong(p: dace.float64[N], q: dace.float64[N], x: dace.float64[N], a: dace.float64):
    den0 = dace.define_local([1], dace.float64)
    with dace.tasklet:
        aa << a
        xx0 << x[0]
        dd >> den0
        dd = aa * xx0
    for j in range(1, N):
        with dace.tasklet:
            pjm1 << p[j - 1]
            qjm1 << q[j - 1]
            dd << den0
            po >> p[j]
            qo >> q[j]
            po = pjm1 + dd
            qo = qjm1 * dd


@dace.program
def inline_composite_denominator(p: dace.float64[N], q: dace.float64[N], x: dace.float64[N]):
    for j in range(1, N):
        with dace.tasklet:
            pjm1 << p[j - 1]
            qjm1 << q[j - 1]
            xx << x[j]
            po >> p[j]
            qo >> q[j]
            den = 2.0 * xx + 1.0
            po = pjm1 + den
            qo = qjm1 * den


def _scan_nodes(sdfg):
    return [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Scan)]


def _assert_unchanged(before, sdfg):
    assert sdfg.to_json() == before
    assert not _scan_nodes(sdfg)
    sdfg.validate()


# Reproducer: pytest tests/canonicalize/two_output_scan_recurrence_test.py::test_two_independent_prefix_recurrences_lift (token out-edge counted as a second output)
def test_two_independent_prefix_recurrences_lift():
    """Two independent prefix recurrences sharing one tasklet lift to two Scans with exact values."""
    sdfg = two_independent_prefixes.to_sdfg(simplify=True)
    x = np.arange(N, dtype=np.float64)
    y = np.arange(1, N + 1, dtype=np.float64)
    ref_p = np.zeros(N)
    ref_q = np.ones(N)
    for j in range(1, N):
        ref_p[j] = ref_p[j - 1] + x[j]
        ref_q[j] = ref_q[j - 1] * y[j]
    got_p, got_q = np.zeros(N), np.ones(N)
    assert LiftScans().apply_pass(sdfg, {})
    assert len(_scan_nodes(sdfg)) == 2
    frozen = sdfg.to_json()
    assert not LiftScans().apply_pass(sdfg, {})
    assert len(_scan_nodes(sdfg)) == 2
    assert sdfg.to_json() == frozen
    sdfg.validate()
    sdfg.compile()(p=got_p, q=got_q, x=x.copy(), y=y.copy())
    assert np.array_equal(got_p, ref_p)
    assert np.array_equal(got_q, ref_q)


def test_shared_readonly_denominator_lifts_exactly():
    """A denominator over read-only inputs is recomputed per output and lifts exactly."""
    sdfg = shared_readonly_denominator.to_sdfg(simplify=True)
    d = np.arange(N, dtype=np.float64)
    ref_p = np.zeros(N)
    ref_q = np.ones(N)
    for j in range(1, N):
        ref_p[j] = ref_p[j - 1] + d[j]
        ref_q[j] = ref_q[j - 1] * d[j]
    assert LiftScans().apply_pass(sdfg, {})
    assert len(_scan_nodes(sdfg)) == 2
    sdfg.validate()
    got_p, got_q = np.zeros(N), np.ones(N)
    sdfg.compile()(p=got_p, q=got_q, d=d.copy())
    assert np.array_equal(got_p, ref_p)
    assert np.array_equal(got_q, ref_q)


def test_coupled_recurrence_refuses_without_change():
    """An output reading another output's connector is coupled and must refuse in place."""
    sdfg = coupled_reads_other_carry.to_sdfg(simplify=True)
    before = sdfg.to_json()
    assert not LiftScans().apply_pass(sdfg, {})
    _assert_unchanged(before, sdfg)


def test_muxed_outputs_refuse_without_change():
    """Two outputs writing the same carrier cannot both be scans; refuse in place."""
    sdfg = muxed_same_carrier.to_sdfg(simplify=True)
    before = sdfg.to_json()
    assert not LiftScans().apply_pass(sdfg, {})
    _assert_unchanged(before, sdfg)


def test_nonlinear_update_refuses_without_change():
    """A quadratic self-dependence is neither a scan nor affine; refuse in place."""
    sdfg = nonlinear_update.to_sdfg(simplify=True)
    before = sdfg.to_json()
    assert not LiftScans().apply_pass(sdfg, {})
    _assert_unchanged(before, sdfg)


def test_strided_two_output_loop_refuses_without_change():
    """Non-unit strides stay sequential; fission must not touch them."""
    sdfg = strided_two_output.to_sdfg(simplify=True)
    before = sdfg.to_json()
    assert not LiftScans().apply_pass(sdfg, {})
    _assert_unchanged(before, sdfg)


def test_masked_two_output_branch_refuses_without_change():
    """Masked multi-output bodies stay sequential; fission must not touch them."""
    sdfg = masked_two_output.to_sdfg(simplify=True)
    before = sdfg.to_json()
    assert not LiftScans().apply_pass(sdfg, {})
    _assert_unchanged(before, sdfg)


def test_adi_like_coupled_nonlinear_refuses_without_change():
    """The ADI two-output recurrence is coupled and nonlinear: refuse in place, values intact."""
    sdfg = adi_like_coupled.to_sdfg(simplify=True)
    before = sdfg.to_json()
    assert not LiftScans().apply_pass(sdfg, {})
    _assert_unchanged(before, sdfg)
    n = N
    p = np.zeros((n, n))
    q = np.zeros((n, n))
    ref_p, ref_q = p.copy(), q.copy()
    for i in range(1, n):
        for j in range(1, n):
            ref_p[i, j] = -3.0 / (1.0 * ref_p[i, j - 1] + 2.0)
            ref_q[i, j] = (ref_p[i, j - 1] - ref_q[i, j - 1]) / (1.0 * ref_p[i, j - 1] + 2.0)
    got_p, got_q = p.copy(), q.copy()
    sdfg.compile()(p=got_p, q=got_q)
    assert np.allclose(got_p, ref_p)
    assert np.allclose(got_q, ref_q)


def test_hoisted_denominator_reordering_changes_values():
    """Hoisting a carry-dependent denominator out of the loop is unsound: values must differ."""
    sdfg = hoisted_denominator_wrong.to_sdfg(simplify=True)
    a = 2.0
    x = np.arange(N, dtype=np.float64)
    ref_p = np.zeros(N)
    ref_q = np.ones(N)
    for j in range(1, N):
        den = a * x[j] + 1.0
        ref_p[j] = ref_p[j - 1] + den
        ref_q[j] = ref_q[j - 1] * den
    got_p, got_q = np.zeros(N), np.ones(N)
    sdfg.compile()(p=got_p, q=got_q, x=x.copy(), a=np.float64(a))
    assert not np.allclose(got_p, ref_p) or not np.allclose(got_q, ref_q)


def test_inline_composite_denominator_refuses_without_change():
    """A denominator computed inline needs op decomposition first (other passes); refuse in place."""
    sdfg = inline_composite_denominator.to_sdfg(simplify=True)
    before = sdfg.to_json()
    assert not LiftScans().apply_pass(sdfg, {})
    _assert_unchanged(before, sdfg)


if __name__ == "__main__":
    test_two_independent_prefix_recurrences_lift()
    test_shared_readonly_denominator_lifts_exactly()
    test_coupled_recurrence_refuses_without_change()
    test_muxed_outputs_refuse_without_change()
    test_nonlinear_update_refuses_without_change()
    test_strided_two_output_loop_refuses_without_change()
    test_masked_two_output_branch_refuses_without_change()
    test_adi_like_coupled_nonlinear_refuses_without_change()
    test_hoisted_denominator_reordering_changes_values()
    test_inline_composite_denominator_refuses_without_change()
    print("all two-output scan tests passed")
