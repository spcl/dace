# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for :class:`~dace.transformation.passes.canonicalize.idiom_recognition.lift_scans.LiftScans`."""

import copy
import re

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.scan import Scan, ScanOp, in_connector, init_connector, out_connector
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.passes import contract_facts
from dace.transformation.passes.canonicalize.idiom_recognition.lift_preprocess import LiftPreprocess
from dace.transformation.passes.canonicalize.idiom_recognition.lift_scans import LiftScans
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from tests.sdfg.cfg_list_in_place_test import assert_tree_consistent


def assert_cfg_list_matches_reset(sdfg: dace.SDFG) -> None:
    """The kept CFG list and ids equal a fresh copy's after ``reset_cfg_list``, and every parent pointer holds."""
    fresh = copy.deepcopy(sdfg)
    fresh.reset_cfg_list()
    kept = [(type(r).__name__, r.label, r.cfg_id) for r in sdfg.cfg_list]
    assert kept == [(type(r).__name__, r.label, r.cfg_id) for r in fresh.cfg_list]
    assert_tree_consistent(sdfg)


N = dace.symbol("N")


def _num_loops(sdfg):
    return sum(1 for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable)


def _num_scan_nodes(sdfg):
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Scan))


def _scan_ops(sdfg):
    """Which ops the lifted Scan nodes carry -- an AFFINE lift and a SUM lift are not the same
    result, and several refusal tests here turn on exactly that difference."""
    return [n.op for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Scan)]


def name_the_destination(sdfg: dace.SDFG) -> int:
    """Rewrite every two-sided ``AccessNode -> AccessNode`` copy into the form whose ``data`` names its destination
    (``subset`` the destination's side, ``other_subset`` the source's), as a folded unit-copy tasklet leaves it.

    :returns: The number of copies rewritten.
    """
    rewritten = 0
    for nested in sdfg.all_sdfgs_recursive():
        for state in nested.states():
            for edge in state.edges():
                memlet = edge.data
                if not (isinstance(edge.src, dace.nodes.AccessNode) and isinstance(edge.dst, dace.nodes.AccessNode)):
                    continue
                if memlet.other_subset is None or memlet.data != edge.src.data or edge.src.data == edge.dst.data:
                    continue
                memlet.data, memlet.subset, memlet.other_subset = edge.dst.data, memlet.other_subset, memlet.subset
                memlet._is_data_src = False
                rewritten += 1
    return rewritten


def test_inclusive_sum_1d():
    """``out[i+1] = out[i] + delta[i]`` over a 1-D array. Post-pass: loop body writes a
    per-iteration delta buffer (parallelizable) -> Scan libnode -> seed-add Map writes
    final ``out``. Matches sequential cumsum + seed oracle."""

    @dace.program
    def scan1d(out: dace.float64[N + 1], delta: dace.float64[N]):
        for i in range(N):
            out[i + 1] = out[i] + delta[i]

    sdfg = scan1d.to_sdfg(simplify=True)
    assert _num_loops(sdfg) == 1
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1
    assert_cfg_list_matches_reset(sdfg)
    # Original loop stays (writes per-iter to ``_scan_in``); post-loop chain adds a Scan
    # libnode + seed-add map. LoopToMap can later lift the remaining loop (not our job).
    assert _num_scan_nodes(sdfg) == 1

    n = 16
    rng = np.random.default_rng(0)
    delta = rng.uniform(-1.0, 1.0, size=n)
    out = np.zeros(n + 1)
    out[0] = 0.5
    expected = out.copy()
    for i in range(n):
        expected[i + 1] = expected[i] + delta[i]
    sdfg(out=out, delta=delta, N=n)
    assert np.allclose(out, expected)


def exclusive_running_sum_sdfg() -> dace.SDFG:
    """``for i: b[i] = s; s = s + a[i]`` then ``b[N] = s``, in the single-state body canonicalization produces: the
    read of ``s`` feeds both the store ``b[i]`` and the update."""
    sdfg = dace.SDFG("exclusive_running_sum")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N + 1], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    init = sdfg.add_state("init", is_start_block=True)
    t = init.add_tasklet("seed", {}, {"o"}, "o = 0.25")
    init.add_edge(t, "o", init.add_write("s"), None, dace.Memlet("s[0]"))
    loop = LoopRegion("running", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge())
    body = loop.add_state("body", is_start_block=True)
    s_in = body.add_read("s")
    store = body.add_tasklet("store", {"_in"}, {"_out"}, "_out = _in")
    body.add_edge(s_in, None, store, "_in", dace.Memlet("s[0]"))
    body.add_edge(store, "_out", body.add_write("b"), None, dace.Memlet("b[i]"))
    add = body.add_tasklet("add", {"x", "d"}, {"o"}, "o = (x + d)")
    body.add_edge(s_in, None, add, "x", dace.Memlet("s[0]"))
    body.add_edge(body.add_read("a"), None, add, "d", dace.Memlet("a[i]"))
    body.add_edge(add, "o", body.add_write("s"), None, dace.Memlet("s[0]"))
    tail = sdfg.add_state("tail")
    sdfg.add_edge(loop, tail, dace.InterstateEdge())
    copy_t = tail.add_tasklet("total", {"_in"}, {"_out"}, "_out = _in")
    tail.add_edge(tail.add_read("s"), None, copy_t, "_in", dace.Memlet("s[0]"))
    tail.add_edge(copy_t, "_out", tail.add_write("b"), None, dace.Memlet("b[N]"))
    return sdfg


def test_exclusive_running_sum_with_its_total_lifts():
    """``b[i] = s; s = s + a[i]`` stores the sum BEFORE the update: an exclusive scan seeded with ``s``. The total
    read after the loop (``b[N] = s``, the CSR row-pointer tail) is the last exclusive value plus the last delta."""
    sdfg = exclusive_running_sum_sdfg()
    assert (
        LiftScans(
            lift_counter=False, lift_compaction=False, lift_finite=False, lift_scan=False, lift_residual=True
        ).apply_pass(sdfg, {})
        == 1
    )
    sdfg.validate()
    scans = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Scan)]
    assert len(scans) == 1 and scans[0].exclusive and scans[0].op is ScanOp.SUM
    assert _num_loops(sdfg) == 0

    n = 17
    a = np.random.default_rng(3).uniform(-1.0, 1.0, size=n)
    b = np.zeros(n + 1)
    sdfg(a=a, b=b, N=n)
    assert np.allclose(b, 0.25 + np.concatenate([[0.0], np.cumsum(a)]))


def test_inclusive_product_1d():
    """Same shape with ``*`` -- the pass picks ``ScanOp.PRODUCT``."""

    @dace.program
    def scan_prod(out: dace.float64[N + 1], delta: dace.float64[N]):
        for i in range(N):
            out[i + 1] = out[i] * delta[i]

    sdfg = scan_prod.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1

    n = 8
    rng = np.random.default_rng(1)
    delta = rng.uniform(0.95, 1.05, size=n)  # keep magnitudes finite
    out = np.zeros(n + 1)
    out[0] = 1.0
    expected = out.copy()
    for i in range(n):
        expected[i + 1] = expected[i] * delta[i]
    sdfg(out=out, delta=delta, N=n)
    assert np.allclose(out, expected)


def test_inclusive_max_1d():
    """``out[i+1] = max(out[i], delta[i])`` -- the pass picks ``ScanOp.MAX``."""

    @dace.program
    def scan_max(out: dace.float64[N + 1], delta: dace.float64[N]):
        for i in range(N):
            out[i + 1] = max(out[i], delta[i])

    sdfg = scan_max.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1

    n = 10
    rng = np.random.default_rng(2)
    delta = rng.uniform(-1.0, 1.0, size=n)
    out = np.zeros(n + 1)
    out[0] = 0.0
    expected = out.copy()
    for i in range(n):
        expected[i + 1] = max(expected[i], delta[i])
    sdfg(out=out, delta=delta, N=n)
    assert np.allclose(out, expected)


@pytest.mark.parametrize("stride", [2, 3, 4, 5])
def test_refuses_non_unit_offset_modified_residue_class_scan(stride):
    """``out[i+S] = out[i] + delta[i]`` for ``S >= 2`` -- stride-``S`` residue-class scan.
    Libnode runs the ``S`` independent class scans in parallel; seed-add Map fans the
    ``S`` pre-loop seeds by ``_i mod S``. Matches sequential oracle."""

    @dace.program
    def stride_scan(out: dace.float64[N + stride], delta: dace.float64[N]):
        for i in range(N):
            out[i + stride] = out[i] + delta[i]

    sdfg = stride_scan.to_sdfg(simplify=True)
    sdfg.name = f"stride_scan_{stride}"
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1
    assert _num_scan_nodes(sdfg) == 1

    n = 24
    rng = np.random.default_rng(stride)
    delta = rng.uniform(-1.0, 1.0, size=n)
    out = np.zeros(n + stride)
    out[:stride] = rng.uniform(-1.0, 1.0, size=stride)
    expected = out.copy()
    for i in range(n):
        expected[i + stride] = expected[i] + delta[i]
    sdfg(out=out, delta=delta, N=n)
    assert np.allclose(out, expected), f"stride-{stride} scan mismatch: got {out}, expected {expected}"


def test_tsvc_s1221_residue_class_scan_inplace():
    """TSVC s1221 ``b[i] = b[i-4] + a[i]`` for ``i in [4, N)`` -- in-place stride-4
    residue-class scan (write at ``i``, read at ``i-4``): ``k_w==0``, ``k_r==-4``,
    ``stride==4``. Per-class seed ``b[k]`` for ``k in [0,4)``. Matches sequential
    oracle."""

    @dace.program
    def s1221(a: dace.float64[N], b: dace.float64[N]):
        for i in range(4, N):
            b[i] = b[i - 4] + a[i]

    sdfg = s1221.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1
    assert _num_scan_nodes(sdfg) == 1

    n = 32
    rng = np.random.default_rng(1221)
    a = rng.standard_normal(n)
    b = rng.standard_normal(n)
    expected = b.copy()
    for i in range(4, n):
        expected[i] = expected[i - 4] + a[i]
    sdfg(a=a.copy(), b=b, N=n)
    assert np.allclose(b, expected), f"s1221 mismatch: got {b}, expected {expected}"


def test_subtraction_lifts_through_the_affine_monoid_not_a_scalar_op():
    """Subtraction is not associative, so none of the four scalar ops may claim this loop.

    It is still a scan: ``out[i+1] = 1*out[i] + (-delta[i])`` is an affine map, and MAP COMPOSITION
    is associative even though ``-`` is not. So the affine path lifts it -- and at ``c == 1`` the
    composed coefficient is identically one, so no product is ever formed and the result is exact.
    What must never happen is a SUM or PRODUCT node here; that would compute a different function.
    """

    @dace.program
    def sub(out: dace.float64[N + 1], delta: dace.float64[N]):
        for i in range(N):
            out[i + 1] = out[i] - delta[i]

    sdfg = sub.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    LiftScans().apply_pass(sdfg, {})
    assert _scan_ops(sdfg) == [ScanOp.AFFINE]

    n = 33
    delta = np.random.default_rng(3).random(n)
    want = np.zeros(n + 1)
    want[0] = 0.7
    for i in range(n):
        want[i + 1] = want[i] - delta[i]
    got = np.zeros(n + 1)
    got[0] = 0.7
    sdfg(out=got, delta=delta, N=n)
    assert np.allclose(got, want, rtol=0, atol=1e-13)


# Reproducer: fix(loop_to_scan): refuse when the delta reads the carry array (0614cc245c)
def test_refuses_delta_reads_carry_array():
    """TSVC s2111 ``aa[j, i] = (aa[j, i-1] + aa[j-1, i]) / 1.9``. The inner i-loop's
    scan-update tasklet reads ``aa`` twice: ``aa[j, i-1]`` matches the carry slice,
    ``aa[j-1, i]`` is a different row -- an extra carry-array read making this a 2-D
    coupled recurrence, not a 1-D scan. Lifting corrupts the result; matcher must
    refuse."""

    @dace.program
    def s2111(aa: dace.float64[N, N]):
        for j in range(1, N):
            for i in range(1, N):
                aa[j, i] = (aa[j, i - 1] + aa[j - 1, i]) / 1.9

    sdfg = s2111.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    LiftScans().apply_pass(sdfg, {})
    assert _num_scan_nodes(sdfg) == 0, (
        "LoopToScan must refuse the s2111 shape because the 'delta' aa[j-1, i] is another read of the carry array."
    )


def test_extra_non_transient_write_survives_the_lift():
    """A second per-iteration output (``aux[i]``) must still be written, and written correctly.

    The scalar path refuses this shape because its rewrite reroutes "the body's final write" and a
    second non-transient write makes that ambiguous. The affine rewrite is CHAIN-SCOPED -- it
    removes only the nodes it proved belong to the recurrence -- so an unrelated write is not its
    business and simply stays where it was, riding the same now-parallel loop.
    """

    @dace.program
    def with_aux(out: dace.float64[N + 1], delta: dace.float64[N], aux: dace.float64[N]):
        for i in range(N):
            out[i + 1] = out[i] + delta[i]
            aux[i] = delta[i] * 2.0

    sdfg = with_aux.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    LiftScans().apply_pass(sdfg, {})
    assert _scan_ops(sdfg) == [ScanOp.AFFINE]

    n = 33
    delta = np.random.default_rng(4).random(n)
    want = np.zeros(n + 1)
    want[0] = 0.3
    for i in range(n):
        want[i + 1] = want[i] + delta[i]
    got = np.zeros(n + 1)
    got[0] = 0.3
    aux = np.full(n, -99.0)
    sdfg(out=got, delta=delta, aux=aux, N=n)
    assert np.allclose(got, want, rtol=0, atol=1e-13)
    assert np.array_equal(aux, delta * 2.0), "the unrelated per-iteration output was dropped"


# Reproducer: fix(canonicalize): data-dep + arithmetic array-index lowering hardening (8ed33033c9)
def test_refuses_double_buffer_ring_carry():
    """The CloudSC k-caching double-buffer: a 2-slot ring whose carry is read and written at slots
    toggled per level (``ZP[(i+1)%2] = ZP[i%2] + A[i]``). A ring's modular slot is not the linear
    ``out[i+k]`` offset a Scan lifts -- it is a genuine sequential recurrence over reused storage --
    so the matcher must refuse (companion to the LoopToReduce refusal of the same gpu_scc flux shape;
    a Scan here would drop / OOB the per-level values)."""

    @dace.program
    def ring(A: dace.float64[N], OUT: dace.float64[N]):
        ZP = np.zeros((2,))
        ZP[0] = A[0]
        for i in range(N - 1):
            c = ZP[i % 2] + A[i]
            ZP[(i + 1) % 2] = c
            OUT[i] = c

    sdfg = ring.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    LiftScans().apply_pass(sdfg, {})
    assert _num_scan_nodes(sdfg) == 0, "double-buffer ring must not lift to Scan"


def test_tsvc_s111_inclusive_sum():
    """TSVC s111 shape: ``a[i] = a[i-1] + b[i]``. Same scan as v1 but written with the
    carry read at ``i-1`` and the write at ``i`` (vs ``i+1`` / ``i``)."""

    @dace.program
    def s111(a: dace.float64[N + 1], b: dace.float64[N + 1]):
        for i in range(1, N + 1):
            a[i] = a[i - 1] + b[i]

    sdfg = s111.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1

    n = 12
    rng = np.random.default_rng(101)
    b = rng.uniform(-1.0, 1.0, size=n + 1)
    a = np.zeros(n + 1)
    a[0] = 3.0
    expected = a.copy()
    for i in range(1, n + 1):
        expected[i] = expected[i - 1] + b[i]
    sdfg(a=a, b=b, N=n)
    assert np.allclose(a, expected)


def test_tsvc_s112_offset_one():
    """TSVC s112 shape: ``a[i+1] = a[i] + b[i]`` -- the canonical scan we already cover."""

    @dace.program
    def s112(a: dace.float64[N + 1], b: dace.float64[N]):
        for i in range(N):
            a[i + 1] = a[i] + b[i]

    sdfg = s112.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1


def test_tsvc_s221_v2_computed_delta_two_arrays():
    """TSVC s221 shape: ``b[i] = b[i-1] + a[i] + d[i]`` -- delta is ``a[i] + d[i]`` (computed
    by an upstream ``+`` tasklet). The v2 in-place rewrite leaves the upstream tasklet in
    place; the scan-update tasklet becomes a passthrough writing ``_scan_in[i]``."""

    @dace.program
    def s221(a: dace.float64[N + 1], b: dace.float64[N + 1], d: dace.float64[N + 1]):
        for i in range(1, N + 1):
            b[i] = b[i - 1] + a[i] + d[i]

    sdfg = s221.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1, "v2 computed-delta scan should match."

    n = 10
    rng = np.random.default_rng(221)
    a = rng.uniform(-1.0, 1.0, size=n + 1)
    d = rng.uniform(-1.0, 1.0, size=n + 1)
    b = np.zeros(n + 1)
    b[0] = 2.5
    expected = b.copy()
    for i in range(1, n + 1):
        expected[i] = expected[i - 1] + a[i] + d[i]
    sdfg(a=a, b=b, d=d, N=n)
    assert np.allclose(b, expected), f"max diff {np.max(np.abs(b - expected))}"


def test_tsvc_s242_literal_augmented_carry_modified_from_refusal():
    """TSVC s242: ``a[i] = a[i-1] + 0.5 + 1.0 + b[i] + c[i] + d[i]``. First ``+`` lowers
    to ``__out = __in1 + 0.5`` -- ONE data input (the carry) + a literal. v3 accepts: the
    carry input is severed (as v1/v2), the passthrough emits the literal, and the
    downstream chain extends it with ``+ 1.0 + b[i] + c[i] + d[i]`` to build the delta.
    Scan folds in the seed ``a[0]``."""

    @dace.program
    def s242(a: dace.float64[N + 1], b: dace.float64[N + 1], c: dace.float64[N + 1], d: dace.float64[N + 1]):
        for i in range(1, N + 1):
            a[i] = a[i - 1] + 0.5 + 1.0 + b[i] + c[i] + d[i]

    sdfg = s242.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1
    assert _num_scan_nodes(sdfg) == 1

    n = 12
    rng = np.random.default_rng(242)
    a = rng.standard_normal(n + 1)
    b = rng.standard_normal(n + 1)
    c = rng.standard_normal(n + 1)
    d = rng.standard_normal(n + 1)
    expected = a.copy()
    for i in range(1, n + 1):
        expected[i] = expected[i - 1] + 0.5 + 1.0 + b[i] + c[i] + d[i]
    sdfg(a=a, b=b, c=c, d=d, N=n)
    assert np.allclose(a, expected)


def test_literal_only_delta_constant_increment():
    """Pure literal delta: ``out[i+1] = out[i] + 0.25``. No downstream chain;
    the matcher accepts the carry tasklet's single-data-input + literal shape
    and the rewrite makes the tasklet emit ``__out = 0.25``."""

    @dace.program
    def lit(out: dace.float64[N + 1]):
        for i in range(N):
            out[i + 1] = out[i] + 0.25

    sdfg = lit.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1

    n = 16
    out = np.zeros(n + 1)
    out[0] = 0.5
    expected = out.copy()
    for i in range(n):
        expected[i + 1] = expected[i] + 0.25
    sdfg(out=out, N=n)
    assert np.allclose(out, expected)


def test_literal_delta_product_negative_constant():
    """``out[i+1] = out[i] * -2.0`` -- negative literal via ``ast.UnaryOp(USub)``
    on the right operand."""

    @dace.program
    def lit(out: dace.float64[N + 1]):
        for i in range(N):
            out[i + 1] = out[i] * -2.0

    sdfg = lit.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1

    n = 6  # keep magnitudes bounded
    out = np.zeros(n + 1)
    out[0] = 1.0
    expected = out.copy()
    for i in range(n):
        expected[i + 1] = expected[i] * -2.0
    sdfg(out=out, N=n)
    assert np.allclose(out, expected)


def test_literal_delta_subtraction_is_a_sum_scan():
    """``out[i+1] = out[i] - 0.25`` is the sum scan of ``-0.25``: the update is classified on its value, so a
    subtraction of a literal is the same carried update as an addition of its negation."""

    @dace.program
    def lit(out: dace.float64[N + 1]):
        for i in range(N):
            out[i + 1] = out[i] - 0.25

    sdfg = lit.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1

    n = 16
    out = np.zeros(n + 1)
    out[0] = 0.5
    expected = out.copy()
    for i in range(n):
        expected[i + 1] = expected[i] - 0.25
    sdfg(out=out, N=n)
    assert np.allclose(out, expected)


def test_tsvc_s222_self_referential_delta_refused():
    """TSVC s222 shape: ``e[i] = e[i-1] * e[i-1]`` -- the delta input IS the carry. The
    matcher requires two distinct inputs; with both inputs resolving to the same carry,
    the "non-carry delta" search fails and the loop is refused."""

    @dace.program
    def s222(e: dace.float64[N + 1]):
        for i in range(1, N + 1):
            e[i] = e[i - 1] * e[i - 1]

    sdfg = s222.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    LiftScans().apply_pass(sdfg, {})
    # Both inputs resolve to ``e[i-1]`` -- ambiguous carry, no delta. Refused. Assert the
    # refusal, not the return code: 0 is contractual when preprocessing normalized the body.
    assert _num_scan_nodes(sdfg) == 0


def test_v2_computed_delta_with_scale():
    """``out[i+1] = out[i] + delta[i] * scale[i]`` -- a multi-tasklet body where the delta
    is the product ``delta[i] * scale[i]``."""

    @dace.program
    def scan_scaled(out: dace.float64[N + 1], delta: dace.float64[N], scale: dace.float64[N]):
        for i in range(N):
            out[i + 1] = out[i] + delta[i] * scale[i]

    sdfg = scan_scaled.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1

    n = 14
    rng = np.random.default_rng(7)
    delta = rng.uniform(-1.0, 1.0, size=n)
    scale = rng.uniform(0.5, 1.5, size=n)
    out = np.zeros(n + 1)
    out[0] = -0.5
    expected = out.copy()
    for i in range(n):
        expected[i + 1] = expected[i] + delta[i] * scale[i]
    sdfg(out=out, delta=delta, scale=scale, N=n)
    assert np.allclose(out, expected)


def test_delta_that_is_the_carry_is_a_scaling_recurrence():
    """``out[i+1] = out[i] + out[i]`` has no delta at all -- it is ``out[i+1] = 2*out[i]``.

    A SUM matcher would self-alias here, which is why the scalar path refuses. Read as an affine
    map it is simply ``c == 2, d == 0``, so the affine path lifts it and the answer is EXACT: the
    coefficients are integral, so the blocked product reproduces the sequential doubling bit for
    bit.
    """

    @dace.program
    def self_double(out: dace.float64[N + 1]):
        for i in range(N):
            out[i + 1] = out[i] + out[i]

    sdfg = self_double.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    LiftScans().apply_pass(sdfg, {})
    assert _scan_ops(sdfg) == [ScanOp.AFFINE]

    n = 20
    want = np.zeros(n + 1)
    want[0] = 1.5
    for i in range(n):
        want[i + 1] = want[i] + want[i]
    got = np.zeros(n + 1)
    got[0] = 1.5
    sdfg(out=got, N=n)
    assert np.array_equal(got, want)


def test_multi_state_body_with_empty_wrappers():
    """cloudsc ``pfsqrf`` shape: LoopRegion body has *three* states -- empty pre-state
    (iedge assignment like ``kfdia_plus_1 = kfdia + 1``), the scan body, empty post-state
    (advances the iterator). v1 refused on ``len(blocks) != 1``; the relaxation ignores
    empty wrapper states and drives the match from the single content state.
    """
    sdfg = dace.SDFG("scan_multi_state")
    sdfg.add_array("out", [N + 1], dace.float64)
    sdfg.add_array("delta", [N], dace.float64)
    init = sdfg.add_state("init", is_start_block=True)

    loop = LoopRegion(
        "scan_loop", initialize_expr="i = 0", condition_expr="i < N", update_expr="i = i + 1", loop_var="i"
    )
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge())

    # Three body states: empty pre, content body, empty post -- exactly the cloudsc
    # for_1133 shape (with an iedge assignment on the pre->body edge).
    pre = loop.add_state("pre", is_start_block=True)
    body = loop.add_state("body")
    post = loop.add_state("post")
    loop.add_edge(pre, body, dace.InterstateEdge(assignments={"np1": "(N + 1)"}))
    loop.add_edge(body, post, dace.InterstateEdge())

    rd = body.add_read("out")
    wt = body.add_write("out")
    dd = body.add_read("delta")
    t = body.add_tasklet("add", {"_a", "_d"}, {"_o"}, "_o = _a + _d")
    body.add_edge(rd, None, t, "_a", dace.Memlet(data="out", subset="i"))
    body.add_edge(dd, None, t, "_d", dace.Memlet(data="delta", subset="i"))
    body.add_edge(t, "_o", wt, None, dace.Memlet(data="out", subset="i + 1"))

    sdfg.validate()
    assert _num_loops(sdfg) == 1
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1, "Multi-state body with empty wrappers should match the v1 scan template."
    assert _num_scan_nodes(sdfg) == 1

    n = 16
    rng = np.random.default_rng(11)
    delta = rng.uniform(-1.0, 1.0, size=n)
    out = np.zeros(n + 1)
    out[0] = 0.25
    expected = out.copy()
    for i in range(n):
        expected[i + 1] = expected[i] + delta[i]
    sdfg(out=out, delta=delta, N=n)
    assert np.allclose(out, expected), f"multi-state scan returned {out[:5]}, expected {expected[:5]}"


def test_accepts_two_content_state_body_via_v5_fuser():
    """Two content states joined by a trivial iedge. v5's body-local state fuser merges
    them (aliasing same-data AccessNodes so RAW order is preserved), then the matcher
    proceeds. Regression: pre-v5 this stayed sequential (cloudsc ``pfsqrf`` fusion path)."""
    sdfg = dace.SDFG("scan_two_content_states")
    sdfg.add_array("out", [N + 1], dace.float64)
    sdfg.add_array("delta", [N], dace.float64)
    sdfg.add_scalar("_tmp", dace.float64, transient=True)
    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion("loop", initialize_expr="i = 0", condition_expr="i < N", update_expr="i = i + 1", loop_var="i")
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge())
    s1 = loop.add_state("s1", is_start_block=True)
    s2 = loop.add_state("s2")
    loop.add_edge(s1, s2, dace.InterstateEdge())
    # s1 has nodes; s2 also has nodes -- two content states.
    dd = s1.add_read("delta")
    tw = s1.add_write("_tmp")
    s1.add_nedge(dd, tw, dace.Memlet(data="delta", subset="i", other_subset="0"))
    rd = s2.add_read("out")
    rt = s2.add_read("_tmp")
    wt = s2.add_write("out")
    t = s2.add_tasklet("add", {"_a", "_d"}, {"_o"}, "_o = _a + _d")
    s2.add_edge(rd, None, t, "_a", dace.Memlet(data="out", subset="i"))
    s2.add_edge(rt, None, t, "_d", dace.Memlet(data="_tmp", subset="0"))
    s2.add_edge(t, "_o", wt, None, dace.Memlet(data="out", subset="i + 1"))
    sdfg.validate()

    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1, f"two-content-state body should fuse + match; got {res}"
    assert _num_scan_nodes(sdfg) == 1


def test_v4_multi_array_independent_scans():
    """Two independent scan recurrences in one loop body:

    * ``a[i+1] = a[i] + delta_a[i]`` -- SUM scan on ``a``
    * ``b[i+1] = b[i] * delta_b[i]`` -- PRODUCT scan on ``b``

    Each with its own carry/delta/op. v4 returns ``len(matches) == 2``; rewrite emits
    two Scan libnodes. cloudsc ``pfsqrf`` = production occurrence (five parallel sums)."""

    @dace.program
    def two_scans(a: dace.float64[N + 1], b: dace.float64[N + 1], da: dace.float64[N], db: dace.float64[N]):
        for i in range(N):
            a[i + 1] = a[i] + da[i]
            b[i + 1] = b[i] * db[i]

    sdfg = two_scans.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 2, f"expected two Scan rewrites; got {res}"
    assert _num_scan_nodes(sdfg) == 2

    n = 16
    rng = np.random.default_rng(404)
    da = rng.uniform(-1.0, 1.0, size=n)
    db = rng.uniform(0.95, 1.05, size=n)
    a = np.zeros(n + 1)
    a[0] = 0.5
    b = np.zeros(n + 1)
    b[0] = 1.0
    ea, eb = a.copy(), b.copy()
    for i in range(n):
        ea[i + 1] = ea[i] + da[i]
        eb[i + 1] = eb[i] * db[i]
    sdfg(a=a, b=b, da=da, db=db, N=n)
    assert np.allclose(a, ea) and np.allclose(b, eb), f"multi-array scan diverged: a={a}, ea={ea}; b={b}, eb={eb}"


def test_v4_five_array_pfsqrf_pattern():
    """cloudsc-faithful five-carry prefix sum: the ``pfsqrf`` inner loop
    (``pfsqif``/``pfsqrf``/``pfsqlf``/``pfsqsf``/``pfcqlng`` carried side-by-side, all
    op = SUM). Matcher returns 5 ``_Scan`` infos; rewrite emits 5 Scan libnodes."""

    @dace.program
    def five_scans(
        s1: dace.float64[N + 1],
        s2: dace.float64[N + 1],
        s3: dace.float64[N + 1],
        s4: dace.float64[N + 1],
        s5: dace.float64[N + 1],
        d1: dace.float64[N],
        d2: dace.float64[N],
        d3: dace.float64[N],
        d4: dace.float64[N],
        d5: dace.float64[N],
    ):
        for i in range(N):
            s1[i + 1] = s1[i] + d1[i]
            s2[i + 1] = s2[i] + d2[i]
            s3[i + 1] = s3[i] + d3[i]
            s4[i + 1] = s4[i] + d4[i]
            s5[i + 1] = s5[i] + d5[i]

    sdfg = five_scans.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 5, f"expected five Scan rewrites for the pfsqrf pattern; got {res}"
    assert _num_scan_nodes(sdfg) == 5

    n = 12
    rng = np.random.default_rng(5050)
    d = [rng.uniform(-1.0, 1.0, size=n) for _ in range(5)]
    s = [np.zeros(n + 1) for _ in range(5)]
    for k, sv in enumerate(s):
        sv[0] = 0.1 * (k + 1)
    es = [sv.copy() for sv in s]
    for k in range(5):
        for i in range(n):
            es[k][i + 1] = es[k][i] + d[k][i]
    sdfg(s1=s[0], s2=s[1], s3=s[2], s4=s[3], s5=s[4], d1=d[0], d2=d[1], d3=d[2], d4=d[3], d5=d[4], N=n)
    for k in range(5):
        assert np.allclose(s[k], es[k]), f"s{k + 1} diverged: {s[k]} vs {es[k]}"


def test_v5_state_fusion_preprocess_unblocks_multi_state_body():
    """Scan body split across two states joined by a trivial iedge (no assignments,
    condition = 1). v5's ``StateFusion`` preprocess inside ``LoopToScan.apply_pass`` fuses
    them; the matcher then sees a single-content-state body. cloudsc ``pfsqrf`` inner loop
    (``for_1134``): ``UnaryOp_1135`` + ``assign_1143_12`` joined this way.
    """
    sdfg = dace.SDFG("scan_two_state_body")
    sdfg.add_array("out", [N + 1], dace.float64)
    sdfg.add_array("delta", [N], dace.float64)
    sdfg.add_scalar("_tmp", dace.float64, transient=True)
    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion("loop", initialize_expr="i = 0", condition_expr="i < N", update_expr="i = i + 1", loop_var="i")
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge())

    # State 1: copy delta[i] into a transient scalar -- StateFusion can fuse this
    # with state 2 because the iedge is trivial and the transient is per-iteration.
    s1 = loop.add_state("compute_tmp", is_start_block=True)
    s2 = loop.add_state("apply")
    loop.add_edge(s1, s2, dace.InterstateEdge())

    dd = s1.add_read("delta")
    tw = s1.add_write("_tmp")
    s1.add_nedge(dd, tw, dace.Memlet(data="delta", subset="i", other_subset="0"))

    rd = s2.add_read("out")
    rt = s2.add_read("_tmp")
    wt = s2.add_write("out")
    t = s2.add_tasklet("scan_step", {"_a", "_d"}, {"_o"}, "_o = _a + _d")
    s2.add_edge(rd, None, t, "_a", dace.Memlet(data="out", subset="i"))
    s2.add_edge(rt, None, t, "_d", dace.Memlet(data="_tmp", subset="0"))
    s2.add_edge(t, "_o", wt, None, dace.Memlet(data="out", subset="i + 1"))
    sdfg.validate()

    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1, (
        f"v5: StateFusion preprocess should fuse the two-state body, then the scan matcher accepts; got {res}"
    )
    assert _num_scan_nodes(sdfg) == 1

    n = 14
    rng = np.random.default_rng(50)
    delta = rng.uniform(-1.0, 1.0, size=n)
    out = np.zeros(n + 1)
    out[0] = 0.3
    expected = out.copy()
    for i in range(n):
        expected[i + 1] = expected[i] + delta[i]
    sdfg(out=out, delta=delta, N=n)
    assert np.allclose(out, expected), f"two-state-body scan diverged: {out} vs {expected}"


def test_v5_multi_write_an_per_carrier_in_fused_body():
    """cloudsc ``pfsqrf`` after v5 fusion: body has TWO write ANs for the same carrier
    ``out`` (from the pre-fuse state-1 and state-2 writes, carried as separate sink
    nodes). ``_find_unique_write_edge`` refuses the multi-write-AN case, so the match
    fails even though the carry is structurally valid. state 1 writes ``out[i]``
    (side-effect), state 2 writes ``out[i+1]`` (scan carry). The matcher must pick the
    scan-carry write (loop-var-indexed subset matching the recurrence) and ignore the
    side-effect write, which lands past the carry: on ``out[i]`` the read would see it,
    and the loop would be no recurrence (``test_a_carry_read_of_this_iterations_write_is_no_scan``).
    """
    sdfg = dace.SDFG("multi_write_an_fused")
    sdfg.add_array("out", [2 * N + 2], dace.float64)
    sdfg.add_array("delta", [N], dace.float64)
    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion("loop", initialize_expr="i = 0", condition_expr="i < N", update_expr="i = i + 1", loop_var="i")
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge())

    s1 = loop.add_state("side_effect", is_start_block=True)
    s2 = loop.add_state("scan_step")
    loop.add_edge(s1, s2, dace.InterstateEdge())

    # State 1: write a side-effect beside the carry (mimics the cloudsc pre-scan compute).
    t1 = s1.add_tasklet("side", {"_d"}, {"_o"}, "_o = _d * 0.5")
    dd = s1.add_read("delta")
    ow1 = s1.add_write("out")
    s1.add_edge(dd, None, t1, "_d", dace.Memlet(data="delta", subset="i"))
    s1.add_edge(t1, "_o", ow1, None, dace.Memlet(data="out", subset="N + 1 + i"))

    # State 2: the scan step. Reads out[i], writes out[i+1].
    rd = s2.add_read("out")
    wt = s2.add_write("out")
    dd2 = s2.add_read("delta")
    t2 = s2.add_tasklet("scan_step", {"_a", "_d"}, {"_o"}, "_o = _a + _d")
    s2.add_edge(rd, None, t2, "_a", dace.Memlet(data="out", subset="i"))
    s2.add_edge(dd2, None, t2, "_d", dace.Memlet(data="delta", subset="i"))
    s2.add_edge(t2, "_o", wt, None, dace.Memlet(data="out", subset="i + 1"))
    sdfg.validate()

    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1, (
        "Multi-write-AN per carrier in the fused body: matcher should pick the scan-"
        f"carry write (out[i+1]) and ignore the side-effect write (out[i]); got {res}"
    )
    assert _num_scan_nodes(sdfg) == 1


def test_a_carry_read_of_this_iterations_write_is_no_scan():
    """``a[i] = x[i]; a[i + 1] = a[i] + y[i]``: the read sees this iteration's own write, not a running value."""

    @dace.program
    def overwritten_carry(a: dace.float64[N], x: dace.float64[N], y: dace.float64[N]):
        for i in range(N - 1):
            a[i] = x[i]
            a[i + 1] = a[i] + y[i]

    sdfg = overwritten_carry.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    assert not LiftScans().apply_pass(sdfg, {})


def test_a_scalar_carry_under_a_branch_is_no_scan():
    """The update and the output sit in one branch: the rewrite would delete the branch's sibling with the loop."""

    @dace.program
    def masked_carry(a: dace.float64[N], m: dace.float64[N], out: dace.float64[N]):
        acc = 0.0
        for i in range(N):
            if m[i] > 0.5:
                acc = acc + a[i]
                out[i] = acc
            else:
                out[i] = -1.0

    sdfg = masked_carry.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    assert not LiftScans(
        lift_counter=False, lift_compaction=False, lift_finite=False, lift_scan=False, lift_residual=True
    ).apply_pass(sdfg, {})


def test_v6_negative_write_offset_scan_with_outer_axis():
    """cloudsc ``for_1134``: 2-D scan ``arr[outer, inner-1] = arr[outer, inner-2] +
    delta[outer, inner]``. Scan-axis write offset NEGATIVE (k_w = -1), carry-read offset
    -2; outer axis loop-invariant. The synthetic frontend version matches today; the
    cloudsc-specific blocker (likely a delta-chain peculiarity) is tracked separately.
    """

    @dace.program
    def neg_offset_scan(arr: dace.float64[5, N + 2], delta: dace.float64[5, N + 2]):
        for j in range(5):
            for i in range(2, N + 2):
                arr[j, i - 1] = arr[j, i - 2] + delta[j, i]

    sdfg = neg_offset_scan.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1, f"k_w = -1 scan with outer axis should match; got {res}"
    assert _num_scan_nodes(sdfg) == 1


KLEV = dace.symbol("KLEV")
KLON = dace.symbol("KLON")


@dace.program
def _pfsqrf_2d_nested(pfsqrf: dace.float64[KLEV, KLON], delta: dace.float64[KLEV, KLON]):
    """The cloudsc ``for_1133`` shape: outer scan over levels ``jk``, inner data-parallel
    column loop ``jl``, prefix-sum recurrence on ``pfsqrf`` along ``jk``."""
    for jk in range(1, KLEV):
        for jl in range(KLON):
            pfsqrf[jk, jl] = pfsqrf[jk - 1, jl] + delta[jk, jl]


def test_cloudsc_for_1133_shape_nested_inner_loopregion():
    """cloudsc ``for_1133``: outer scan over ``jk`` containing an inner data-parallel
    ``jl`` column loop, prefix-sum on ``pfsqrf``. ``_match_all`` descends one level into
    the inner ``LoopRegion`` for the scan-update tasklet; the rewrite emits one ``Scan``
    libnode with ``stride = inner_size`` (residue-class) over a contiguous
    ``[trip, inner_size]`` delta buffer + a ``Map[(i, j)]`` seed-add. Matches oracle.
    """
    import numpy as np

    sdfg = _pfsqrf_2d_nested.to_sdfg(simplify=True)
    # Nested (vector) scan lift is opt-in (the default keeps the inner map -- see
    # the ``lift_nested_scan`` Property); this test exercises the lift path.
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans(lift_nested_scan=True).apply_pass(sdfg, {})
    sdfg.validate()
    assert res is not None and res >= 1, (
        f"LoopToScan should lift the for_1133 prefix-sum shape; got res={res}, scan libnodes={_num_scan_nodes(sdfg)}."
    )
    assert _num_scan_nodes(sdfg) >= 1

    KL, KO = 5, 4
    rng = np.random.default_rng(42)
    p_init = rng.random((KL, KO))
    d = rng.random((KL, KO))
    p_ref = p_init.copy()
    for jk in range(1, KL):
        for jl in range(KO):
            p_ref[jk, jl] = p_ref[jk - 1, jl] + d[jk, jl]
    p_test = p_init.copy()
    sdfg(pfsqrf=p_test, delta=d, KLEV=KL, KLON=KO)
    assert np.allclose(p_test, p_ref), (
        f"Vector-scan rewrite must match the sequential oracle; max diff {np.abs(p_test - p_ref).max()}"
    )


def _build_for_1133_post_l2m_sdfg():
    """Build the post-``LoopToMap`` for_1133 fixture: outer carry
    ``LoopRegion[jk]`` containing a single state with the inner column
    ``Map[jl]`` that ``LoopToMap`` has already lifted."""
    from dace.transformation.interstate.loop_to_map import LoopToMap

    sdfg = _pfsqrf_2d_nested.to_sdfg(simplify=True)
    inner = next(r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable == "jl")
    xform = LoopToMap()
    xform.loop = inner
    xform.expr_index = 0
    assert xform.can_be_applied(inner.parent_graph, 0, sdfg, permissive=False), (
        "inner jl-loop must be parallel for this test fixture"
    )
    xform.apply(inner.parent_graph, sdfg)
    sdfg.validate()
    return sdfg


def _for_1133_oracle(klev, klon, p_init, d):
    """Sequential oracle for the for_1133 prefix sum."""
    expected = p_init.copy()
    for jk in range(1, klev):
        for jl in range(klon):
            expected[jk, jl] = expected[jk - 1, jl] + d[jk, jl]
    return expected


def test_cloudsc_for_1133_detection_off_keeps_post_l2m_shape():
    """With ``interchange_carry_with_map=False`` (the default), ``LoopToScan``
    must NOT touch the post-L2M shape: the outer carry ``LoopRegion`` and the
    inner parallel ``Map`` stay in place, and no Scan libnode is emitted.
    Numerics still match (the SDFG just executes the original nested loop)."""
    import numpy as np

    sdfg = _build_for_1133_post_l2m_sdfg()
    LiftPreprocess().apply_pass(sdfg, {})
    LiftScans(
        lift_counter=False,
        lift_compaction=False,
        lift_finite=False,
        lift_scan=False,
        lift_residual=True,
        interchange_carry_with_map=False,
    ).apply_pass(sdfg, {})
    sdfg.validate()
    n_loops = sum(1 for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion))
    n_maps = sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.sdfg.nodes.MapEntry))
    assert n_loops == 1, f"outer carry LoopRegion must be preserved when knob is off; got {n_loops} LoopRegions"
    assert n_maps == 1, f"inner parallel Map must be preserved when knob is off; got {n_maps} MapEntries"
    assert _num_scan_nodes(sdfg) == 0, "no Scan libnode must be emitted when knob is off"

    KL, KO = 6, 4
    rng = np.random.default_rng(1133)
    p_init = rng.standard_normal((KL, KO))
    d = rng.standard_normal((KL, KO))
    p_ref = _for_1133_oracle(KL, KO, p_init, d)
    p_got = p_init.copy()
    sdfg(pfsqrf=p_got, delta=d.copy(), KLEV=KL, KLON=KO)
    assert np.allclose(p_got, p_ref), (
        f"post-L2M execution must match the oracle even without the interchange; max diff {np.abs(p_got - p_ref).max()}"
    )


def test_cloudsc_for_1133_detection_on_interchanges_to_map_over_scan():
    """``interchange_carry_with_map=True``: interchange by relocation -- the outer carry
    ``LoopRegion[jk]`` moves from the top SDFG INTO the NestedSDFG inside the parallel
    ``Map[jl]``. Each Map thread runs its own sequential ``for jk`` reading/writing
    ``pfsqrf``/``delta`` straight from global memory -- no buffers, no Scan libnode, no
    copies.

    Post-conditions:
      * 0 LoopRegions in the top SDFG (carry now one level down).
      * exactly 1 MapEntry (the interchanged parallel axis).
      * 0 Scan libnodes.
      * 0 transients introduced by the rewrite.
      * exactly 1 LoopRegion inside the Map-body NSDFG, with the original carry var.
      * numeric match vs the sequential oracle.
    """
    import numpy as np

    sdfg = _build_for_1133_post_l2m_sdfg()
    LiftPreprocess().apply_pass(sdfg, {})
    LiftScans(
        lift_counter=False,
        lift_compaction=False,
        lift_finite=False,
        lift_scan=False,
        lift_residual=True,
        interchange_carry_with_map=True,
    ).apply_pass(sdfg, {})
    sdfg.validate()
    n_loops_top = sum(1 for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion))
    n_maps = sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.sdfg.nodes.MapEntry))
    assert n_loops_top == 0, f"outer carry LoopRegion must be gone from the top SDFG; got {n_loops_top}"
    assert n_maps == 1, f"exactly one MapEntry (the interchanged parallel axis) must remain; got {n_maps}"
    assert _num_scan_nodes(sdfg) == 1 or _num_scan_nodes(sdfg) == 0
    assert _num_scan_nodes(sdfg) == 0, (
        f"NO Scan libnode must be emitted by the buffer-free interchange path; got {_num_scan_nodes(sdfg)}"
    )
    # No interchange-introduced buffers anywhere in the SDFG.
    bad_transients = [
        (sd.name, name)
        for sd in sdfg.all_sdfgs_recursive()
        for name, desc in sd.arrays.items()
        if getattr(desc, "transient", False) and name.startswith("_interchange_")
    ]
    assert not bad_transients, f"no per-column buffer must be introduced; got {bad_transients}"
    # Inner sequential LoopRegion must now live inside the Map-body NSDFG.
    inner_loops = []
    for sd in sdfg.all_sdfgs_recursive():
        if sd is sdfg:
            continue
        inner_loops += [n for n in sd.all_control_flow_regions() if isinstance(n, LoopRegion)]
    assert len(inner_loops) == 1, f"exactly one inner LoopRegion (sequential carry) expected; got {len(inner_loops)}"

    KL, KO = 6, 4
    rng = np.random.default_rng(1133)
    p_init = rng.standard_normal((KL, KO))
    d = rng.standard_normal((KL, KO))
    p_ref = _for_1133_oracle(KL, KO, p_init, d)
    p_got = p_init.copy()
    sdfg(pfsqrf=p_got, delta=d.copy(), KLEV=KL, KLON=KO)
    assert np.allclose(p_got, p_ref), (
        f"interchange (buffer-free) must match the oracle; max diff {np.abs(p_got - p_ref).max()}"
    )


def test_for_1133_interchange_exposes_a_scan_in_the_same_family_call():
    """The residual interchange hands its relocated carry to the following general round."""
    sdfg = _build_for_1133_post_l2m_sdfg()
    LiftPreprocess().apply_pass(sdfg, {})
    result = LiftScans(
        lift_counter=False,
        lift_compaction=False,
        lift_finite=False,
        lift_residual=True,
        interchange_carry_with_map=True,
    ).apply_pass(sdfg, {})
    sdfg.validate()

    assert result == 2
    assert _num_scan_nodes(sdfg) == 1

    rng = np.random.default_rng(1133)
    initial = rng.standard_normal((6, 4))
    delta = rng.standard_normal((6, 4))
    expected = _for_1133_oracle(6, 4, initial, delta)
    actual = initial.copy()
    sdfg(pfsqrf=actual, delta=delta.copy(), KLEV=6, KLON=4)
    np.testing.assert_allclose(actual, expected)


def test_cloudsc_for_1133_shape_after_inner_l2m():
    """Original blocker test, historical name. Calls ``LoopToScan()`` with the knob
    opted in -- previously the default refused this (xfail-strict); the interchange path
    now lifts it (no Scan libnode; the carry loop relocates into the per-thread NSDFG).
    """
    sdfg = _build_for_1133_post_l2m_sdfg()
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans(
        lift_counter=False,
        lift_compaction=False,
        lift_finite=False,
        lift_scan=False,
        lift_residual=True,
        interchange_carry_with_map=True,
    ).apply_pass(sdfg, {})
    sdfg.validate()
    assert res is not None and res >= 1, (
        f"LoopToScan should lift the for_1133 prefix-sum shape once the inner column loop is a Map; got res={res}."
    )
    # The buffer-free interchange path emits 0 Scan libnodes.
    assert _num_scan_nodes(sdfg) == 0


# Reproducer: Fix stale symbol_mapping entry in LoopToScan carry/map interchange (f9e337cfc9)
def test_cloudsc_for_1133_interchange_survives_symbol_mapping_alias():
    """``nsdfg.symbol_mapping`` binds the carry axis by whatever inner key's VALUE names
    the outer loop variable -- the key itself need not equal the outer name. Alias the
    NestedSDFG's local carry symbol away from ``jk`` (key ``jk_alias`` -> value ``jk``,
    same shape as a compiler-generated rename) and check the interchange still finds and
    fully removes the binding, instead of deleting by a guessed key and leaving the old
    one stale."""
    import numpy as np

    sdfg = _build_for_1133_post_l2m_sdfg()
    LiftPreprocess().apply_pass(sdfg, {})
    nsdfg_node = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.sdfg.nodes.NestedSDFG))
    assert "jk" in nsdfg_node.symbol_mapping, "fixture must bind the carry axis by name jk before aliasing it"
    nsdfg_node.symbol_mapping["jk_alias"] = nsdfg_node.symbol_mapping.pop("jk")
    nsdfg_node.sdfg.replace("jk", "jk_alias")

    res = LiftScans(
        lift_counter=False,
        lift_compaction=False,
        lift_finite=False,
        lift_scan=False,
        lift_residual=True,
        interchange_carry_with_map=True,
    ).apply_pass(sdfg, {})
    sdfg.validate()
    assert res is not None and res >= 1

    # Structural: no leftover binding under EITHER the alias key or the outer name, on
    # every NestedSDFG in the rewritten graph.
    for n, _ in sdfg.all_nodes_recursive():
        if isinstance(n, dace.sdfg.nodes.NestedSDFG):
            assert "jk_alias" not in n.symbol_mapping, "stale alias key must not survive the rewrite"
            assert "jk" not in n.symbol_mapping, "carry axis is now the inner loop var, not a symbol_mapping entry"
    # arglist() walks every symbol_mapping value; a stale entry pointing at the removed
    # outer symbol used to raise KeyError('jk') here.
    assert set(sdfg.arglist().keys()) == {"delta", "pfsqrf", "KLEV", "KLON"}

    KL, KO = 6, 4
    rng = np.random.default_rng(1133)
    p_init = rng.standard_normal((KL, KO))
    d = rng.standard_normal((KL, KO))
    p_ref = _for_1133_oracle(KL, KO, p_init, d)
    p_got = p_init.copy()
    sdfg(pfsqrf=p_got, delta=d.copy(), KLEV=KL, KLON=KO)
    assert np.allclose(p_got, p_ref), (
        f"aliased-key interchange must still match the oracle; max diff {np.abs(p_got - p_ref).max()}"
    )


# Refusal-mode probes for the cloudsc pfsqXf shapes. Each exercises ONE failure gate
# in ``LoopToScan._match_all`` that the cloudsc-actual bodies trip. Marked
# ``xfail(strict=True)`` -> when the matcher is extended the test XPASSes and forces
# removing the marker, locking in the extension.


def test_outer_body_with_extra_content_state_alongside_inner_loop():
    """Outer scan ``jk`` body has both the inner column loop AND a separate state
    preparing a transient slice (cloudsc frontend materializes per-iter slices in their
    own state). The extra state writes only a transient (``tmp``), so the matcher accepts
    once descent tolerates extra content states."""
    KLEV, KLON = (dace.symbol(s) for s in ["KLEV", "KLON"])
    import numpy as _np

    @dace.program
    def with_slice_state(arr: dace.float64[KLEV, KLON], delta: dace.float64[KLEV, KLON]):
        for jk in range(1, KLEV):
            # Transient row-slice: lives only across this jk iteration.
            tmp = _np.empty(KLON, dtype=_np.float64)
            for jl in range(KLON):
                tmp[jl] = delta[jk, jl] * 2.0
            for jl in range(KLON):
                arr[jk, jl] = arr[jk - 1, jl] + tmp[jl]

    sdfg = with_slice_state.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans(lift_nested_scan=True).apply_pass(sdfg, {})
    sdfg.validate()
    assert res is not None and res >= 1, (
        f"LoopToScan should lift the for_1133 shape even with extra body states; got "
        f"res={res}, scan libnodes={_num_scan_nodes(sdfg)}."
    )
    assert _num_scan_nodes(sdfg) >= 1


def test_inner_loop_with_multi_state_body():
    """Inner column loop body has multiple content statements at the Python
    level (split into separate frontend states pre-simplify). ``fuse_body_states``
    + the existing transient-chain walk together handle the post-simplify shape.
    Positive lockdown: confirms the matcher accepts the multi-statement inner."""
    KLEV, KLON = (dace.symbol(s) for s in ["KLEV", "KLON"])

    @dace.program
    def multi_inner(arr: dace.float64[KLEV, KLON], delta: dace.float64[KLEV, KLON]):
        for jk in range(1, KLEV):
            for jl in range(KLON):
                # Two-statement inner body. The frontend may keep two states.
                tmp_val: dace.float64 = arr[jk - 1, jl] + delta[jk, jl]
                arr[jk, jl] = tmp_val

    sdfg = multi_inner.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans(lift_nested_scan=True).apply_pass(sdfg, {})
    sdfg.validate()
    assert res is not None and res >= 1, (
        f"LoopToScan should lift the shape even when the inner body is multi-state; "
        f"got res={res}, scan libnodes={_num_scan_nodes(sdfg)}."
    )
    assert _num_scan_nodes(sdfg) >= 1


def test_carrier_with_extra_constant_axis_besides_inner_var():
    """3-D carrier where one axis is constant in the loop (e.g. species
    index), one is the outer scan axis (``jk``), one is the inner Map axis
    (``jl``). The cloudsc pfsqXf are scoped per-species; the species index
    is a constant non-scan axis the matcher must accept."""
    KLEV, KLON = (dace.symbol(s) for s in ["KLEV", "KLON"])

    @dace.program
    def per_species(arr: dace.float64[3, KLEV, KLON], delta: dace.float64[3, KLEV, KLON]):
        # Hard-coded species index 1 (the constant non-scan axis).
        for jk in range(1, KLEV):
            for jl in range(KLON):
                arr[1, jk, jl] = arr[1, jk - 1, jl] + delta[1, jk, jl]

    sdfg = per_species.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans(lift_nested_scan=True).apply_pass(sdfg, {})
    sdfg.validate()
    assert res is not None and res >= 1, (
        f"LoopToScan should lift a 3-D carrier with one constant non-scan axis; got "
        f"res={res}, scan libnodes={_num_scan_nodes(sdfg)}."
    )
    assert _num_scan_nodes(sdfg) >= 1


def test_carrier_read_through_two_hop_transient_chain():
    """Synthesize a 2-hop transient slice on the carrier read side. Hard to
    force naturally from the Python frontend; this test uses an explicit
    SDFG-level helper to plant the second-hop transient."""
    KLEV, KLON = (dace.symbol(s) for s in ["KLEV", "KLON"])

    @dace.program
    def two_hop(arr: dace.float64[KLEV, KLON], delta: dace.float64[KLEV, KLON]):
        for jk in range(1, KLEV):
            for jl in range(KLON):
                # The double-slice forces two intermediates: row slice then column dereference
                row = arr[jk - 1, :]
                arr[jk, jl] = row[jl] + delta[jk, jl]

    sdfg = two_hop.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans(lift_nested_scan=True).apply_pass(sdfg, {})
    sdfg.validate()
    assert res is not None and res >= 1, (
        f"LoopToScan should walk through a 2-hop transient slice chain; got "
        f"res={res}, scan libnodes={_num_scan_nodes(sdfg)}."
    )
    assert _num_scan_nodes(sdfg) >= 1


def test_carrier_with_computed_delta_chain():
    """Delta is a computed expression (multiply + add) of two arrays rather than a direct
    single-array read. cloudsc pfsqXf: ``delta = (zqxn2d[i] - zqx0[i]) * zgdph_r``."""
    KLEV = dace.symbol("KLEV")

    @dace.program
    def computed_delta(out: dace.float64[KLEV], a: dace.float64[KLEV], b: dace.float64[KLEV], c: dace.float64[KLEV]):
        for jk in range(1, KLEV):
            out[jk] = out[jk - 1] + (a[jk] - b[jk]) * c[jk]

    sdfg = computed_delta.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res is not None and res >= 1, (
        f"LoopToScan should accept a computed-expression delta; got res={res}, scan libnodes={_num_scan_nodes(sdfg)}."
    )
    assert _num_scan_nodes(sdfg) >= 1


def test_cloudsc_for_1133_shape_reverse_engineered_from_fortran():
    """Mimics the Fortran cloudsc ``DO JK ...`` body producing ``for_1133``: per-level
    slice-copy then per-species accumulation. FaCe-emitted cloudsc SDFG shape -- a
    5-array prefix-sum on (jl, jk) with a computed delta over jm."""
    KLEV, KLON, NCLV = (dace.symbol(s) for s in ["KLEV", "KLON", "NCLV"])

    @dace.program
    def cloudsc_like(
        pfsqif: dace.float64[KLON, KLEV + 1],
        zqxn2d: dace.float64[KLON, NCLV],
        zqx0: dace.float64[KLON, NCLV],
        zgdph_r: dace.float64,
    ):
        for jk in range(1, KLEV + 1):
            # Slice-copy: carry level-1 value forward
            for jl in range(KLON):
                pfsqif[jl, jk] = pfsqif[jl, jk - 1]
            # Per-species accumulation (the actual delta computation)
            for jm in range(NCLV):
                for jl in range(KLON):
                    pfsqif[jl, jk] = pfsqif[jl, jk] + (zqxn2d[jl, jm] - zqx0[jl, jm]) * zgdph_r

    sdfg = cloudsc_like.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans(
        lift_counter=False, lift_compaction=False, lift_finite=False, lift_scan=False, lift_residual=True
    ).apply_pass(sdfg, {})
    sdfg.validate()
    assert res is not None and res >= 1, (
        f"LoopToScan should lift the cloudsc-like for_1133 body shape; got "
        f"res={res}, scan libnodes={_num_scan_nodes(sdfg)}."
    )
    assert _num_scan_nodes(sdfg) >= 1

    klev, klon, nclv = 8, 4, 3
    rng = np.random.default_rng(1133)
    pfsqif = rng.standard_normal((klon, klev + 1))
    zqxn2d = rng.standard_normal((klon, nclv))
    zqx0 = rng.standard_normal((klon, nclv))
    zgdph_r = 0.137
    expected = pfsqif.copy()
    for jk in range(1, klev + 1):
        for jl in range(klon):
            expected[jl, jk] = expected[jl, jk - 1]
        for jm in range(nclv):
            for jl in range(klon):
                expected[jl, jk] = expected[jl, jk] + (zqxn2d[jl, jm] - zqx0[jl, jm]) * zgdph_r
    sdfg(pfsqif=pfsqif, zqxn2d=zqxn2d, zqx0=zqx0, zgdph_r=zgdph_r, KLEV=klev, KLON=klon, NCLV=nclv)
    assert np.allclose(pfsqif, expected), (
        f"Composite-body scan numerics must match the sequential oracle; max diff = {np.abs(pfsqif - expected).max()}"
    )


def test_backward_stride_minus_one_prefix_sum():
    """The cloudsc ``for_1079`` shape: backward iteration with carry on the
    next-higher index. ``jm`` runs from ``NCLV - 1`` down to ``1`` (stride
    -1); ``acc[jm-1] = acc[jm] + delta[jm]`` is a right-to-left prefix sum.
    LoopToScan must accept this by reversing iteration semantics."""

    @dace.program
    def backward_scan(acc: dace.float64[N + 1], delta: dace.float64[N + 1]):
        for jm in range(N, 0, -1):
            acc[jm - 1] = acc[jm] + delta[jm]

    sdfg = backward_scan.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res is not None and res >= 1, (
        f"LoopToScan should accept a backward-stride (-1) prefix sum; got "
        f"res={res}, scan libnodes={_num_scan_nodes(sdfg)}."
    )
    assert _num_scan_nodes(sdfg) >= 1

    n = 16
    rng = np.random.default_rng(1079)
    acc = rng.standard_normal(n + 1)
    delta = rng.standard_normal(n + 1)
    expected = acc.copy()
    for jm in range(n, 0, -1):
        expected[jm - 1] = expected[jm] + delta[jm]
    sdfg(acc=acc, delta=delta, N=n)
    assert np.allclose(acc, expected), (
        f"Backward-stride scan numerics must match the sequential oracle; max diff = {np.abs(acc - expected).max()}"
    )


def test_multi_slot_carrier_is_refused_not_miscompiled():
    """cloudsc ``for_430``: multiple constant-index slots on the SAME carrier in a level
    loop (``zvqx[0/1/2, jk, jl]``). Each slot is an independent prefix recurrence along
    the level axis, but the multi-slot rewrite chains a per-slot ``_rewrite`` over the
    shared loop and fails to capture each slot's external seed (``zvqx[r, 0, jl]``),
    reading an uninitialised buffer -> lift is numerically WRONG (maxdiff ~0.85 vs
    oracle). LoopToScan must REFUSE the multi-slot shape (leave sequential) even with
    ``lift_nested_scan=True``. Guards the silent miscompile: old code lifted (3 Scan
    libnodes) and diverged; correct = no lift + values equal the oracle."""
    KLEV, KLON = (dace.symbol(s) for s in ["KLEV", "KLON"])

    @dace.program
    def multi_slot(zvqx: dace.float64[5, KLEV, KLON], delta: dace.float64[KLEV, KLON]):
        for jk in range(1, KLEV):
            for jl in range(KLON):
                zvqx[0, jk, jl] = zvqx[0, jk - 1, jl] + delta[jk, jl] * 0.1
                zvqx[1, jk, jl] = zvqx[1, jk - 1, jl] + delta[jk, jl] * 0.2
                zvqx[2, jk, jl] = zvqx[2, jk - 1, jl] + delta[jk, jl] * 0.3

    sdfg = multi_slot.to_sdfg(simplify=True)
    # Even with nested-scan lifting enabled, the multi-slot carrier is refused.
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans(lift_nested_scan=True).apply_pass(sdfg, {})
    sdfg.validate()
    assert not res, f"multi-slot carrier must be refused (unsound rewrite), got res={res}"
    assert _num_scan_nodes(sdfg) == 0

    # Numerical correctness: the un-lifted (sequential) SDFG matches the oracle.
    klev, klon = 6, 4
    rng = np.random.default_rng(430)
    zvqx = rng.random((5, klev, klon))
    delta = rng.random((klev, klon))
    ref = zvqx.copy()
    for jk in range(1, klev):
        for jl in range(klon):
            ref[0, jk, jl] = ref[0, jk - 1, jl] + delta[jk, jl] * 0.1
            ref[1, jk, jl] = ref[1, jk - 1, jl] + delta[jk, jl] * 0.2
            ref[2, jk, jl] = ref[2, jk - 1, jl] + delta[jk, jl] * 0.3
    got = zvqx.copy()
    sdfg(zvqx=got, delta=delta, KLEV=klev, KLON=klon)
    assert np.allclose(got[:3], ref[:3]), f"max-diff {np.abs(got[:3] - ref[:3]).max()}"


def test_scan_with_conditional_body_descends_into_if():
    """``out[i+1] = out[i] + delta[i]`` guarded by a mask -- the carry update sits inside
    a ``ConditionalBlock``. LoopToScan must descend into the if/else branches to see the
    recurrence. Verifies structural lift (Scan emitted) AND numeric match, so both the
    matched-branch scan-update and the OTHER branch's carrier writes are handled.
    """

    @dace.program
    def conditional_scan(out: dace.float64[N + 1], delta: dace.float64[N], mask: dace.int32[N]):
        for i in range(N):
            if mask[i] > 0:
                out[i + 1] = out[i] + delta[i]
            else:
                out[i + 1] = out[i]

    sdfg = conditional_scan.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res is not None and res >= 1, (
        f"LoopToScan should lift the conditional scan shape by descending into "
        f"the if/else branches; got res={res}, scan libnodes={_num_scan_nodes(sdfg)}."
    )
    assert _num_scan_nodes(sdfg) >= 1

    n = 16
    rng = np.random.default_rng(99)
    delta = rng.uniform(-1.0, 1.0, size=n)
    mask = rng.integers(0, 2, size=n).astype(np.int32)
    out = np.zeros(n + 1)
    out[0] = 0.5
    expected = out.copy()
    for i in range(n):
        if mask[i] > 0:
            expected[i + 1] = expected[i] + delta[i]
        else:
            expected[i + 1] = expected[i]
    sdfg(out=out, delta=delta, mask=mask, N=n)
    assert np.allclose(out, expected), (
        f"Conditional-carry numerics must match the sequential oracle; got {out}, "
        f"expected {expected}, max-diff {np.abs(out - expected).max()}"
    )


# Scalar-carry prefix scan (TSVC s3112 family).


def test_scalar_carry_inclusive_sum_s3112():
    """``sum=0; for i: sum+=a[i]; b[i]=sum`` -- the canonical scalar-carry shape.
    After the rewrite the loop is gone, replaced by a delta-build Map -> Scan ->
    out-write Map chain. ``b`` matches the running prefix sum of ``a``."""

    @dace.program
    def s3112(a: dace.float64[N], b: dace.float64[N]):
        sum_val = 0.0
        for i in range(N):
            sum_val = sum_val + a[i]
            b[i] = sum_val

    sdfg = s3112.to_sdfg(simplify=True)
    assert _num_loops(sdfg) == 1
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans(
        lift_counter=False, lift_compaction=False, lift_finite=False, lift_scan=False, lift_residual=True
    ).apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1
    assert _num_scan_nodes(sdfg) == 1
    assert _num_loops(sdfg) == 0

    n = 16
    rng = np.random.default_rng(3112)
    a = rng.uniform(-1.0, 1.0, size=n)
    b = np.zeros(n)
    sdfg(a=a, b=b, N=n)
    assert np.allclose(b, np.cumsum(a))


def test_scalar_carry_inclusive_product():
    """Multiplicative variant: ``prod *= a[i]; b[i] = prod``."""

    @dace.program
    def kernel(a: dace.float64[N], b: dace.float64[N]):
        prod = 1.0
        for i in range(N):
            prod = prod * a[i]
            b[i] = prod

    sdfg = kernel.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans(
        lift_counter=False, lift_compaction=False, lift_finite=False, lift_scan=False, lift_residual=True
    ).apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1
    assert _num_scan_nodes(sdfg) == 1

    n = 8
    rng = np.random.default_rng(0)
    a = rng.uniform(0.95, 1.05, size=n)
    b = np.zeros(n)
    sdfg(a=a, b=b, N=n)
    assert np.allclose(b, np.cumprod(a))


def test_scalar_carry_inclusive_max():
    """Max variant: ``m = max(m, a[i]); b[i] = m``. Matcher recognises
    ``max(__acc, __delta)`` as ``ScanOp.MAX``."""

    @dace.program
    def kernel(a: dace.float64[N], b: dace.float64[N]):
        m = -1e300
        for i in range(N):
            m = max(m, a[i])
            b[i] = m

    sdfg = kernel.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans(
        lift_counter=False, lift_compaction=False, lift_finite=False, lift_scan=False, lift_residual=True
    ).apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1
    assert _num_scan_nodes(sdfg) == 1

    n = 12
    rng = np.random.default_rng(7)
    a = rng.uniform(-3.0, 3.0, size=n)
    b = np.zeros(n)
    sdfg(a=a, b=b, N=n)
    assert np.allclose(b, np.maximum.accumulate(a))


def test_scalar_carry_inclusive_min():
    """Min variant: ``m = min(m, a[i]); b[i] = m``."""

    @dace.program
    def kernel(a: dace.float64[N], b: dace.float64[N]):
        m = 1e300
        for i in range(N):
            m = min(m, a[i])
            b[i] = m

    sdfg = kernel.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans(
        lift_counter=False, lift_compaction=False, lift_finite=False, lift_scan=False, lift_residual=True
    ).apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1
    assert _num_scan_nodes(sdfg) == 1

    n = 9
    rng = np.random.default_rng(11)
    a = rng.uniform(-2.0, 2.0, size=n)
    b = np.zeros(n)
    sdfg(a=a, b=b, N=n)
    assert np.allclose(b, np.minimum.accumulate(a))


def test_scalar_carry_refuses_extra_non_prefix_use():
    """``sum+=a[i]; b[i]=sum; c[i]=sum*2.0`` -- the accumulator is read for a
    NON-prefix purpose (the ``c[i]=sum*2.0`` write). Refuse: the matcher
    requires the post-RMW accumulator to feed exactly one per-iter output."""

    @dace.program
    def kernel(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
        sum_val = 0.0
        for i in range(N):
            sum_val = sum_val + a[i]
            b[i] = sum_val
            c[i] = sum_val * 2.0

    sdfg = kernel.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans(
        lift_counter=False, lift_compaction=False, lift_finite=False, lift_scan=False, lift_residual=True
    ).apply_pass(sdfg, {})
    # Refused -- the original loop survives, no Scan emitted.
    assert res is None or res == 0
    assert _num_scan_nodes(sdfg) == 0
    assert _num_loops(sdfg) == 1


def test_scalar_carry_refuses_overwrite_not_rmw():
    """``sum = a[i]; b[i] = sum`` -- the accumulator is OVERWRITTEN each iter,
    not RMW-updated. No recurrence, so no scan; refuse."""

    @dace.program
    def kernel(a: dace.float64[N], b: dace.float64[N]):
        sum_val = 0.0
        for i in range(N):
            sum_val = a[i]
            b[i] = sum_val

    sdfg = kernel.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans(
        lift_counter=False, lift_compaction=False, lift_finite=False, lift_scan=False, lift_residual=True
    ).apply_pass(sdfg, {})
    assert res is None or res == 0
    assert _num_scan_nodes(sdfg) == 0


def test_scalar_carry_acc_used_post_loop_emits_writeback():
    """Scalar accumulator read AFTER the loop (TSVC s319-style: ``b[N-1] = sum_val``):
    the rewrite emits a writeback state copying the last scan-output element into
    ``acc[0]`` so downstream readers see the final running value (matching the
    pre-rewrite sequential post-loop scalar)."""

    @dace.program
    def kernel(a: dace.float64[N], b: dace.float64[N], result: dace.float64[1]):
        sum_val = 0.0
        for i in range(N):
            sum_val = sum_val + a[i]
            b[i] = sum_val
        result[0] = sum_val  # post-loop use forces the writeback

    sdfg = kernel.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans(
        lift_counter=False, lift_compaction=False, lift_finite=False, lift_scan=False, lift_residual=True
    ).apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1
    assert _num_scan_nodes(sdfg) == 1

    n = 10
    rng = np.random.default_rng(319)
    a = rng.uniform(-1.0, 1.0, size=n)
    b = np.zeros(n)
    result = np.zeros(1)
    sdfg(a=a, b=b, result=result, N=n)
    assert np.allclose(b, np.cumsum(a))
    assert np.isclose(result[0], a.sum())


def test_scalar_carry_acc_not_used_post_loop_no_writeback():
    """When the accumulator is NOT read after the loop, the rewrite skips
    the writeback state -- fewer ops, no dead writes."""

    @dace.program
    def kernel(a: dace.float64[N], b: dace.float64[N]):
        sum_val = 0.0
        for i in range(N):
            sum_val = sum_val + a[i]
            b[i] = sum_val

    sdfg = kernel.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans(
        lift_counter=False, lift_compaction=False, lift_finite=False, lift_scan=False, lift_residual=True
    ).apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1
    # Inspect: the rewrite added the scan state, plus whichever staging states its buffers
    # needed. The writeback state name suffix is ``_scan_acc_post`` -- absent here.
    state_labels = {s.label for s in sdfg.states()}
    assert not any("_scan_acc_post" in lbl for lbl in state_labels)


def test_scalar_carry_preserves_iedge_assignments_on_loop_boundary():
    """The rewriter must preserve interstate-edge assignments on the loop's in/out edges
    (symbol bindings the canonicalize pipeline cascades onto loop boundaries).
    Synthesizes a pre-loop iedge assignment and checks it survives.
    """
    import dace

    @dace.program
    def kernel(a: dace.float64[N], b: dace.float64[N]):
        sum_val = 0.0
        for i in range(N):
            sum_val = sum_val + a[i]
            b[i] = sum_val

    sdfg = kernel.to_sdfg(simplify=True)
    # Attach a trivial assignment to the iedge feeding the loop.
    loop = next(
        r for r in sdfg.all_control_flow_regions() if isinstance(r, dace.sdfg.state.LoopRegion) and r.loop_variable
    )
    parent = loop.parent_graph
    in_edges = list(parent.in_edges(loop))
    assert in_edges, "test fixture: loop should have at least one in-edge"
    # Add a marker assignment to the first in-edge.
    in_edges[0].data.assignments["_marker_pre_loop"] = "42"
    loop_label = loop.label

    LiftPreprocess().apply_pass(sdfg, {})
    LiftScans(
        lift_counter=False, lift_compaction=False, lift_finite=False, lift_scan=False, lift_residual=True
    ).apply_pass(sdfg, {})

    # After the rewrite, the marker must still be on an iedge feeding the new head state.
    # The head is found STRUCTURALLY -- the one state of the rewritten chain that is entered
    # from outside it -- not by a label suffix: the chain is only ``build -> scan -> write``
    # when both staging buffers are needed, and a contiguous 1-D delta/output elides the copy
    # states around the libnode, which would leave a name-based lookup asserting on a state
    # the rewrite is entitled not to emit.
    chain = [s for s in sdfg.states() if s.label.startswith(loop_label)]
    assert chain, f"the rewrite should have left states named after {loop_label}"
    heads = [s for s in chain if any(e.src not in chain for e in sdfg.in_edges(s))]
    assert len(heads) == 1, f"expected exactly one entry into the scan chain, got {[s.label for s in heads]}"
    head_in_edges = list(sdfg.in_edges(heads[0]))
    found = any(e.data.assignments.get("_marker_pre_loop") == "42" for e in head_in_edges)
    assert found, "iedge assignment ``_marker_pre_loop=42`` lost during rewrite"


_LS_N = dace.symbol("LS_N")
_LS_K = dace.symbol("LS_K")


@dace.program
def _prefix_scan_with_outside_seed(fall: dace.float64[_LS_N, _LS_K], flux: dace.float64[_LS_N, _LS_K]):
    """Forward prefix scan ``flux[k] = flux[k-1] * 0.9 + fall[k]`` where the
    SEED ``flux[0] = fall[0]`` is initialised in a sibling block of the inner
    ``k`` loop. cloudsc ZPFPLSX sedimentation shape."""
    for i in range(_LS_N):
        flux[i, 0] = fall[i, 0]
        for k in range(1, _LS_K):
            flux[i, k] = flux[i, k - 1] * 0.9 + fall[i, k]


@dace.program
def _backward_recurrence_with_outside_seed(rhs: dace.float64[_LS_N, _LS_K], x: dace.float64[_LS_N, _LS_K]):
    """Backward recurrence ``x[k] = rhs[k] - 0.5 * x[k+1]`` where the seed
    ``x[K-1] = rhs[K-1]`` is initialised in a sibling block of the inner
    ``k`` loop. Mirrors Thomas-solver backward substitution."""
    for i in range(_LS_N):
        x[i, _LS_K - 1] = rhs[i, _LS_K - 1]
        for k in range(_LS_K - 2, -1, -1):
            x[i, k] = rhs[i, k] - 0.5 * x[i, k + 1]


def _scan_libnodes(sdfg: dace.SDFG) -> int:
    """Count ``Scan`` library nodes anywhere in ``sdfg``. ``LoopToScan`` lowers
    each accepted recurrence into one such node."""
    n = 0
    for node, _ in sdfg.all_nodes_recursive():
        if type(node).__name__ == "Scan":
            n += 1
    return n


# Reproducer: fix(loop_to_scan): refuse when carrier has sibling seed write or multi-step read (d896e2c9b4)
def test_refuses_when_carrier_has_sibling_seed_write_forward():
    """``LoopToScan`` must refuse a recurrence whose carrier is also written in a SIBLING
    block (the seed init ``flux[0] = fall[0]`` just before the inner ``for k``
    prefix-scan). Pre-fix: the pass matched the inner ``k`` loop and emitted a ``Scan``;
    codegen built a carry buffer whose seed slot wasn't populated from the sibling write,
    so output diverged from the oracle. Asserts (a) no ``Scan`` libnode, (b) end-to-end
    match vs the sequential oracle."""

    n, k = 7, 8
    sdfg = _prefix_scan_with_outside_seed.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert _scan_libnodes(sdfg) == 0, (
        "LoopToScan must refuse a recurrence whose carrier has a sibling seed write; "
        f"got {_scan_libnodes(sdfg)} Scan libnodes"
    )

    rng = np.random.default_rng(21)
    fall = rng.uniform(0.0, 1.0, (n, k))
    flux = np.zeros((n, k))
    sdfg(fall=fall.copy(), flux=flux, LS_N=n, LS_K=k)

    expected = np.zeros((n, k))
    for ii in range(n):
        expected[ii, 0] = fall[ii, 0]
        for kk in range(1, k):
            expected[ii, kk] = expected[ii, kk - 1] * 0.9 + fall[ii, kk]
    assert np.allclose(flux, expected), f"value mismatch: max diff {np.abs(flux - expected).max():.2e}"


# Reproducer: fix(loop_to_scan): refuse when carrier has sibling seed write or multi-step read (d896e2c9b4)
def test_refuses_when_carrier_has_sibling_seed_write_backward():
    """Forward-case contract on a backward recurrence (Thomas back-substitution).
    ``NormalizeNegativeStride`` rewrites to forward iteration; the matcher sees a coef=-1
    carry-read; the sibling-seed-write check on the original ``x[K-1] = ...`` initialiser
    also covers this."""

    n, k = 4, 6
    sdfg = _backward_recurrence_with_outside_seed.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert _scan_libnodes(sdfg) == 0, (
        f"LoopToScan must refuse the backward recurrence with outside seed; got {_scan_libnodes(sdfg)} Scan libnodes"
    )

    rng = np.random.default_rng(31)
    rhs = rng.standard_normal((n, k))
    x = np.zeros((n, k))
    sdfg(rhs=rhs.copy(), x=x, LS_N=n, LS_K=k)

    expected = np.zeros((n, k))
    for ii in range(n):
        expected[ii, k - 1] = rhs[ii, k - 1]
        for kk in range(k - 2, -1, -1):
            expected[ii, kk] = rhs[ii, kk] - 0.5 * expected[ii, kk + 1]
    assert np.allclose(x, expected), f"value mismatch: max diff {np.abs(x - expected).max():.2e}"


@dace.program
def _prefix_scan_with_in_kernel_1d_seed(a: dace.float64[N], x: dace.float64[N]):
    """Forward FLAT 1-D prefix sum ``a[i] = a[i-1] + x[i]`` whose seed ``a[0] = x[0]`` is
    set in a sibling block (TSVC ``fission_dep_then_indep`` after ``LoopFission`` isolates
    the carried body). This lifts (vs the per-row 2-D seed shapes): the seed-add reads
    ``a[0]`` straight from the live array; the scan writes only ``a[1..]``, never the seed
    slot."""
    a[0] = x[0]
    for i in range(1, N):
        a[i] = a[i - 1] + x[i]


@dace.program
def _stride2_prefix_scan_with_in_kernel_1d_seed(a: dace.float64[N], x: dace.float64[N]):
    """Stride-2 sibling of the above (``a[i] = a[i-2] + x[i]``, seeds ``a[0]``,
    ``a[1]``; TSVC ``fission_dep_const_offset``). Two residue-class scans; the
    two seed slots are again read live and never overwritten."""
    a[0] = x[0]
    a[1] = x[1]
    for i in range(2, N):
        a[i] = a[i - 2] + x[i]


@pytest.mark.parametrize(
    "prog,seed_len", [(_prefix_scan_with_in_kernel_1d_seed, 1), (_stride2_prefix_scan_with_in_kernel_1d_seed, 2)]
)
# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_lifts_forward_flat_1d_scan_with_in_kernel_seed(prog, seed_len):
    """A forward FLAT 1-D scan whose seed is written in a sibling block DOES lift
    (contrast the refused per-row 2-D seed shapes): the flat seed-add reads the
    untouched seed slot from the live array. Asserts a single Scan libnode (the
    stride-``seed_len`` residue classes are encoded in one Scan's ``stride``) and
    end-to-end numeric match vs the sequential oracle."""

    sdfg = prog.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert _scan_libnodes(sdfg) == 1, f"expected one (stride-{seed_len}) Scan libnode, got {_scan_libnodes(sdfg)}"

    n = 16
    rng = np.random.default_rng(7)
    x = rng.standard_normal(n)
    a = np.zeros(n)
    expected = np.zeros(n)
    for s in range(seed_len):
        expected[s] = x[s]
    for i in range(seed_len, n):
        expected[i] = expected[i - seed_len] + x[i]
    sdfg(a=a, x=x.copy(), N=n)
    assert np.allclose(a, expected), f"value mismatch: max diff {np.abs(a - expected).max():.2e}"


@dace.program
def _two_step_descending_recurrence(a: dace.float64[_LS_N], b: dace.float64[_LS_N]):
    """``b[i] = 0.5 * b[i+1] + 0.25 * b[i+2] + a[i]`` -- two-deep loop-carried
    descending recurrence. The matcher accepts the 1-step ``b[i+1]`` carry
    but the body ALSO reads ``b[i+2]`` directly; that second read isn't
    routed through the scan's carry buffer and reads the wrong value once
    iterations are reordered."""
    for i in range(_LS_N - 3, -1, -1):
        b[i] = 0.5 * b[i + 1] + 0.25 * b[i + 2] + a[i]


# Reproducer: fix(loop_to_scan): refuse when carrier has sibling seed write or multi-step read (d896e2c9b4)
def test_refuses_multi_step_recurrence_with_multiple_carrier_reads():
    """``LoopToScan`` must refuse a recurrence where the carrier is read at
    more than one offset (multi-step dependency). The scan rewrite emits a
    single 1-step carry buffer; a second read of the carrier at a different
    subset stays as a direct array load and sees the wrong value once the
    scan reorders iterations."""

    n = 21
    sdfg = _two_step_descending_recurrence.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert _scan_libnodes(sdfg) == 0, (
        f"LoopToScan must refuse a 2-step recurrence; got {_scan_libnodes(sdfg)} Scan libnodes"
    )

    rng = np.random.default_rng(7)
    a = rng.standard_normal(n)
    b = np.zeros(n)
    b[n - 1] = 1.0
    b[n - 2] = 0.7
    sdfg(a=a.copy(), b=b, LS_N=n)
    expected = np.zeros(n)
    expected[n - 1] = 1.0
    expected[n - 2] = 0.7
    for i in range(n - 3, -1, -1):
        expected[i] = 0.5 * expected[i + 1] + 0.25 * expected[i + 2] + a[i]
    assert np.allclose(b, expected), f"value mismatch: max diff {np.abs(b - expected).max():.2e}"


# Reproducer: fix(canonicalize): slices 2.4b-B + 2.4b-C for s252/s254/s255/s1251.b (80dcd5d093)
def test_fuse_body_states_refuses_carry_through_state_boundary():
    """``fuse_body_states`` must NOT merge two adjacent body states when the first reads
    a scalar the second writes (TSVC s252: ``a[i] = s + t`` in state 1 then ``t = s`` in
    state 2). The iedge orders the carry read before its write; collapsing removes that
    ordering, so codegen schedules ``t = s`` before ``s + t`` and the add sees the NEW
    ``t`` -- carrier RAW order lost. Fix: delegate the safety check to
    ``StateFusionExtended.can_be_applied`` (cross-state RAW/WAW hazards); slice 2.4b-B.
    Pinned with the real s252 kernel, verified end-to-end.
    """
    from dace.transformation.passes.canonicalize.pipeline import canonicalize
    from tests.corpus.tsvc.tsvc import s252_d_single

    sdfg = s252_d_single.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()

    n = 32
    rng = np.random.default_rng(252)
    a0 = rng.random(n)
    b = rng.random(n)
    c = rng.random(n)
    a_exp = a0.copy()
    t = 0.0
    for i in range(n):
        s = b[i] * c[i]
        a_exp[i] = s + t
        t = s

    sa = a0.copy()
    sdfg(a=sa, b=b.copy(), c=c.copy(), LEN_1D=n)
    assert np.allclose(sa, a_exp), (
        "s252 carry broke after canonicalize: ``_fuse_body_states`` must "
        "refuse the body merge when the inter-state edge orders a carrier "
        "read before its write"
    )


@dace.program
def nested_scan_parallel_inner(aa: dace.float64[N, N], bb: dace.float64[N, N]):
    # j carries the recurrence (outer), i is the data-parallel inner axis -- the
    # shape MinimizeAccessStrides produces by moving the unit-stride axis inner.
    for j in range(1, N):
        for i in range(N):
            aa[j, i] = aa[j - 1, i] + bb[j, i]


def test_nested_scan_keeps_map_inside_by_default():
    """Default (``lift_nested_scan=False``): a carry loop wrapping a DOALL inner
    loop is NOT lifted -- it stays a sequential loop + (later) parallel map, so
    no ``Scan`` libnode is emitted. Running the un-lifted SDFG still matches."""
    sdfg = nested_scan_parallel_inner.to_sdfg(simplify=True)
    rng = np.random.default_rng(1)
    aa0 = rng.standard_normal((16, 16))
    bb = rng.standard_normal((16, 16))
    ref = aa0.copy()
    sdfg(aa=ref, bb=bb.copy(), N=16)

    LiftPreprocess().apply_pass(sdfg, {})
    LiftScans().apply_pass(sdfg, {})
    assert _num_scan_nodes(sdfg) == 0, (
        "the carry loop wrapping a parallelizable inner loop must NOT be lifted by default (keep the map inside)"
    )
    got = aa0.copy()
    sdfg(aa=got, bb=bb.copy(), N=16)
    assert np.allclose(got, ref)


def test_nested_scan_lifts_with_knob():
    """``lift_nested_scan=True``: the vector scan is still lifted (a ``Scan``
    libnode with a Map over the inner axis)."""
    sdfg = nested_scan_parallel_inner.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans(lift_nested_scan=True).apply_pass(sdfg, {})
    assert res, "lift_nested_scan=True should lift the vector scan"
    assert _num_scan_nodes(sdfg) >= 1, "a Scan libnode is emitted when the knob opts in"


N_SS = dace.symbol("N_SS")
K_SS = dace.symbol("K_SS")


@dace.program
def _symbolic_stride_scan(a: dace.float64[N_SS], x: dace.float64[N_SS]):
    """Symbolic-stride prefix sum ``a[i] = a[i-K] + x[i]`` (TSVC-2.5
    ``scan_strided_sym``). ``K`` is a runtime symbol of unknown sign; the caller
    seeds ``a[0..K-1]``."""
    for i in range(K_SS, N_SS):
        a[i] = a[i - K_SS] + x[i]


# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_symbolic_stride_scan_specializes_if_scan_else_seq():
    """Recurrence with SYMBOLIC stride ``K`` (compile-time unknown sign) lifts to a
    residue-class ``Scan`` under an ``if K >= 1: scan else: sequential`` specialization.
    The decomposition into ``K`` independent prefix scans is valid only for ``K >= 1``;
    a violating value must degrade to the original loop -- hence the conditional."""
    sdfg = _symbolic_stride_scan.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    LiftScans().apply_pass(sdfg, {})
    sdfg.validate()

    cbs = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert len(cbs) == 1, f"expected exactly one specialization conditional, got {len(cbs)}"
    (cond, par_region), (else_cond, seq_region) = cbs[0].branches
    assert cond is not None and else_cond is None, "branches must be (K >= 1 -> scan, else -> sequential)"
    assert "K_SS" in cond.as_string and ">= 1" in cond.as_string, f"guard must be K >= 1: {cond.as_string!r}"
    # True branch: the residue-class Scan pipeline. Else branch: the original loop, which knows ``K < 1``.
    assert _num_scan_nodes(par_region) == 1, "the K >= 1 branch must hold exactly one residue-class Scan libnode"
    assert _num_scan_nodes(seq_region) == 0, "the else branch must keep the sequential loop (no Scan)"
    seq_loops = [
        r for r in seq_region.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion) and r.loop_variable
    ]
    # Not pinned: the failed guard, a fact in the else branch, is what keeps LoopToScan from specializing it again,
    # and the K <= 0 read-ahead stays open to BreakAntiDependence
    assert seq_loops and not any(l.pinned_by for l in seq_loops)
    LiftScans().apply_pass(sdfg, {})
    assert len([n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]) == 1, (
        "the fallback must not be specialized again"
    )


@pytest.mark.parametrize("k", [0, 1, 2, 3, 5])
# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_symbolic_stride_scan_value_exact(k):
    """Bit-exact vs the sequential recurrence for several strides -- including the
    degenerate ``K = 0`` that must take the sequential else-branch (a residue-class
    scan with stride 0 is undefined; the fallback computes ``a[i] += x[i]``)."""
    sdfg = _symbolic_stride_scan.to_sdfg(simplify=True)
    sdfg.name = f"symbolic_stride_scan_k{k}"
    LiftPreprocess().apply_pass(sdfg, {})
    LiftScans().apply_pass(sdfg, {})

    n = 64
    rng = np.random.default_rng(100 + k)
    a0 = rng.standard_normal(n)
    x = rng.standard_normal(n)
    got = a0.copy()
    sdfg(a=got, x=x, N_SS=n, K_SS=k)

    exp = a0.copy()
    for i in range(k, n):
        exp[i] = exp[i - k] + x[i]
    assert np.allclose(got, exp), f"value mismatch at K={k}: max diff {np.abs(got - exp).max():.2e}"


K_POSITIVE = dace.symbol("K_POSITIVE", positive=True)


@dace.program
def _positive_symbolic_stride_scan(a: dace.float64[N_SS], x: dace.float64[N_SS]):
    for i in range(K_POSITIVE, N_SS):
        a[i] = a[i - K_POSITIVE] + x[i]


@pytest.mark.parametrize("k", [1, 3])
def test_symbolic_stride_positive_by_the_sdfg_facts_lifts_without_a_guard(k):
    """``K >= 1`` is a registry fact, so the residue-class scan needs no runtime specialization."""
    sdfg = _positive_symbolic_stride_scan.to_sdfg(simplify=True)
    sdfg.name = f"positive_symbolic_stride_scan_k{k}"
    LiftPreprocess().apply_pass(sdfg, {})
    assert LiftScans().apply_pass(sdfg, {})
    assert not [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert _num_scan_nodes(sdfg) == 1

    n = 64
    rng = np.random.default_rng(200 + k)
    a0 = rng.standard_normal(n)
    x = rng.standard_normal(n)
    got = a0.copy()
    sdfg(a=got, x=x, N_SS=n, K_POSITIVE=k)
    exp = a0.copy()
    for i in range(k, n):
        exp[i] = exp[i - k] + x[i]
    assert np.allclose(got, exp)


@dace.program
def _forward_shift_half_scan(a: dace.float64[N], b: dace.float64[N]):
    """TSVC ``s173_d_single``: ``a[i + N//2] = a[i] + b[i]`` over ``i in [0, N//2)``.
    The matcher reads this as a residue-class scan of stride ``N//2`` (write minus read
    offset), but the write region ``a[N//2 .. 2*(N//2))`` is DISJOINT from the read region
    ``a[0 .. N//2)`` -- the iteration span equals the stride, so it is unconditionally
    DOALL and the ``stride >= 1`` guard is provably redundant (empty loop when the stride
    is 0). ``N`` is a runtime symbol of unknown value; the caller sizes both arrays ``N``."""
    for i in range(N // 2):
        a[i + (N // 2)] = a[i] + b[i]


# Reproducer: Fix five canonicalization miscompiles and close guarded-parallel fallbacks (ce6403bce4)
def test_forward_shift_half_scan_drops_provable_stride_guard():
    """The s173 forward-shift-by-half shape has a SYMBOLIC apparent stride ``N//2`` whose
    sign is not provably positive, yet the iteration span never exceeds that stride, so the
    loop carries no recurrence and is unconditionally DOALL. The stride guard must be
    discharged statically: no ``if stride>=1: scan else: seq`` conditional, no pinned
    sequential fallback, and no residue-class ``Scan`` -- the loop becomes a BARE MAP.

    The bare form must be a Map and NOT an unconditional Scan: the proof discharges the
    ``stride <= 0`` case by "the span is then ``<= 0``, so the loop is empty", which is
    vacuous for a Map but not for a Scan, whose runtime aborts on ``stride <= 0`` before
    looking at the element count (see ``test_forward_shift_half_scan_value_exact`` at N=0/1).

    Contrast the true symbolic recurrence ``a[i]=a[i-K]+x[i]``
    (``test_symbolic_stride_scan_specializes_if_scan_else_seq``), where the span CAN exceed
    the stride, the recurrence is real, and the guard correctly STAYS."""
    sdfg = _forward_shift_half_scan.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    LiftScans().apply_pass(sdfg, {})
    sdfg.validate()

    cbs = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert not cbs, f"provable-DOALL guard must be dropped; found {len(cbs)} specialization conditional(s)"
    assert _num_loops(sdfg) == 0, "the sequential loop (and its pinned fallback) must be gone"
    assert _num_scan_nodes(sdfg) == 0, "a bare Map must be emitted, never an unconditional Scan (aborts at stride<=0)"
    maps = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.sdfg.nodes.MapEntry)]
    assert len(maps) == 1, f"expected exactly one unconditional Map, got {len(maps)}"
    pinned = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.pinned_by]
    assert not pinned, "no pinned sequential fallback may survive once the guard is discharged"


@pytest.mark.parametrize("n", [0, 1, 2, 3, 8, 15, 64])
# Reproducer: Fix five canonicalization miscompiles and close guarded-parallel fallbacks (ce6403bce4)
def test_forward_shift_half_scan_value_exact(n):
    """Bit-exact vs the sequential loop across sizes, including the empty ``N=0/1`` cases
    where the discharged stride (``N//2 == 0``) would have failed the ``>= 1`` guard. The
    loop runs zero iterations there, so the bare Map is vacuously correct -- these are the
    cases that make the closure sound, and the ones that ABORT if the bare form is lowered
    to an unconditional residue-class Scan instead of a Map."""
    sdfg = _forward_shift_half_scan.to_sdfg(simplify=True)
    sdfg.name = f"forward_shift_half_scan_n{n}"
    LiftPreprocess().apply_pass(sdfg, {})
    LiftScans().apply_pass(sdfg, {})

    rng = np.random.default_rng(200 + n)
    a0 = rng.standard_normal(max(n, 1))
    b = rng.standard_normal(max(n, 1))
    got = a0.copy()
    sdfg(a=got, b=b, N=n)

    exp = a0.copy()
    for i in range(n // 2):
        exp[i + (n // 2)] = exp[i] + b[i]
    assert np.allclose(got, exp), f"value mismatch at N={n}: max diff {np.abs(got - exp).max():.2e}"


def _carried_writes_in_loops(sdfg, name):
    """Count AccessNodes of ``name`` that are WRITTEN (have an in-edge) inside any
    LoopRegion body -- i.e. a surviving sequential recurrence write."""
    total = 0
    for loop in sdfg.all_control_flow_regions():
        if not (isinstance(loop, LoopRegion) and loop.loop_variable):
            continue
        for st in loop.states():
            total += sum(1 for n in st.data_nodes() if n.data == name and st.in_degree(n) > 0)
    return total


# Reproducer: canon: fix UntileLoops tile-union bound + lift masked / multi-slot scans (9059447368)
def test_masked_conditional_scan_lifts_and_neutralizes_else_branch():
    """Masked prefix scan (TSVC-2.5 ``scan_conditional``): ``if mask[i]>0: out[i] =
    out[i-1] + delta[i] else: out[i] = out[i-1]``. The rewrite folds the masked
    delta into a pre-zeroed buffer + Scan; the else-branch's ``out[i]=out[i-1]``
    hold must be NEUTRALIZED (else the loop stays a live sequential recurrence,
    correct only by redundant recompute). Post-pass: one Scan, no carried ``out``
    write left in the loop body, and bit-exact vs the sequential oracle."""

    @dace.program
    def masked_scan(out: dace.float64[N], delta: dace.float64[N], mask: dace.int64[N]):
        for i in range(1, N):
            if mask[i] > 0:
                out[i] = out[i - 1] + delta[i]
            else:
                out[i] = out[i - 1]

    sdfg = masked_scan.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1, f"expected one masked-scan rewrite; got {res}"
    assert _num_scan_nodes(sdfg) == 1
    # The fix: the loop body no longer carries a write to ``out`` (delta-build
    # only). ``out`` is written solely by the post-loop seed-add Map.
    assert _carried_writes_in_loops(sdfg, "out") == 0, "else-branch recurrence write to `out` was not neutralized"

    n = 32
    rng = np.random.default_rng(7)
    delta = rng.standard_normal(n)
    mask = (rng.standard_normal(n) > 0.0).astype(np.int64)
    out = rng.standard_normal(n)
    exp = out.copy()
    for i in range(1, n):
        exp[i] = exp[i - 1] + (delta[i] if mask[i] > 0 else 0.0)
    sdfg(out=out, delta=delta, mask=mask, N=n)
    assert np.allclose(out, exp), f"masked scan diverged: max diff {np.abs(out - exp).max():.2e}"


@pytest.mark.parametrize("op", ["min", "max"])
def test_a_guarded_running_min_ignores_skipped_elements_instead_of_folding_zero(op):
    """Masked running min/max (min/max variant of ``test_masked_conditional_scan_lifts_and_
    neutralizes_else_branch``): ``if mask[i]>0: out[i] = min(out[i-1], delta[i]) else:
    out[i] = out[i-1]``. A skipped iteration must contribute the op identity (+inf for
    min, -inf for max), never 0 -- folding 0 clamps an all-positive running min to 0
    forever after the first masked-out element (the bug this test pins).

    Integer carriers are not covered: ``LoopToScan`` does not match a min/max scan over
    an int64 carrier at all, masked or not (a separate, pre-existing frontend/matcher
    shape limitation unrelated to this bug -- verified on both origin/extended and this
    fix, plain unmasked ``out[i+1] = min(out[i], delta[i])`` over int64 also refuses)."""

    if op == "min":

        @dace.program
        def masked_scan(out: dace.float64[N], delta: dace.float64[N], mask: dace.int64[N]):
            for i in range(1, N):
                if mask[i] > 0:
                    out[i] = min(out[i - 1], delta[i])
                else:
                    out[i] = out[i - 1]
    else:

        @dace.program
        def masked_scan(out: dace.float64[N], delta: dace.float64[N], mask: dace.int64[N]):
            for i in range(1, N):
                if mask[i] > 0:
                    out[i] = max(out[i - 1], delta[i])
                else:
                    out[i] = out[i - 1]

    sdfg = masked_scan.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1, f"expected one masked min/max scan rewrite; got {res}"
    assert _scan_ops(sdfg) == [ScanOp.MIN if op == "min" else ScanOp.MAX]

    n = 32
    rng = np.random.default_rng(7)
    mask = (rng.standard_normal(n) > 0.0).astype(np.int64)
    mask[0] = 1  # seed iteration always active
    if op == "min":
        # All-positive data: a correct running min never sees 0, so folding the masked
        # slot to 0 instead of +inf is visible as an incorrect downward clamp.
        delta = rng.uniform(0.1, 5.0, size=n)
        out = rng.uniform(0.1, 5.0, size=n)
        out[0] = delta.max() + 1.0
    else:
        # All-negative data: a correct running max never sees 0, so folding the masked
        # slot to 0 instead of -inf is visible as an incorrect upward clamp.
        delta = rng.uniform(-5.0, -0.1, size=n)
        out = rng.uniform(-5.0, -0.1, size=n)
        out[0] = delta.min() - 1.0

    exp = out.copy()
    fold = min if op == "min" else max
    for i in range(1, n):
        exp[i] = fold(exp[i - 1], delta[i]) if mask[i] > 0 else exp[i - 1]
    sdfg(out=out, delta=delta, mask=mask, N=n)
    np.testing.assert_allclose(out, exp, err_msg="masked min/max scan folded a skipped element to 0")


def test_masked_scan_with_a_non_hold_sibling_is_refused():
    """The sibling branch here writes a value of its OWN (``out[i] = delta[i]``), not a
    hold of the carrier. The masked rewrite zero-fills the delta buffer for skipped
    iterations and drops the sibling's write, which reproduces a hold and nothing else --
    so lifting this shape would silently discard the sibling's value and run the scan's
    running sum through iterations that never had one. Refusing is the only sound answer.

    The shape is the ``[0,K)`` half of an index-set-split hybrid-sparse loop, where the
    segment's clamped ``i < min(K, N)`` bound leaves the ``i < K`` guard standing.
    """

    @dace.program
    def masked_non_hold(out: dace.float64[N], delta: dace.float64[N], mask: dace.int64[N]):
        for i in range(1, N):
            if mask[i] > 0:
                out[i] = out[i - 1] + delta[i]
            else:
                out[i] = delta[i]

    sdfg = masked_non_hold.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert not res, f"a non-hold sibling must refuse the lift; got {res} rewrites"
    assert _num_scan_nodes(sdfg) == 0
    assert _num_loops(sdfg) == 1, "the loop must survive as the sequential recurrence"

    n = 32
    rng = np.random.default_rng(11)
    delta = rng.standard_normal(n)
    mask = (rng.standard_normal(n) > 0.0).astype(np.int64)
    out = rng.standard_normal(n)
    exp = out.copy()
    for i in range(1, n):
        exp[i] = exp[i - 1] + delta[i] if mask[i] > 0 else delta[i]
    sdfg(out=out, delta=delta, mask=mask, N=n)
    assert np.allclose(out, exp), f"refused masked scan diverged: max diff {np.abs(out - exp).max():.2e}"


# Reproducer: canon: fix UntileLoops tile-union bound + lift masked / multi-slot scans (9059447368)
def test_multi_slot_same_array_five_carries():
    """Five INDEPENDENT prefix sums carried in one loop body writing distinct
    constant slots of ONE array (TSVC-2.5 ``scan_multi_5carry`` / cloudsc
    ``pfsqrf`` flat shape): ``acc[r, i] = acc[r, i-1] + delta[r, i]`` for
    ``r=0..4``. Lifts to ONE five-chain Scan libnode via the dedicated multi-slot
    rewrite -- five independent carries in a single OpenMP region, each slot's
    pre-loop seed on its own ``_scan_init`` connector so no seed-add Map survives
    -- bit-exact vs the sequential oracle."""

    @dace.program
    def multi_slot(acc: dace.float64[5, N], delta: dace.float64[5, N]):
        for i in range(1, N):
            acc[0, i] = acc[0, i - 1] + delta[0, i]
            acc[1, i] = acc[1, i - 1] + delta[1, i]
            acc[2, i] = acc[2, i - 1] + delta[2, i]
            acc[3, i] = acc[3, i - 1] + delta[3, i]
            acc[4, i] = acc[4, i - 1] + delta[4, i]

    sdfg = multi_slot.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    res = LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert res == 1, f"expected one multi-slot loop rewrite; got {res}"
    assert _num_scan_nodes(sdfg) == 1, f"expected ONE fused Scan libnode; got {_num_scan_nodes(sdfg)}"
    scan = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Scan))
    assert scan.chains == 5, f"expected five scan chains on the fused libnode; got {scan.chains}"
    for c in range(5):
        assert in_connector(c) in scan.in_connectors, f"chain {c} input connector missing"
        assert out_connector(c) in scan.out_connectors, f"chain {c} output connector missing"
        assert init_connector(c) in scan.in_connectors, f"chain {c} seed rides no init connector"
    assert _carried_writes_in_loops(sdfg, "acc") == 0, "a per-slot recurrence write to `acc` survived"

    # The point of the fusion: ONE fork/join and ONE ``omp scan`` directive carrying
    # all five accumulators, not five regions with five rounds of intermediate traffic.
    src = "\n".join(c.clean_code for c in sdfg.generate_code())
    n_parallel = len(re.findall(r"#\s*pragma\s+omp\s+parallel", src))
    assert n_parallel == 1, f"expected ONE parallel region; got {n_parallel}\n{src}"
    scan_pragmas = re.findall(r"#\s*pragma\s+omp\s+scan\s+inclusive\(([^)]*)\)", src)
    assert len(scan_pragmas) == 1, f"expected ONE omp scan directive; got {len(scan_pragmas)}"
    assert len(scan_pragmas[0].split(",")) == 5, f"expected five inscan list items; got {scan_pragmas[0]!r}"

    n = 24
    rng = np.random.default_rng(909)
    acc = rng.standard_normal((5, n))
    delta = rng.standard_normal((5, n))
    exp = acc.copy()
    for i in range(1, n):
        for r in range(5):
            exp[r, i] = exp[r, i - 1] + delta[r, i]
    sdfg(acc=acc, delta=delta, N=n)
    assert np.allclose(acc, exp), f"multi-slot scan diverged: max diff {np.abs(acc - exp).max():.2e}"


def test_linear_recurrence_lifts_as_affine_never_as_a_product_scan():
    """``out[i] = out[i-1]*x[i] + x[i]`` is a first-order LINEAR recurrence.

    Its inner ``_Mult_`` is a perfectly shaped PRODUCT update -- carry on one side, an array slice
    on the other -- so a matcher that only looks at that tasklet claims the loop and lifts a product
    scan, whose result is then ADDED to. That computes something else entirely; the kernel came back
    wrong by five orders of magnitude. The guard against THAT is what this test exists for, and it
    still holds: the node here must be AFFINE and nothing else.

    What changed is the alternative. The recurrence needs the affine monoid, and ``Scan`` now has
    it, so the right answer is no longer to leave the loop alone -- it is to lift it with a carry
    that is the map ``x -> c*x + d`` rather than a value.
    """

    @dace.program
    def linear_recurrence(out: dace.float64[N], x: dace.float64[N]):
        for i in range(1, N):
            out[i] = out[i - 1] * x[i] + x[i]

    sdfg = linear_recurrence.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    assert LiftScans().apply_pass(sdfg, {}) == 1
    assert _scan_ops(sdfg) == [ScanOp.AFFINE]

    n = 32
    rng = np.random.default_rng(3)
    seed, x = rng.random(n) * 0.5 + 0.5, rng.random(n) * 0.5 + 0.5
    want = seed.copy()
    for i in range(1, n):
        want[i] = want[i - 1] * x[i] + x[i]
    got = seed.copy()
    sdfg(out=got, x=x, N=n)
    assert np.allclose(got, want), f"max|diff| = {np.max(np.abs(got - want)):.3e}"


def test_delta_may_be_a_computed_expression():
    """The delta is any per-iteration value, and the body may keep folding in with the SAME op.

    ``out[i] = out[i-1] + x[i]*y[i] + x[i]*z[i]`` hands the carry to the inner ``+`` and combines the
    second product afterwards; that is the same scan because ``+`` associates, and refusing it would
    give up every kernel whose delta is more than one array slice.
    """

    @dace.program
    def computed_delta(out: dace.float64[N], x: dace.float64[N], y: dace.float64[N], z: dace.float64[N]):
        for i in range(1, N):
            out[i] = out[i - 1] + x[i] * y[i] + x[i] * z[i]

    sdfg = computed_delta.to_sdfg(simplify=True)
    assert LiftScans().apply_pass(sdfg, {}) == 1
    assert _num_scan_nodes(sdfg) == 1

    n = 32
    rng = np.random.default_rng(4)
    seed = rng.random(n)
    x, y, z = rng.random(n), rng.random(n), rng.random(n)
    want = seed.copy()
    for i in range(1, n):
        want[i] = want[i - 1] + x[i] * y[i] + x[i] * z[i]
    got = seed.copy()
    sdfg(out=got, x=x, y=y, z=z, N=n)
    assert np.allclose(got, want), f"max|diff| = {np.max(np.abs(got - want)):.3e}"


def assert_canon_matches_the_program(program, args: dict, **symbols):
    """Canonicalization keeps what the unoptimized program computes."""
    reference = {name: value.copy() for name, value in args.items()}
    plain = program.to_sdfg(simplify=False)
    plain.name += "_plain"
    plain(**reference, **symbols)
    sdfg = program.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=True)
    sdfg(**args, **symbols)
    for name, value in args.items():
        assert np.allclose(value, reference[name]), name


@dace.program
def scalar_carry_in_a_branch(a: dace.float64[N], m: dace.float64[N], out: dace.float64[N]):
    acc = 0.0
    for i in range(N):
        if m[i] > 0.5:
            acc = acc + a[i]
            out[i] = acc
        else:
            out[i] = -1.0


def test_a_scalar_carry_inside_a_branch_keeps_the_branch():
    args = dict(a=np.arange(1.0, 11.0), m=np.array([0.1, 0.9] * 5), out=np.zeros(10))
    assert_canon_matches_the_program(scalar_carry_in_a_branch, args, N=10)


@dace.program
def scaled_carry(a: dace.float64[N], d: dace.float64[N]):
    for i in range(1, N):
        with dace.tasklet:
            c << a[i - 1]
            x << d[i]
            o >> a[i]
            o = 0.5 * c + x


def test_a_scaled_carry_is_no_scan():
    rng = np.random.default_rng(5)
    assert_canon_matches_the_program(scaled_carry, dict(a=rng.random(8), d=rng.random(8)), N=8)


M = dace.symbol("M")


@dace.program
def scalar_carry_from_m(a: dace.float64[N], s: dace.float64[1], out: dace.float64[N]):
    acc = s[0]
    for i in range(M, N):
        acc = acc + a[i]
        out[i] = acc
    s[0] = acc


def test_a_loop_that_does_not_run_keeps_the_accumulator_seed():
    args = dict(a=np.ones(8), s=np.array([5.0]), out=np.arange(8.0))
    assert_canon_matches_the_program(scalar_carry_from_m, args, N=8, M=8)


@dace.program
def carry_on_a_body_slot(a: dace.float64[3, N], idx: dace.int64[N], d: dace.float64[N]):
    for i in range(1, N):
        j = idx[i]
        a[j, i] = a[j, i - 1] + d[i]


# Reproducer: LoopToScan: an index bound in the body is no fixed slot (66809c88fa)
def test_a_slot_chosen_per_iteration_is_no_scan():
    idx = np.array([0, 1, 0, 2, 1, 0, 2, 1], dtype=np.int64)
    args = dict(a=np.ones((3, 8)), idx=idx, d=np.arange(1.0, 9.0))
    assert_canon_matches_the_program(carry_on_a_body_slot, args, N=8)


@dace.program
def sibling_computes_from_the_carry(a: dace.float64[N], m: dace.float64[N], d: dace.float64[N]):
    for i in range(1, N):
        if m[i] > 0.5:
            a[i] = a[i - 1] + d[i]
        else:
            a[i] = a[i - 1] * 2.0


def test_a_sibling_computing_from_the_carry_is_no_hold():
    args = dict(a=np.ones(8), m=np.array([0.1, 0.9] * 4), d=np.arange(1.0, 9.0))
    assert_canon_matches_the_program(sibling_computes_from_the_carry, args, N=8)


@dace.program
def disjoint_half_beside_a_scan(a: dace.float64[2 * N], b: dace.float64[N], c: dace.float64[N + 1], d: dace.float64[N]):
    for i in range(N):
        a[i + N] = a[i] + b[i]
        c[i + 1] = c[i] + d[i]


def test_a_recurrence_beside_a_discharged_guard_stays_ordered():
    sdfg = disjoint_half_beside_a_scan.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=True)
    n = 16
    a, b, c, d = np.zeros(2 * n), np.ones(n), np.zeros(n + 1), np.ones(n)
    sdfg(a=a, b=b, c=c, d=d, N=n)
    assert np.array_equal(c, np.arange(n + 1.0))
    assert any(isinstance(node, Scan) for st in sdfg.states() for node in st.nodes()) or any(
        isinstance(block, LoopRegion) for block in sdfg.all_control_flow_blocks()
    )


@dace.program
def masked_two_slots(a: dace.float64[2, N], m: dace.float64[N], d: dace.float64[N], e: dace.float64[N]):
    for i in range(1, N):
        if m[i] > 0.5:
            a[0, i] = a[0, i - 1] * d[i]
            a[1, i] = a[1, i - 1] * e[i]
        else:
            a[0, i] = a[0, i - 1]
            a[1, i] = a[1, i - 1]


def test_masked_slots_hold_their_skipped_iterations():
    args = dict(a=np.ones((2, 8)), m=np.array([0.1, 0.9] * 4), d=np.arange(2.0, 10.0), e=np.arange(3.0, 11.0))
    assert_canon_matches_the_program(masked_two_slots, args, N=8)


@dace.program
def carry_repeated_by_a_loop(a: dace.float64[N], out: dace.float64[N]):
    acc = 0.0
    for t in range(3):
        for i in range(N):
            acc = acc + a[i]
            out[i] = acc


def test_an_accumulator_survives_the_next_run_of_its_loop():
    sdfg = carry_repeated_by_a_loop.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    LiftScans(
        lift_counter=False, lift_compaction=False, lift_finite=False, lift_scan=False, lift_residual=True
    ).apply_pass(sdfg, {})
    a, out = np.arange(1.0, 9.0), np.zeros(8)
    sdfg(a=a, out=out, N=8)
    assert np.allclose(out, 2 * a.sum() + np.cumsum(a))


K = dace.symbol("K")


@dace.program
def backward_nested_scan(a: dace.float64[K, N], b: dace.float64[K, N]):
    for k in range(K - 2, -1, -1):
        for j in range(N):
            a[k, j] = a[k + 1, j] + b[k, j]


def test_a_backward_nested_scan_is_not_vector_lifted():
    sdfg = backward_nested_scan.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    assert not LiftScans(lift_nested_scan=True).apply_pass(sdfg, {})


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))


def test_scan_survives_two_sided_carry_copy_memlet():
    """A cross-array copy folded by ``TrivialTaskletElimination`` names the DESTINATION in
    ``Memlet.data`` and keeps the source position in ``other_subset``. Walking back to the
    carrier must read that side; reading ``subset`` yields the destination's scalar index and
    the carry read looks like a constant, so the update is refused as ambiguous."""

    @dace.program
    def carry(out: dace.float64[N], delta: dace.float64[N]):
        for i in range(1, N):
            out[i] = out[i - 1] + delta[i]

    sdfg = carry.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    assert name_the_destination(sdfg), "the fixture must hold the destination-named copy this test pins"
    assert LiftScans().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert _num_scan_nodes(sdfg) == 1

    rng = np.random.default_rng(0)
    n = 64
    delta = rng.random(n)
    out = np.zeros(n)
    expected = out.copy()
    for i in range(1, n):
        expected[i] = expected[i - 1] + delta[i]
    sdfg(out=out, delta=delta, N=n)
    assert np.allclose(out, expected)


def _loops_inside_nested_sdfgs(sdfg):
    """``[(loop.label, owner.name)]`` for every named loop that lives in a NestedSDFG."""
    return [
        (r.label, sd.name)
        for sd in sdfg.all_sdfgs_recursive()
        if sd.parent_sdfg is not None
        for r in sd.all_control_flow_regions()
        if isinstance(r, LoopRegion) and r.loop_variable
    ]


def _misowned_memlet_data(sdfg):
    """``[(sdfg.name, state.label, memlet.data)]`` for every memlet naming data its OWN SDFG
    does not define. The scan lift allocates ``_scan_in_``/``_scan_out_`` buffers and wires
    them in the same breath, so a lift that resolved descriptors against the wrong SDFG
    leaves exactly this residue."""
    bad = []
    for sd in sdfg.all_sdfgs_recursive():
        for state in sd.states():
            bad.extend(
                (sd.name, state.label, e.data.data)
                for e in state.edges()
                if not e.data.is_empty() and e.data.data is not None and e.data.data not in sd.arrays
            )
    return bad


def _scan_owners(sdfg):
    """``[(scan.label, owner.name)]`` for every Scan libnode, paired with the SDFG holding it."""
    return [
        (n.label, sd.name)
        for sd in sdfg.all_sdfgs_recursive()
        for state in sd.states()
        for n in state.nodes()
        if isinstance(n, Scan)
    ]


def _nest_carry_loop_in_a_wrapper(inner, name):
    """Outer SDFG whose whole body is one NestedSDFG running ``inner`` over ``out``/``delta``.

    Hand-built on purpose. The nesting used to be a by-product of canonicalization -- its first
    pass happened to wrap the loop body in a NestedSDFG, and the second pass then found the carry
    loop inside it. That made the fixture hostage to a shape no pass promises: canonicalization
    now leaves the carry loop at top level with the parallel dimension as a Map beside it (a
    better result, and numerically identical), so nothing was nested any more and the test covered
    nothing. A nesting the test builds itself cannot be taken away by a pass.
    """
    outer = dace.SDFG(name)
    outer.add_array("out", [N + 1], dace.float64)
    outer.add_array("delta", [N], dace.float64)
    state = outer.add_state("call_inner")
    nsdfg = state.add_nested_sdfg(inner, {"out": None, "delta": None}, {"out": None}, symbol_mapping={"N": N})
    state.add_edge(state.add_access("out"), None, nsdfg, "out", dace.Memlet.from_array("out", outer.arrays["out"]))
    state.add_edge(
        state.add_access("delta"), None, nsdfg, "delta", dace.Memlet.from_array("delta", outer.arrays["delta"])
    )
    state.add_edge(nsdfg, "out", state.add_access("out"), None, dace.Memlet.from_array("out", outer.arrays["out"]))
    outer.validate()
    return outer


def test_scan_lift_inside_nested_sdfg_uses_the_nested_sdfgs_arrays():
    """A carry loop inside a NestedSDFG must lift into THAT SDFG's descriptor repository.

    ``LoopToScan`` used to hand every matcher and rewrite the top-level SDFG regardless of where
    the loop lived, so ``_scan_out_out`` was minted in the outer descriptor repository while the
    scan/apply states went into the inner one -- ``KeyError: Data descriptor (Array, Stream)
    "_scan_out_out" not defined in SDFG`` out of ``propagate_memlet``.

    Pins the PROPERTY -- the Scan lands in the nested SDFG, the parent gains no scan buffer, every
    memlet names its own SDFG's data, and canonicalizing such an SDFG twice is a fixed point --
    rather than "one kernel stopped throwing", and checks numerics after each step: a lift into the
    wrong SDFG that merely stopped raising would still be wrong.
    """
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    @dace.program
    def carry(out: dace.float64[N + 1], delta: dace.float64[N]):
        for i in range(N):
            out[i + 1] = out[i] + delta[i]

    n = 64
    rng = np.random.default_rng(1119)
    delta = rng.standard_normal(n)
    expected = np.zeros(n + 1)
    for i in range(n):
        expected[i + 1] = expected[i] + delta[i]

    sdfg = _nest_carry_loop_in_a_wrapper(carry.to_sdfg(simplify=True), "lift_inside_nested_sdfg")
    # The nesting is built above rather than waited for, but assert it anyway: an add_nested_sdfg
    # that flattened the wrapper would empty this test out just as quietly as the pass did.
    assert _loops_inside_nested_sdfgs(sdfg), "fixture no longer nests the carry loop -- the ownership bug cannot be hit"

    LiftPreprocess().apply_pass(sdfg, {})
    assert name_the_destination(sdfg), "the fixture must hold the destination-named copy this test pins"
    LiftScans().apply_pass(sdfg, {})
    sdfg.validate()

    owners = _scan_owners(sdfg)
    assert len(owners) == 1, f"expected exactly one lifted Scan, got {owners}"
    scan_owner = owners[0][1]
    assert scan_owner != sdfg.name, (
        f"the carry loop lives in the NestedSDFG but its Scan landed in the parent: {owners}"
    )
    assert not _misowned_memlet_data(sdfg), f"memlets name data their own SDFG lacks: {_misowned_memlet_data(sdfg)}"
    stray = [a for a in sdfg.arrays if a.startswith("_scan_")]
    assert not stray, f"the lift minted its scan buffers in the parent's descriptor repository: {stray}"

    out = np.zeros(n + 1)
    sdfg(out=out, delta=delta, N=n)
    assert np.allclose(out, expected), "the lifted scan diverged from the sequential oracle"

    # Same nesting through the full pipeline, twice: the vectorizer runs a canonicalize at its own
    # entry, so any caller that already canonicalized canonicalizes twice. This used to raise.
    sdfg = _nest_carry_loop_in_a_wrapper(carry.to_sdfg(simplify=True), "canonicalize_nested_carry")
    canonicalize(sdfg, validate=True, peel_limit=4)
    assert not _misowned_memlet_data(sdfg), f"memlets name data their own SDFG lacks: {_misowned_memlet_data(sdfg)}"
    out = np.zeros(n + 1)
    sdfg(out=out, delta=delta, N=n)
    assert np.allclose(out, expected), "first canonicalize diverged from the sequential oracle"

    canonicalize(sdfg, semantic_lifting=False, target="cpu")
    sdfg.validate()
    assert not _misowned_memlet_data(sdfg), f"memlets name data their own SDFG lacks: {_misowned_memlet_data(sdfg)}"

    out = np.zeros(n + 1)
    sdfg(out=out, delta=delta, N=n)
    assert np.allclose(out, expected), "second canonicalize diverged from the sequential oracle"


# Reproducer: fix: LoopToScan counts a carrier's reads on the CARRIER's side (153c46ae9f)
def test_refuses_second_order_recurrence_behind_two_sided_copy_memlets():
    """TSVC s322 ``a[i] = a[i] + a[i-1]*b[i] + a[i-2]*c[i]``: a TWO-step recurrence.

    The multi-offset guard counts the carrier's distinct read subsets, but a folded unit copy
    names the DESTINATION in ``Memlet.data`` and parks the carrier's index in ``other_subset``.
    Reading ``subset`` reports the destination's scalar slot ``0`` for all three of ``a[i]``,
    ``a[i-1]`` and ``a[i-2]``, so the guard sees ONE distinct read and blesses a one-step
    recurrence that does not exist -- the scan lift then drops the ``a[i-2]`` term (max|diff|
    3.1 on the corpus gate). Companion refusal to
    :func:`test_scan_survives_two_sided_carry_copy_memlet`, which pins that a GENUINE one-step
    carry in the same two-sided form still lifts.
    """

    @dace.program
    def second_order(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
        for i in range(2, N):
            a[i] = a[i] + a[i - 1] * b[i] + a[i - 2] * c[i]

    sdfg = second_order.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    assert name_the_destination(sdfg), "the fixture must hold the destination-named copy this test pins"
    LiftScans().apply_pass(sdfg, {})
    sdfg.validate()
    assert _num_scan_nodes(sdfg) == 0, "a two-step recurrence is not a scan, whichever side the memlet names"

    rng = np.random.default_rng(0)
    n = 64
    a0, b, c = rng.random(n), rng.random(n), rng.random(n)
    expected = a0.copy()
    for i in range(2, n):
        expected[i] = expected[i] + expected[i - 1] * b[i] + expected[i - 2] * c[i]
    a = a0.copy()
    sdfg(a=a, b=b, c=c, N=n)
    assert np.allclose(a, expected), f"second-order recurrence diverged: max diff {np.abs(a - expected).max():.2e}"


# the carry at a SYMBOLIC distance
#
# ``a[i] = c * a[i - K] + d[i]`` is not one loop shape but three, and which one it is is not known
# until K has a value: a scan at K >= 1, a plain map at K == 0, an anti-dependence at K < 0. The
# pass emits all three under a runtime test rather than picking one.


def _distance_program():
    """The llr ``versioned_distance_update`` shape: affine in the carry, symbolic in the distance."""
    N, K = dace.symbol("N"), dace.symbol("K")

    @dace.program
    def vdu(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
        for i in range(K, N):
            a[i] = 0.75 * a[i - K] + b[i] * c[i]

    return vdu.to_sdfg(simplify=True)


def test_a_symbolic_carry_distance_lifts_to_a_strided_affine_scan():
    """The carry may reach back S elements, which is S residue-class scans and one ``stride``."""
    from dace.libraries.standard.nodes.scan import Scan, ScanOp
    from dace.transformation.passes.canonicalize.idiom_recognition.lift_preprocess import LiftPreprocess

    sdfg = _distance_program()
    LiftPreprocess().apply_pass(sdfg, {})
    assert LiftScans().apply_pass(sdfg, {})

    scans = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Scan)]
    assert len(scans) == 1, f"expected one affine scan, got {scans}"
    assert scans[0].op is ScanOp.AFFINE
    assert str(scans[0].stride) == "K", f"the scan must carry the distance, not assume 1: {scans[0].stride}"


def test_the_three_distance_cases_are_split_under_a_runtime_test():
    """K >= 1 is a scan, K == 0 has no carry at all, K < 0 is an anti-dependence. Emitting any one
    of them unconditionally is wrong on the other two, so the pass emits the branch."""
    from dace.sdfg.state import ConditionalBlock
    from dace.transformation.passes.canonicalize.idiom_recognition.lift_preprocess import LiftPreprocess

    sdfg = _distance_program()
    LiftPreprocess().apply_pass(sdfg, {})
    LiftScans().apply_pass(sdfg, {})

    conditions = [
        c.as_string
        for b in sdfg.all_control_flow_blocks()
        if isinstance(b, ConditionalBlock)
        for c, _ in b.branches
        if c is not None
    ]
    assert any("K >= 1" in c for c in conditions), f"no scan guard among {conditions}"
    assert any("K == 0" in c for c in conditions), f"no zero-distance branch among {conditions}"


@pytest.mark.parametrize("k", (1, 2, 5, 64, 251, 0))
def test_the_strided_affine_scan_matches_the_sequential_recurrence(k):
    """The numbers, at every distance the branch structure has to cover -- including the K == 0
    arm, where the substituted clone must compute ``a[i] = 0.75*a[i] + b[i]*c[i]`` and not a scan."""
    from dace.transformation.passes.canonicalize.idiom_recognition.lift_preprocess import LiftPreprocess

    sdfg = _distance_program()
    LiftPreprocess().apply_pass(sdfg, {})
    LiftScans().apply_pass(sdfg, {})
    sdfg.simplify()
    compiled = sdfg.compile()

    n = 4096
    rng = np.random.default_rng(0)
    start, b, c = rng.random(n), rng.random(n), rng.random(n)
    reference = start.copy()
    for i in range(k, n):
        reference[i] = 0.75 * reference[i - k] + b[i] * c[i]

    got = start.copy()
    compiled(a=got, b=b, c=c, N=n, K=k)
    assert np.allclose(got, reference, rtol=0, atol=1e-11), f"K={k}: max |err| {np.max(np.abs(got - reference))}"


def test_an_affine_operand_that_is_already_a_slice_is_not_copied():
    """``y[i] = c[i]*y[i-1] + x[i]`` needs no operand buffers at all.

    The rewrite makes the body build the coefficient and offset sequences so the rest of it is
    data-parallel, which is right when either is COMPUTED. When it is a bare array read the buffer
    is a verbatim copy of a slice that already exists, and building it costs an allocation and a
    full pass each way over data the scan then reads anyway.
    """
    from dace.libraries.standard.nodes.scan import Scan
    from dace.transformation.passes.canonicalize.idiom_recognition.lift_preprocess import LiftPreprocess

    N = dace.symbol("N")

    @dace.program
    def decay(y: dace.float64[N], c: dace.float64[N], x: dace.float64[N]):
        for i in range(1, N):
            y[i] = c[i] * y[i - 1] + x[i]

    sdfg = decay.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    assert LiftScans().apply_pass(sdfg, {})
    sdfg.simplify()

    copied = [name for name in sdfg.arrays if name.startswith("_scan_in") or name.startswith("_scan_coef")]
    assert not copied, f"both operands are slices, so nothing should be copied: {copied}"

    scan = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Scan))
    wired = {
        edge.dst_conn: edge.data.data
        for state in sdfg.states()
        if scan in state.nodes()
        for edge in state.in_edges(scan)
    }
    assert wired.get("_scan_in") == "x" and wired.get("_scan_coef") == "c", wired


def test_a_computed_affine_operand_still_gets_its_buffer():
    """The converse: ``b[i]*c[i]`` is not a slice of anything, so the body must still build it --
    that build is what leaves the loop data-parallel."""
    from dace.transformation.passes.canonicalize.idiom_recognition.lift_preprocess import LiftPreprocess

    N = dace.symbol("N")

    @dace.program
    def computed(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
        for i in range(1, N):
            a[i] = 0.75 * a[i - 1] + b[i] * c[i]

    sdfg = computed.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    assert LiftScans().apply_pass(sdfg, {})

    assert any(name.startswith("_scan_in") for name in sdfg.arrays), "the computed delta needs a buffer"


def test_a_read_ahead_is_refused_rather_than_guarded():
    """``a[i] = a[i + N // 2] + b[i]`` is an anti-dependence, not a carry, and must be refused.

    The classifier decides by the SIGN of ``k_w - k_r``, and two things hid it. ``py_floor`` is
    dace's own function, which sympy has no sign rule for, so ``-py_floor(N, 2)`` had no sign at
    all; and a bare dace symbol carries integrality but nothing about its sign, so even spelled as
    ``floor`` the divisor could be zero. Undecided reads as ``'guard'`` -- the runtime
    specialization -- which buries an ordinary parallel loop in three branches that the
    anti-dependence pass can no longer reach, and leaves the sequential fallback pinned.
    """
    from dace import symbolic
    from dace.transformation.passes.analysis.recurrence import carry_distance_kind

    N, M, K = (symbolic.symbol(s) for s in ("N", "M", "K"))
    # Canonicalization's contract, as the facts at the loop carry it
    facts = contract_facts.contract_facts(N, M, K)
    for distance in (-symbolic.py_floor(N, 2), -symbolic.py_floor(N, M), -N, -K, 0, -1):
        assert carry_distance_kind(distance, facts) is None, f"{distance} is not a carry, but was not refused"

    # The converse must survive: a distance whose sign is genuinely unknown still owes its guard,
    # and a known positive one is a scan outright.
    assert carry_distance_kind(K, facts) == "guard"
    assert carry_distance_kind(symbolic.py_floor(N, M), facts) == "guard"
    assert carry_distance_kind(1, facts) == "scan"
    assert carry_distance_kind(5, facts) == "scan"


def test_loop_to_scan_doesnt_lift_break_loop():
    """LoopToScan must not pick up a break-loop: an early exit is a find-FIRST search, and its
    carrier holds the value at the exit iteration rather than a prefix fold.

    Also pins the project rule -- a pass that does not apply must not mutate. The body here HAS a
    foldable copy tasklet, so a lifter that ran its own normalization preprocess would edit the
    graph and report ``0`` instead of ``None``."""

    @dace.program
    def s481(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N]):
        for i in range(N):
            if d[i] < 0.0:
                break
            a[i] = a[i] + b[i] * c[i]

    sdfg = s481.to_sdfg(simplify=True)
    before = sdfg.to_json()
    res = LiftScans().apply_pass(sdfg, {})
    assert res is None
    assert sdfg.to_json() == before, "LoopToScan refused the loop but still mutated the SDFG"


def test_a_carrier_read_left_in_the_body_is_not_lifted():
    """The body runs before the scan, so a read the rewrite does not remove would see the pre-loop carrier."""

    @dace.program
    def guard_reads_carrier(a: dace.float64[N], b: dace.float64[N]):
        for i in range(1, N):
            if a[i - 1] > 0.5:
                a[i] = a[i - 1] + b[i]
            else:
                a[i] = a[i - 1]

    @dace.program
    def later_read(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
        for i in range(1, N):
            c[0] = a[i - 1]
            a[i] = a[i - 1] + b[i] * 2.0

    @dace.program
    def composite_read(p: dace.float64[N, 6], q: dace.float64[N, 6], r: dace.float64[N, 6]):
        for k in range(1, 6):
            for l in range(N):
                p[l, k] = p[l, k - 1]
            for l in range(N):
                p[l, k] = p[l, k] + q[l, k]
            for l in range(N):
                r[l, k] = p[l, k] * 2.0

    @dace.program
    def affine_live_out(a: dace.float64[N], b: dace.float64[N], o: dace.float64[1]):
        x = 0.0
        for i in range(1, N):
            a[i] = a[i - 1] + b[i]
            x = a[i]
        o[0] = x

    for program in (guard_reads_carrier, later_read, composite_read, affine_live_out):
        sdfg = program.to_sdfg(simplify=True)
        LiftPreprocess().apply_pass(sdfg, {})
        assert LiftScans().apply_pass(sdfg, {}) is None, program.name


def test_an_in_place_running_sum_reads_only_what_it_has_not_stored():
    """``a[i]`` is folded before it is overwritten, ``a[i-1]`` after."""

    @dace.program
    def same_slot(a: dace.float64[N]):
        s = 0.0
        for i in range(N):
            s = s + a[i]
            a[i] = s

    @dace.program
    def earlier_slot(a: dace.float64[N]):
        s = 0.0
        for i in range(1, N):
            s = s + a[i - 1]
            a[i] = s

    sdfg = same_slot.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    assert (
        LiftScans(
            lift_counter=False, lift_compaction=False, lift_finite=False, lift_scan=False, lift_residual=True
        ).apply_pass(sdfg, {})
        == 1
    )
    sdfg = earlier_slot.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    assert (
        LiftScans(
            lift_counter=False, lift_compaction=False, lift_finite=False, lift_scan=False, lift_residual=True
        ).apply_pass(sdfg, {})
        is None
    )


def test_a_scalar_scan_keeps_a_transient_its_loop_also_fills():
    """The rewrite drops the loop, and with it every other store in the body."""

    @dace.program
    def side_store(a: dace.float64[N], b: dace.float64[N], o: dace.float64[N]):
        t = np.zeros(N)
        s = 0.0
        for i in range(N):
            s = s + a[i]
            b[i] = s
            t[i] = a[i] * 2.0
        o[:] = t

    sdfg = side_store.to_sdfg(simplify=True)
    LiftPreprocess().apply_pass(sdfg, {})
    assert (
        LiftScans(
            lift_counter=False, lift_compaction=False, lift_finite=False, lift_scan=False, lift_residual=True
        ).apply_pass(sdfg, {})
        is None
    )
