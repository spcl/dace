# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for :class:`~dace.transformation.passes.parallelization.contracts.guarded_scatter.ScatterToGuardedMaps`.

End-to-end coverage: TSVC scatter kernels are detected, guarded, and parallelized
by a single pass invocation. Per-array detection is checked (multiple distinct
``idx`` arrays each get their own guard) and idempotence (re-running the pass on
an already-processed SDFG is a no-op for the guard step).
"""

import copy
from unittest import mock

import numpy as np
import pytest

import dace
from dace.libraries.sort.nodes.scatter_conflict_check import ScatterConflictCheck
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.transformation.interstate.loop_to_map import LoopRefusal, Refusal
from dace.transformation.passes.canonicalize.guards import hoist_invariant_guards
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.parallelization.contracts import guarded_scatter
from dace.transformation.passes.parallelization.contracts.guarded_scatter import (
    ScatterToGuardedMaps,
    detect_scatter_idx_arrays,
    detect_scatter_loops_and_idx_arrays,
    index_site,
    needs_contract,
)
from dace.transformation.passes.parallelization.parallelize_loops import ProbeSession, Verdict
from dace.transformation.passes.unique_loop_iterators import UniqueLoopIterators
from tests.corpus.parallelism import guarded_fallback_loop_set
from tests.helpers.premises import known_nonnegative, nonnegative

N = dace.symbol("N")
K = dace.symbol("K")

C = dace.symbol("C")
M = dace.symbol("M")

# TSVC scatter kernels


@dace.program
def tsvc_s4113(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], ip: dace.int32[N]):
    for i in range(N):
        a[ip[i]] = b[ip[i]] + c[i]


@dace.program
def tsvc_s491(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N], ip: dace.int32[N]):
    for i in range(N):
        a[ip[i]] = b[i] + c[i] * d[i]


@dace.program
def tsvc_vas(a: dace.float64[N], b: dace.float64[N], ip: dace.int32[N]):
    for i in range(N):
        a[ip[i]] = b[i]


@dace.program
def two_distinct_scatters(
    a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N], ip: dace.int32[N], jp: dace.int32[N]
):
    """Two scatter loops, each using a different ``idx`` array (``ip`` and ``jp``).

    Tests that the pass detects both ``idx`` arrays and guards each one separately.
    """
    for i in range(N):
        a[ip[i]] = b[i]
    for i in range(N):
        c[jp[i]] = d[i]


@dace.program
def no_scatter_just_elementwise(a: dace.float64[N], b: dace.float64[N]):
    """A plain elementwise loop -- no scatter. The pass should detect nothing
    but still parallelize via permissive (here equivalent to non-permissive) L2M.
    """
    for i in range(N):
        a[i] = b[i] * 2.0


SSYM = dace.symbol("SSYM")


@dace.program
def vas_ssym(a: dace.float64[N], b: dace.float64[N], ip: dace.int64[N]):
    """Symbolic-stride scatter ``a[ip[i*SSYM]] = b[i]`` (TSVC-2.5 ``vas_ssym``).
    The index array is inline-subscripted inside the write memlet subset
    (``a[ip[SSYM*i]]``) rather than bound on an interstate edge."""
    for i in range(N // SSYM):
        a[ip[i * SSYM]] = b[i]


@dace.program
def s4113_ssym(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], ip: dace.int64[N]):
    """Symbolic-stride gather+scatter ``a[ip[i*SSYM]] = b[ip[i*SSYM]] + c[i]``
    (TSVC-2.5 ``s4113_ssym``). The strided index ``ip[SSYM*i]`` is bound on the
    loop's interstate edge (``sym := ip[SSYM*i]``) and used in the write subset."""
    for i in range(N // SSYM):
        a[ip[i * SSYM]] = b[ip[i * SSYM]] + c[i]


def _build_nested_map_scatter_sdfg():
    """Hand-build the shape a ``dace.map`` scatter (``dst[idx[i]] = src[i]``) is
    lowered to inside the canonicalize pipeline: a ``LoopRegion`` whose body has a
    ``NestedSDFG`` writing ``dst`` with a data-dependent (whole-array, unit-volume)
    memlet, the write index living inside the nested SDFG and fed by ``idx[i]``.

    This is the intermediate form of TSVC-2.5 ``ext_scatter_store`` after the map
    is serialized; a fresh ``to_sdfg`` keeps it a Map instead, so we construct the
    shape directly to unit-test the nested-SDFG detection path.
    """
    from dace import Memlet

    sdfg = dace.SDFG("nested_map_scatter")
    sdfg.add_array("src", [N], dace.float64)
    sdfg.add_array("idx", [N], dace.int64)
    sdfg.add_array("dst", [N], dace.float64)

    loop = LoopRegion("scatter_loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)

    # The frontend's No-View body: the connectors are the outer arrays, and the write index is bound on an
    # interstate edge from the ``idx`` connector at the mapped loop variable.
    nsdfg = dace.SDFG("scatter_body")
    nsdfg.add_array("src", [N], dace.float64)
    nsdfg.add_array("idx", [N], dace.int64)
    nsdfg.add_array("dst", [N], dace.float64)
    nsdfg.add_symbol("i", dace.int64)
    nsdfg.add_symbol("k", dace.int64)
    bind = nsdfg.add_state("bind", is_start_block=True)
    nstate = nsdfg.add_state_after(bind, "s", assignments={"k": "idx[i]"})
    tasklet = nstate.add_tasklet("cp", {"inp"}, {"outp"}, "outp = inp")
    nstate.add_edge(nstate.add_read("src"), None, tasklet, "inp", Memlet("src[i]"))
    nstate.add_edge(tasklet, "outp", nstate.add_write("dst"), None, Memlet("dst[k]"))

    nnode = body.add_nested_sdfg(nsdfg, {"src": None, "idx": None}, {"dst": None}, symbol_mapping={"N": N, "i": "i"})
    body.add_edge(body.add_read("src"), None, nnode, "src", Memlet("src[i]"))
    body.add_edge(body.add_read("idx"), None, nnode, "idx", Memlet("idx[i]"))
    # Data-dependent write: a single element (volume 1) scattered into 0:N.
    body.add_edge(nnode, "dst", body.add_write("dst"), None, Memlet(data="dst", subset="0:N", volume=1))
    sdfg.validate()
    return sdfg


# Helpers


def _count_guard_nodes(sdfg: dace.SDFG) -> int:
    """The per-idx-array runtime guard. This is the opaque ``ScatterConflictCheck`` libnode --
    the guard no longer materialises an ``IntegerSort`` (it sorts a copy internally and counts
    adjacent-equal), so counting sort nodes would find none."""
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ScatterConflictCheck))


def _count_map_entries(sdfg: dace.SDFG) -> int:
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))


def _count_loop_regions(sdfg: dace.SDFG) -> int:
    """The loops on the parallel path: the original loop a guard keeps as its sequential fallback (the default since
    ae53fea0b0) does not count, as in the corpus measurement."""
    fallbacks = guarded_fallback_loop_set(sdfg)
    return sum(
        1
        for r in sdfg.all_control_flow_regions()
        if isinstance(r, LoopRegion) and r.loop_variable and all(r is not f for f in fallbacks)
    )


def _make_permutation(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).permutation(n).astype(np.int32)


# Detection tests


def test_detect_finds_single_scatter():
    """``ip`` is the sole scatter idx; the detector returns ``{'ip'}``."""
    sdfg = tsvc_vas.to_sdfg(simplify=True)
    assert detect_scatter_idx_arrays(sdfg) == {"ip"}


def test_detect_finds_each_distinct_idx_array():
    """Two scatter loops with different idx arrays -> both detected."""
    sdfg = two_distinct_scatters.to_sdfg(simplify=True)
    assert detect_scatter_idx_arrays(sdfg) == {"ip", "jp"}


def test_detect_returns_empty_for_elementwise():
    """A plain elementwise loop has no indirect writes; detector returns empty."""
    sdfg = no_scatter_just_elementwise.to_sdfg(simplify=True)
    assert detect_scatter_idx_arrays(sdfg) == set()


# End-to-end tests


SCATTER_KERNEL_CASES = [
    (
        tsvc_s4113,
        lambda n: {
            "b": np.random.default_rng(10).random(n),
            "c": np.random.default_rng(11).random(n),
        },
    ),
    (
        tsvc_s491,
        lambda n: {
            "b": np.random.default_rng(20).random(n),
            "c": np.random.default_rng(21).random(n),
            "d": np.random.default_rng(22).random(n),
        },
    ),
    (tsvc_vas, lambda n: {"b": np.random.default_rng(30).random(n)}),
]


@pytest.mark.parametrize("kernel,inputs_fn", SCATTER_KERNEL_CASES)
def test_scatter_kernel_guarded_and_parallelized(kernel, inputs_fn):
    """Each TSVC scatter is guarded (1 ScatterConflictCheck node) and parallelized (>=1 MapEntry)."""
    sdfg = kernel.to_sdfg(simplify=True)
    loops_before = _count_loop_regions(sdfg)
    maps_before = _count_map_entries(sdfg)
    sort_before = _count_guard_nodes(sdfg)

    rewritten = ScatterToGuardedMaps().apply_pass(sdfg, {})
    sdfg.validate()

    assert rewritten == 1, f"Expected exactly 1 guarded idx for {kernel.name}; got {rewritten}."
    assert _count_guard_nodes(sdfg) == sort_before + 1, "ScatterConflictCheck guard not emitted."
    assert _count_map_entries(sdfg) > maps_before, "Scatter loop was not parallelized to a Map."
    assert _count_loop_regions(sdfg) < loops_before, "Original LoopRegion was not lifted."

    n = 32
    ip = _make_permutation(n, seed=int(kernel.name.encode().hex(), 16) & 0xFFFFFF)
    kw = inputs_fn(n)
    a = np.zeros(n)
    # Reference: run the un-transformed Python kernel directly via the f.f() handle.
    a_ref = np.zeros(n)
    if kernel is tsvc_s4113:
        for i in range(n):
            a_ref[ip[i]] = kw["b"][ip[i]] + kw["c"][i]
    elif kernel is tsvc_s491:
        for i in range(n):
            a_ref[ip[i]] = kw["b"][i] + kw["c"][i] * kw["d"][i]
    else:  # vas
        for i in range(n):
            a_ref[ip[i]] = kw["b"][i]

    sdfg(a=a, ip=ip, N=n, **kw)
    assert np.allclose(a, a_ref), f"Numerical mismatch on {kernel.name}; max diff {np.max(np.abs(a - a_ref))}"


def test_two_distinct_scatters_get_individual_guards():
    """Two scatter loops with separate ``ip``/``jp`` arrays each get their own guard;
    both run cleanly under permutation indices. The two loops share ``i``, which canonicalization renames apart
    before this pass runs; a shared iterator reads as used after the first loop and keeps it sequential."""
    sdfg = two_distinct_scatters.to_sdfg(simplify=True)
    UniqueLoopIterators().apply_pass(sdfg, {})
    rewritten = ScatterToGuardedMaps().apply_pass(sdfg, {})
    sdfg.validate()
    assert rewritten == 2, f"Expected both ip and jp to be guarded; got {rewritten}."
    assert _count_guard_nodes(sdfg) == 2, "Need one ScatterConflictCheck per idx array."

    n = 24
    ip = _make_permutation(n, seed=100)
    jp = _make_permutation(n, seed=101)
    rng = np.random.default_rng(102)
    b, d = rng.random(n), rng.random(n)
    a = np.zeros(n)
    c = np.zeros(n)
    a_ref = np.zeros(n)
    c_ref = np.zeros(n)
    for i in range(n):
        a_ref[ip[i]] = b[i]
        c_ref[jp[i]] = d[i]
    sdfg(a=a, b=b, c=c, d=d, ip=ip, jp=jp, N=n)
    assert np.allclose(a, a_ref)
    assert np.allclose(c, c_ref)


def test_the_contract_probes_read_each_sdfgs_facts_once(monkeypatch):
    """Every probe walked its SDFG's interstate edges for the facts, two probes per scatter loop on an unchanged
    graph: a third of this pass on warpx_esirkepov_deposition."""
    from dace.transformation.interstate.loop_to_map import LoopLift

    sdfg = two_distinct_scatters.to_sdfg(simplify=True)
    UniqueLoopIterators().apply_pass(sdfg, {})
    walked = []
    probing = [False]
    original_walk, original_probe = dace.sdfg.sdfg.interstate_bound_names, LoopLift.can_lift

    def walk(sd, *args):
        if probing[0]:
            walked.append(sd)
        return original_walk(sd, *args)

    def probe(self, graph, sd, permissive=False):
        probing[0] = True
        try:
            return original_probe(self, graph, sd, permissive)
        finally:
            probing[0] = False

    monkeypatch.setattr(dace.sdfg.sdfg, "interstate_bound_names", walk)
    monkeypatch.setattr(LoopLift, "can_lift", probe)
    assert ScatterToGuardedMaps().apply_pass(sdfg, {}) == 2
    assert walked.count(sdfg) == 1, f"{walked.count(sdfg)} walks of the unchanged SDFG"


@dace.program
def scatter_with_a_compaction_counter(a: dace.float64[N], b: dace.float64[N], ip: dace.int32[N], kept: dace.int64[N]):
    """A scatter whose loop also carries a counter (nfa_frontier's ``matched[base + n_match]``)."""
    n = 0
    for i in range(N):
        a[ip[i]] = b[i]
        if b[i] > 0.5:
            kept[n] = i
            n += 1


# Reproducer: Canon fixes and performance work (canon-wip WIP 1-32) (eabfcf9196)
def test_the_contract_waives_only_the_scatter_and_a_carried_counter_stays_sequential():
    """The uniqueness contract answers for the scatter target alone; the compaction counter is a dependence it
    does not cover, so the loop is neither guarded nor lifted, and the kept indices stay in order."""
    sdfg = scatter_with_a_compaction_counter.to_sdfg(simplify=True)
    assert ScatterToGuardedMaps().apply_pass(sdfg, {}) is None
    assert _count_guard_nodes(sdfg) == 0

    n = 64
    ip = _make_permutation(n, seed=7)
    b = np.random.default_rng(8).random(n)
    a, kept = np.zeros(n), np.full(n, -1, dtype=np.int64)
    sdfg(a=a, b=b, ip=ip, kept=kept, N=n)
    a_ref = np.zeros(n)
    a_ref[ip] = b
    order = np.flatnonzero(b > 0.5)
    assert np.allclose(a, a_ref)
    assert np.array_equal(kept[: len(order)], order)


@dace.program
def scatter_beside_a_direct_store(a: dace.float64[N], b: dace.float64[N], ip: dace.int64[N]):
    for i in range(N):
        if b[i] > 0.5:
            a[ip[i]] = b[i]
        else:
            a[i] = -b[i]


def test_a_direct_store_beside_the_scatter_is_not_under_its_contract():
    """A permutation keeps ``a[ip[i]]`` apart from itself, not from ``a[i]`` of another iteration."""
    sdfg = scatter_beside_a_direct_store.to_sdfg(simplify=True)
    assert ScatterToGuardedMaps().apply_pass(sdfg, {}) is None
    assert _count_guard_nodes(sdfg) == 0


# Symbolic-stride scatter forms (TSVC-2.5)


def test_detect_inline_subscript_symbolic_stride_scatter():
    """``vas_ssym`` writes ``a[ip[SSYM*i]]`` -- the index array is embedded inline
    in the write-memlet subset (no interstate binding). The detector must still
    resolve ``ip``."""
    sdfg = vas_ssym.to_sdfg(simplify=True)
    assert detect_scatter_idx_arrays(sdfg) == {"ip"}


def test_detect_strided_interstate_binding_scatter():
    """``s4113_ssym`` binds ``sym := ip[SSYM*i]`` (a *strided* index, not the bare
    loop var) on the loop's interstate edge. The detector must accept the affine
    index and resolve ``ip``."""
    sdfg = s4113_ssym.to_sdfg(simplify=True)
    assert detect_scatter_idx_arrays(sdfg) == {"ip"}


def _ref_vas_ssym(a, ip, ssym, kw):
    for i in range(a.shape[0] // ssym):
        a[ip[i * ssym]] = kw["b"][i]


def _ref_s4113_ssym(a, ip, ssym, kw):
    for i in range(a.shape[0] // ssym):
        a[ip[i * ssym]] = kw["b"][ip[i * ssym]] + kw["c"][i]


SYMBOLIC_STRIDE_CASES = [
    (vas_ssym, lambda n: {"b": np.random.default_rng(40).random(n)}, _ref_vas_ssym),
    (
        s4113_ssym,
        lambda n: {
            "b": np.random.default_rng(41).random(n),
            "c": np.random.default_rng(42).random(n),
        },
        _ref_s4113_ssym,
    ),
]


@pytest.mark.parametrize("kernel,inputs_fn,ref", SYMBOLIC_STRIDE_CASES)
def test_symbolic_stride_scatter_guarded_and_parallelized(kernel, inputs_fn, ref):
    """Each symbolic-stride scatter is guarded (1 ScatterConflictCheck) and lifted (>=1
    Map), and reproduces the sequential result bit-for-bit under a permutation
    ``ip``."""
    sdfg = kernel.to_sdfg(simplify=True)
    loops_before = _count_loop_regions(sdfg)
    maps_before = _count_map_entries(sdfg)

    rewritten = ScatterToGuardedMaps().apply_pass(sdfg, {})
    sdfg.validate()

    assert rewritten == 1, f"Expected exactly 1 guarded idx for {kernel.name}; got {rewritten}."
    assert _count_guard_nodes(sdfg) == 1, "ScatterConflictCheck guard not emitted."
    assert _count_map_entries(sdfg) > maps_before, "Scatter loop was not parallelized to a Map."
    assert _count_loop_regions(sdfg) < loops_before, "Original LoopRegion was not lifted."

    n, ssym = 30, 3
    ip = _make_permutation(n, seed=int(kernel.name.encode().hex(), 16) & 0xFFFFFF).astype(np.int64)
    kw = inputs_fn(n)
    a = np.zeros(n)
    a_ref = np.zeros(n)
    ref(a_ref, ip, ssym, kw)
    sdfg(a=a, ip=ip, N=n, SSYM=ssym, **kw)
    assert np.allclose(a, a_ref), f"Numerical mismatch on {kernel.name}; max diff {np.max(np.abs(a - a_ref))}"


def test_detect_and_lift_nested_map_scatter():
    """A ``dace.map`` scatter lowers to a nested-SDFG data-dependent write inside a
    loop (TSVC-2.5 ``ext_scatter_store``). The detector traces the write index
    through the nested SDFG back to ``idx``; the pass guards it and lifts the loop,
    preserving values bit-for-bit under a permutation ``idx``."""
    sdfg = _build_nested_map_scatter_sdfg()
    assert detect_scatter_idx_arrays(sdfg) == {"idx"}

    loops_before = _count_loop_regions(sdfg)
    rewritten = ScatterToGuardedMaps().apply_pass(sdfg, {})
    sdfg.validate()

    assert rewritten == 1, f"Expected exactly one guarded idx (``idx``); got {rewritten}."
    assert _count_guard_nodes(sdfg) == 1, "ScatterConflictCheck guard not emitted for the nested-SDFG scatter."
    assert _count_map_entries(sdfg) >= 1, "Nested-SDFG scatter loop was not parallelized to a Map."
    assert _count_loop_regions(sdfg) < loops_before, "Original LoopRegion was not lifted."

    n = 16
    idx = _make_permutation(n, seed=55).astype(np.int64)
    src = np.random.default_rng(56).standard_normal(n)
    dst = np.zeros(n)
    dst_ref = np.zeros(n)
    for i in range(n):
        dst_ref[idx[i]] = src[i]
    sdfg(src=src, idx=idx, dst=dst, N=n)
    assert np.allclose(dst, dst_ref), (
        f"Numerical mismatch on nested-map scatter; max diff {np.max(np.abs(dst - dst_ref))}"
    )


# Reproducer: fix(scatter,wavefront): scope LoopToMap to proven-safe loops via direct apply (2fada3d0d8)
def test_no_scatter_elementwise_no_op_modified_skips_global_permissive_lift():
    """**Contract changed.** A plain elementwise loop has no scatter idx; the
    pass now leaves it untouched (the previous behaviour ran a global permissive
    ``LoopToMap`` which corrupted unrelated loops with genuine carried deps --
    e.g. a ``WavefrontSkew``-rewritten outer ``t`` loop). The non-permissive
    ``LoopToMap`` in the ``canonicalize`` ``parallelize`` stage handles
    elementwise loops earlier in the pipeline, so this pass no longer needs to.
    Numerics on the elementwise loop are preserved via the original LoopRegion.
    """
    sdfg = no_scatter_just_elementwise.to_sdfg(simplify=True)
    maps_before = _count_map_entries(sdfg)
    loops_before = _count_loop_regions(sdfg)
    rewritten = ScatterToGuardedMaps().apply_pass(sdfg, {})
    sdfg.validate()

    assert rewritten is None, "No idx array should be detected for a plain elementwise loop."
    assert _count_guard_nodes(sdfg) == 0, "No guard should be emitted for non-scatter loops."
    assert _count_map_entries(sdfg) == maps_before, (
        "Non-scatter loops must NOT be permissively lifted here; the parallelize stage handles them."
    )
    assert _count_loop_regions(sdfg) == loops_before, (
        "Non-scatter LoopRegion must stay intact so a later strict ``LoopToMap`` can handle it on its own terms."
    )

    n = 16
    b = np.random.default_rng(0).random(n)
    a = np.zeros(n)
    sdfg(a=a, b=b, N=n)
    assert np.allclose(a, b * 2.0)


# Reproducer: fix(scatter,wavefront): scope LoopToMap to proven-safe loops via direct apply (2fada3d0d8)
def test_carry_loop_not_permissively_lifted_by_scatter_pass():
    """**New regression** for the bug this fix addresses. A loop with a genuine
    loop-carried dependence (``a[i] = a[i - 1] + 1``) that lives alongside a
    scatter loop must NOT be lifted by ``ScatterToGuardedMaps``: only the
    scatter loop gets the permissive lift, the carry loop stays a LoopRegion.
    """

    @dace.program
    def mixed(a: dace.float64[N], b: dace.float64[N], ip: dace.int32[N]):
        # Carry-only loop -- LoopToMap must refuse this even with permissive=True
        # (the i-1 read aliases the i-th write).
        for i in range(1, N):
            a[i] = a[i - 1] + 1.0
        # Scatter loop -- this is the one ScatterToGuardedMaps should lift.
        for j in range(N):
            b[ip[j]] = a[j]

    sdfg = mixed.to_sdfg(simplify=True)
    loops_before = _count_loop_regions(sdfg)
    rewritten = ScatterToGuardedMaps().apply_pass(sdfg, {})
    sdfg.validate()

    assert rewritten == 1, "Expected exactly one scatter idx (``ip``)."
    # The carry loop survives as a LoopRegion; the scatter loop is gone (lifted).
    assert _count_loop_regions(sdfg) == loops_before - 1, (
        "Only the scatter loop should have been lifted; the carry loop must stay as a LoopRegion."
    )

    # Numerical correctness: the carry chain still resolves correctly.
    n = 12
    rng = np.random.default_rng(0)
    a = np.zeros(n)
    a[0] = 3.0
    b = np.zeros(n)
    ip = rng.permutation(n).astype(np.int32)
    expected_a = a.copy()
    for i in range(1, n):
        expected_a[i] = expected_a[i - 1] + 1.0
    expected_b = np.zeros(n)
    for j in range(n):
        expected_b[ip[j]] = expected_a[j]
    sdfg(a=a, b=b, ip=ip, N=n)
    assert np.allclose(a, expected_a), f"carry chain corrupted: {a} vs {expected_a}"
    assert np.allclose(b, expected_b), f"scatter wrong: {b} vs {expected_b}"


def test_idempotent_on_already_guarded_sdfg():
    """Re-running the pass on a previously-guarded SDFG does not double-emit guards."""
    sdfg = tsvc_vas.to_sdfg(simplify=True)
    ScatterToGuardedMaps().apply_pass(sdfg, {})
    sort_after_first = _count_guard_nodes(sdfg)
    ScatterToGuardedMaps().apply_pass(sdfg, {})
    assert _count_guard_nodes(sdfg) == sort_after_first, "Re-running the pass must not duplicate the guard."


# runtime dispatcher tests


def _vas_sequential(b: np.ndarray, ip: np.ndarray, n: int) -> np.ndarray:
    """Sequential reference for ``tsvc_vas``: ``a[ip[i]] = b[i]``. With
    duplicates in ``ip`` the last write wins -- this is the semantics the
    else-branch (collision fallback) must preserve."""
    a = np.zeros(n)
    for i in range(n):
        a[ip[i]] = b[i]
    return a


def test_else_branch_permutation_takes_parallel_path():
    """``ip`` is a permutation:
    the dup-count is 0, the conditional routes to the parallel branch, and
    the result matches the sequential reference (because no collision means
    sequential and parallel produce the same values).
    """
    sdfg = tsvc_vas.to_sdfg(simplify=True)
    ScatterToGuardedMaps().apply_pass(sdfg, {})
    sdfg.validate()

    n = 32
    b = np.random.default_rng(0).random(n)
    ip = _make_permutation(n, seed=42)
    a = np.zeros(n)
    sdfg(a=a, ip=ip.astype(np.int32), b=b, N=n)
    assert np.allclose(a, _vas_sequential(b, ip, n)), (
        "parallel branch must compute the same values as the sequential reference for a permutation idx"
    )


def test_else_branch_duplicate_idx_takes_sequential_path():
    """``ip`` has duplicates: the
    dup-count is positive, the conditional routes to the sequential clone,
    and the result matches the deterministic last-write-wins semantics.
    """
    sdfg = tsvc_vas.to_sdfg(simplify=True)
    ScatterToGuardedMaps().apply_pass(sdfg, {})
    sdfg.validate()

    n = 32
    b = np.random.default_rng(1).random(n)
    # Intentional collisions: two distinct ``i`` map to the same destination.
    ip = np.arange(n, dtype=np.int32)
    ip[5] = ip[10]  # duplicate destination -- the parallel write would race
    ip[20] = ip[10]  # another duplicate at the same destination
    a = np.zeros(n)
    sdfg(a=a, ip=ip, b=b, N=n)
    assert np.allclose(a, _vas_sequential(b, ip, n)), (
        "sequential fallback must produce the last-write-wins result on duplicated idx"
    )


def test_else_branch_dispatcher_emits_both_branches():
    """Structural pin: the SDFG contains a ``ConditionalBlock`` with BOTH a sequential branch
    (carrying a clone of the original ``LoopRegion``) and a parallel branch
    (where ``LoopToMap`` has lifted the loop to a Map).
    """
    from dace.sdfg.state import ConditionalBlock

    sdfg = tsvc_vas.to_sdfg(simplify=True)
    ScatterToGuardedMaps().apply_pass(sdfg, {})
    sdfg.validate()

    cond_blocks = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert len(cond_blocks) == 1, f"expected one ConditionalBlock dispatcher, got {len(cond_blocks)}"
    cb = cond_blocks[0]
    assert len(cb.branches) == 2, f"dispatcher must have both branches (seq + par), got {len(cb.branches)}"
    seq_cond, seq_body = cb.branches[0]
    par_cond, par_body = cb.branches[1]
    assert seq_cond is not None and "> 0" in seq_cond.as_string, (
        f"sequential branch guard must dispatch on ``dup_count > 0``; got {seq_cond}"
    )
    assert par_cond is None, "parallel branch must be the unconditional ``else``"
    # Sequential branch keeps a LoopRegion (the clone).
    seq_loops = [n for n in seq_body.nodes() if isinstance(n, LoopRegion)]
    assert seq_loops, "sequential branch must contain the cloned LoopRegion"
    # Parallel branch's loop has been lifted (no LoopRegion left, at least one MapEntry).
    par_loops = [n for n in par_body.nodes() if isinstance(n, LoopRegion)]
    par_maps = sum(1 for n, _ in par_body.all_nodes_recursive() if isinstance(n, nodes.MapEntry))
    assert not par_loops and par_maps >= 1, (
        f"parallel branch must have been lifted to a Map; got loops={len(par_loops)}, maps={par_maps}"
    )


# Reproducer: the clone was pinned by flipping the original loop around the copy, with no reason
def test_the_sequential_fallback_clone_is_pinned_by_the_guard():
    sdfg = tsvc_vas.to_sdfg(simplify=True)
    ScatterToGuardedMaps().apply_pass(sdfg, {})
    (dispatcher,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    (clone,) = [n for n in dispatcher.branches[0][1].nodes() if isinstance(n, LoopRegion)]
    assert "scatter guard" in clone.pinned_by
    unpinned = [
        n for n in sdfg.all_control_flow_regions(recursive=True) if isinstance(n, LoopRegion) and n is not clone
    ]
    assert all(not loop.pinned_by for loop in unpinned)


def test_parallel_branch_keeps_loop_scratch_transients_private_to_each_iteration():
    """The sequential clone must not share the loop's scratch scalars (``a_slice = b[i] + c[i]*d[i]``)
    with the parallel branch: a shared one stays outside the lifted map, so every iteration writes the
    same scalar (a vectorized body then stores lane 0's value to every lane's slot)."""
    from dace.sdfg.state import ConditionalBlock

    sdfg = tsvc_s491.to_sdfg(simplify=True)
    n = 32
    rng = np.random.default_rng(3)
    b, c, d = rng.random(n), rng.random(n), rng.random(n)
    ip = _make_permutation(n, seed=7).astype(np.int32)
    expected = np.zeros(n)
    expected[ip] = b + c * d
    a = np.zeros(n)

    ScatterToGuardedMaps().apply_pass(sdfg, {})

    sdfg.validate()
    cb = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock))
    par_body = cb.branches[1][1]
    par_names = {dn.data for st in par_body.states() for dn in st.data_nodes()}
    assert par_names == {"a", "b", "c", "d", "ip"}
    seq_names = {dn.data for st in cb.branches[0][1].states() for dn in st.data_nodes()}
    assert "a_slice" not in seq_names and "a_slice_seq" in seq_names
    sdfg(a=a, b=b, c=c, d=d, ip=ip, N=n)
    assert np.allclose(a, expected)


@pytest.mark.parametrize("kernel", [tsvc_s4113, tsvc_s491, tsvc_vas])
def test_no_conflict_guard_survives_full_canonicalize(kernel):
    """The conflict check must survive the WHOLE canonicalize pipeline and still choose between the parallel map and the
    loop in order. The abort this test used to look for was the ``N < 0`` guard state of the symbol premises, never
    the scatter's: a repeated index takes the loop."""
    sdfg = kernel.to_sdfg(simplify=True)
    # The kernel's sizes, as a caller such as the benchmark declares them
    canonicalize(nonnegative(sdfg, known_nonnegative(sdfg)), validate=True)
    sdfg.validate()

    assert _count_guard_nodes(sdfg) == 1, "the conflict check must survive full canonicalize"
    (dispatch,) = [b for b in sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock)]
    (condition, fallback), (otherwise, parallel) = dispatch.branches
    assert "scatter_guard_count_ip > 0" in condition.as_string and otherwise is None, condition.as_string
    arms = [
        [
            n
            for st in arm.all_control_flow_blocks()
            if isinstance(st, SDFGState)
            for n in st.nodes()
            if isinstance(n, nodes.MapEntry)
        ]
        for arm in (parallel, fallback)
    ]
    assert arms[0] and not arms[1], "the scatter is a map only where the check found no conflict"

    n = 64
    rng = np.random.default_rng(0)
    inputs = {name: rng.random(n) for name in ("b", "c", "d") if name in sdfg.arrays}
    b, c, d = (inputs.get(name, np.zeros(n)) for name in ("b", "c", "d"))
    for ip in (_make_permutation(n, seed=3), rng.integers(0, 8, n).astype(np.int32)):
        a, expected = np.zeros(n), np.zeros(n)
        for i in range(n):
            if kernel is tsvc_s4113:
                expected[ip[i]] = b[ip[i]] + c[i]
            else:
                expected[ip[i]] = b[i] + (c[i] * d[i] if kernel is tsvc_s491 else 0.0)
        sdfg(a=a, ip=ip, N=n, **inputs)
        # ``c * d + b`` is one fused operation in the compiled program, two rounded ones here
        np.testing.assert_allclose(a, expected, rtol=1e-14)


NB = dace.symbol("NB")
NLEV = dace.symbol("NLEV")
NP = dace.symbol("NP")


@dace.program
def scatter_under_level_map(idx: dace.int32[NB, NP], src: dace.float64[NB, NLEV, NP], dst: dace.float64[NLEV, NP]):
    for jb in range(NB):
        for jk in range(NLEV):
            for jc in range(NP):
                dst[jk, idx[jb, jc]] = src[jb, jk, jc]


@dace.program
def strided_level_scatter(idx: dace.int32[NB, NP], src: dace.float64[NB, NLEV, NP], dst: dace.float64[NLEV, NP]):
    for jb in range(NB):
        for jk in range(0, NLEV, 2):
            for jc in range(NP):
                dst[jk, idx[jb, jc]] = src[jb, jk, jc]


def level_scatter_inputs(repeat_first_index: bool, nb: int, nlev: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    idx = np.array([rng.permutation(n) for _ in range(nb)], dtype=np.int32)
    idx[:, 1] = np.where(repeat_first_index, idx[:, 0], idx[:, 1])
    return idx, rng.random((nb, nlev, n))


def level_scatter_reference(idx: np.ndarray, src: np.ndarray, level_step: int) -> np.ndarray:
    nb, nlev, n = src.shape
    dst = np.zeros((nlev, n))
    for jb in range(nb):
        for jk in range(0, nlev, level_step):
            for jc in range(n):
                dst[jk, idx[jb, jc]] = src[jb, jk, jc]
    return dst


@pytest.mark.parametrize("repeat_first_index", [False, True])
def test_a_scatter_inside_a_map_is_dispatched_outside_the_map(repeat_first_index: bool):
    """The guard for a scatter loop LoopToMap already wrapped in a map is hoisted out of that
    wrapper, and the parallel-vs-sequential dispatch has to go with it: its count symbol is bound
    beside the hoisted guard, and a dispatch left inside the wrapper keeps the map nest apart."""
    sdfg = scatter_under_level_map.to_sdfg()
    idx, src = level_scatter_inputs(repeat_first_index, nb=3, nlev=4, n=5)
    dst = np.zeros((4, 5))

    canonicalize(sdfg, validate=True)

    dispatchers = [b for b in sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock)]
    assert len(dispatchers) == 1
    assert dispatchers[0].sdfg is sdfg, "the dispatcher must sit next to the hoisted guard, not in the wrapper"
    # One perfect nest over both axes: CPU canonicalization keeps the nest uncollapsed (MapCollapse runs for GPU only)
    parallel_maps = [
        (n, st) for n, st in dispatchers[0].branches[1][1].all_nodes_recursive() if isinstance(n, nodes.MapEntry)
    ]
    assert sum(len(m.map.params) for m, st in parallel_maps) == 2
    outer = [(m, st) for m, st in parallel_maps if st.scope_dict()[m] is None]
    assert len(outer) == 1
    entry, state = outer[0]
    inner = [n for n in state.scope_children()[entry] if isinstance(n, nodes.MapEntry)]
    assert len(parallel_maps) == 1 or (len(inner) == 1 and len(state.scope_children()[entry]) == 2)
    sdfg(idx=idx, src=src, dst=dst, NB=3, NLEV=4, NP=5)
    assert np.allclose(dst, level_scatter_reference(idx, src, level_step=1))


@pytest.mark.parametrize("repeat_first_index", [False, True])
def test_a_sliced_guard_hoisted_out_of_a_map_feeds_the_dispatcher_inside_it(repeat_first_index: bool):
    """A strided map cannot be crossed by the joint key, so the per-index sliced guard is hoisted
    instead; the dispatcher stays in the wrapper and must receive the count through the wrapper's
    symbol mapping."""
    sdfg = strided_level_scatter.to_sdfg()
    idx, src = level_scatter_inputs(repeat_first_index, nb=3, nlev=4, n=5)
    dst = np.zeros((4, 5))

    canonicalize(sdfg, validate=True)
    hoist_invariant_guards(
        sdfg, require_full_hoist=False
    )  # the target specialization runs it on the canonical form again

    conditions = [
        cond.as_string
        for block in sdfg.all_control_flow_blocks()
        if isinstance(block, ConditionalBlock)
        for cond, _ in block.branches
        if cond is not None
    ]
    assert conditions == ["(__scatter_guard_check__scatter_guard_count_idx > 0)"]
    sdfg(idx=idx, src=src, dst=dst, NB=3, NLEV=4, NP=5)
    assert np.allclose(dst, level_scatter_reference(idx, src, level_step=2))


@dace.program
def two_scatters_in_one_map(
    first: dace.int32[NB, NP], second: dace.int32[NB, NP], src: dace.float64[NB, NLEV, NP], dst: dace.float64[NLEV, NP]
):
    for jb in range(NB):
        for jk in dace.map[0:NLEV]:
            one = np.zeros(NP)
            two = np.zeros(NP)
            for jc in range(NP):
                one[first[jb, jc]] = src[jb, jk, jc]
            for jc in range(NP):
                two[second[jb, jc]] = src[jb, jk, jc]
            for jc in range(NP):
                dst[jk, jc] += one[jc] - 2 * two[jc]


@pytest.mark.parametrize("repeated", ["first", "second"])
def test_lifting_one_scatter_of_a_map_keeps_the_count_the_next_one_reads(repeated: str):
    """Both counts are bound outside the map. The lift of the first scatter drops each symbol mapping its nest does not
    read, and the dispatcher of the second one was not there yet to read its own."""
    sdfg = two_scatters_in_one_map.to_sdfg()
    ScatterToGuardedMaps().apply_pass(sdfg, {})
    sdfg.validate()
    dispatchers = [b for b in sdfg.all_control_flow_blocks(recursive=True) if isinstance(b, ConditionalBlock)]
    assert len(dispatchers) == 2
    for name, dispatcher in zip(("first", "second"), dispatchers, strict=True):
        count = f"__scatter_guard_check__scatter_guard_count_{name}"
        assert count in dispatcher.branches[0][0].as_string
        assert dispatcher.sdfg is not sdfg and count in dispatcher.sdfg.parent_nsdfg_node.symbol_mapping

    nb, nlev, n = 3, 4, 5
    (unique, src), (doubled, _) = (level_scatter_inputs(repeat, nb, nlev, n) for repeat in (False, True))
    first, second = (doubled, unique) if repeated == "first" else (unique, doubled)
    dst, expected = np.zeros((nlev, n)), np.zeros((nlev, n))
    for jb in range(nb):
        for jk in range(nlev):
            one, two = np.zeros(n), np.zeros(n)
            for jc in range(n):
                one[first[jb, jc]] = src[jb, jk, jc]
                two[second[jb, jc]] = src[jb, jk, jc]
            expected[jk] += one - 2 * two
    sdfg(first=first, second=second, src=src, dst=dst, NB=nb, NLEV=nlev, NP=n)
    np.testing.assert_allclose(dst, expected, rtol=1e-14)


@dace.program
def index_filled_on_a_condition(a: dace.float64[N], b: dace.float64[M], c: dace.int64[M], kind: dace.int64):
    ip = np.empty(M, dtype=np.int64)
    if kind < 3:
        for i in range(M):
            ip[i] = c[i] + 1
    a[0] = 0.0
    if kind < 3:
        for i in range(M):
            a[ip[i]] = b[i]


@dace.program
def index_filled_in_part(a: dace.float64[N], b: dace.float64[M], c: dace.int64[M], kind: dace.int64):
    ip = np.empty(N, dtype=np.int64)
    for i in range(M):
        ip[i] = c[i] + 1
    for i in range(M):
        a[ip[i]] = b[i]


def compiled_with_large_leftovers(sdfg: dace.SDFG, **arguments):
    """``sdfg`` compiled, its checked index arrays in memory that holds large values when the program starts. The check
    is the one that reads its input at any thread count, with a buffer it sizes by the largest value, as for a target
    of several dimensions."""
    checked = set()
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, ScatterConflictCheck):
            node.implementation = "pure"
            (read,) = state.in_edges(node)
            assert state.sdfg is sdfg and sdfg.arrays[read.data.data].transient
            checked.add(read.data.data)
            for scratch in state.out_edges_by_connector(node, ScatterConflictCheck.SCRATCH_CONNECTOR_NAME):
                state.remove_edge_and_connectors(scratch)
                state.remove_node(scratch.dst)
    assert checked
    for name in checked:
        sdfg.arrays[name].lifetime = dace.AllocationLifetime.External
    program = sdfg.compile()
    program.initialize(**arguments)
    size = program.get_workspace_sizes()[dace.StorageType.CPU_Heap]
    leftovers = np.full(size // 8, 1 << 58, dtype=np.int64)
    program.set_workspace(dace.StorageType.CPU_Heap, leftovers)
    return program, leftovers


@pytest.mark.parametrize("full", [False, True], ids=["pass", "canonicalize"])
@pytest.mark.parametrize("program", [index_filled_on_a_condition, index_filled_in_part], ids=["condition", "part"])
def test_a_guard_reads_only_what_is_written_on_every_path_to_it(program, full: bool):
    """fv3_dycore fills its index under a condition and scatters under the same one, but the guard ran outside. Like
    the guard of an array filled in part, it took the largest value the heap held as the size of its buffer."""
    sdfg = program.to_sdfg(simplify=True)
    if full:
        canonicalize(sdfg)
    else:
        ScatterToGuardedMaps().apply_pass(sdfg, {})
    sdfg.validate()
    n, m = 64, 40
    b = np.random.default_rng(3).random(m)
    for kind, repeated in ((3, False), (0, False), (0, True)):
        c = np.random.default_rng(4).permutation(m).astype(np.int64)
        c[1] = c[0] if repeated else c[1]
        a, expected = np.zeros(n), np.zeros(n)
        if kind < 3 or program is index_filled_in_part:
            for i in range(m):
                expected[c[i] + 1] = b[i]
        arguments = dict(a=a, b=b, c=c, kind=kind, N=n, M=m)
        run, leftovers = compiled_with_large_leftovers(copy.deepcopy(sdfg), **arguments)
        run(**arguments)
        np.testing.assert_array_equal(a, expected)


def test_a_scatter_whose_index_may_be_unwritten_stays_sequential():
    """The loop reads the index only where ``on`` holds, and it is filled on a condition: no check can read it."""

    @dace.program
    def maybe_unwritten(a: dace.float64[N], b: dace.float64[M], c: dace.int64[M], on: dace.int64[M], kind: dace.int64):
        ip = np.empty(M, dtype=np.int64)
        if kind < 3:
            for i in range(M):
                ip[i] = c[i] + 1
        else:
            ip[0] = 7
        for i in range(M):
            if on[i] > 0:
                a[ip[i]] = b[i]

    sdfg = maybe_unwritten.to_sdfg(simplify=True)
    ScatterToGuardedMaps().apply_pass(sdfg, {})
    sdfg.validate()
    assert not any(isinstance(n, ScatterConflictCheck) for n, unused in sdfg.all_nodes_recursive())
    scatters = [
        r
        for r in sdfg.all_control_flow_regions()
        if isinstance(r, LoopRegion) and any(n.data == "a" for st in r.states() for n in st.data_nodes())
    ]
    assert len(scatters) == 1


NW = dace.symbol("NW")
NT = dace.symbol("NT")


@dace.program
def scatter_through_index_rebuilt_every_round(a: dace.float64[N], b: dace.float64[N], shift: dace.int64[NT]):
    ip = np.zeros(N, dtype=np.int64)
    for t in range(NT):
        for i in range(NW):
            ip[i] = (i + shift[t]) % N
        for k in range(NW):
            a[ip[k]] = b[k] + t


def test_an_index_rebuilt_every_round_is_guarded_before_each_scatter():
    """nfa_frontier rebuilds its index array inside the loop that also scatters through it: the guard
    must run right before the scatter on the window it reads (the stale tail of ``ip`` repeats 0)."""
    sdfg = scatter_through_index_rebuilt_every_round.to_sdfg(simplify=True)
    ScatterToGuardedMaps().apply_pass(sdfg, {})
    sdfg.validate()

    check_state = next(s for n, s in sdfg.all_nodes_recursive() if isinstance(n, ScatterConflictCheck))
    assert isinstance(check_state.parent_graph, LoopRegion) and check_state.parent_graph.loop_variable == "t"
    check = next(n for n in check_state.nodes() if isinstance(n, ScatterConflictCheck))
    assert str(check_state.in_edges(check)[0].data.subset) == "0:NW"

    n, nw, nt = 16, 6, 3
    b = np.random.default_rng(3).random(n)
    shift = np.array([0, 5, 11], dtype=np.int64)
    a = np.zeros(n)
    sdfg(a=a, b=b, shift=shift, N=n, NW=nw, NT=nt)
    ref = np.zeros(n)
    for t in range(nt):
        for k in range(nw):
            ref[(k + shift[t]) % n] = b[k] + t
    assert np.allclose(a, ref)


NB2 = dace.symbol("NB2")


@dace.program
def map_through_index_rebuilt_every_round(a: dace.float64[NB2, N], b: dace.float64[NB2, N], ip0: dace.int64[NT, N]):
    ip = np.zeros(N, dtype=np.int64)
    for t in range(NT):
        for i in range(N):
            ip[i] = ip0[t, i] // 2
        for band in dace.map[0:NB2:2]:
            for k in range(N):
                a[band, ip[k]] = b[band, k] + t


def test_an_index_rebuilt_every_round_is_guarded_before_the_map_that_scatters():
    """qe_cegterg rebuilds its index array each round and scatters through it inside a map over bands. The guard ran
    after the last round, where nothing read its count, and the count became a program argument."""
    sdfg = map_through_index_rebuilt_every_round.to_sdfg(simplify=True)
    ScatterToGuardedMaps().apply_pass(sdfg, {})
    sdfg.validate()
    assert not [s for s in sdfg.free_symbols if "scatter_guard" in str(s)]
    check_state = next(s for n, s in sdfg.all_nodes_recursive() if isinstance(n, ScatterConflictCheck))
    assert isinstance(check_state.parent_graph, LoopRegion) and check_state.parent_graph.loop_variable == "t"

    rng = np.random.default_rng(5)
    n, bands = 16, 4
    # Rounds of distinct slots, of a slot written twice (the last write stays), and of distinct slots again
    ip0 = 2 * np.array([rng.permutation(n) for _ in range(3)])
    ip0[1, 3] = ip0[1, 9]
    b = rng.random((bands, n))
    a, ref = np.zeros((bands, n)), np.zeros((bands, n))
    sdfg(a=a, b=b, ip0=ip0, N=n, NB2=bands, NT=3)
    for t in range(3):
        for band in range(0, bands, 2):
            for k in range(n):
                ref[band, ip0[t, k] // 2] = b[band, k] + t
    assert np.array_equal(a, ref)


ROUNDS, BANDS, SLOTS = 3, 4, 16


def rounds_of_nested_scatters(name: str, index: str, shape: list[int], filled: str, read: str) -> dace.SDFG:
    """``for t: index[filled] = ip0[t, j]; for band in map: for i: a[band, gmap[read]] = b[band, i] + t``. The scatter
    loop sits in a nested SDFG that names ``index`` ``gmap``."""
    inner = dace.SDFG("scatter_body")
    inner.add_array("gmap", shape, dace.int64)
    for array in "xy":
        inner.add_array(array, [BANDS, SLOTS], dace.float64)
    for symbol in ("t", "band"):
        inner.add_symbol(symbol, dace.int64)
    scatter = LoopRegion("scatter", f"i < {SLOTS}", "i", "i = 0", "i = i + 1")
    inner.add_node(scatter, is_start_block=True)
    bind, store = scatter.add_state("bind", is_start_block=True), scatter.add_state("store")
    scatter.add_edge(bind, store, dace.InterstateEdge(assignments={"slot": f"gmap[{read}]"}))
    add = store.add_tasklet("add", {"v"}, {"o"}, "o = v + t")
    store.add_edge(store.add_read("x"), None, add, "v", dace.Memlet("x[band, i]"))
    store.add_edge(add, "o", store.add_write("y"), None, dace.Memlet("y[band, slot]"))

    sdfg = dace.SDFG(name)
    for array in "ab":
        sdfg.add_array(array, [BANDS, SLOTS], dace.float64)
    sdfg.add_array("ip0", [ROUNDS, SLOTS], dace.int64)
    sdfg.add_transient(index, shape, dace.int64)
    rounds = LoopRegion("rounds", f"t < {ROUNDS}", "t", "t = 0", "t = t + 1")
    sdfg.add_node(rounds, is_start_block=True)
    fill, bands = rounds.add_state("fill", is_start_block=True), rounds.add_state("bands")
    rounds.add_edge(fill, bands, dace.InterstateEdge())
    ranges = {"j": f"0:{SLOTS}"} | ({"row": f"0:{shape[0]}"} if "row" in filled else {})
    fill.add_mapped_tasklet(
        "copy",
        ranges,
        {"v": dace.Memlet("ip0[t, j]")},
        "o = v",
        {"o": dace.Memlet(f"{index}[{filled}]")},
        external_edges=True,
    )
    entry, exit_node = bands.add_map("bands", {"band": f"0:{BANDS}"})
    body = bands.add_nested_sdfg(inner, {"gmap", "x"}, {"y"}, {"t": "t", "band": "band"})
    whole = ", ".join(f"0:{size}" for size in shape)
    bands.add_memlet_path(bands.add_read(index), entry, body, dst_conn="gmap", memlet=dace.Memlet(f"{index}[{whole}]"))
    bands.add_memlet_path(bands.add_read("b"), entry, body, dst_conn="x", memlet=dace.Memlet(f"b[band, 0:{SLOTS}]"))
    bands.add_memlet_path(
        body, exit_node, bands.add_write("a"), src_conn="y", memlet=dace.Memlet(f"a[band, 0:{SLOTS}]")
    )
    return sdfg


def checked_windows(sdfg: dace.SDFG) -> list[tuple[str, str]]:
    """The loop each conflict check runs in and what it reads."""
    checks = [(n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, ScatterConflictCheck)]
    return [(s.parent_graph.label, str(s.in_edges(n)[0].data)) for n, s in checks]


def assert_rounds_are_right(sdfg: dace.SDFG, round_with_duplicate: int = 1, **more: np.ndarray) -> None:
    """Rounds of distinct slots, and one of a slot written twice (the last write stays)."""
    rng = np.random.default_rng(11)
    ip0 = np.array([rng.permutation(SLOTS) for _ in range(ROUNDS)])
    ip0[round_with_duplicate, 3] = ip0[round_with_duplicate, 9]
    b = rng.random((BANDS, SLOTS))
    a, ref = np.zeros((BANDS, SLOTS)), np.zeros((BANDS, SLOTS))
    sdfg(a=a, b=b, ip0=ip0, **more)
    for t in range(ROUNDS):
        for i in range(SLOTS):
            ref[:, ip0[t, i]] = b[:, i] + t
    assert np.array_equal(a, ref)


def test_a_rebuilt_index_is_checked_under_its_outer_name():
    """The nest names the index ``gmap``, the loop that rebuilds it ``order``."""
    sdfg = rounds_of_nested_scatters("rebuilt_under_another_name", "order", [SLOTS], "j", "i")
    ScatterToGuardedMaps().apply_pass(sdfg, {})
    sdfg.validate()
    assert checked_windows(sdfg) == [("rounds", f"order[0:{SLOTS}]")]
    assert not [s for s in sdfg.free_symbols if "scatter_guard" in str(s)]
    assert_rounds_are_right(sdfg)


@pytest.mark.parametrize("condition, region", [(None, "rounds"), ("t < 9", "scatter_body")], ids=["always", "maybe"])
def test_an_index_copied_in_a_nested_sdfg_is_checked_before_the_map(condition: str | None, region: str):
    """qe_cegterg fills ``gmap`` by a map whose body copies one element in a nested SDFG. The check runs once before the
    band map. Where the body may skip the copy it runs in the map, right before the loop that reads the index."""
    sdfg = rounds_of_nested_scatters("rebuilt_by_a_nested_copy", "order", [SLOTS], "j", "i")
    fill = next(s for s in sdfg.states() if s.label == "fill")
    fill.remove_nodes_from(list(fill.nodes()))
    body = dace.SDFG("copy_one")
    body.add_array("values", [ROUNDS, SLOTS], dace.int64)
    body.add_array("order", [SLOTS], dace.int64)
    for symbol in "tj":
        body.add_symbol(symbol, dace.int64)
    if condition is None:
        copy_state = body.add_state()
    else:
        branch = ControlFlowRegion("copied", sdfg=body)
        block = ConditionalBlock("maybe")
        body.add_node(block, is_start_block=True)
        block.add_branch(CodeBlock(condition), branch)
        copy_state = branch.add_state()
    copy_state.add_nedge(
        copy_state.add_read("values"), copy_state.add_write("order"), dace.Memlet("values[t, j] -> [j]")
    )
    entry, exit_node = fill.add_map("copy", {"j": f"0:{SLOTS}"})
    nest = fill.add_nested_sdfg(body, {"values"}, {"order"}, {"t": "t", "j": "j"})
    read = dace.Memlet(f"ip0[0:{ROUNDS}, 0:{SLOTS}]")
    fill.add_memlet_path(fill.add_read("ip0"), entry, nest, dst_conn="values", memlet=read)
    fill.add_memlet_path(nest, exit_node, fill.add_write("order"), src_conn="order", memlet=dace.Memlet("order[j]"))
    sdfg.validate()

    ScatterToGuardedMaps().apply_pass(sdfg, {})
    sdfg.validate()
    assert [where for where, window in checked_windows(sdfg)] == [region]
    assert_rounds_are_right(sdfg)


def test_an_unrelated_outer_array_of_the_same_name_is_not_checked_instead():
    """An outer ``gmap`` holds distinct values and feeds nothing: checking it would miss the duplicate in ``order``."""
    sdfg = rounds_of_nested_scatters("rebuilt_beside_a_namesake", "order", [SLOTS], "j", "i")
    sdfg.add_array("gmap", [SLOTS], dace.int64)
    sdfg.add_array("seen", [1], dace.int64)
    last = sdfg.add_state_after(next(iter(sdfg.nodes())), "last")
    last.add_nedge(last.add_read("gmap"), last.add_write("seen"), dace.Memlet("gmap[2] -> [0]"))
    ScatterToGuardedMaps().apply_pass(sdfg, {})
    sdfg.validate()
    assert checked_windows(sdfg) == [("rounds", f"order[0:{SLOTS}]")]
    assert_rounds_are_right(sdfg, gmap=np.arange(SLOTS), seen=np.zeros(1, np.int64))


def test_a_rebuilt_index_that_is_one_row_of_a_table_is_checked_on_that_row():
    sdfg = rounds_of_nested_scatters("rebuilt_row", "order", [2, SLOTS], "1, j", "1, i")
    ScatterToGuardedMaps().apply_pass(sdfg, {})
    sdfg.validate()
    assert checked_windows(sdfg) == [("rounds", f"order[1, 0:{SLOTS}]")]
    assert_rounds_are_right(sdfg)


@pytest.mark.parametrize("round_with_duplicate", [0, 2])
def test_a_slice_passed_into_the_nest_is_checked_where_the_scatter_reads(round_with_duplicate: int):
    """The edge names ``order[16:32]``, the scatter reads ``gmap[16 + i]``: a connector describes the whole container,
    so both are the second half. The first half never holds a duplicate, the second half does in one round."""
    sdfg = rounds_of_nested_scatters(
        f"rebuilt_slice_{round_with_duplicate}", "order", [2 * SLOTS], f"j + {SLOTS}", f"i + {SLOTS}"
    )
    bands = next(s for s in sdfg.states() if s.label == "bands")
    for edge in bands.edges():
        if edge.data.data == "order":
            edge.data = dace.Memlet(f"order[{SLOTS}:{2 * SLOTS}]")
    fill = next(s for s in sdfg.states() if s.label == "fill")
    ones = {"o": dace.Memlet("order[j]")}
    fill.add_mapped_tasklet("first_half", {"j": f"0:{SLOTS}"}, {}, "o = j", ones, external_edges=True)
    ScatterToGuardedMaps().apply_pass(sdfg, {})
    sdfg.validate()
    assert checked_windows(sdfg) == [("rounds", f"order[{SLOTS}:{2 * SLOTS}]")]
    assert_rounds_are_right(sdfg, round_with_duplicate)


def test_a_connector_that_is_not_the_whole_container_is_checked_in_the_nest():
    """``order[8:24]`` passed as an array of 16: inner element 0 is outer element 8, so no window translates."""
    sdfg = rounds_of_nested_scatters("rebuilt_part", "order", [2 * SLOTS], "j", "i")
    nest = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG))
    scatter = next(iter(nest.sdfg.nodes()))
    window = guarded_scatter._scatter_idx_targets_for_loop(scatter, nest.sdfg, window_1d=True)["gmap"][1]
    whole = index_site(sdfg, scatter, "gmap", window)
    assert (whole.anchor.label, whole.name) == ("bands", "order")
    nest.sdfg.arrays["gmap"].set_shape([SLOTS])
    part = index_site(sdfg, scatter, "gmap", window)
    assert part.anchor is scatter and part.name == "gmap"


def test_a_rebuilt_index_whose_row_moves_with_the_map_is_checked_in_the_map():
    """Every band scatters through a row of its own: no one window ahead of the map holds them all."""
    sdfg = rounds_of_nested_scatters("rebuilt_row_per_band", "order", [BANDS, SLOTS], "row, j", "band, i")
    ScatterToGuardedMaps().apply_pass(sdfg, {})
    sdfg.validate()
    assert checked_windows(sdfg) == [("scatter_body", f"gmap[band, 0:{SLOTS}]")]
    assert_rounds_are_right(sdfg)


@pytest.mark.parametrize("read, checks", [("i", 1), ("band, i", 0)])
def test_on_the_gpu_no_check_runs_inside_a_kernel(read: str, checks: int):
    """In a kernel the check compares every pair on one thread: the loop whose row moves with the map stays a loop,
    and the check ahead of the map stays."""
    shape, filled = ([SLOTS], "j") if checks else ([BANDS, SLOTS], "row, j")
    sdfg = rounds_of_nested_scatters(f"rebuilt_for_the_gpu_{checks}", "order", shape, filled, read)
    ScatterToGuardedMaps(target="gpu").apply_pass(sdfg, {})
    sdfg.validate()
    assert [where for where, what in checked_windows(sdfg)] == ["rounds"] * checks
    body = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG))
    maps = [n for n, _ in body.sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert len(maps) == checks, "only a checked scatter is lifted"
    assert_rounds_are_right(sdfg)


# Reproducer (never remove): ScatterToGuardedMaps aborted on a colliding index by default instead of running the
# original loop, though the paper's Guarded class selects the parallel or the original loop (camera-ready item 6)
def test_by_default_a_colliding_index_runs_the_original_loop():
    sdfg = tsvc_vas.to_sdfg(simplify=True)
    sdfg.name = "scatter_collision_runs_the_original_loop"
    ScatterToGuardedMaps().apply_pass(sdfg, {})
    sdfg.validate()
    assert any(isinstance(n, ConditionalBlock) for n in sdfg.all_control_flow_blocks()), "no versioned scatter"

    n = 64
    ip = _make_permutation(n, seed=4)
    ip[50] = ip[3]
    a, b = np.zeros(n), np.random.default_rng(4).random(n)
    sdfg(a=a, b=b, ip=ip, N=n)
    ref = np.zeros(n)
    for i in range(n):
        ref[ip[i]] = b[i]
    assert np.array_equal(a, ref)


@dace.program
def scatter_columns_through_local_map(src: dace.float64[K, N], base: dace.int64[N], out: dace.float64[K, N]):
    local = base + 1
    box = np.zeros((K, N + 1))
    for i in range(N):
        box[:, local[i]] = src[:, i]
    out[:, :] = box[:, 1:]


@dace.program
def fancy_scatter(src: dace.float64[N], idx: dace.int64[N], out: dace.float64[N]):
    box = np.zeros(N)
    box[idx] = src
    out[:] = box * 2.0


def test_one_index_over_fixed_slabs_is_guarded_on_the_local_index_where_it_is_used():
    """``box[:, local[i]]``: a program-filled index between local buffers; duplicates keep the last store."""
    sdfg = scatter_columns_through_local_map.to_sdfg(simplify=True)
    canonicalize(sdfg)
    checks = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ScatterConflictCheck)]
    assert len(checks) == 1, "the local index is checked once, before its loop"
    n, k = 16, 3
    src = np.random.default_rng(0).random((k, n))
    for base in (np.roll(np.arange(n), 3), np.zeros(n, np.int64)):
        expected = np.zeros((k, n + 1))
        for i in range(n):
            expected[:, base[i] + 1] = src[:, i]
        out = np.zeros((k, n))
        sdfg(src=src, base=base.astype(np.int64), out=out, N=n, K=k)
        assert np.allclose(out, expected[:, 1:])


def test_a_fancy_index_store_is_guarded():
    """``box[idx] = src`` lowers to a tasklet writing through its index input."""
    sdfg = fancy_scatter.to_sdfg(simplify=True)
    canonicalize(sdfg)
    assert any(isinstance(n, ScatterConflictCheck) for n, _ in sdfg.all_nodes_recursive())
    n = 16
    src = np.random.default_rng(0).random(n)
    for idx in (np.roll(np.arange(n), 5), np.full(n, 2)):
        expected = np.zeros(n)
        for i in range(n):
            expected[idx[i]] = src[i]
        out = np.zeros(n)
        sdfg(src=src, idx=idx.astype(np.int64), out=out, N=n)
        assert np.allclose(out, 2.0 * expected)


def test_index_written_after_the_scatter_is_checked_before_it():
    n = 5

    @dace.program
    def index_rewritten_later(z: dace.float64[n], x: dace.float64[n], p: dace.int64[n], q: dace.int64[n]):
        for i in range(n):
            z[p[i]] = x[i]
        p[:] = q

    sdfg = index_rewritten_later.to_sdfg(simplify=False)
    ScatterToGuardedMaps().apply_pass(sdfg, {})
    assert not any(name.startswith("__scatter_guard_check") for name in sdfg.free_symbols)


def test_scatter_writing_its_own_index_stays_a_loop():
    n = 5

    @dace.program
    def own_index(z: dace.float64[n], x: dace.float64[n], p: dace.int64[n]):
        for i in range(n):
            z[p[i]] = x[i]
            p[i] = 0

    sdfg = own_index.to_sdfg(simplify=False)
    assert not ScatterToGuardedMaps().apply_pass(sdfg, {})


def test_a_span_between_loaded_bounds_is_not_a_scatter():
    n = 5

    @dace.program
    def spans(x: dace.float64[n], z: dace.float64[n], st: dace.int64[3]):
        for g in range(2):
            for j in range(st[g], st[g + 1]):
                x[j] = z[j] + g

    sdfg = spans.to_sdfg(simplify=False)
    canonicalize(sdfg, target="cpu")
    assert not any(
        isinstance(node, nodes.MapEntry) and "guard" in (node.specialization_hint or "")
        for node, _ in sdfg.all_nodes_recursive()
    )


def test_a_refusal_off_the_scatter_contract_filters_without_a_record():
    # Reproducer: the kind filter applied only to loops in ``session.refusals``, so a session without the record (or
    # one that forgot the loop) let a loop refused for another reason through to the contract probe.
    sdfg = tsvc_vas.to_sdfg(simplify=True)
    loop = detect_scatter_loops_and_idx_arrays(sdfg)[0][0]
    other = Verdict(False, LoopRefusal(Refusal.UNSUPPORTED_BODY, "a break"))
    waived = Verdict(True, None)

    def verdict(self, loop, arrays=frozenset(), reads=frozenset(), private=frozenset()):
        return waived if arrays else other

    with mock.patch.object(ProbeSession, "verdict", autospec=True, side_effect=verdict):
        assert not needs_contract(sdfg, loop, [], ProbeSession())
        waived_kind = Verdict(False, LoopRefusal(Refusal.NON_UNIQUE_WRITE, "scatter"))
        other = waived_kind
        assert needs_contract(sdfg, loop, [], ProbeSession())


@dace.program
def scatter_through_a_narrowed_index(idx: dace.int64[N], b: dace.float64[N], out: dace.float64[4]):
    for i in range(N):
        k = idx[i]
        out[k % 4] = b[i]


@dace.program
def scatter_reading_the_index_at_a_scaled_slot(idx: dace.int64[N], b: dace.float64[N], out: dace.float64[N]):
    for i in range(N):
        out[idx[C * i]] = b[i]


@dace.program
def two_scatters_into_one_target(
    idx: dace.int64[N], jdx: dace.int64[N], b: dace.float64[N], d: dace.float64[N], out: dace.float64[N]
):
    for i in range(N):
        out[idx[i]] = b[i]
        out[jdx[i]] = d[i]


@dace.program
def two_columns_of_one_scatter(idx: dace.int64[N], b: dace.float64[N], d: dace.float64[N], out: dace.float64[N, 2]):
    for i in range(N):
        out[idx[i], 0] = b[i]
        out[idx[i], 1] = d[i]


@dace.program
def two_pairs_into_one_target(
    x: dace.int64[N], y: dace.int64[N], b: dace.float64[N], d: dace.float64[N], out: dace.float64[N, N]
):
    for i in range(N):
        out[x[i], y[i]] = b[i]
        out[y[i], x[i]] = d[i]


@dace.program
def index_rewritten_between_scatters(
    idx: dace.int64[N], f: dace.int64[N], g: dace.int64[N], b: dace.float64[N], x: dace.float64[N], y: dace.float64[N]
):
    idx[:] = f
    for i in range(N):
        x[idx[i]] = b[i]
    idx[:] = g
    for i in range(N):
        y[idx[i]] = b[i]


def test_a_store_narrowing_its_loaded_index_is_no_scatter():
    """A permutation says nothing of ``out[k % 4]``: the guard would pass and iterations would race on the slot."""
    assert not detect_scatter_idx_arrays(scatter_through_a_narrowed_index.to_sdfg(simplify=True))


def test_an_index_read_whose_scale_may_be_zero_is_no_scatter():
    """``C == 0`` reads one element every iteration, so a permutation does not separate them."""
    assert not detect_scatter_idx_arrays(scatter_reading_the_index_at_a_scaled_slot.to_sdfg(simplify=True))


def test_two_index_arrays_into_one_target_are_no_scatter():
    """Two permutations are each distinct, not distinct from each other."""
    assert not detect_scatter_idx_arrays(two_scatters_into_one_target.to_sdfg(simplify=True))


def test_two_constant_columns_of_one_index_stay_keyed_and_two_index_pairs_do_not():
    assert len(detect_scatter_loops_and_idx_arrays(two_columns_of_one_scatter.to_sdfg(simplify=True))[3]) == 2
    assert not detect_scatter_loops_and_idx_arrays(two_pairs_into_one_target.to_sdfg(simplify=True))[0]


def test_a_hoisted_count_is_not_read_ahead_of_its_guard():
    """The first scatter dispatches on its own guard; the guard hoisted for the second runs after that scatter."""
    sdfg = index_rewritten_between_scatters.to_sdfg(simplify=True)
    canonicalize(sdfg)
    n = 8
    f, g = _make_permutation(n, 1).astype(np.int64), _make_permutation(n, 2).astype(np.int64)
    b, x, y = np.arange(1.0, n + 1), np.zeros(n), np.zeros(n)
    sdfg(idx=np.zeros(n, np.int64), f=f, g=g, b=b, x=x, y=y, N=n)
    expected_x, expected_y = np.zeros(n), np.zeros(n)
    expected_x[f], expected_y[g] = b, b
    assert np.array_equal(x, expected_x) and np.array_equal(y, expected_y)


def test_an_index_only_a_nested_sdfg_names_is_guarded_there():
    """The owner passes the index through a connector, so the root has no array of that name to hoist a guard to."""
    inner = dace.SDFG("scatter_through_a_connector_inner")
    inner.add_array("inner_idx", [8], dace.int64)
    inner.add_array("inner_b", [8], dace.float64)
    inner.add_array("inner_out", [8], dace.float64)
    inner.add_symbol("k", dace.int64)
    loop = LoopRegion("scatter", "i < 8", "i", "i = 0", "i = i + 1")
    inner.add_node(loop, is_start_block=True)
    bind = loop.add_state("bind", is_start_block=True)
    store = loop.add_state("store")
    loop.add_edge(bind, store, dace.InterstateEdge(assignments={"k": "inner_idx[i]"}))
    tasklet = store.add_tasklet("copy", {"v": None}, {"o": None}, "o = v")
    store.add_edge(store.add_read("inner_b"), None, tasklet, "v", dace.Memlet("inner_b[i]"))
    store.add_edge(tasklet, "o", store.add_write("inner_out"), None, dace.Memlet("inner_out[k]"))
    outer = dace.SDFG("scatter_through_a_connector")
    for name, dtype in (("P", dace.int64), ("B", dace.float64), ("O", dace.float64)):
        outer.add_array(name, [8], dtype)
    state = outer.add_state(is_start_block=True)
    nest = state.add_nested_sdfg(inner, {"inner_idx": None, "inner_b": None}, {"inner_out": None})
    state.add_edge(state.add_read("P"), None, nest, "inner_idx", dace.Memlet("P[0:8]"))
    state.add_edge(state.add_read("B"), None, nest, "inner_b", dace.Memlet("B[0:8]"))
    state.add_edge(nest, "inner_out", state.add_write("O"), None, dace.Memlet("O[0:8]"))
    ScatterToGuardedMaps().apply_pass(outer, {})
    assert any(isinstance(n, ScatterConflictCheck) for st in inner.states() for n in st.nodes())
    out = np.zeros(8)
    outer(P=np.arange(8, dtype=np.int64)[::-1].copy(), B=np.arange(8.0), O=out)
    assert np.array_equal(out, np.arange(8.0)[::-1])


@dace.program
def chained_scatter_into_a_transient(c: dace.float64[N], nl: dace.int64[N], igk: dace.int64[N], out: dace.float64[N]):
    buf = np.zeros(N, dtype=np.float64)
    for i in range(N):
        buf[nl[igk[i]]] = c[i]
    out[:] = 2.0 * buf


def test_a_transient_scattered_through_an_index_of_an_index_is_guarded_on_both():
    """vloc_psi_k_acc's ``psic[nl[igk[i]]] = c[i]``: the target is a transient read after the loop, not loop scratch,
    and the slot is injective when ``igk`` and ``nl`` both are. The parallel branch matches the loop on permutations,
    the sequential one on a repeated slot."""
    sdfg = chained_scatter_into_a_transient.to_sdfg(simplify=True)
    assert {"nl", "igk"} <= set(detect_scatter_idx_arrays(sdfg))
    canonicalize(sdfg)
    n = 16
    c = np.random.default_rng(0).random(n)
    for nl, igk in ((_make_permutation(n, 1), _make_permutation(n, 2)), (np.zeros(n, np.int64), np.arange(n))):
        expected = np.zeros(n)
        for i in range(n):
            expected[nl[igk[i]]] = c[i]
        out = np.zeros(n)
        sdfg(c=c, nl=nl.astype(np.int64), igk=igk.astype(np.int64), out=out, N=n)
        assert np.allclose(out, 2.0 * expected)


@dace.program
def column_updated_in_place(x: dace.float64[N, N], ib: dace.int64[N], out: dace.float64[N, N]):
    buf = np.ones((N, N), dtype=np.float64)
    for i in range(N):
        c = ib[i]
        buf[:, c] = buf[:, c] * x[:, i]
    out[:] = buf


def test_a_transient_column_updated_in_place_through_an_index_is_guarded():
    """vexx_bp_k_gpu's ``big_result_d(:, ibnd)``, ``ibnd = ibands(i)``: the loop reads the transient only in the column
    it writes, so distinct ``ibnd`` keep every iteration to its own column. The read made it "state the loop consults"
    and the loop stayed unproven."""
    sdfg = column_updated_in_place.to_sdfg(simplify=True)
    assert "ib" in set(detect_scatter_idx_arrays(sdfg))
    canonicalize(sdfg)
    n = 12
    x = np.random.default_rng(1).random((n, n))
    for ib in (_make_permutation(n, 3), np.zeros(n, np.int64)):
        expected = np.ones((n, n))
        for i in range(n):
            expected[:, ib[i]] *= x[:, i]
        out = np.zeros((n, n))
        sdfg(x=x, ib=ib.astype(np.int64), out=out, N=n)
        assert np.allclose(out, expected)


@dace.program
def shifted_chained_scatter(c: dace.float64[N], nl: dace.int64[N], igk: dace.int64[N], out: dace.float64[N]):
    for i in range(N):
        out[nl[igk[i] - 1] - 1] = c[i]


def test_a_scatter_through_a_shifted_index_of_an_index_is_guarded_on_both():
    """vexx_bp_k_gpu's ``temppsic_d(dfftt%nl(igk_exx(j))) = ...``: Fortran's 1-based ``nl(igk(j))`` lowers to
    ``nl[igk_j - 1]``, a shifted inner index that is as injective as ``nl[igk_j]``. It was left an unproven loop."""
    sdfg = shifted_chained_scatter.to_sdfg(simplify=True)
    assert {"nl", "igk"} <= set(detect_scatter_idx_arrays(sdfg))
    canonicalize(sdfg)
    n = 16
    c = np.random.default_rng(0).random(n)
    for nl, igk in ((_make_permutation(n, 1), _make_permutation(n, 2)), (np.zeros(n, np.int64), np.arange(n))):
        expected = np.zeros(n)
        for i in range(n):
            expected[nl[igk[i]]] = c[i]
        out = np.zeros(n)
        sdfg(c=c, nl=(nl + 1).astype(np.int64), igk=(igk + 1).astype(np.int64), out=out, N=n)
        assert np.allclose(out, expected)


@dace.program
def two_planes_through_a_shifted_chain(
    c: dace.float64[N], d: dace.float64[N], nl: dace.int64[N], igk: dace.int64[N], out: dace.float64[N, 2]
):
    for i in range(N):
        out[nl[igk[i] - 1] - 1, 0] = c[i]
        out[nl[igk[i] - 1] - 1, 1] = d[i]


def test_two_planes_of_one_shifted_chain_are_guarded_on_both():
    """vexx_bp_k_gpu's non-collinear ``temppsic_nc_d(nl(igk(j)), 1)`` and ``(.., 2)``: two stores apart by a constant
    plane never meet, so the index chain alone decides. The second slot made the loop no scatter."""
    sdfg = two_planes_through_a_shifted_chain.to_sdfg(simplify=True)
    assert {"nl", "igk"} <= set(detect_scatter_idx_arrays(sdfg))
    canonicalize(sdfg)
    n = 16
    rng = np.random.default_rng(2)
    c, d = rng.random(n), rng.random(n)
    for nl, igk in ((_make_permutation(n, 1), _make_permutation(n, 2)), (np.zeros(n, np.int64), np.arange(n))):
        expected = np.zeros((n, 2))
        for i in range(n):
            expected[nl[igk[i]], 0] = c[i]
            expected[nl[igk[i]], 1] = d[i]
        out = np.zeros((n, 2))
        sdfg(c=c, d=d, nl=(nl + 1).astype(np.int64), igk=(igk + 1).astype(np.int64), out=out, N=n)
        assert np.allclose(out, expected)


@dace.program
def melt_through_species_tables(q: dace.float64[N, 5, 64], d: dace.float64[N, 64]):
    iphase = np.empty((5,), dtype=np.int32)
    imelt = np.empty((5,), dtype=np.int32)
    iphase[0] = 1
    iphase[1] = 2
    iphase[2] = 1
    iphase[3] = 2
    iphase[4] = 0
    imelt[0] = 1
    imelt[1] = 2
    imelt[2] = 3
    imelt[3] = 2
    imelt[4] = -99
    for jm in range(5):
        if iphase[jm] == 2:
            jmelt = imelt[jm]
            q[:, jmelt, :] = np.where(d > 0.5, q[:, jmelt, :] + d, q[:, jmelt, :])


# Reproducer: the sequential fallback's private copy of a constant table held no values (CloudSC melting, ault 926868)
def test_the_sequential_fallback_reads_a_constant_table_it_shares():
    """CloudSC's melting loop: ice and snow (``iphase == 2``) both melt into one species (``imelt``), so the scatter
    check routes to the sequential copy. That copy must read the promoted ``iphase`` table, not an empty duplicate."""
    sdfg = melt_through_species_tables.to_sdfg()
    canonicalize(sdfg, target="cpu")
    rng = np.random.default_rng(0)
    q, d = rng.random((7, 5, 64)), rng.random((7, 64))
    expected = q.copy()
    for jm, target in ((1, 2), (3, 2)):  # the species of phase 2 and where each melts
        expected[:, target, :] = np.where(d > 0.5, expected[:, target, :] + d, expected[:, target, :])
    sdfg(q=q, d=d, N=7)
    assert np.allclose(q, expected)


@dace.program
def scatters_through_two_rows(a: dace.float64[N], b: dace.float64[N], x: dace.float64[N], idx: dace.int64[2, N]):
    for i in range(N):
        a[idx[0, i]] = x[i]
    for i in range(N):
        b[idx[1, i]] = x[i]


# Reproducer: the second row's guard was refused as a duplicate of the first and its loop lifted unchecked
def test_two_rows_of_one_index_table_are_each_checked():
    sdfg = scatters_through_two_rows.to_sdfg(simplify=True)
    ScatterToGuardedMaps().apply_pass(sdfg, {})
    dispatches = [b for b in sdfg.all_control_flow_regions() if isinstance(b, ConditionalBlock)]
    assert len({d.branches[0][0].as_string for d in dispatches}) == 2
    n = 4096
    # The second row names every slot twice, half the array apart: two threads store it out of order
    idx = np.stack([_make_permutation(n, 3), np.arange(n) % (n // 2)]).astype(np.int64)
    x, a, b = np.arange(n, dtype=np.float64) + 1, np.zeros(n), np.zeros(n)
    sdfg(a=a, b=b, x=x, idx=idx, N=n)
    ref_a, ref_b = np.zeros(n), np.zeros(n)
    for i in range(n):
        ref_a[idx[0, i]] = x[i]
        ref_b[idx[1, i]] = x[i]
    assert np.array_equal(a, ref_a) and np.array_equal(b, ref_b)


@dace.program
def pair_scatter_beside_another_index(
    a: dace.float64[N, N], b: dace.float64[N], x: dace.float64[N], p: dace.int64[N], q: dace.int64[N], r: dace.int64[N]
):
    for i in range(N):
        a[p[i], q[i]] = x[i]
        b[r[i]] = x[i]


# Reproducer: the check of the (p, q) pairs also waived the conflicts of the store through r
def test_a_pair_key_does_not_answer_for_a_store_through_another_index():
    sdfg = pair_scatter_beside_another_index.to_sdfg(simplify=True)
    assert ScatterToGuardedMaps().apply_pass(sdfg, {}) is None
    assert _count_loop_regions(sdfg) == 1 and _count_map_entries(sdfg) == 0


@dace.program
def chained_scatter_through_a_column(
    c: dace.float64[N], nl: dace.int64[N], igk: dace.int64[N, 2], out: dace.float64[N]
):
    for i in range(N):
        out[nl[igk[i, 0]]] = c[i]


# Reproducer: ``igk``'s column cannot be scanned, and the check of ``nl`` alone lifted the loop
def test_a_chain_whose_inner_index_cannot_be_checked_stays_a_loop():
    sdfg = chained_scatter_through_a_column.to_sdfg(simplify=True)
    assert ScatterToGuardedMaps().apply_pass(sdfg, {}) is None
    assert _count_loop_regions(sdfg) == 1 and _count_map_entries(sdfg) == 0


if __name__ == "__main__":
    test_a_refusal_off_the_scatter_contract_filters_without_a_record()
    test_by_default_a_colliding_index_runs_the_original_loop()
    test_the_sequential_fallback_clone_is_pinned_by_the_guard()
    test_detect_finds_single_scatter()
    test_detect_finds_each_distinct_idx_array()
    test_detect_returns_empty_for_elementwise()
    test_scatter_kernel_guarded_and_parallelized(*SCATTER_KERNEL_CASES[0])
    test_scatter_kernel_guarded_and_parallelized(*SCATTER_KERNEL_CASES[1])
    test_scatter_kernel_guarded_and_parallelized(*SCATTER_KERNEL_CASES[2])
    test_two_distinct_scatters_get_individual_guards()
    test_detect_inline_subscript_symbolic_stride_scatter()
    test_detect_strided_interstate_binding_scatter()
    test_symbolic_stride_scatter_guarded_and_parallelized(*SYMBOLIC_STRIDE_CASES[0])
    test_symbolic_stride_scatter_guarded_and_parallelized(*SYMBOLIC_STRIDE_CASES[1])
    test_detect_and_lift_nested_map_scatter()
    test_no_scatter_elementwise_no_op_modified_skips_global_permissive_lift()
    test_carry_loop_not_permissively_lifted_by_scatter_pass()
    test_idempotent_on_already_guarded_sdfg()
    test_else_branch_permutation_takes_parallel_path()
    test_else_branch_duplicate_idx_takes_sequential_path()
    test_else_branch_dispatcher_emits_both_branches()
    test_parallel_branch_keeps_loop_scratch_transients_private_to_each_iteration()
    test_no_conflict_guard_survives_full_canonicalize(tsvc_s4113)
    test_no_conflict_guard_survives_full_canonicalize(tsvc_s491)
    test_no_conflict_guard_survives_full_canonicalize(tsvc_vas)
    test_a_scatter_inside_a_map_is_dispatched_outside_the_map(False)
    test_a_scatter_inside_a_map_is_dispatched_outside_the_map(True)
    test_a_sliced_guard_hoisted_out_of_a_map_feeds_the_dispatcher_inside_it(False)
    test_a_sliced_guard_hoisted_out_of_a_map_feeds_the_dispatcher_inside_it(True)
    test_an_index_rebuilt_every_round_is_guarded_before_each_scatter()
    test_a_store_narrowing_its_loaded_index_is_no_scatter()
    test_an_index_read_whose_scale_may_be_zero_is_no_scatter()
    test_two_index_arrays_into_one_target_are_no_scatter()
    test_two_constant_columns_of_one_index_stay_keyed_and_two_index_pairs_do_not()
    test_a_hoisted_count_is_not_read_ahead_of_its_guard()
    test_an_index_only_a_nested_sdfg_names_is_guarded_there()
    test_the_contract_waives_only_the_scatter_and_a_carried_counter_stays_sequential()
    test_a_direct_store_beside_the_scatter_is_not_under_its_contract()
    with pytest.MonkeyPatch.context() as mp:
        test_the_contract_probes_read_each_sdfgs_facts_once(mp)
    test_one_index_over_fixed_slabs_is_guarded_on_the_local_index_where_it_is_used()
    test_a_fancy_index_store_is_guarded()
    test_index_written_after_the_scatter_is_checked_before_it()
    test_scatter_writing_its_own_index_stays_a_loop()
    test_a_span_between_loaded_bounds_is_not_a_scatter()
    test_a_transient_scattered_through_an_index_of_an_index_is_guarded_on_both()
    test_a_transient_column_updated_in_place_through_an_index_is_guarded()
    test_a_scatter_through_a_shifted_index_of_an_index_is_guarded_on_both()
    test_two_planes_of_one_shifted_chain_are_guarded_on_both()
    test_the_sequential_fallback_reads_a_constant_table_it_shares()
    test_two_rows_of_one_index_table_are_each_checked()
    test_a_pair_key_does_not_answer_for_a_store_through_another_index()
    test_a_chain_whose_inner_index_cannot_be_checked_stays_a_loop()
