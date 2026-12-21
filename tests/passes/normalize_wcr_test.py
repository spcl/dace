# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for
:class:`~dace.transformation.passes.canonicalize.normalization.normalize_wcr.NormalizeWCR`.

The pass rewrites a masked/nested scalar reduction emitted as an in-nsdfg WCR into a
write-only output connector (the ``azimint_naive`` shape) into the seeded-body-local +
AccessNode-sourced map-exit-WCR shape that survives downstream canonicalization. It must
be value-preserving on the untransformed baseline for every kernel it touches, and a
no-op on a second run.
"""

import copy
import os

# Four threads, not one: a reduction lowered onto a Map that carries a dependence is right on one
# thread and wrong on many, so pinning to 1 hides exactly the defect these assertions exist to
# catch. Four exposes it without oversubscribing the box under xdist.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")

import uuid

import numpy as np
import pytest

import dace
from dace.config import set_temporary
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.dealias import convert_legacy_nested_sdfgs
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from tests.corpus import corpus_suite as CS
from tests.npbench.misc.azimint_naive_test import dace_azimint_naive
from tests.sdfg.cfg_list_in_place_test import assert_tree_consistent


def assert_cfg_list_matches_reset(sdfg: dace.SDFG) -> None:
    """The kept CFG list and ids equal a fresh copy's after ``reset_cfg_list``, and every parent pointer holds."""
    fresh = copy.deepcopy(sdfg)
    fresh.reset_cfg_list()
    kept = [(type(r).__name__, r.label, r.cfg_id) for r in sdfg.cfg_list]
    assert kept == [(type(r).__name__, r.label, r.cfg_id) for r in fresh.cfg_list]
    assert_tree_consistent(sdfg)


def _write_only_scalar_wcr_conns(sdfg: dace.SDFG):
    """Every write-only nsdfg output connector still fed by an in-body scalar WCR."""
    out = []
    for sd in sdfg.all_sdfgs_recursive():
        for st in sd.states():
            for n in st.nodes():
                if not isinstance(n, nodes.NestedSDFG):
                    continue
                for oc in n.out_connectors:
                    if oc in n.in_connectors:
                        continue
                    for ist in n.sdfg.states():
                        out.extend(
                            oc
                            for e in ist.edges()
                            if e.data is not None
                            and e.data.wcr is not None
                            and e.data.data == oc
                            and e.data.subset is not None
                            and e.data.subset.num_elements() == 1
                        )
    return out


def _wcr_edges(sdfg: dace.SDFG, single: bool):
    """WCR edges whose subset is single-element (``single=True``) or multi-element."""
    out = []
    for sd in sdfg.all_sdfgs_recursive():
        for st in sd.states():
            for e in st.edges():
                if e.data is not None and e.data.wcr is not None and e.data.subset is not None:
                    if (e.data.subset.num_elements() == 1) == single:
                        out.append(e)
    return out


# Corpus tests: value-preservation on the untransformed baseline (normalize only).
# The polybench kernels carry a nested reduction the pass must leave value-preserving (symm/covariance/gramschmidt are
# already-normalized or symbol-guarded, floyd_warshall exercises the ``min`` op/identity).
_NESTED_REDUCTION_KERNELS = [
    ("poly", "symm"),
    ("poly", "covariance"),
    ("poly", "gramschmidt"),
    ("poly", "floyd_warshall"),
]


def _normalize_only(sdfg: dace.SDFG) -> dace.SDFG:
    NormalizeWCR().apply_pass(sdfg, {})
    return sdfg


@pytest.mark.parametrize("suite,name", _NESTED_REDUCTION_KERNELS)
# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_normalize_only_preserves_semantics(suite, name):
    """``NormalizeWCR`` alone (no canonicalize) is value-preserving."""
    ctx = CS.make(suite, name)
    sdfg = CS.build(ctx, _normalize_only, "nnr_" + uuid.uuid4().hex[:8])
    assert CS.run_matches(ctx, sdfg), f"normalize changed {suite}:{name} output vs reference"


@pytest.mark.parametrize("suite,name", _NESTED_REDUCTION_KERNELS)
# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_normalize_is_idempotent(suite, name):
    """A second apply is a no-op (returns ``None``) and the output still matches."""
    ctx = CS.make(suite, name)

    second = {}

    def twice(sdfg):
        NormalizeWCR().apply_pass(sdfg, {})
        second["res"] = NormalizeWCR().apply_pass(sdfg, {})
        return sdfg

    sdfg = CS.build(ctx, twice, "nnr2_" + uuid.uuid4().hex[:8])
    assert second["res"] is None, f"second apply on {suite}:{name} should be a no-op; got {second['res']}"
    assert CS.run_matches(ctx, sdfg), f"double-normalize changed {suite}:{name} output vs reference"


def _build_slice_wcr_scatter() -> dace.SDFG:
    """Per-instance scatter trapped in a 2-state NestedSDFG, surfacing as a multi-element
    WCR at the boundary -- the ``symm`` shape ``extract_slice_wcr`` targets (see the
    ``NormalizeWCR`` module docstring and ``_extract_slice_wcr``/``_find_inner_scatter``).

    An outer map over ``i`` wraps a NestedSDFG with a write-only output connector
    ``c_out`` (out but not in). Inside the nsdfg -- 2 states: an unrelated no-op state,
    then the scatter state -- a single-param inner map over ``k`` writes
    ``c_out[k] = row[k] * 2`` through a WCR edge landing DIRECTLY on the inner map's exit
    (subset ``k``, one element, no intervening AccessNode): exactly the shape
    ``_find_inner_scatter`` looks for. At the nsdfg boundary the ``NestedSDFG -> MapExit``
    edge for ``c_out`` widens that to the whole row, ``dest[i, 0:N]`` with a ``+`` WCR
    (``num_elements() == N > 1``, ``dst`` a ``MapExit``) -- the trapped multi-element WCR
    the test's ``before`` count structurally guarantees (it is set directly on this edge's
    memlet, not derived). Every tasklet input traces to a top-level source read directly
    at the outer map entry (``row`` <- ``A``), the precondition ``_extract_slice_wcr``'s
    ``plan`` resolution requires; the ``dest`` AccessNode is fed straight off the outer
    MapExit, satisfying the ``dest_an`` lookup.
    """
    N = 8
    sdfg = dace.SDFG("slice_wcr_" + uuid.uuid4().hex[:8])
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("dest", [N, N], dace.float64)
    state = sdfg.add_state("outer", is_start_block=True)

    body = dace.SDFG("body_build_slice_wcr_scatter")
    body.add_array("row", [N], dace.float64)
    body.add_array("c_out", [N], dace.float64)  # WRITE-ONLY output connector
    noop = body.add_state("noop", is_start_block=True)
    istate = body.add_state_after(noop, "scatter")

    ime, imx = istate.add_map("inner", {"k": f"0:{N}"})
    t = istate.add_tasklet("scale", {"_r": dace.float64}, {"__out": dace.float64}, "__out = _r * 2.0")
    istate.add_memlet_path(istate.add_read("row"), ime, t, dst_conn="_r", memlet=dace.Memlet("row[k]"))
    istate.add_memlet_path(
        t,
        imx,
        istate.add_write("c_out"),
        src_conn="__out",
        memlet=dace.Memlet(data="c_out", subset="k", wcr="lambda x, y: x + y"),
    )

    outer_me, outer_mx = state.add_map("outer_scatter", {"i": f"0:{N}"})
    n = state.add_nested_sdfg(body, {"row": dace.float64}, {"c_out": dace.float64})
    state.add_memlet_path(state.add_read("A"), outer_me, n, dst_conn="row", memlet=dace.Memlet(f"A[0:{N}]"))
    state.add_memlet_path(
        n,
        outer_mx,
        state.add_write("dest"),
        src_conn="c_out",
        memlet=dace.Memlet(data="dest", subset=f"i, 0:{N}", wcr="lambda x, y: x + y"),
    )
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    return sdfg


# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_symm_slice_wcr_extracted_to_single_element():
    """A hand-built ``symm``-shape fixture (see ``_build_slice_wcr_scatter``): a
    per-instance scatter trapped in a 2-state nsdfg, surfacing as a multi-element WCR at
    the boundary, is extracted to an outer single-element WCR; no multi-element WCR
    survives and the value matches a numpy reference computed from the fixture's own
    semantics (``dest[i, k] = A[k] * 2`` for every ``i``)."""
    N = 8
    seen = {}

    def norm(sdfg):
        seen["before"] = len(_wcr_edges(sdfg, single=False))
        NormalizeWCR(extract_slice_wcr=True).apply_pass(sdfg, {})
        # The trapped nsdfg output is redirected to a dead transient; its inner producer is
        # then dead. simplify's DCE prunes it (as the canonicalize pipeline does downstream).
        sdfg.simplify()
        seen["after_slice"] = len(_wcr_edges(sdfg, single=False))
        seen["after_single"] = len(_wcr_edges(sdfg, single=True))
        return sdfg

    sdfg = norm(_build_slice_wcr_scatter())
    sdfg.validate()

    assert seen["before"] >= 1, "fixture should carry the dest[i, 0:N] slice WCR"
    assert seen["after_slice"] == 0, f"slice WCR not fully extracted: {seen['after_slice']} remain"
    assert seen["after_single"] >= 1, "expected a single-element scatter WCR after extraction"

    rng = np.random.default_rng(5)
    A = rng.uniform(-2.0, 2.0, N)
    dest = np.zeros((N, N))
    sdfg(A=A.copy(), dest=dest)
    ref = np.tile(A * 2.0, (N, 1))
    assert np.allclose(dest, ref), "slice-WCR extraction changed the fixture output vs reference"


# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_azimint_naive_structure_after_normalize():
    """On ``azimint_naive`` the pass fires: no write-only in-nsdfg scalar WCR remains, and
    the map-exit edge feeding the accumulator ``tmp`` now carries a WCR."""
    sdfg = dace_azimint_naive.to_sdfg(simplify=True)
    result = NormalizeWCR().apply_pass(sdfg, {})

    assert result is not None, "pass should rewrite azimint_naive (has the target pattern)"
    assert not _write_only_scalar_wcr_conns(sdfg), "no write-only in-nsdfg scalar WCR should remain"

    tmp_exit_wcr = [
        e.data.wcr
        for st in sdfg.states()
        for e in st.edges()
        if e.data is not None and e.data.data == "tmp" and isinstance(e.dst, nodes.MapExit)
    ]
    assert tmp_exit_wcr, "the map-exit edge feeding tmp should exist"
    assert all(w is not None for w in tmp_exit_wcr), f"map-exit edge feeding tmp must carry a WCR; got {tmp_exit_wcr}"


# Hand-built micro SDFGs: the single-accumulator ``+`` and ``min`` cases.
def _build_masked_reduction(op_wcr: str, seed_outer: bool) -> dace.SDFG:
    """``acc OP= data[i]`` guarded by ``mask[i] > 0``, with the body wrapped in a
    NestedSDFG whose accumulator is a WRITE-ONLY output connector carrying an in-body
    scalar WCR -- the shape the pass normalizes.

    :param op_wcr: The WCR lambda string (e.g. ``'lambda x, y: x + y'``).
    :param seed_outer: When True, seed ``acc`` to 0 in a state before the map (the ``+``
        shape); when False, leave it unseeded so the pass must insert a ``min`` seed.
    """
    N = 24
    sdfg = dace.SDFG("masked_" + uuid.uuid4().hex[:8])
    sdfg.add_array("data", [N], dace.float64)
    sdfg.add_array("mask", [N], dace.int64)
    sdfg.add_array("acc", [1], dace.float64)

    if seed_outer:
        seed = sdfg.add_state("seed", is_start_block=True)
        tz = seed.add_tasklet("z", {}, {"__out"}, "__out = 0.0")
        seed.add_edge(tz, "__out", seed.add_write("acc"), None, dace.Memlet("acc[0]"))
        state = sdfg.add_state_after(seed, "map")
    else:
        state = sdfg.add_state("map", is_start_block=True)

    body = dace.SDFG("body_build_masked_reduction")
    body.add_array("d", [1], dace.float64)
    body.add_array("m", [1], dace.int64)
    body.add_scalar("acc_out", dace.float64)  # WRITE-ONLY output connector
    cond = ConditionalBlock("ifb")
    body.add_node(cond, is_start_block=True)
    branch = ControlFlowRegion("then", sdfg=body)
    tstate = branch.add_state("t", is_start_block=True)
    t = tstate.add_tasklet("acc", {"_d"}, {"__out"}, "__out = _d")
    tstate.add_edge(tstate.add_read("d"), None, t, "_d", dace.Memlet("d[0]"))
    tstate.add_edge(t, "__out", tstate.add_write("acc_out"), None, dace.Memlet(data="acc_out", subset="0", wcr=op_wcr))
    cond.add_branch(dace.properties.CodeBlock("m[0] > 0"), branch)

    me, mx = state.add_map("m", {"i": f"0:{N}"})
    n = state.add_nested_sdfg(body, ["d", "m"], ["acc_out"])
    state.add_memlet_path(state.add_read("data"), me, n, dst_conn="d", memlet=dace.Memlet("data[i]"))
    state.add_memlet_path(state.add_read("mask"), me, n, dst_conn="m", memlet=dace.Memlet("mask[i]"))
    state.add_memlet_path(n, mx, state.add_write("acc"), src_conn="acc_out", memlet=dace.Memlet("acc[0]"))
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    return sdfg


# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_micro_single_accumulator_sum():
    """The single-scalar ``+`` reduction is bit-exact after normalization (the bug drops
    the cross-iteration accumulation -> ~one lane's value)."""
    sdfg = _build_masked_reduction("lambda x, y: x + y", seed_outer=True)
    res = NormalizeWCR().apply_pass(sdfg, {})
    assert res is not None
    assert_cfg_list_matches_reset(sdfg)
    assert not _write_only_scalar_wcr_conns(sdfg)
    (body,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG)]
    assert "_nnr_priv_acc_out" in body.sdfg.arrays, "the still-masked write keeps a seeded body-local partial"
    assert {b.label for b in body.sdfg.nodes()} == {"ifb", "_nnr_seed", "_nnr_copyback"}, (
        "seed -> masked accumulate -> copyback, the three-state fork"
    )
    sdfg.validate()

    rng = np.random.default_rng(0)
    data = rng.uniform(-1.0, 1.0, 24)
    mask = (rng.uniform(0.0, 1.0, 24) > 0.5).astype(np.int64)
    acc = np.zeros(1)
    sdfg(data=data.copy(), mask=mask.copy(), acc=acc, N=24)
    assert np.isclose(acc[0], data[mask > 0].sum())


# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_micro_single_accumulator_min_seeds_outer_accumulator():
    """The ``min`` reduction seeds the outer accumulator to ``+inf`` when it is not already
    seeded (a ``min`` reduction started from 0, or from garbage, is silently wrong)."""
    sdfg = _build_masked_reduction("lambda x, y: min(x, y)", seed_outer=False)
    res = NormalizeWCR().apply_pass(sdfg, {})
    assert res is not None
    sdfg.validate()

    rng = np.random.default_rng(3)
    data = rng.uniform(-1.0, 1.0, 24)
    mask = (rng.uniform(0.0, 1.0, 24) > 0.4).astype(np.int64)
    acc = np.full(1, 1234.5)  # garbage; the inserted seed must overwrite it with +inf
    sdfg(data=data.copy(), mask=mask.copy(), acc=acc, N=24)
    assert np.isclose(acc[0], data[mask > 0].min())


# Reproducer: Canonicalization + vectorization: Symm BLAS lift, WCR nested-reduction fix, pow/ipow cleanup (9b80c9ac52)
def test_micro_no_op_when_map_exit_edge_already_has_wcr():
    """A NestedSDFG whose ``NestedSDFG -> MapExit`` edge already carries a WCR (the
    already-normalized / native ``symm`` shape) is left untouched."""
    sdfg = _build_masked_reduction("lambda x, y: x + y", seed_outer=True)
    NormalizeWCR().apply_pass(sdfg, {})  # first run normalizes it
    res = NormalizeWCR().apply_pass(sdfg, {})  # already has map-exit WCR
    assert res is None


# Two INDEPENDENT reductions in one map + the NestInnermostMapBodyIntoNSDFG (vectorizer
# entry) / ExpandNestedSDFGInputs interaction. The supported shape is ``nsdfg -> AN
# -[wcr]-> MapExit -> [wcr]`` for a single-element / scalar accumulator; nesting the map
# body one level deeper and expanding the boundary must keep BOTH reductions correct.
def _build_two_independent_reductions() -> dace.SDFG:
    """A map with TWO INDEPENDENT scalar reductions ``acc1 += data1[i]`` and
    ``acc2 += data2[i]`` in one body NestedSDFG -- each a WRITE-ONLY output connector
    carrying its own in-body scalar ``+`` WCR. ``NormalizeWCR`` must normalize BOTH,
    independently, without cross-contaminating the two accumulators."""
    N = 24
    sdfg = dace.SDFG("two_red_" + uuid.uuid4().hex[:8])
    sdfg.add_array("data1", [N], dace.float64)
    sdfg.add_array("data2", [N], dace.float64)
    sdfg.add_array("acc1", [1], dace.float64)
    sdfg.add_array("acc2", [1], dace.float64)

    seed = sdfg.add_state("seed", is_start_block=True)
    for acc in ("acc1", "acc2"):
        tz = seed.add_tasklet("z_" + acc, {}, {"__out"}, "__out = 0.0")
        seed.add_edge(tz, "__out", seed.add_write(acc), None, dace.Memlet(acc + "[0]"))
    state = sdfg.add_state_after(seed, "map")

    body = dace.SDFG("body_build_two_independent_reductions")
    body.add_array("d1", [1], dace.float64)
    body.add_array("d2", [1], dace.float64)
    body.add_scalar("acc1_out", dace.float64)  # WRITE-ONLY output connectors
    body.add_scalar("acc2_out", dace.float64)
    cstate = body.add_state("c", is_start_block=True)
    for d, oc in (("d1", "acc1_out"), ("d2", "acc2_out")):
        t = cstate.add_tasklet("a_" + oc, {"_d"}, {"__out"}, "__out = _d")
        cstate.add_edge(cstate.add_read(d), None, t, "_d", dace.Memlet(d + "[0]"))
        cstate.add_edge(
            t, "__out", cstate.add_write(oc), None, dace.Memlet(data=oc, subset="0", wcr="lambda x, y: x + y")
        )

    me, mx = state.add_map("m", {"i": f"0:{N}"})
    n = state.add_nested_sdfg(body, ["d1", "d2"], ["acc1_out", "acc2_out"])
    state.add_memlet_path(state.add_read("data1"), me, n, dst_conn="d1", memlet=dace.Memlet("data1[i]"))
    state.add_memlet_path(state.add_read("data2"), me, n, dst_conn="d2", memlet=dace.Memlet("data2[i]"))
    state.add_memlet_path(n, mx, state.add_write("acc1"), src_conn="acc1_out", memlet=dace.Memlet("acc1[0]"))
    state.add_memlet_path(n, mx, state.add_write("acc2"), src_conn="acc2_out", memlet=dace.Memlet("acc2[0]"))
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    return sdfg


def _run_two_reductions(sdfg):
    rng = np.random.default_rng(7)
    d1 = rng.uniform(-1.0, 1.0, 24)
    d2 = rng.uniform(-1.0, 1.0, 24)
    a1, a2 = np.zeros(1), np.zeros(1)
    sdfg(data1=d1.copy(), data2=d2.copy(), acc1=a1, acc2=a2, N=24)
    return a1, a2, d1, d2


# Reproducer: vectorize: multi-dim tile refactor + cleanup + xfail/robustness fixes (snapshot) (8342237c8d)
def test_micro_two_independent_reductions_normalize():
    """``NormalizeWCR`` normalizes BOTH write-only scalar reductions; each stays bit-exact
    and independent (``acc1 == data1.sum()``, ``acc2 == data2.sum()``)."""
    sdfg = _build_two_independent_reductions()
    res = NormalizeWCR().apply_pass(sdfg, {})
    assert res is not None
    assert not _write_only_scalar_wcr_conns(sdfg), "both reductions must be normalized off the connectors"
    (body,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG)]
    assert not [a for a in body.sdfg.arrays if a.startswith("_nnr_priv_")], (
        "unconditional write-once drops the WCR instead of seeding a body-local partial"
    )
    assert [b.label for b in body.sdfg.nodes()] == ["c"], "the drop-WCR fork keeps the single-state body"
    sdfg.validate()
    a1, a2, d1, d2 = _run_two_reductions(sdfg)
    assert np.isclose(a1[0], d1.sum()) and np.isclose(a2[0], d2.sum())


# Reproducer: vectorize: multi-dim tile refactor + cleanup + xfail/robustness fixes (snapshot) (8342237c8d)
def test_two_independent_reductions_through_nest_body_and_expand():
    """The vectorizer entry nests the innermost map body one level deeper
    (``NestInnermostMapBodyIntoNSDFG``) and later widens the boundary
    (``ExpandNestedSDFGInputs``). Running ``NormalizeWCR`` in between must keep BOTH scalar
    reductions valid + bit-exact -- the ``nsdfg -> AN -[wcr]-> MapExit -> [wcr]`` shape must
    survive the extra nesting + boundary expansion."""
    from dace.transformation.interstate.expand_nested_sdfg_inputs import ExpandNestedSDFGInputs
    from dace.transformation.passes.vectorization.nest_innermost_map_body import NestInnermostMapBodyIntoNSDFG

    sdfg = _build_two_independent_reductions()
    NestInnermostMapBodyIntoNSDFG(nest_provably_divisible=True).apply_pass(sdfg, {})
    NormalizeWCR().apply_pass(sdfg, {})
    sdfg.apply_transformations_repeated(ExpandNestedSDFGInputs, permissive=False, validate=False)
    sdfg.validate()
    # No self-contained WCR must survive inside a body NSDFG (the tiler drops it) for either acc.
    assert not _write_only_scalar_wcr_conns(sdfg), "nest+expand must not strand a body-local scalar WCR"
    a1, a2, d1, d2 = _run_two_reductions(sdfg)
    assert np.isclose(a1[0], d1.sum()), f"acc1 wrong after nest+normalize+expand: {a1[0]} vs {d1.sum()}"
    assert np.isclose(a2[0], d2.sum()), f"acc2 wrong after nest+normalize+expand: {a2[0]} vs {d2.sum()}"


# Currently-BREAKING pattern (documented gap): an in-place aug-assign ``b[i] += addend``
# lifted to a WCR-map makes ``b`` a READ-WRITE output connector (in BOTH in and out
# connectors) with a redundant interior WCR alongside the already-surfaced boundary WCR.
# NormalizeWCR only handles WRITE-ONLY connectors, so the interior WCR is left in the body;
# the tiler's "no WCR inside the body NSDFG" invariant then trips (TSVC s212). A naive
# drop-to-plain of the interior WCR mis-scopes the boundary index in codegen, so the fix is
# deferred -- this test pins the current behavior so a future fix flips the xfail.
def _build_readwrite_redundant_interior_wcr() -> dace.SDFG:
    """``b[i] += data[i]`` as a WCR-map: ``b`` is BOTH an in and out connector of the body
    NestedSDFG, the interior writes the addend into ``b`` via a scalar ``+`` WCR (write-only
    sink in the body), and the boundary ``nsdfg -> MapExit -> b`` edge ALSO carries a ``+``
    WCR. The interior WCR is redundant and should collapse to a plain write."""
    N = 24
    sdfg = dace.SDFG("rw_wcr_" + uuid.uuid4().hex[:8])
    sdfg.add_array("data", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    state = sdfg.add_state("map", is_start_block=True)

    body = dace.SDFG("body_build_readwrite_redundant_interior_wcr")
    body.add_array("d", [1], dace.float64)
    body.add_array("b_io", [1], dace.float64)  # read-write connector (in AND out)
    cstate = body.add_state("c", is_start_block=True)
    t = cstate.add_tasklet("acc", {"_d"}, {"__out"}, "__out = _d")
    cstate.add_edge(cstate.add_read("d"), None, t, "_d", dace.Memlet("d[0]"))
    cstate.add_edge(
        t, "__out", cstate.add_write("b_io"), None, dace.Memlet(data="b_io", subset="0", wcr="lambda x, y: x + y")
    )

    me, mx = state.add_map("m", {"i": f"0:{N}"})
    n = state.add_nested_sdfg(body, ["d", "b_io"], ["b_io"])  # b_io is in AND out
    state.add_memlet_path(state.add_read("data"), me, n, dst_conn="d", memlet=dace.Memlet("data[i]"))
    state.add_memlet_path(state.add_read("b"), me, n, dst_conn="b_io", memlet=dace.Memlet("b[i]"))
    state.add_memlet_path(
        n, mx, state.add_write("b"), src_conn="b_io", memlet=dace.Memlet(data="b", subset="i", wcr="lambda x, y: x + y")
    )
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    return sdfg


def _body_wcr_edges(sdfg):
    """Self-contained WCR edges INSIDE a body NestedSDFG (what the tiler forbids)."""
    return [
        (ist.label, e)
        for _n, _p in sdfg.all_nodes_recursive()
        if isinstance(_n, nodes.NestedSDFG)
        for ist in _n.sdfg.states()
        for e in ist.edges()
        if e.data is not None and e.data.wcr is not None
    ]


# Reproducer: Checkpoint: fix real-bug xfails + port perf_loop_nesting/simplify_expressions from FaCe (4aeca8316b)
def test_readwrite_redundant_interior_wcr_is_cleared():
    """The redundant interior WCR on a read-write connector is rewritten to an explicit
    plain read-modify-write, so no self-contained WCR survives inside the body NSDFG."""
    sdfg = _build_readwrite_redundant_interior_wcr()
    NormalizeWCR().apply_pass(sdfg, {})
    surviving = _body_wcr_edges(sdfg)
    assert not surviving, f"read-write redundant interior WCR should be cleared; got {surviving}"


# Reproducer: vectorize: multi-dim tile refactor + cleanup + xfail/robustness fixes (snapshot) (8342237c8d)
def test_readwrite_redundant_interior_wcr_should_be_cleared():
    """The redundant interior WCR on a read-write connector is rewritten to an explicit
    plain read-modify-write, so no self-contained WCR survives in the body."""
    sdfg = _build_readwrite_redundant_interior_wcr()
    NormalizeWCR().apply_pass(sdfg, {})
    assert not _body_wcr_edges(sdfg), "interior WCR should become a read-modify-write, no body WCR"


# Reproducer: Checkpoint: fix real-bug xfails + port perf_loop_nesting/simplify_expressions from FaCe (4aeca8316b)
def test_readwrite_redundant_interior_wcr_value_preserving():
    """After normalization the aug-assign ``b[i] += data[i]`` is bit-exact, including
    the pre-existing ``b`` values (the bug a naive drop-to-plain would lose)."""
    N = 24
    sdfg = _build_readwrite_redundant_interior_wcr()
    res = NormalizeWCR().apply_pass(sdfg, {})
    assert res is not None
    sdfg.validate()

    rng = np.random.default_rng(8)
    data = rng.uniform(-1.0, 1.0, N)
    b = rng.uniform(-1.0, 1.0, N)
    expected = b + data
    sdfg(data=data, b=b, N=N)
    assert np.allclose(b, expected), f"got {b}, expected {expected}"


def test_readwrite_connector_with_a_second_plain_write_is_left_alone():
    """A read-write connector the body also writes plainly keeps its output connector: the
    rewrite would retarget only the WCR write and strand the other one on an input-only container."""
    sdfg = _build_readwrite_redundant_interior_wcr()
    body = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG)).sdfg
    start = body.start_block
    first = body.add_state_before(start, "plain_write")
    t = first.add_tasklet("overwrite", {"_d"}, {"__out"}, "__out = 2.0 * _d")
    first.add_edge(first.add_read("d"), None, t, "_d", dace.Memlet("d[0]"))
    first.add_edge(t, "__out", first.add_write("b_io"), None, dace.Memlet("b_io[i]"))
    sdfg.validate()

    assert NormalizeWCR().normalize_nested_reductions(sdfg) == 0
    sdfg.validate()


def test_canonicalize_keeps_a_conditional_plain_write_beside_a_conditional_accumulation():
    """TSVC s279 shape: one branch overwrites ``c[i]``, the other accumulates into it, and ``c[i]``
    is read afterwards. Canonicalization stays valid and computes the sequential result."""
    N = dace.symbol("N", dtype=dace.int64, positive=True)

    @dace.program
    def overwrite_or_accumulate(
        a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N], e: dace.float64[N]
    ):
        for i in range(N):
            if a[i] > 0.0:
                c[i] = -c[i] + e[i] * e[i]
            else:
                b[i] = -b[i] + d[i] * d[i]
                if b[i] > a[i]:
                    c[i] = c[i] + d[i] * e[i]
            a[i] = b[i] + c[i] * d[i]

    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = overwrite_or_accumulate.to_sdfg(simplify=False)
    canonicalize(sdfg, target="cpu")
    sdfg.validate()

    n = 64
    rng = np.random.default_rng(279)
    a, b, c, d, e = (rng.standard_normal(n) for _ in range(5))
    ra, rb, rc = a.copy(), b.copy(), c.copy()
    for i in range(n):
        if ra[i] > 0.0:
            rc[i] = -rc[i] + e[i] * e[i]
        else:
            rb[i] = -rb[i] + d[i] * d[i]
            if rb[i] > ra[i]:
                rc[i] = rc[i] + d[i] * e[i]
        ra[i] = rb[i] + rc[i] * d[i]
    sdfg(a=a, b=b, c=c, d=d, e=e, N=n)
    assert np.allclose(a, ra) and np.allclose(b, rb) and np.allclose(c, rc)


def test_canonicalize_emits_reduction_clause_for_indirect_read_reduction():
    """s4115 shape: the reduction_to_wcr_map band outlines the loop body, trapping the WCR
    inside the loop_body nsdfg with a plain nsdfg-to-MapExit edge. The NormalizeWCR re-run at
    the end of that band hoists it to the exit chain, so codegen emits a reduction clause
    instead of a per-iteration atomic on the shared scalar."""
    N = dace.symbol("N")

    @dace.program
    def indirect_read_reduction(a: dace.float64[N], b: dace.float64[N], ip: dace.int32[N], sum_out: dace.float64[1]):
        sum_val = 0.0
        for i in range(N):
            sum_val = sum_val + a[i] * b[ip[i]]
        sum_out[0] = sum_val

    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = indirect_read_reduction.to_sdfg(simplify=False)
    canonicalize(sdfg)
    sdfg.validate()

    assert not _write_only_scalar_wcr_conns(sdfg), "WCR still trapped inside a nested SDFG body"
    # The clause is emitted only under the generator canonicalize targets.
    # Name the generator rather than inherit whichever one the box selects.
    with set_temporary("compiler", "cpu", "implementation", value="experimental_readable"):
        code = sdfg.generate_code()[0].clean_code
    assert "reduce_atomic" not in code
    assert "reduction(+:" in code.replace(" ", "")

    n = 4096
    rng = np.random.default_rng(1234)
    a = rng.random(n)
    b = rng.random(n)
    ip = rng.integers(0, n, n).astype(np.int32)
    out = np.zeros(1)
    sdfg(a=a.copy(), b=b.copy(), ip=ip.copy(), sum_out=out, N=n)
    # Reduction result: association-order tolerance sanctioned for OMP tree reductions.
    assert np.allclose(out, np.sum(a * b[ip]), rtol=1e-12, atol=1e-12)


def test_a_fresh_map_parameter_avoids_a_loop_iterator_no_symbol_table_holds():
    sdfg = dace.SDFG("fresh_name")
    loop = LoopRegion("L", "_nnr_i0 < 4", "_nnr_i0", "_nnr_i0 = 0", "_nnr_i0 = _nnr_i0 + 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True)

    name = NormalizeWCR()._fresh_symbol(sdfg, "_nnr_i0")

    assert "_nnr_i0" not in sdfg.symbols
    assert name != "_nnr_i0"


NE = dace.symbol("NE")
LOOKUP = dace.symbol("LOOKUP")


@dace.program
def nested_masked_count(lens: dace.int64[NE], vals: dace.int64[NE, LOOKUP], out: dace.int64[1]):
    count = np.int64(0)
    for e in range(NE):
        if lens[e] > 0:
            for i in range(lens[e]):
                x = vals[e, i]
                hit = 0
                while x > 1 and hit == 0:
                    x = x // 2
                    if x == 3:
                        hit = 1
                if hit == 1:
                    count += 1
    out[0] = count


# Reproducer: Canon fixes and performance work (canon-wip WIP 1-32) (eabfcf9196)
def test_a_masked_count_two_map_levels_deep_keeps_its_accumulator_path_named():
    """triangle_count: a while-loop search inside a map inside a map counts its hits. The inner level's masked
    count gets a seeded private accumulator; every edge of the memlet path into it must then name that private
    copy, or the relay out of the inner level still names ``count`` and the graph does not validate."""
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = nested_masked_count.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=True)
    lens = np.array([3, 0, 2, 4], dtype=np.int64)
    vals = np.array([[6, 7, 12, 1], [1, 1, 1, 1], [24, 5, 0, 0], [3, 6, 13, 48]], dtype=np.int64)
    out = np.zeros(1, dtype=np.int64)
    sdfg(lens=lens, vals=vals, out=out, NE=4, LOOKUP=4)
    hits = 0
    for e in range(4):
        for i in range(lens[e]):
            x, hit = vals[e, i], 0
            while x > 1 and hit == 0:
                x //= 2
                hit = int(x == 3)
            hits += hit
    assert out[0] == hits, (out, hits)


def test_a_masked_subtraction_in_a_nested_body_keeps_its_sign():
    """``o[0] (a - b)= xv[j]`` under ``if xv[j] > 0``: the seeded private sums the addends, the boundary subtracts."""
    inner = dace.SDFG("inner")
    inner.add_array("o", [1], dace.float64)
    inner.add_array("xv", [8], dace.float64)
    inner.add_symbol("j", dace.int64)
    branch = ConditionalBlock("masked")
    inner.add_node(branch, is_start_block=True)
    body = ControlFlowRegion("body", sdfg=inner)
    branch.add_branch(CodeBlock("xv[j] > 0"), body)
    state = body.add_state(is_start_block=True)
    tasklet = state.add_tasklet("t", {"v"}, {"r"}, "r = v")
    state.add_edge(state.add_read("xv"), None, tasklet, "v", dace.Memlet("xv[j]"))
    state.add_edge(tasklet, "r", state.add_write("o"), None, dace.Memlet("o[0]", wcr="lambda a, b: a - b"))
    outer = dace.SDFG("outer")
    outer.add_array("acc", [1], dace.float64)
    outer.add_array("x", [8], dace.float64)
    ostate = outer.add_state()
    entry, exit_ = ostate.add_map("m", {"i": "0:8"})
    nested = ostate.add_nested_sdfg(inner, {"xv"}, {"o"}, symbol_mapping={"j": "i"})
    ostate.add_memlet_path(ostate.add_read("x"), entry, nested, dst_conn="xv", memlet=dace.Memlet("x[0:8]"))
    ostate.add_memlet_path(nested, exit_, ostate.add_write("acc"), src_conn="o", memlet=dace.Memlet("acc[0]"))
    acc = np.full(1, 100.0)
    normalize = NormalizeWCR()
    normalize.validate = False

    assert normalize.normalize_nested_reductions(outer)
    outer(acc=acc, x=np.ones(8))

    assert acc[0] == 92.0


def test_a_tasklet_subscripting_its_wcr_output_keeps_its_index():
    """``o[p] = a`` writes one element of the whole-array ``X[0:9]`` memlet the tasklet indexes itself: a scalar
    partial between it and the map exit would drop ``p`` and fold every update into ``X[0]``."""
    sdfg = dace.SDFG("wcr_subscripted_tasklet_output")
    for name in ("IN", "X"):
        sdfg.add_array(name, [9], dace.float64)
    sdfg.add_array("P", [8], dace.int64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:8"})
    tasklet = state.add_tasklet("t", {"a": dace.float64, "p": dace.int64}, {"o": dace.float64}, "o[p] = a")
    state.add_memlet_path(state.add_read("IN"), entry, tasklet, dst_conn="a", memlet=dace.Memlet("IN[i]"))
    state.add_memlet_path(state.add_read("P"), entry, tasklet, dst_conn="p", memlet=dace.Memlet("P[i]"))
    state.add_memlet_path(
        tasklet,
        exit_,
        state.add_write("X"),
        src_conn="o",
        memlet=dace.Memlet("X[0:9]", wcr="lambda x, y: x + y", dynamic=True),
    )
    NormalizeWCR().apply_pass(sdfg, {})
    sdfg.validate()

    rng = np.random.default_rng(0)
    IN, P, X = rng.random(9), rng.integers(0, 9, 8), np.zeros(9)
    sdfg(IN=IN, P=P, X=X)
    ref = np.zeros(9)
    np.add.at(ref, P, IN[:8])
    assert np.allclose(X, ref)


def _map_over_nested_wcr(acc_size: int, element: str, boundary: str, wcr: str) -> dace.SDFG:
    """``map i: nested { acc_out[element] (wcr)= x[i] }`` over a write-only connector, boundary memlet plain."""
    sdfg = dace.SDFG("nested_wcr_" + uuid.uuid4().hex[:8])
    sdfg.add_array("x", [4], dace.float64)
    sdfg.add_array("acc", [acc_size], dace.float64)
    state = sdfg.add_state("map", is_start_block=True)

    body = dace.SDFG("body_map_over_nested_wcr")
    body.add_array("x", [4], dace.float64)
    body.add_array("acc_out", [acc_size], dace.float64)
    body.add_symbol("i", dace.int64)
    inner = body.add_state("c", is_start_block=True)
    t = inner.add_tasklet("t", {"_d"}, {"__out"}, "__out = _d")
    inner.add_edge(inner.add_read("x"), None, t, "_d", dace.Memlet("x[i]"))
    inner.add_edge(t, "__out", inner.add_write("acc_out"), None, dace.Memlet(data="acc_out", subset=element, wcr=wcr))

    me, mx = state.add_map("m", {"i": "0:4"})
    n = state.add_nested_sdfg(body, {"x": None}, {"acc_out": None}, symbol_mapping={"i": "i"})
    state.add_memlet_path(state.add_read("x"), me, n, dst_conn="x", memlet=dace.Memlet("x[0:4]"))
    state.add_memlet_path(n, mx, state.add_write("acc"), src_conn="acc_out", memlet=dace.Memlet(boundary))
    sdfg.validate()
    return sdfg


def test_a_plain_boundary_over_many_elements_keeps_the_elements_no_iteration_wrote():
    """The per-iteration whole-connector buffer would copy back elements this iteration never wrote."""
    sdfg = _map_over_nested_wcr(4, "i", "acc[0:4]", "lambda a, b: a + b")
    NormalizeWCR().apply_pass(sdfg, {})
    acc = np.full(4, 5.0)
    sdfg(x=np.arange(1.0, 5.0), acc=acc)
    assert acc.tolist() == [6.0, 7.0, 8.0, 9.0]


def test_a_plain_boundary_naming_one_element_of_a_larger_connector_keeps_the_other_elements():
    """The whole-connector buffer is also wrong when the boundary names one element of a larger connector."""
    sdfg = _map_over_nested_wcr(4, "i", "acc[i]", "lambda a, b: a + b")
    assert NormalizeWCR().apply_pass(sdfg, {}) is None
    assert not any(name.startswith("_nnr_") for name in sdfg.arrays)
    acc = np.full(4, 5.0)
    sdfg(x=np.arange(1.0, 5.0), acc=acc)
    assert acc.tolist() == [6.0, 7.0, 8.0, 9.0]


def test_a_wcr_leaving_an_inner_map_stays_seeded():
    """Only the last edge of a write through an inner map could drop its WCR; the rest accumulate into the buffer."""
    sdfg = dace.SDFG("inner_map_wcr_" + uuid.uuid4().hex[:8])
    sdfg.add_array("acc", [1], dace.float64)
    state = sdfg.add_state("map", is_start_block=True)
    body = dace.SDFG("body_inner_map_wcr")
    body.add_array("oc", [1], dace.float64)
    inner = body.add_state("c", is_start_block=True)
    ime, imx = inner.add_map("in", {"j": "0:3"})
    t = inner.add_tasklet("t", {}, {"o"}, "o = 1.0")
    inner.add_edge(ime, None, t, None, dace.Memlet())
    inner.add_memlet_path(
        t, imx, inner.add_write("oc"), src_conn="o", memlet=dace.Memlet(data="oc", subset="0", wcr="lambda a, b: a + b")
    )
    me, mx = state.add_map("m", {"i": "0:4"})
    n = state.add_nested_sdfg(body, {}, {"oc": None})
    state.add_edge(me, None, n, None, dace.Memlet())
    state.add_memlet_path(n, mx, state.add_write("acc"), src_conn="oc", memlet=dace.Memlet("acc[0]"))
    sdfg.validate()

    NormalizeWCR().apply_pass(sdfg, {})
    assert any(name.startswith("_nnr_priv_oc") for name in body.arrays)


def test_a_min_over_a_caller_array_starts_from_its_value():
    sdfg = _map_over_nested_wcr(1, "0", "acc[0]", "lambda a, b: min(a, b)")
    NormalizeWCR().apply_pass(sdfg, {})
    acc = np.ones(1)
    sdfg(x=np.array([5.0, 6.0, 7.0, 8.0]), acc=acc)
    assert acc[0] == 1.0


# Reproducer: NormalizeWCR: the read-write rewrite needs every enclosing map parameter as an index of th... (4465396389)
def test_a_read_write_element_shared_by_an_outer_map_keeps_its_wcr():
    """``acc[j]`` is the inner map's own element, but every iteration of the outer map updates it."""
    wcr = "lambda a, b: a + b"
    sdfg = dace.SDFG("outer_map_rw_" + uuid.uuid4().hex[:8])
    sdfg.add_array("acc", [4], dace.float64)
    state = sdfg.add_state("map", is_start_block=True)
    body = dace.SDFG("body_outer_map_rw")
    body.add_array("oc", [4], dace.float64)
    body.add_symbol("j", dace.int64)
    inner = body.add_state("c", is_start_block=True)
    t = inner.add_tasklet("t", {}, {"o"}, "o = 1.0")
    inner.add_edge(t, "o", inner.add_write("oc"), None, dace.Memlet(data="oc", subset="j", wcr=wcr))
    me, mx = state.add_map("outer", {"i": "0:8"})
    me2, mx2 = state.add_map("inner", {"j": "0:4"}, schedule=dace.ScheduleType.Sequential)
    n = state.add_nested_sdfg(body, {"oc": None}, {"oc": None}, symbol_mapping={"j": "j"})
    state.add_memlet_path(state.add_read("acc"), me, me2, n, dst_conn="oc", memlet=dace.Memlet("acc[j]"))
    state.add_memlet_path(
        n, mx2, mx, state.add_write("acc"), src_conn="oc", memlet=dace.Memlet(data="acc", subset="j", wcr=wcr)
    )
    sdfg.validate()

    NormalizeWCR().apply_pass(sdfg, {})
    assert next(e for e in state.out_edges(n) if e.src_conn == "oc").data.wcr is not None


def test_a_seed_keeps_the_value_a_caller_wrote_into_its_transient():
    wcr = "lambda a, b: a + b"
    sdfg = dace.SDFG("caller_transient_" + uuid.uuid4().hex[:8])
    sdfg.add_array("x", [4], dace.float64)
    sdfg.add_array("out", [4], dace.float64)
    sdfg.add_transient("T", [4], dace.float64)
    fill = sdfg.add_state("fill", is_start_block=True)
    fill.add_mapped_tasklet("fill", {"k": "0:4"}, {}, "o = 100.0", {"o": dace.Memlet("T[k]")}, external_edges=True)
    call = sdfg.add_state_after(fill, "call")
    body = dace.SDFG("body_caller_transient")
    body.add_array("x", [4], dace.float64)
    body.add_array("oc", [4], dace.float64)
    inner = body.add_state("c", is_start_block=True)
    inner.add_mapped_tasklet(
        "acc",
        {"j": "0:4"},
        {"_d": dace.Memlet("x[j]")},
        "o = _d",
        {"o": dace.Memlet(data="oc", subset="j", wcr=wcr)},
        external_edges=True,
    )
    n = call.add_nested_sdfg(body, {"x": None}, {"oc": None})
    written = call.add_access("T")
    call.add_edge(call.add_read("x"), None, n, "x", dace.Memlet("x[0:4]"))
    call.add_edge(n, "oc", written, None, dace.Memlet(data="T", subset="0:4", wcr=wcr))
    call.add_edge(written, None, call.add_write("out"), None, dace.Memlet(data="T", subset="0:4", other_subset="0:4"))
    sdfg.validate()

    NormalizeWCR().apply_pass(sdfg, {})
    out = np.zeros(4)
    sdfg(x=np.arange(4.0), out=out)
    assert out.tolist() == [100.0, 101.0, 102.0, 103.0]


def test_a_sum_folded_in_both_branches_starts_from_its_identity():
    n = dace.symbol("n")

    @dace.program
    def sum_in_both_branches(b: dace.float64[n], out: dace.float64[1]):
        s = 0.0
        for i in range(n):
            if b[i] > 0.5:
                s += b[i]
            else:
                s += 2.0 * b[i]
        out[0] = s

    sdfg = sum_in_both_branches.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    b, out = np.random.default_rng(0).random(1000), np.zeros(1)
    sdfg(b=b, out=out, n=1000)
    assert np.allclose(out[0], np.where(b > 0.5, b, 2.0 * b).sum())


def whole_array_connector_one_element_edge() -> dace.SDFG:
    """CloudSC's clv shape: a map over ``s, i, j`` calls a nested SDFG whose ``T`` connector is the whole ``(N, M)``
    array, but which writes one element ``T[i, j]``; the outer edge names that element with a WCR."""
    N, M, S = (dace.symbol(name, dtype=dace.int64) for name in "NMS")
    inner = dace.SDFG("accumulate_one_element")
    inner.add_symbol("N", dace.int64)
    inner.add_symbol("M", dace.int64)
    inner.add_symbol("S", dace.int64)
    inner.add_array("a", [S, N, M], dace.float64)
    inner.add_array("T", [N, M], dace.float64)
    inner.add_symbol("s", dace.int64)
    inner.add_symbol("i", dace.int64)
    inner.add_symbol("j", dace.int64)
    # Under a branch, as CloudSC's ``if iphase(jm) == 1``: the accumulation check reads only top-level states
    guard = ConditionalBlock("guard")
    inner.add_node(guard, is_start_block=True)
    taken = ControlFlowRegion("taken", sdfg=inner)
    guard.add_branch(CodeBlock("s >= 0"), taken)
    body = taken.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("add", {"x"}, {"y"}, "y = x")
    body.add_edge(body.add_read("a"), None, tasklet, "x", dace.Memlet("a[s, i, j]"))
    # A plain write inside, the accumulation on the outer edge only: CloudSC's body once branch normalization gated it
    body.add_edge(tasklet, "y", body.add_write("T"), None, dace.Memlet("T[i, j]"))

    sdfg = dace.SDFG("whole_array_connector_one_element_edge")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_symbol("S", dace.int64)
    sdfg.add_array("A", [S, N, M], dace.float64)
    sdfg.add_array("T", [N, M], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("over_s_i_j", {"s": "0:S", "i": "0:N", "j": "0:M"})
    call = state.add_nested_sdfg(
        inner, {"a": None}, {"T": None}, {"s": "s", "i": "i", "j": "j", "N": "N", "M": "M", "S": "S"}
    )
    state.add_memlet_path(state.add_read("A"), entry, call, dst_conn="a", memlet=dace.Memlet("A[0:S, 0:N, 0:M]"))
    state.add_memlet_path(
        call, exit_node, state.add_write("T"), src_conn="T", memlet=dace.Memlet("T[i, j]", wcr="lambda p, q: p + q")
    )
    return sdfg


def test_a_whole_array_connector_written_through_one_element_keeps_its_wcr():
    """The partial would mirror the whole ``(N, M)`` connector and copy all of it into the one element the edge names,
    writing past the end of ``T`` (CloudSC's heap overflow under the vectorizer, AddressSanitizer: heap-buffer-overflow in
    ``copy__wcr_priv_loop_body_tendency_loc_t_to_tendency_loc_t``). The pass leaves the edge alone."""
    sdfg = whole_array_connector_one_element_edge()
    NormalizeWCR().apply_pass(sdfg, {})
    sdfg.validate()
    assert not any(name.startswith("_wcr_priv_") for name in sdfg.arrays), list(sdfg.arrays)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
    test_a_masked_count_two_map_levels_deep_keeps_its_accumulator_path_named()
    test_a_masked_subtraction_in_a_nested_body_keeps_its_sign()
    test_a_tasklet_subscripting_its_wcr_output_keeps_its_index()
    test_a_plain_boundary_over_many_elements_keeps_the_elements_no_iteration_wrote()
    test_a_wcr_leaving_an_inner_map_stays_seeded()
    test_a_min_over_a_caller_array_starts_from_its_value()
    test_a_read_write_element_shared_by_an_outer_map_keeps_its_wcr()
    test_a_seed_keeps_the_value_a_caller_wrote_into_its_transient()
    test_a_sum_folded_in_both_branches_starts_from_its_identity()
    test_a_whole_array_connector_written_through_one_element_keeps_its_wcr()
