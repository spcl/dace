# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared SDFG census across NormalizeWCR's two phases: parity + traversal pins.

``NormalizeWCR.apply_pass`` runs ``normalize_nested_reductions`` then
``source_from_access_nodes`` over one shared ``list(sdfg.all_sdfgs_recursive())``.
The nested rewrite creates states, nodes, edges and descriptors but never a
NestedSDFG/SDFG object, so the enumerated set cannot go stale between the phases.

This file pins that the sharing changes nothing observable: one combined SDFG
carrying an unconditional (drop-WCR) reduction, a masked (seeded-fork) reduction,
a masked min/max reduction without an outer seed, a direct tasklet-to-map-exit
WCR (sourcing path), a read-write redundant-interior-WCR reduction and a refused
data-dependent scatter keeps its return counts, structures, warning-free run and
numerics, and a second apply is a no-op. A traversal counter pins the single
shared enumeration; phase methods driven with an empty census do no work, which
is what the semantic asserts would catch if the census ever went stale.
"""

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

import dace
from dace import SDFG, nodes
from dace.sdfg.dealias import convert_legacy_nested_sdfgs
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR

N = 16
BINS = 6


def build_combined() -> SDFG:
    """One SDFG with six reduction states covering every NormalizeWCR shape."""
    sdfg = dace.SDFG("wcr_reuse_" + uuid.uuid4().hex[:8])
    sdfg.add_array("data1", [N], dace.float64)
    sdfg.add_array("data2", [N], dace.float64)
    sdfg.add_array("mdata", [N], dace.float64)
    sdfg.add_array("mask", [N], dace.int64)
    sdfg.add_array("acc1", [1], dace.float64)
    sdfg.add_array("acc2", [1], dace.float64)
    sdfg.add_array("macc", [1], dace.float64)
    sdfg.add_array("minacc", [1], dace.float64)
    sdfg.add_array("dacc", [1], dace.float64)
    sdfg.add_array("bvec", [N], dace.float64)
    sdfg.add_array("idx", [N], dace.int64)
    sdfg.add_array("w", [N], dace.float64)
    sdfg.add_array("hist", [BINS], dace.float64)

    seed = sdfg.add_state("seed", is_start_block=True)
    for acc in ("acc1", "acc2", "macc"):
        tz = seed.add_tasklet("z_" + acc, {}, {"__out"}, "__out = 0.0")
        seed.add_edge(tz, "__out", seed.add_write(acc), None, dace.Memlet(acc + "[0]"))

    s1 = sdfg.add_state_after(seed, "uncond")
    body1 = dace.SDFG("body1_uncond")
    body1.add_array("d1", [1], dace.float64)
    body1.add_array("d2", [1], dace.float64)
    body1.add_scalar("acc1_out", dace.float64)
    body1.add_scalar("acc2_out", dace.float64)
    c1 = body1.add_state("c", is_start_block=True)
    for d, oc in (("d1", "acc1_out"), ("d2", "acc2_out")):
        t = c1.add_tasklet("a_" + oc, {"_d"}, {"__out"}, "__out = _d")
        c1.add_edge(c1.add_read(d), None, t, "_d", dace.Memlet(d + "[0]"))
        c1.add_edge(t, "__out", c1.add_write(oc), None, dace.Memlet(data=oc, subset="0", wcr="lambda x, y: x + y"))
    me1, mx1 = s1.add_map("m1", {"i": f"0:{N}"})
    n1 = s1.add_nested_sdfg(body1, ["d1", "d2"], ["acc1_out", "acc2_out"])
    s1.add_memlet_path(s1.add_read("data1"), me1, n1, dst_conn="d1", memlet=dace.Memlet("data1[i]"))
    s1.add_memlet_path(s1.add_read("data2"), me1, n1, dst_conn="d2", memlet=dace.Memlet("data2[i]"))
    s1.add_memlet_path(n1, mx1, s1.add_write("acc1"), src_conn="acc1_out", memlet=dace.Memlet("acc1[0]"))
    s1.add_memlet_path(n1, mx1, s1.add_write("acc2"), src_conn="acc2_out", memlet=dace.Memlet("acc2[0]"))

    s2 = sdfg.add_state_after(s1, "masked")
    body2 = dace.SDFG("body2_masked")
    body2.add_array("d", [1], dace.float64)
    body2.add_array("m", [1], dace.int64)
    body2.add_scalar("acc_out", dace.float64)
    cond = ConditionalBlock("ifb")
    body2.add_node(cond, is_start_block=True)
    branch = ControlFlowRegion("then", sdfg=body2)
    ts = branch.add_state("t", is_start_block=True)
    t = ts.add_tasklet("acc", {"_d"}, {"__out"}, "__out = _d")
    ts.add_edge(ts.add_read("d"), None, t, "_d", dace.Memlet("d[0]"))
    ts.add_edge(
        t, "__out", ts.add_write("acc_out"), None, dace.Memlet(data="acc_out", subset="0", wcr="lambda x, y: x + y")
    )
    cond.add_branch(dace.properties.CodeBlock("m[0] > 0"), branch)
    me2, mx2 = s2.add_map("m2", {"j": f"0:{N}"})
    n2 = s2.add_nested_sdfg(body2, ["d", "m"], ["acc_out"])
    s2.add_memlet_path(s2.add_read("mdata"), me2, n2, dst_conn="d", memlet=dace.Memlet("mdata[j]"))
    s2.add_memlet_path(s2.add_read("mask"), me2, n2, dst_conn="m", memlet=dace.Memlet("mask[j]"))
    s2.add_memlet_path(n2, mx2, s2.add_write("macc"), src_conn="acc_out", memlet=dace.Memlet("macc[0]"))

    s3 = sdfg.add_state_after(s2, "minmasked")
    body3 = dace.SDFG("body3_min")
    body3.add_array("d", [1], dace.float64)
    body3.add_array("m", [1], dace.int64)
    body3.add_scalar("acc_out", dace.float64)
    cond3 = ConditionalBlock("ifb")
    body3.add_node(cond3, is_start_block=True)
    branch3 = ControlFlowRegion("then", sdfg=body3)
    ts3 = branch3.add_state("t", is_start_block=True)
    t3 = ts3.add_tasklet("acc", {"_d"}, {"__out"}, "__out = _d")
    ts3.add_edge(ts3.add_read("d"), None, t3, "_d", dace.Memlet("d[0]"))
    ts3.add_edge(
        t3,
        "__out",
        ts3.add_write("acc_out"),
        None,
        dace.Memlet(data="acc_out", subset="0", wcr="lambda x, y: min(x, y)"),
    )
    cond3.add_branch(dace.properties.CodeBlock("m[0] > 0"), branch3)
    me3, mx3 = s3.add_map("m3", {"j": f"0:{N}"})
    n3 = s3.add_nested_sdfg(body3, ["d", "m"], ["acc_out"])
    s3.add_memlet_path(s3.add_read("mdata"), me3, n3, dst_conn="d", memlet=dace.Memlet("mdata[j]"))
    s3.add_memlet_path(s3.add_read("mask"), me3, n3, dst_conn="m", memlet=dace.Memlet("mask[j]"))
    s3.add_memlet_path(n3, mx3, s3.add_write("minacc"), src_conn="acc_out", memlet=dace.Memlet("minacc[0]"))

    s4 = sdfg.add_state_after(s3, "direct")
    me4, mx4 = s4.add_map("m4", {"p": f"0:{N}"})
    t4 = s4.add_tasklet("id4", {"_a"}, {"__o"}, "__o = _a")
    s4.add_memlet_path(s4.add_read("data1"), me4, t4, dst_conn="_a", memlet=dace.Memlet("data1[p]"))
    s4.add_memlet_path(
        t4,
        mx4,
        s4.add_write("dacc"),
        src_conn="__o",
        memlet=dace.Memlet(data="dacc", subset="0", wcr="lambda x, y: x + y"),
    )

    s5 = sdfg.add_state_after(s4, "readwrite")
    body5 = dace.SDFG("body5_rw")
    body5.add_array("d", [1], dace.float64)
    body5.add_array("b_io", [1], dace.float64)
    c5 = body5.add_state("c", is_start_block=True)
    t5 = c5.add_tasklet("acc", {"_d"}, {"__out"}, "__out = _d")
    c5.add_edge(c5.add_read("d"), None, t5, "_d", dace.Memlet("d[0]"))
    c5.add_edge(t5, "__out", c5.add_write("b_io"), None, dace.Memlet(data="b_io", subset="0", wcr="lambda x, y: x + y"))
    me5, mx5 = s5.add_map("m5", {"k": f"0:{N}"})
    n5 = s5.add_nested_sdfg(body5, ["d", "b_io"], ["b_io"])
    s5.add_memlet_path(s5.add_read("mdata"), me5, n5, dst_conn="d", memlet=dace.Memlet("mdata[k]"))
    s5.add_memlet_path(s5.add_read("bvec"), me5, n5, dst_conn="b_io", memlet=dace.Memlet("bvec[k]"))
    s5.add_memlet_path(
        n5,
        mx5,
        s5.add_write("bvec"),
        src_conn="b_io",
        memlet=dace.Memlet(data="bvec", subset="k", wcr="lambda x, y: x + y"),
    )

    s6 = sdfg.add_state_after(s5, "scatter")
    body6 = dace.SDFG("body6_scatter")
    body6.add_scalar("b_in", dace.int64)
    body6.add_scalar("w_in", dace.float64)
    body6.add_array("oc", [BINS], dace.float64)
    body6.add_scalar("b_scal", dace.int64, transient=True)
    body6.add_symbol("bsym", dace.int64)
    g0 = body6.add_state("g0", is_start_block=True)
    t0 = g0.add_tasklet("rd", {"__b"}, {"__o"}, "__o = __b")
    g0.add_edge(g0.add_read("b_in"), None, t0, "__b", dace.Memlet(data="b_in", subset="0"))
    g0.add_edge(t0, "__o", g0.add_access("b_scal"), None, dace.Memlet(data="b_scal", subset="0"))
    g1 = body6.add_state("g1")
    body6.add_edge(g0, g1, dace.InterstateEdge(assignments={"bsym": "b_scal"}))
    tw = g1.add_read("w_in")
    ta = g1.add_tasklet("wadd", {"__w"}, {"__o"}, "__o = __w")
    g1.add_edge(tw, None, ta, "__w", dace.Memlet(data="w_in", subset="0"))
    g1.add_edge(
        ta,
        "__o",
        g1.add_write("oc"),
        None,
        dace.Memlet(data="oc", subset="bsym", wcr="lambda x, y: (x + y)"),
    )
    me6, mx6 = s6.add_map("m6", {"q": f"0:{N}"})
    n6 = s6.add_nested_sdfg(body6, ["b_in", "w_in"], ["oc"])
    s6.add_memlet_path(s6.add_read("idx"), me6, n6, dst_conn="b_in", memlet=dace.Memlet("idx[q]"))
    s6.add_memlet_path(s6.add_read("w"), me6, n6, dst_conn="w_in", memlet=dace.Memlet("w[q]"))
    s6.add_memlet_path(n6, mx6, s6.add_write("hist"), src_conn="oc", memlet=dace.Memlet("hist[0:6]"))
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    return sdfg


def body_of(sdfg: SDFG, map_label: str) -> SDFG:
    """The body SDFG of the map labeled ``map_label``."""
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.MapEntry) and node.map.label == map_label:
                for target in state.nodes():
                    if isinstance(target, nodes.NestedSDFG) and state.entry_node(target) is node:
                        return target.sdfg
    raise AssertionError(f"no nested body for map {map_label}")


def test_combined_keeps_return_counts_structures_and_numerics():
    sdfg = build_combined()
    res = NormalizeWCR().apply_pass(sdfg, {})
    assert res == {"normalized_nested_reductions": {"5"}, "normalized_wcr_edges": {"1"}}
    sdfg.validate()

    assert [b.label for b in body_of(sdfg, "m1").nodes()] == ["c"]
    assert not [a for a in body_of(sdfg, "m1").arrays if a.startswith("_nnr_priv_")]
    assert set(body_of(sdfg, "m2").arrays) >= {"_nnr_priv_acc_out"}
    assert {b.label for b in body_of(sdfg, "m2").nodes()} == {"ifb", "_nnr_seed", "_nnr_copyback"}
    assert set(body_of(sdfg, "m3").arrays) >= {"_nnr_priv_acc_out"}
    assert {b.label for b in body_of(sdfg, "m3").nodes()} == {"ifb", "_nnr_seed", "_nnr_copyback"}
    assert any(nm.startswith("_wcr_priv_") for nm in sdfg.arrays)
    assert not [e for st in body_of(sdfg, "m5").states() for e in st.edges() if e.data is not None and e.data.wcr]
    hist_body = body_of(sdfg, "m6")
    assert [e for st in hist_body.states() for e in st.edges() if e.data is not None and e.data.wcr]
    assert not [nm for sd in sdfg.all_sdfgs_recursive() for nm in sd.arrays if nm.startswith("_nnr_out_hist")]

    rng = np.random.default_rng(0)
    data1 = rng.uniform(-1.0, 1.0, N)
    data2 = rng.uniform(-1.0, 1.0, N)
    mdata = rng.uniform(-1.0, 1.0, N)
    mask = (rng.uniform(0.0, 1.0, N) > 0.5).astype(np.int64)
    w = rng.uniform(-1.0, 1.0, N)
    idx = rng.integers(0, BINS, N).astype(np.int64)
    acc1, acc2, macc = np.zeros(1), np.zeros(1), np.zeros(1)
    minacc = np.full(1, 1234.5)
    dacc = np.zeros(1)
    bvec = np.arange(N, dtype=np.float64)
    hist = np.zeros(BINS)
    sdfg(
        data1=data1.copy(),
        data2=data2.copy(),
        mdata=mdata.copy(),
        mask=mask.copy(),
        acc1=acc1,
        acc2=acc2,
        macc=macc,
        minacc=minacc,
        dacc=dacc,
        bvec=bvec,
        idx=idx.copy(),
        w=w.copy(),
        hist=hist,
    )
    assert np.isclose(acc1[0], data1.sum())
    assert np.isclose(acc2[0], data2.sum())
    assert np.isclose(macc[0], mdata[mask > 0].sum())
    assert np.isclose(minacc[0], mdata[mask > 0].min())
    assert np.isclose(dacc[0], data1.sum())
    assert np.allclose(bvec, np.arange(N, dtype=np.float64) + mdata)
    expected = np.zeros(BINS)
    np.add.at(expected, idx, w)
    assert np.allclose(hist, expected)

    assert NormalizeWCR().apply_pass(sdfg, {}) is None


def test_shared_census_single_enumeration_and_empty_census_noop():
    sdfg = build_combined()
    orig = SDFG.all_sdfgs_recursive
    calls = []

    def counting(self, *args, **kwargs):
        calls.append(1)
        return orig(self, *args, **kwargs)

    SDFG.all_sdfgs_recursive = counting
    try:
        probe = NormalizeWCR()
        probe.validate = False
        res = probe.apply_pass(sdfg, {})
    finally:
        SDFG.all_sdfgs_recursive = orig
    assert res == {"normalized_nested_reductions": {"5"}, "normalized_wcr_edges": {"1"}}
    assert len(calls) == 1

    fresh = build_combined()
    assert NormalizeWCR().normalize_nested_reductions(fresh, []) == 0
    assert NormalizeWCR().source_from_access_nodes(fresh, []) == 0


if __name__ == "__main__":
    test_combined_keeps_return_counts_structures_and_numerics()
    test_shared_census_single_enumeration_and_empty_census_noop()
    print("OK")
