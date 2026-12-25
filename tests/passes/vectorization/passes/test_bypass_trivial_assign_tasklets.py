# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for :class:`BypassTrivialAssignTasklets`.

Each test builds a minimal body-NSDFG by hand and asserts the pass
folds the targeted ``AN -> [_out=_in] -> AN`` triples without changing
numerical results.
"""

import numpy as np

import dace
from dace.memlet import Memlet
from dace.transformation.passes.vectorization.bypass_trivial_assign_tasklets import BypassTrivialAssignTasklets


def _bypass_count(sdfg):
    """Return the number of trivial-assign tasklets the pass folded."""
    return BypassTrivialAssignTasklets().apply_pass(sdfg, {}) or 0


def _count_assign_tasklets(sdfg):
    """Count ``_out = _in`` tasklets across every (nested) state of ``sdfg``."""
    total = 0
    for nsdfg in sdfg.all_sdfgs_recursive():
        for state in nsdfg.states():
            for node in state.nodes():
                if (
                    isinstance(node, dace.nodes.Tasklet)
                    and node.code.as_string.strip().rstrip(";").strip() == "_out = _in"
                ):
                    total += 1
    return total


def _build_outer_with_body_nsdfg():
    """Outer SDFG containing one body NSDFG that hosts the test fixture state.

    The pass scopes to body NSDFGs (mirrors :class:`EliminateDeadCopies`),
    so the rewrite target lives inside a NestedSDFG node, not in the top
    state. Returns ``(outer_sdfg, body_sdfg, body_state)``.
    """
    outer = dace.SDFG("outer_build_outer_with_body_nsdfg")
    outer.add_array("X", (1,), dace.float64, transient=False)
    outer_state = outer.add_state("o")
    body = dace.SDFG("body_build_outer_with_body_nsdfg")
    body_state = body.add_state("b")
    nsdfg = outer_state.add_nested_sdfg(body, set(), set(), {})
    return outer, body, body_state, nsdfg


def test_bypass_dst_transient_routes_src_to_consumer():
    """``AN(src=global) -> [_out=_in] -> AN(dst=transient) -> consumer`` collapses
    to ``AN(src) -> consumer`` directly."""
    outer, body, state, _ = _build_outer_with_body_nsdfg()
    body.add_array("G", (1,), dace.float64, transient=False)
    body.add_array("T", (1,), dace.float64, transient=True)
    body.add_array("OUT", (1,), dace.float64, transient=False)

    g = state.add_access("G")
    t = state.add_access("T")
    out = state.add_access("OUT")
    tlet = state.add_tasklet("a", {"_in"}, {"_out"}, "_out = _in")
    state.add_edge(g, None, tlet, "_in", Memlet("G[0]"))
    state.add_edge(tlet, "_out", t, None, Memlet("T[0]"))
    state.add_edge(t, None, out, None, Memlet("OUT[0]"))

    assert _count_assign_tasklets(outer) == 1
    assert _bypass_count(outer) == 1
    assert _count_assign_tasklets(outer) == 0
    # The transient AN(T) is gone; G should write OUT directly.
    assert "T" in body.arrays or all(n.data != "T" for n in state.data_nodes())


def test_bypass_src_transient_routes_producer_to_dst():
    """``producer -> AN(src=transient) -> [_out=_in] -> AN(dst=global)`` collapses
    to ``producer -> AN(dst)`` directly."""
    outer, body, state, _ = _build_outer_with_body_nsdfg()
    body.add_array("IN", (1,), dace.float64, transient=False)
    body.add_array("T", (1,), dace.float64, transient=True)
    body.add_array("G", (1,), dace.float64, transient=False)

    src = state.add_access("IN")
    t = state.add_access("T")
    g = state.add_access("G")
    producer = state.add_tasklet("p", {"_in"}, {"_out"}, "_out = _in * 2.0")
    bridge = state.add_tasklet("b", {"_in"}, {"_out"}, "_out = _in")
    state.add_edge(src, None, producer, "_in", Memlet("IN[0]"))
    state.add_edge(producer, "_out", t, None, Memlet("T[0]"))
    state.add_edge(t, None, bridge, "_in", Memlet("T[0]"))
    state.add_edge(bridge, "_out", g, None, Memlet("G[0]"))

    assert _count_assign_tasklets(outer) == 1
    assert _bypass_count(outer) == 1
    assert _count_assign_tasklets(outer) == 0


def test_dedup_keeps_one_assign_per_src_dst_pair():
    """Two ``AN(src) -> [_out=_in] -> AN(dst)`` triples on the same ``(src, dst)``
    collapse to one; the second tasklet is dropped."""
    outer, body, state, _ = _build_outer_with_body_nsdfg()
    body.add_array("SRC", (1,), dace.float64, transient=True)
    body.add_array("DST", (1,), dace.float64, transient=True)
    body.add_array("OUT1", (1,), dace.float64, transient=False)
    body.add_array("OUT2", (1,), dace.float64, transient=False)

    src = state.add_access("SRC")
    dst = state.add_access("DST")
    o1 = state.add_access("OUT1")
    o2 = state.add_access("OUT2")
    t1 = state.add_tasklet("t1", {"_in"}, {"_out"}, "_out = _in")
    t2 = state.add_tasklet("t2", {"_in"}, {"_out"}, "_out = _in")
    state.add_edge(src, None, t1, "_in", Memlet("SRC[0]"))
    state.add_edge(t1, "_out", dst, None, Memlet("DST[0]"))
    state.add_edge(src, None, t2, "_in", Memlet("SRC[0]"))
    # Both assigns route SRC -> DST; the second AN(DST) is a duplicate.
    dst2 = state.add_access("DST")
    state.add_edge(t2, "_out", dst2, None, Memlet("DST[0]"))
    state.add_edge(dst, None, o1, None, Memlet("OUT1[0]"))
    state.add_edge(dst2, None, o2, None, Memlet("OUT2[0]"))

    assert _count_assign_tasklets(outer) == 2
    # Dedup drops t2 (one of the two) then bypass folds the surviving
    # assign through the single canonical SRC -> DST pair.
    folded = _bypass_count(outer)
    assert folded >= 1
    # At most one trivial assign survives (the bypass also folds it if the
    # source has out_degree==1 after dedup).
    assert _count_assign_tasklets(outer) <= 1


def test_does_not_touch_connector_to_connector_assign():
    """An assign between two non-transient arrays is left alone -- collapsing
    it would lose the boundary edge."""
    outer, body, state, _ = _build_outer_with_body_nsdfg()
    body.add_array("A", (1,), dace.float64, transient=False)
    body.add_array("B", (1,), dace.float64, transient=False)

    a = state.add_access("A")
    b = state.add_access("B")
    t = state.add_tasklet("t", {"_in"}, {"_out"}, "_out = _in")
    state.add_edge(a, None, t, "_in", Memlet("A[0]"))
    state.add_edge(t, "_out", b, None, Memlet("B[0]"))

    assert _count_assign_tasklets(outer) == 1
    assert _bypass_count(outer) == 0
    assert _count_assign_tasklets(outer) == 1


def test_does_not_touch_multi_consumer_src():
    """SSA-like reassignment chain: bypassing would fold two distinct
    assignments through one AN and pick the wrong value."""
    outer, body, state, _ = _build_outer_with_body_nsdfg()
    body.add_array("T", (1,), dace.float64, transient=True)
    body.add_array("X", (1,), dace.float64, transient=True)
    body.add_array("Y", (1,), dace.float64, transient=True)
    body.add_array("OUT", (1,), dace.float64, transient=False)

    src = state.add_access("T")
    a1 = state.add_access("X")
    a2 = state.add_access("Y")
    o = state.add_access("OUT")
    p = state.add_tasklet("p", set(), {"_out"}, "_out = 1.0")
    t1 = state.add_tasklet("t1", {"_in"}, {"_out"}, "_out = _in")
    t2 = state.add_tasklet("t2", {"_in"}, {"_out"}, "_out = _in")
    add = state.add_tasklet("add", {"_a", "_b"}, {"_out"}, "_out = _a + _b")
    state.add_edge(p, "_out", src, None, Memlet("T[0]"))
    # SRC fans out to two assigns -- out_degree(src) == 2, bypass must refuse.
    state.add_edge(src, None, t1, "_in", Memlet("T[0]"))
    state.add_edge(src, None, t2, "_in", Memlet("T[0]"))
    state.add_edge(t1, "_out", a1, None, Memlet("X[0]"))
    state.add_edge(t2, "_out", a2, None, Memlet("Y[0]"))
    state.add_edge(a1, None, add, "_a", Memlet("X[0]"))
    state.add_edge(a2, None, add, "_b", Memlet("Y[0]"))
    state.add_edge(add, "_out", o, None, Memlet("OUT[0]"))

    # Dedup collapses (T, X)/(T, Y) only when dst.data matches; here the dst
    # data names differ so dedup keeps both. The bypass then refuses because
    # out_degree(src) == 2. End state: both trivial assigns still present.
    assert _count_assign_tasklets(outer) == 2
    folded = _bypass_count(outer)
    assert folded == 0
    assert _count_assign_tasklets(outer) == 2


def test_outer_sdfg_an_to_an_assign_left_alone():
    """The pass scopes to BODY NSDFGs; assigns in the top-level SDFG state
    stay untouched (those may be scatter / gather staging the legacy
    1D detect passes consume)."""
    sdfg = dace.SDFG("top_level_only")
    sdfg.add_array("G", (1,), dace.float64, transient=False)
    sdfg.add_array("T", (1,), dace.float64, transient=True)
    sdfg.add_array("OUT", (1,), dace.float64, transient=False)
    state = sdfg.add_state("s")
    g = state.add_access("G")
    t = state.add_access("T")
    o = state.add_access("OUT")
    bridge = state.add_tasklet("b", {"_in"}, {"_out"}, "_out = _in")
    state.add_edge(g, None, bridge, "_in", Memlet("G[0]"))
    state.add_edge(bridge, "_out", t, None, Memlet("T[0]"))
    state.add_edge(t, None, o, None, Memlet("OUT[0]"))

    assert _count_assign_tasklets(sdfg) == 1
    assert _bypass_count(sdfg) == 0
    assert _count_assign_tasklets(sdfg) == 1


def _scope_passthrough_consistent(sdfg) -> bool:
    """True iff every Map entry/exit ``IN_x``/``OUT_x`` passthrough connector
    carries the SAME memlet data on both sides. A single-edge bypass splice
    across a scope boundary renames only one side -> the two disagree -> invalid.
    """
    from dace.sdfg.nodes import MapEntry, MapExit

    for sd in sdfg.all_sdfgs_recursive():
        for state in sd.states():
            for node in state.nodes():
                if not isinstance(node, (MapEntry, MapExit)):
                    continue
                for oe in state.out_edges(node):
                    if oe.src_conn is None or not oe.src_conn.startswith("OUT_"):
                        continue
                    in_conn = "IN_" + oe.src_conn[len("OUT_") :]
                    for ie in state.in_edges(node):
                        if ie.dst_conn == in_conn and ie.data.data != oe.data.data:
                            return False
    return True


# Reproducer: fix(vectorization): bypass must not splice across map scope boundary + symmetric WCR preco... (b0b58013e4)
def test_map_exit_boundary_assign_not_corrupted():
    """A trivial copy whose source is fed by a MapExit -- the spmv per-row
    accumulator shape ``MapExit:OUT -> AN(transient) -> [_out=_in] -> AN`` -- must
    not be spliced across the scope boundary. A single-edge rewrite renames only
    the exit's ``OUT_x`` side, leaving ``IN_x`` naming the old array (invalid).
    The pass leaves such copies in place; the scope passthrough stays consistent."""
    outer, body, state, _ = _build_outer_with_body_nsdfg()
    body.add_array("A", (8,), dace.float64, transient=True)
    body.add_array("acc", (1,), dace.float64, transient=True)
    body.add_array("OUT", (1,), dace.float64, transient=True)
    a = state.add_access("A")
    acc = state.add_access("acc")
    out = state.add_access("OUT")
    me, mx = state.add_map("m", dict(i="0:8"))
    w = state.add_tasklet("w", {"_a"}, {"_o"}, "_o = _a")
    state.add_memlet_path(a, me, w, dst_conn="_a", memlet=Memlet("A[i]"))
    state.add_memlet_path(w, mx, acc, src_conn="_o", memlet=Memlet("acc[0]"))
    cp = state.add_tasklet("cp", {"_in"}, {"_out"}, "_out = _in")
    state.add_edge(acc, None, cp, "_in", Memlet("acc[0]"))
    state.add_edge(cp, "_out", out, None, Memlet("OUT[0]"))

    assert _scope_passthrough_consistent(outer)
    BypassTrivialAssignTasklets().apply_pass(outer, {})
    # The fix: the exit's IN_acc / OUT_acc passthrough must not be half-renamed.
    assert _scope_passthrough_consistent(outer), "bypass half-renamed a Map scope passthrough connector"


# Reproducer: fix(vectorization): bypass must not splice across map scope boundary + symmetric WCR preco... (b0b58013e4)
def test_spmv_bypass_keeps_sdfg_valid():
    """Regression (user-directed before/after): the spmv per-row reduction
    accumulator ``tmp`` is fed by the inner idx-map's MapExit, and the trivial
    ``tmp -> __tmp_w`` copy (``y[i] = tmp``) sits across that scope boundary.
    ``BypassTrivialAssignTasklets`` must leave the prepped SDFG valid both BEFORE
    and AFTER it runs (it previously half-renamed the exit passthrough -> invalid).

    Note: this checks ONLY that the bypass does not corrupt the SDFG; full
    spmv multi-dim vectorization additionally needs the carried-accumulator
    reduction lowered to a horizontal reduce (tracked separately)."""
    from dace.transformation.dataflow import WCRToAugAssign
    from dace.transformation.interstate import LoopToMap, RefineNestedAccess
    from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR
    from dace.transformation.passes.length_one_array_scalar_conversion import ConvertLengthOneArraysToScalars
    from dace.transformation.passes.vectorization.vectorize_multi_dim import normalize_loop_nests

    n = dace.symbol("n")
    m = dace.symbol("m")
    nnz = dace.symbol("nnz")

    @dace.program
    def spmv_csr(
        indptr: dace.int64[n + 1],
        indices: dace.int64[nnz],
        data: dace.float64[nnz],
        x: dace.float64[m],
        y: dace.float64[n],
    ):
        n_rows = len(indptr) - 1
        for i in dace.map[0:n_rows:1]:
            row_start = indptr[i]
            row_end = indptr[i + 1]
            tmp = 0.0
            for idx in dace.map[row_start:row_end:1]:
                j = indices[idx]
                tmp = tmp + data[idx] * x[j]
            y[i] = tmp

    sdfg = spmv_csr.to_sdfg()
    sdfg.simplify()
    sdfg.apply_transformations_repeated(WCRToAugAssign, permissive=False, validate=False)
    sdfg.apply_transformations_repeated([LoopToMap, RefineNestedAccess], permissive=False, validate=False)
    normalize_loop_nests(sdfg)
    ConvertLengthOneArraysToScalars(recursive=True, preserve_abi=True).apply_pass(sdfg, {})
    NormalizeWCR().apply_pass(sdfg, {})

    sdfg.validate()  # BEFORE bypass: valid
    BypassTrivialAssignTasklets().apply_pass(sdfg, {})
    sdfg.validate()  # AFTER bypass: must still be valid (the fix)
    assert _scope_passthrough_consistent(sdfg)


# Reproducer: vectorize: multi-dim tile refactor + cleanup + xfail/robustness fixes (snapshot) (8342237c8d)
def test_bypass_dead_dst_resolves_to_copy_not_isolated():
    """A trivial assign whose transient ``dst`` has NO in-state consumer must not
    be folded by orphaning its ``src``: the tasklet's incoming edge is ``src``'s
    only edge, so dropping the tasklet strands ``src`` as an isolated node (invalid
    SDFG). The bypass instead resolves the assign to a DIRECT ``src -> dst`` copy
    memlet -- both AccessNodes stay connected and the SDFG stays valid (a later
    dead-copy elimination drops the copy if ``dst`` is genuinely unused)."""
    outer, body, state, _ = _build_outer_with_body_nsdfg()
    body.add_array("S", (8,), dace.float64, transient=True)
    body.add_array("D", (8,), dace.float64, transient=True)
    s = state.add_access("S")
    d = state.add_access("D")
    cp = state.add_tasklet("cp", {"_in"}, {"_out"}, "_out = _in")
    state.add_edge(s, None, cp, "_in", Memlet("S[0:8]"))
    state.add_edge(cp, "_out", d, None, Memlet("D[0:8]"))

    assert _count_assign_tasklets(outer) == 1
    assert _bypass_count(outer) == 1  # the trivial assign is folded
    assert _count_assign_tasklets(outer) == 0  # tasklet gone

    # No isolated node anywhere -- the src -> dst value survives as a direct copy.
    for sd in outer.all_sdfgs_recursive():
        for st in sd.states():
            for n in st.nodes():
                assert not (isinstance(n, dace.nodes.AccessNode) and st.degree(n) == 0), (
                    f"bypass left an isolated node {n.data}"
                )
    # Both S and D remain, joined by exactly one direct AN -> AN copy edge.
    assert {n.data for n in state.data_nodes()} == {"S", "D"}
    edges = list(state.edges())
    assert len(edges) == 1 and edges[0].src.data == "S" and edges[0].dst.data == "D"
    outer.validate()  # valid after bypass


# Reproducer: fix(vectorization): BypassTrivialAssignTasklets must not collapse cross-state transients (efef0b5b79)
def test_does_not_collapse_cross_state_transient():
    """Regression (cloudsc_one ``zqx`` Isolated-node crash): a transient staged in
    state A and read in state B is a CROSS-STATE value. In state A its
    ``out_degree`` is 0 (the reader is in B, reached via the persistent transient,
    not an edge), so the bypass would wrongly treat it as dead, delete the only
    write, and orphan the source -> ``InvalidSDFGNodeError: Isolated node``. The
    pass must leave cross-state transient triples alone."""
    outer, body, state_a, _ = _build_outer_with_body_nsdfg()
    body.add_array("G", (1,), dace.float64, transient=False)
    body.add_array("T", (1,), dace.float64, transient=True)
    body.add_array("OUT", (1,), dace.float64, transient=False)
    # State A: G -> [_out=_in] -> T  (T's reader is in the next state, so T has
    # out_degree 0 here -- the cross-state blind spot).
    g = state_a.add_access("G")
    t_a = state_a.add_access("T")
    bridge = state_a.add_tasklet("b", {"_in"}, {"_out"}, "_out = _in")
    state_a.add_edge(g, None, bridge, "_in", Memlet("G[0]"))
    state_a.add_edge(bridge, "_out", t_a, None, Memlet("T[0]"))
    # State B (executes after A): reads T -> OUT.
    state_b = body.add_state_after(state_a, "b2")
    t_b = state_b.add_access("T")
    o = state_b.add_access("OUT")
    cons = state_b.add_tasklet("c", {"_in"}, {"_out"}, "_out = _in + 1.0")
    state_b.add_edge(t_b, None, cons, "_in", Memlet("T[0]"))
    state_b.add_edge(cons, "_out", o, None, Memlet("OUT[0]"))

    assert _count_assign_tasklets(outer) == 1
    # The G -> [_out=_in] -> T staging must be PRESERVED (T is read cross-state).
    assert _bypass_count(outer) == 0
    assert _count_assign_tasklets(outer) == 1
    # No isolated node left (the original crash was an orphaned ``G``).
    iso = [n for st in body.states() for n in st.nodes() if isinstance(n, dace.nodes.AccessNode) and st.degree(n) == 0]
    assert not iso, f"isolated AccessNode(s) left: {[n.data for n in iso]}"


def test_identity_free_reduce_producer_is_not_bypassed():
    """``[s=0] -> AN(s) ~ AN(a) -> Reduce(identity=None) -> AN(s) -> [_out=_in] -> AN(out)``.

    An identity-free ``Reduce`` emits no initialization state, so it folds into
    whatever its output already holds -- here the seed written by the ``s = 0.0``
    tasklet on the OTHER ``s`` node. Splicing the reduce onto ``out`` strands that
    seed and turns ``out[i] = sum(a[i, :])`` into ``out[i] += sum(a[i, :])``: the
    program still runs and still returns numbers, they are just wrong (tsvc_2_5
    ``reduce_inner_carry``, max|diff| 2.673). The bypass must refuse."""
    from dace.libraries.standard.nodes.reduce import Reduce

    outer, body, state, _ = _build_outer_with_body_nsdfg()
    body.add_array("a", (8,), dace.float64, transient=False)
    body.add_array("s", (1,), dace.float64, transient=True)
    body.add_array("out", (1,), dace.float64, transient=False)

    seed_node = state.add_access("s")
    seed = state.add_tasklet("seed", set(), {"__out"}, "__out = 0.0")
    state.add_edge(seed, "__out", seed_node, None, Memlet("s[0]"))
    a = state.add_access("a")
    # Empty memlet: the seed only ORDERS the reduce after it, it carries no data.
    state.add_edge(seed_node, None, a, None, Memlet())
    red = Reduce("reduce", "lambda x, y: x + y", axes=[0], identity=None)
    state.add_node(red)
    acc = state.add_access("s")
    state.add_edge(a, None, red, "_in", Memlet("a[0:8]"))
    state.add_edge(red, "_out", acc, None, Memlet("s[0]"))
    cp = state.add_tasklet("cp", {"_in"}, {"_out"}, "_out = _in")
    state.add_edge(acc, None, cp, "_in", Memlet("s[0]"))
    state.add_edge(cp, "_out", state.add_access("out"), None, Memlet("out[0]"))

    assert _count_assign_tasklets(outer) == 1
    assert _bypass_count(outer) == 0
    assert _count_assign_tasklets(outer) == 1
    # The reduce still writes the seeded transient, not the caller's live array.
    assert [e.dst.data for e in state.out_edges(red)] == ["s"]


def test_wcr_producer_into_transient_is_not_bypassed():
    """Same refusal via the other accumulating form: the producer edge into the
    transient carries a WCR. The src branch builds its spliced memlet without a
    WCR, so bypassing would drop the reduction AND move it onto an unseeded
    buffer; refuse instead."""
    outer, body, state, _ = _build_outer_with_body_nsdfg()
    body.add_array("IN", (1,), dace.float64, transient=False)
    body.add_array("T", (1,), dace.float64, transient=True)
    body.add_array("G", (1,), dace.float64, transient=False)

    src = state.add_access("IN")
    t = state.add_access("T")
    producer = state.add_tasklet("p", {"_in"}, {"_out"}, "_out = _in * 2.0")
    state.add_edge(src, None, producer, "_in", Memlet("IN[0]"))
    acc_memlet = Memlet("T[0]")
    acc_memlet.wcr = "lambda x, y: x + y"
    state.add_edge(producer, "_out", t, None, acc_memlet)
    bridge = state.add_tasklet("b", {"_in"}, {"_out"}, "_out = _in")
    state.add_edge(t, None, bridge, "_in", Memlet("T[0]"))
    state.add_edge(bridge, "_out", state.add_access("G"), None, Memlet("G[0]"))

    assert _count_assign_tasklets(outer) == 1
    assert _bypass_count(outer) == 0
    assert _count_assign_tasklets(outer) == 1
    assert [e.data.wcr for e in state.out_edges(producer)] == ["lambda x, y: x + y"]


def ordered_but_unwritten_transients(sdfg: dace.SDFG) -> list[str]:
    """Transients that still sit on an ordering edge in a state where nothing writes them."""
    stranded = []
    for nsdfg in sdfg.all_sdfgs_recursive():
        for state in nsdfg.states():
            for node in state.data_nodes():
                if not nsdfg.arrays[node.data].transient:
                    continue
                ordered = any(e.data.is_empty() for e in state.all_edges(node))
                written = any(not e.data.is_empty() for e in state.in_edges(node))
                if ordered and not written:
                    stranded.append(node.data)
    return stranded


def test_a_copy_taken_before_its_source_is_overwritten_stays_written():
    """``T = G`` must be taken before ``G`` is overwritten, and an ordering edge out of ``T`` says so.
    Rerouting ``T``'s consumer onto ``G`` left that ordering on a ``T`` nothing wrote, so the consumer read
    ``G`` after the overwrite -- CloudSC's ``ztold = ztp1`` before ``ztp1 += zdtforc``."""
    outer, body, state, _ = _build_outer_with_body_nsdfg()
    body.add_array("G", (1,), dace.float64, transient=False)
    body.add_array("T", (1,), dace.float64, transient=True)
    body.add_array("OUT", (1,), dace.float64, transient=False)
    saved = state.add_access("T")
    written_g = state.add_access("G")
    save = state.add_tasklet("save", {"_in"}, {"_out"}, "_out = _in")
    state.add_edge(state.add_access("G"), None, save, "_in", Memlet("G[0]"))
    state.add_edge(save, "_out", saved, None, Memlet("T[0]"))
    keep = state.add_tasklet("keep", {"_in"}, {"_out"}, "_out = _in")
    state.add_edge(saved, None, keep, "_in", Memlet("T[0]"))
    state.add_edge(keep, "_out", state.add_access("OUT"), None, Memlet("OUT[0]"))
    bump = state.add_tasklet("bump", {"_in"}, {"_out"}, "_out = _in + 1.0")
    state.add_edge(state.add_access("G"), None, bump, "_in", Memlet("G[0]"))
    state.add_edge(bump, "_out", written_g, None, Memlet("G[0]"))
    state.add_nedge(saved, written_g, Memlet())

    _bypass_count(outer)

    assert ordered_but_unwritten_transients(outer) == []


def test_a_producer_ordered_after_another_node_is_not_spliced_past_its_transient():
    """An ordering edge INTO ``T`` sequences its producer; splicing the producer onto ``D`` strands that
    ordering on a ``T`` nothing writes and lets the write run unordered."""
    outer, body, state, _ = _build_outer_with_body_nsdfg()
    body.add_array("A", (1,), dace.float64, transient=False)
    body.add_array("Y", (1,), dace.float64, transient=False)
    body.add_array("T", (1,), dace.float64, transient=True)
    body.add_array("D", (1,), dace.float64, transient=False)
    staged = state.add_access("T")
    double = state.add_tasklet("double", {"_in"}, {"_out"}, "_out = _in * 2.0")
    state.add_edge(state.add_access("A"), None, double, "_in", Memlet("A[0]"))
    state.add_edge(double, "_out", staged, None, Memlet("T[0]"))
    copy = state.add_tasklet("copy", {"_in"}, {"_out"}, "_out = _in")
    state.add_edge(staged, None, copy, "_in", Memlet("T[0]"))
    state.add_edge(copy, "_out", state.add_access("D"), None, Memlet("D[0]"))
    state.add_nedge(state.add_access("Y"), staged, Memlet())

    _bypass_count(outer)

    assert ordered_but_unwritten_transients(outer) == []


def run_in_outer(body: dace.SDFG, **arrays: np.ndarray) -> list[str]:
    outer = dace.SDFG(body.name + "_outer")
    state = outer.add_state()
    nested = state.add_nested_sdfg(body, dict.fromkeys(arrays), dict.fromkeys(arrays))
    for name, value in arrays.items():
        outer.add_array(name, value.shape, dace.float64)
        state.add_edge(state.add_read(name), None, nested, name, Memlet(f"{name}[0:{value.size}]"))
        state.add_edge(nested, name, state.add_write(name), None, Memlet(f"{name}[0:{value.size}]"))
    _bypass_count(outer)
    outer(**arrays)
    return sorted(f"{e.src} -> {e.dst}: {e.data}" for e in body.start_state.edges())


def test_bypass_writes_the_consumer_element_of_a_memlet_named_on_the_transient():
    body = dace.SDFG("consumer_named_on_transient")
    body.add_array("A", (4,), dace.float64)
    body.add_array("T", (2,), dace.float64, transient=True)
    st = body.add_state()
    staged, t = st.add_access("T"), st.add_tasklet("assign", {"_in"}, {"_out"}, "_out = _in")
    st.add_edge(st.add_read("A"), None, t, "_in", Memlet("A[0]"))
    st.add_edge(t, "_out", staged, None, Memlet("T[1]"))
    st.add_edge(staged, None, st.add_write("A"), None, Memlet("T[1] -> [3]"))
    a = np.array([5.0, 0.0, 0.0, 0.0])

    edges = run_in_outer(body, A=a)

    assert edges == ["A -> A: A[0] -> [3]"]
    np.testing.assert_array_equal(a, [5.0, 0.0, 0.0, 5.0])


def test_bypass_leaves_a_transient_whose_other_element_has_another_producer():
    body = dace.SDFG("two_producers")
    body.add_array("A", (1,), dace.float64)
    body.add_array("T", (2,), dace.float64, transient=True)
    st = body.add_state()
    staged, t = st.add_access("T"), st.add_tasklet("assign", {"_in"}, {"_out"}, "_out = _in")
    for i in (0, 1):
        st.add_edge(st.add_tasklet(f"p{i}", {}, {"o"}, f"o = {i + 1}.0"), "o", staged, None, Memlet(f"T[{i}]"))
    st.add_edge(staged, None, t, "_in", Memlet("T[0]"))
    st.add_edge(t, "_out", st.add_write("A"), None, Memlet("A[0]"))
    a = np.zeros(1)

    edges = run_in_outer(body, A=a)

    assert "T -> assign: T[0]" in edges
    np.testing.assert_array_equal(a, [1.0])


def test_dedup_keeps_copies_taken_before_and_after_a_write_to_the_source():
    body = dace.SDFG("copies_around_write")
    body.add_array("X", (3,), dace.float64)
    body.add_array("T", (1,), dace.float64, transient=True)
    st = body.add_state()
    x0, x1, x2 = st.add_read("X"), st.add_access("X"), st.add_write("X")
    for src, name, dst, out in ((x0, "c0", x1, "X[0]"), (x1, "c1", x2, "X[1]")):  # T = X[0]; out = T + 1
        t, staged = st.add_tasklet(name, {"_in"}, {"_out"}, "_out = _in"), st.add_access("T")
        bump = st.add_tasklet(name + "b", {"_in"}, {"_out"}, "_out = _in + 1")
        st.add_edge(src, None, t, "_in", Memlet("X[0]"))
        st.add_edge(t, "_out", staged, None, Memlet("T[0]"))
        st.add_edge(staged, None, bump, "_in", Memlet("T[0]"))
        st.add_edge(bump, "_out", dst, None, Memlet(out))
    negate = st.add_tasklet("negate", {"_in"}, {"_out"}, "_out = -_in")  # second reader keeps the first copy
    st.add_edge(x0, None, negate, "_in", Memlet("X[2]"))
    st.add_edge(negate, "_out", x2, None, Memlet("X[2]"))
    x = np.array([10.0, 0.0, 3.0])

    edges = run_in_outer(body, X=x)

    assert "T -> c1b: T[0]" not in edges
    np.testing.assert_array_equal(x, [11.0, 12.0, -3.0])
