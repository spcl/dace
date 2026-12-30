# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np
import pytest

import dace
from dace.sdfg import utils as sdutil
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.array_elimination import ArrayElimination
from dace.transformation.passes.canonicalize import canonicalize


def test_redundant_simple():

    @dace.program
    def tester(A: dace.float64[20], B: dace.float64[20]):
        e = dace.ndarray([20], dace.float64)
        f = dace.ndarray([20], dace.float64)
        g = dace.ndarray([20], dace.float64)
        h = dace.ndarray([20], dace.float64)
        c = A + 1
        d = A + 2
        e[:] = c
        f[:] = d
        g[:] = f
        h[:] = d
        B[:] = g + e

    sdfg = tester.to_sdfg(simplify=False)
    sdutil.inline_sdfgs(sdfg)
    sdutil.fuse_states(sdfg)
    sdutil.inline_sdfgs(sdfg)
    sdutil.fuse_states(sdfg)
    Pipeline([ArrayElimination()]).apply_pass(sdfg, {})
    assert len(sdfg.arrays) == 4


def test_merge_simple():
    sdfg = dace.SDFG("tester")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [20], dace.float64)

    state = sdfg.add_state()
    a1 = state.add_read("A")
    a2 = state.add_read("A")
    b1 = state.add_write("B")
    b2 = state.add_write("B")
    t1 = state.add_tasklet("doit1", {"a"}, {"b"}, "b = a")
    t2 = state.add_tasklet("doit2", {"a"}, {"b"}, "b = a")
    state.add_edge(a1, None, t1, "a", dace.Memlet("A[0]"))
    state.add_edge(a2, None, t2, "a", dace.Memlet("A[1]"))
    state.add_edge(t1, "b", b1, None, dace.Memlet("B[0]"))
    state.add_edge(t2, "b", b2, None, dace.Memlet("B[1]"))

    Pipeline([ArrayElimination()]).apply_pass(sdfg, {})
    assert len(state.data_nodes()) == 2


def test_source_merge_refuses_when_data_is_also_written():
    """Frontend-emitted shape: state has two source AccessNodes (``in_degree
    == 0``) for ``b`` plus one sink AccessNode (``in_degree > 0``) for ``b``.
    The topological "fence" that keeps each source's downstream reader after
    the in-state write is the presence of distinct predecessor-less source
    nodes. Folding the two sources into one removes that fence and codegen
    is free to reorder a read past the write.

    ``ArrayElimination.merge_access_nodes`` must refuse the source-merge in
    this configuration. The three ``b`` nodes must survive.
    """
    from dace.sdfg import nodes

    sdfg = dace.SDFG("source_merge_with_write")
    sdfg.add_array("b", [10], dace.float64)
    sdfg.add_array("out", [10], dace.float64)
    state = sdfg.add_state()

    src_b1 = state.add_read("b")
    sink_b = state.add_write("b")
    t_write = state.add_tasklet("twrite", {"x"}, {"y"}, "y = x + 1.0")
    state.add_edge(src_b1, None, t_write, "x", dace.Memlet("b[0]"))
    state.add_edge(t_write, "y", sink_b, None, dace.Memlet("b[0]"))

    src_b2 = state.add_read("b")
    out_n = state.add_write("out")
    t_read = state.add_tasklet("tread", {"x"}, {"y"}, "y = x * 2.0")
    state.add_edge(src_b2, None, t_read, "x", dace.Memlet("b[0]"))
    state.add_edge(t_read, "y", out_n, None, dace.Memlet("out[0]"))

    sdfg.validate()

    b_nodes_before = [n for n in state.nodes() if isinstance(n, nodes.AccessNode) and n.data == "b"]
    assert len(b_nodes_before) == 3

    Pipeline([ArrayElimination()]).apply_pass(sdfg, {})

    b_nodes_after = [n for n in state.nodes() if isinstance(n, nodes.AccessNode) and n.data == "b"]
    assert len(b_nodes_after) == 3, (
        "ArrayElimination merged source AccessNodes of a data container that is "
        "also written in the same state -- this destroys the topological ordering "
        "that keeps the read after the write"
    )


def test_sink_merge_refuses_when_data_is_also_read():
    """Symmetric: state has two sink AccessNodes (``out_degree == 0``) for
    ``a`` plus one source AccessNode (``out_degree > 0``) for ``a``. The
    source's read must stay between the two writes in execution order;
    folding the two sinks removes that ordering.
    """
    from dace.sdfg import nodes

    sdfg = dace.SDFG("sink_merge_with_read")
    sdfg.add_array("a", [10], dace.float64)
    sdfg.add_array("b", [10], dace.float64)
    sdfg.add_array("c", [10], dace.float64)
    state = sdfg.add_state()

    src_b1 = state.add_read("b")
    sink_a1 = state.add_write("a")
    t_w1 = state.add_tasklet("tw1", {"x"}, {"y"}, "y = x + 1.0")
    state.add_edge(src_b1, None, t_w1, "x", dace.Memlet("b[0]"))
    state.add_edge(t_w1, "y", sink_a1, None, dace.Memlet("a[0]"))

    src_a = state.add_read("a")
    sink_c = state.add_write("c")
    t_r = state.add_tasklet("tr", {"x"}, {"y"}, "y = x * 2.0")
    state.add_edge(src_a, None, t_r, "x", dace.Memlet("a[0]"))
    state.add_edge(t_r, "y", sink_c, None, dace.Memlet("c[0]"))

    src_b2 = state.add_read("b")
    sink_a2 = state.add_write("a")
    t_w2 = state.add_tasklet("tw2", {"x"}, {"y"}, "y = x - 1.0")
    state.add_edge(src_b2, None, t_w2, "x", dace.Memlet("b[0]"))
    state.add_edge(t_w2, "y", sink_a2, None, dace.Memlet("a[0]"))

    sdfg.validate()

    a_nodes_before = [n for n in state.nodes() if isinstance(n, nodes.AccessNode) and n.data == "a"]
    assert len(a_nodes_before) == 3

    Pipeline([ArrayElimination()]).apply_pass(sdfg, {})

    a_nodes_after = [n for n in state.nodes() if isinstance(n, nodes.AccessNode) and n.data == "a"]
    assert len(a_nodes_after) == 3, (
        "ArrayElimination merged sink AccessNodes of a data container that is "
        "also read in the same state -- this destroys the topological ordering "
        "that keeps the read between the two writes"
    )


def test_redundant_copy_refuses_when_source_is_a_war_carrier():
    """A redundant COPY (``a -> a_snap`` with ``a_snap`` read downstream) must NOT be
    folded back onto its source when that source ``a`` is a WAR carrier -- read (into the
    copy) AND written in place in the same state via distinct AccessNodes. This is the
    anti-dependence snapshot of TSVC s212 (``a[i]=a[i]*c[i]; b[i]+=a[i+1]*d[i]``): folding
    ``a_snap`` onto ``a`` would redirect the read to the in-place-updated ``a`` and
    miscompile. The redundant-copy removal (RedundantArray/RedundantSecondArray) must skip it.
    """
    from dace.sdfg import nodes

    sdfg = dace.SDFG("redundant_copy_war_carrier")
    sdfg.add_array("a", [10], dace.float64)
    sdfg.add_array("b", [10], dace.float64)
    sdfg.add_array("c", [10], dace.float64)
    sdfg.add_transient("a_snap", [10], dace.float64)
    state = sdfg.add_state()

    # a (read-only source) -> a_snap : a full-array copy that LOOKS redundant.
    src_a = state.add_read("a")
    a_snap = state.add_access("a_snap")
    state.add_nedge(src_a, a_snap, dace.Memlet("a[0:10]"))

    # a_snap is read downstream (b[0] = a_snap[1]) -- so it is genuinely used.
    t_r = state.add_tasklet("read_snap", {"x"}, {"y"}, "y = x")
    sink_b = state.add_write("b")
    state.add_edge(a_snap, None, t_r, "x", dace.Memlet("a_snap[1]"))
    state.add_edge(t_r, "y", sink_b, None, dace.Memlet("b[0]"))

    # a is written IN PLACE (write-only sink) -> `a` is a read-and-written WAR carrier.
    src_c = state.add_read("c")
    sink_a = state.add_write("a")
    t_w = state.add_tasklet("update_a", {"x"}, {"y"}, "y = x * 2.0")
    state.add_edge(src_c, None, t_w, "x", dace.Memlet("c[0]"))
    state.add_edge(t_w, "y", sink_a, None, dace.Memlet("a[0]"))

    sdfg.validate()
    assert "a_snap" in sdfg.arrays

    Pipeline([ArrayElimination()]).apply_pass(sdfg, {})

    assert "a_snap" in sdfg.arrays, (
        "ArrayElimination folded a redundant-copy snapshot back onto its source "
        "`a`, which is also written in place in the same state (a WAR carrier) -- "
        "this breaks the anti-dependence break and miscompiles (TSVC s212)"
    )
    snap_nodes = [n for n in state.nodes() if isinstance(n, nodes.AccessNode) and n.data == "a_snap"]
    assert len(snap_nodes) == 1, "the a_snap snapshot AccessNode must survive (its read still routes through it)"


def test_redundant_copy_folds_when_its_readers_precede_the_source_write():
    """A copy of a WAR carrier folds when every read of the copy is ordered before the source's
    write (heat_3d: ``Ac = A[1:-1]; B = f(Ac); A[1:-1] = g(B)``): the write depends on the read."""
    sdfg = dace.SDFG("redundant_copy_ordered_war")
    sdfg.add_array("a", [10], dace.float64)
    sdfg.add_array("b", [10], dace.float64)
    sdfg.add_transient("a_snap", [10], dace.float64)
    state = sdfg.add_state()
    a_snap = state.add_access("a_snap")
    state.add_nedge(state.add_read("a"), a_snap, dace.Memlet("a[0:10]"))
    b = state.add_access("b")
    state.add_mapped_tasklet(
        "f",
        {"i": "0:10"},
        {"x": dace.Memlet("a_snap[i]")},
        "y = x + 1.0",
        {"y": dace.Memlet("b[i]")},
        external_edges=True,
        input_nodes={"a_snap": a_snap},
        output_nodes={"b": b},
    )
    state.add_mapped_tasklet(
        "g",
        {"i": "0:10"},
        {"x": dace.Memlet("b[i]")},
        "y = x * 2.0",
        {"y": dace.Memlet("a[i]")},
        external_edges=True,
        input_nodes={"b": b},
    )
    sdfg.validate()
    a = np.random.rand(10)
    ref_a, ref_b = (a + 1.0) * 2.0, a + 1.0

    Pipeline([ArrayElimination()]).apply_pass(sdfg, {})
    assert "a_snap" in sdfg.arrays, "only canonicalization's array elimination folds a copy of a WAR carrier"
    Pipeline([ArrayElimination(fold_ordered_copies=True)]).apply_pass(sdfg, {})

    assert "a_snap" not in sdfg.arrays
    b_out = np.zeros(10)
    sdfg(a=a, b=b_out)
    assert np.allclose(a, ref_a) and np.allclose(b_out, ref_b)


def test_source_merge_allowed_when_write_is_in_another_state():
    """Cross-state case: state S1 holds two source AccessNodes for ``b`` and
    no write; a separate state S2 (successor in the control-flow graph)
    writes ``b``. Within S1 the source-merge is SAFE -- the control-flow
    edge from S1 to S2 enforces ordering between the reads and the write.
    The refusal must be intra-state only, not over-eager.
    """
    from dace.sdfg import nodes

    sdfg = dace.SDFG("cross_state_safe_merge")
    sdfg.add_array("b", [10], dace.float64)
    sdfg.add_array("out1", [10], dace.float64)
    sdfg.add_array("out2", [10], dace.float64)

    s1 = sdfg.add_state("read_only")
    src_b1 = s1.add_read("b")
    src_b2 = s1.add_read("b")
    o1 = s1.add_write("out1")
    o2 = s1.add_write("out2")
    t1 = s1.add_tasklet("t1", {"x"}, {"y"}, "y = x + 1.0")
    t2 = s1.add_tasklet("t2", {"x"}, {"y"}, "y = x * 2.0")
    s1.add_edge(src_b1, None, t1, "x", dace.Memlet("b[0]"))
    s1.add_edge(t1, "y", o1, None, dace.Memlet("out1[0]"))
    s1.add_edge(src_b2, None, t2, "x", dace.Memlet("b[0]"))
    s1.add_edge(t2, "y", o2, None, dace.Memlet("out2[0]"))

    s2 = sdfg.add_state("write")
    sink_b = s2.add_write("b")
    src_o1 = s2.add_read("out1")
    t3 = s2.add_tasklet("t3", {"x"}, {"y"}, "y = x - 1.0")
    s2.add_edge(src_o1, None, t3, "x", dace.Memlet("out1[0]"))
    s2.add_edge(t3, "y", sink_b, None, dace.Memlet("b[0]"))

    sdfg.add_edge(s1, s2, dace.InterstateEdge())
    sdfg.validate()

    b_in_s1_before = [n for n in s1.nodes() if isinstance(n, nodes.AccessNode) and n.data == "b"]
    assert len(b_in_s1_before) == 2

    Pipeline([ArrayElimination()]).apply_pass(sdfg, {})

    b_in_s1_after = [n for n in s1.nodes() if isinstance(n, nodes.AccessNode) and n.data == "b"]
    assert len(b_in_s1_after) == 1, (
        "ArrayElimination should merge the two source b AccessNodes in S1 -- "
        "the write to b lives in a separate state and the inter-state edge "
        "enforces the ordering, so the merge is safe"
    )


def test_source_merge_preserves_carrier_raw_order_on_sibling_transient():
    """Regression for TSVC s254. Source-merge of two ``b`` source AccessNodes
    in the loop body destroys the implicit ordering between the *compute*
    chain (which reads ``b`` then reads the carried scalar ``x``) and the
    *seed-write* chain (which reads ``b`` then writes the next ``x``). After
    the merge, the codegen DFS visits the merged source's out-edges in
    insertion order, schedules the seed-write FIRST, and the subsequent
    compute reads the NEW ``x`` instead of the carried old value.

    The Phase 2.4a non-transient guard catches this when the merged source's
    own container is written in the state (``acc[c]`` in s243's body); it
    misses this case because the read+write pair lives on a DIFFERENT
    transient (``x``) while the merge target is ``b`` (read-only in the
    state).
    """
    import numpy as np

    from dace.transformation.passes.canonicalize.pipeline import build_stages
    from tests.corpus.tsvc.tsvc import s254_d_single

    sdfg = s254_d_single.to_sdfg(simplify=True)
    # Drive the SDFG to the state right BEFORE the final SimplifyPass enters
    # ArrayElimination -- the agent's bisect proved ArrayElimination is the
    # specific Simplify sub-pass that breaks s254.
    for label, pass_obj in build_stages():
        if label == "end":
            break
        if hasattr(pass_obj, "apply_pass"):
            try:
                pass_obj.apply_pass(sdfg, {})
            except Exception:
                pass
    # Run every Simplify sub-pass EXCEPT ArrayElimination -- proves the SDFG
    # at this point is correct.
    from dace.transformation.passes.simplify import SimplifyPass

    SimplifyPass(skip={"ArrayElimination"}).apply_pass(sdfg, {})
    sdfg.validate()

    n = 32
    rng = np.random.default_rng(254)
    a0 = rng.random(n)
    b = rng.random(n)
    a_exp = a0.copy()
    x = b[n - 1]
    for i in range(n):
        a_exp[i] = (b[i] + x) * 0.5
        x = b[i]

    sa = a0.copy()
    sdfg(a=sa, b=b.copy(), LEN_1D=n)
    assert np.allclose(sa, a_exp), "baseline (no ArrayElimination) must compute s254 correctly"

    # Now run ArrayElimination in isolation. If it preserves the carrier-RAW
    # ordering on the sibling transient ``x``, the kernel still computes the
    # right values. The pre-fix behaviour is divergence -- the seed-write
    # chain races ahead of the compute.
    Pipeline([ArrayElimination()]).apply_pass(sdfg, {})
    sdfg.validate()

    sa = a0.copy()
    sdfg(a=sa, b=b.copy(), LEN_1D=n)
    assert np.allclose(sa, a_exp), (
        "ArrayElimination broke the carrier RAW order: the two ``b`` source "
        "AccessNodes were merged, destroying the implicit ordering between "
        "the compute chain (reads OLD x) and the seed-write chain "
        "(writes NEW x). Fix must extend the Phase 2.4a refusal to also "
        "check sibling transients with both source AND sink in the same state."
    )


def test_slice_view_fold_preserves_anti_dependence_on_output():
    """Reduced from HPCAgent-Bench ``daubechies_dwt2d``. A NAMED full-array view of an output
    (``block = out[:]``) is read twice through strided slices and the results are then stored back
    into overlapping columns of ``out``. The read of ``out`` must happen BEFORE the first store.

    ``RemoveSliceView`` folds ``block``/``out_0`` into ``out`` and re-attaches their data edges at
    the END of ``out``'s adjacency, behind the empty ordering edge that fences the store. Codegen
    emits a state in depth-first topological order, so the store to ``out[:, 0:4]`` moved ahead of
    the ``7.0 * out[:, 1::2]`` read and the second half of the transform read back its own output.
    Since StateFusionExtended puts the happens-before edge on the view's real consumer, the fold may
    proceed; the read must still precede every store.
    """
    import numpy as np

    @dace.program
    def war(out: dace.float64[8, 8]):
        block = out[:8, :8]
        lo = 2.0 * block[:, 0:8:2] + 3.0 * block[:, 1:8:2]
        hi = 5.0 * block[:, 0:8:2] + 7.0 * block[:, 1:8:2]
        out[:8, 0:4] = lo
        out[:8, 4:8] = hi

    rng = np.random.default_rng(0)
    inp = rng.random((8, 8))
    expected = inp.copy()
    war.f(expected)

    sdfg = war.to_sdfg(simplify=True)
    sdfg.validate()

    # Structural: codegen's depth-first topological order must reach the read of ``out`` before every
    # store into it.

    checked = False
    for state in sdfg.states():
        writes = [
            n for n in state.data_nodes() if n.data == "out" and state.in_degree(n) > 0 and state.out_degree(n) == 0
        ]
        reads = [n for n in state.data_nodes() if n.data == "out" and state.in_degree(n) == 0]
        if not writes or not reads:
            continue
        views = [
            n
            for n in state.data_nodes()
            if isinstance(sdfg.arrays[n.data], dace.data.View) and sdutil.get_last_view_node(state, n) in reads
        ]
        order = list(sdutil.dfs_topological_sort(state))
        last_read = max(order.index(v) for v in views)
        first_write = min(order.index(w) for w in writes)
        assert last_read < first_write, (
            "codegen order puts the store into ``out`` ahead of the read of ``out`` -- the anti-dependence is gone"
        )
        checked = True
    assert checked, "expected a state that reads ``out`` and stores back into it"

    # Codegen text: the ``7.0 *`` multiply reads ``out``; it must be emitted before the store of ``lo``.
    code = [c.clean_code for c in sdfg.generate_code() if c.title == "Frame"][0]
    read_pos = code.rindex("7.0 *")
    write_pos = code.index("copy_lo_to_out", code.index("__program_"))
    assert read_pos < write_pos, "generated code stores into ``out`` before the read of ``out``"

    # Values: bit-exact against the NumPy reference.
    got = inp.copy()
    sdfg(out=got)
    assert np.array_equal(got, expected), f"wrong numbers, max deviation {np.abs(got - expected).max()}"


def test_slice_view_fold_still_removes_a_safe_view():
    """The anti-dependence guard must not blunt the pass: a named view of a container that is only
    READ in the state carries no write-after-read, so ``RemoveSliceView`` must still fold it away
    and the view descriptor must disappear.
    """
    import numpy as np

    @dace.program
    def safe(inp: dace.float64[8, 8], out: dace.float64[8, 4]):
        block = inp[:8, :8]
        out[:] = 2.0 * block[:, 0:8:2] + 3.0 * block[:, 1:8:2]

    sdfg = safe.to_sdfg(simplify=True)
    sdfg.validate()

    views = {
        n.data for state in sdfg.states() for n in state.data_nodes() if isinstance(sdfg.arrays[n.data], dace.data.View)
    }
    assert not views & {"block", "inp_0"}, (
        f"ArrayElimination stopped removing safe slice views: {sorted(views)} -- "
        "the anti-dependence guard must only fire when the viewed container is "
        "also written in the state"
    )

    rng = np.random.default_rng(1)
    inp = rng.random((8, 8))
    got = np.zeros((8, 4))
    sdfg(inp=inp, out=got)
    assert np.array_equal(got, 2.0 * inp[:, 0:8:2] + 3.0 * inp[:, 1:8:2])


def test_merging_views_with_different_bindings_keeps_the_second_node():
    """A mismatched view edge must decline the whole node merge, not delete its producer chain."""
    sdfg = dace.SDFG("mismatched_view_merge")
    sdfg.add_array("a", [5], dace.float64)
    sdfg.add_view("v", [4], dace.float64)
    sdfg.add_array("out", [2], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    v1, v2 = state.add_access("v"), state.add_access("v")
    second_binding = dace.Memlet("a[0:4]")
    second_binding.volume = 5
    state.add_edge(state.add_read("a"), None, v1, "views", dace.Memlet("a[0:4]"))
    state.add_edge(state.add_read("a"), None, v2, "views", second_binding)
    for index, view in enumerate((v1, v2)):
        tasklet = state.add_tasklet(f"use{index}", {"x": None}, {"y": None}, "y = x + 1.0")
        state.add_edge(view, None, tasklet, "x", dace.Memlet("v[0]"))
        state.add_edge(tasklet, "y", state.add_write("out"), None, dace.Memlet(f"out[{index}]"))
    sdfg.validate()
    reference = np.full(2, -9.0)
    inputs = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    sdfg(a=inputs, out=reference)
    assert np.array_equal(reference, [11.0, 11.0])

    removed = ArrayElimination().merge_access_nodes(state, {"v": [v1, v2]}, lambda node: node.data == "v")

    assert not removed
    assert v2 in state.nodes()
    assert len(list(state.in_edges_by_connector(v1, "views"))) == 1
    assert len(list(state.in_edges_by_connector(v2, "views"))) == 1
    sdfg.validate()
    result = np.full(2, -9.0)
    sdfg(a=inputs, out=result)
    assert np.array_equal(result, reference)


def test_folding_a_dead_view_chain_does_not_leave_its_source_isolated():
    """A state that only views a container through views nothing reads (cp2k_grid_integrate's broadcast gather
    indices) lost both views to the slice-view fold and kept the container's access node with no edges."""
    from dace.transformation.passes import analysis as ap

    S = dace.symbol("S")
    sdfg = dace.SDFG("dead_view_chain")
    sdfg.add_array("A", [S], dace.int64, transient=True)
    sdfg.add_array("out", [S], dace.int64)
    sdfg.add_view("A_view", [1, S], dace.int64)
    sdfg.add_view("A_view_view", [1, S], dace.int64)
    init = sdfg.add_state("init")
    fill = init.add_tasklet("fill", {}, {"o"}, "o = 1")
    me, mx = init.add_map("fill_map", dict(i="0:S"))
    init.add_nedge(me, fill, dace.Memlet())
    init.add_memlet_path(fill, mx, init.add_write("A"), src_conn="o", memlet=dace.Memlet("A[i]"))
    dead = sdfg.add_state_after(init, "dead_views")
    first_view = dead.add_access("A_view")
    dead.add_edge(dead.add_read("A"), None, first_view, "views", dace.Memlet("A[0:S]"))
    dead.add_edge(first_view, None, dead.add_access("A_view_view"), "views", dace.Memlet("A_view[0, 0:S]"))
    use = sdfg.add_state_after(dead, "use")
    use.add_nedge(use.add_read("A"), use.add_write("out"), dace.Memlet("A[0:S]"))
    sdfg.validate()

    results = {
        ap.StateReachability.__name__: ap.StateReachability().apply_pass(sdfg, {}),
        ap.FindAccessStates.__name__: ap.FindAccessStates().apply_pass(sdfg, {}),
    }
    ArrayElimination().apply_pass(sdfg, results)

    assert all(state.degree(node) > 0 for state in sdfg.states() for node in state.nodes()), [
        (state.label, str(node)) for state in sdfg.states() for node in state.nodes() if state.degree(node) == 0
    ]
    sdfg.validate()
    out = np.zeros(4, dtype=np.int64)
    sdfg(out=out, S=4)
    assert np.array_equal(out, [1, 1, 1, 1]), out


def test_remove_unused_scalars() -> None:
    sdfg = dace.SDFG("tester")
    sdfg.add_array("A", [10], dace.float32)
    sdfg.add_array("B", [10], dace.float32)
    sdfg.add_scalar("tmp", dace.int32, transient=True)

    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "copy",
        {"i": dace.subsets.Range.from_string("0:10")},
        code="a = b; t=1",
        inputs={"a": dace.Memlet("A[i]")},
        outputs={"b": dace.Memlet("B[i]"), "t": dace.Memlet("tmp[0]")},
        external_edges=True,
    )
    sdfg.simplify()
    assert "tmp" not in sdfg.arrays


def test_a_stepped_copy_back_is_not_an_in_place_update():
    """``t[j] = A[j]; A[0:5:2] = t``: folded, ``j`` would read the ``A[2 * (j // 2)]`` an earlier ``j`` rewrote."""
    sdfg = dace.SDFG("stepped_copy_back")
    sdfg.add_array("A", [6], dace.float64)
    sdfg.add_transient("t", [3], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    me, mx = state.add_map("m", {"j": "0:3"})
    tasklet = state.add_tasklet("add", {"i"}, {"o"}, "o = i + 1.0")
    temp = state.add_access("t")
    state.add_memlet_path(state.add_read("A"), me, tasklet, dst_conn="i", memlet=dace.Memlet("A[j]"))
    state.add_memlet_path(tasklet, mx, temp, src_conn="o", memlet=dace.Memlet("t[j]"))
    state.add_edge(temp, None, state.add_write("A"), None, dace.Memlet(data="t", subset="0:3", other_subset="0:5:2"))

    Pipeline([ArrayElimination(fold_ordered_copies=True)]).apply_pass(sdfg, {})
    a = np.array([1.0, 10.0, 100.0, 1e3, 1e4, 1e5])
    sdfg(A=a)
    assert a[4] == 101.0


# Reproducer (never remove): a snapshot folded onto an array that is rewritten and then read again (arrays-motion-6)
@pytest.mark.parametrize("fold_ordered_copies", [False, True])
def test_a_snapshot_stays_when_its_source_is_rewritten_and_read_again(fold_ordered_copies):
    sdfg = dace.SDFG(f"rewritten_and_read_{fold_ordered_copies}")
    for name in "ADE":
        sdfg.add_array(name, [4], dace.float64)
    for name in "BC":
        sdfg.add_transient(name, [4], dace.float64)
    state = sdfg.add_state()

    def mapped(label, source, target, code, read):
        write = state.add_access(target)
        state.add_mapped_tasklet(label, {"i": "0:4"}, {"x": dace.Memlet(f"{source}[i]")}, code,
                                 {"y": dace.Memlet(f"{target}[i]")}, input_nodes={source: read},
                                 output_nodes={target: write}, external_edges=True)  # fmt: skip
        return write

    snapshot = state.add_access("B")
    state.add_nedge(state.add_access("A"), snapshot, dace.Memlet("A[0:4]"))
    c = mapped("plus", "B", "C", "y = x + 1", snapshot)
    rewritten = mapped("twice", "C", "A", "y = x * 2", c)
    mapped("out", "A", "E", "y = x", rewritten)
    mapped("late", "B", "D", "y = x", snapshot)

    Pipeline([ArrayElimination(fold_ordered_copies=fold_ordered_copies)]).apply_pass(sdfg, {})
    D = np.zeros(4)
    sdfg(A=np.arange(4.0), D=D, E=np.zeros(4))
    assert np.array_equal(D, np.arange(4.0))


@pytest.mark.parametrize("fold_ordered_copies", [False, True])
def test_a_buffer_flushed_into_an_array_read_again_folds_when_the_old_value_is_read_first(fold_ordered_copies):
    sdfg = dace.SDFG(f"flush_and_read_{fold_ordered_copies}")
    for name in "AE":
        sdfg.add_array(name, [4], dace.float64)
    sdfg.add_transient("B", [4], dace.float64)
    state = sdfg.add_state()

    def mapped(label, source, target, code, read):
        write = state.add_access(target)
        state.add_mapped_tasklet(label, {"i": "0:4"}, {"x": dace.Memlet(f"{source}[i]")}, code,
                                 {"y": dace.Memlet(f"{target}[i]")}, input_nodes={source: read},
                                 output_nodes={target: write}, external_edges=True)  # fmt: skip
        return write

    buffer = mapped("double", "A", "B", "y = x * 2", state.add_access("A"))
    rewritten = state.add_access("A")
    state.add_nedge(buffer, rewritten, dace.Memlet("B[0:4]"))
    mapped("out", "A", "E", "y = x + 1", rewritten)

    Pipeline([ArrayElimination(fold_ordered_copies=fold_ordered_copies)]).apply_pass(sdfg, {})
    assert "B" not in sdfg.arrays
    A, E = np.arange(4.0), np.zeros(4)
    sdfg(A=A, E=E)
    assert np.array_equal(A, 2 * np.arange(4.0)) and np.array_equal(E, A + 1)


# Reproducer (never remove): a seed read behind the write it must see stayed, as a buffer of its own
@pytest.mark.parametrize("fold_ordered_copies", [False, True])
def test_a_copy_read_behind_a_write_folds_when_its_readers_precede_the_later_ones(fold_ordered_copies):
    """``t = c[0]; c[0] = t + 1; seed = c[0]; c[1] = 2 * seed; out = c[1]``: ``seed`` is ``c[0]``."""
    sdfg = dace.SDFG(f"seed_behind_a_write_{fold_ordered_copies}")
    sdfg.add_array("c", [4], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_transient("seed", [1], dace.float64)
    state = sdfg.add_state()

    def step(label, source, index, code, target):
        tasklet = state.add_tasklet(label, {"x"}, {"y"}, code)
        state.add_edge(source, None, tasklet, "x", dace.Memlet(f"{source.data}[{index[0]}]"))
        state.add_edge(tasklet, "y", target, None, dace.Memlet(f"{target.data}[{index[1]}]"))
        return target

    first = step("first", state.add_access("c"), (0, 0), "y = x + 1", state.add_access("c"))
    seed = state.add_access("seed")
    state.add_nedge(first, seed, dace.Memlet("c[0]"))
    second = step("second", seed, (0, 1), "y = 2 * x", state.add_access("c"))
    step("last", second, (1, 0), "y = x", state.add_access("out"))

    Pipeline([ArrayElimination(fold_ordered_copies=fold_ordered_copies)]).apply_pass(sdfg, {})
    assert "seed" not in sdfg.arrays
    c, out = np.arange(4.0), np.zeros(1)
    sdfg(c=c, out=out)
    assert np.array_equal(c, [1, 2, 2, 3]) and out[0] == 2


def copy_before_overwrite(name: str, overwrites: str, read_after: bool = False, copy_out: bool = False) -> dace.SDFG:
    """``A = x; t = A[0:4]; A[overwrites] = 0; y = t`` in one state. The copy precedes the overwrite, but nothing orders
    its reader. With ``read_after`` the reader adds the new ``A[7]``, with ``copy_out`` it is a copy."""
    sdfg = dace.SDFG(name)
    for array, size in (("x", 8), ("A", 8), ("y", 4)):
        sdfg.add_array(array, [size], dace.float64)
    sdfg.add_transient("t", [4], dace.float64)
    state = sdfg.add_state()
    old, new, copied, y = (state.add_access(array) for array in ("A", "A", "t", "y"))
    fill = dict(external_edges=True, output_nodes=dict(A=old))
    state.add_mapped_tasklet(
        "fill", dict(i="0:8"), dict(v=dace.Memlet("x[i]")), "o = v", dict(o=dace.Memlet("A[i]")), **fill
    )
    state.add_nedge(old, copied, dace.Memlet("A[0:4] -> [0:4]"))
    clear = dict(external_edges=True, output_nodes=dict(A=new))
    _, clear_entry, _ = state.add_mapped_tasklet(
        "clear", dict(i=overwrites), {}, "o = 0", dict(o=dace.Memlet("A[i]")), **clear
    )
    state.add_nedge(copied, clear_entry, dace.Memlet())
    if copy_out:
        state.add_nedge(copied, y, dace.Memlet("t[0:4] -> [0:4]"))
        return sdfg
    inputs, code = dict(v=dace.Memlet("t[i]")), "o = v"
    if read_after:
        inputs["last"], code = dace.Memlet("A[7]"), "o = v + last"
    use = dict(external_edges=True, input_nodes=dict(t=copied, A=new), output_nodes=dict(y=y))
    state.add_mapped_tasklet("use", dict(i="0:4"), inputs, code, dict(o=dace.Memlet("y[i]")), **use)
    return sdfg


# Reproducer (never remove): a copy of a container written before was folded past its overwrite, y was 0 (ArrayElimination)
@pytest.mark.parametrize(
    "case, overwrites, options, folds",
    [
        ("unordered", "0:8", {}, True),
        ("disjoint", "4:8", {}, True),
        ("copied_out", "0:8", dict(copy_out=True), True),
        ("reads_the_new_value", "0:8", dict(read_after=True), False),
    ],
)
@pytest.mark.parametrize("prepare", ("eliminate", "simplify", "canonicalize"))
def test_a_copy_folds_if_its_readers_can_end_before_the_source_is_overwritten(
    case, overwrites, options, folds, prepare
):
    sdfg = copy_before_overwrite(f"copy_before_overwrite_{case}_{prepare}", overwrites, **options)
    if prepare == "eliminate":
        Pipeline([ArrayElimination()]).apply_pass(sdfg, {})
        assert ("t" not in sdfg.arrays or isinstance(sdfg.arrays["t"], dace.data.View)) == folds
    elif prepare == "simplify":
        sdfg.simplify()
    else:
        canonicalize(sdfg)
    x, A, y = np.arange(1.0, 9.0), np.zeros(8), np.zeros(4)
    sdfg(x=x, A=A, y=y)
    assert np.array_equal(y, x[:4])
    assert np.array_equal(A, np.where(np.arange(8) < int(overwrites[0]), x, 0))


if __name__ == "__main__":
    test_redundant_simple()
    test_merge_simple()
    test_source_merge_refuses_when_data_is_also_written()
    test_redundant_copy_folds_when_its_readers_precede_the_source_write()
    test_sink_merge_refuses_when_data_is_also_read()
    test_source_merge_allowed_when_write_is_in_another_state()
    test_source_merge_preserves_carrier_raw_order_on_sibling_transient()
    test_slice_view_fold_preserves_anti_dependence_on_output()
    test_slice_view_fold_still_removes_a_safe_view()
    test_merging_views_with_different_bindings_keeps_the_second_node()
    test_remove_unused_scalars()
    test_a_stepped_copy_back_is_not_an_in_place_update()
    test_a_snapshot_stays_when_its_source_is_rewritten_and_read_again(False)
    test_a_snapshot_stays_when_its_source_is_rewritten_and_read_again(True)
    test_a_buffer_flushed_into_an_array_read_again_folds_when_the_old_value_is_read_first(False)
    test_a_buffer_flushed_into_an_array_read_again_folds_when_the_old_value_is_read_first(True)
    test_a_copy_read_behind_a_write_folds_when_its_readers_precede_the_later_ones(False)
    test_a_copy_read_behind_a_write_folds_when_its_readers_precede_the_later_ones(True)
    for form in ("eliminate", "simplify", "canonicalize"):
        for arguments in (
            ("unordered", "0:8", {}, True),
            ("disjoint", "4:8", {}, True),
            ("copied_out", "0:8", dict(copy_out=True), True),
            ("reads_the_new_value", "0:8", dict(read_after=True), False),
        ):
            test_a_copy_folds_if_its_readers_can_end_before_the_source_is_overwritten(*arguments, form)
