# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy

import pytest

import dace
from dace.sdfg import dealias, nodes
from dace.sdfg import utils as sdutils
from dace.sdfg.graph import SubgraphView
from dace.sdfg.state import ConditionalBlock
from dace.transformation.dataflow import MapFission
from dace.transformation.helpers import nest_state_subgraph
from dace.transformation.interstate import InlineSDFG
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR
from tests.sdfg.cfg_list_in_place_test import assert_tree_consistent


def assert_cfg_list_matches_reset(sdfg: dace.SDFG) -> None:
    """The kept CFG list and ids equal a fresh copy's after ``reset_cfg_list``, and every parent pointer holds."""
    fresh = copy.deepcopy(sdfg)
    fresh.reset_cfg_list()
    kept = [(type(r).__name__, r.label, r.cfg_id) for r in sdfg.cfg_list]
    assert kept == [(type(r).__name__, r.label, r.cfg_id) for r in fresh.cfg_list]
    assert_tree_consistent(sdfg)


import numpy as np


def mapfission_sdfg():
    sdfg = dace.SDFG("mapfission")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("B", [2], dace.float64)
    sdfg.add_scalar("scal", dace.float64, transient=True)
    sdfg.add_scalar("s1", dace.float64, transient=True)
    sdfg.add_transient("s2", [2], dace.float64)
    sdfg.add_transient("s3out", [1], dace.float64)
    state = sdfg.add_state()

    # Nodes
    rnode = state.add_read("A")
    ome, omx = state.add_map("outer", dict(i="0:2"))
    t1 = state.add_tasklet("one", {"a"}, {"b"}, "b = a[0] + a[1]")
    ime2, imx2 = state.add_map("inner", dict(j="0:2"))
    t2 = state.add_tasklet("two", {"a"}, {"b"}, "b = a * 2")
    s24node = state.add_access("s2")
    s34node = state.add_access("s3out")
    ime3, imx3 = state.add_map("inner", dict(j="0:2"))
    t3 = state.add_tasklet("three", {"a"}, {"b"}, "b = a[0] * 3")
    scalar = state.add_tasklet("scalar", {}, {"out"}, "out = 5.0")
    t4 = state.add_tasklet(
        "four", {"ione", "itwo", "ithree", "sc"}, {"out"}, "out = ione + itwo[0] * itwo[1] + ithree + sc"
    )
    wnode = state.add_write("B")

    # Edges
    state.add_nedge(ome, scalar, dace.Memlet())
    state.add_memlet_path(rnode, ome, t1, memlet=dace.Memlet.simple("A", "2*i:2*i+2"), dst_conn="a")
    state.add_memlet_path(rnode, ome, ime2, t2, memlet=dace.Memlet.simple("A", "2*i+j"), dst_conn="a")
    state.add_memlet_path(t2, imx2, s24node, memlet=dace.Memlet.simple("s2", "j"), src_conn="b")
    state.add_memlet_path(rnode, ome, ime3, t3, memlet=dace.Memlet.simple("A", "2*i:2*i+2"), dst_conn="a")
    state.add_memlet_path(t3, imx3, s34node, memlet=dace.Memlet.simple("s3out", "0"), src_conn="b")

    s1node = state.add_access("s1")
    state.add_edge(t1, "b", s1node, None, dace.Memlet.simple("s1", "0"))
    state.add_edge(s1node, None, t4, "ione", dace.Memlet.simple("s1", "0"))
    state.add_edge(s24node, None, t4, "itwo", dace.Memlet.simple("s2", "0:2"))
    state.add_edge(s34node, None, t4, "ithree", dace.Memlet.simple("s3out", "0"))
    scalnode = state.add_access("scal")
    state.add_edge(scalar, "out", scalnode, None, dace.Memlet.simple("scal", "0"))
    state.add_edge(scalnode, None, t4, "sc", dace.Memlet.simple("scal", "0"))
    state.add_memlet_path(t4, omx, wnode, memlet=dace.Memlet.simple("B", "i"), src_conn="out")

    sdfg.validate()
    return sdfg


def config():
    A = np.random.rand(4)
    expected = np.zeros([2], dtype=np.float64)
    expected[0] = (A[0] + A[1]) + (A[0] * 2 * A[1] * 2) + (A[0] * 3) + 5.0
    expected[1] = (A[2] + A[3]) + (A[2] * 2 * A[3] * 2) + (A[2] * 3) + 5.0
    return A, expected


def test_subgraph():
    A, expected = config()
    B = np.random.rand(2)

    graph = mapfission_sdfg()
    assert graph.apply_transformations(MapFission) > 0
    graph(A=A, B=B)

    assert np.allclose(B, expected)


def test_nested_sdfg():
    A, expected = config()
    B = np.random.rand(2)

    # Nest the subgraph within the outer map, then apply transformation
    graph = mapfission_sdfg()
    state = graph.nodes()[0]
    topmap = next(node for node in state.nodes() if isinstance(node, nodes.MapEntry) and node.label == "outer")
    subgraph = state.scope_subgraph(topmap, include_entry=False, include_exit=False)
    nest_state_subgraph(graph, state, subgraph)
    assert graph.apply_transformations(MapFission) > 0
    graph(A=A, B=B)
    assert np.allclose(B, expected)


def test_nested_transient():
    """Test nested SDFGs with transients."""

    # Inner SDFG
    nsdfg = dace.SDFG("nested")
    nsdfg.add_array("a", [1], dace.float64)
    nsdfg.add_array("b", [1], dace.float64)
    nsdfg.add_transient("t", [1], dace.float64)

    # a->t state
    nstate = nsdfg.add_state()
    irnode = nstate.add_read("a")
    task = nstate.add_tasklet("t1", {"inp"}, {"out"}, "out = 2*inp")
    iwnode = nstate.add_write("t")
    nstate.add_edge(irnode, None, task, "inp", dace.Memlet.simple("a", "0"))
    nstate.add_edge(task, "out", iwnode, None, dace.Memlet.simple("t", "0"))

    # t->a state
    first_state = nstate
    nstate = nsdfg.add_state()
    irnode = nstate.add_read("t")
    task = nstate.add_tasklet("t2", {"inp"}, {"out"}, "out = 3*inp")
    iwnode = nstate.add_write("b")
    nstate.add_edge(irnode, None, task, "inp", dace.Memlet.simple("t", "0"))
    nstate.add_edge(task, "out", iwnode, None, dace.Memlet.simple("b", "0"))

    nsdfg.add_edge(first_state, nstate, dace.InterstateEdge())

    # Outer SDFG
    sdfg = dace.SDFG("nested_transient_fission")
    sdfg.add_array("A", [2], dace.float64)
    state = sdfg.add_state()
    rnode = state.add_read("A")
    wnode = state.add_write("A")
    me, mx = state.add_map("outer", dict(i="0:2"))
    nsdfg_node = state.add_nested_sdfg(nsdfg, {"a"}, {"b"})
    state.add_memlet_path(rnode, me, nsdfg_node, dst_conn="a", memlet=dace.Memlet.simple("A", "i"))
    state.add_memlet_path(nsdfg_node, mx, wnode, src_conn="b", memlet=dace.Memlet.simple("A", "i"))

    assert sdfg.apply_transformations_repeated(MapFission) > 0

    # Test
    A = np.random.rand(2)
    expected = A * 6
    sdfg(A=A)
    assert np.allclose(A, expected)


def test_inputs_outputs():
    """
    Test subgraphs where the computation modules that are in the middle
    connect to the outside.
    """

    sdfg = dace.SDFG("inputs_outputs_fission")
    sdfg.add_array("in1", [2], dace.float64)
    sdfg.add_array("in2", [2], dace.float64)
    sdfg.add_scalar("tmp", dace.float64, transient=True)
    sdfg.add_array("out1", [2], dace.float64)
    sdfg.add_array("out2", [2], dace.float64)
    state = sdfg.add_state()
    in1 = state.add_read("in1")
    in2 = state.add_read("in2")
    out1 = state.add_write("out1")
    out2 = state.add_write("out2")
    me, mx = state.add_map("outer", dict(i="0:2"))
    t1 = state.add_tasklet("t1", {"i1"}, {"o1", "o2"}, "o1 = i1 * 2; o2 = i1 * 5")
    t2 = state.add_tasklet("t2", {"i1", "i2"}, {"o1"}, "o1 = i1 * i2")
    state.add_memlet_path(in1, me, t1, dst_conn="i1", memlet=dace.Memlet.simple("in1", "i"))
    state.add_memlet_path(in2, me, t2, dst_conn="i2", memlet=dace.Memlet.simple("in2", "i"))
    state.add_edge(t1, "o1", t2, "i1", dace.Memlet.simple("tmp", "0"))
    state.add_memlet_path(t2, mx, out1, src_conn="o1", memlet=dace.Memlet.simple("out1", "i"))
    state.add_memlet_path(t1, mx, out2, src_conn="o2", memlet=dace.Memlet.simple("out2", "i"))

    assert sdfg.apply_transformations(MapFission) > 0

    # Test
    A, B, C, D = tuple(np.random.rand(2) for _ in range(4))
    expected_C = (A * 2) * B
    expected_D = A * 5
    sdfg(in1=A, in2=B, out1=C, out2=D)
    assert np.allclose(C, expected_C)
    assert np.allclose(D, expected_D)


def test_multidim():
    sdfg = dace.SDFG("mapfission_multidim")
    sdfg.add_array("A", [2, 3], dace.float64)
    state = sdfg.add_state()
    me, mx = state.add_map("outer", dict(i="0:2", j="0:3"))

    nsdfg = dace.SDFG("nested")
    nsdfg.add_array("a", [1], dace.float64)
    nstate = nsdfg.add_state()
    t = nstate.add_tasklet("reset", {}, {"out"}, "out = 0")
    a = nstate.add_write("a")
    nstate.add_edge(t, "out", a, None, dace.Memlet.simple("a", "0"))
    nsdfg_node = state.add_nested_sdfg(nsdfg, {}, {"a"})

    state.add_edge(me, None, nsdfg_node, None, dace.Memlet())
    anode = state.add_write("A")
    state.add_memlet_path(nsdfg_node, mx, anode, src_conn="a", memlet=dace.Memlet.simple("A", "i,j"))

    assert sdfg.apply_transformations_repeated(MapFission) > 0

    # Test
    A = np.random.rand(2, 3)
    sdfg(A=A)
    assert np.allclose(A, np.zeros_like(A))


def test_offsets():
    sdfg = dace.SDFG("mapfission_offsets")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_scalar("interim", dace.float64, transient=True)
    state = sdfg.add_state()
    me, mx = state.add_map("outer", dict(i="10:20"))

    t1 = state.add_tasklet("addone", {"a"}, {"b"}, "b = a + 1")
    t2 = state.add_tasklet("addtwo", {"a"}, {"b"}, "b = a + 2")

    aread = state.add_read("A")
    awrite = state.add_write("A")
    state.add_memlet_path(aread, me, t1, dst_conn="a", memlet=dace.Memlet.simple("A", "i"))
    state.add_edge(t1, "b", t2, "a", dace.Memlet.simple("interim", "0"))
    state.add_memlet_path(t2, mx, awrite, src_conn="b", memlet=dace.Memlet.simple("A", "i"))

    assert sdfg.apply_transformations(MapFission) > 0

    dace.propagate_memlets_sdfg(sdfg)
    sdfg.validate()

    # Test
    A = np.random.rand(20)
    expected = A.copy()
    expected[10:] += 3
    sdfg(A=A)
    assert np.allclose(A, expected)


def test_offsets_array():
    sdfg = dace.SDFG("mapfission_offsets2")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("interim", [1], dace.float64, transient=True)
    state = sdfg.add_state()
    me, mx = state.add_map("outer", dict(i="10:20"))

    t1 = state.add_tasklet("addone", {"a"}, {"b"}, "b = a + 1")
    interim = state.add_access("interim")
    t2 = state.add_tasklet("addtwo", {"a"}, {"b"}, "b = a + 2")

    aread = state.add_read("A")
    awrite = state.add_write("A")
    state.add_memlet_path(aread, me, t1, dst_conn="a", memlet=dace.Memlet.simple("A", "i"))
    state.add_edge(t1, "b", interim, None, dace.Memlet.simple("interim", "0"))
    state.add_edge(interim, None, t2, "a", dace.Memlet.simple("interim", "0"))
    state.add_memlet_path(t2, mx, awrite, src_conn="b", memlet=dace.Memlet.simple("A", "i"))

    assert sdfg.apply_transformations(MapFission) > 0

    dace.propagate_memlets_sdfg(sdfg)
    sdfg.validate()

    # Test
    A = np.random.rand(20)
    expected = A.copy()
    expected[10:] += 3
    sdfg(A=A)
    assert np.allclose(A, expected)


def test_mapfission_with_symbols():
    """
    Tests MapFission in the case of a Map containing a NestedSDFG that is using some symbol from the top-level SDFG
    missing from the NestedSDFG's symbol mapping. Please note that this is an unusual case that is difficult to
    reproduce and ultimately unrelated to MapFission. Consider solving the underlying issue and then deleting this
    test and the corresponding (obsolete) code in MapFission.
    """

    M, N = dace.symbol("M"), dace.symbol("N")

    sdfg = dace.SDFG("tasklet_code_with_symbols")
    sdfg.add_array("A", (M, N), dace.int32)
    sdfg.add_array("B", (M, N), dace.int32)

    state = sdfg.add_state("parent", is_start_block=True)
    me, mx = state.add_map("parent_map", {"i": "0:N"})

    nsdfg = dace.SDFG("nested_sdfg")
    nsdfg.add_scalar("inner_A", dace.int32)
    nsdfg.add_scalar("inner_B", dace.int32)

    nstate = nsdfg.add_state("child", is_start_block=True)
    na = nstate.add_access("inner_A")
    nb = nstate.add_access("inner_B")
    ta = nstate.add_tasklet("tasklet_A", {}, {"__out"}, "__out = M")
    tb = nstate.add_tasklet("tasklet_B", {}, {"__out"}, "__out = M")
    nstate.add_edge(ta, "__out", na, None, dace.Memlet.from_array("inner_A", nsdfg.arrays["inner_A"]))
    nstate.add_edge(tb, "__out", nb, None, dace.Memlet.from_array("inner_B", nsdfg.arrays["inner_B"]))

    a = state.add_access("A")
    b = state.add_access("B")
    t = state.add_nested_sdfg(nsdfg, {}, {"inner_A", "inner_B"})
    state.add_nedge(me, t, dace.Memlet())
    state.add_memlet_path(t, mx, a, memlet=dace.Memlet("A[0, i]"), src_conn="inner_A")
    state.add_memlet_path(t, mx, b, memlet=dace.Memlet("B[0, i]"), src_conn="inner_B")

    num = sdfg.apply_transformations_repeated(MapFission)
    assert num == 1

    A = np.ndarray((2, 10), dtype=np.int32)
    B = np.ndarray((2, 10), dtype=np.int32)
    sdfg(A=A, B=B, M=2, N=10)

    ref = np.full((10,), fill_value=2, dtype=np.int32)

    assert np.array_equal(A[0], ref)
    assert np.array_equal(B[0], ref)


def test_two_edges_through_map():
    """
    Tests MapFission in the case of a Map with a component that has two inputs from a single data container. In such
    cases, using `fill_scope_connectors` will lead to broken Map connectors. The tests confirms that new code in the
    transformation manually adding the appropriate Map connectors works properly.
    """

    N = dace.symbol("N")

    sdfg = dace.SDFG("two_edges_through_map")
    sdfg.add_array("A", (N,), dace.int32)
    sdfg.add_array("B", (N,), dace.int32)

    state = sdfg.add_state("parent", is_start_block=True)
    me, mx = state.add_map("parent_map", {"i": "0:N"})

    nsdfg = dace.SDFG("nested_sdfg")
    nsdfg.add_array("inner_A", (N,), dace.int32)
    nsdfg.add_scalar("inner_B", dace.int32)

    nstate = nsdfg.add_state("child", is_start_block=True)
    na = nstate.add_access("inner_A")
    nb = nstate.add_access("inner_B")
    t = nstate.add_tasklet("tasklet", {"__in1", "__in2"}, {"__out"}, "__out = __in1 + __in2")
    nstate.add_edge(na, None, t, "__in1", dace.Memlet("inner_A[i]"))
    nstate.add_edge(na, None, t, "__in2", dace.Memlet("inner_A[N-i-1]"))
    nstate.add_edge(t, "__out", nb, None, dace.Memlet.from_array("inner_B", nsdfg.arrays["inner_B"]))

    a = state.add_access("A")
    b = state.add_access("B")
    t = state.add_nested_sdfg(nsdfg, {"inner_A"}, {"inner_B"}, {"N": "N", "i": "i"})
    state.add_memlet_path(a, me, t, memlet=dace.Memlet.from_array("A", sdfg.arrays["A"]), dst_conn="inner_A")
    state.add_memlet_path(t, mx, b, memlet=dace.Memlet("B[i]"), src_conn="inner_B")

    num = sdfg.apply_transformations_repeated(MapFission)
    assert num == 1

    A = np.arange(10, dtype=np.int32)
    B = np.ndarray((10,), dtype=np.int32)
    sdfg(A=A, B=B, N=10)

    ref = np.full((10,), fill_value=9, dtype=np.int32)

    assert np.array_equal(B, ref)


def test_if_scope():

    @dace.program
    def map_with_if(A: dace.int32[10]):
        for i in dace.map[0:10]:
            if i < 5:
                A[i] = 0
            else:
                A[i] = 1

    ref = np.array([0] * 5 + [1] * 5, dtype=np.int32)

    sdfg = map_with_if.to_sdfg()
    val0 = np.ndarray((10,), dtype=np.int32)
    sdfg(A=val0)
    assert np.array_equal(val0, ref)

    sdfg.apply_transformations_repeated(MapFission)

    val1 = np.ndarray((10,), dtype=np.int32)
    sdfg(A=val1)
    assert np.array_equal(val1, ref)


def test_if_scope_2():

    @dace.program
    def map_with_if_2(A: dace.int32[10]):
        for i in dace.map[0:10]:
            j = i < 5
            if j:
                A[i] = 0
            else:
                A[i] = 1

    ref = np.array([0] * 5 + [1] * 5, dtype=np.int32)

    sdfg = map_with_if_2.to_sdfg()
    val0 = np.ndarray((10,), dtype=np.int32)
    sdfg(A=val0)
    assert np.array_equal(val0, ref)

    sdfg.apply_transformations_repeated(MapFission)

    val1 = np.ndarray((10,), dtype=np.int32)
    sdfg(A=val1)
    assert np.array_equal(val1, ref)


# Reproducer: ICON VT's clipping kernel stayed one map over the levels: its guard reads the count the first part writes
def test_a_condition_reading_a_container_the_body_writes_fissions_with_the_read_widened():
    @dace.program
    def guard_on_a_computed_flag(A: dace.int32[10]):
        for i in dace.map[0:10]:
            j = i < 5
            if j:
                A[i] = 0
            else:
                A[i] = 1

    sdfg = guard_on_a_computed_flag.to_sdfg(simplify=False)
    assert sdfg.apply_transformations_repeated(MapFission) > 0
    conditions = [
        cond.as_string
        for block in sdfg.all_control_flow_blocks(recursive=True)
        if isinstance(block, ConditionalBlock)
        for cond, branch in block.branches
        if cond is not None
    ]
    assert conditions and all("[" in cond for cond in conditions), conditions
    out = np.full(10, 7, dtype=np.int32)
    sdfg(A=out)
    assert np.array_equal(out, np.array([0] * 5 + [1] * 5, dtype=np.int32))


def test_array_copy_outside_scope():
    """
    This test checks for two issues occuring when MapFission applies on a NestedSDFG with a state-subgraph
    containing copies among AccessNodes. In such cases, these copies may end up outside the scope of the generated
    Maps (after MapFssion), potentially leading to the following errors:
    1. The memlet subset corresponding to a NestedSDFG connector (input/output) may have its dimensionality
    erroneously increased.
    2. The memlet subset corresponding to a NestedSDFG connector (input/output) may not be propagated even if it uses
    the Map's parameters.
    """

    sdfg = dace.SDFG("array_copy_outside_scope")
    iname, _ = sdfg.add_array("inp", (10,), dtype=dace.int32)
    oname, _ = sdfg.add_array("out", (10,), dtype=dace.int32)

    nsdfg = dace.SDFG("nested_sdfg")
    niname, nidesc = nsdfg.add_array("ninp", (1,), dtype=dace.int32)
    ntname, ntdesc = nsdfg.add_scalar("ntmp", dtype=dace.int32, transient=True)
    noname, nodesc = nsdfg.add_array("nout", (1,), dtype=dace.int32)

    nstate = nsdfg.add_state("nmain")
    ninode = nstate.add_access(niname)
    ntnode = nstate.add_access(ntname)
    nonode = nstate.add_access(noname)
    tasklet = nstate.add_tasklet("tasklet", {"__inp"}, {"__out"}, "__out = __inp + 1")
    nstate.add_edge(ninode, None, tasklet, "__inp", dace.Memlet.from_array(niname, nidesc))
    nstate.add_edge(tasklet, "__out", ntnode, None, dace.Memlet.from_array(ntname, ntdesc))
    nstate.add_nedge(ntnode, nonode, dace.Memlet.from_array(noname, nodesc))

    state = sdfg.add_state("main")
    inode = state.add_access(iname)
    onode = state.add_access(oname)
    me, mx = state.add_map("map", {"i": "0:10"})
    snode = state.add_nested_sdfg(nsdfg, {"ninp"}, {"nout"})
    state.add_memlet_path(inode, me, snode, memlet=dace.Memlet(data=iname, subset="i"), dst_conn="ninp")
    state.add_memlet_path(snode, mx, onode, memlet=dace.Memlet(data=oname, subset="i"), src_conn="nout")

    # Issue no. 1 will be caught by validation after MapFission
    sdfg.apply_transformations(MapFission)

    # Issue no. 2 will be caught by code-generation due to `i` existing in a memlet outside the Map's scope.
    A = np.arange(10, dtype=np.int32)
    B = np.empty((10,), dtype=np.int32)
    sdfg(inp=A, out=B)
    assert np.array_equal(A + 1, B)


def test_single_data_multiple_connectors():

    outer_sdfg = dace.SDFG("single_data_multiple_connectors")
    outer_sdfg.add_array("A", (2, 10), dtype=dace.int32)
    outer_sdfg.add_array("B", (2, 10), dtype=dace.int32)

    inner_sdfg = dace.SDFG("inner")
    inner_sdfg.add_array("A0", (10,), dtype=dace.int32)
    inner_sdfg.add_array("A1", (10,), dtype=dace.int32)
    inner_sdfg.add_array("B0", (10,), dtype=dace.int32)
    inner_sdfg.add_array("B1", (10,), dtype=dace.int32)

    inner_state = inner_sdfg.add_state("inner_state", is_start_block=True)

    inner_state.add_mapped_tasklet(
        name="plus",
        map_ranges={"j": "0:10"},
        inputs={"__a0": dace.Memlet(data="A0", subset="j"), "__a1": dace.Memlet(data="A1", subset="j")},
        outputs={"__b0": dace.Memlet(data="B0", subset="j")},
        code="__b0 = __a0 + __a1",
        external_edges=True,
    )
    inner_state.add_mapped_tasklet(
        name="minus",
        map_ranges={"j": "0:10"},
        inputs={"__a0": dace.Memlet(data="A0", subset="j"), "__a1": dace.Memlet(data="A1", subset="j")},
        outputs={"__b1": dace.Memlet(data="B1", subset="j")},
        code="__b1 = __a0 - __a1",
        external_edges=True,
    )

    outer_state = outer_sdfg.add_state("outer_state", is_start_block=True)

    a = outer_state.add_access("A")
    b = outer_state.add_access("B")

    me, mx = outer_state.add_map("map", {"i": "0:2"})
    inner_sdfg_node = outer_state.add_nested_sdfg(inner_sdfg, {"A0", "A1"}, {"B0", "B1"})

    outer_state.add_memlet_path(a, me, inner_sdfg_node, memlet=dace.Memlet(data="A", subset="0, 0:10"), dst_conn="A0")
    outer_state.add_memlet_path(a, me, inner_sdfg_node, memlet=dace.Memlet(data="A", subset="1, 0:10"), dst_conn="A1")
    outer_state.add_memlet_path(inner_sdfg_node, mx, b, memlet=dace.Memlet(data="B", subset="0, 0:10"), src_conn="B0")
    outer_state.add_memlet_path(inner_sdfg_node, mx, b, memlet=dace.Memlet(data="B", subset="1, 0:10"), src_conn="B1")

    sdutils.consolidate_edges(outer_sdfg)

    inner_sdfg_node.integrate_into_parent()

    A = np.arange(20, dtype=np.int32).reshape((2, 10)).copy()
    ref = np.empty_like(A)
    ref_sdfg = copy.deepcopy(outer_sdfg)
    ref_sdfg.name = f"{ref_sdfg.name}_ref"
    ref_sdfg(A=A, B=ref)

    before = outer_sdfg.to_json()
    assert MapFission.can_be_applied_to(outer_sdfg, expr_index=1, map_entry=me, nested_sdfg=inner_sdfg_node)
    assert outer_sdfg.to_json() == before, "can_be_applied rewrote the nested SDFG it was asked about"
    MapFission.apply_to(outer_sdfg, expr_index=1, map_entry=me, nested_sdfg=inner_sdfg_node)
    assert_cfg_list_matches_reset(outer_sdfg)
    val = np.empty_like(A)
    outer_sdfg(A=A, B=val)

    assert np.array_equal(val, ref)


def test_dependent_symbol():

    outer_sdfg = dace.SDFG("map_fission_with_dependent_symbol")

    outer_sdfg.add_symbol("fidx", dace.int32)
    outer_sdfg.add_symbol("lidx", dace.int32)

    outer_sdfg.add_array("A", (2, 10), dtype=dace.int32)
    outer_sdfg.add_array("B", (2, 10), dtype=dace.int32)

    inner_sdfg = dace.SDFG("inner")

    inner_sdfg.add_symbol("first", dace.int32)
    inner_sdfg.add_symbol("last", dace.int32)

    inner_sdfg.add_array("A0", (10,), dtype=dace.int32)
    inner_sdfg.add_array("A1", (10,), dtype=dace.int32)
    inner_sdfg.add_array("B0", (10,), dtype=dace.int32)
    inner_sdfg.add_array("B1", (10,), dtype=dace.int32)

    inner_state = inner_sdfg.add_state("inner_state", is_start_block=True)

    inner_state.add_mapped_tasklet(
        name="plus",
        map_ranges={"j": "first:last"},
        inputs={"__a0": dace.Memlet(data="A0", subset="j"), "__a1": dace.Memlet(data="A1", subset="j")},
        outputs={"__b0": dace.Memlet(data="B0", subset="j")},
        code="__b0 = __a0 + __a1",
        external_edges=True,
    )

    inner_sdfg2 = dace.SDFG("inner2")

    inner_sdfg2.add_symbol("first", dace.int32)
    inner_sdfg2.add_symbol("last", dace.int32)

    inner_sdfg2.add_array("A0", (10,), dtype=dace.int32)
    inner_sdfg2.add_array("A1", (10,), dtype=dace.int32)
    inner_sdfg2.add_array("B1", (10,), dtype=dace.int32)

    inner_state2 = inner_sdfg2.add_state("inner_state2", is_start_block=True)

    inner_state2.add_mapped_tasklet(
        name="minus",
        map_ranges={"j": "first:last"},
        inputs={"__a0": dace.Memlet(data="A0", subset="j"), "__a1": dace.Memlet(data="A1", subset="j")},
        outputs={"__b1": dace.Memlet(data="B1", subset="j")},
        code="__b1 = __a0 - __a1",
        external_edges=True,
    )

    nsdfg = inner_state.add_nested_sdfg(inner_sdfg2, {"A0", "A1"}, {"B1"})
    a0 = inner_state.add_access("A0")
    a1 = inner_state.add_access("A1")
    b1 = inner_state.add_access("B1")

    inner_state.add_edge(a0, None, nsdfg, "A0", dace.Memlet(data="A0", subset="0:10"))
    inner_state.add_edge(a1, None, nsdfg, "A1", dace.Memlet(data="A1", subset="0:10"))
    inner_state.add_edge(nsdfg, "B1", b1, None, dace.Memlet(data="B1", subset="0:10"))

    outer_state = outer_sdfg.add_state("outer_state", is_start_block=True)

    a = outer_state.add_access("A")
    b = outer_state.add_access("B")

    me, mx = outer_state.add_map("map", {"i": "0:2"})
    inner_sdfg_node = outer_state.add_nested_sdfg(
        inner_sdfg,
        {"A0", "A1"},
        {"B0", "B1"},
        symbol_mapping={"first": "max(0, i - fidx)", "last": "min(10, i + lidx)"},
    )

    outer_state.add_memlet_path(a, me, inner_sdfg_node, memlet=dace.Memlet(data="A", subset="0, 0:10"), dst_conn="A0")
    outer_state.add_memlet_path(a, me, inner_sdfg_node, memlet=dace.Memlet(data="A", subset="1, 0:10"), dst_conn="A1")
    outer_state.add_memlet_path(inner_sdfg_node, mx, b, memlet=dace.Memlet(data="B", subset="0, 0:10"), src_conn="B0")
    outer_state.add_memlet_path(inner_sdfg_node, mx, b, memlet=dace.Memlet(data="B", subset="1, 0:10"), src_conn="B1")

    sdutils.consolidate_edges(outer_sdfg)

    inner_sdfg_node.integrate_into_parent()

    A = np.arange(20, dtype=np.int32).reshape((2, 10)).copy()
    ref = np.zeros_like(A)
    ref_sdfg = copy.deepcopy(outer_sdfg)
    ref_sdfg.name = f"{ref_sdfg.name}_ref"
    ref_sdfg(A=A, B=ref, fidx=1, lidx=5)

    MapFission.apply_to(outer_sdfg, expr_index=1, map_entry=me, nested_sdfg=inner_sdfg_node)
    outer_sdfg.apply_transformations_repeated(InlineSDFG)
    val = np.zeros_like(A)
    outer_sdfg(A=A, B=val, fidx=1, lidx=5)

    assert np.array_equal(val, ref)


@dace.program
def strided_two_ops(A: dace.float64[10], B: dace.float64[10]):
    for i in dace.map[0:9:2]:
        tmp = A[i] * 2.0
        B[i] = tmp + 1.0


def test_strided_fission_step2():
    """MapFission on a map with step=2 and a scalar border transient."""
    A = np.arange(10, dtype=np.float64)
    B_ref = np.zeros(10, dtype=np.float64)
    B_test = np.zeros(10, dtype=np.float64)

    strided_two_ops(A=A, B=B_ref)

    sdfg = strided_two_ops.to_sdfg()
    assert sdfg.apply_transformations(MapFission, validate=True, validate_all=True) > 0

    sdfg(A=A, B=B_test)
    assert np.allclose(B_test, B_ref)


@dace.program
def strided_offset_ops(A: dace.float64[30], B: dace.float64[30]):
    for i in dace.map[10:29:3]:
        tmp = A[i] + 100.0
        B[i] = tmp * 0.5


def test_strided_fission_offset_and_step():
    """MapFission on a map with offset=10 and step=3."""
    A = np.arange(30, dtype=np.float64)
    B_ref = np.zeros(30, dtype=np.float64)
    B_test = np.zeros(30, dtype=np.float64)

    strided_offset_ops(A=A, B=B_ref)

    sdfg = strided_offset_ops.to_sdfg()
    assert sdfg.apply_transformations(MapFission, validate=True, validate_all=True) > 0

    sdfg(A=A, B=B_test)
    assert np.allclose(B_test, B_ref)


_N = dace.symbol("N")
_START = dace.symbol("START")
_STEP = dace.symbol("STEP")
_STOP = dace.symbol("STOP")


@dace.program
def symbolic_strided(A: dace.float64[_N], B: dace.float64[_N]):
    for i in dace.map[_START:_STOP:_STEP]:
        B[i] = A[i] + 2.0
        A[i] = B[i] * 0.5


def test_symbolic_strided_fission():
    """MapFission on a symbolic strided map."""
    sdfg = symbolic_strided.to_sdfg()
    assert sdfg.apply_transformations(MapFission, validate=True, validate_all=True) > 0

    A_ref = np.arange(10, dtype=np.float64)
    A_test = A_ref.copy()
    B_ref = np.zeros(10, dtype=np.float64)
    B_test = np.zeros(10, dtype=np.float64)

    symbolic_strided(A=A_ref, B=B_ref, N=10, START=1, STOP=9, STEP=2)
    sdfg(A=A_test, B=B_test, N=10, START=1, STOP=9, STEP=2)

    assert np.allclose(B_test, B_ref)
    assert np.allclose(A_test, A_ref)


@dace.program
def trivial_1d(A: dace.float64[16], B: dace.float64[16]):
    for i in dace.map[0:16]:
        tmp = A[i] + 1.0
        B[i] = tmp * 2.0


def test_trivial_1d_step1():
    """MapFission on a simple 1D map with step=1."""
    A = np.arange(16, dtype=np.float64)
    B_ref = np.zeros(16, dtype=np.float64)
    B_test = np.zeros(16, dtype=np.float64)

    trivial_1d(A=A, B=B_ref)

    sdfg = trivial_1d.to_sdfg()
    assert sdfg.apply_transformations(MapFission, validate=True, validate_all=True) > 0

    sdfg(A=A, B=B_test)
    assert np.allclose(B_test, B_ref)


@dace.program
def trivial_3d(A: dace.float64[4, 5, 6], B: dace.float64[4, 5, 6]):
    for i, j, k in dace.map[0:4, 0:5, 0:6]:
        tmp = A[i, j, k] + 1.0
        B[i, j, k] = tmp + 2.0


def test_trivial_3d_step1():
    """MapFission on a 3D map with step=1."""
    A = np.arange(4 * 5 * 6, dtype=np.float64).reshape(4, 5, 6).copy()
    B_ref = np.zeros((4, 5, 6), dtype=np.float64)
    B_test = np.zeros((4, 5, 6), dtype=np.float64)

    trivial_3d(A=A, B=B_ref)

    sdfg = trivial_3d.to_sdfg()
    assert sdfg.apply_transformations(MapFission, validate=True, validate_all=True) > 0

    sdfg(A=A, B=B_test)
    assert np.allclose(B_test, B_ref)


@dace.program
def map_with_data_cond(A: dace.float64[10]):
    for i in dace.map[0:10]:
        if A[i] > 0.0:
            A[i] = A[i] + 1.9


def test_map_with_if_nested_sdfg():
    """MapFission must refuse maps whose body's interstate assignments depend on the map iterator."""
    # The number of applications depends on whether auto-opt is enabled.
    # We only check numerical correctness.
    sdfg = map_with_data_cond.to_sdfg()

    A_ref = np.array([-1.0, 2.0, -3.0, 4.0, 5.0, -6.0, 7.0, -8.0, 9.0, 10.0], dtype=np.float64)
    A_test = A_ref.copy()
    map_with_data_cond(A=A_ref)
    sdfg(A=A_test)
    assert np.allclose(A_test, A_ref)


N, M, P, K = (dace.symbol(s) for s in ("N", "M", "P", "K"))


@dace.program
def _nested_parent(x: dace.float64[N, M], y: dace.float64[N, M]):
    for j in dace.map[0:M]:
        for jj in dace.map[0:P]:
            for i in dace.map[0:N]:
                x[i, j] = 1.0
            for i in dace.map[0:N]:
                y[i, j] = 2.0


@dace.program
def _toplevel_two_components(x: dace.float64[N, M], y: dace.float64[N, M]):
    for j in dace.map[0:M]:
        for i in dace.map[0:N]:
            x[i, j] = 1.0
        for i in dace.map[0:N]:
            y[i, j] = 2.0


@dace.program
def _only_conditional(x: dace.float64[N]):
    for i in dace.map[0:N]:
        if i % 2 == 0:
            x[i] = 1.0
        else:
            x[i] = -1.0


@dace.program
def _control_flow_in_scope(x: dace.float64[N, M], y: dace.float64[N, M]):
    for j in dace.map[0:M]:
        for i in dace.map[0:N]:
            if j % 2 == 0:
                x[i, j] = 1.0
            else:
                x[i, j] = -1.0
        for i in dace.map[0:N]:
            y[i, j] = 2.0


@dace.program
def _five_set_five_cpy(
    s0: dace.float64[K],
    s1: dace.float64[K],
    s2: dace.float64[K],
    s3: dace.float64[K],
    s4: dace.float64[K],
    a0: dace.float64[K],
    a1: dace.float64[K],
    a2: dace.float64[K],
    a3: dace.float64[K],
    a4: dace.float64[K],
    c0: dace.float64[K],
    c1: dace.float64[K],
    c2: dace.float64[K],
    c3: dace.float64[K],
    c4: dace.float64[K],
):
    for i in dace.map[0:K]:
        s0[i] = 0.0
        s1[i] = 1.0
        s2[i] = 2.0
        s3[i] = 3.0
        s4[i] = 4.0
        c0[i] = a0[i]
        c1[i] = a1[i]
        c2[i] = a2[i]
        c3[i] = a3[i]
        c4[i] = a4[i]


@dace.program
def _three_set_two_cpy(
    s0: dace.float64[K],
    s1: dace.float64[K],
    s2: dace.float64[K],
    a0: dace.float64[K],
    a1: dace.float64[K],
    c0: dace.float64[K],
    c1: dace.float64[K],
):
    for i in dace.map[0:K]:
        s0[i] = 0.0
        s1[i] = 1.0
        s2[i] = 2.0
        c0[i] = a0[i]
        c1[i] = a1[i]


def _find_map_entry(sdfg, param, nested):
    """Find a single-parameter map entry by nesting.

    :param sdfg: The SDFG to search.
    :param param: The map's sole iteration parameter name.
    :param nested: Whether the map must be inside another scope.
    :returns: A ``(state, map_entry)`` pair, or ``(None, None)``.
    """
    for st in sdfg.states():
        for n in st.nodes():
            if isinstance(n, nodes.MapEntry) and n.map.params == [param]:
                if (st.entry_node(n) is not None) == nested:
                    return st, n
    return None, None


def _fission_maps(sdfg):
    """Return the top-level ``(state, map_entry)`` pairs.

    :param sdfg: The SDFG to scan.
    :returns: One pair per outermost map entry.
    """
    return [
        (st, n)
        for st in sdfg.states()
        for n in st.nodes()
        if isinstance(n, nodes.MapEntry) and st.entry_node(n) is None
    ]


def _assert_no_spurious_connectors(sdfg, n_set, n_cpy):
    """Assert each fissioned map carries exactly its component's connectors.

    :param sdfg: The fissioned SDFG.
    :param n_set: Expected count of memset (zero-input) maps.
    :param n_cpy: Expected count of memcpy (one-input) maps.
    :raises AssertionError: On a wrong map count or an unused connector.
    """
    maps = _fission_maps(sdfg)
    assert len(maps) == n_set + n_cpy, f"expected {n_set + n_cpy} maps, got {len(maps)}"
    n_in0 = n_in1 = 0
    for st, me in maps:
        mx = st.exit_node(me)
        in_c = {c for c in me.in_connectors if c.startswith("IN_")}
        out_c = {c for c in me.out_connectors if c.startswith("OUT_")}
        assert {e.dst_conn for e in st.in_edges(me) if e.dst_conn} == in_c
        assert {e.src_conn for e in st.out_edges(me) if e.src_conn} == out_c
        assert all(st.out_edges(mx)), "map exit has a dangling output"
        deg = len(in_c)
        assert deg in (0, 1), f"unexpected input arity {deg}"
        n_in0 += deg == 0
        n_in1 += deg == 1
    assert n_in0 == n_set and n_in1 == n_cpy


def test_mapfission_handles_nested_parent_correctly():
    """Fission a map nested inside another map (regression: Leftover nodes)."""
    n, m, p = 4, 3, 2
    sdfg = _nested_parent.to_sdfg(simplify=True)
    _, jj = _find_map_entry(sdfg, "jj", nested=True)
    assert jj is not None
    assert MapFission.can_be_applied_to(sdfg, map_entry=jj) is True

    x0, y0 = np.zeros((n, m)), np.zeros((n, m))
    copy.deepcopy(sdfg)(x=x0, y=y0, N=n, M=m, P=p)

    assert sdfg.apply_transformations_repeated(MapFission) >= 1
    sdfg.validate()

    x1, y1 = np.zeros((n, m)), np.zeros((n, m))
    sdfg(x=x1, y=y1, N=n, M=m, P=p)
    assert np.allclose(x1, x0) and np.allclose(y1, y0)
    assert np.allclose(x1, 1.0) and np.allclose(y1, 2.0)


def test_mapfission_still_applies_to_toplevel_map():
    """Top-level two-component fission is unaffected by the nested fix."""
    n, m = 6, 5
    sdfg = _toplevel_two_components.to_sdfg(simplify=True)
    _, j = _find_map_entry(sdfg, "j", nested=False)
    assert j is not None and MapFission.can_be_applied_to(sdfg, map_entry=j) is True

    assert sdfg.apply_transformations_repeated(MapFission) >= 1
    sdfg.validate()

    x, y = np.zeros((n, m)), np.zeros((n, m))
    sdfg(x=x, y=y, N=n, M=m)
    assert np.allclose(x, 1.0) and np.allclose(y, 2.0)


@pytest.mark.parametrize("prog,n_set,n_cpy", [(_five_set_five_cpy, 5, 5), (_three_set_two_cpy, 3, 2)])
def test_memset_memcpy_fission_clean_connectors(prog, n_set, n_cpy):
    """Many memset/memcpy components fission into maps with no spurious connectors."""
    k = 8
    sdfg = prog.to_sdfg(simplify=True)
    names = list(sdfg.arg_names)
    args = {nm: (np.zeros(k) if nm.startswith(("s", "c")) else np.random.rand(k)) for nm in names}
    ref = {nm: v.copy() for nm, v in args.items()}
    copy.deepcopy(sdfg)(**ref, K=k)

    assert sdfg.apply_transformations_repeated(MapFission) >= 1
    sdfg.validate()
    _assert_no_spurious_connectors(sdfg, n_set, n_cpy)

    out = {nm: v.copy() for nm, v in args.items()}
    sdfg(**out, K=k)
    for nm in names:
        assert np.allclose(out[nm], ref[nm]), f"mismatch on {nm}"


def test_mapfission_does_not_apply_to_conditional_map():
    """A map whose sole body is a conditional: MapFission must not apply."""
    n = 6
    sdfg = _only_conditional.to_sdfg(simplify=True)
    assert sdfg.apply_transformations_repeated(MapFission) == 0
    sdfg.validate()

    x = np.zeros(n)
    sdfg(x=x, N=n)
    assert np.allclose(x, np.where(np.arange(n) % 2 == 0, 1.0, -1.0))


def test_mapfission_refuses_conditional_component_stays_valid():
    """A conditional component is refused; the rest stays valid (regression: Leftover nodes)."""
    n, m = 5, 4
    sdfg = _control_flow_in_scope.to_sdfg(simplify=True)

    x0, y0 = np.zeros((n, m)), np.zeros((n, m))
    copy.deepcopy(sdfg)(x=x0, y=y0, N=n, M=m)

    for st in sdfg.states():
        for me in st.nodes():
            if not isinstance(me, nodes.MapEntry):
                continue
            has_cond = any(
                isinstance(e.dst, nodes.NestedSDFG)
                and any(
                    type(b).__name__ == "ConditionalBlock" for b in e.dst.sdfg.all_control_flow_regions(recursive=True)
                )
                for e in st.out_edges(me)
            )
            if has_cond:
                assert MapFission.can_be_applied_to(sdfg, map_entry=me) is False

    sdfg.apply_transformations_repeated(MapFission)
    sdfg.validate()

    x1, y1 = np.zeros((n, m)), np.zeros((n, m))
    sdfg(x=x1, y=y1, N=n, M=m)
    assert np.allclose(x1, x0) and np.allclose(y1, y0)


def _fission_leaf(name, inp, in_shape, out, out_shape, code):
    """One-tasklet SDFG copying ``inp`` to ``out``; a shape of ``[1]`` marks the scalar side."""
    sdfg = dace.SDFG(name)
    sdfg.add_array(inp, in_shape, dace.float64)
    sdfg.add_array(out, out_shape, dace.float64)
    sdfg.add_symbol("i", dace.int64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("t", {"x"}, {"y"}, code)
    index = lambda shape: "0" if list(shape) == [1] else "i"
    state.add_edge(state.add_read(inp), None, tasklet, "x", dace.Memlet(f"{inp}[{index(in_shape)}]"))
    state.add_edge(tasklet, "y", state.add_write(out), None, dace.Memlet(f"{out}[{index(out_shape)}]"))
    return sdfg


def _fission_nested_components():
    """A map over a nested SDFG whose two states are joined by a transient scalar.

    Both states hold a nested SDFG of their own, connected to that scalar. Fission promotes the
    scalar to an array with the map's dimension, which under the nested SDFG contract (see
    ``dace.sdfg.dealias.integrate_nested_sdfg``) is a different container than the connectors below
    describe: each has to become a view of the element its memlet selects.
    """
    N = dace.symbol("N")
    body = dace.SDFG("body")
    body.add_array("a", [N], dace.float64)
    body.add_array("b", [N], dace.float64)
    body.add_scalar("t", dace.float64, transient=True)
    body.add_symbol("i", dace.int64)

    write = body.add_state("write_t")
    writer = write.add_nested_sdfg(_fission_leaf("writer", "a", [N], "t", [1], "y = x * 2.0"), {"a"}, {"t"}, {"i": "i"})
    write.add_edge(write.add_read("a"), None, writer, "a", dace.Memlet("a[i]"))
    write.add_edge(writer, "t", write.add_write("t"), None, dace.Memlet("t[0]"))

    read = body.add_state("read_t")
    body.add_edge(write, read, dace.InterstateEdge())
    reader = read.add_nested_sdfg(_fission_leaf("reader", "t", [1], "b", [N], "y = x + 1.0"), {"t"}, {"b"}, {"i": "i"})
    read.add_edge(read.add_read("t"), None, reader, "t", dace.Memlet("t[0]"))
    read.add_edge(reader, "b", read.add_write("b"), None, dace.Memlet("b[i]"))

    sdfg = dace.SDFG("fission_nested_components")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", dict(i="0:N"))
    node = state.add_nested_sdfg(body, {"a"}, {"b"}, {"i": "i", "N": "N"})
    state.add_memlet_path(state.add_read("A"), entry, node, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(node, exit_, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[i]"))
    return sdfg


def test_fission_promoted_transient_of_nested_sdfg():
    A = np.array([1.0, 3.0, 7.0, 50.0])
    expected = A * 2.0 + 1.0

    sdfg = _fission_nested_components()
    assert sdfg.apply_transformations(MapFission) == 1

    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.NestedSDFG):
            for edge in state.all_edges(node):
                conn = edge.dst_conn if edge.dst is node else edge.src_conn
                if conn and conn in node.sdfg.arrays:
                    assert node.sdfg.arrays[conn].is_equivalent(state.sdfg.arrays[edge.data.data])
    sdfg.validate()

    B = np.zeros(4)
    sdfg(A=A, B=B, N=4)
    assert np.allclose(B, expected)


def test_mapfission_keeps_connector_offset():
    """
    Fissions a map around a nested SDFG whose connectors keep an offset of their own (e.g., one-based indices). The
    memlets inside keep addressing the container through that offset.
    """
    inner = dace.SDFG("inner")
    inner.add_symbol("i", dace.int64)
    inner.add_array("A", [4], dace.float64, offset=[-1])
    inner.add_array("B", [4], dace.float64, offset=[-1])
    first = inner.add_state()
    first.add_nedge(first.add_read("A"), first.add_write("B"), dace.Memlet("A[i + 1]"))
    second = inner.add_state_after(first)
    second.add_nedge(second.add_read("A"), second.add_write("B"), dace.Memlet("A[i + 1]"))

    sdfg = dace.SDFG("mapfission_connector_offset")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    state = sdfg.add_state()
    me, mx = state.add_map("m", {"i": "0:4"})
    node = state.add_nested_sdfg(inner, {"A"}, {"B"}, {"i": "i"})
    state.add_memlet_path(state.add_read("A"), me, node, dst_conn="A", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(node, mx, state.add_write("B"), src_conn="B", memlet=dace.Memlet("B[i]"))
    dealias.integrate_nested_sdfg(inner)
    sdfg.validate()

    assert sdfg.apply_transformations(MapFission) == 1
    sdfg.validate()

    A = np.arange(4.0) + 1
    B = np.zeros(4)
    sdfg(A=A, B=B)
    assert np.allclose(B, A)


def test_fission_keeps_copy_into_a_wider_array_valid():
    """
    Fissions a map around a nested SDFG that computes a row into a transient and copies it into the row of a wider
    array. The copy names the row of ``dqdt`` in ``subset`` and the transient in ``other_subset``; both sides must
    survive the fission (``dqdt[0:6, 0:N]`` <- ``tmp[0:6, 0:N]``).
    """
    N = dace.symbol("N")
    inner = dace.SDFG("inner")
    inner.add_symbol("i", dace.int64)
    inner.add_array("dqdt", [6, N], dace.float64)
    inner.add_array("sx", [6, N], dace.float64)
    inner.add_array("tmp", [N], dace.float64, transient=True)
    istate = inner.add_state()
    tmp = istate.add_access("tmp")
    istate.add_mapped_tasklet(
        "add",
        {"j": "0:N"},
        {"a": dace.Memlet("dqdt[i, j]"), "b": dace.Memlet("sx[i, j]")},
        "c = a + b",
        {"c": dace.Memlet("tmp[j]")},
        input_nodes={"dqdt": istate.add_read("dqdt"), "sx": istate.add_read("sx")},
        output_nodes={"tmp": tmp},
        external_edges=True,
    )
    istate.add_nedge(tmp, istate.add_write("dqdt"), dace.Memlet(data="dqdt", subset="i, 0:N", other_subset="0:N"))

    sdfg = dace.SDFG("mapfission_copy_into_wider_array")
    sdfg.add_array("dqdt", [6, N], dace.float64)
    sdfg.add_array("sx", [6, N], dace.float64)
    state = sdfg.add_state()
    me, mx = state.add_map("m", {"i": "0:6"})
    node = state.add_nested_sdfg(inner, ["dqdt", "sx"], ["dqdt"], {"i": "i", "N": "N"})
    state.add_memlet_path(state.add_read("dqdt"), me, node, dst_conn="dqdt", memlet=dace.Memlet("dqdt[0:6, 0:N]"))
    state.add_memlet_path(state.add_read("sx"), me, node, dst_conn="sx", memlet=dace.Memlet("sx[0:6, 0:N]"))
    state.add_memlet_path(node, mx, state.add_write("dqdt"), src_conn="dqdt", memlet=dace.Memlet("dqdt[0:6, 0:N]"))
    sdfg.validate()

    assert sdfg.apply_transformations(MapFission) == 1
    sdfg.validate()

    dqdt = np.random.rand(6, 7)
    sx = np.random.rand(6, 7)
    expected = dqdt + sx
    sdfg(dqdt=dqdt, sx=sx, N=7)
    assert np.allclose(dqdt, expected)


def fission_copy_between_widened_transients_sdfg(name: str, other_subset: str | None) -> dace.SDFG:
    """A map over a nested SDFG whose three states are joined by two transients, ``t1`` and ``t2``.

    The middle state holds a nested SDFG that copies ``t1`` into ``t2``: one memlet names ``t1`` in ``subset`` and
    ``t2`` in ``other_subset``, or in no subset for the whole of ``t2``. Fission widens both transients, so both sides
    of that copy need the map index.
    """
    N = dace.symbol("N")
    copier = dace.SDFG("copier")
    copier.add_array("t1", [2], dace.float64)
    copier.add_array("t2", [2], dace.float64)
    cstate = copier.add_state()
    cstate.add_nedge(
        cstate.add_read("t1"), cstate.add_write("t2"), dace.Memlet(data="t1", subset="0:2", other_subset=other_subset)
    )

    body = dace.SDFG("body")
    body.add_array("a", [N], dace.float64)
    body.add_array("b", [N], dace.float64)
    body.add_array("t1", [2], dace.float64, transient=True)
    body.add_array("t2", [2], dace.float64, transient=True)
    body.add_symbol("i", dace.int64)

    fill = body.add_state("fill_t1")
    tasklet = fill.add_tasklet("fill", {"x"}, {"lo", "hi"}, "lo = x * 2.0\nhi = x * 3.0")
    t1 = fill.add_write("t1")
    fill.add_edge(fill.add_read("a"), None, tasklet, "x", dace.Memlet("a[i]"))
    fill.add_edge(tasklet, "lo", t1, None, dace.Memlet("t1[0]"))
    fill.add_edge(tasklet, "hi", t1, None, dace.Memlet("t1[1]"))

    copy = body.add_state_after(fill, "copy_t1_t2")
    node = copy.add_nested_sdfg(copier, {"t1"}, {"t2"})
    copy.add_edge(copy.add_read("t1"), None, node, "t1", dace.Memlet("t1[0:2]"))
    copy.add_edge(node, "t2", copy.add_write("t2"), None, dace.Memlet("t2[0:2]"))

    use = body.add_state_after(copy, "use_t2")
    tasklet = use.add_tasklet("sum", {"lo", "hi"}, {"y"}, "y = lo + hi")
    t2 = use.add_read("t2")
    use.add_edge(t2, None, tasklet, "lo", dace.Memlet("t2[0]"))
    use.add_edge(t2, None, tasklet, "hi", dace.Memlet("t2[1]"))
    use.add_edge(tasklet, "y", use.add_write("b"), None, dace.Memlet("b[i]"))

    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", dict(i="0:N"))
    node = state.add_nested_sdfg(body, {"a"}, {"b"}, {"i": "i", "N": "N"})
    state.add_memlet_path(state.add_read("A"), entry, node, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(node, exit_, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[i]"))
    return sdfg


@pytest.mark.parametrize("name, other_subset", [("copy_names_both_sides", "0:2"), ("copy_names_one_side", None)])
def test_fission_widens_both_sides_of_a_copy_between_widened_transients(name: str, other_subset: str | None) -> None:
    """NestForge#55: fission used to widen only the ``subset`` side of a copy whose other end is a widened container
    as well, leaving memlets of unequal dimension, or a copy of every iteration's slot."""
    sdfg = fission_copy_between_widened_transients_sdfg(name, other_subset)
    sdfg.validate()
    assert sdfg.apply_transformations(MapFission) == 1
    sdfg.validate()

    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.NestedSDFG) and node.sdfg.name == "copier":
            (edge,) = [e for state in node.sdfg.states() for e in state.edges()]
            assert edge.data.subset.dims() == edge.data.other_subset.dims() == 2

    A = np.array([1.0, 3.0, 7.0, 50.0])
    B = np.zeros(4)
    sdfg(A=A, B=B, N=4)
    assert np.allclose(B, A * 5.0)


_NC = dace.symbol("NC")


@dace.program
def column_copy(a: dace.float64[_NC, _NC + 2], b: dace.float64[_NC, _NC + 2], c: dace.float64[_NC, _NC + 2]):
    for j in dace.map[0 : _NC + 2]:
        t = a[:, j] * 2.0
        u = t + 1.0
        b[:, j] = t
        c[:, j] = u


@dace.program
def row_copy(a: dace.float64[_NC + 2, _NC], b: dace.float64[_NC + 2, _NC], c: dace.float64[_NC + 2, _NC]):
    for j in dace.map[0 : _NC + 2]:
        t = a[j, :] * 2.0
        u = t + 1.0
        b[j, :] = t
        c[j, :] = u


@dace.program
def row_copy_through_inner_maps(
    a: dace.float64[_NC + 2, _NC], b: dace.float64[_NC + 2, _NC], c: dace.float64[_NC + 2, _NC]
):
    for j in dace.map[0 : _NC + 2]:
        t = np.empty([_NC], dace.float64)
        for i in dace.map[0:_NC]:
            t[i] = a[j, i] * 2.0
        for i in dace.map[0:_NC]:
            c[j, i] = t[i] + 1.0
        b[j, :] = t


@dace.program
def column_copy_through_inner_maps(
    a: dace.float64[_NC, _NC + 2], b: dace.float64[_NC, _NC + 2], c: dace.float64[_NC, _NC + 2]
):
    for j in dace.map[0 : _NC + 2]:
        t = np.empty([_NC], dace.float64)
        for i in dace.map[0:_NC]:
            t[i] = a[i, j] * 2.0
        for i in dace.map[0:_NC]:
            c[i, j] = t[i] + 1.0
        b[:, j] = t


def _fission_matches_reference(program, shape, simplify=True):
    """Applies MapFission once and compares ``b`` and ``c`` against the unfissioned SDFG; returns the SDFG."""
    sdfg = program.to_sdfg(simplify=simplify)
    sdfg.name = f"{sdfg.name}_{int(simplify)}"
    reference = copy.deepcopy(sdfg)
    reference.name = f"{sdfg.name}_reference"

    assert sdfg.apply_transformations(MapFission) == 1
    sdfg.validate()

    rng = np.random.default_rng(0)
    a = rng.random(shape)
    want = {name: np.zeros(shape) for name in "bc"}
    got = copy.deepcopy(want)
    reference(a=a, **want, NC=3)
    sdfg(a=a, **got, NC=3)
    for name in "bc":
        assert np.array_equal(got[name], want[name]), name
    return sdfg


def test_a_copy_taking_the_map_dimension_after_another_becomes_a_copy_map():
    """Fission widens ``t`` to ``t[j, :]`` but ``b[:, j]`` takes ``j`` second: one lifted copy would pair the two
    dimensions out of order, so the copy is replicated per iteration as an elementwise map."""
    sdfg = _fission_matches_reference(column_copy, (3, 5))
    copies = [
        e
        for s in sdfg.states()
        for e in s.edges()
        if isinstance(e.src, dace.nodes.AccessNode) and isinstance(e.dst, dace.nodes.AccessNode)
    ]
    assert not copies


def test_a_lifted_copy_of_a_transient_with_another_consumer_is_kept():
    """``t`` also feeds ``u``, so it is no sink of the map body: its copy into ``b`` was dropped, leaving ``b``
    isolated. The copy pairs dimensions in order and stays one copy outside the maps."""
    sdfg = _fission_matches_reference(row_copy, (5, 3))
    copies = [
        (e.src.data, e.dst.data)
        for s in sdfg.states()
        for e in s.edges()
        if isinstance(e.src, dace.nodes.AccessNode) and isinstance(e.dst, dace.nodes.AccessNode)
    ]
    assert copies == [("t", "b")]


@pytest.mark.parametrize("program, shape", [(row_copy, (5, 3)), (column_copy, (3, 5))])
def test_fission_of_a_nested_sdfg_folds_a_slice_view_that_moves_with_the_map(program, shape):
    """The map body is a nested SDFG reading ``a`` through the view ``a[j, :]`` (``a[:, j]``). Fission widened the
    view's memlet to all of ``a`` but not the view, so every iteration read the first row (column)."""
    _fission_matches_reference(program, shape, simplify=False)


@pytest.mark.parametrize(
    "program, shape", [(row_copy_through_inner_maps, (5, 3)), (column_copy_through_inner_maps, (3, 5))]
)
def test_fission_widens_an_inner_connector_sharing_the_coordinates_of_a_widened_transient(program, shape):
    """The inner maps' nested SDFGs index ``t`` directly (same descriptor as outside). Fission made each a view of the
    one element ``t[j, i]`` and the inner ``t[i]`` then indexed past it; the connector is widened like ``t``."""
    _fission_matches_reference(program, shape, simplify=False)


def test_an_ordering_edge_out_of_the_map_is_kept_on_the_fissioned_maps():
    """A later writer is ordered after the map by an empty memlet off its exit. MapFission read that memlet's
    descriptor (``KeyError: None``); the order must survive the split."""
    A, expected = config()
    B = np.random.rand(2)
    sdfg = mapfission_sdfg()
    sdfg.add_array("D", [1], dace.float64)
    state = sdfg.nodes()[0]
    topmap = next(node for node in state.nodes() if isinstance(node, nodes.MapEntry) and node.label == "outer")
    body = nest_state_subgraph(sdfg, state, state.scope_subgraph(topmap, include_entry=False, include_exit=False))
    later = state.add_tasklet("later", {}, {"out"}, "out = 7.0")
    state.add_edge(later, "out", state.add_write("D"), None, dace.Memlet("D[0]"))
    state.add_nedge(state.exit_node(topmap), later, dace.Memlet())

    assert sdfg.apply_transformations(MapFission) > 0

    assert later in state.successors(body), "the later writer must stay ordered after the split maps"
    D = np.zeros(1)
    sdfg(A=A, B=B, D=D)
    assert np.allclose(B, expected) and D[0] == 7.0


def test_an_ordering_edge_into_the_map_orders_every_fissioned_map():
    """An earlier writer ordered before the map by an empty memlet into its entry stays ordered before every map
    fission makes (qe_regterg on GPU: the dropped edge let a zero fill race the copy into the same buffer)."""
    A, expected = config()
    B = np.random.rand(2)
    sdfg = mapfission_sdfg()
    sdfg.add_array("D", [1], dace.float64)
    state = sdfg.nodes()[0]
    topmap = next(node for node in state.nodes() if isinstance(node, nodes.MapEntry) and node.label == "outer")
    earlier = state.add_tasklet("earlier", {}, {"out"}, "out = 7.0")
    written = state.add_write("D")
    state.add_edge(earlier, "out", written, None, dace.Memlet("D[0]"))
    state.add_nedge(written, topmap, dace.Memlet())

    assert sdfg.apply_transformations(MapFission) > 0

    parts = [n for n in state.nodes() if isinstance(n, nodes.MapEntry) and state.entry_node(n) is None]
    assert len(parts) > 1
    assert all(written in state.predecessors(entry) for entry in parts), "every part must follow the earlier writer"
    D = np.zeros(1)
    sdfg(A=A, B=B, D=D)
    assert np.allclose(B, expected) and D[0] == 7.0


_NA = dace.symbol("NA")


@dace.program
def accumulate_then_overwrite_input(a: dace.float64[_NA], b: dace.float64[_NA], c: dace.float64[_NA]):
    for i in dace.map[0:_NA]:
        t = a[i] * 2.0
        for k in range(3):
            t = t + a[i]
        b[i] = b[i] + t
    for i in dace.map[0:_NA]:
        c[i] = a[i] + 1.0
    for i in dace.map[0:_NA]:
        a[i] = c[i] * 2.0


def test_an_ordering_edge_out_of_a_nested_sdfg_map_is_kept():
    """The last map overwrites ``a`` the first reads, ordered by an empty memlet off the first map's exit. MapFission
    read that memlet's descriptor (``KeyError: None``); the order must survive the split."""
    sdfg = accumulate_then_overwrite_input.to_sdfg(simplify=True)
    reference = copy.deepcopy(sdfg)
    reference.name = "accumulate_then_overwrite_input_reference"
    (state,) = sdfg.states()
    (entry,) = [
        n
        for n in state.nodes()
        if isinstance(n, nodes.MapEntry) and isinstance(next(iter(state.out_edges(n))).dst, nodes.NestedSDFG)
    ]
    body = next(iter(state.out_edges(entry))).dst
    assert any(e.data.is_empty() for e in state.out_edges(state.exit_node(entry)))

    MapFission.apply_to(sdfg, expr_index=1, map_entry=entry, nested_sdfg=body)

    assert any(e.data.is_empty() for e in state.out_edges(body)), "the write of a must stay after the split maps"
    rng = np.random.default_rng(0)
    want = {name: rng.random(9) for name in "abc"}
    got = copy.deepcopy(want)
    reference(**want, NA=9)
    sdfg(**got, NA=9)
    for name in "abc":
        assert np.allclose(got[name], want[name], rtol=1e-14, atol=0), name


@dace.program
def scale_and_sum(A: dace.float64[16], B: dace.float64[16], S: dace.float64[1]):
    for i in dace.map[0:16]:
        B[i] = 2 * A[i]
        S[0] += A[i] + 1


def nested_body_reducing_through_an_access_node(program) -> dace.SDFG:
    """``map { nested SDFG } -> access node -wcr-> map exit``: the body nested, the reduction left outside it."""
    sdfg = program.to_sdfg(simplify=True)
    NormalizeWCR().apply_pass(sdfg, {})
    state = sdfg.start_block
    entry = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry))
    leaves = {e.src for e in state.in_edges(state.exit_node(entry)) if e.data.wcr}
    body = [n for n in state.scope_children()[entry] if n is not state.exit_node(entry) and n not in leaves]
    nest_state_subgraph(sdfg, state, SubgraphView(state, body))
    return sdfg


def test_fission_of_a_nested_body_keeps_the_reduction_it_leaves_through_an_access_node():
    sdfg = nested_body_reducing_through_an_access_node(scale_and_sum)
    A = np.arange(16.0)
    B, S = np.zeros(16), np.zeros(1)

    assert sdfg.apply_transformations(MapFission) == 1

    sdfg(A=A, B=B, S=S)
    (nest,) = [n for n in sdfg.start_block.nodes() if isinstance(n, nodes.NestedSDFG)]
    inner = [n for s in nest.sdfg.states() for n in s.nodes() if isinstance(n, nodes.MapEntry)]
    assert not any(isinstance(n, nodes.MapEntry) for n in sdfg.start_block.nodes())
    assert len(inner) > 1
    assert np.allclose(B, 2 * A)
    assert S[0] == (A + 1).sum()


def body_tasklet(state: dace.SDFGState, out: str, code: str, ins: list[str]) -> None:
    """``out[0] = code(ins)`` in ``state``; ``a`` is read at ``i``, the others at ``0``."""
    tasklet = state.add_tasklet(f"{out}_{state.label}", {f"in_{x}": None for x in ins}, {"o": None}, code)
    for x in ins:
        state.add_edge(state.add_read(x), None, tasklet, f"in_{x}", dace.Memlet(f"{x}[i]" if x == "a" else f"{x}[0]"))
    state.add_edge(tasklet, "o", state.add_write(out), None, dace.Memlet(f"{out}[0]"))


def reduction_through_a_transient(name: str, second_reads: str, exit_memlet: dace.Memlet | None = None):
    """``for i in map: nested { first: u = 2 * a[i]; second: t = second_reads + 1 } -> tmp -wcr-> S[0]``."""
    nested = dace.SDFG(f"{name}_body")
    nested.add_symbol("i", dace.int64)
    nested.add_array("a", [16], dace.float64)
    nested.add_array("t", [1], dace.float64)
    nested.add_transient("u", [1], dace.float64)
    first = nested.add_state("first")
    body_tasklet(first, "u" if second_reads == "u" else "t", "o = 2 * in_a", ["a"])
    body_tasklet(nested.add_state_after(first, "second"), "t", f"o = in_{second_reads} + 1", [second_reads])

    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [16], dace.float64)
    sdfg.add_array("S", [1], dace.float64)
    sdfg.add_transient("tmp", [1], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:16"})
    body = state.add_nested_sdfg(nested, {"a": None}, {"t": None}, symbol_mapping={"i": "i"})
    state.add_memlet_path(state.add_read("A"), entry, body, dst_conn="a", memlet=dace.Memlet("A[0:16]"))
    tmp = state.add_access("tmp")
    state.add_edge(body, "t", tmp, None, dace.Memlet("tmp[0]"))
    exit_.add_in_connector("IN_S")
    exit_.add_out_connector("OUT_S")
    state.add_edge(tmp, None, exit_, "IN_S", exit_memlet or dace.Memlet("S[0]", wcr="lambda x, y: x + y"))
    state.add_edge(exit_, "OUT_S", state.add_write("S"), None, dace.Memlet("S[0]", wcr="lambda x, y: x + y"))
    sdfg.validate()
    return sdfg, entry, body


def test_fission_folds_a_reduction_whose_memlet_names_the_folded_transient():
    """``tmp[0] -> [0]`` into the exit names the transient the fold drops; the folded edge names ``S`` instead."""
    memlet = dace.Memlet(data="tmp", subset="0", other_subset="0", wcr="lambda x, y: x + y")
    sdfg, entry, body = reduction_through_a_transient("fission_fold_source_memlet", "u", memlet)

    MapFission.apply_to(sdfg, expr_index=1, map_entry=entry, nested_sdfg=body)

    sdfg.validate()
    assert "tmp" not in sdfg.arrays
    S = np.zeros(1)
    sdfg(A=np.arange(16.0), S=S)
    assert S[0] == (2 * np.arange(16.0) + 1).sum()


def test_fission_declines_a_nested_body_with_a_dead_transient_output():
    """A transient the body writes and nothing reads is not a reduction to fold: folding dropped its only edge."""
    sdfg, entry, body = reduction_through_a_transient("fission_dead_transient_output", "u")
    body.sdfg.add_array("d", [1], dace.float64)
    body.add_out_connector("d")
    body_tasklet(body.sdfg.start_block, "d", "o = in_a", ["a"])
    sdfg.add_transient("dead", [1], dace.float64)
    state = sdfg.start_block
    state.add_edge(body, "d", state.add_access("dead"), None, dace.Memlet("dead[0]"))
    sdfg.validate()

    assert not MapFission.can_be_applied_to(sdfg, expr_index=1, map_entry=entry, nested_sdfg=body)


def test_fission_declines_a_reduction_the_body_writes_twice():
    """``t`` is written in both states and read by the second: every fissioned map would reduce into ``S``."""
    sdfg, entry, body = reduction_through_a_transient("fission_reduction_written_twice", "t")

    assert not MapFission.can_be_applied_to(sdfg, expr_index=1, map_entry=entry, nested_sdfg=body)


LEVELS = 5
COLUMNS = 11


@dace.program
def level_pass_with_carry(
    x: dace.float64[LEVELS, COLUMNS],
    p1: dace.float64[LEVELS, COLUMNS],
    p2: dace.float64[LEVELS, COLUMNS],
    y: dace.float64[LEVELS, COLUMNS],
    carry: dace.float64[COLUMNS],
):
    for j in dace.map[0:COLUMNS]:
        t = dace.define_local([LEVELS], dace.float64)
        for k in dace.map[0:LEVELS]:
            t[k] = x[k, j] * 2.0
        for k in dace.map[0:LEVELS]:
            y[k, j] = t[k] + p1[k, j] * p2[k, j]
        carry[j] = t[LEVELS - 1]


def test_a_copy_between_two_widened_transients_spans_the_iterations():
    """The body copies one element of the widened ``t`` into the widened ``carry`` slice beside an inner map. The copy
    leaves the new maps, so it must span all iterations: it kept the removed map's parameter ``j`` instead, an
    undeclared symbol (a compile error, or the wrong element when a symbol of that name is in scope)."""
    sdfg = level_pass_with_carry.to_sdfg(simplify=True)
    reference = copy.deepcopy(sdfg)
    reference.name = f"{sdfg.name}_reference"

    assert sdfg.apply_transformations(MapFission) == 1
    sdfg.validate()
    for state in sdfg.states():
        for edge in state.edges():
            if isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode):
                assert "j" not in {str(sym) for sym in edge.data.free_symbols}, edge.data

    rng = np.random.default_rng(0)
    inputs = {name: rng.random((LEVELS, COLUMNS)) for name in ("x", "p1", "p2")}
    want = {"y": np.zeros((LEVELS, COLUMNS)), "carry": np.zeros(COLUMNS)}
    got = copy.deepcopy(want)
    reference(**inputs, **want)
    sdfg(**inputs, **got)
    for name in want:
        assert np.allclose(got[name], want[name]), name


def column_body_with_copy_between_connectors() -> dace.SDFG:
    """Map over ``j`` around a nested SDFG with three states: ``s[k, j] = 2 * x[k, j]``, the copy ``c[j] = s[LEVELS - 1,
    j]`` between two connector arrays of different rank, and ``d[j] = s[0, j] + 1`` reading ``s`` again."""
    sdfg = dace.SDFG("column_body_with_copy_between_connectors")
    for name in ("X", "S"):
        sdfg.add_array(name, [LEVELS, COLUMNS], dace.float64)
    for name in ("C", "D"):
        sdfg.add_array(name, [COLUMNS], dace.float64)
    state = sdfg.add_state()
    map_entry, map_exit = state.add_map("columns", dict(j=f"0:{COLUMNS}"))
    body = dace.SDFG("body")
    for name in ("x", "s"):
        body.add_array(name, [LEVELS, COLUMNS], dace.float64)
    for name in ("c", "d"):
        body.add_array(name, [COLUMNS], dace.float64)
    fill, copy, reread = body.add_state("fill"), body.add_state("copy"), body.add_state("reread")
    body.add_edge(fill, copy, dace.InterstateEdge())
    body.add_edge(copy, reread, dace.InterstateEdge())

    levels_entry, levels_exit = fill.add_map("levels", dict(k=f"0:{LEVELS}"))
    double = fill.add_tasklet("double", {"i"}, {"o"}, "o = i * 2.0")
    fill.add_memlet_path(fill.add_read("x"), levels_entry, double, dst_conn="i", memlet=dace.Memlet("x[k, j]"))
    fill.add_memlet_path(double, levels_exit, fill.add_write("s"), src_conn="o", memlet=dace.Memlet("s[k, j]"))

    copy.add_nedge(
        copy.add_read("s"),
        copy.add_write("c"),
        dace.Memlet(data="c", subset="j", other_subset=f"{LEVELS - 1}, j"),
    )

    increment = reread.add_tasklet("increment", {"i"}, {"o"}, "o = i + 1.0")
    reread.add_edge(reread.add_read("s"), None, increment, "i", dace.Memlet("s[0, j]"))
    reread.add_edge(increment, "o", reread.add_write("d"), None, dace.Memlet("d[j]"))

    nested = state.add_nested_sdfg(body, {"x"}, {"s", "c", "d"}, symbol_mapping={"j": "j"})
    state.add_memlet_path(
        state.add_read("X"), map_entry, nested, dst_conn="x", memlet=dace.Memlet(f"X[0:{LEVELS}, 0:{COLUMNS}]")
    )
    state.add_memlet_path(
        nested, map_exit, state.add_write("S"), src_conn="s", memlet=dace.Memlet(f"S[0:{LEVELS}, 0:{COLUMNS}]")
    )
    for name in ("c", "d"):
        state.add_memlet_path(
            nested,
            map_exit,
            state.add_write(name.upper()),
            src_conn=name,
            memlet=dace.Memlet(f"{name.upper()}[0:{COLUMNS}]"),
        )
    sdfg.validate()
    return sdfg


def test_a_copy_between_two_connector_arrays_is_corrected_for_each_end():
    """A copy between two connector arrays is both an entry and an exit edge of the body. The outer edge of its source
    end was overwritten by the one of its destination end, so ``s`` was corrected with the descriptor of ``c``: a
    later access node of ``s`` then offset a two-dimensional subset by a one-dimensional offset (``IndexError``), and
    the copy's own subset was offset on the wrong side."""
    sdfg = column_body_with_copy_between_connectors()
    reference = copy.deepcopy(sdfg)
    reference.name = f"{sdfg.name}_reference"

    assert sdfg.apply_transformations(MapFission) == 1
    sdfg.validate()

    rng = np.random.default_rng(0)
    x = rng.random((LEVELS, COLUMNS))
    want = {"S": np.zeros((LEVELS, COLUMNS)), "C": np.zeros(COLUMNS), "D": np.zeros(COLUMNS)}
    got = copy.deepcopy(want)
    reference(X=x, **want)
    sdfg(X=x, **got)
    for name in want:
        assert np.allclose(got[name], want[name]), name


def test_mapfission_refuses_a_column_map_with_one_inner_map_and_a_copy_beside_it():
    """``doall j: {doall k: y[k, j] = ...; carry[j] = s[LEVELS - 1, j]}`` has one computational component. Fission
    would remove the ``j`` map and leave the copy outside every map, still indexed by ``j``, so the match is refused.
    Forcing it with ``verify=False`` produced an undefined ``j`` (a compile error, or the index of whatever symbol of
    that name is in scope: an out-of-bounds write)."""
    sdfg = dace.SDFG("column_map_with_inner_map_and_copy")
    for name in ("s", "p1", "p2", "y"):
        sdfg.add_array(name, [LEVELS, COLUMNS], dace.float64)
    sdfg.add_array("carry", [COLUMNS], dace.float64)
    state = sdfg.add_state()
    s, p1, p2, y, carry = (state.add_access(name) for name in ("s", "p1", "p2", "y", "carry"))
    column_entry, column_exit = state.add_map("columns", dict(j=f"0:{COLUMNS}"))
    level_entry, level_exit = state.add_map("levels", dict(k=f"0:{LEVELS}"))
    add = state.add_tasklet("add", {"a", "b", "c"}, {"o"}, "o = a + b * c")
    for source, name, connector in ((s, "s", "a"), (p1, "p1", "b"), (p2, "p2", "c")):
        state.add_memlet_path(
            source, column_entry, level_entry, add, dst_conn=connector, memlet=dace.Memlet(f"{name}[k, j]")
        )
    state.add_memlet_path(add, level_exit, column_exit, y, src_conn="o", memlet=dace.Memlet("y[k, j]"))
    last_level = state.add_access("s")
    state.add_memlet_path(s, column_entry, last_level, memlet=dace.Memlet(f"s[{LEVELS - 1}, j]"))
    inner_carry = state.add_access("carry")
    state.add_nedge(last_level, inner_carry, dace.Memlet(data="s", subset=f"{LEVELS - 1}, j", other_subset="j"))
    state.add_memlet_path(inner_carry, column_exit, carry, memlet=dace.Memlet("carry[j]"))
    sdfg.validate()

    assert not MapFission.can_be_applied_to(sdfg, map_entry=column_entry)


def test_a_copy_into_a_widened_scalar_named_by_the_scalar_spans_the_iterations():
    """``t[0] <- y[i]`` (the memlet names the destination) feeding a row statement and a column map: the copy lands
    between the fissioned maps with ``t`` widened, and its other subset named the removed ``i``."""
    sdfg = dace.SDFG("fission_scalar_named_copy")
    rows, cols = dace.symbol("rows"), dace.symbol("cols")
    for name, shape in (("y", [rows]), ("s", [rows]), ("c", [rows, cols])):
        sdfg.add_array(name, shape, dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"i": "0:rows"})
    t = state.add_access("t")
    state.add_memlet_path(state.add_read("y"), entry, t, memlet=dace.Memlet(data="t", subset="0", other_subset="i"))
    inc = state.add_tasklet("inc", {"x"}, {"o"}, "o = x + 1.0")
    state.add_edge(t, None, inc, "x", dace.Memlet("t[0]"))
    state.add_memlet_path(inc, exit_node, state.add_write("s"), src_conn="o", memlet=dace.Memlet("s[i]"))
    col_entry, col_exit = state.add_map("cols", {"j": "0:cols"})
    mul = state.add_tasklet("mul", {"x"}, {"o"}, "o = x * j")
    state.add_memlet_path(t, col_entry, mul, dst_conn="x", memlet=dace.Memlet("t[0]"))
    state.add_memlet_path(mul, col_exit, exit_node, state.add_write("c"), src_conn="o", memlet=dace.Memlet("c[i, j]"))
    sdfg.validate()

    assert sdfg.apply_transformations(MapFission) == 1
    sdfg.validate()
    y, s, c = np.arange(4.0), np.zeros(4), np.zeros((4, 3))
    sdfg(y=y, s=s, c=c, rows=4, cols=3)
    assert np.allclose(s, y + 1.0)
    assert np.allclose(c, y[:, None] * np.arange(3))


# Reproducer: spcl/tactics test_fuzz_fission_then_random_fuse_is_value_preserving[11] raised "Leftover nodes in
# queue" from MapFission: carrying an ordering edge out of the split map walked the scopes while it still stood
@dace.program
def ordered_stencils(a: dace.float64[_N], b: dace.float64[_N], c: dace.float64[_N], d: dace.float64[_N]):
    s = np.float64(0.0)
    for i in dace.map[1 : _N - 1]:
        d[i] = a[i + 1] + a[i - 1]
        b[i] = a[i + 1] + a[i - 1]
    for i in dace.map[1 : _N - 1]:
        d[i] = d[i] + s
        a[i] = b[i] * 2.0
    for i in dace.map[1 : _N - 1]:
        d[i] = c[i + 1] + c[i - 1]
    for i in dace.map[1 : _N - 1]:
        b[i] = c[i + 1] + c[i - 1]


def test_an_ordering_edge_out_of_a_map_beside_others_is_carried_by_every_fissioned_map():
    sdfg = ordered_stencils.to_sdfg(simplify=True)
    arrays = {name: np.random.default_rng(0).random(9) for name in "abcd"}
    a, b, c, d = (arrays[name].copy() for name in "abcd")
    d[1:-1] = a[2:] + a[:-2]
    b[1:-1] = a[2:] + a[:-2]
    a[1:-1] = b[1:-1] * 2.0
    d[1:-1] = c[2:] + c[:-2]
    b[1:-1] = c[2:] + c[:-2]
    expected = dict(zip("abcd", (a, b, c, d)))

    assert sdfg.apply_transformations_repeated(MapFission) >= 2
    sdfg.validate()
    sdfg(**arrays, N=9)
    for name in "abcd":
        assert np.allclose(arrays[name], expected[name]), name


def row_value_between_two_maps(schedule: dace.ScheduleType, through_access_node: bool) -> dace.SDFG:
    """A map whose body computes one register value and uses it, over an access node or by an edge."""
    sdfg = dace.SDFG("row_value_between_two_maps")
    register = dace.StorageType.Register(force=True)
    storage = dace.StorageType.GPU_Global if schedule == dace.ScheduleType.GPU_Device else dace.StorageType.Default
    for name in ("x", "y"):
        sdfg.add_array(name, ["N"], dace.float64, storage=storage)
    sdfg.add_array("t", [1], dace.float64, storage=register, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"i": "0:N"}, schedule=schedule)
    first = state.add_tasklet("first", {"a"}, {"b"}, "b = a + 1.0")
    second = state.add_tasklet("second", {"a"}, {"b"}, "b = a * 2.0")
    state.add_memlet_path(state.add_read("x"), entry, first, dst_conn="a", memlet=dace.Memlet("x[i]"))
    if through_access_node:
        value = state.add_access("t")
        state.add_edge(first, "b", value, None, dace.Memlet("t[0]"))
        state.add_edge(value, None, second, "a", dace.Memlet("t[0]"))
    else:
        state.add_edge(first, "b", second, "a", dace.Memlet("t[0]"))
    state.add_memlet_path(second, exit_node, state.add_write("y"), src_conn="b", memlet=dace.Memlet("y[i]"))
    return sdfg


# Reproducer (cp2k_density_matrix_trs4, RTX): a register value of one iteration, widened over the map, kept its register
# storage, so the host put the array on its stack and gave the kernels its address: illegal memory access
@pytest.mark.parametrize("through_access_node", [True, False])
@pytest.mark.parametrize(
    "schedule, storage",
    [
        (dace.ScheduleType.GPU_Device, dace.StorageType.GPU_Global),
        (dace.ScheduleType.Default, dace.StorageType.Default),
    ],
)
def test_a_register_value_handed_from_map_to_map_leaves_its_register(schedule, storage, through_access_node):
    sdfg = row_value_between_two_maps(schedule, through_access_node)
    assert sdfg.apply_transformations(MapFission) == 1
    sdfg.validate()
    handed_over = [desc for desc in sdfg.arrays.values() if desc.transient]
    assert [desc.storage for desc in handed_over] == [storage]
    assert str(handed_over[0].total_size) == "N"


@pytest.mark.gpu
def test_a_register_value_handed_from_kernel_to_kernel_keeps_its_values():
    import cupy as cp

    sdfg = row_value_between_two_maps(dace.ScheduleType.GPU_Device, True)
    assert sdfg.apply_transformations(MapFission) == 1
    x = np.random.default_rng(0).random(1000)
    y = cp.zeros(1000)
    sdfg(x=cp.asarray(x), y=y, N=1000)
    np.testing.assert_allclose(cp.asnumpy(y), (x + 1.0) * 2.0)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("size", ["i + 1", "4"])
def test_fission_declines_a_buffer_sized_by_the_map_parameter(size, nested):
    """Between the two new maps ``buf[4, i + 1]`` would have no size: ``i`` has a value only inside them."""
    sdfg = dace.SDFG("fission_growing_buffer")
    sdfg.add_array("a", [4], dace.float64)
    sdfg.add_array("out", [4], dace.float64)
    sdfg.add_array("buf", [size], dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"i": "0:4"})
    first = state.add_tasklet("first", {"x"}, {"y"}, "y = 2 * x")
    second = state.add_tasklet("second", {"x"}, {"y"}, "y = x + 1")
    buf = state.add_access("buf")
    state.add_memlet_path(state.add_read("a"), entry, first, dst_conn="x", memlet=dace.Memlet("a[i]"))
    state.add_edge(first, "y", buf, None, dace.Memlet("buf[0]"))
    state.add_edge(buf, None, second, "x", dace.Memlet("buf[0]"))
    state.add_memlet_path(second, exit_node, state.add_write("out"), src_conn="y", memlet=dace.Memlet("out[i]"))
    if nested:
        body = SubgraphView(state, [first, buf, second])
        nest_state_subgraph(sdfg, state, body)
    sdfg.validate()

    assert sdfg.apply_transformations(MapFission) == (0 if size == "i + 1" else 1)


def test_fission_widens_border_transient_once_when_two_access_nodes_share_memlet_tree():
    """Reproducer (conv3d_min_softmax): two AccessNodes of the same border transient sharing a memlet tree must not
    prepend the fissioned map's dimensions twice."""
    sdfg = dace.SDFG("border_shared_tree")
    sdfg.add_array("a", [3, 2], dace.float64)
    sdfg.add_array("out", [3], dace.float64)
    sdfg.add_transient("buf", [2], dace.float64)
    state = sdfg.add_state(is_start_block=True)

    ome, omx = state.add_map("outer", {"i": "0:3"})
    ime, imx = state.add_map("inner", {"j": "0:2"})
    t1 = state.add_tasklet("scale", {"x"}, {"y"}, "y = x * 2.0")
    buf_mid = state.add_access("buf")
    buf_copy = state.add_access("buf")
    t2 = state.add_tasklet("sum2", {"v"}, {"z"}, "z = v[0] + v[1]")

    state.add_memlet_path(state.add_read("a"), ome, ime, t1, dst_conn="x", memlet=dace.Memlet("a[i, j]"))
    state.add_memlet_path(t1, imx, buf_mid, src_conn="y", memlet=dace.Memlet("buf[j]"))
    state.add_edge(buf_mid, None, buf_copy, None, dace.Memlet("buf[0:2]"))
    state.add_edge(buf_copy, None, t2, "v", dace.Memlet("buf[0:2]"))
    state.add_memlet_path(t2, omx, state.add_write("out"), src_conn="z", memlet=dace.Memlet("out[i]"))
    sdfg.validate()

    assert sdfg.apply_transformations(MapFission) == 1
    sdfg.validate()

    a = np.arange(6, dtype=np.float64).reshape(3, 2)
    out = np.zeros(3, dtype=np.float64)
    sdfg(a=a, out=out)
    assert np.allclose(out, (a * 2.0).sum(axis=1))


if __name__ == "__main__":
    test_subgraph()
    test_nested_sdfg()
    test_nested_transient()
    test_inputs_outputs()
    test_multidim()
    test_offsets()
    test_offsets_array()
    test_mapfission_with_symbols()
    test_two_edges_through_map()
    test_if_scope()
    test_if_scope_2()
    test_a_condition_reading_a_container_the_body_writes_fissions_with_the_read_widened()
    test_array_copy_outside_scope()
    test_single_data_multiple_connectors()
    test_dependent_symbol()
    test_strided_fission_step2()
    test_strided_fission_offset_and_step()
    test_symbolic_strided_fission()
    test_trivial_1d_step1()
    test_trivial_3d_step1()
    test_map_with_if_nested_sdfg()
    test_mapfission_handles_nested_parent_correctly()
    test_mapfission_still_applies_to_toplevel_map()
    test_memset_memcpy_fission_clean_connectors(_five_set_five_cpy, 5, 5)
    test_memset_memcpy_fission_clean_connectors(_three_set_two_cpy, 3, 2)
    test_mapfission_does_not_apply_to_conditional_map()
    test_mapfission_refuses_conditional_component_stays_valid()
    test_fission_promoted_transient_of_nested_sdfg()
    test_mapfission_keeps_connector_offset()
    test_fission_keeps_copy_into_a_wider_array_valid()
    test_a_copy_taking_the_map_dimension_after_another_becomes_a_copy_map()
    test_an_ordering_edge_out_of_the_map_is_kept_on_the_fissioned_maps()
    test_a_lifted_copy_of_a_transient_with_another_consumer_is_kept()
    test_fission_of_a_nested_sdfg_folds_a_slice_view_that_moves_with_the_map(row_copy, (5, 3))
    test_fission_of_a_nested_sdfg_folds_a_slice_view_that_moves_with_the_map(column_copy, (3, 5))
    test_fission_widens_an_inner_connector_sharing_the_coordinates_of_a_widened_transient(
        row_copy_through_inner_maps, (5, 3)
    )
    test_fission_widens_an_inner_connector_sharing_the_coordinates_of_a_widened_transient(
        column_copy_through_inner_maps, (3, 5)
    )
    test_an_ordering_edge_out_of_the_map_is_kept_on_the_fissioned_maps()
    test_an_ordering_edge_into_the_map_orders_every_fissioned_map()
    test_an_ordering_edge_out_of_a_nested_sdfg_map_is_kept()
    test_fission_of_a_nested_body_keeps_the_reduction_it_leaves_through_an_access_node()
    test_fission_folds_a_reduction_whose_memlet_names_the_folded_transient()
    test_fission_declines_a_nested_body_with_a_dead_transient_output()
    test_fission_declines_a_reduction_the_body_writes_twice()
    test_fission_widens_both_sides_of_a_copy_between_widened_transients("copy_names_both_sides", "0:2")
    test_fission_widens_both_sides_of_a_copy_between_widened_transients("copy_names_one_side", None)
    test_a_copy_between_two_widened_transients_spans_the_iterations()
    test_a_copy_between_two_connector_arrays_is_corrected_for_each_end()
    test_mapfission_refuses_a_column_map_with_one_inner_map_and_a_copy_beside_it()
    test_a_copy_into_a_widened_scalar_named_by_the_scalar_spans_the_iterations()
