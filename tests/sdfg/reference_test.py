# Copyright 2019-2023 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests the use of Reference data descriptors."""

import json
import re
import tempfile

import networkx as nx
import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg import validation
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.helpers import modified_symbols_between
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.analysis import ControlFlowBlockReachability, FindReferenceSources, StateReachability
from dace.transformation.passes.canonicalization import SeparateRefsets
from dace.transformation.passes.reference_reduction import ReferenceToView


def _assert_roundtrip_json_stable(sdfg):
    with tempfile.TemporaryDirectory() as tmpdir:
        path1 = f"{tmpdir}/test.sdfg"
        path2 = f"{tmpdir}/test2.sdfg"
        sdfg.save(path1, hash=False)
        dace.SDFG.from_file(path1).save(path2, hash=False)

        with open(path1) as fp1, open(path2) as fp2:
            assert json.load(fp1) == json.load(fp2)


def test_frontend_reference():
    N = dace.symbol("N")
    M = dace.symbol("M")
    mystruct = dace.data.Structure(
        members={
            "data": dace.data.Array(dace.float32, (N, M), strides=(1, N)),
            "arrA": dace.data.ArrayReference(dace.float32, (N,)),
            "arrB": dace.data.ArrayReference(dace.float32, (N,)),
        },
        name="MyStruct",
    )

    @dace.program
    def init_prog(mydat: mystruct, fill_value: int) -> None:
        mydat.arrA = mydat.data[:, 2]
        mydat.arrB = mydat.data[:, 0]

        # loop over all arrays and initialize them with `fill_value`
        for index in range(M):
            mydat.data[:, index] = fill_value

        # Initialize the two named ones by name
        mydat.arrA[:] = fill_value + 1
        mydat.arrB[:] = fill_value + 2

    dat = np.zeros((10, 5), dtype=np.float32)
    inp_struct = mystruct.dtype._typeclass.as_ctypes()(data=dat.__array_interface__["data"][0])

    func = init_prog.compile()
    func(mydat=inp_struct, fill_value=3, N=10, M=5)

    assert np.allclose(dat[0, :], 5) and np.allclose(dat[1, :], 5)
    assert np.allclose(dat[2, :], 3) and np.allclose(dat[3, :], 3)
    assert np.allclose(dat[4, :], 4) and np.allclose(dat[5, :], 4)
    assert np.allclose(dat[6, :], 3) and np.allclose(dat[7, :], 3)
    assert np.allclose(dat[8, :], 3) and np.allclose(dat[9, :], 3)


def test_type_annotation_reference():
    N = dace.symbol("N")

    @dace.program
    def ref(A: dace.float64[N], B: dace.float64[N], T: dace.int32, out: dace.float64[N]):
        ref1: dace.data.ArrayReference(A.dtype, A.shape) = A
        ref2: dace.data.ArrayReference(A.dtype, A.shape) = B
        if T <= 0:
            out[:] = ref1[:] + 1
        else:
            out[:] = ref2[:] + 1

    a = np.random.rand(20)
    a_verif = a.copy()
    b = np.random.rand(20)
    b_verif = b.copy()
    out = np.random.rand(20)
    out_verif = out.copy()

    ref(a, b, 1, out, N=20)
    ref.f(a_verif, b_verif, 1, out_verif)
    assert np.allclose(out, out_verif)

    ref(a, b, -1, out, N=20)
    ref.f(a_verif, b_verif, -1, out_verif)
    assert np.allclose(out, out_verif)


def test_unset_reference():
    sdfg = dace.SDFG("tester")
    sdfg.add_reference("ref", [20], dace.float64)
    state = sdfg.add_state()
    t = state.add_tasklet("doit", {"a"}, {"b"}, "b = a + 1")
    state.add_edge(state.add_read("ref"), None, t, "a", dace.Memlet("ref[0]"))
    state.add_edge(t, "b", state.add_write("ref"), None, dace.Memlet("ref[1]"))

    with pytest.raises(validation.InvalidSDFGNodeError):
        sdfg.validate()


def _create_branch_sdfg():
    """
    An SDFG in which a reference is set conditionally.
    """
    sdfg = dace.SDFG("refbranch")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [20], dace.float64)
    sdfg.add_symbol("i", dace.int64)
    sdfg.add_reference("ref", [20], dace.float64)
    sdfg.add_array("out", [20], dace.float64)

    # Branch to a or b depending on i
    start = sdfg.add_state()
    a = sdfg.add_state()
    b = sdfg.add_state()
    finish = sdfg.add_state()
    sdfg.add_edge(start, a, dace.InterstateEdge("i < 5"))
    sdfg.add_edge(start, b, dace.InterstateEdge("i >= 5"))
    sdfg.add_edge(a, finish, dace.InterstateEdge())
    sdfg.add_edge(b, finish, dace.InterstateEdge())

    # Copy from reference to output
    a.add_edge(a.add_read("A"), None, a.add_write("ref"), "set", dace.Memlet("A"))
    b.add_edge(b.add_read("B"), None, b.add_write("ref"), "set", dace.Memlet("B"))

    r = finish.add_read("ref")
    w = finish.add_write("out")
    finish.add_nedge(r, w, dace.Memlet("ref"))
    return sdfg


def _create_tasklet_assignment_sdfg():
    """
    An SDFG in which a reference is set by a tasklet.
    """
    sdfg = dace.SDFG("refta")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [19], dace.float64)
    sdfg.add_reference("ref", [19], dace.float64)

    state = sdfg.add_state()
    t = state.add_tasklet("ptrset", {"a": dace.pointer(dace.float64)}, {"o"}, "o = a + 1")
    state.add_edge(state.add_read("A"), None, t, "a", dace.Memlet("A"))
    ref = state.add_access("ref")
    state.add_edge(t, "o", ref, "set", dace.Memlet("ref"))
    t2 = state.add_tasklet("addone", {"a"}, {"o"}, "o = a + 1")
    state.add_edge(ref, None, t2, "a", dace.Memlet("ref[0]"))
    state.add_edge(t2, "o", state.add_write("B"), None, dace.Memlet("B[0]"))
    return sdfg


def _create_twostate_sdfg():
    """
    An SDFG in which a reference set happens on another state.
    """
    sdfg = dace.SDFG("reftest")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_reference("ref", [10], dace.float64)

    setstate = sdfg.add_state()
    computestate = sdfg.add_state_after(setstate)

    setstate.add_edge(setstate.add_read("A"), None, setstate.add_write("ref"), "set", dace.Memlet("A[10:20]"))

    # Read from A[10], write to A[11]
    t = computestate.add_tasklet("addone", {"a"}, {"b"}, "b = a + 1")
    computestate.add_edge(computestate.add_write("ref"), None, t, "a", dace.Memlet("ref[0]"))
    computestate.add_edge(t, "b", computestate.add_write("ref"), None, dace.Memlet("ref[1]"))
    return sdfg


def _create_multisubset_sdfg():
    """
    A Jacobi-2d style SDFG to test multi-dimensional subsets and the use of an empty memlet
    as a dependency edge.
    """
    sdfg = dace.SDFG("reftest")
    sdfg.add_array("A", [22, 22], dace.float64)
    sdfg.add_array("B", [20, 20], dace.float64)
    sdfg.add_reference("ref1", [22], dace.float64)
    sdfg.add_reference("ref2", [22], dace.float64, strides=[22])
    sdfg.add_reference("ref3", [22], dace.float64, strides=[22])
    sdfg.add_reference("ref4", [22], dace.float64, strides=[22])
    sdfg.add_reference("refB", [20], dace.float64)

    state = sdfg.add_state()

    # Access nodes
    a = state.add_read("A")
    b = state.add_read("B")
    r1 = state.add_access("ref1")
    r2 = state.add_access("ref2")
    r3 = state.add_access("ref3")
    r4 = state.add_access("ref4")
    rbset = state.add_access("refB")
    rbwrite = state.add_write("refB")

    # Add reference sets
    state.add_edge(a, None, r1, "set", dace.Memlet("A[5, 0:22]"))
    state.add_edge(a, None, r2, "set", dace.Memlet("A[0:22, 5]"))
    state.add_edge(a, None, r3, "set", dace.Memlet("A[0:22, 4]"))
    state.add_edge(a, None, r4, "set", dace.Memlet("A[0:22, 3]"))
    state.add_edge(b, None, rbset, "set", dace.Memlet("B[4, 0:20]"))

    # Add tasklet
    t = state.add_tasklet("stencil", {"a", "b", "c", "d"}, {"o"}, "o = 0.25 * (a + b + c + d)")

    # Connect tasklet
    state.add_nedge(rbset, t, dace.Memlet())  # Happens-before edge
    state.add_edge(r1, None, t, "a", dace.Memlet("ref1[4]"))  # (5,4)
    state.add_edge(r2, None, t, "b", dace.Memlet("ref2[4]"))  # (4,5)
    state.add_edge(r3, None, t, "c", dace.Memlet("ref3[3]"))  # (3,4)
    state.add_edge(r4, None, t, "d", dace.Memlet("ref4[4]"))  # (4,3)
    state.add_edge(t, "o", rbwrite, None, dace.Memlet("refB[4]"))

    return sdfg


def _create_scoped_sdfg():
    """
    An SDFG in which a reference is used inside a scope.
    """
    sdfg = dace.SDFG("reftest")
    sdfg.add_array("A", [20, 20], dace.float64)
    sdfg.add_array("B", [20, 20], dace.float64)
    sdfg.add_reference("ref", [2], dace.float64, strides=[20])

    istate = sdfg.add_state()
    state = sdfg.add_state_after(istate)

    istate.add_edge(istate.add_read("A"), None, istate.add_write("ref"), "set", dace.Memlet("A[2:4, 3]"))

    me, mx = state.add_map("mapit", dict(i="0:2"))
    ref = state.add_access("ref")
    inp = state.add_read("B")
    t = state.add_tasklet("doit", {"r"}, {"w"}, "w = r + 1")
    out = state.add_write("A")
    state.add_memlet_path(inp, me, ref, memlet=dace.Memlet("B[1, i] -> [i]"))
    state.add_edge(ref, None, t, "r", dace.Memlet("ref[i]"))
    state.add_edge_pair(mx, t, out, internal_connector="w", internal_memlet=dace.Memlet("A[10, i]"))

    return sdfg


def _create_scoped_empty_memlet_sdfg():
    """
    An SDFG in which a reference is used inside a scope with no inputs.
    """
    sdfg = dace.SDFG("reftest")
    sdfg.add_array("A", [20, 20], dace.float64)
    sdfg.add_array("B", [20, 20], dace.float64)
    sdfg.add_reference("ref", [2], dace.float64, strides=[20])

    istate = sdfg.add_state()
    state = sdfg.add_state_after(istate)

    istate.add_edge(istate.add_read("A"), None, istate.add_write("ref"), "set", dace.Memlet("A[2:4, 3]"))

    me, mx = state.add_map("mapit", dict(i="0:2"))
    ref = state.add_access("ref")
    t = state.add_tasklet("doit", {"r"}, {"w"}, "w = r + 1")
    out = state.add_write("B")
    state.add_edge(me, None, ref, None, memlet=dace.Memlet())
    state.add_edge(ref, None, t, "r", dace.Memlet("ref[i]"))
    state.add_edge_pair(mx, t, out, internal_connector="w", internal_memlet=dace.Memlet("B[10, i]"))

    return sdfg


def _create_neighbor_sdfg():
    """
    An SDFG where a reference has both predecessors and successors.
    """
    sdfg = dace.SDFG("reftest")
    sdfg.add_array("A", [20, 20], dace.float64)
    sdfg.add_array("B", [2, 2], dace.float64)
    sdfg.add_reference("ref", [2, 2], dace.float64, strides=[20, 1])

    istate = sdfg.add_state()
    state = sdfg.add_state_after(istate)

    istate.add_edge(istate.add_read("A"), None, istate.add_write("ref"), "set", dace.Memlet("A[2:4, 3:5]"))

    b = state.add_read("B")
    ref1 = state.add_access("ref")
    ref2 = state.add_write("ref")
    state.add_mapped_tasklet(
        "addtwo",
        dict(i="0:2", j="0:2"),
        dict(r=dace.Memlet("B[i, j]")),
        "w = r + 2",
        dict(w=dace.Memlet("ref[i, j]")),
        external_edges=True,
        input_nodes=dict(B=b),
        output_nodes=dict(ref=ref1),
    )
    state.add_mapped_tasklet(
        "sum",
        dict(i="0:2"),
        dict(r=dace.Memlet("ref[0, i]")),
        "w = r",
        dict(w=dace.Memlet("ref[1, 0]", wcr="lambda a,b: a+b")),
        external_edges=True,
        input_nodes=dict(ref=ref1),
        output_nodes=dict(ref=ref2),
    )
    state.add_mapped_tasklet(
        "addone",
        dict(i="1:2"),
        dict(r=dace.Memlet("ref[i - 1, i - 1]")),
        "w = r + 1",
        dict(w=dace.Memlet("ref[i, i]")),
        external_edges=True,
        input_nodes=dict(ref=ref1),
        output_nodes=dict(ref=ref2),
    )
    return sdfg


def _create_loop_nonfree_symbols_sdfg():
    """
    An SDFG where a reference is set inside a loop and used outside.
    """
    sdfg = dace.SDFG("reftest")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_reference("ref", [1], dace.float64)

    # Create state machine
    istate = sdfg.add_state()
    state = sdfg.add_state()
    after = sdfg.add_state()
    sdfg.add_loop(istate, state, after, "i", "0", "i < 20", "i + 1")

    # Reference set inside loop
    state.add_edge(state.add_read("A"), None, state.add_write("ref"), "set", dace.Memlet("A[i] -> [0]"))

    # Use outisde loop
    t = after.add_tasklet("setone", {}, {"out"}, "out = 1")
    after.add_edge(t, "out", after.add_write("ref"), None, dace.Memlet("ref[0]"))

    return sdfg


def _create_loop_reference_internal_use():
    """
    An SDFG where a reference is set and used inside a loop.
    """
    sdfg = dace.SDFG("reftest")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_reference("ref", [1], dace.float64)

    # Create state machine
    istate = sdfg.add_state()
    state = sdfg.add_state()
    after = sdfg.add_state()
    sdfg.add_edge(state, after, dace.InterstateEdge())
    sdfg.add_loop(istate, state, None, "i", "0", "i < 20", "i + 1", loop_end_block=after)

    # Reference set inside loop
    state.add_edge(state.add_read("A"), None, state.add_write("ref"), "set", dace.Memlet("A[i]"))

    # Use inside loop
    t = after.add_tasklet("setone", {}, {"out"}, "out = 1")
    after.add_edge(t, "out", after.add_write("ref"), None, dace.Memlet("ref[0]"))

    return sdfg


def _create_loop_reference_nonfree_internal_use():
    """
    An SDFG where a reference is set inside one loop and used in another, with
    the same symbol name.
    """
    sdfg = dace.SDFG("reftest")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_reference("ref", [1], dace.float64)

    # Create state machine
    istate = sdfg.add_state()
    between_loops = sdfg.add_state()

    # First loop
    state1 = sdfg.add_state()
    sdfg.add_loop(istate, state1, between_loops, "i", "0", "i < 20", "i + 1", label="set_loop")

    # Second loop
    state2 = sdfg.add_state()
    sdfg.add_loop(between_loops, state2, None, "i", "0", "i < 20", "i + 1", label="use_loop")

    # Reference set inside first loop
    state1.add_edge(state1.add_read("A"), None, state1.add_write("ref"), "set", dace.Memlet("A[i]"))

    # Use inside second loop
    t = state2.add_tasklet("setone", {}, {"out"}, "out = 1")
    state2.add_edge(t, "out", state2.add_write("ref"), None, dace.Memlet("ref[0]"))

    return sdfg


def test_reference_branch():
    sdfg = _create_branch_sdfg()

    A = np.random.rand(20)
    B = np.random.rand(20)
    out = np.random.rand(20)

    sdfg(A=A, B=B, out=out, i=10)
    assert np.allclose(out, B)

    sdfg(A=A, B=B, out=out, i=1)
    assert np.allclose(out, A)

    # Test reference-to-view - should fail to apply
    result = Pipeline([ReferenceToView()]).apply_pass(sdfg, {})
    assert "ReferenceToView" not in result or not result["ReferenceToView"]


def test_reference_sources_pass():
    sdfg = _create_branch_sdfg()
    sources = FindReferenceSources().apply_pass(sdfg, {})
    assert len(sources) == 1  # There is only one SDFG
    sources = sources[0]
    assert len(sources) == 1 and "ref" in sources  # There is one reference
    sources = sources["ref"]
    assert sources == {dace.Memlet("A[0:20]", volume=1), dace.Memlet("B[0:20]", volume=1)}


def test_reference_tasklet_assignment():
    sdfg = _create_tasklet_assignment_sdfg()

    A = np.random.rand(20)
    B = np.random.rand(19)
    ref = np.copy(B)
    ref[0] = A[1] + 1

    sdfg(A=A, B=B)
    assert np.allclose(ref, B)


def test_reference_tasklet_assignment_analysis():
    sdfg = _create_tasklet_assignment_sdfg()
    sources = FindReferenceSources().apply_pass(sdfg, {})
    assert len(sources) == 1  # There is only one SDFG
    sources = sources[0]
    assert len(sources) == 1 and "ref" in sources  # There is one reference
    sources = sources["ref"]
    assert sources == {
        next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet) and n.label == "ptrset")
    }


def test_reference_tasklet_assignment_stree():
    from dace.sdfg.analysis.schedule_tree import sdfg_to_tree as s2t
    from dace.sdfg.analysis.schedule_tree import treenodes as tn

    sdfg = _create_tasklet_assignment_sdfg()
    stree = s2t.as_schedule_tree(sdfg)
    assert [type(n) for n in stree.children] == [tn.TaskletNode, tn.RefSetNode, tn.TaskletNode]


def test_reference_tasklet_assignment_reftoview():
    sdfg = _create_tasklet_assignment_sdfg()

    # Test reference-to-view - should fail to apply
    result = Pipeline([ReferenceToView()]).apply_pass(sdfg, {})
    assert "ReferenceToView" not in result or not result["ReferenceToView"]


@pytest.mark.parametrize("reftoview", (False, True))
def test_twostate(reftoview):
    sdfg = _create_twostate_sdfg()

    # Test sources
    sources = FindReferenceSources().apply_pass(sdfg, {})
    assert len(sources) == 1  # There is only one SDFG
    sources = sources[0]
    assert len(sources) == 1 and "ref" in sources  # There is one reference
    sources = sources["ref"]
    assert sources == {dace.Memlet("A[10:20]")}

    if reftoview:
        sdfg.simplify()
        assert not any(isinstance(v, dace.data.Reference) for v in sdfg.arrays.values())

    # Test correctness
    A = np.random.rand(20)
    ref = np.copy(A)
    ref[11] = ref[10] + 1
    sdfg(A=A)
    assert np.allclose(A, ref)


@pytest.mark.parametrize("reftoview", (False, True))
def test_multisubset(reftoview):
    sdfg = _create_multisubset_sdfg()

    # Test sources
    sources = FindReferenceSources().apply_pass(sdfg, {})
    assert len(sources) == 1  # There is only one SDFG
    sources = sources[0]
    assert len(sources) == 5
    assert sources["ref1"] == {dace.Memlet("A[5, 0:22]")}
    assert sources["ref2"] == {dace.Memlet("A[0:22, 5]")}
    assert sources["refB"] == {dace.Memlet("B[4, 0:20]")}

    if reftoview:
        sdfg.simplify()
        assert not any(isinstance(v, dace.data.Reference) for v in sdfg.arrays.values())

    # Test correctness
    A = np.random.rand(22, 22)
    B = np.random.rand(20, 20)
    ref = np.copy(B)
    ref[4, 4] = 0.25 * (A[5, 4] + A[4, 5] + A[3, 4] + A[4, 3])
    sdfg(A=A, B=B)
    assert np.allclose(B, ref)


@pytest.mark.parametrize("reftoview", (False, True))
def test_scoped(reftoview):
    sdfg = _create_scoped_sdfg()

    # Test sources
    sources = FindReferenceSources().apply_pass(sdfg, {})
    assert len(sources) == 1  # There is only one SDFG
    sources = sources[0]
    assert len(sources) == 1
    assert sources["ref"] == {dace.Memlet("A[2:4, 3]")}

    if reftoview:
        sdfg.simplify()
        assert not any(isinstance(v, dace.data.Reference) for v in sdfg.arrays.values())

    # Test correctness
    A = np.random.rand(20, 20)
    B = np.random.rand(20, 20)
    ref = np.copy(A)

    ref[2:4, 3] = B[1, 0:2]
    ref[10, 0:2] = ref[2:4, 3] + 1

    sdfg(A=A, B=B)
    assert np.allclose(A, ref)


def test_scoped_roundtrip_is_stable():
    _assert_roundtrip_json_stable(_create_scoped_sdfg())


@pytest.mark.parametrize("reftoview", (False, True))
def test_scoped_empty_memlet(reftoview):
    sdfg = _create_scoped_empty_memlet_sdfg()

    # Test sources
    sources = FindReferenceSources().apply_pass(sdfg, {})
    assert len(sources) == 1  # There is only one SDFG
    sources = sources[0]
    assert len(sources) == 1
    assert sources["ref"] == {dace.Memlet("A[2:4, 3]")}

    if reftoview:
        sdfg.simplify()
        assert not any(isinstance(v, dace.data.Reference) for v in sdfg.arrays.values())

    # Test correctness
    A = np.random.rand(20, 20)
    B = np.random.rand(20, 20)
    ref = np.copy(B)
    ref[10, 0:2] = A[2:4, 3] + 1

    sdfg(A=A, B=B)
    assert np.allclose(B, ref)


@pytest.mark.parametrize("reftoview", (False, True))
def test_reference_neighbors(reftoview):
    sdfg = _create_neighbor_sdfg()

    # Test sources
    sources = FindReferenceSources().apply_pass(sdfg, {})
    assert len(sources) == 1  # There is only one SDFG
    sources = sources[0]
    assert len(sources) == 1
    assert sources["ref"] == {dace.Memlet("A[2:4, 3:5]")}

    if reftoview:
        sdfg.simplify()
        assert not any(isinstance(v, dace.data.Reference) for v in sdfg.arrays.values())

    # Test correctness
    A = np.random.rand(20, 20)
    B = np.random.rand(2, 2)
    ref = np.copy(A)
    ref[2:4, 3:5] = B + 2
    ref[3, 3] += np.sum(ref[2, 3:5])
    ref[3, 4] = ref[2, 3] + 1

    sdfg(A=A, B=B)
    assert np.allclose(A, ref)


def test_reference_loop_nonfree():
    sdfg = _create_loop_nonfree_symbols_sdfg()

    # Test sources
    sources = FindReferenceSources().apply_pass(sdfg, {})
    assert len(sources) == 1  # There is only one SDFG
    sources = sources[0]
    assert len(sources) == 1
    assert sources["ref"] == {dace.Memlet("A[i] -> [0]")}

    # Test loop-to-map - should fail to apply
    from dace.transformation.interstate import LoopToMap

    assert sdfg.apply_transformations(LoopToMap) == 0

    # Test reference-to-view - should fail to apply
    result = Pipeline([ReferenceToView()]).apply_pass(sdfg, {})
    assert "ReferenceToView" not in result or not result["ReferenceToView"]

    # Test correctness
    A = np.random.rand(20)
    ref = np.copy(A)
    ref[-1] = 1
    sdfg(A=A)
    assert np.allclose(ref, A)


@pytest.mark.parametrize("reftoview", (False, True))
def test_reference_loop_internal_use(reftoview):
    sdfg = _create_loop_reference_internal_use()

    # Test sources
    sources = FindReferenceSources().apply_pass(sdfg, {})
    assert len(sources) == 1  # There is only one SDFG
    sources = sources[0]
    assert len(sources) == 1
    assert sources["ref"] == {dace.Memlet("A[i]")}

    if reftoview:
        sdfg.simplify()
        assert not any(isinstance(v, dace.data.Reference) for v in sdfg.arrays.values())

    # Test correctness
    A = np.random.rand(20)
    ref = np.copy(A)
    ref[:] = 1
    sdfg(A=A)
    assert np.allclose(ref, A)


def test_reference_loop_nonfree_internal_use():
    sdfg = _create_loop_reference_nonfree_internal_use()

    # Test sources
    sources = FindReferenceSources().apply_pass(sdfg, {})
    assert len(sources) == 1  # There is only one SDFG
    sources = sources[0]
    assert len(sources) == 1
    assert sources["ref"] == {dace.Memlet("A[i]")}

    # Test reference-to-view - should fail to apply
    result = Pipeline([ReferenceToView()]).apply_pass(sdfg, {})
    assert "ReferenceToView" not in result or not result["ReferenceToView"]

    # Test correctness
    A = np.random.rand(20)
    ref = np.copy(A)
    ref[-1] = 1
    sdfg(A=A)
    assert np.allclose(ref, A)


def test_reachability_across_sibling_loops():
    sdfg = _create_loop_reference_nonfree_internal_use()
    blocks = {block.label: block for block in sdfg.all_control_flow_blocks()}

    block_reach = ControlFlowBlockReachability().apply_pass(sdfg, {})
    assert blocks["block_0"] in block_reach[blocks["block_1"].parent_graph.cfg_id][blocks["block_1"]]
    assert blocks["block_2"] in block_reach[blocks["block_1"].parent_graph.cfg_id][blocks["block_1"]]

    state_reach = StateReachability().apply_pass(sdfg, {})
    assert blocks["block_0"] in state_reach[sdfg.cfg_id][blocks["block_1"]]
    assert blocks["block_2"] in state_reach[sdfg.cfg_id][blocks["block_1"]]


def test_modified_symbols_between_control_flow_blocks():
    sdfg = _create_loop_reference_internal_use()
    blocks = {block.label: block for block in sdfg.all_control_flow_blocks()}
    assert modified_symbols_between(blocks["block_0"], blocks["block_1"]) == set()

    sdfg = _create_loop_reference_nonfree_internal_use()
    blocks = {block.label: block for block in sdfg.all_control_flow_blocks()}
    assert modified_symbols_between(blocks["block_1"], blocks["block_2"]) == {"i"}


@pytest.mark.parametrize(("array_outside_scope", "depends_on_iterate"), ((False, True), (False, True)))
def test_ref2view_refset_in_scope(array_outside_scope, depends_on_iterate):
    sdfg = dace.SDFG("reftest")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [20], dace.float64)
    sdfg.add_reference("ref", [1], dace.float64)

    memlet_string = "A[i]" if depends_on_iterate else "A[3]"

    state = sdfg.add_state()
    me, mx = state.add_map("somemap", dict(i="0:20"))
    arr = state.add_access("A")
    ref = state.add_access("ref")
    write = state.add_write("B")

    if array_outside_scope:
        state.add_edge_pair(me, ref, arr, dace.Memlet(memlet_string), internal_connector="set")
    else:
        state.add_nedge(me, arr, dace.Memlet())
        state.add_edge(arr, None, ref, "set", dace.Memlet(memlet_string))

    t = state.add_tasklet("addone", {"inp"}, {"out"}, "out = inp + 1")
    state.add_edge(ref, None, t, "inp", dace.Memlet("ref"))
    state.add_edge_pair(mx, t, write, dace.Memlet("B[i]"), internal_connector="out")

    # Test sources
    sources = FindReferenceSources().apply_pass(sdfg, {})
    assert len(sources) == 1  # There is only one SDFG
    sources = sources[0]
    assert len(sources) == 1
    assert sources["ref"] == {dace.Memlet(memlet_string)}

    # Test correctness before pass
    A = np.random.rand(20)
    B = np.random.rand(20)
    ref = (A + 1) if depends_on_iterate else (A[3] + 1)
    sdfg(A=A, B=B)
    assert np.allclose(B, ref)

    # Test reference-to-view - should fail to apply
    result = Pipeline([ReferenceToView()]).apply_pass(sdfg, {})
    if depends_on_iterate:
        assert "ReferenceToView" not in result or not result["ReferenceToView"]
    else:
        assert result["ReferenceToView"] == {"ref"}

    # Test correctness after pass
    if not depends_on_iterate:
        A = np.random.rand(20)
        B = np.random.rand(20)
        ref = (A + 1) if depends_on_iterate else (A[3] + 1)
        sdfg(A=A, B=B)
        assert np.allclose(B, ref)


def test_ref2view_reconnection():
    """
    Tests a regression in which ReferenceToView disconnects an existing weakly-connected state
    and thus creating a race condition.
    """
    sdfg = dace.SDFG("reftest")
    sdfg.add_array("A", [2], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_reference("ref", [1], dace.float64)

    state = sdfg.add_state()
    a2 = state.add_access("A")
    ref = state.add_access("ref")
    b = state.add_access("B")

    t2 = state.add_tasklet("addone", {"inp"}, {"out"}, "out = inp + 1")
    state.add_edge(ref, None, t2, "inp", dace.Memlet("ref[0]"))
    state.add_edge(t2, "out", b, None, dace.Memlet("B[0]"))
    state.add_edge(a2, None, ref, "set", dace.Memlet("A[1]"))

    t1 = state.add_tasklet("addone", {"inp"}, {"out"}, "out = inp + 1")
    a1 = state.add_access("A")
    state.add_edge(a1, None, t1, "inp", dace.Memlet("A[1]"))
    state.add_edge(t1, "out", a2, None, dace.Memlet("A[1]"))

    # Test correctness before pass
    A = np.random.rand(2)
    B = np.random.rand(1)
    ref = A[1] + 2
    sdfg(A=A, B=B)
    assert np.allclose(B, ref)

    # Test reference-to-view
    result = Pipeline([ReferenceToView()]).apply_pass(sdfg, {})
    assert result["ReferenceToView"] == {"ref"}

    # Pass should not break order
    assert len(list(nx.weakly_connected_components(state.nx))) == 1

    # Test correctness after pass
    ref = A[1] + 2
    sdfg(A=A, B=B)
    assert np.allclose(B, ref)


def _add_reference_set(state: dace.SDFGState, source: dace.nodes.AccessNode, name: str, memlet: str):
    reference = state.add_access(name)
    reference.add_in_connector("set")
    state.add_edge(source, None, reference, "set", dace.Memlet(memlet))
    return reference


@pytest.mark.parametrize("separate", (False, True))
def test_consecutive_reference_sets(separate):
    """A tasklet sets a reference, from which another reference is set in the same state."""
    sdfg = dace.SDFG(f"consecutive_reference_sets_{separate}")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [20], dace.float64)
    sdfg.add_reference("ref1", [10], dace.float64)
    sdfg.add_reference("ref2", [5], dace.float64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("set_reference", {"b"}, {"r1"}, "r1 = b + 5")
    ref1 = state.add_access("ref1")
    ref1.add_in_connector("set")
    state.add_edge(state.add_read("B"), None, tasklet, "b", dace.Memlet("B[0:20]"))
    state.add_edge(tasklet, "r1", ref1, "set", dace.Memlet("ref1[0:10]"))
    ref2 = _add_reference_set(state, ref1, "ref2", "ref1[1:6]")
    state.add_edge(ref2, None, state.add_write("A"), None, dace.Memlet(data="ref2", subset="1", other_subset="7"))
    if separate:
        assert SeparateRefsets().apply_pass(sdfg, {}) == {"ref1", "ref2"}
        assert sdfg.number_of_nodes() == 3
        assert SeparateRefsets().apply_pass(sdfg, {}) is None
        sdfg.validate()
    A, B = np.random.rand(20), np.random.rand(20)
    sdfg(A=A, B=B)
    assert A[7] == B[7]


@pytest.mark.parametrize("separate", (False, True))
@pytest.mark.parametrize("use", ("read", "write", "dependency"))
def test_view_of_later_access_node(use, separate):
    """The view belongs to another access node of the reference than the one at which the reference is set."""
    sdfg = dace.SDFG(f"view_of_later_access_node_{use}_{separate}")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [20], dace.float64)
    sdfg.add_reference("ref", [20], dace.float64)
    sdfg.add_view("view", [20], dace.float64)
    state = sdfg.add_state()
    ref = _add_reference_set(state, state.add_read("A"), "ref", "A[0:20]")
    later, view = state.add_access("ref"), state.add_access("view")
    if use == "dependency":
        tasklet = state.add_tasklet("compute", {}, {"out"}, "out = 7")
        state.add_nedge(ref, tasklet, dace.Memlet())
    else:
        tasklet = state.add_tasklet("compute", {"inp"}, {"out"}, "out = inp + 1")
        state.add_edge(ref, None, tasklet, "inp", dace.Memlet("ref[0]"))
    if use == "read":
        state.add_edge(tasklet, "out", later, None, dace.Memlet("ref[3]"))
        state.add_edge(later, None, view, "views", dace.Memlet("ref[0:20]"))
        state.add_nedge(view, state.add_write("B"), dace.Memlet("view[0:20]"))
    else:
        state.add_edge(tasklet, "out", view, None, dace.Memlet("view[3]"))
        state.add_edge(view, "views", later, None, dace.Memlet("ref[0:20]"))
    if separate:
        assert SeparateRefsets().apply_pass(sdfg, {}) == {"ref"}
        assert sdfg.number_of_nodes() == 2
        sdfg.validate()
    A, B = np.random.rand(20), np.zeros(20)
    expected = A.copy()
    expected[3] = 7 if use == "dependency" else A[0] + 1
    sdfg(A=A, B=B)
    assert np.array_equal(A, expected)
    if use == "read":
        assert np.array_equal(B, expected)


def test_separate_reference_sets_in_loop():
    """Every iteration sets the reference to another part of the array, which the state before the use has to do."""
    sdfg = dace.SDFG("separate_reference_sets_in_loop")
    sdfg.add_array("A", [4, 5], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    sdfg.add_reference("ref", [5], dace.float64)
    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state(is_start_block=True)
    ref = _add_reference_set(state, state.add_read("A"), "ref", "A[i, 0:5]")
    state.add_nedge(ref, state.add_write("B"), dace.Memlet(data="ref", subset="2", other_subset="i"))
    assert SeparateRefsets().apply_pass(sdfg, {}) == {"ref"}
    assert loop.number_of_nodes() == 2
    sdfg.validate()
    A, B = np.random.rand(4, 5), np.zeros(4)
    sdfg(A=A, B=B)
    assert np.array_equal(B, A[:, 2])


def test_reference_set_that_cannot_be_separated():
    """The reference is set from a view, which has to be in the same state as the tasklet that uses both."""
    sdfg = dace.SDFG("reference_set_that_cannot_be_separated")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_view("view", [20], dace.float64)
    sdfg.add_reference("ref", [10], dace.float64)
    state = sdfg.add_state()
    view = state.add_access("view")
    state.add_edge(state.add_read("A"), None, view, "views", dace.Memlet("A[0:20]"))
    ref = _add_reference_set(state, view, "ref", "view[5:15]")
    tasklet = state.add_tasklet("add", {"first", "second"}, {"out"}, "out = first + second")
    state.add_edge(view, None, tasklet, "first", dace.Memlet("view[1]"))
    state.add_edge(ref, None, tasklet, "second", dace.Memlet("ref[2]"))
    state.add_edge(tasklet, "out", state.add_write("B"), None, dace.Memlet("B[0]"))
    assert SeparateRefsets().apply_pass(sdfg, {}) is None
    assert sdfg.number_of_nodes() == 1
    A, B = np.random.rand(20), np.zeros(1)
    sdfg(A=A, B=B)
    assert B[0] == A[1] + A[7]


@pytest.mark.parametrize("set_by_tasklet", (False, True))
@pytest.mark.parametrize("num_views", (1, 2))
def test_view_of_reference_in_the_same_state(set_by_tasklet, num_views):
    """The view has to use the address to which the reference is set, and not the one from the start of the state."""
    sdfg = dace.SDFG(f"view_of_reference_{set_by_tasklet}_{num_views}")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [5], dace.float64)
    sdfg.add_reference("ref", [4, 5], dace.float64)
    state = sdfg.add_state()
    if set_by_tasklet:
        tasklet = state.add_tasklet("set_reference", {"a"}, {"r"}, "r = a")
        ref = state.add_access("ref")
        ref.add_in_connector("set")
        state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[0:20]"))
        state.add_edge(tasklet, "r", ref, "set", dace.Memlet("ref[0:4, 0:5]"))
    else:
        ref = _add_reference_set(state, state.add_read("A"), "ref", "A[0:20]")
    viewed = ref
    for i in range(num_views):
        sdfg.add_view(f"view{i}", [20], dace.float64)
        view = state.add_access(f"view{i}")
        memlet = dace.Memlet("ref[0:4, 0:5]" if i == 0 else f"view{i - 1}[0:20]")
        state.add_edge(viewed, None, view, "views", memlet)
        viewed = view
    memlet = dace.Memlet(data=viewed.data, subset="5:10", other_subset="0:5")
    state.add_edge(viewed, None, state.add_write("B"), None, memlet)
    A, B = np.random.rand(20), np.zeros(5)
    sdfg(A=A, B=B)
    assert np.array_equal(B, A[5:10])


@pytest.mark.parametrize("through", ("reference", "view", "tasklet"))
def test_referenced_data_stays_allocated(through):
    """A transient is only accessed in the first state, but a reference to it is used in another one."""
    sdfg = dace.SDFG(f"referenced_data_stays_allocated_{through}")
    N = dace.symbol("N")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_transient("tmp", [N], dace.float64, storage=dace.StorageType.CPU_Heap)
    sdfg.add_reference("ref", [N], dace.float64)
    first = sdfg.add_state()
    second = sdfg.add_state_after(first)
    tmp = first.add_access("tmp")
    first.add_nedge(first.add_read("A"), tmp, dace.Memlet("A[0:N]"))
    if through == "reference":
        sdfg.add_reference("other", [N], dace.float64)
        source = _add_reference_set(first, tmp, "other", "tmp[0:N]")
        _add_reference_set(first, source, "ref", "other[0:N]")
    elif through == "view":
        sdfg.add_view("view", [N], dace.float64)
        source = first.add_access("view")
        first.add_edge(tmp, None, source, "views", dace.Memlet("tmp[0:N]"))
        _add_reference_set(first, source, "ref", "view[0:N]")
    else:
        tasklet = first.add_tasklet("set_reference", {"a": dace.pointer(dace.float64)}, {"r"}, "r = a")
        ref = first.add_access("ref")
        ref.add_in_connector("set")
        first.add_edge(tmp, None, tasklet, "a", dace.Memlet("tmp[0:N]"))
        first.add_edge(tasklet, "r", ref, "set", dace.Memlet("ref[0:N]"))
    second.add_nedge(second.add_read("ref"), second.add_write("B"), dace.Memlet("ref[0:N]"))

    code = sdfg.generate_code()[0].clean_code
    assert [match.start() for match in re.finditer(r"\bref\b", code)][-1] < code.index("delete_array(tmp")
    A, B = np.random.rand(1000), np.zeros(1000)
    sdfg(A=A, B=B, N=1000)
    assert np.array_equal(A, B)


def test_data_referenced_in_branch_stays_allocated():
    """The referenced transient is only accessed in one branch, and the reference is used after the branches."""
    sdfg = dace.SDFG("data_referenced_in_branch")
    N = dace.symbol("N")
    sdfg.add_symbol("c", dace.int32)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_transient("tmp", [N], dace.float64, storage=dace.StorageType.CPU_Heap)
    sdfg.add_reference("ref", [N], dace.float64)
    conditional = ConditionalBlock("conditional")
    sdfg.add_node(conditional, is_start_block=True)
    copied = ControlFlowRegion("copied", sdfg)
    direct = ControlFlowRegion("direct", sdfg)
    conditional.add_branch(CodeBlock("c > 0"), copied)
    conditional.add_branch(None, direct)
    state = copied.add_state(is_start_block=True)
    tmp = state.add_access("tmp")
    state.add_mapped_tasklet(
        "increment",
        {"i": "0:N"},
        {"x": dace.Memlet("A[i]")},
        "y = x + 1",
        {"y": dace.Memlet("tmp[i]")},
        output_nodes={"tmp": tmp},
        external_edges=True,
    )
    _add_reference_set(state, tmp, "ref", "tmp[0:N]")
    state = direct.add_state(is_start_block=True)
    _add_reference_set(state, state.add_read("A"), "ref", "A[0:N]")
    end = sdfg.add_state_after(conditional)
    end.add_nedge(end.add_read("ref"), end.add_write("B"), dace.Memlet("ref[0:N]"))

    code = sdfg.generate_code()[0].clean_code
    assert [match.start() for match in re.finditer(r"\bref\b", code)][-1] < code.index("delete_array(tmp")
    for c in (0, 1):
        A, B = np.random.rand(1000), np.zeros(1000)
        sdfg(A=A, B=B, N=1000, c=c)
        assert np.array_equal(A + c, B)


@pytest.mark.parametrize("byval", (False, True))
def test_set_reference_in_structure(byval):
    """A member of a structure is a reference that points to other data."""
    members = dict(values=dace.data.Reference.view(dace.float64[20]), factor=dace.float64)
    sdfg = dace.SDFG(f"set_reference_in_structure_{byval}")
    structure = dace.data.Structure(members, name=f"WithReference{byval:d}", transient=True, byval=byval)
    sdfg.add_datadesc("s", structure)
    sdfg.add_array("B", [20], dace.float64)
    sdfg.add_transient("tmp", [20], dace.float64, storage=dace.StorageType.CPU_Heap)
    first = sdfg.add_state()
    second = sdfg.add_state_after(first)
    tmp = first.add_access("tmp")
    tasklet, entry, exit = first.add_mapped_tasklet(
        "init", {"i": "0:20"}, {}, "y = i", {"y": dace.Memlet("tmp[i]")}, output_nodes={"tmp": tmp}, external_edges=True
    )
    _add_reference_set(first, tmp, "s.values", "tmp[0:20]")
    second.add_nedge(second.add_read("s.values"), second.add_write("B"), dace.Memlet("s.values[0:20]"))
    code = sdfg.generate_code()[0].clean_code
    assert ("s.values = " if byval else "s->values = ") in code
    B = np.zeros(20)
    sdfg(B=B)
    assert np.array_equal(B, np.arange(20))


if __name__ == "__main__":
    test_frontend_reference()
    test_type_annotation_reference()
    test_unset_reference()
    test_reference_branch()
    test_reference_sources_pass()
    test_reference_tasklet_assignment()
    test_reference_tasklet_assignment_analysis()
    test_reference_tasklet_assignment_stree()
    test_reference_tasklet_assignment_reftoview()
    test_twostate(False)
    test_twostate(True)
    test_multisubset(False)
    test_multisubset(True)
    test_scoped(False)
    test_scoped(True)
    test_scoped_roundtrip_is_stable()
    test_scoped_empty_memlet(False)
    test_scoped_empty_memlet(True)
    test_reference_neighbors(False)
    test_reference_neighbors(True)
    test_reference_loop_nonfree()
    test_reference_loop_internal_use(False)
    test_reference_loop_internal_use(True)
    test_reference_loop_nonfree_internal_use()
    test_ref2view_refset_in_scope(False, False)
    test_ref2view_refset_in_scope(False, True)
    test_ref2view_refset_in_scope(True, False)
    test_ref2view_refset_in_scope(True, True)
    test_ref2view_reconnection()
    test_modified_symbols_between_control_flow_blocks()
    test_consecutive_reference_sets(False)
    test_consecutive_reference_sets(True)
    for set_by_tasklet in (False, True):
        for num_views in (1, 2):
            test_view_of_reference_in_the_same_state(set_by_tasklet, num_views)
    for through in ("reference", "view", "tasklet"):
        test_referenced_data_stays_allocated(through)
    test_data_referenced_in_branch_stays_allocated()
    test_set_reference_in_structure(False)
    test_set_reference_in_structure(True)
