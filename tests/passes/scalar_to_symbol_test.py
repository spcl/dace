# Copyright 2019-2024 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests the scalar to symbol promotion functionality."""

import numpy as np
import pytest
from sympy import core as sympy_core

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation import interstate as isxf
from dace.transformation.passes import scalar_to_symbol


def test_find_promotable():
    """Find promotable and non-promotable symbols."""

    @dace.program
    def testprog1(A: dace.float32[20, 20], scal: dace.float32):
        tmp = dace.ndarray([20, 20], dtype=dace.float32)
        m = dace.define_local_scalar(dace.float32)
        j = dace.ndarray([1], dtype=dace.int64)
        i = 1
        i = 2
        j[:] = 0
        while j[0] < 5:
            tmp[:] = A + j
            for k in dace.map[0:20]:
                with dace.tasklet:
                    inp << scal
                    out >> m(1, lambda a, b: a + b)
                    out = inp
            j += 1
            i += j

    sdfg: dace.SDFG = testprog1.to_sdfg(simplify=False)
    scalars = scalar_to_symbol.find_promotable_scalars(sdfg)
    assert "i" in scalars
    assert "j" in scalars


def test_promote_simple():
    """Simple promotion with Python tasklets."""

    @dace.program
    def testprog2(A: dace.float64[20, 20]):
        j = 5
        A[:] += j

    sdfg: dace.SDFG = testprog2.to_sdfg(simplify=False)
    assert scalar_to_symbol.find_promotable_scalars(sdfg) == {"j"}
    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    sdfg.apply_transformations_repeated(isxf.StateFusion)

    # There should be two states:
    # [empty] --j=5--> [A->MapEntry->Tasklet->MapExit->A]
    assert sdfg.number_of_nodes() == 2
    assert sdfg.source_nodes()[0].number_of_nodes() == 0
    assert sdfg.sink_nodes()[0].number_of_nodes() == 5
    tasklet = next(n for n in sdfg.sink_nodes()[0] if isinstance(n, dace.nodes.Tasklet))
    assert "+ j" in tasklet.code.as_string

    # Program should produce correct result
    A = np.random.rand(20, 20)
    expected = A + 5
    sdfg(A=A)
    assert np.allclose(A, expected)


def test_promote_simple_c():
    """Simple promotion with C++ tasklets."""

    @dace.program
    def testprog3(A: dace.float32[20, 20]):
        i = 0
        j = 0
        k = dace.ndarray([1], dtype=dace.int32)
        with dace.tasklet(dace.Language.CPP):
            jj << j
            """
            ii = jj + 1;
            """
            ii >> i
        with dace.tasklet(dace.Language.CPP):
            jin << j
            """
            int something = (int)jin;
            jout = something + 1;
            """
            jout >> j
        with dace.tasklet(dace.Language.CPP):
            """
            kout[0] = 0;
            """
            kout >> k

    sdfg: dace.SDFG = testprog3.to_sdfg(simplify=False)
    scalars = scalar_to_symbol.find_promotable_scalars(sdfg)
    assert scalars == {"i"}
    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    sdfg.apply_transformations_repeated(isxf.StateFusion)

    # SDFG: [empty] --i=0--> [Tasklet->j] --i=j+1--> [j->Tasklet->j, Tasklet->k]
    assert sdfg.number_of_nodes() == 3
    src_state = sdfg.source_nodes()[0]
    sink_state = sdfg.sink_nodes()[0]
    middle_state = next(s for s in sdfg.nodes() if s not in [src_state, sink_state])
    assert src_state.number_of_nodes() == 0
    assert middle_state.number_of_nodes() == 2
    assert sink_state.number_of_nodes() == 5


def test_promote_disconnect():
    """Promotion that disconnects tasklet from map."""

    @dace.program
    def testprog4(A: dace.float64[20, 20]):
        j = 5
        A[:] = j

    sdfg: dace.SDFG = testprog4.to_sdfg(simplify=False)
    assert scalar_to_symbol.find_promotable_scalars(sdfg) == {"j"}
    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    sdfg.apply_transformations_repeated(isxf.StateFusion)

    # There should be two states:
    # [empty] --j=5--> [MapEntry->Tasklet->MapExit->A]
    assert sdfg.number_of_nodes() == 2
    assert sdfg.source_nodes()[0].number_of_nodes() == 0
    assert sdfg.sink_nodes()[0].number_of_nodes() == 4

    # Program should produce correct result
    A = np.random.rand(20, 20)
    expected = np.zeros_like(A)
    expected[:] = 5
    sdfg(A=A)
    assert np.allclose(A, expected)


def test_promote_copy():
    """Promotion that has a connection to an array and to another symbol."""
    # Create SDFG
    sdfg = dace.SDFG("testprog5")
    sdfg.add_array("A", [20, 20], dace.float64)
    sdfg.add_transient("i", [1], dace.int32)
    sdfg.add_transient("j", [1], dace.int32)
    state = sdfg.add_state()
    state.add_edge(
        state.add_tasklet("seti", {}, {"out"}, "out = 0"), "out", state.add_write("i"), None, dace.Memlet("i")
    )
    state = sdfg.add_state_after(state)
    state.add_edge(
        state.add_tasklet("setj", {}, {"out"}, "out = 5"), "out", state.add_write("j"), None, dace.Memlet("j")
    )
    state = sdfg.add_state_after(state)
    state.add_nedge(state.add_read("j"), state.add_write("i"), dace.Memlet("i"))
    state = sdfg.add_state_after(state)
    state.add_nedge(state.add_read("i"), state.add_write("A"), dace.Memlet("A[5, 5]"))

    assert scalar_to_symbol.find_promotable_scalars(sdfg) == {"i", "j"}
    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    sdfg.apply_transformations_repeated(isxf.StateFusion)

    # There should be two states:
    # [empty] --i=0,j=5--> [empty] --j=i--> [Tasklet->A]
    assert sdfg.number_of_nodes() == 3
    src_state = sdfg.source_nodes()[0]
    sink_state = sdfg.sink_nodes()[0]
    middle_state = next(s for s in sdfg.nodes() if s not in [src_state, sink_state])
    assert src_state.number_of_nodes() == 0
    assert middle_state.number_of_nodes() == 0
    assert sink_state.number_of_nodes() == 2

    # Program should produce correct result
    A = np.random.rand(20, 20)
    expected = np.copy(A)
    expected[5, 5] = 5.0
    sdfg(A=A)
    assert np.allclose(A, expected)


def test_promote_array_assignment():
    """Simple promotion with array assignment."""

    @dace.program
    def testprog6(A: dace.float64[20, 20]):
        j = A[1, 1]
        if j >= 0.0:
            A[:] += j

    sdfg: dace.SDFG = testprog6.to_sdfg(simplify=False)
    assert scalar_to_symbol.find_promotable_scalars(sdfg) == {"j"}
    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    sdfg.apply_transformations_repeated([isxf.StateFusion, isxf.BlockFusion])

    # There should be 2 states:
    # [empty] --j=A[1, 1]--> [Conditional]
    assert sdfg.number_of_nodes() == 2
    # The conditional should contain one branch, with one state, with a single map from A->A inside of it.
    cond = None
    for n in sdfg.nodes():
        if isinstance(n, ConditionalBlock):
            cond = n
            break
    assert cond is not None
    assert len(cond.branches) == 1
    assert len(cond.branches[0][1].nodes()) == 1
    assert len(cond.branches[0][1].nodes()[0].nodes()) == 5

    # Program should produce correct result
    A = np.random.rand(20, 20)
    expected = A + A[1, 1]
    sdfg(A=A)
    assert np.allclose(A, expected)


def test_promote_array_assignment_tasklet():
    """Simple promotion with array assignment."""

    @dace.program
    def testprog7(A: dace.float64[20, 20]):
        j = dace.define_local_scalar(dace.int64)
        with dace.tasklet:
            inp << A[1, 1]
            out >> j
            out = inp
        A[:] += j

    sdfg: dace.SDFG = testprog7.to_sdfg(simplify=False)
    assert scalar_to_symbol.find_promotable_scalars(sdfg) == {"j"}
    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    sdfg.apply_transformations_repeated(isxf.StateFusion)

    # There should be two states:
    # [empty] --j=A[1, 1]--> [A->MapEntry->Tasklet->MapExit->A]
    assert sdfg.number_of_nodes() == 2
    assert sdfg.source_nodes()[0].number_of_nodes() == 0
    assert sdfg.sink_nodes()[0].number_of_nodes() == 5

    # Program should produce correct result
    A = np.random.rand(20, 20)
    expected = A + int(A[1, 1])
    sdfg(A=A)
    assert np.allclose(A, expected)


def test_promote_loop():
    """Loop promotion."""
    N = dace.symbol("N")

    @dace.program
    def testprog8(A: dace.float32[20, 20]):
        i = dace.ndarray([1], dtype=dace.int32)
        i = 0
        while i < N:
            A += i
            i += 2

    sdfg: dace.SDFG = testprog8.to_sdfg(simplify=False)
    assert "i" in scalar_to_symbol.find_promotable_scalars(sdfg)
    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    sdfg.simplify()
    assert any(isinstance(n, LoopRegion) for n in sdfg.nodes())


def test_promote_loops():
    """Nested loops."""
    N = dace.symbol("N")

    @dace.program
    def testprog9(A: dace.float32[20, 20]):
        i = 0
        while i < N:
            A += i
            for j in range(5):
                k = 0
                while k < N / 2:
                    A += k
                    k += 1
            i += 2

    sdfg: dace.SDFG = testprog9.to_sdfg(simplify=False)
    scalars = scalar_to_symbol.find_promotable_scalars(sdfg)
    assert "i" in scalars
    assert "k" in scalars
    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    sdfg.simplify()
    assert any(isinstance(n, LoopRegion) for n in sdfg.nodes())


def test_promote_indirection():
    """Indirect access in promotion."""

    @dace.program
    def testprog10(A: dace.float64[2, 3, 4, 5], B: dace.float64[4]):
        i = 2
        j = 1
        k = 0

        # Complex numpy expression with double indirection
        B[:] = A[:, i, :, j][k, :]

        # Include tasklet with more than one statement (one with indirection
        # and one without) and two outputs.
        for m in dace.map[0:2]:
            with dace.tasklet:
                a << A(1)[:]
                ii << i
                b1in << B[m]
                b2in << B[m + 2]

                c = a[0, 0, 0, ii]
                b1 = c + 1
                b2 = b2in + 1

                b1 >> B[m]
                b2 >> B[m + 2]

    sdfg: dace.SDFG = testprog10.to_sdfg(simplify=False)
    assert scalar_to_symbol.find_promotable_scalars(sdfg) == {"i", "j", "k"}
    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    for cursdfg in sdfg.all_sdfgs_recursive():
        scalar_to_symbol.remove_symbol_indirection(cursdfg)
    sdfg.simplify()

    assert sdfg.number_of_nodes() == 1
    assert all(
        e.data.subset.num_elements() == 1
        for e in sdfg.node(0).edges()
        if isinstance(e.src, dace.nodes.Tasklet) or isinstance(e.dst, dace.nodes.Tasklet)
    )

    # Check result
    A = np.random.rand(2, 3, 4, 5)
    B = np.random.rand(4)
    expected = np.copy(A[0, 2, :, 1])
    expected[0:2] = A[0, 0, 0, 2] + 1
    expected[2:4] += 1

    sdfg(A=A, B=B)

    assert np.allclose(B, expected)


def test_promote_output_indirection():
    """Indirect output access in promotion."""

    @dace.program
    def testprog11(A: dace.float64[10]):
        i = 2
        with dace.tasklet:
            ii << i
            a >> A(2)[:]
            a[ii] = ii
            a[ii + 1] = ii + 1

    sdfg: dace.SDFG = testprog11.to_sdfg(simplify=False)
    assert scalar_to_symbol.find_promotable_scalars(sdfg) == {"i"}
    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    sdfg.simplify()

    assert sdfg.number_of_nodes() == 1

    # Check result
    A = np.random.rand(10)
    expected = np.copy(A)
    expected[2] = 2
    expected[3] = 3
    sdfg(A=A)

    assert np.allclose(A, expected)


def test_promote_indirection_c():
    """Indirect access in promotion with C++ tasklets."""

    @dace.program
    def testprog12(A: dace.float64[10]):
        i = 2
        with dace.tasklet(dace.Language.CPP):
            ii << i
            a << A(1)[:]
            aout >> A(2)[:]
            """
            aout[ii] = a[ii + 1];
            aout[ii + 1] = ii + 1;
            """

    sdfg: dace.SDFG = testprog12.to_sdfg(simplify=False)
    assert scalar_to_symbol.find_promotable_scalars(sdfg) == {"i"}
    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    assert all("i" in e.data.free_symbols for e in sdfg.sink_nodes()[0].edges())

    sdfg.simplify()
    assert sdfg.number_of_nodes() == 1

    # Check result
    A = np.random.rand(10)
    expected = np.copy(A)
    expected[2] = A[3]
    expected[3] = 3
    sdfg(A=A)

    assert np.allclose(A, expected)


def test_promote_indirection_impossible():
    """Indirect access that cannot be promoted."""

    @dace.program
    def testprog13(A: dace.float64[20, 20], scal: dace.int32):
        i = 2
        with dace.tasklet:
            ii << i
            s << scal
            a << A(1)[:, :]
            out >> A(1)[:, :]
            out[ii, s] = a[s, ii]

    sdfg: dace.SDFG = testprog13.to_sdfg(simplify=False)
    assert scalar_to_symbol.find_promotable_scalars(sdfg) == {"i"}
    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    sdfg.simplify()

    # [A,scal->Tasklet->A]
    assert sdfg.number_of_nodes() == 1
    assert sdfg.sink_nodes()[0].number_of_nodes() == 4

    A = np.random.rand(20, 20)
    expected = np.copy(A)
    expected[2, 1] = expected[1, 2]
    sdfg(A=A, scal=1)

    assert np.allclose(A, expected)


@pytest.mark.parametrize("with_subscript", [False, True])
def test_nested_promotion_connector(with_subscript):
    # Construct SDFG
    postfix = "a"
    if with_subscript:
        postfix = "b"
    sdfg = dace.SDFG(f"testprog14{postfix}")
    sdfg.add_array("A", [20, 20], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_transient("scal", [1], dace.int32)
    initstate = sdfg.add_state()
    initstate.add_edge(
        initstate.add_tasklet("do", {}, {"out"}, "out = 5"),
        "out",
        initstate.add_write("scal"),
        None,
        dace.Memlet("scal"),
    )
    state = sdfg.add_state_after(initstate)

    nsdfg = dace.SDFG("nested")
    nsdfg.add_array("a", [20, 20], dace.float64)
    nsdfg.add_array("b", [1], dace.float64)
    nsdfg.add_array("s", [1], dace.int32)
    nsdfg.add_symbol("s2", dace.int32)
    nstate1 = nsdfg.add_state()
    nstate2 = nsdfg.add_state()
    nsdfg.add_edge(nstate1, nstate2, dace.InterstateEdge(assignments=dict(s2="s[0]" if with_subscript else "s")))
    a = nstate2.add_read("a")
    t = nstate2.add_tasklet("do", {"inp"}, {"out"}, "out = inp")
    b = nstate2.add_write("b")
    nstate2.add_edge(a, None, t, "inp", dace.Memlet("a[s2, s2 + 1]"))
    nstate2.add_edge(t, "out", b, None, dace.Memlet("b[0]"))

    nnode = state.add_nested_sdfg(nsdfg, {"a", "s"}, {"b"})
    aouter = state.add_read("A")
    souter = state.add_read("scal")
    bouter = state.add_write("B")
    state.add_edge(aouter, None, nnode, "a", dace.Memlet("A"))
    state.add_edge(souter, None, nnode, "s", dace.Memlet("scal"))
    state.add_edge(nnode, "b", bouter, None, dace.Memlet("B"))
    #######################################################

    # Promotion
    assert scalar_to_symbol.find_promotable_scalars(sdfg) == {"scal"}
    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    sdfg.simplify()

    assert sdfg.number_of_nodes() == 1
    assert sdfg.node(0).number_of_nodes() == 3
    assert not any(isinstance(n, dace.nodes.NestedSDFG) for n in sdfg.node(0))

    # Correctness
    A = np.random.rand(20, 20)
    B = np.random.rand(1)
    sdfg(A=A, B=B)
    assert B[0] == A[5, 6]


@pytest.mark.parametrize("language", [dace.Language.CPP, dace.Language.Python])
def test_indirection_with_reindex(language):

    N = dace.symbol("N")
    S = dace.symbol("S")

    sdfg = dace.SDFG("test_indirection_with_reindex")
    sdfg.add_array("A", shape=[N], dtype=dace.float32, transient=False)
    sdfg.add_array("index_0", shape=[1], dtype=dace.int32, transient=True)
    sdfg.add_array("index_1", shape=[1], dtype=dace.int32, transient=True)
    sdfg.add_array("index_2", shape=[1], dtype=dace.int32, transient=True)
    sdfg.add_array("out", shape=[N], dtype=dace.float32, transient=False)
    sdfg.add_symbol("S", S.dtype)

    state_init1 = sdfg.add_state()
    state_init2 = sdfg.add_state()
    state_init3 = sdfg.add_state()
    state_compute = sdfg.add_state()

    sdfg.add_edge(state_init1, state_init2, dace.InterstateEdge())
    sdfg.add_edge(state_init2, state_init3, dace.InterstateEdge())
    sdfg.add_edge(state_init3, state_compute, dace.InterstateEdge())

    tasklet1 = state_init1.add_tasklet(
        name="init1", inputs=[], outputs=["out"], code="out = 1;", language=dace.Language.CPP
    )
    tasklet2 = state_init2.add_tasklet(
        name="init2", inputs=[], outputs=["out"], code="out = 2;", language=dace.Language.CPP
    )
    tasklet3 = state_init3.add_tasklet(
        name="init3", inputs=[], outputs=["out"], code="out = 3;", language=dace.Language.CPP
    )

    dst = state_init1.add_write("index_0")
    memlet = dace.Memlet(expr="index_0", subset="0")
    state_init1.add_memlet_path(tasklet1, dst, src_conn="out", memlet=memlet)

    dst = state_init2.add_write("index_1")
    memlet = dace.Memlet(expr="index_1", subset="0")
    state_init2.add_memlet_path(tasklet2, dst, src_conn="out", memlet=memlet)

    dst = state_init3.add_write("index_2")
    memlet = dace.Memlet(expr="index_2", subset="0")
    state_init3.add_memlet_path(tasklet3, dst, src_conn="out", memlet=memlet)

    semicolon = ";" if language == dace.Language.CPP else ""
    tasklet = state_compute.add_tasklet(
        name="add",
        inputs=["_A", "_index_0", "_index_1", "_index_2"],
        outputs=["_out"],
        code=f"_out[_index_2] = _A[_index_0] + _A[_index_1]{semicolon}",
        language=language,
    )

    src = state_compute.add_read("A")
    memlet = dace.Memlet(expr="A", subset="S:N")
    state_compute.add_memlet_path(src, tasklet, dst_conn="_A", memlet=memlet)

    src = state_compute.add_read("index_0")
    memlet = dace.Memlet(expr="index_0", subset="0")
    state_compute.add_memlet_path(src, tasklet, dst_conn="_index_0", memlet=memlet)

    src = state_compute.add_read("index_1")
    memlet = dace.Memlet(expr="index_1", subset="0")
    state_compute.add_memlet_path(src, tasklet, dst_conn="_index_1", memlet=memlet)

    src = state_compute.add_read("index_2")
    memlet = dace.Memlet(expr="index_2", subset="0")
    state_compute.add_memlet_path(src, tasklet, dst_conn="_index_2", memlet=memlet)

    dst = state_compute.add_write("out")
    memlet = dace.Memlet(expr="out", subset="S:N")
    state_compute.add_memlet_path(tasklet, dst, src_conn="_out", memlet=memlet)

    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    sdfg.simplify()

    A = np.array(list(range(10)), dtype=np.float32)
    out = np.zeros((10,), dtype=np.float32)
    sdfg(A=A, out=out, N=10, S=5)

    assert np.allclose(A[6] + A[7], out[8])


def test_multiple_boolop():

    @dace.program
    def tester():
        a = 1
        b = 0
        c = 1
        if a and b and c:
            return 1
        else:
            return 0

    sdfg = tester.to_sdfg(simplify=False)
    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    sdfg.validate()

    assert tester() == 0


def test_multidim_cpp():
    sdfg = dace.SDFG("tester")
    sdfg.add_array("A", [20, 10], dace.float64)
    sdfg.add_scalar("sz1", dace.int32, transient=True)
    sdfg.add_scalar("sz2", dace.int32, transient=True)
    sdfg.add_scalar("ind1", dace.int32, transient=True)
    sdfg.add_scalar("ind2", dace.int32, transient=True)

    state = sdfg.add_state()
    state.add_edge(
        state.add_tasklet("s1", {}, {"o"}, "o = 20;", language=dace.Language.CPP),
        "o",
        state.add_write("sz1"),
        None,
        dace.Memlet("sz1"),
    )
    state.add_edge(
        state.add_tasklet("s2", {}, {"o"}, "o = 10;", language=dace.Language.CPP),
        "o",
        state.add_write("sz2"),
        None,
        dace.Memlet("sz2"),
    )

    state = sdfg.add_state_after(state)
    t1 = state.add_tasklet("w1", {"i"}, {"o"}, "o = i - 5;", language=dace.Language.CPP)
    t2 = state.add_tasklet("w2", {"i"}, {"o"}, "o = i - 3;", language=dace.Language.CPP)
    state.add_edge(state.add_read("sz1"), None, t1, "i", dace.Memlet("sz1"))
    state.add_edge(state.add_read("sz2"), None, t2, "i", dace.Memlet("sz2"))
    state.add_edge(t1, "o", state.add_write("ind1"), None, dace.Memlet("ind1"))
    state.add_edge(t2, "o", state.add_write("ind2"), None, dace.Memlet("ind2"))

    state = sdfg.add_state_after(state)
    t3 = state.add_tasklet("warr", {"i1", "i2"}, {"arr"}, "arr[i1][i2] = 1.0;", language=dace.Language.CPP)
    state.add_edge(state.add_read("ind1"), None, t3, "i1", dace.Memlet("ind1"))
    state.add_edge(state.add_read("ind2"), None, t3, "i2", dace.Memlet("ind2"))
    state.add_edge(t3, "arr", state.add_write("A"), None, dace.Memlet("A"))

    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    new_edge = sdfg.sink_nodes()[0].edges()[0]

    assert new_edge.data.data == "A"
    assert str(new_edge.data.subset) == "ind1, ind2"


def test_dynamic_mapind():

    @dace.program
    def prog(inp: dace.int32[4, 2], out: dace.float64[5, 5]):
        A = np.zeros((5, 5))
        E = inp.shape[1]

        for e in dace.map[0:E]:
            with dace.tasklet:
                # Multiple edges are allowed.
                a << inp[0, e]
                b << inp[1, e]
                o[a, b] = 1
                o >> A(-1, lambda a, b: a + b)

        out[:] = A

    sdfg = prog.to_sdfg(simplify=False)
    promoted = scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    range_end = None
    for n, _ in sdfg.all_nodes_recursive():
        if isinstance(n, dace.nodes.MapEntry):
            range_end = n.map.range[0][1]
            break
    assert range_end == 4
    assert len(promoted) >= 1
    sdfg.compile()


@pytest.mark.parametrize("compile_time_evaluatable", (False, True))
def test_ternary_expression(compile_time_evaluatable):
    sdfg = dace.SDFG("tester")
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_symbol("M", dace.int32)
    sdfg.add_scalar("a", dace.int32, transient=True)
    state = sdfg.add_state()

    if compile_time_evaluatable:
        expr = "1 if N > N else 2"
    else:
        expr = "1 if N > M else 2"

    # Test that symbolic conversion works
    symexpr = dace.symbolic.pystr_to_symbolic(expr)
    if compile_time_evaluatable:
        assert symexpr == 2

    t = state.add_tasklet("doit", {}, {"out"}, f"out = {expr}")
    state.add_edge(t, "out", state.add_access("a"), None, dace.Memlet("a[0]"))

    promoted = scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    assert promoted == {"a"}
    sdfg.compile()


def test_double_index_bug():

    sdfg = dace.SDFG("test_")
    state = sdfg.add_state()

    sdfg.add_array("A", shape=(10,), dtype=dace.float64)
    sdfg.add_array("table", shape=(10, 2), dtype=dace.int64)
    sdfg.add_array("B", shape=(10,), dtype=dace.float64)
    sdfg.add_scalar("idx", dace.int64, transient=True)
    idx_node = state.add_access("idx")
    set_tlet = state.add_tasklet("set_idx", code="_idx=0", inputs={}, outputs={"_idx"})
    state.add_mapped_tasklet(
        "map",
        map_ranges={"i": "0:10"},
        inputs={
            "inp": dace.Memlet("A[0:10]"),
            "_idx": dace.Memlet("idx[0]"),
            "indices": dace.Memlet("table[0:10, 0:2]"),
        },
        code="out = inp[indices[i,_idx]]",
        outputs={"out": dace.Memlet("B[i]")},
        external_edges=True,
        input_nodes={"idx": idx_node},
    )

    state.add_edge(set_tlet, "_idx", idx_node, None, dace.Memlet("idx[0]"))

    sdfg.simplify()

    # Check that `indices` (which is an array) is not used in a memlet subset
    for state in sdfg.states():
        for memlet in state.edges():
            subset = memlet.data.subset
            if not isinstance(subset, dace.subsets.Range):
                continue
            for range in subset.ranges:
                for part in range:
                    for sympy_node in sympy_core.preorder_traversal(part):
                        assert getattr(sympy_node, "name", None) != "indices"


def test_reversed_order():
    """
    Tests a failure reported in issue #1727.
    """
    sdfg = dace.SDFG("tester")
    sdfg.add_array("inputs", [1], dace.int32)
    sdfg.add_transient("a", [1], dace.int32)
    sdfg.add_transient("b", [1], dace.int32)
    sdfg.add_array("output", [1], dace.int32)
    initstate = sdfg.add_state()
    state = sdfg.add_state_after(initstate)
    finistate = sdfg.add_state_after(state)

    # Note the order here
    w = state.add_write("b")
    t = state.add_tasklet("assign", {"inp"}, {"out"}, "out = inp")
    r = state.add_read("a")
    state.add_edge(t, "out", w, None, dace.Memlet("b"))
    state.add_edge(r, None, t, "inp", dace.Memlet("a"))

    initstate.add_nedge(initstate.add_read("inputs"), initstate.add_write("a"), dace.Memlet("inputs"))
    finistate.add_nedge(finistate.add_read("b"), finistate.add_write("output"), dace.Memlet("output"))

    sdfg.validate()
    promoted = scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    assert promoted == {"a", "b"}
    sdfg.compile()


@pytest.mark.parametrize("memlet_volume_n", (False, True))
def test_scalar_index_regression(memlet_volume_n):
    """
    Tests a reported failure with an invalid promotion of a scalar index.
    """
    N = dace.symbol("N")
    volume = 1 if not memlet_volume_n else N
    sdfg = dace.SDFG("tester")
    sdfg.add_array("A", [10, 10, N], dace.float64)
    sdfg.add_scalar("scal", dace.int64)
    sdfg.add_scalar("tmp", dace.int64, transient=True)

    init_state = sdfg.add_state()
    t = init_state.add_tasklet("set", {}, {"t"}, "t = 1")
    w = init_state.add_write("tmp")
    init_state.add_edge(t, "t", w, None, dace.Memlet("tmp"))

    state = sdfg.add_state_after(init_state)
    r = state.add_read("scal")
    rt = state.add_read("tmp")
    t = state.add_tasklet("setone", {"s", "t"}, {"a"}, "a[s + t] = -1")
    w = state.add_write("A")
    state.add_edge(rt, None, t, "t", dace.Memlet("tmp"))
    state.add_edge(r, None, t, "s", dace.Memlet("scal"))
    state.add_edge(t, "a", w, None, dace.Memlet(data="A", subset="0, 0, 0:N", volume=volume))

    sdfg.validate()
    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})

    a = np.random.rand(10, 10, 20)
    scal = np.int64(5)
    ref = np.copy(a)
    ref[0, 0, scal + 1] = -1
    sdfg(A=a, scal=scal, N=20)
    assert np.allclose(a, ref)


def _cast_tasklet_sdfg(code: str, input_dtype: dace.typeclass) -> dace.SDFG:
    """An SDFG computing a transient scalar ``res`` with the given tasklet, from an ``int32`` symbol ``i`` and a
    transient scalar ``inp`` of the given type, and then using ``res`` to index an array."""
    sdfg = dace.SDFG("cast_tasklet")
    sdfg.add_symbol("i", dace.int32)
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_scalar("inp", input_dtype, transient=True)
    sdfg.add_scalar("res", dace.int64, transient=True)
    state = sdfg.add_state()
    t = state.add_tasklet("init", {}, {"o"}, "o = 3")
    state.add_edge(t, "o", state.add_write("inp"), None, dace.Memlet("inp"))
    state = sdfg.add_state_after(state)
    t = state.add_tasklet("compute", {"inp"}, {"out"}, code)
    state.add_edge(state.add_read("inp"), None, t, "inp", dace.Memlet("inp"))
    state.add_edge(t, "out", state.add_write("res"), None, dace.Memlet("res"))
    state = sdfg.add_state_after(state)
    state.add_nedge(state.add_read("A"), state.add_write("B"), dace.Memlet("A[res]"))
    return sdfg


@pytest.mark.parametrize("code", ["out = dace.int64(i) - inp", "out = dace.int64(i) - dace.int64(inp)"])
def test_promote_widening_cast(code: str):
    """A lossless cast of a signed integer (as the frontend emits for ``i - inp`` with an ``int32`` symbol ``i`` and
    an ``int64`` scalar) does not prevent promotion, and is dropped from the promoted expression. Casts that keep the
    width do not count towards the one widening cast allowed per expression."""
    sdfg = _cast_tasklet_sdfg(code, dace.int64)
    assert scalar_to_symbol.find_promotable_scalars(sdfg) == {"inp", "res"}
    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    assert "res" in sdfg.symbols
    assignments = {k: v for e in sdfg.all_interstate_edges() for k, v in e.data.assignments.items()}
    assert "dace" not in assignments["res"]
    assert dace.symbolic.pystr_to_symbolic(assignments["res"]) == dace.symbolic.pystr_to_symbolic("i - inp")
    sdfg.validate()

    A = np.random.rand(20)
    B = np.zeros(1)
    sdfg(A=A, B=B, i=7)
    assert B[0] == A[4]


@pytest.mark.parametrize(
    "code, input_dtype",
    [
        ("out = dace.int16(inp) - i", dace.int32),
        ("out = dace.int64(inp) - i", dace.uint32),
        ("out = dace.int64(inp + 1) - i", dace.int32),
        ("out = dace.int64(i) * dace.int64(inp)", dace.int32),
    ],
)
def test_do_not_promote_lossy_cast(code: str, input_dtype: dace.typeclass):
    """Casts that may change their argument's value (narrowing, changing signedness) or cast a compound expression are
    not dropped, so the scalar is not promoted. Neither are two widening casts in one expression, since dropping both
    would evaluate the expression in the narrower type."""
    sdfg = _cast_tasklet_sdfg(code, input_dtype)
    assert "res" not in scalar_to_symbol.find_promotable_scalars(sdfg)


def test_promote_widened_loop_index():
    """An index computed from a narrower loop variable and a wider scalar is promoted into the memlet."""

    @dace.program
    def widened_index(b: dace.float64[32], c: dace.float64[32]):
        idx = int(b[0]) % 3
        for i in range(3, 32):
            b[i] = c[i - idx]

    sdfg = widened_index.to_sdfg(simplify=True)
    c_subsets = [e.data.subset for e, _ in sdfg.all_edges_recursive() if getattr(e.data, "data", None) == "c"]
    assert c_subsets and all("i" in {str(s) for s in subset.free_symbols} for subset in c_subsets)

    b = np.random.rand(32) * 10
    c = np.random.rand(32)
    expected = b.copy()
    idx = int(b[0]) % 3
    expected[3:] = c[3 - idx : 32 - idx]
    sdfg(b=b, c=c)
    assert np.allclose(b, expected)


def test_do_not_promote_viewed_scalar():
    """A scalar that a View points to is not promoted: the View would have nothing to view after the promotion."""
    sdfg = dace.SDFG("viewed_scalar")
    sdfg.add_array("A", [20], dace.int64)
    sdfg.add_array("B", [20], dace.int64)
    sdfg.add_transient("s", [1], dace.int64)
    sdfg.add_view("v", [1], dace.int64)
    state = sdfg.add_state()
    s = state.add_access("s")
    state.add_edge(state.add_tasklet("set", {}, {"out"}, "out = 5"), "out", s, None, dace.Memlet("s[0]"))
    v = state.add_access("v")
    state.add_edge(s, None, v, "views", dace.Memlet("s[0]"))
    me, mx = state.add_map("m", {"i": "0:20"})
    tasklet = state.add_tasklet("add", {"a", "offset"}, {"b"}, "b = a + offset")
    state.add_memlet_path(v, me, tasklet, dst_conn="offset", memlet=dace.Memlet("v[0]"))
    state.add_memlet_path(state.add_read("A"), me, tasklet, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(tasklet, mx, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[i]"))
    sdfg.validate()

    assert "s" not in scalar_to_symbol.find_promotable_scalars(sdfg)
    sdfg.simplify()
    sdfg.validate()
    A = np.arange(20, dtype=np.int64)
    B = np.zeros(20, dtype=np.int64)
    sdfg(A=A, B=B)
    assert np.array_equal(B, A + 5)


def test_do_not_promote_constant_container():
    """
    A one-element compile-time constant container is not promoted: it is never assigned, and the code generator
    resolves its name to the constant array, so a promoted read would compare a pointer instead of the value.
    """
    sdfg = dace.SDFG("constant_container")
    sdfg.add_array("A", [20], dace.int64)
    sdfg.add_array("B", [20], dace.int64)
    _, cdesc = sdfg.add_array("cst", [1], dace.int64, transient=True)
    sdfg.add_constant("cst", np.array([3], dtype=np.int64), cdesc)
    sdfg.add_transient("t", [1], dace.int64)
    state = sdfg.add_state()
    t = state.add_access("t")
    copy = state.add_tasklet("lift", {"inp"}, {"out"}, "out = inp")
    state.add_edge(state.add_read("cst"), None, copy, "inp", dace.Memlet("cst[0]"))
    state.add_edge(copy, "out", t, None, dace.Memlet("t[0]"))
    me, mx = state.add_map("m", {"i": "0:20"})
    tasklet = state.add_tasklet("index", {"a", "idx"}, {"b"}, "b = a + (idx + (3 if idx < 0 else 0))")
    state.add_memlet_path(t, me, tasklet, dst_conn="idx", memlet=dace.Memlet("t[0]"))
    state.add_memlet_path(state.add_read("A"), me, tasklet, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(tasklet, mx, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[i]"))
    sdfg.validate()

    assert "cst" not in scalar_to_symbol.find_promotable_scalars(sdfg)
    sdfg.simplify()
    sdfg.validate()
    A = np.arange(20, dtype=np.int64)
    B = np.zeros(20, dtype=np.int64)
    sdfg(A=A, B=B)
    assert np.array_equal(B, A + 3)


def test_do_not_promote_unwritten_transient():
    """A transient scalar that only an inter-state edge reads has no value to promote."""
    sdfg = dace.SDFG("unwritten_transient")
    sdfg.add_scalar("t", dace.int32, transient=True)
    sdfg.add_array("A", [10], dace.int32)
    first = sdfg.add_state("first")
    second = sdfg.add_state_after(first, "second", assignments={"k": "t + 1"})
    tasklet = second.add_tasklet("set", {}, {"out"}, "out = k")
    second.add_edge(tasklet, "out", second.add_write("A"), None, dace.Memlet("A[0]"))

    assert "t" not in scalar_to_symbol.find_promotable_scalars(sdfg)
    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    assert "t" in sdfg.arrays
    assert "t" not in {str(s) for s in sdfg.free_symbols}


def _guarded_write_and_read_sdfg() -> dace.SDFG:
    """``if a[0] > 0: fac = a[0] * 2`` then ``if a[0] > 0 and fac > 1: out[0] = fac``: the transient is only read on
    the paths that write it, which the symbol analysis cannot see."""
    sdfg = dace.SDFG("guarded_write_and_read")
    sdfg.add_array("a", [1], dace.int32)
    sdfg.add_array("out", [1], dace.int32)
    sdfg.add_scalar("fac", dace.int32, transient=True)

    write = ConditionalBlock("write", sdfg=sdfg)
    write_body = ControlFlowRegion("write_body", sdfg=sdfg, parent=write)
    state = write_body.add_state("compute", is_start_block=True)
    tasklet = state.add_tasklet("double", {"x"}, {"f"}, "f = x * 2")
    state.add_edge(state.add_read("a"), None, tasklet, "x", dace.Memlet("a[0]"))
    state.add_edge(tasklet, "f", state.add_write("fac"), None, dace.Memlet("fac[0]"))
    write.add_branch(CodeBlock("a[0] > 0"), write_body)

    read = ConditionalBlock("read", sdfg=sdfg)
    read_body = ControlFlowRegion("read_body", sdfg=sdfg, parent=read)
    state = read_body.add_state("use", is_start_block=True)
    tasklet = state.add_tasklet("copy", {"f"}, {"o"}, "o = f")
    state.add_edge(state.add_read("fac"), None, tasklet, "f", dace.Memlet("fac[0]"))
    state.add_edge(tasklet, "o", state.add_write("out"), None, dace.Memlet("out[0]"))
    read.add_branch(CodeBlock("a[0] > 0 and fac > 1"), read_body)

    sdfg.add_node(write, is_start_block=True)
    sdfg.add_node(read)
    sdfg.add_edge(write, read, dace.InterstateEdge())
    return sdfg


def test_promoted_transient_stays_out_of_the_signature():
    """Promoting a conditionally written transient must not make it a free symbol the caller has to pass."""
    sdfg = _guarded_write_and_read_sdfg()
    assert "fac" in scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    sdfg.validate()
    assert "fac" not in sdfg.free_symbols
    assert list(sdfg.arglist()) == ["a", "out"]

    for value, expected in ((0, -1), (3, 6)):
        a = np.array([value], dtype=np.int32)
        out = np.array([-1], dtype=np.int32)
        sdfg(a=a, out=out)
        assert out[0] == expected


def test_promoted_indirection_keeps_write_conflict_resolution():
    """An indexed update whose index is a symbol becomes a memlet to the element, which stays a dynamic update."""
    sdfg = dace.SDFG("indexed_update")
    sdfg.add_array("A", [4], dace.int32)
    state = sdfg.add_state()
    me, mx = state.add_map("m", dict(i="0:8"))
    tasklet = state.add_tasklet("update", {}, {"out"}, "out[i % 4] = 1")
    state.add_nedge(me, tasklet, dace.Memlet())
    update = dace.Memlet("A[0:4]", wcr="lambda a, b: a + b")
    update.dynamic = True
    state.add_memlet_path(tasklet, mx, state.add_write("A"), src_conn="out", memlet=update)

    scalar_to_symbol.remove_symbol_indirection(sdfg)
    sdfg.validate()
    (edge,) = state.out_edges(tasklet)
    assert "out" not in tasklet.out_connectors  # The subscript became the memlet's subset
    assert edge.data.wcr is not None and edge.data.dynamic

    A = np.zeros(4, dtype=np.int32)
    sdfg(A=A)
    assert np.array_equal(A, [2, 2, 2, 2])


def test_promoted_scalar_renames_symbolic_uses_in_nested_sdfg():
    """A promoted scalar that a nested SDFG takes as data, and passes by name (in the symbol mapping of an SDFG nested
    further) as a symbol: the mapping refers to the promoted symbol."""
    # Innermost: h[offset + i] = i
    body = dace.SDFG("body")
    body.add_symbol("offset", dace.int64)
    body.add_symbol("i", dace.int64)
    body.add_array("h", [20], dace.int64)
    bstate = body.add_state()
    t = bstate.add_tasklet("store", {}, {"o"}, "o = i")
    bstate.add_edge(t, "o", bstate.add_write("h"), None, dace.Memlet("h[offset + i]"))

    # Middle: takes ``start`` as data, and passes it to the body as its symbol ``offset``
    middle = dace.SDFG("middle")
    middle.add_scalar("start", dace.int64)
    middle.add_array("h", [20], dace.int64)
    mstate = middle.add_state()
    me, mx = mstate.add_map("loop", dict(i="0:3"))
    node = mstate.add_nested_sdfg(body, {}, {"h"}, symbol_mapping={"offset": "start", "i": "i"})
    mstate.add_nedge(me, node, dace.Memlet())
    mstate.add_memlet_path(node, mx, mstate.add_write("h"), src_conn="h", memlet=dace.Memlet("h[start:start + 3]"))

    # Outer: the scalar, promotable and named differently from the middle's connector
    sdfg = dace.SDFG("promote_into_symbol_mapping")
    sdfg.add_array("h", [20], dace.int64)
    sdfg.add_scalar("first", dace.int64, transient=True)
    state = sdfg.add_state()
    t = state.add_tasklet("compute", {}, {"o"}, "o = 8")
    first = state.add_access("first")
    state.add_edge(t, "o", first, None, dace.Memlet("first[0]"))
    node = state.add_nested_sdfg(middle, {"start"}, {"h"})
    state.add_edge(first, None, node, "start", dace.Memlet("first[0]"))
    state.add_edge(node, "h", state.add_write("h"), None, dace.Memlet("h[0:20]"))

    assert scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {}) == {"first"}
    sdfg.validate()
    h = np.zeros(20, np.int64)
    sdfg(h=h)
    assert list(h[8:11]) == [0, 1, 2]


if __name__ == "__main__":
    test_find_promotable()
    test_promote_simple()
    test_promote_simple_c()
    test_promote_disconnect()
    test_promote_copy()
    test_promote_array_assignment()
    test_promote_array_assignment_tasklet()
    test_promote_loop()
    test_promote_loops()
    test_promote_indirection()
    test_promote_indirection_c()
    test_promote_output_indirection()
    test_promote_indirection_impossible()
    test_nested_promotion_connector(False)
    test_nested_promotion_connector(True)
    test_indirection_with_reindex(dace.Language.CPP)
    test_indirection_with_reindex(dace.Language.Python)
    test_multiple_boolop()
    test_multidim_cpp()
    test_dynamic_mapind()
    test_ternary_expression(False)
    test_ternary_expression(True)
    test_double_index_bug()
    test_reversed_order()
    test_scalar_index_regression(False)
    test_scalar_index_regression(True)
    test_promote_widening_cast("out = dace.int64(i) - inp")
    test_promote_widening_cast("out = dace.int64(i) - dace.int64(inp)")
    test_do_not_promote_lossy_cast("out = dace.int16(inp) - i", dace.int32)
    test_do_not_promote_lossy_cast("out = dace.int64(inp) - i", dace.uint32)
    test_do_not_promote_lossy_cast("out = dace.int64(inp + 1) - i", dace.int32)
    test_do_not_promote_lossy_cast("out = dace.int64(i) * dace.int64(inp)", dace.int32)
    test_promote_widened_loop_index()
    test_do_not_promote_viewed_scalar()
    test_do_not_promote_constant_container()
    test_do_not_promote_unwritten_transient()
    test_promoted_transient_stays_out_of_the_signature()
    test_promoted_indirection_keeps_write_conflict_resolution()
    test_promoted_scalar_renames_symbolic_uses_in_nested_sdfg()
