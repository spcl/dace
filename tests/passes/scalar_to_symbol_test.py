# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests the scalar to symbol promotion functionality."""

import re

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


def test_a_register_scalar_copied_from_an_array_in_host_memory_is_promotable():
    """CloudSC's ``iphase_index = iphase[jm]`` inside a nested SDFG: the array is in default storage, the scratch scalar in
    a register, and the host reads both alike."""
    sdfg = dace.SDFG("register_scalar_from_array")
    sdfg.add_array("A", [5], dace.int32)
    sdfg.add_array("B", [1], dace.int32)
    sdfg.add_scalar("s", dace.int32, transient=True, storage=dace.StorageType.Register)
    load = sdfg.add_state("load", is_start_block=True)
    load.add_nedge(load.add_read("A"), load.add_write("s"), dace.Memlet("A[2] -> [0]"))
    use = sdfg.add_state_after(load, "use")
    tasklet = use.add_tasklet("use", {"inp"}, {"out"}, "out = inp + 1")
    use.add_edge(use.add_read("s"), None, tasklet, "inp", dace.Memlet("s[0]"))
    use.add_edge(tasklet, "out", use.add_write("B"), None, dace.Memlet("B[0]"))

    assert "s" in scalar_to_symbol.find_promotable_scalars(sdfg)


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
    """A FLOAT scalar read from an array and used in an inter-state condition
    (``if j >= 0.0``) IS promotable. Scalars that feed an inter-state condition
    are exempt from the integer-only filter: an upstream canon pass symbolicizes
    the condition to reference the scalar, so it must be promoted (float included)
    or code generation emits an undeclared-symbol error. Promotion is
    value-preserving and does not leak the source array into the symbol namespace
    (the interstate assignment ``j = A[1, 1]`` reads a fixed index; ``A`` stays an
    array). The int64 variant (:func:`test_promote_array_assignment_tasklet`) also
    promotes."""

    @dace.program
    def testprog6(A: dace.float64[20, 20]):
        j = A[1, 1]
        if j >= 0.0:
            A[:] += j

    sdfg: dace.SDFG = testprog6.to_sdfg(simplify=False)
    assert "j" in scalar_to_symbol.find_promotable_scalars(sdfg)
    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    assert "A" not in sdfg.symbols, "the source array must not leak into the symbol namespace"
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
    sdfg.add_symbol("S", S.declaration.dtype)

    state_init1 = sdfg.add_state()
    state_init2 = sdfg.add_state()
    state_init3 = sdfg.add_state()
    state_compute = sdfg.add_state()

    sdfg.add_edge(state_init1, state_init2, dace.InterstateEdge())
    sdfg.add_edge(state_init2, state_init3, dace.InterstateEdge())
    sdfg.add_edge(state_init3, state_compute, dace.InterstateEdge())

    tasklet1 = state_init1.add_tasklet(name="init1", inputs=[], outputs=["out"], code="out = 1")
    tasklet2 = state_init2.add_tasklet(name="init2", inputs=[], outputs=["out"], code="out = 2")
    tasklet3 = state_init3.add_tasklet(name="init3", inputs=[], outputs=["out"], code="out = 3")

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


# Reproducer: a Python nested subscript arr[i1][i2] on a 2-D memlet raised IndexError in _get_requested_range
def test_multidim_cpp():
    sdfg = dace.SDFG("tester")
    sdfg.add_array("A", [20, 10], dace.float64)
    sdfg.add_scalar("sz1", dace.int32, transient=True)
    sdfg.add_scalar("sz2", dace.int32, transient=True)
    sdfg.add_scalar("ind1", dace.int32, transient=True)
    sdfg.add_scalar("ind2", dace.int32, transient=True)

    state = sdfg.add_state()
    state.add_edge(
        state.add_tasklet("s1", {}, {"o"}, "o = 20"),
        "o",
        state.add_write("sz1"),
        None,
        dace.Memlet("sz1"),
    )
    state.add_edge(
        state.add_tasklet("s2", {}, {"o"}, "o = 10"),
        "o",
        state.add_write("sz2"),
        None,
        dace.Memlet("sz2"),
    )

    state = sdfg.add_state_after(state)
    t1 = state.add_tasklet("w1", {"i"}, {"o"}, "o = i - 5")
    t2 = state.add_tasklet("w2", {"i"}, {"o"}, "o = i - 3")
    state.add_edge(state.add_read("sz1"), None, t1, "i", dace.Memlet("sz1"))
    state.add_edge(state.add_read("sz2"), None, t2, "i", dace.Memlet("sz2"))
    state.add_edge(t1, "o", state.add_write("ind1"), None, dace.Memlet("ind1"))
    state.add_edge(t2, "o", state.add_write("ind2"), None, dace.Memlet("ind2"))

    state = sdfg.add_state_after(state)
    t3 = state.add_tasklet("warr", {"i1", "i2"}, {"arr"}, "arr[i1][i2] = 1.0")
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


def _whole_statement_cast_sdfg(cast="dace.int64"):
    """A transient scalar written by the WHOLE-statement dtype cast ``s = <cast>(inc)``
    on the symbol ``inc``; ``s`` is read into an interstate symbol downstream so it is
    a promotion candidate."""
    sdfg = dace.SDFG("cast_sdfg")
    sdfg.add_scalar("s", dace.int64, transient=True)
    sdfg.add_symbol("inc", dace.int64)
    sdfg.add_symbol("out_sym", dace.int64)
    st = sdfg.add_state()
    w = st.add_write("s")
    t = st.add_tasklet("t", {}, {"__o"}, f"__o = {cast}(inc)")
    st.add_edge(t, "__o", w, None, dace.Memlet("s[0]"))
    st2 = sdfg.add_state()
    sdfg.add_edge(st, st2, dace.InterstateEdge(assignments={"out_sym": "s"}))
    return sdfg


def _midexpr_cast_sdfg(cast="dace.int64"):
    """A transient scalar written by a MID-EXPRESSION cast ``s = k + <cast>(inc)`` --
    the cast is nested inside a larger expression, NOT the whole statement."""
    sdfg = dace.SDFG("midexpr_cast_sdfg")
    sdfg.add_scalar("s", dace.int64, transient=True)
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_symbol("inc", dace.int64)
    sdfg.add_symbol("out_sym", dace.int64)
    st = sdfg.add_state()
    w = st.add_write("s")
    t = st.add_tasklet("t", {}, {"__o"}, f"__o = k + {cast}(inc)")
    st.add_edge(t, "__o", w, None, dace.Memlet("s[0]"))
    st2 = sdfg.add_state()
    sdfg.add_edge(st, st2, dace.InterstateEdge(assignments={"out_sym": "s"}))
    return sdfg


def test_whole_statement_lossless_int_cast_promotes_and_drops_cast():
    """``s = dace.int64(inc)`` on an ``int64`` symbol keeps the value, so it promotes and the cast is dropped."""
    sdfg = _whole_statement_cast_sdfg("dace.int64")
    assert "s" in scalar_to_symbol.find_promotable_scalars(sdfg)
    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    rhs = next(str(v) for e in sdfg.all_interstate_edges() for kk, v in (e.data.assignments or {}).items() if kk == "s")
    assert rhs == "inc", f"lossless cast not dropped: s := {rhs}"


def test_whole_statement_narrowing_int_cast_not_promoted():
    """``s = dace.int32(inc)`` on an ``int64`` symbol may change the value, so ``s`` stays a scalar."""
    assert "s" not in scalar_to_symbol.find_promotable_scalars(_whole_statement_cast_sdfg("dace.int32"))


def test_midexpression_int_cast_promoted_only_when_lossless():
    """``s = k + dace.int64(inc)`` on ``int64`` symbols is lossless and promotes; ``dace.int16(inc)`` is not."""
    assert "s" in scalar_to_symbol.find_promotable_scalars(_midexpr_cast_sdfg("dace.int64"))
    assert "s" not in scalar_to_symbol.find_promotable_scalars(_midexpr_cast_sdfg("dace.int16"))


def test_whole_statement_float_cast_not_promoted():
    """A whole-statement FLOAT cast ``s = dace.float64(inc)`` is not an integer
    typecast, so it stays blocked (no silent float-truncation promotion)."""
    sdfg = _whole_statement_cast_sdfg("dace.float64")
    assert "s" not in scalar_to_symbol.find_promotable_scalars(sdfg, integers_only=False)


def test_complex_scalar_from_array_not_promotable():
    """A COMPLEX scalar read from a complex array that is NOT itself an
    inter-state condition scalar stays data. Here the guard ``abs(z) < 1`` is
    computed into a bool ``__tmp0`` (the actual condition scalar), so ``z`` is an
    ordinary in-state complex transient: the integer-only filter drops it and it
    is never promoted. (A complex scalar that IS the direct condition scalar --
    e.g. mandelbrot's ``abs(Z[i]) < 2`` guard, exercised in
    :func:`test_abs_complex_guard_compiles_and_runs` -- promotes safely because
    ``Abs`` of a complex yields a real in codegen.) End-to-end: no complex symbol,
    no array-as-symbol leak, bit-exact through canonicalization."""
    Nsym = dace.symbol("Nsym")

    @dace.program
    def cplx_cond(a: dace.complex128[Nsym], out: dace.complex128[Nsym]):
        for i in range(Nsym):
            z = a[i]
            if np.absolute(z) < 1.0:
                out[i] = z * z
            else:
                out[i] = z

    sdfg = cplx_cond.to_sdfg(simplify=False)
    promotable = scalar_to_symbol.find_promotable_scalars(sdfg)
    assert not any(sdfg.arrays[s].dtype.is_complex() for s in promotable), (
        f"a complex scalar must not be promotable; got {promotable}"
    )

    # End-to-end value preservation through canonicalization (no complex symbol,
    # no array-as-symbol leak -> compiles + runs correctly).
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    csdfg = cplx_cond.to_sdfg(simplify=True)
    canonicalize(csdfg, validate=True)
    assert not any(csdfg.arrays.get(s) is None and s == "a" for s in csdfg.symbols), "array 'a' leaked as a symbol"
    n = 12
    rng = np.random.default_rng(0)
    a = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex128)
    ref = np.array([av * av if abs(av) < 1.0 else av for av in a], dtype=np.complex128)
    got = np.zeros(n, np.complex128)
    csdfg(a=a.copy(), out=got, Nsym=n)
    assert np.allclose(got, ref)


def test_mandelbrot2_complex_escape_pattern():
    """The mandelbrot2 escape-iteration pattern: a complex accumulator ``Z``
    updated under ``abs(Z) < horizon`` guards over an iteration loop. The complex
    guard scalar must not be promoted to a symbol (same int_pts fix as
    contour_integral). Canonicalizes, compiles and runs bit-exact vs a
    plain-Python reference."""
    Nsym = dace.symbol("Nsym")

    @dace.program
    def mandel(C: dace.complex128[Nsym], Zout: dace.complex128[Nsym], maxiter: dace.int64):
        Z = np.zeros((Nsym,), dtype=dace.complex128)
        for it in range(maxiter):
            for i in dace.map[0:Nsym]:
                if np.absolute(Z[i]) < 2.0:
                    Z[i] = Z[i] * Z[i] + C[i]
        Zout[:] = Z

    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = mandel.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    # No array (complex ``C`` / ``Z`` / ``Zout``) may leak into the symbol namespace
    # (the ``abs(Z[i]) < 2`` guard scalar must stay complex data, not a symbol).
    assert not ({"C", "Z", "Zout"} & set(sdfg.symbols)), f"an array leaked as a symbol: {set(sdfg.symbols)}"

    n, mit = 8, 10
    rng = np.random.default_rng(1)
    C = (0.5 * rng.standard_normal(n) + 0.5j * rng.standard_normal(n)).astype(np.complex128)
    Zr = np.zeros(n, np.complex128)
    for _ in range(mit):
        for i in range(n):
            if abs(Zr[i]) < 2.0:
                Zr[i] = Zr[i] * Zr[i] + C[i]
    Zout = np.zeros(n, np.complex128)
    sdfg(C=C.copy(), Zout=Zout, maxiter=mit, Nsym=n)
    assert np.allclose(Zout, Zr), f"Z mismatch: {np.abs(Zout - Zr).max():.2e}"


def test_abs_complex_guard_compiles_and_runs():
    """Regression for the ``Abs`` return type: ``abs`` of a COMPLEX value used in
    a guard (``abs(a[i]) < 2``) is a REAL comparison. Promotion folds the guard
    into a data-dependent condition whose generated C++ is
    ``if (Abs(<complex>) < 2.0)``. The runtime ``Abs`` must return the real
    magnitude -- its return type is ``decltype(abs(val))``
    (``dace/runtime/include/dace/pyinterop.h``) -- otherwise the guard is
    ``complex < double`` and g++ rejects it with 'no match for operator<'.
    Canonicalizes, confirms the guard survives as an ``Abs`` comparison, compiles
    (the crux: fails if ``Abs`` returns complex) and runs bit-exact."""
    from dace.codegen import codegen
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    N = dace.symbol("N")

    @dace.program
    def absguard(a: dace.complex128[N], out: dace.complex128[N]):
        for i in dace.map[0:N]:
            if np.absolute(a[i]) < 2.0:
                out[i] = a[i] * a[i]
            else:
                out[i] = a[i]

    sdfg = absguard.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    # The magnitude must reach the comparison as a REAL -- that is the contract ``Abs`` breaks
    # when it returns complex. Two lowerings say it: the guard folded into an interstate
    # condition (``Abs(<complex>) < 2.0`` inline), or the magnitude bound to a real local first
    # (``double m; m = abs(z); if (m < 2.0)``). Assert the property, not one of the two shapes.
    lines = [line.strip() for c in codegen.generate_code(sdfg) for line in c.clean_code.splitlines()]
    inline = any("Abs(" in line and "<" in line for line in lines)
    # ``m = abs(z)`` after ``double m;``, or one declaration ``const double m = abs(z);``
    binds = [re.match(r"(?:(?:const\s+)?(double|float)\s+)?(\w+)\s*=\s*[aA]bs\(", line) for line in lines]
    bound = next((m.group(2) for m in binds if m), None)
    real_typed = bound is not None and (
        any(m.group(1) is not None for m in binds if m and m.group(2) == bound)
        or any(re.match(rf"(double|float)\s+{bound}\s*;", line) for line in lines)
    )
    compared = bound is not None and any(f"{bound} <" in line for line in lines)
    assert inline or (real_typed and compared), (
        f"the complex magnitude must be compared as a real; got bound={bound!r} in:\n" + "\n".join(lines)
    )
    csdfg = sdfg.compile()  # fails to compile if Abs(complex) returns complex

    n = 16
    rng = np.random.default_rng(2)
    a = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex128)
    ref = np.array([av * av if abs(av) < 2.0 else av for av in a], dtype=np.complex128)
    got = np.zeros(n, np.complex128)
    csdfg(a=a.copy(), out=got, N=n)
    assert np.allclose(got, ref), f"mismatch: {np.abs(got - ref).max():.2e}"


def test_non_transient_promotion_is_read_only():
    """A scalar ARGUMENT may become a symbol only while nothing writes it.

    ``transients_only=False`` is what lets a strided gather's stride (TSVC ``s318``'s ``inc``)
    close its induction variable: a read-only argument's value comes from the caller, so the
    symbol is exact. A WRITTEN non-transient is an OUTPUT of the SDFG, and a symbol is not an
    output -- promoting one silently drops the value the caller reads back.
    """

    @dace.program
    def readonly_stride(a: dace.float64[40], out: dace.float64[20], inc: dace.int64):
        for i in range(20):
            out[i] = a[i * inc]

    @dace.program
    def written_result(a: dace.int64[20], total: dace.int64[1]):
        total[0] = a[0] + 1

    ro: dace.SDFG = readonly_stride.to_sdfg(simplify=False)
    assert "inc" not in scalar_to_symbol.find_promotable_scalars(ro)
    assert "inc" in scalar_to_symbol.find_promotable_scalars(ro, transients_only=False)

    wr: dace.SDFG = written_result.to_sdfg(simplify=False)
    assert "total" not in scalar_to_symbol.find_promotable_scalars(wr, transients_only=False)


def test_an_argument_only_a_memlet_subset_names_is_promoted():
    """``a[inc + i]`` reads ``inc`` with no access node of its own: every index is a symbol, so ``inc`` becomes one."""

    @dace.program
    def offset_sum(a: dace.float64[40], inc: dace.int32, out: dace.float64[1]):
        s = 0.0
        for i in range(20):
            s = s + a[inc + i]
        out[0] = s

    sdfg = offset_sum.to_sdfg(simplify=True)
    assert not any(n.data == "inc" for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.AccessNode))

    promoted = scalar_to_symbol.find_promotable_scalars(sdfg, transients_only=False)

    assert "inc" in promoted


def test_index_produced_in_the_same_state_is_not_promotable():
    """A definition whose INDEX the same state is still computing cannot be hoisted out of it.

    Promotion peels the defining subgraph off into a preceding state (``state_fission``), so every
    input it reads has to be ready before that state runs. The index here reaches the read through a
    memlet SUBSET rather than a data edge -- ``ya[idx, 0]`` records no read edge for ``idx`` -- so
    the degree tests over the tasklet's input edges never see the dependence. Promoting anyway put
    the read in front of the map that writes ``idx``, and rayleigh_ritz_rotation segfaulted on the
    untouched initialiser. ``val`` is a float, so it is a candidate only because an interstate
    condition reads it, which is exactly how the real kernel reached the pass.
    """
    sdfg = dace.SDFG("index_from_same_state")
    sdfg.add_array("ya", [4, 1], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_scalar("idx", dace.int64, transient=True)
    sdfg.add_scalar("val", dace.float64, transient=True)

    state = sdfg.add_state(is_start_block=True)
    idx_node = state.add_access("idx")
    state.add_mapped_tasklet(
        "pick",
        {"i": "0:4"},
        {"y": dace.Memlet("ya[i, 0]")},
        "o = i",
        {"o": dace.Memlet("idx[0]")},
        external_edges=True,
        output_nodes={"idx": idx_node},
    )
    read = state.add_tasklet("read", {"y"}, {"v"}, "v = y")
    state.add_edge(state.add_access("ya"), None, read, "y", dace.Memlet("ya[idx, 0]"))
    state.add_edge(read, "v", state.add_access("val"), None, dace.Memlet("val[0]"))

    neg, pos = sdfg.add_state("neg"), sdfg.add_state("pos")
    sdfg.add_edge(state, neg, dace.InterstateEdge(condition="val < 0.0"))
    sdfg.add_edge(state, pos, dace.InterstateEdge(condition="not (val < 0.0)"))
    for branch, value in ((neg, "-1.0"), (pos, "1.0")):
        branch.add_edge(
            branch.add_tasklet("w", {}, {"o"}, f"o = {value}"),
            "o",
            branch.add_access("out"),
            None,
            dace.Memlet("out[0]"),
        )

    promotable = scalar_to_symbol.find_promotable_scalars(sdfg, integers_only=False)
    assert "val" not in promotable, (
        f"'val' was promoted despite indexing with 'idx', which the same state writes: {promotable}"
    )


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


def test_promote_read_only_argument_behind_ordering_edge():
    """An ordering edge into a read-only integer argument writes nothing: the argument is promoted,
    and its reader still runs after the write the edge ordered it behind."""
    sdfg = dace.SDFG("promote_behind_ordering")
    sdfg.add_scalar("s", dace.int32)
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state()
    write = state.add_write("A")
    state.add_edge(state.add_tasklet("w", {}, {"o"}, "o = 1.0"), "o", write, None, dace.Memlet("A[0]"))
    read = state.add_read("s")
    state.add_nedge(write, read, dace.Memlet())
    reader = state.add_tasklet("r", {"i"}, {"o"}, "o = 2 * i")
    state.add_edge(read, None, reader, "i", dace.Memlet("s[0]"))
    state.add_edge(reader, "o", state.add_write("B"), None, dace.Memlet("B[0]"))

    promote = scalar_to_symbol.ScalarToSymbolPromotion()
    promote.transients_only = False
    assert promote.apply_pass(sdfg, {}) == {"s"}
    assert "s" not in sdfg.arrays and "s" in sdfg.symbols
    assert [s for s in sdfg.states() if s.nodes()] == [state], "the write must stay in the reader's state"
    assert state.edges_between(write, reader), "the reader must stay ordered behind the write"

    a, b = np.zeros(1), np.zeros(1)
    sdfg(A=a, B=b, s=3)
    assert a[0] == 1.0 and b[0] == 6.0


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


def test_scalar_bound_to_a_view_is_not_promoted():
    """A View owns no storage: the binding edge is what gives it one. Promoting the scalar it is
    bound to rewrites that edge as a symbol-assignment tasklet, which is not a legal binding."""
    sdfg = dace.SDFG("viewed_scalar")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_transient("s", [1], dace.int32)
    sdfg.add_view("Vs", [1], dace.int32)

    state = sdfg.add_state()
    producer = state.add_tasklet("produce", {}, {"o"}, "o = 2")
    scalar = state.add_access("s")
    view = state.add_access("Vs")
    consumer = state.add_tasklet("consume", {"i"}, {"o"}, "o = i * 10.0")
    state.add_edge(producer, "o", scalar, None, dace.Memlet("s[0]"))
    state.add_edge(scalar, None, view, "views", dace.Memlet("s[0] -> [0]"))
    state.add_edge(view, None, consumer, "i", dace.Memlet("Vs[0]"))
    state.add_edge(consumer, "o", state.add_access("A"), None, dace.Memlet("A[0]"))
    sdfg.validate()

    assert "s" not in scalar_to_symbol.find_promotable_scalars(sdfg)
    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})
    sdfg.validate()

    A = np.zeros(4)
    sdfg(A=A)
    assert A[0] == 20.0


@pytest.mark.parametrize(
    "language, code, expected",
    [
        (dace.Language.Python, "b = a[ii]", True),
        (dace.Language.Python, "b = A[ii]", False),
        (dace.Language.Python, "b = a + ii", False),
        (dace.Language.CPP, "b = a[ii];", True),
        (dace.Language.CPP, "b = A[ii];", False),
        (dace.Language.CPP, "b = a + ii;", False),
    ],
)
def test_only_a_subscripted_connector_is_an_indirection_candidate(language, code, expected):
    """A subscript on the data name ``A`` or no subscript at all gives the promoters nothing to rewrite."""
    sdfg = dace.SDFG("indirection_candidate")
    sdfg.add_array("A", [10], dace.float64)
    sdfg.add_scalar("ii", dace.int64, transient=True)
    sdfg.add_scalar("B", dace.float64, transient=True)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("t", {"a": None, "ii": None}, {"b": None}, code, language=language)
    state.add_edge(state.add_access("A"), None, tasklet, "a", dace.Memlet("A"))
    state.add_edge(state.add_access("ii"), None, tasklet, "ii", dace.Memlet("ii"))
    state.add_edge(tasklet, "b", state.add_access("B"), None, dace.Memlet("B"))

    assert scalar_to_symbol.tasklet_subscripts_a_connector(state, tasklet) is expected


N_PICK = dace.symbol("N_PICK", dtype=dace.int64)


@dace.program
def pick_pair(a: dace.int32, b: dace.int32, target: dace.int64, bonus: dace.int64):
    if a + b == target:
        return bonus
    else:
        return 0


@dace.program
def scalar_arguments_through_a_nested_program(
    seq: dace.int32[N_PICK], out: dace.int64[N_PICK], target: dace.int64, bonus: dace.int64
):
    for i in range(N_PICK - 1):
        out[i] = pick_pair(seq[i], seq[i + 1], target, bonus)


def test_a_promoted_argument_stays_mapped_into_a_nested_sdfg_through_constant_propagation():
    """The nested mapping named the promoted parent symbol by its text, which ConstantPropagation keeps as a constant:
    it substituted the name into the body and dropped the mapping (nussinov: missing symbols on nested SDFG)."""
    from dace.transformation.passes.constant_propagation import ConstantPropagation

    sdfg = scalar_arguments_through_a_nested_program.to_sdfg(simplify=True)
    assert any(isinstance(n, dace.nodes.NestedSDFG) for n, _ in sdfg.all_nodes_recursive())
    promote = scalar_to_symbol.ScalarToSymbolPromotion()
    promote.transients_only = False
    promote.apply_pass(sdfg, {})
    ConstantPropagation().apply_pass(sdfg, {})
    sdfg.validate()

    seq = np.array([1, 2, 3, 0, 3], dtype=np.int32)
    out = np.zeros(5, dtype=np.int64)
    sdfg(seq=seq, out=out, target=np.int64(3), bonus=np.int64(7), N_PICK=5)
    assert np.array_equal(out, [7, 0, 7, 7, 0]), out


def test_a_widened_loop_iterator_promotes_although_the_iterator_is_a_scope_symbol():
    """``ii + W`` (``W`` an int64 scalar) reaches the tasklet as ``dace.int64(ii) + W``. A renamed loop
    iterator is a scope symbol, absent from ``sdfg.symbols``, so the lossless-cast check must read its type
    from the enclosing loop; without it the sum stays a scalar and a tiled bound built on it stays opaque."""
    from dace.transformation.passes.unique_loop_iterators import UniqueLoopIterators

    N = dace.symbol("N")

    @dace.program
    def tiled(A: dace.float64[N]):
        W = 4
        for ii in range(0, N, W):
            for i in range(ii, min(ii + W, N)):
                A[i] = A[i] + 1.0

    sdfg = tiled.to_sdfg(simplify=False)
    UniqueLoopIterators().apply_pass(sdfg, {})
    widened = [
        node
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.Tasklet) and "dace.int64(" in node.code.as_string
    ]
    assert widened, "the frontend no longer widens the iterator, so this test asserts nothing"
    iterators = {r.loop_variable for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)}
    assert not iterators & set(sdfg.symbols), "the iterators must be scope symbols for this case"

    promotable = scalar_to_symbol.find_promotable_scalars(sdfg)
    assert any(name.endswith("plus_W") for name in promotable), promotable

    a = np.zeros(10)
    sdfg(A=a, N=10)
    assert np.array_equal(a, np.ones(10))
    test_promoted_transient_stays_out_of_the_signature()
    test_promote_read_only_argument_behind_ordering_edge()
    test_promoted_indirection_keeps_write_conflict_resolution()
    test_promoted_scalar_renames_symbolic_uses_in_nested_sdfg()


if __name__ == "__main__":
    test_abs_complex_guard_compiles_and_runs()
    test_complex_scalar_from_array_not_promotable()
    test_mandelbrot2_complex_escape_pattern()
    test_find_promotable()
    test_promote_simple()
    test_promote_simple_c()
    test_promote_disconnect()
    test_whole_statement_lossless_int_cast_promotes_and_drops_cast()
    test_whole_statement_narrowing_int_cast_not_promoted()
    test_midexpression_int_cast_promoted_only_when_lossless()
    test_whole_statement_float_cast_not_promoted()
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
    test_non_transient_promotion_is_read_only()
    test_index_produced_in_the_same_state_is_not_promotable()
    test_promote_widening_cast("out = dace.int64(i) - inp")
    test_promote_widening_cast("out = dace.int64(i) - dace.int64(inp)")
    test_do_not_promote_lossy_cast("out = dace.int16(inp) - i", dace.int32)
    test_do_not_promote_lossy_cast("out = dace.int64(inp) - i", dace.uint32)
    test_do_not_promote_lossy_cast("out = dace.int64(inp + 1) - i", dace.int32)
    test_do_not_promote_lossy_cast("out = dace.int64(i) * dace.int64(inp)", dace.int32)
    test_promote_widened_loop_index()
    test_do_not_promote_unwritten_transient()
    test_a_register_scalar_copied_from_an_array_in_host_memory_is_promotable()
    test_an_argument_only_a_memlet_subset_names_is_promoted()
    test_promoted_transient_stays_out_of_the_signature()
    test_promote_read_only_argument_behind_ordering_edge()
    test_promoted_indirection_keeps_write_conflict_resolution()
    test_promoted_scalar_renames_symbolic_uses_in_nested_sdfg()
    test_scalar_bound_to_a_view_is_not_promoted()
    for language, code, expected in (
        (dace.Language.Python, "b = a[ii]", True),
        (dace.Language.Python, "b = A[ii]", False),
        (dace.Language.Python, "b = a + ii", False),
        (dace.Language.CPP, "b = a[ii];", True),
        (dace.Language.CPP, "b = A[ii];", False),
        (dace.Language.CPP, "b = a + ii;", False),
    ):
        test_only_a_subscripted_connector_is_an_indirection_candidate(language, code, expected)
    test_a_promoted_argument_stays_mapped_into_a_nested_sdfg_through_constant_propagation()
    test_a_widened_loop_iterator_promotes_although_the_iterator_is_a_scope_symbol()
