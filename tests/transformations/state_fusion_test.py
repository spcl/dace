# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import networkx as nx
import numpy as np
import pytest

import dace
from dace.transformation.interstate import StateFusion, StateFusionExtended


# Inter-state condition tests
def test_fuse_assignments():
    """
    Two states in which the interstate assignment depends on an interstate
    value going into the first state. Should fail.
    """
    sdfg = dace.SDFG("state_fusion_test")
    state1 = sdfg.add_state()
    state2 = sdfg.add_state()
    state3 = sdfg.add_state()
    sdfg.add_edge(state1, state2, dace.InterstateEdge(assignments=dict(k=1)))
    sdfg.add_edge(state2, state3, dace.InterstateEdge(assignments=dict(k="k + 1")))
    sdfg.apply_transformations_repeated(StateFusion)
    assert sdfg.number_of_nodes() == 3


def test_fuse_assignments_2():
    """
    Two states in which the first's state's input assignment depends on a symbol assigned (again)
    on the common interstate edge. Should fail.
    """
    sdfg = dace.SDFG("state_fusion_test")
    state1 = sdfg.add_state()
    state2 = sdfg.add_state()
    state3 = sdfg.add_state()
    state4 = sdfg.add_state()
    state5 = sdfg.add_state()
    sdfg.add_edge(state1, state2, dace.InterstateEdge(assignments=dict(k=1)))
    sdfg.add_edge(state2, state3, dace.InterstateEdge(assignments=dict(k="k + 1")))
    sdfg.add_edge(state3, state4, dace.InterstateEdge(assignments=dict(l="k + 1")))
    sdfg.add_edge(state4, state5, dace.InterstateEdge(assignments=dict(k="k + 1")))
    sdfg.apply_transformations_repeated(StateFusion)
    assert sdfg.number_of_nodes() == 5


def test_fuse_assignment_in_use():
    """
    Two states with an interstate assignment in between, where the assigned
    value is used in the first state. Should fail.
    """
    sdfg = dace.SDFG("state_fusion_test")
    sdfg.add_array("A", [2], dace.int32)
    state1, state2, state3, state4 = tuple(sdfg.add_state() for _ in range(4))
    sdfg.add_edge(state1, state2, dace.InterstateEdge(assignments=dict(k=1)))
    sdfg.add_edge(state2, state3, dace.InterstateEdge())
    sdfg.add_edge(state3, state4, dace.InterstateEdge(assignments=dict(k=2)))

    state3.add_edge(
        state3.add_tasklet("one", {}, {"a"}, "a = k"), "a", state3.add_write("A"), None, dace.Memlet("A[0]")
    )

    state4.add_edge(
        state3.add_tasklet("two", {}, {"a"}, "a = k"), "a", state3.add_write("A"), None, dace.Memlet("A[1]")
    )

    try:
        StateFusion.apply_to(sdfg, first_state=state3, second_state=state4)
        raise AssertionError("States fused, test failed")
    except ValueError:
        print("Exception successfully caught")


# Connected components tests
def test_two_to_one_cc_fusion():
    """Two states, first with two connected components, second with one."""
    sdfg = dace.SDFG("state_fusion_test")
    sdfg.add_array("A", [1], dace.int32)
    sdfg.add_array("B", [1], dace.int32)
    sdfg.add_array("C", [1], dace.int32)
    state1, state2 = tuple(sdfg.add_state() for _ in range(2))
    sdfg.add_edge(state1, state2, dace.InterstateEdge())

    # First state
    state1.add_edge(state1.add_tasklet("one", {}, {"a"}, "a = 1"), "a", state1.add_write("A"), None, dace.Memlet("A"))

    t2 = state1.add_tasklet("two", {}, {"b", "c"}, "b = 2; c = 3")
    state1.add_edge(t2, "b", state1.add_write("B"), None, dace.Memlet("B"))
    state1.add_edge(t2, "c", state1.add_write("C"), None, dace.Memlet("C"))

    # Second state
    t2 = state2.add_tasklet("three", {"a", "b", "c"}, {"out"}, "out = a+b+c")
    state2.add_edge(state2.add_read("A"), None, t2, "a", dace.Memlet("A"))
    state2.add_edge(state2.add_read("B"), None, t2, "b", dace.Memlet("B"))
    state2.add_edge(state2.add_read("C"), None, t2, "c", dace.Memlet("C"))
    state2.add_edge(t2, "out", state2.add_write("C"), None, dace.Memlet("C"))

    assert sdfg.apply_transformations_repeated(StateFusion) == 1


def test_one_to_two_cc_fusion():
    """Two states, first with one connected component, second with two."""
    sdfg = dace.SDFG("state_fusion_test")
    sdfg.add_array("A", [1], dace.int32)
    sdfg.add_array("B", [1], dace.int32)
    state1, state2 = tuple(sdfg.add_state() for _ in range(2))
    sdfg.add_edge(state1, state2, dace.InterstateEdge())

    # First state
    t1 = state1.add_tasklet("one", {}, {"a", "b"}, "a = 1; b = 2")
    state1.add_edge(t1, "a", state1.add_write("A"), None, dace.Memlet("A"))
    state1.add_edge(t1, "b", state1.add_write("B"), None, dace.Memlet("B"))

    # Second state
    state2.add_edge(state2.add_read("A"), None, state2.add_tasklet("one", {"a"}, {}, ""), "a", dace.Memlet("A"))
    state2.add_edge(state2.add_read("B"), None, state2.add_tasklet("two", {"b"}, {}, ""), "b", dace.Memlet("B"))

    assert sdfg.apply_transformations_repeated(StateFusion) == 1


def test_two_cc_fusion_separate():
    """Two states, both with two connected components, fused separately."""
    sdfg = dace.SDFG("state_fusion_test")
    sdfg.add_array("A", [1], dace.int32)
    sdfg.add_array("B", [1], dace.int32)
    sdfg.add_array("C", [1], dace.int32)
    state1, state2 = tuple(sdfg.add_state() for _ in range(2))
    sdfg.add_edge(state1, state2, dace.InterstateEdge())

    # First state
    state1.add_edge(state1.add_tasklet("one", {}, {"a"}, "a = 1"), "a", state1.add_write("A"), None, dace.Memlet("A"))

    t2 = state1.add_tasklet("two", {}, {"b", "c"}, "b = 2; c = 3")
    state1.add_edge(t2, "b", state1.add_write("B"), None, dace.Memlet("B"))
    state1.add_edge(t2, "c", state1.add_write("C"), None, dace.Memlet("C"))

    # Second state
    state2.add_edge(state2.add_read("A"), None, state2.add_tasklet("one", {"a"}, {}, ""), "a", dace.Memlet("A"))

    t2 = state2.add_tasklet("two", {"b", "c"}, {}, "")
    state2.add_edge(state2.add_read("B"), None, t2, "b", dace.Memlet("B"))
    state2.add_edge(state2.add_read("C"), None, t2, "c", dace.Memlet("C"))

    assert sdfg.apply_transformations_repeated(StateFusion) == 1


def test_two_cc_fusion_together():
    """Two states, both with two connected components, fused to one CC."""
    sdfg = dace.SDFG("state_fusion_test")
    sdfg.add_array("A", [1], dace.int32)
    sdfg.add_array("B", [1], dace.int32)
    sdfg.add_array("C", [1], dace.int32)
    state1, state2 = tuple(sdfg.add_state() for _ in range(2))
    sdfg.add_edge(state1, state2, dace.InterstateEdge())

    # First state
    state1.add_edge(state1.add_tasklet("one", {}, {"a"}, "a = 1"), "a", state1.add_write("A"), None, dace.Memlet("A"))

    t2 = state1.add_tasklet("two", {}, {"b", "c"}, "b = 2; c = 3")
    state1.add_edge(t2, "b", state1.add_write("B"), None, dace.Memlet("B"))
    state1.add_edge(t2, "c", state1.add_write("C"), None, dace.Memlet("C"))

    # Second state
    state2.add_edge(state2.add_read("B"), None, state2.add_tasklet("one", {"a"}, {}, ""), "a", dace.Memlet("B"))

    t2 = state2.add_tasklet("two", {"b", "c"}, {"d", "e"}, "d = b + c; e = b")
    state2.add_edge(state2.add_read("A"), None, t2, "b", dace.Memlet("A"))
    state2.add_edge(state2.add_read("C"), None, t2, "c", dace.Memlet("C"))
    state2.add_edge(t2, "d", state2.add_write("A"), None, dace.Memlet("A"))
    state2.add_edge(t2, "e", state2.add_write("C"), None, dace.Memlet("C"))

    assert sdfg.apply_transformations_repeated(StateFusion) == 1


# Data race avoidance tests
def test_write_write_path():
    """
    Two states where both write to the same range of an array, but there is
    a path between the write and the second write.
    """

    @dace.program
    def state_fusion_test(A: dace.int32[20, 20]):
        A += 1
        tmp = A + 2
        A[:] = tmp + 3

    sdfg = state_fusion_test.to_sdfg(simplify=False)
    sdfg.apply_transformations_repeated(StateFusion)
    assert len(sdfg.nodes()) == 1


def test_write_write_no_overlap():
    """
    Two states where both write to different ranges of an array.
    """
    N = dace.symbol("N", positive=True)

    @dace.program
    def state_fusion_test(A: dace.int32[N, N]):
        A[0 : N - 1, :] = 1
        A[N - 1, :] = 2

    sdfg = state_fusion_test.to_sdfg(simplify=False)
    sdfg.apply_transformations_repeated(StateFusion)
    assert len(sdfg.nodes()) == 1


def test_read_write_no_overlap():
    """
    Two states where two separate CCs write and read to/from an array, but
    in different ranges.
    """
    N = dace.symbol("N")

    @dace.program
    def state_fusion_test(A: dace.int32[N, N], B: dace.int32[N, N]):
        A[:, 5:N] = 1
        B[:, 3:6] = A[:, 0:3]

    sdfg = state_fusion_test.to_sdfg(simplify=False)
    sdfg.apply_transformations_repeated(StateFusion)
    assert len(sdfg.nodes()) == 1


def test_array_in_middle_no_overlap():
    """
    Two states that write and read from an array without overlap. Should be
    fused to two separate components.
    """
    sdfg = dace.SDFG("state_fusion_test")
    sdfg.add_array("A", [10, 10], dace.int32)
    sdfg.add_array("B", [5, 5], dace.int32)
    sdfg.add_array("C", [5, 5], dace.int32)
    state = sdfg.add_state()
    t1 = state.add_tasklet("init_a1", {}, {"a"}, "")
    rw1 = state.add_access("A")
    t2 = state.add_tasklet("a2b", {"a"}, {"b"}, "")
    wb = state.add_write("B")
    state.add_edge(t1, "a", rw1, None, dace.Memlet("A[0:5, 0:5]"))
    state.add_edge(rw1, None, t2, "a", dace.Memlet("A[0:5, 0:5]"))
    state.add_edge(t2, "b", wb, None, dace.Memlet("B"))

    state2 = sdfg.add_state_after(state)
    t1 = state2.add_tasklet("init_a2", {}, {"a"}, "")
    rw2 = state2.add_access("A")
    t2 = state2.add_tasklet("a2c", {"a"}, {"c"}, "")
    wc = state2.add_write("C")
    state2.add_edge(t1, "a", rw2, None, dace.Memlet("A[5:10, 5:10]"))
    state2.add_edge(rw2, None, t2, "a", dace.Memlet("A[5:10, 5:10]"))
    state2.add_edge(t2, "c", wc, None, dace.Memlet("C"))

    assert sdfg.apply_transformations_repeated(StateFusion) == 1
    assert len(list(nx.weakly_connected_components(sdfg.node(0).nx))) == 2


def test_array_in_middle_overlap():
    """
    Two states that write and read from an array with overlap. Should not be
    fused.
    """
    sdfg = dace.SDFG("state_fusion_test")
    sdfg.add_array("A", [10, 10], dace.int32)
    sdfg.add_array("B", [5, 5], dace.int32)
    sdfg.add_array("C", [5, 5], dace.int32)
    state = sdfg.add_state()
    t1 = state.add_tasklet("init_a1", {}, {"a"}, "")
    rw1 = state.add_access("A")
    t2 = state.add_tasklet("a2b", {"a"}, {"b"}, "")
    wb = state.add_write("B")
    state.add_edge(t1, "a", rw1, None, dace.Memlet("A[0:5, 0:5]"))
    state.add_edge(rw1, None, t2, "a", dace.Memlet("A[0:5, 0:5]"))
    state.add_edge(t2, "b", wb, None, dace.Memlet("B"))

    state2 = sdfg.add_state_after(state)
    t1 = state2.add_tasklet("init_a2", {}, {"a"}, "")
    rw2 = state2.add_access("A")
    t2 = state2.add_tasklet("a2c", {"a"}, {"c"}, "")
    wc = state2.add_write("C")
    state2.add_edge(t1, "a", rw2, None, dace.Memlet("A[0:5, 0:5]"))
    state2.add_edge(rw2, None, t2, "a", dace.Memlet("A[0:5, 0:5]"))
    state2.add_edge(t2, "c", wc, None, dace.Memlet("C"))

    assert sdfg.apply_transformations_repeated(StateFusion) == 0


def test_two_outputs_same_name():
    """
    First state writes to the same array twice, second state updates one value.
    Should be fused to the right node in the second state or a data race will
    occur.
    """
    sdfg = dace.SDFG("state_fusion_test")
    sdfg.add_array("A", [2], dace.int32)
    sdfg.add_scalar("scal", dace.int32)
    state = sdfg.add_state()
    r = state.add_read("scal")
    t1 = state.add_tasklet("init_a1", {"s"}, {"a"}, "a = 1 + s")
    w1 = state.add_write("A")
    t2 = state.add_tasklet("init_a2", {"s"}, {"a"}, "a = 2 + s")
    w2 = state.add_write("A")
    state.add_edge(r, None, t1, "s", dace.Memlet("scal"))
    state.add_edge(t1, "a", w1, None, dace.Memlet("A[0]"))
    state.add_edge(r, None, t2, "s", dace.Memlet("scal"))
    state.add_edge(t2, "a", w2, None, dace.Memlet("A[1]"))

    state2 = sdfg.add_state_after(state)
    r1 = state2.add_read("A")
    t1 = state2.add_tasklet("update_a2", {"a"}, {"b"}, "b = a + 2")
    w1 = state2.add_write("A")
    state2.add_edge(r1, None, t1, "a", dace.Memlet("A[1]"))
    state2.add_edge(t1, "b", w1, None, dace.Memlet("A[1]"))

    assert sdfg.apply_transformations_repeated(StateFusion) == 1

    A = np.zeros([2], dtype=np.int32)
    sdfg(A=A, scal=np.int32(0))
    assert A[0] == 1 and A[1] == 4


def test_inout_read_after_write():
    """
    First state ends with a computation that reads an array, while the second
    state both reads and writes to that same array. Fusion will then cause
    a RAW conflict.
    """
    sdfg = dace.SDFG("state_fusion_test")
    sdfg.add_array("A", [1], dace.int32)
    sdfg.add_array("B", [1], dace.int32)
    sdfg.add_array("C", [1], dace.int32)
    state = sdfg.add_state()
    r = state.add_read("A")
    t1 = state.add_tasklet("init_b", {"a"}, {"b"}, "b = a + 1")
    rw = state.add_access("B")
    t2 = state.add_tasklet("init_c", {"b"}, {"c"}, "c = 2 + b")
    w = state.add_access("C")
    state.add_edge(r, None, t1, "a", dace.Memlet("A[0]"))
    state.add_edge(t1, "b", rw, None, dace.Memlet("B[0]"))
    state.add_edge(rw, None, t2, "b", dace.Memlet("B[0]"))
    state.add_edge(t2, "c", w, None, dace.Memlet("C[0]"))

    state2 = sdfg.add_state_after(state)
    r1 = state2.add_read("B")
    t1 = state2.add_tasklet("update_b", {"bin"}, {"bout"}, "bout = bin + bin")
    w1 = state2.add_write("B")
    state2.add_edge(r1, None, t1, "bin", dace.Memlet("B[0]"))
    state2.add_edge(t1, "bout", w1, None, dace.Memlet("B[0]"))

    assert sdfg.apply_transformations_repeated(StateFusion) == 0

    A = np.zeros([1], dtype=np.int32)
    B = np.zeros([1], dtype=np.int32)
    C = np.zeros([1], dtype=np.int32)
    sdfg(A=A, B=B, C=C)
    assert C[0] == 3
    assert B[0] == 2


def test_inout_second_state():
    """
    Second state has a computation that reads and writes to the same array,
    while the first state also reads from that same array. Fusion will then
    cause a potential data race.
    """
    sdfg = dace.SDFG("state_fusion_test")
    sdfg.add_array("A", [1], dace.int32)
    sdfg.add_array("B", [1], dace.int32)
    state = sdfg.add_state()
    r = state.add_read("A")
    t1 = state.add_tasklet("init_b", {"a"}, {"b"}, "b = a + 1")
    w = state.add_write("B")
    state.add_edge(r, None, t1, "a", dace.Memlet("A[0]"))
    state.add_edge(t1, "b", w, None, dace.Memlet("B[0]"))

    state2 = sdfg.add_state_after(state)
    r1 = state2.add_read("A")
    t1 = state2.add_tasklet("update_a", {"a"}, {"aout"}, "aout = a + 5")
    w1 = state2.add_write("A")
    state2.add_edge(r1, None, t1, "a", dace.Memlet("A[0]"))
    state2.add_edge(t1, "aout", w1, None, dace.Memlet("A[0]"))

    assert sdfg.apply_transformations_repeated(StateFusion) == 0

    A = np.zeros([1], dtype=np.int32)
    B = np.zeros([1], dtype=np.int32)
    sdfg(A=A, B=B)
    assert A[0] == 5
    assert B[0] == 1


def test_inout_second_state_2():

    @dace.program
    def func(A: dace.float64[128, 128], B: dace.float64[128, 128]):
        B[:] = A
        for i, j in dace.map[0:128, 0:128]:
            with dace.tasklet:
                ai << A[i, j]
                ao >> A[i, j]
                ao = 2 * ai

    sdfg = func.to_sdfg(simplify=False)
    sdfg.simplify()
    assert sdfg.number_of_nodes() == 2


def test_check_paths():
    # Test extracted from NASA GFDL_1M microphysics

    # Case of:
    #   qm -> q -> qm, m1 in Block_0
    #   qm -> q and m1 -> m1 in Block_5
    # m1 has a write in both cases, leading to state not being fusable
    # but original code would exist early if qm was tested _before_ m1

    sdfg = dace.SDFG("state_fusion_check_path_test")
    sdfg.add_array("m1", [1], dace.int32)
    sdfg.add_array("precip_fall", [1], dace.int32)
    sdfg.add_array("q", [1], dace.int32)
    sdfg.add_array("qm", [1], dace.int32)
    sdfg.add_array("dp1", [1], dace.int32)

    block_0 = sdfg.add_state()
    q_b0_w = block_0.add_write("q")
    qm_b0 = block_0.add_read("qm")
    qm_b0_w = block_0.add_write("qm")
    tasklet_b0_on_q = block_0.add_tasklet(
        "tasklet_b0_on_q",
        {"p_qm"},
        {"p_q_w"},
        "p_q_w = p_qm",
    )
    block_0.add_edge(qm_b0, None, tasklet_b0_on_q, "p_qm", dace.Memlet("qm[0]"))
    block_0.add_edge(tasklet_b0_on_q, "p_q_w", q_b0_w, None, dace.Memlet("q[0]"))

    m1_b0_w = block_0.add_write("m1")
    tasklet_b0_on_m1 = block_0.add_tasklet(
        "tasklet_b0_on_m1_qm",
        {"p_q"},
        {"p_m1_w", "p_qm_w"},
        "p_m1_w = p_q",
    )
    block_0.add_edge(q_b0_w, None, tasklet_b0_on_m1, "p_q", dace.Memlet("q[0]"))
    block_0.add_edge(tasklet_b0_on_m1, "p_m1_w", m1_b0_w, None, dace.Memlet("m1[0]"))
    block_0.add_edge(tasklet_b0_on_m1, "p_qm_w", qm_b0_w, None, dace.Memlet("qm[0]"))

    block_5 = sdfg.add_state_after(block_0)
    precip_fall_b5 = block_5.add_read("precip_fall")
    qm_b5 = block_5.add_read("qm")
    q_b5_w = block_5.add_write("q")
    tasklet_b5_on_q = block_5.add_tasklet(
        "tasklet_b5_on_q",
        {"p_precip_fall", "p_qm"},
        {"p_q_w"},
        "p_q_w = p_dp1 + 1",
    )
    block_5.add_edge(
        precip_fall_b5,
        None,
        tasklet_b5_on_q,
        "p_precip_fall",
        dace.Memlet("precip_fall[0]"),
    )
    block_5.add_edge(qm_b5, None, tasklet_b5_on_q, "p_qm", dace.Memlet("qm[0]"))
    block_5.add_edge(tasklet_b5_on_q, "p_q_w", q_b5_w, None, dace.Memlet("q[0]"))

    m1_b5 = block_5.add_read("m1")
    m1_b5_w = block_5.add_write("m1")
    tasklet_b5_on_m1 = block_5.add_tasklet(
        "tasklet_b5_on_m1",
        {"p_m1", "p_precip_fall"},
        {"p_m1_w"},
        "m1_w = p_m1 + 1",
    )
    block_5.add_edge(m1_b5, None, tasklet_b5_on_m1, "p_m1", dace.Memlet("m1[0]"))
    block_5.add_edge(
        precip_fall_b5,
        None,
        tasklet_b5_on_m1,
        "p_precip_fall",
        dace.Memlet("precip_fall[0]"),
    )
    block_5.add_edge(tasklet_b5_on_m1, "p_m1_w", m1_b5_w, None, dace.Memlet("m1[0]"))

    do_fuse = StateFusion()._check_paths(
        first_state=block_0,
        second_state=block_5,
        match_nodes={qm_b0_w: qm_b5, m1_b0_w: m1_b5},
        nodes_first=[q_b0_w],
        nodes_second=[q_b5_w],
        second_input={precip_fall_b5, m1_b5, qm_b5},
        first_read=False,
        second_read=False,
    )
    assert not do_fuse


def test_one_ordered_writer_does_not_exempt_an_unordered_one():
    """``a1`` reaches the second state through ``m``; ``a2`` writes the same element as the second state unordered."""
    sdfg = dace.SDFG("ordered_and_unordered_writers")
    for name in ("x", "a", "m"):
        sdfg.add_array(name, [2], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    second = sdfg.add_state_after(first, "second")

    x = first.add_read("x")
    t0 = first.add_tasklet("t0", {"i"}, {"o"}, "o = i")
    a1 = first.add_access("a")
    t1 = first.add_tasklet("t1", {"i"}, {"o"}, "o = i")
    t2 = first.add_tasklet("t2", {"i"}, {"o"}, "o = i + 1")
    first.add_edge(x, None, t0, "i", dace.Memlet("x[0]"))
    first.add_edge(t0, "o", a1, None, dace.Memlet("a[0]"))
    first.add_edge(a1, None, t1, "i", dace.Memlet("a[0]"))
    first.add_edge(t1, "o", first.add_write("m"), None, dace.Memlet("m[0]"))
    first.add_edge(x, None, t2, "i", dace.Memlet("x[1]"))
    first.add_edge(t2, "o", first.add_write("a"), None, dace.Memlet("a[1]"))

    t3 = second.add_tasklet("t3", {"i"}, {"o"}, "o = i * 2")
    second.add_edge(second.add_read("m"), None, t3, "i", dace.Memlet("m[0]"))
    second.add_edge(t3, "o", second.add_write("a"), None, dace.Memlet("a[1]"))

    assert sdfg.apply_transformations(StateFusion) == 0


def test_check_all_paths_checks_every_reader():
    """``r1`` reaches the second state's write through ``m``, ``r2`` does not; ``r2`` alone must fail the check."""
    sdfg = dace.SDFG("every_reader")
    for name in ("a", "b", "m"):
        sdfg.add_array(name, [1], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    second = sdfg.add_state_after(first, "second")

    r1, r2, m = first.add_read("a"), first.add_read("a"), first.add_write("m")
    t1 = first.add_tasklet("t1", {"i"}, {"o"}, "o = i")
    t2 = first.add_tasklet("t2", {"i"}, {"o"}, "o = i")
    first.add_edge(r1, None, t1, "i", dace.Memlet("a[0]"))
    first.add_edge(t1, "o", m, None, dace.Memlet("m[0]"))
    first.add_edge(r2, None, t2, "i", dace.Memlet("a[0]"))
    first.add_edge(t2, "o", first.add_write("b"), None, dace.Memlet("b[0]"))

    m2, w = second.add_read("m"), second.add_write("a")
    t3 = second.add_tasklet("t3", {"i"}, {"o"}, "o = i")
    second.add_edge(m2, None, t3, "i", dace.Memlet("m[0]"))
    second.add_edge(t3, "o", w, None, dace.Memlet("a[0]"))

    assert not StateFusion()._check_all_paths(first, second, {m: m2}, [r1, r2], [w], True, False)
    assert StateFusion()._check_all_paths(first, second, {m: m2}, [r1], [w], True, False)


def test_subset_union_memlets_may_intersect():
    sdfg = dace.SDFG("subset_union")
    sdfg.add_array("a", [8], dace.float64)
    states = []
    for label in ("first", "second"):
        state = sdfg.add_state(label)
        tasklet = state.add_tasklet("w", set(), {"o"}, "o = 1")
        write = state.add_write("a")
        state.add_edge(tasklet, "o", write, None, dace.Memlet("a[0:4]"))
        state.in_edges(write)[0].data.subset = dace.subsets.SubsetUnion([dace.subsets.Range.from_string("0:4")])
        states.append((state, write))
    (first, a1), (second, a2) = states
    assert StateFusion.memlets_intersect(first, [a1], False, second, [a2], False)


def test_copy_without_other_subset_is_compared_at_its_destination():
    # ``A[5:10] -> B`` writes ``B[0:5]``, which the second state writes again
    sdfg = dace.SDFG("copy_other_subset")
    sdfg.add_array("A", [10], dace.float64)
    sdfg.add_array("B", [5], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    first.add_nedge(first.add_read("A"), first.add_write("B"), dace.Memlet("A[5:10]"))
    second = sdfg.add_state_after(first, "second")
    second.add_mapped_tasklet("w", {"i": "0:5"}, {}, "b = 1.0", {"b": dace.Memlet("B[i]")}, external_edges=True)
    assert not StateFusion.can_be_applied_to(sdfg, first_state=first, second_state=second)


def test_one_writer_ordered_through_a_match_does_not_order_its_sibling():
    # ``B[0]`` reaches the second state through ``C``; its sibling ``B[1]`` writer does not, and the second state
    # writes ``B[1]``
    sdfg = dace.SDFG("one_writer_ordered_through_a_match_")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [2], dace.float64)
    sdfg.add_array("C", [1], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    a = first.add_read("A")
    t0 = first.add_tasklet("w0", {"i"}, {"o"}, "o = i")
    first.add_edge(a, None, t0, "i", dace.Memlet("A[0]"))
    b0 = first.add_access("B")
    first.add_edge(t0, "o", b0, None, dace.Memlet("B[0]"))
    copy = first.add_tasklet("cp", {"i"}, {"o"}, "o = i")
    first.add_edge(b0, None, copy, "i", dace.Memlet("B[0]"))
    first.add_edge(copy, "o", first.add_write("C"), None, dace.Memlet("C[0]"))
    t1 = first.add_tasklet("w1", {"i"}, {"o"}, "o = i + 1")
    first.add_edge(a, None, t1, "i", dace.Memlet("A[0]"))
    first.add_edge(t1, "o", first.add_write("B"), None, dace.Memlet("B[1]"))
    second = sdfg.add_state_after(first, "second")
    t2 = second.add_tasklet("w2", {"i"}, {"o"}, "o = i")
    second.add_edge(second.add_read("C"), None, t2, "i", dace.Memlet("C[0]"))
    second.add_edge(t2, "o", second.add_write("B"), None, dace.Memlet("B[1]"))
    sdfg.validate()
    assert not StateFusion.can_be_applied_to(sdfg, first_state=first, second_state=second)


def test_a_read_behind_an_ordering_edge_is_a_read():
    # ``B`` is only read in the first state; its one in-edge orders, it writes nothing
    sdfg = dace.SDFG("a_read_behind_an_ordering_edge_is_a_read")
    for name in "ABC":
        sdfg.add_array(name, [1], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    b = first.add_access("B")
    first.add_nedge(first.add_access("A"), b, dace.Memlet())
    read = first.add_tasklet("rd", {"i"}, {"o"}, "o = i")
    first.add_edge(b, None, read, "i", dace.Memlet("B[0]"))
    first.add_edge(read, "o", first.add_write("C"), None, dace.Memlet("C[0]"))
    second = sdfg.add_state_after(first, "second")
    write = second.add_tasklet("w", {}, {"o"}, "o = 7.0")
    second.add_edge(write, "o", second.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg.validate()
    assert not StateFusion.can_be_applied_to(sdfg, first_state=first, second_state=second)


def test_side_effects_are_not_fused():
    """A tasklet that declares side effects (e.g., an atomic update that publishes what was written before it) stays
    in its own state, so that it runs after the previous state rather than concurrently with it."""
    sdfg = dace.SDFG("side_effects_not_fused")
    sdfg.add_array("data", [4], dace.float64)
    sdfg.add_array("counter", [1], dace.int32)
    first = sdfg.add_state("first", is_start_block=True)
    second = sdfg.add_state_after(first, "second")
    t1 = first.add_tasklet("write", {}, {"o"}, "o = 1")
    first.add_edge(t1, "o", first.add_write("data"), None, dace.Memlet("data[0]"))
    t2 = second.add_tasklet("publish", {}, {"o"}, "o = 1", side_effects=True)
    second.add_edge(t2, "o", second.add_write("counter"), None, dace.Memlet("counter[0]"))
    assert sdfg.apply_transformations(StateFusion) == 0
    t2.side_effects = None  # Without the declaration, the independent states fuse
    assert sdfg.apply_transformations(StateFusion) == 1


@dace.program
def publishes(data: dace.float64[4], counter: dace.int32[1]):
    data[:] = 1
    left = dace.atomic.add(counter, 0, -1)
    S = dace.define_stream(dace.int32, 4)
    S.append(left)


def test_atomics_and_pushes_declare_side_effects():
    sdfg = publishes.to_sdfg(simplify=True)
    tasklets = {n.label: n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)}
    assert tasklets["atomic_add"].side_effects and tasklets["S_append"].side_effects


def test_a_read_through_an_output_node_orders_a_later_overwrite():
    """The first state writes A[0] and reads A[1] through the same (output) access node; the second state
    overwrites A[1]. Fusing must keep the read before the overwrite."""
    sdfg = dace.SDFG("output_node_read_then_overwritten")
    sdfg.add_array("A", [2], dace.int64)
    sdfg.add_array("B", [1], dace.int64)
    first = sdfg.add_state("first", is_start_block=True)
    write = first.add_tasklet("write", {}, {"o"}, "o = 1")
    a = first.add_access("A")
    read = first.add_tasklet("read", {"i"}, {"o"}, "o = i")
    first.add_edge(write, "o", a, None, dace.Memlet("A[0]"))
    first.add_edge(a, None, read, "i", dace.Memlet("A[1]"))
    first.add_edge(read, "o", first.add_write("B"), None, dace.Memlet("B[0]"))
    second = sdfg.add_state_after(first, "second")
    overwrite = second.add_tasklet("overwrite", {}, {"o"}, "o = 5")
    second.add_edge(overwrite, "o", second.add_write("A"), None, dace.Memlet("A[1]"))

    sdfg.apply_transformations_repeated(StateFusion)
    sdfg.validate()
    state = next(s for s in sdfg.states() if read in s.nodes())
    if overwrite in state.nodes():
        assert nx.has_path(state.nx, read, overwrite)
    A = np.array([0, 7], np.int64)
    B = np.zeros(1, np.int64)
    sdfg(A=A, B=B)
    assert B[0] == 7 and list(A) == [1, 5]


def _two_writes_to_one_node(unordered_element: int = 2) -> dace.SDFG:
    """The first state reads ``A`` twice, and the second state writes two elements of ``A`` in one access node."""
    sdfg = dace.SDFG("two_writes_to_one_node")
    sdfg.add_array("A", [20], dace.float64)
    for name in ("s", "t"):
        sdfg.add_array(name, [1], dace.float64)

    first = sdfg.add_state()
    source = first.add_read("A")
    for name, element in (("s", 0), ("t", 2)):
        tasklet = first.add_tasklet(f"read_{name}", {"a"}, {"b"}, "b = a + 1")
        first.add_edge(source, None, tasklet, "a", dace.Memlet(f"A[{element}]"))
        first.add_edge(tasklet, "b", first.add_write(name), None, dace.Memlet(f"{name}[0]"))

    second = sdfg.add_state_after(first)
    s, t, target = second.add_read("s"), second.add_read("t"), second.add_write("A")
    both = second.add_tasklet("both", {"a", "b"}, {"c"}, "c = a + b")
    second.add_edge(s, None, both, "a", dace.Memlet("s[0]"))
    second.add_edge(t, None, both, "b", dace.Memlet("t[0]"))
    second.add_edge(both, "c", target, None, dace.Memlet("A[1]"))
    # This write does not depend on "t", whose computation reads the same element
    one = second.add_tasklet("one", {"a"}, {"b"}, "b = a * 2")
    second.add_edge(s, None, one, "a", dace.Memlet("s[0]"))
    second.add_edge(one, "b", target, None, dace.Memlet(f"A[{unordered_element}]"))
    return sdfg


@pytest.mark.parametrize("fusion", (StateFusion, StateFusionExtended))
def test_each_write_to_a_node_is_ordered(fusion):
    """A path to an access node through one of its writes does not order the other writes."""
    sdfg = _two_writes_to_one_node()
    sdfg.apply_transformations_repeated(fusion)
    for state in sdfg.states():
        labels = {node.label: node for node in state.nodes()}
        if "read_t" in labels and "one" in labels:
            assert nx.has_path(state.nx, labels["read_t"], labels["one"])


@pytest.mark.parametrize("fusion", (StateFusion, StateFusionExtended))
def test_unordered_write_to_another_element_is_fused(fusion):
    """A write that is not ordered only matters if it overlaps, also if other writes to the node do."""
    sdfg = _two_writes_to_one_node(unordered_element=5)
    assert sdfg.apply_transformations_repeated(fusion) == 1
    assert sdfg.number_of_nodes() == 1


def test_fuse_empty_start_block_with_unreachable_block():
    """The start block is known although another block has no predecessor either."""
    for empty in ("first", "second"):
        sdfg = dace.SDFG(f"fuse_empty_{empty}")
        sdfg.add_array("A", [1], dace.float64)
        first = sdfg.add_state("first", is_start_block=True)
        second = sdfg.add_state_after(first, "second")
        unreachable = sdfg.add_state("unreachable")
        sdfg.add_edge(unreachable, sdfg.add_state_after(second, "last"), dace.InterstateEdge())
        written = second if empty == "first" else first
        written.add_edge(
            written.add_tasklet("write", {}, {"out"}, "out = 1"),
            "out",
            written.add_write("A"),
            None,
            dace.Memlet("A[0]"),
        )
        StateFusion.apply_to(sdfg, first_state=first, second_state=second)
        assert sdfg.start_block is written


if __name__ == "__main__":
    test_fuse_assignments()
    test_fuse_assignments_2()
    test_fuse_assignment_in_use()
    test_two_to_one_cc_fusion()
    test_one_to_two_cc_fusion()
    test_two_cc_fusion_separate()
    test_two_cc_fusion_together()
    test_write_write_path()
    test_write_write_no_overlap()
    test_read_write_no_overlap()
    test_array_in_middle_no_overlap()
    test_array_in_middle_overlap()
    test_two_outputs_same_name()
    test_inout_read_after_write()
    test_inout_second_state()
    test_inout_second_state_2()
    test_check_paths()
    test_one_ordered_writer_does_not_exempt_an_unordered_one()
    test_check_all_paths_checks_every_reader()
    test_subset_union_memlets_may_intersect()
    test_copy_without_other_subset_is_compared_at_its_destination()
    test_one_writer_ordered_through_a_match_does_not_order_its_sibling()
    test_a_read_behind_an_ordering_edge_is_a_read()
    test_side_effects_are_not_fused()
    test_atomics_and_pushes_declare_side_effects()
    test_a_read_through_an_output_node_orders_a_later_overwrite()
    test_each_write_to_a_node_is_ordered(StateFusion)
    test_each_write_to_a_node_is_ordered(StateFusionExtended)
    test_unordered_write_to_another_element_is_fused(StateFusion)
    test_unordered_write_to_another_element_is_fused(StateFusionExtended)
    test_fuse_empty_start_block_with_unreachable_block()
