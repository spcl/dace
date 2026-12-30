# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.dataflow import AugAssignToWCR, WCRToAugAssign


def test_aug_assign_tasklet_lhs():

    @dace.program
    def sdfg_aug_assign_tasklet_lhs(A: dace.float64[32], B: dace.float64[32]):
        for i in range(32):
            with dace.tasklet:
                a << A[i]
                k << B[i]
                b >> A[i]
                b = a + k

    sdfg = sdfg_aug_assign_tasklet_lhs.to_sdfg()
    sdfg.simplify()

    applied = sdfg.apply_transformations_repeated(AugAssignToWCR)
    assert applied == 1


def test_aug_assign_tasklet_lhs_brackets():

    @dace.program
    def sdfg_aug_assign_tasklet_lhs_brackets(A: dace.float64[32], B: dace.float64[32]):
        for i in range(32):
            with dace.tasklet:
                a << A[i]
                k << B[i]
                b >> A[i]
                b = a + (k + 1)

    sdfg = sdfg_aug_assign_tasklet_lhs_brackets.to_sdfg()
    sdfg.simplify()

    applied = sdfg.apply_transformations_repeated(AugAssignToWCR)
    assert applied == 1


def test_aug_assign_tasklet_rhs():

    @dace.program
    def sdfg_aug_assign_tasklet_rhs(A: dace.float64[32], B: dace.float64[32]):
        for i in range(32):
            with dace.tasklet:
                a << A[i]
                k << B[i]
                b >> A[i]
                b = k + a

    sdfg = sdfg_aug_assign_tasklet_rhs.to_sdfg()
    sdfg.simplify()

    applied = sdfg.apply_transformations_repeated(AugAssignToWCR)
    assert applied == 1


def test_aug_assign_tasklet_rhs_brackets():

    @dace.program
    def sdfg_aug_assign_tasklet_rhs_brackets(A: dace.float64[32], B: dace.float64[32]):
        for i in range(32):
            with dace.tasklet:
                a << A[i]
                k << B[i]
                b >> A[i]
                b = (k + 1) + a

    sdfg = sdfg_aug_assign_tasklet_rhs_brackets.to_sdfg()
    sdfg.simplify()

    applied = sdfg.apply_transformations_repeated(AugAssignToWCR)
    assert applied == 1


def test_aug_assign_tasklet_lhs_cpp():

    @dace.program
    def sdfg_aug_assign_tasklet_lhs_cpp(A: dace.float64[32], B: dace.float64[32]):
        for i in range(32):
            with dace.tasklet(language=dace.Language.CPP):
                a << A[i]
                k << B[i]
                b >> A[i]
                """
                b = a + k;
                """

    sdfg = sdfg_aug_assign_tasklet_lhs_cpp.to_sdfg()
    sdfg.simplify()

    applied = sdfg.apply_transformations_repeated(AugAssignToWCR)
    assert applied == 1


def test_aug_assign_tasklet_lhs_brackets_cpp():

    @dace.program
    def sdfg_aug_assign_tasklet_lhs_brackets_cpp(A: dace.float64[32], B: dace.float64[32]):
        for i in range(32):
            with dace.tasklet(language=dace.Language.CPP):
                a << A[i]
                k << B[i]
                b >> A[i]
                """
                b = a + (k + 1);
                """

    sdfg = sdfg_aug_assign_tasklet_lhs_brackets_cpp.to_sdfg()
    sdfg.simplify()

    applied = sdfg.apply_transformations_repeated(AugAssignToWCR)
    assert applied == 1


def test_aug_assign_tasklet_rhs_brackets_cpp():

    @dace.program
    def sdfg_aug_assign_tasklet_rhs_brackets_cpp(A: dace.float64[32], B: dace.float64[32]):
        for i in range(32):
            with dace.tasklet(language=dace.Language.CPP):
                a << A[i]
                k << B[i]
                b >> A[i]
                """
                b = (k + 1) + a;
                """

    sdfg = sdfg_aug_assign_tasklet_rhs_brackets_cpp.to_sdfg()
    sdfg.simplify()

    applied = sdfg.apply_transformations_repeated(AugAssignToWCR)
    assert applied == 1


def test_aug_assign_tasklet_func_lhs_cpp():

    @dace.program
    def sdfg_aug_assign_tasklet_func_lhs_cpp(A: dace.float64[32], B: dace.float64[32]):
        for i in range(32):
            with dace.tasklet(language=dace.Language.CPP):
                a << A[i]
                c << B[i]
                b >> A[i]
                """
                b = min(a, c);
                """

    sdfg = sdfg_aug_assign_tasklet_func_lhs_cpp.to_sdfg()
    sdfg.simplify()

    applied = sdfg.apply_transformations_repeated(AugAssignToWCR)
    assert applied == 1


def test_aug_assign_tasklet_func_rhs_cpp():

    @dace.program
    def sdfg_aug_assign_tasklet_func_rhs_cpp(A: dace.float64[32], B: dace.float64[32]):
        for i in range(32):
            with dace.tasklet(language=dace.Language.CPP):
                a << A[i]
                c << B[i]
                b >> A[i]
                """
                b = min(c, a);
                """

    sdfg = sdfg_aug_assign_tasklet_func_rhs_cpp.to_sdfg()
    sdfg.simplify()

    applied = sdfg.apply_transformations_repeated(AugAssignToWCR)
    assert applied == 1


def test_aug_assign_free_map():

    @dace.program
    def sdfg_aug_assign_free_map(A: dace.float64[32], B: dace.float64[32]):
        for i in dace.map[0:32]:
            with dace.tasklet(language=dace.Language.CPP):
                a << A[0]
                k << B[i]
                b >> A[0]
                """
                b = k * a;
                """

    sdfg = sdfg_aug_assign_free_map.to_sdfg()
    sdfg.simplify()

    applied = sdfg.apply_transformations_repeated(AugAssignToWCR)
    assert applied == 1


def test_aug_assign_in_a_nested_body_drops_the_read_connector_it_no_longer_uses():
    """``A[0] = A[0] + B[i]`` in a map's nested body: as a WCR the body no longer reads ``A``, so the nested SDFG's
    ``A`` input goes too -- left behind it is a read of ``A`` that keeps a loop around the map refused."""
    body = dace.SDFG("rmw_body")
    body.add_symbol("i", dace.int64)
    body.add_array("A", [1], dace.float64)
    body.add_array("b", [32], dace.float64)
    bstate = body.add_state("rmw")
    t = bstate.add_tasklet("add", {"x", "y"}, {"z"}, "z = x + y")
    bstate.add_edge(bstate.add_read("A"), None, t, "x", dace.Memlet("A[0]"))
    bstate.add_edge(bstate.add_read("b"), None, t, "y", dace.Memlet("b[i]"))
    bstate.add_edge(t, "z", bstate.add_write("A"), None, dace.Memlet("A[0]"))

    sdfg = dace.SDFG("rmw_nested")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [32], dace.float64)
    state = sdfg.add_state()
    me, mx = state.add_map("m", {"i": "0:32"})
    nsdfg = state.add_nested_sdfg(body, {"A", "b"}, {"A"}, symbol_mapping={"i": "i"})
    state.add_memlet_path(state.add_read("A"), me, nsdfg, dst_conn="A", memlet=dace.Memlet("A[0]"))
    state.add_memlet_path(state.add_read("B"), me, nsdfg, dst_conn="b", memlet=dace.Memlet("B[i]"))
    state.add_memlet_path(nsdfg, mx, state.add_write("A"), src_conn="A", memlet=dace.Memlet("A[0]"))
    sdfg.validate()

    assert body.apply_transformations(AugAssignToWCR) == 1
    sdfg.validate()
    assert "A" not in nsdfg.in_connectors
    assert all(e.data.data != "A" for e in state.in_edges(me))
    a, b = np.zeros(1), np.arange(32.0)
    sdfg(A=a, B=b)
    assert np.isclose(a[0], b.sum())


def test_aug_assign_in_a_nested_body_keeps_the_read_connector_a_branch_condition_uses():
    """The nested body updates ``A[0]`` and then branches on ``A[0]``: the condition still reads ``A``, so its
    connector stays -- dropped, a loop around the nest would map on a carried read."""
    body = dace.SDFG("rmw_cond_body")
    body.add_array("A", [1], dace.float64)
    body.add_array("b", [32], dace.float64)
    body.add_array("F", [1], dace.float64)
    bstate = body.add_state("rmw", is_start_block=True)
    bstate.add_mapped_tasklet(
        "add",
        {"i": "0:32"},
        {"x": dace.Memlet("A[0]"), "y": dace.Memlet("b[i]")},
        "z = x + y",
        {"z": dace.Memlet("A[0]")},
        external_edges=True,
    )
    check = ConditionalBlock("check")
    body.add_node(check)
    body.add_edge(bstate, check, dace.InterstateEdge())
    branch = ControlFlowRegion("big", sdfg=body)
    check.add_branch(CodeBlock("A[0] > 20.0"), branch)
    flag = branch.add_state("flag", is_start_block=True)
    t = flag.add_tasklet("set", {}, {"o"}, "o = 1.0")
    flag.add_edge(t, "o", flag.add_write("F"), None, dace.Memlet("F[0]"))

    sdfg = dace.SDFG("rmw_cond_nested")
    for name, size in (("A", 1), ("B", 32), ("F", 1)):
        sdfg.add_array(name, [size], dace.float64)
    state = sdfg.add_state()
    nsdfg = state.add_nested_sdfg(body, {"A", "b"}, {"A", "F"})
    state.add_edge(state.add_read("A"), None, nsdfg, "A", dace.Memlet("A[0]"))
    state.add_edge(state.add_read("B"), None, nsdfg, "b", dace.Memlet("B[0:32]"))
    state.add_edge(nsdfg, "A", state.add_write("A"), None, dace.Memlet("A[0]"))
    state.add_edge(nsdfg, "F", state.add_write("F"), None, dace.Memlet("F[0]"))
    sdfg.validate()

    assert body.apply_transformations(AugAssignToWCR) == 1
    sdfg.validate()
    assert "A" in nsdfg.in_connectors


def test_aug_assign_state_fission_map():

    @dace.program
    def sdfg_aug_assign_state_fission(A: dace.float64[32], B: dace.float64[32]):
        for i in dace.map[0:32]:
            with dace.tasklet:
                a << B[i]
                b >> A[i]
                b = a

        for i in dace.map[0:32]:
            with dace.tasklet:
                a << A[0]
                b >> A[0]
                b = a * 2

        for i in dace.map[0:32]:
            with dace.tasklet:
                a << A[0]
                b >> A[0]
                b = a * 2

    sdfg = sdfg_aug_assign_state_fission.to_sdfg()
    sdfg.simplify()

    applied = sdfg.apply_transformations_repeated(AugAssignToWCR)
    assert applied == 2


def test_free_map_permissive():

    @dace.program
    def sdfg_free_map_permissive(A: dace.float64[32], B: dace.float64[32]):
        for i in dace.map[0:32]:
            with dace.tasklet(language=dace.Language.CPP):
                a << A[i]
                k << B[i]
                b >> A[i]
                """
                b = k * a;
                """

    sdfg = sdfg_free_map_permissive.to_sdfg()
    sdfg.simplify()

    applied = sdfg.apply_transformations_repeated(AugAssignToWCR, permissive=False)
    assert applied == 0

    applied = sdfg.apply_transformations_repeated(AugAssignToWCR, permissive=True)
    assert applied == 1


def test_an_update_by_a_wider_type_stays_a_plain_update():
    """``acc = acc * a[0]``, int64 by float64: as a WCR the increment 0.5 truncates to 0 before it multiplies."""
    sdfg = dace.SDFG("int_update_by_float")
    sdfg.add_array("acc", [1], dace.int64)
    sdfg.add_array("a", [1], dace.float64)
    state = sdfg.add_state()
    update = state.add_tasklet("update", {"x": None, "y": None}, {"o": None}, "o = x * y")
    state.add_edge(state.add_read("acc"), None, update, "x", dace.Memlet("acc[0]"))
    state.add_edge(state.add_read("a"), None, update, "y", dace.Memlet("a[0]"))
    state.add_edge(update, "o", state.add_write("acc"), None, dace.Memlet("acc[0]"))
    assert sdfg.apply_transformations_repeated(AugAssignToWCR, permissive=True) == 0


@pytest.mark.parametrize(
    "code, wide, converts",
    [
        ("o = x + y", True, True),
        ("o = x - Max(0, y - 3)", True, True),
        ("o = x * y", True, True),
        ("o = min(x, y)", True, False),
        ("o = min(x, y)", False, True),
        ("o = x + y * 0.5", False, False),
    ],
)
def test_an_integer_update_converts_only_where_cutting_the_increment_first_changes_nothing(code, wide, converts):
    results = []
    for convert in (False, True):
        sdfg = dace.SDFG(f"integer_update_{convert}")
        sdfg.add_array("acc", [1], dace.int32)
        sdfg.add_array("a", [1], dace.int64 if wide else dace.int32)
        state = sdfg.add_state()
        update = state.add_tasklet("update", {"x": None, "y": None}, {"o": None}, code)
        state.add_edge(state.add_read("acc"), None, update, "x", dace.Memlet("acc[0]"))
        state.add_edge(state.add_read("a"), None, update, "y", dace.Memlet("a[0]"))
        state.add_edge(update, "o", state.add_write("acc"), None, dace.Memlet("acc[0]"))
        if convert:
            assert sdfg.apply_transformations_repeated(AugAssignToWCR, permissive=True) == converts
        acc = np.array([1], np.int32)
        sdfg(acc=acc, a=np.array([2**33 + 5 if wide else -1], np.int64 if wide else np.int32))
        results.append(acc[0])
    assert results[0] == results[1]


@pytest.mark.parametrize(
    "code, bound, converts",
    [
        ("o = min(x, k)", dace.int32, True),
        ("o = x + k", dace.int32, True),
        ("o = x + k", dace.int64, True),
        ("o = max(x, k)", dace.int64, False),
    ],
)
def test_an_integer_update_by_a_loop_iterator_converts_where_the_iterator_fits(code, bound, converts):
    """``acc = min(acc, k)`` in a loop over ``k``: the iterator is no SDFG symbol, and an int64 one that may pass the
    int32 range would be cut before the comparison."""
    first = 2**33 + 5 if bound == dace.int64 else 2
    results = []
    for convert in (False, True):
        sdfg = dace.SDFG(f"integer_update_by_iterator_{convert}")
        sdfg.add_array("acc", [1], dace.int32)
        sdfg.add_symbol("first", bound)
        sdfg.add_symbol("last", bound)
        loop = LoopRegion("over_k", "k < last", "k", "k = first", "k = k + 1")
        sdfg.add_node(loop, is_start_block=True)
        state = loop.add_state(is_start_block=True)
        update = state.add_tasklet("update", {"x": None}, {"o": None}, code)
        state.add_edge(state.add_read("acc"), None, update, "x", dace.Memlet("acc[0]"))
        state.add_edge(update, "o", state.add_write("acc"), None, dace.Memlet("acc[0]"))
        if convert:
            assert sdfg.apply_transformations_repeated(AugAssignToWCR) == converts
        acc = np.array([7], np.int32)
        sdfg(acc=acc, first=first, last=first + 1)
        results.append(acc[0])
    assert results[0] == results[1]


def test_aug_assign_same_inconns():

    @dace.program
    def sdfg_aug_assign_same_inconns(A: dace.float64[32]):
        for i in dace.map[0:31]:
            with dace.tasklet(language=dace.Language.Python):
                a << A[i]
                b << A[i + 1]
                c >> A[i]

                c = a * b

    sdfg = sdfg_aug_assign_same_inconns.to_sdfg()
    sdfg.simplify()

    applied = sdfg.apply_transformations_repeated(AugAssignToWCR, permissive=True)
    assert applied == 1


def _build_copy_wrapped_rmw(op_code: str, op_wcr: str, n: int = 6):
    """Build an SDFG whose loop body is the *copy-wrapped* RMW the array
    frontends emit: the accumulator slice ``A[0]`` is materialized into a scalar
    transient, combined with the per-iteration increment ``B[j]`` in a tasklet,
    and copied back into ``A[0]`` -- ``A[0] -> a_in -> tasklet -> a_sum ->
    A[0]``. ``op_code`` is the tasklet RHS (``__in1 <op> __in2``); ``op_wcr`` is
    the numpy reduction used to build the oracle."""
    sdfg = dace.SDFG(f"copy_wrapped_rmw_{op_wcr}")
    sdfg.add_array("A", [2], dace.float64)
    sdfg.add_array("B", [n], dace.float64)
    sdfg.add_scalar("a_in", dace.float64, transient=True)
    sdfg.add_scalar("b_in", dace.float64, transient=True)
    sdfg.add_scalar("a_sum", dace.float64, transient=True)

    body = sdfg.add_state("body")
    a_r = body.add_read("A")
    a_in = body.add_access("a_in")
    b_r = body.add_read("B")
    b_in = body.add_access("b_in")
    tasklet = body.add_tasklet("combine", {"__in1", "__in2"}, {"__out"}, f"__out = {op_code}")
    a_sum = body.add_access("a_sum")
    a_w = body.add_write("A")

    body.add_edge(a_r, None, a_in, None, dace.Memlet("A[0]"))  # accumulator load copy
    body.add_edge(a_in, None, tasklet, "__in1", dace.Memlet("a_in[0]"))
    body.add_edge(b_r, None, b_in, None, dace.Memlet("B[j]"))
    body.add_edge(b_in, None, tasklet, "__in2", dace.Memlet("b_in[0]"))
    body.add_edge(tasklet, "__out", a_sum, None, dace.Memlet("a_sum[0]"))
    body.add_edge(a_sum, None, a_w, None, dace.Memlet("A[0]"))  # accumulator store copy

    before = sdfg.add_state("before", is_start_block=True)
    after = sdfg.add_state("after")
    sdfg.add_loop(before, body, after, "j", "0", "j < %d" % n, "j + 1")
    sdfg.reset_cfg_list()
    return sdfg


def test_aug_assign_copy_wrapped_rmw_match():
    """The copy-wrapped RMW is recognised and rewritten to a WCR write: the
    accumulator load is dropped, the tasklet emits only the increment, and the
    write into ``A[0]`` carries the reduction WCR."""
    from dace.sdfg import nodes

    sdfg = _build_copy_wrapped_rmw("__in1 + __in2", "sum")

    applied = sdfg.apply_transformations_repeated(AugAssignToWCR)
    assert applied == 1
    sdfg.validate()

    body = next(s for s in sdfg.states() if s.label == "body")
    wcr_writes = [
        e for e in body.edges() if isinstance(e.dst, nodes.AccessNode) and e.dst.data == "A" and e.data.wcr is not None
    ]
    assert len(wcr_writes) == 1
    assert "a + b" in wcr_writes[0].data.wcr
    # The accumulator is no longer loaded inside the body.
    assert not any(isinstance(n, nodes.AccessNode) and n.data == "A" and body.out_degree(n) > 0 for n in body.nodes())


def test_aug_assign_copy_wrapped_rmw_value_and_parallelize():
    """The rewrite is value-preserving and the now-WCR loop parallelizes via
    LoopToMap (the accumulator write is no longer iteration-indexed but is
    conflict-resolved)."""
    import numpy as np

    from dace.transformation.interstate import LoopToMap

    rng = np.random.default_rng(0)
    n = 6

    def run(sdfg):
        A = np.array([3.0, 99.0], dtype=np.float64)
        B = rng.random(n)
        sdfg(A=A, B=B.copy())
        return A, B

    ref_sdfg = _build_copy_wrapped_rmw("__in1 + __in2", "sum")
    A_ref, B = run(ref_sdfg)
    assert np.allclose(A_ref[0], 3.0 + B.sum(), rtol=1e-15, atol=1e-15)

    cand = _build_copy_wrapped_rmw("__in1 + __in2", "sum")
    assert cand.apply_transformations_repeated(AugAssignToWCR) == 1
    n_l2m = cand.apply_transformations_repeated(LoopToMap)
    assert n_l2m == 1, "WCR accumulator loop should parallelize"
    assert not [r for r in cand.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable]

    A = np.array([3.0, 99.0], dtype=np.float64)
    cand(A=A, B=B.copy())
    assert np.allclose(A, A_ref, rtol=1e-12, atol=1e-12)


def test_aug_assign_copy_wrapped_rmw_max():
    """max-reduction copy-wrapped RMW lifts to a ``max`` WCR."""
    import numpy as np

    sdfg = _build_copy_wrapped_rmw("max(__in1, __in2)", "max")
    assert sdfg.apply_transformations_repeated(AugAssignToWCR) == 1
    sdfg.validate()
    A = np.array([0.5, 0.0], dtype=np.float64)
    B = np.array([0.1, 0.9, 0.3, 0.2, 0.7, 0.4], dtype=np.float64)
    sdfg(A=A, B=B.copy())
    assert np.allclose(A[0], max(0.5, B.max()))


def test_aug_assign_copy_wrapped_rmw_subtract_left_only():
    """Subtraction lifts only with the accumulator on the left (``a - b``);
    ``b - a`` is not an order-independent reduction and must be refused."""
    import numpy as np

    sdfg = _build_copy_wrapped_rmw("__in1 - __in2", "sub")  # acc on left -> OK
    assert sdfg.apply_transformations_repeated(AugAssignToWCR) == 1
    A = np.array([10.0, 0.0], dtype=np.float64)
    B = np.array([1.0, 2.0, 0.5, 1.5, 0.0, 1.0], dtype=np.float64)
    sdfg(A=A, B=B.copy())
    assert np.allclose(A[0], 10.0 - B.sum())

    refused = _build_copy_wrapped_rmw("__in2 - __in1", "rsub")  # acc on right -> refuse
    assert refused.apply_transformations_repeated(AugAssignToWCR) == 0


def test_aug_assign_refuses_cross_element_operand():
    """A map whose tasklet is ``A[i,j] = A[i,k] * A[k,j]`` must NOT be rewritten to a
    WCR: the operand ``A[i,k]`` shares the array NAME with the output ``A[i,j]`` but
    reads a DIFFERENT element, so it is not the accumulator of a read-modify-write.
    Treating it as one would rewrite the reduction with the delta's operator (``*``)
    instead of the real accumulation, corrupting the result (polybench ``lu``). The
    Python branch must apply the same element/subset check the CPP branch already has.
    """
    sdfg = dace.SDFG("aug_cross_element")
    sdfg.add_array("A", [8, 8], dace.float64)
    st = sdfg.add_state()
    a_in = st.add_access("A")
    me, mx = st.add_map("m", dict(i="0:8", j="0:8", k="0:8"))
    tlet = st.add_tasklet("prod", {"aik", "akj"}, {"out"}, "out = aik * akj")
    st.add_memlet_path(a_in, me, tlet, dst_conn="aik", memlet=dace.Memlet("A[i, k]"))
    st.add_memlet_path(a_in, me, tlet, dst_conn="akj", memlet=dace.Memlet("A[k, j]"))
    a_out = st.add_access("A")
    st.add_memlet_path(tlet, mx, a_out, src_conn="out", memlet=dace.Memlet("A[i, j]"))
    sdfg.validate()
    # Cross-element operand -> not a read-modify-write -> refused.
    assert sdfg.apply_transformations_repeated(AugAssignToWCR) == 0


def test_aug_assign_cross_element_operand_trisolv_shape():
    """Same cross-element guard, in the shape that regressed polybench ``trisolv``:
    tasklet ``x[i] = L[i,j] * x[j]`` -- the operand ``x[j]`` shares the array NAME with
    the output ``x[i]`` but reads a different element, so it is not the accumulator of a
    read-modify-write. It must not be rewritten to a WCR (which previously misread the
    reduction operator and then tried to fission a scope it cannot legally split). The
    value-preserving corpus test (``poly:trisolv``) is the end-to-end check; this pins
    the transform-level refusal.
    """
    sdfg = dace.SDFG("aug_cross_element_trisolv")
    sdfg.add_array("x", [8], dace.float64)
    sdfg.add_array("L", [8, 8], dace.float64)
    st = sdfg.add_state()
    x_in = st.add_access("x")
    ell = st.add_access("L")
    me, mx = st.add_map("m", dict(i="0:8", j="0:8"))
    tlet = st.add_tasklet("prod", {"lij", "xj"}, {"out"}, "out = lij * xj")
    st.add_memlet_path(ell, me, tlet, dst_conn="lij", memlet=dace.Memlet("L[i, j]"))
    st.add_memlet_path(x_in, me, tlet, dst_conn="xj", memlet=dace.Memlet("x[j]"))
    x_out = st.add_access("x")
    st.add_memlet_path(tlet, mx, x_out, src_conn="out", memlet=dace.Memlet("x[i]"))
    sdfg.validate()
    # ``x[j]`` operand vs ``x[i]`` output: cross-element, not an accumulator -> refused.
    assert sdfg.apply_transformations_repeated(AugAssignToWCR) == 0


def test_aug_assign_combine_copyback_map():
    """A min/max reduction expressed as a ``dace.map`` -- ``m = max(m, A[j])`` -- lowers (via the
    frontend's 2-arg Call form) to a combine + private slice + trivial copyback INSIDE the map. The
    in-map combine-copyback pattern converts that loop-invariant accumulation to a map-exit WCR so
    the map parallelizes without a race (without it, every lane writes ``m`` un-synchronized)."""
    import numpy as np

    @dace.program
    def sdfg_max_reduce_map(A: dace.float64[64], res: dace.float64[1]):
        m = dace.float64(-1e30)
        for j in dace.map[0:64]:
            m = max(m, A[j])
        res[0] = m

    sdfg = sdfg_max_reduce_map.to_sdfg(simplify=True)
    assert sdfg.apply_transformations_repeated(AugAssignToWCR) == 1
    wcrs = [
        e.data.wcr
        for st in sdfg.states()
        for n in st.nodes()
        if isinstance(n, dace.nodes.MapExit)
        for e in st.in_edges(n)
        if e.data is not None and e.data.wcr is not None
    ]
    assert wcrs and all("max" in w for w in wcrs), f"expected a max map-exit WCR, got {wcrs}"
    seeded = [st for st in sdfg.states() for n in st.nodes() if isinstance(n, dace.nodes.MapEntry)][0]
    entry = [n for n in seeded.nodes() if isinstance(n, dace.nodes.MapEntry)][0]
    assert any(e.data.is_empty() for e in seeded.in_edges(entry)), "the seed of the accumulator stays ordered first"
    a = np.random.rand(64)
    res = np.zeros(1)
    sdfg(A=a, res=res)
    assert np.isclose(res[0], a.max()), f"{res[0]} != {a.max()}"


def test_aug_assign_state_fission_is_order_stable():
    """``AugAssignToWCR`` fissions the state when the accumulator it reads is produced in that same
    state. The fission moves a node set into the new state, and a plain ``set`` of node objects
    iterates in ``id()`` order -- not even stable under a pinned ``PYTHONHASHSEED``, so the same
    input SDFG produced a different node order run to run (measured: 4 distinct orders in 6 runs).
    Downstream pattern matching walks that order, so it decided which reduction got lifted."""
    import copy

    import numpy as np

    def build() -> dace.SDFG:
        sdfg = dace.SDFG("aug_assign_state_fission")
        for name in ("A", "B", "C", "D"):
            sdfg.add_array(name, [32], dace.float64)
        state = sdfg.add_state("main", is_start_block=True)
        b, c, d = (state.add_access(n) for n in ("B", "C", "D"))
        a_in, a_out = state.add_access("A"), state.add_access("A")
        state.add_mapped_tasklet(
            "seed",
            {"i": "0:32"},
            {"_b": dace.Memlet("B[i]"), "_c": dace.Memlet("C[i]")},
            "_out = _b + _c",
            {"_out": dace.Memlet("A[i]")},
            input_nodes={"B": b, "C": c},
            output_nodes={"A": a_in},
            external_edges=True,
        )
        aug = state.add_tasklet("aug", {"_a": None, "_d": None}, {"_o": None}, "_o = _a + _d")
        state.add_edge(a_in, None, aug, "_a", dace.Memlet("A[0]"))
        state.add_edge(d, None, aug, "_d", dace.Memlet("D[0]"))
        state.add_edge(aug, "_o", a_out, None, dace.Memlet("A[0]"))
        return sdfg

    def node_order(sdfg: dace.SDFG):
        return [(type(n).__name__, n.label) for n, _ in sdfg.all_nodes_recursive()]

    base = build()
    base.validate()

    orders = []
    for _ in range(8):
        sdfg = copy.deepcopy(base)
        assert sdfg.apply_transformations_repeated(AugAssignToWCR, permissive=False) == 1
        orders.append(node_order(sdfg))
    assert all(o == orders[0] for o in orders), f"node order varies run to run: {set(map(tuple, orders))}"

    applied = copy.deepcopy(base)
    applied.apply_transformations_repeated(AugAssignToWCR, permissive=False)
    wcrs = [e.data.wcr for st in applied.states() for e in st.edges() if e.data is not None and e.data.wcr is not None]
    assert len(wcrs) == 1 and "+" in wcrs[0], f"expected one summing WCR, got {wcrs}"

    b, c, d = np.random.rand(32), np.random.rand(32), np.random.rand(32)
    a = np.zeros(32)
    expected = b + c
    expected[0] += d[0]
    applied(A=a, B=b, C=c, D=d)
    assert np.allclose(a, expected), f"{a[:2]} != {expected[:2]}"


def _rmw_with_tasklet_delta(also_write_accumulator: bool):
    """``acc[k] = acc[k] + f(b[k])`` where the delta reaches the augassign from another tasklet
    through a transient scalar. Optionally give the read-side accumulator an in-edge, which is
    what makes ``apply`` fission the state.
    """
    sdfg = dace.SDFG(f"rmw_tasklet_delta_{int(also_write_accumulator)}")
    sdfg.add_array("acc", [8], dace.float64)
    sdfg.add_array("b", [8], dace.float64)
    sdfg.add_scalar("delta_value", dace.float64, transient=True)
    sdfg.add_symbol("k", dace.int64)
    state = sdfg.add_state("main", is_start_block=True)

    read = state.add_access("acc")
    write = state.add_access("acc")
    delta = state.add_tasklet("delta", {"__inp": None}, {"__out": None}, "__out = __inp * 2.0")
    delta_value = state.add_access("delta_value")
    augassign = state.add_tasklet("augassign", {"__in1": None, "__in2": None}, {"__out": None}, "__out = __in1 + __in2")

    state.add_edge(state.add_access("b"), None, delta, "__inp", dace.Memlet("b[k]"))
    state.add_edge(delta, "__out", delta_value, None, dace.Memlet("delta_value"))
    state.add_edge(delta_value, None, augassign, "__in2", dace.Memlet("delta_value"))
    state.add_edge(read, None, augassign, "__in1", dace.Memlet("acc[k]"))
    state.add_edge(augassign, "__out", write, None, dace.Memlet("acc[k]"))
    if also_write_accumulator:
        seed = state.add_tasklet("seed", {}, {"__out": None}, "__out = 1.0")
        state.add_edge(seed, "__out", read, None, dace.Memlet("acc[k]"))
    sdfg.validate()
    return sdfg


def test_aug_assign_matches_rmw_whose_delta_comes_from_a_tasklet():
    """A non-AccessNode delta producer must not block the match when no fission is needed.

    ``apply`` only relocates the producer chain when the accumulator is ALSO written in this state;
    with nothing writing it, the chain stays put and its shape is irrelevant. The unstructured-grid
    assembly ``Lx[src[i]] += flux[i]`` arrives exactly like this after the pipeline stages its
    delta, and refusing it left a plain write where an accumulation belongs: the parallel lift then
    reads the repeated indices as a write-write race and the scatter guard aborts on them.
    """
    sdfg = _rmw_with_tasklet_delta(also_write_accumulator=False)
    assert sdfg.apply_transformations_repeated(AugAssignToWCR, permissive=False) == 1
    wcrs = [e.data.wcr for st in sdfg.states() for e in st.edges() if e.data is not None and e.data.wcr is not None]
    assert len(wcrs) == 1 and "+" in wcrs[0], f"expected one summing WCR, got {wcrs}"
    sdfg.validate()


def test_aug_assign_fissions_an_access_node_delta_when_the_accumulator_is_written():
    """An accumulator written in the same state forces ``isolate_tasklet``; with the delta staged through an
    access node the producer chain moves with it, so the match applies and the accumulated value is unchanged."""
    sdfg = _rmw_with_tasklet_delta(also_write_accumulator=True)
    assert sdfg.apply_transformations_repeated(AugAssignToWCR, permissive=False) == 1
    wcrs = [e.data.wcr for st in sdfg.states() for e in st.edges() if e.data is not None and e.data.wcr is not None]
    assert len(wcrs) == 1 and "+" in wcrs[0], f"expected one summing WCR, got {wcrs}"
    sdfg.validate()
    acc = np.zeros(8)
    b = np.arange(8, dtype=np.float64)
    sdfg(acc=acc, b=b, k=3)
    assert acc[3] == 1.0 + 2.0 * b[3]


def fission_wcr_copy_sdfg(name: str, boundary: bool) -> dace.SDFG:
    """``X -wcr-> Y`` feeding an update whose accumulator is written by a seed; optionally make X and Y boundary."""
    sdfg = dace.SDFG(name)
    for arr in ("acc", "X", "Y"):
        sdfg.add_array(arr, [1], dace.float64)
    if boundary:
        for arr in ("Z", "W"):
            sdfg.add_array(arr, [1], dace.float64)
    state = sdfg.add_state("main")
    seed = state.add_tasklet("seed", {}, {"o"}, "o = 1.0")
    acc_read = state.add_access("acc")
    state.add_edge(seed, "o", acc_read, None, dace.Memlet("acc[0]"))
    update = state.add_tasklet("update", {"a", "d", "e"}, {"o"}, "o = a + (d + e)")
    state.add_edge(acc_read, None, update, "a", dace.Memlet("acc[0]"))
    x = state.add_read("X")
    y = state.add_access("Y")
    state.add_edge(y, None, update, "d", dace.Memlet("Y[0]"))
    state.add_edge(x, None, update, "e", dace.Memlet("X[0]"))
    state.add_edge(update, "o", state.add_write("acc"), None, dace.Memlet("acc[0]"))
    state.add_edge(x, None, y, None, dace.Memlet("[0] -> Y[0]", wcr="lambda a, b: a + b"))
    if boundary:
        other = state.add_tasklet("other", {"i"}, {"o"}, "o = 3.0 * i")
        state.add_edge(x, None, other, "i", dace.Memlet("X[0]"))
        state.add_edge(other, "o", state.add_write("Z"), None, dace.Memlet("Z[0]"))
        other2 = state.add_tasklet("other2", {"i"}, {"o"}, "o = 2.0 * i")
        state.add_edge(y, None, other2, "i", dace.Memlet("Y[0]"))
        state.add_edge(other2, "o", state.add_write("W"), None, dace.Memlet("W[0]"))
    return sdfg


@pytest.mark.parametrize("boundary", [False, True])
def test_aug_assign_fission_runs_a_moved_wcr_copy_once(boundary):
    """A WCR copy between moved nodes runs once: in the new state when interior, in the old state when boundary."""
    sdfg = fission_wcr_copy_sdfg(f"aug_assign_moved_wcr_copy_{int(boundary)}", boundary)
    assert sdfg.apply_transformations_repeated(AugAssignToWCR, permissive=False) == 1
    sdfg.validate()
    wcr_copies = [
        e
        for st in sdfg.states()
        for e in st.edges()
        if e.data is not None and e.data.wcr is not None and e.data.data == "Y"
    ]
    assert len(wcr_copies) == 1, f"expected one WCR copy, got {len(wcr_copies)}"
    acc, X, Y = np.array([1.0]), np.array([2.0]), np.array([5.0])
    args = {"acc": acc, "X": X, "Y": Y}
    if boundary:
        args["Z"], args["W"] = np.zeros(1), np.zeros(1)
    sdfg(**args)
    assert np.allclose([acc[0], Y[0]], [10.0, 7.0])
    if boundary:
        assert np.allclose([args["Z"][0], args["W"][0]], [6.0, 14.0])


def test_aug_assign_keeps_the_other_read_of_the_same_array():
    """``A[i] = A[i - 1] + A[i]``: both operands read A, and only the one reading the written slice is the
    accumulator. Taking the left operand instead dropped ``A[i - 1]`` from the sum."""
    sdfg = dace.SDFG("aug_assign_same_array_other_slice")
    sdfg.add_array("A", [8], dace.float64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("carry", {"prev", "cur"}, {"out"}, "out = prev + cur")
    read = state.add_read("A")
    state.add_edge(read, None, tasklet, "prev", dace.Memlet("A[3]"))
    state.add_edge(read, None, tasklet, "cur", dace.Memlet("A[4]"))
    state.add_edge(tasklet, "out", state.add_write("A"), None, dace.Memlet("A[4]"))
    assert sdfg.apply_transformations_repeated(AugAssignToWCR) == 1
    remaining = [e.data.subset for e in state.in_edges(tasklet)]
    assert [str(s) for s in remaining] == ["3"], remaining
    a = np.arange(8, dtype=np.float64)
    sdfg(A=a)
    assert a[4] == 3.0 + 4.0


def test_aug_assign_fission_keeps_the_binding_of_a_view_left_behind():
    """mixed_precision_ir's ``y[i] -= Alu[i, :i] @ y[:i]``: the read view of ``y`` also feeds a producer that stays
    in the first state, so its copy there must keep the edge binding it to ``y``, not dangle."""
    sdfg = dace.SDFG("aug_assign_fission_shared_view")
    sdfg.add_array("y", [8], dace.float64)
    sdfg.add_view("yv", [8], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state()
    read = state.add_access("yv")
    state.add_edge(state.add_read("y"), None, read, "views", dace.Memlet("y[0:8]"))
    head = state.add_tasklet("head", {"h": None}, {"o": None}, "o = 2.0 * h")
    state.add_edge(read, None, head, "h", dace.Memlet("yv[0]"))
    delta = state.add_access("s")
    state.add_edge(head, "o", delta, None, dace.Memlet("s[0]"))
    sub = state.add_tasklet("sub", {"cur": None, "d": None}, {"out": None}, "out = cur - d")
    state.add_edge(read, None, sub, "cur", dace.Memlet("yv[3]"))
    state.add_edge(delta, None, sub, "d", dace.Memlet("s[0]"))
    write = state.add_access("yv")
    state.add_edge(sub, "out", write, None, dace.Memlet("yv[3]"))
    state.add_edge(write, "views", state.add_write("y"), None, dace.Memlet("y[0:8]"))
    assert sdfg.apply_transformations_repeated(AugAssignToWCR) == 1
    sdfg.validate()
    y = np.arange(1.0, 9.0)
    expected = y.copy()
    expected[3] -= 2.0 * y[0]
    sdfg(y=y)
    assert np.array_equal(y, expected), y


def test_isolating_an_accumulate_read_through_a_shared_view_keeps_the_views_source():
    """mixed_precision_ir's ``y[i] -= Alu[i, :i] @ y[:i]``: the accumulator is read through a view that also
    feeds the other operand. Isolating the accumulate duplicates that view, and the copy needs its own source."""
    sdfg = dace.SDFG("aug_assign_through_shared_view")
    sdfg.add_array("y", [4], dace.float64)
    sdfg.add_view("yv", [4], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)
    state = sdfg.add_state()
    yv_read = state.add_access("yv")
    state.add_edge(state.add_read("y"), None, yv_read, "views", dace.Memlet("y[0:4]"))
    peek = state.add_tasklet("peek", {"a"}, {"o"}, "o = 2.0 * a")
    t = state.add_access("t")
    state.add_edge(yv_read, None, peek, "a", dace.Memlet("yv[0]"))
    state.add_edge(peek, "o", t, None, dace.Memlet("t[0]"))
    sub = state.add_tasklet("sub", {"acc", "d"}, {"o"}, "o = acc - d")
    state.add_edge(yv_read, None, sub, "acc", dace.Memlet("yv[1]"))
    state.add_edge(t, None, sub, "d", dace.Memlet("t[0]"))
    yv_write = state.add_access("yv")
    state.add_edge(sub, "o", yv_write, None, dace.Memlet("yv[1]"))
    state.add_edge(yv_write, "views", state.add_write("y"), None, dace.Memlet("y[0:4]"))
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(AugAssignToWCR) == 1
    sdfg.validate()
    # Reverting the WCR (RevertNonReductionWCR) must find a write view, not a read view left behind.
    assert sdfg.apply_transformations_repeated(WCRToAugAssign) == 1
    sdfg.validate()
    y = np.arange(1, 5, dtype=np.float64)
    sdfg(y=y)
    assert np.array_equal(y, [1.0, 0.0, 3.0, 4.0])


def test_aug_assign_python_logical_or():
    """``a = a or k`` on booleans becomes a logical-or WCR."""
    sdfg = dace.SDFG("aug_assign_python_or")
    sdfg.add_array("A", [1], dace.bool_)
    sdfg.add_array("B", [8], dace.bool_)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "update",
        {"i": "0:8"},
        {"a": dace.Memlet("A[0]"), "k": dace.Memlet("B[i]")},
        "b = a or k",
        {"b": dace.Memlet("A[0]")},
        external_edges=True,
    )
    assert sdfg.apply_transformations_repeated(AugAssignToWCR, permissive=True) == 1
    B = np.zeros(8, dtype=np.bool_)
    B[5] = True
    A = np.array([False])
    sdfg(A=A, B=B)
    assert A[0]


@pytest.mark.parametrize("update,reference", [("max(a, k)", np.maximum), ("min(k, a)", np.minimum)])
def test_aug_assign_python_min_max(update, reference):
    """A Python ``a = max(a, k)`` / ``min`` update becomes a max / min WCR, and the result does not move."""
    sdfg = dace.SDFG(f"aug_assign_python_{update[:3]}")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    state = sdfg.add_state()
    _, entry, exit_node = state.add_mapped_tasklet(
        "update",
        {"i": "0:8"},
        {"a": dace.Memlet("A[0]"), "k": dace.Memlet("B[i]")},
        f"b = {update}",
        {"b": dace.Memlet("A[0]")},
        external_edges=True,
    )
    assert sdfg.apply_transformations_repeated(AugAssignToWCR, permissive=True) == 1
    wcr = next(e.data.wcr for e in state.edges() if e.data.wcr is not None)
    assert update[:3] in wcr

    B = np.arange(8, dtype=np.float64) - 3.0
    A = np.array([0.5])
    sdfg(A=A, B=B)
    assert A[0] == reference.reduce(np.concatenate(([0.5], B)))


def test_aug_assign_python_reads_another_element():
    """``A[0] = A[1] + k`` reads another element than it writes, so it is no update."""
    sdfg = dace.SDFG("aug_assign_python_other_element")
    sdfg.add_array("A", [2], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state()
    t = state.add_tasklet("t", {"a", "k"}, {"b"}, "b = a + k")
    state.add_edge(state.add_read("A"), None, t, "a", dace.Memlet("A[1]"))
    state.add_edge(state.add_read("B"), None, t, "k", dace.Memlet("B[0]"))
    state.add_edge(t, "b", state.add_write("A"), None, dace.Memlet("A[0]"))
    assert sdfg.apply_transformations_repeated(AugAssignToWCR) == 0


def test_aug_assign_python_reads_another_array():
    """In a map, ``A[0] = B[0] + A[1]``: ``B[0]`` sits at the written index of another array, so it is no update."""
    sdfg = dace.SDFG("aug_assign_python_other_array")
    sdfg.add_array("A", [2], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "t",
        {"i": "0:4"},
        {"b": dace.Memlet("B[0]"), "a": dace.Memlet("A[1]")},
        "o = b + a",
        {"o": dace.Memlet("A[0]")},
        external_edges=True,
    )
    assert sdfg.apply_transformations_repeated(AugAssignToWCR) == 0


def test_aug_assign_python_after_a_write_fissions_the_state():
    """The accumulator is written earlier in the same state, so the update moves to a state of its own first."""
    sdfg = dace.SDFG("aug_assign_python_isolate")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state()
    init = state.add_tasklet("init", {}, {"o"}, "o = 1.0")
    acc = state.add_access("A")
    state.add_edge(init, "o", acc, None, dace.Memlet("A[0]"))
    update = state.add_tasklet("update", {"a", "k"}, {"b"}, "b = max(a, k)")
    state.add_edge(acc, None, update, "a", dace.Memlet("A[0]"))
    state.add_edge(state.add_read("B"), None, update, "k", dace.Memlet("B[0]"))
    state.add_edge(update, "b", state.add_write("A"), None, dace.Memlet("A[0]"))
    assert sdfg.apply_transformations_repeated(AugAssignToWCR) == 1
    A, B = np.zeros(1), np.array([3.0])
    sdfg(A=A, B=B)
    assert A[0] == 3.0


def combine_copyback_sdfg(name: str, seeded: bool) -> dace.SDFG:
    """``mid = max(A[1], X); A[1] = mid`` through a copy tasklet, after ``A[1] = 1`` when ``seeded``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [2], dace.float64)
    sdfg.add_array("X", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_transient("mid", [1], dace.float64)
    state = sdfg.add_state("update")
    acc = state.add_access("A")
    if seeded:
        seed = state.add_tasklet("seed", {}, {"o"}, "o = 1.0")
        state.add_edge(seed, "o", acc, None, dace.Memlet("A[1]"))
    mid = state.add_access("mid")
    combine = state.add_tasklet("combine", {"q", "x"}, {"o"}, "o = max(q, x)")
    state.add_edge(acc, None, combine, "q", dace.Memlet("A[1]"))
    state.add_edge(state.add_read("X"), None, combine, "x", dace.Memlet("X[0]"))
    state.add_edge(combine, "o", mid, None, dace.Memlet("mid[0]"))
    copy_back = state.add_tasklet("copy_back", {"q"}, {"o"}, "o = q")
    state.add_edge(mid, None, copy_back, "q", dace.Memlet("mid[0]"))
    state.add_edge(copy_back, "o", state.add_write("A"), None, dace.Memlet("A[1]"))
    return sdfg


def test_combine_copyback_after_a_write_keeps_the_load_ordering_it():
    assert combine_copyback_sdfg("combine_seeded", True).apply_transformations_repeated(AugAssignToWCR) == 0


def test_combine_copyback_keeps_a_slice_another_state_reads():
    sdfg = combine_copyback_sdfg("combine_read_later", False)
    later = sdfg.add_state_after(sdfg.start_state, "later")
    later.add_nedge(later.add_read("mid"), later.add_write("B"), dace.Memlet("mid[0] -> [0]"))
    assert sdfg.apply_transformations_repeated(AugAssignToWCR) == 0


def test_aug_assign_in_a_nested_body_keeps_a_read_ordering_it_behind_a_write():
    body = dace.SDFG("ordered_nest_body")
    body.add_array("A", [1], dace.float64)
    inner = body.add_state()
    double = inner.add_tasklet("double", {"a"}, {"b"}, "b = a * 2")
    inner.add_edge(inner.add_read("A"), None, double, "a", dace.Memlet("A[0]"))
    inner.add_edge(double, "b", inner.add_write("A"), None, dace.Memlet("A[0]"))
    sdfg = dace.SDFG("ordered_nest")
    sdfg.add_array("A", [1], dace.float64)
    state = sdfg.add_state()
    acc = state.add_access("A")
    nest = state.add_nested_sdfg(body, {"A": None}, {"A": None})
    state.add_edge(acc, None, nest, "A", dace.Memlet("A[0]"))
    state.add_edge(nest, "A", state.add_write("A"), None, dace.Memlet("A[0]"))
    seed = state.add_tasklet("seed", {}, {"o"}, "o = 3.0")
    state.add_edge(seed, "o", acc, None, dace.Memlet("A[0]"))
    assert body.apply_transformations_repeated(AugAssignToWCR) == 1
    assert state.in_edges(nest), "the seed must stay ordered before the nest"


def test_aug_assign_fission_moves_the_whole_map_of_a_multi_tasklet_update():
    """warpx's ``Jx[...] += djr * xy`` after map fusion: the accumulator is written by an earlier map of the state and
    the updating map holds the delta's tasklet next to the update, so the fission moves the whole map."""
    sdfg = dace.SDFG("aug_assign_multi_tasklet_isolate")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    sdfg.add_transient("d", [1], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "init", {"i": "0:8"}, {"b": dace.Memlet("B[i]")}, "o = b", {"o": dace.Memlet("A[i]")}, external_edges=True
    )
    acc = next(n for n in state.data_nodes() if n.data == "A")
    me, mx = state.add_map("update", {"i": "0:8"})
    delta = state.add_tasklet("delta", {"b"}, {"o"}, "o = 2.0 * b")
    update = state.add_tasklet("update", {"a", "k"}, {"o"}, "o = a + k")
    d = state.add_access("d")
    state.add_memlet_path(state.add_read("B"), me, delta, dst_conn="b", memlet=dace.Memlet("B[i]"))
    state.add_edge(delta, "o", d, None, dace.Memlet("d[0]"))
    state.add_edge(d, None, update, "k", dace.Memlet("d[0]"))
    state.add_memlet_path(acc, me, update, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(update, mx, state.add_write("A"), src_conn="o", memlet=dace.Memlet("A[i]"))
    assert sdfg.apply_transformations_repeated(AugAssignToWCR, permissive=True) == 1
    sdfg.validate()
    A, B = np.zeros(8), np.arange(8, dtype=np.float64)
    sdfg(A=A, B=B)
    assert np.allclose(A, 3.0 * B)


@pytest.mark.parametrize("code,expected", [("o = x - acc", lambda b, c: c - b), ("o = acc - x", lambda b, c: b - c)])
def test_aug_assign_python_subtraction_keeps_its_operand_order(code, expected):
    """``b = c - b`` is no update of ``b``; ``b = b - c`` is, and becomes a sum of ``-c``."""
    sdfg = dace.SDFG("subtraction_order")
    sdfg.add_array("b", [1], dace.float64)
    sdfg.add_array("c", [1], dace.float64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("t", {"x", "acc"}, {"o"}, code)
    state.add_edge(state.add_read("c"), None, tasklet, "x", dace.Memlet("c[0]"))
    state.add_edge(state.add_read("b"), None, tasklet, "acc", dace.Memlet("b[0]"))
    state.add_edge(tasklet, "o", state.add_write("b"), None, dace.Memlet("b[0]"))
    sdfg.apply_transformations_repeated(AugAssignToWCR)
    assert all("a - b" not in (e.data.wcr or "") for e in state.edges())
    b, c = np.array([3.0]), np.array([10.0])
    reference = expected(b.copy(), c)
    sdfg(b=b, c=c)
    assert np.allclose(b, reference)


def _update_of_a(code: str, language: dace.Language) -> tuple[dace.SDFG, dace.nodes.Tasklet]:
    """``A[0] = <code>`` over connectors ``a`` (``A[0]``) and ``b`` (``B[0]``)."""
    sdfg = dace.SDFG("update_of_a")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("t", {"a", "b"}, {"o"}, code, language=language)
    state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[0]"))
    state.add_edge(state.add_read("B"), None, tasklet, "b", dace.Memlet("B[0]"))
    state.add_edge(tasklet, "o", state.add_write("A"), None, dace.Memlet("A[0]"))
    return sdfg, tasklet


@pytest.mark.parametrize(
    "code, language",
    [
        ("o = a * b + 1.0;", dace.Language.CPP),
        ("o = a - b + 1.0;", dace.Language.CPP),
        ("o = b - a;", dace.Language.CPP),
        ("o = a + a * b", dace.Language.Python),
    ],
)
def test_aug_assign_refuses_what_is_no_update_of_the_accumulator(code, language):
    sdfg, _ = _update_of_a(code, language)

    assert sdfg.apply_transformations_repeated(AugAssignToWCR) == 0


@pytest.mark.parametrize(
    "code, reference",
    [("o = a - (b + 1.0);", lambda a, b: a - (b + 1.0)), ("o = (b * 2.0) + a;", lambda a, b: a + b * 2.0)],
)
def test_aug_assign_cpp_keeps_the_increment_as_written(code, reference):
    sdfg, tasklet = _update_of_a(code, dace.Language.CPP)
    A, B = np.array([5.0]), np.array([3.0])
    expected = reference(A[0], B[0])

    assert sdfg.apply_transformations_repeated(AugAssignToWCR) == 1
    assert list(tasklet.in_connectors) == ["b"]
    sdfg(A=A, B=B)
    assert A[0] == expected


def test_python_update_reads_the_update_of_a_python_tasklet_only():
    """``out = acc + inc`` reading the element it writes is ``("+", acc edge, inc)``; a C++ tasklet is None."""
    sdfg = dace.SDFG("python_update")
    sdfg.add_array("A", [4], dace.float64)
    state = sdfg.add_state()
    updates = {}
    for language, code in ((dace.Language.Python, "b = a + 2.0"), (dace.Language.CPP, "b = a + 2.0;")):
        tasklet = state.add_tasklet("t", {"a"}, {"b"}, code, language=language)
        read = state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[1]"))
        write = state.add_edge(tasklet, "b", state.add_write("A"), None, dace.Memlet("A[1]"))
        updates[language] = (AugAssignToWCR.python_update(tasklet, [read], write, sdfg), read)

    (op, edge, inc), read = updates[dace.Language.Python]
    assert (op, edge, dace.frontend.python.astutils.unparse(inc)) == ("+", read, "2.0")
    assert updates[dace.Language.CPP][0] is None


# Reproducer (never remove): the three-argument call of released dace-fortran raised TypeError (2.0.0a11, CI fortran)
@pytest.mark.parametrize(
    "dtype, code, is_update",
    [
        (None, "o = max(x, m)", False),
        (None, "o = max(m, x)", True),
        (None, "o = x + m", True),
        (dace.float64, "o = max(x, m)", False),
        (dace.float64, "o = max(m, x)", True),
        (dace.int64, "o = max(x, m)", True),
        (dace.int64, "o = max(m, x)", True),
    ],
    ids=str,
)
def test_python_update_without_an_sdfg_reads_the_type_of_the_connector(dtype, code: str, is_update: bool):
    sdfg = dace.SDFG("python_update_three_arguments")
    sdfg.add_array("M", [1], dtype or dace.int64)
    sdfg.add_array("X", [1], dtype or dace.int64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("t", {"x": dtype, "m": dtype}, {"o": dtype}, code)
    reads = [
        state.add_edge(state.add_read("X"), None, tasklet, "x", dace.Memlet("X[0]")),
        state.add_edge(state.add_read("M"), None, tasklet, "m", dace.Memlet("M[0]")),
    ]
    write = state.add_edge(tasklet, "o", state.add_write("M"), None, dace.Memlet("M[0]"))

    assert (AugAssignToWCR.python_update(tasklet, reads, write) is not None) == is_update


# Reproducer (never remove): max(x, m) of a float became the update max(m, x), which loses a NaN in x (1.2.1)
@pytest.mark.parametrize(
    "dtype, call, is_update",
    [
        (dace.float64, "max(x, m)", False),
        (dace.float64, "min(x, m)", False),
        (dace.float64, "max(m, x)", True),
        (dace.int64, "max(x, m)", True),
    ],
    ids=str,
)
def test_only_an_order_that_keeps_the_nan_is_an_update_of_the_accumulator(dtype, call: str, is_update: bool):
    tasklet = dace.nodes.Tasklet("t", {"x", "m"}, {"o"}, f"o = {call}")
    assert (AugAssignToWCR.name_increment(tasklet, "o", "m", dtype) is not None) == is_update


if __name__ == "__main__":
    for code, is_update in (("o = max(x, m)", False), ("o = max(m, x)", True), ("o = x + m", True)):
        test_python_update_without_an_sdfg_takes_the_element_for_a_float(code, is_update)
    test_aug_assign_python_logical_or()
    test_aug_assign_tasklet_lhs()
    test_aug_assign_tasklet_lhs_brackets()
    test_aug_assign_tasklet_rhs()
    test_aug_assign_tasklet_rhs_brackets()
    test_aug_assign_tasklet_lhs_cpp()
    test_aug_assign_tasklet_lhs_brackets_cpp()
    test_aug_assign_tasklet_rhs_brackets_cpp()
    test_aug_assign_tasklet_func_lhs_cpp()
    test_aug_assign_tasklet_func_rhs_cpp()
    test_aug_assign_free_map()
    test_aug_assign_state_fission_map()
    test_free_map_permissive()
    test_an_integer_update_by_a_loop_iterator_converts_where_the_iterator_fits("o = min(x, k)", dace.int32, True)
    test_an_integer_update_by_a_loop_iterator_converts_where_the_iterator_fits("o = x + k", dace.int32, True)
    test_an_integer_update_by_a_loop_iterator_converts_where_the_iterator_fits("o = x + k", dace.int64, True)
    test_an_integer_update_by_a_loop_iterator_converts_where_the_iterator_fits("o = max(x, k)", dace.int64, False)
    test_aug_assign_same_inconns()
    test_aug_assign_copy_wrapped_rmw_match()
    test_aug_assign_copy_wrapped_rmw_value_and_parallelize()
    test_aug_assign_copy_wrapped_rmw_max()
    test_aug_assign_copy_wrapped_rmw_subtract_left_only()
    test_aug_assign_refuses_cross_element_operand()
    test_aug_assign_cross_element_operand_trisolv_shape()
    test_aug_assign_combine_copyback_map()
    test_aug_assign_state_fission_is_order_stable()
    test_aug_assign_matches_rmw_whose_delta_comes_from_a_tasklet()
    test_aug_assign_fissions_an_access_node_delta_when_the_accumulator_is_written()
    test_aug_assign_fission_runs_a_moved_wcr_copy_once(False)
    test_aug_assign_fission_runs_a_moved_wcr_copy_once(True)
    test_aug_assign_keeps_the_other_read_of_the_same_array()
    test_aug_assign_fission_keeps_the_binding_of_a_view_left_behind()
    test_isolating_an_accumulate_read_through_a_shared_view_keeps_the_views_source()
    test_aug_assign_python_after_a_write_fissions_the_state()
    test_combine_copyback_after_a_write_keeps_the_load_ordering_it()
    test_combine_copyback_keeps_a_slice_another_state_reads()
    test_aug_assign_in_a_nested_body_keeps_a_read_ordering_it_behind_a_write()
    test_aug_assign_fission_moves_the_whole_map_of_a_multi_tasklet_update()
    test_aug_assign_python_min_max("max(a, k)", np.maximum)
    test_aug_assign_python_min_max("min(k, a)", np.minimum)
    test_aug_assign_python_reads_another_element()
    test_aug_assign_python_reads_another_array()
    test_aug_assign_python_subtraction_keeps_its_operand_order("o = x - acc", lambda b, c: c - b)
    test_aug_assign_in_a_nested_body_keeps_the_read_connector_a_branch_condition_uses()
    for case in (
        (dace.float64, "max(x, m)", False),
        (dace.float64, "min(x, m)", False),
        (dace.float64, "max(m, x)", True),
        (dace.int64, "max(x, m)", True),
    ):
        test_only_an_order_that_keeps_the_nan_is_an_update_of_the_accumulator(*case)
