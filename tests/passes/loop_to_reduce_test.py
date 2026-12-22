# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for LoopToReduce."""

import numpy as np
import pytest

import dace
from dace import memlet as mm
from dace.libraries.standard.nodes.reduce import Reduce
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize.idiom_recognition.carried import LiftReductions
from dace.transformation.passes.loop_to_reduce import LoopToReduce

N = dace.symbol("N")
M = dace.symbol("M")


def _count_loops(sdfg: dace.SDFG) -> int:
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, LoopRegion))


def _assert_single_sum_reduce_identity_none(sdfg: dace.SDFG):
    reduces = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Reduce)]
    assert len(reduces) == 1, reduces
    (red,) = reduces
    assert red.wcr == "lambda a, b: a + b"
    assert red.identity is None


def test_sdfg_api_sum_reduction_is_lifted():
    """Hand-built ``for i in range(N): A[0] = A[0] + B[i]``."""
    sdfg = dace.SDFG("sum_reduce_api")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [N], dace.float64)

    loop = LoopRegion("loop", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    sdfg.add_node(loop, is_start_block=True)

    body = loop.add_state("body", is_start_block=True)
    acc_r = body.add_read("A")
    arr_r = body.add_read("B")
    task = body.add_tasklet("add", {"in_a", "in_b"}, {"out"}, "out = in_a + in_b")
    acc_w = body.add_write("A")
    body.add_edge(acc_r, None, task, "in_a", mm.Memlet("A[0]"))
    body.add_edge(arr_r, None, task, "in_b", mm.Memlet("B[i]"))
    body.add_edge(task, "out", acc_w, None, mm.Memlet("A[0]"))
    sdfg.validate()
    assert _count_loops(sdfg) == 1

    lifted = LoopToReduce().apply_pass(sdfg, {})
    sdfg.validate()

    assert lifted == 1
    assert _count_loops(sdfg) == 0
    _assert_single_sum_reduce_identity_none(sdfg)


@dace.program
def _frontend_augassign_len1(A: dace.float64[1], B: dace.float64[N]):
    for i in range(N):
        A[0] += B[i]


def test_frontend_augassign_length1_array_is_lifted():
    sdfg = _frontend_augassign_len1.to_sdfg(simplify=True)
    sdfg.validate()
    assert _count_loops(sdfg) >= 1

    lifted = LoopToReduce().apply_pass(sdfg, {})
    sdfg.validate()

    assert lifted and lifted >= 1
    _assert_single_sum_reduce_identity_none(sdfg)


@dace.program
def _frontend_augassign_slice(C: dace.float64[M], B: dace.float64[N]):
    for i in range(N):
        C[3] += B[i]


def test_frontend_augassign_array_slice_is_lifted():
    """``C[k] += B[i]`` with ``C`` multi-element and ``k=3`` loop-invariant.

    Exercises the multi-element-accumulator path: the reduction's output
    memlet must target the single slice ``C[3:4]``, not ``[0:0]``.
    """
    sdfg = _frontend_augassign_slice.to_sdfg(simplify=True)
    sdfg.validate()
    assert _count_loops(sdfg) >= 1

    lifted = LoopToReduce().apply_pass(sdfg, {})
    sdfg.validate()

    assert lifted and lifted >= 1
    _assert_single_sum_reduce_identity_none(sdfg)

    reduces = [(n, g) for n, g in sdfg.all_nodes_recursive() if isinstance(n, Reduce)]
    (red, state) = reduces[0]
    (out_edge,) = state.out_edges(red)
    assert out_edge.data.data == "C"
    assert str(out_edge.data.subset) in {"3", "3:4", "3:3"}


def _build_interstate_reduction_sdfg(offset_expr: str):
    """Loop body = 2 empty states + interstate edge ``{accum: accum + B[<offset>]}``."""
    sdfg = dace.SDFG(f"interstate_sum_{offset_expr.replace(' ', '').replace('-', 'm')}")
    sdfg.add_symbol("accum", dace.float64)
    sdfg.add_array("B", [N], dace.float64)

    pre = sdfg.add_state("pre", is_start_block=True)
    loop = LoopRegion("loop", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(pre, loop, dace.InterstateEdge())
    s1 = loop.add_state("s1", is_start_block=True)
    s2 = loop.add_state("s2")
    loop.add_edge(s1, s2, dace.InterstateEdge(assignments={"accum": f"accum + B[{offset_expr}]"}))
    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge())
    return sdfg


def test_interstate_edge_direct_index_is_lifted():
    sdfg = _build_interstate_reduction_sdfg("i")
    sdfg.validate()
    assert _count_loops(sdfg) == 1

    lifted = LoopToReduce().apply_pass(sdfg, {})
    sdfg.validate()

    assert lifted == 1
    assert _count_loops(sdfg) == 0
    reduces = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Reduce)]
    assert len(reduces) == 1
    (red,) = reduces
    assert red.wcr == "lambda a, b: a + b"
    assert red.identity is None


def _build_conditional_minmax_sdfg(cond_expr: str):
    """body = ConditionalBlock(cond_expr) > branch of (2 empty states + {accum: B[i]})."""
    safe = "".join(c if c.isalnum() else "_" for c in cond_expr)
    sdfg = dace.SDFG(f"interstate_cond_{safe}")
    sdfg.add_symbol("accum", dace.float64)
    sdfg.add_array("B", [N], dace.float64)

    pre = sdfg.add_state("pre", is_start_block=True)
    loop = LoopRegion("loop", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(pre, loop, dace.InterstateEdge())

    cb = ConditionalBlock("cb")
    loop.add_node(cb, is_start_block=True)
    branch = ControlFlowRegion("branch", sdfg=sdfg)
    cb.add_branch(CodeBlock(cond_expr), branch)
    s1 = branch.add_state("s1", is_start_block=True)
    s2 = branch.add_state("s2")
    branch.add_edge(s1, s2, dace.InterstateEdge(assignments={"accum": "B[i]"}))

    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge())
    return sdfg


def _assert_single_reduce_with_wcr(sdfg: dace.SDFG, expected_wcr: str):
    reduces = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Reduce)]
    assert len(reduces) == 1, reduces
    (red,) = reduces
    assert red.wcr == expected_wcr, red.wcr
    assert red.identity is None


def test_conditional_interstate_gt_lifts_to_max():
    for cond in ("B[i] > accum", "accum < B[i]", "B[i] >= accum", "accum <= B[i]"):
        sdfg = _build_conditional_minmax_sdfg(cond)
        sdfg.validate()
        assert _count_loops(sdfg) == 1
        lifted = LoopToReduce().apply_pass(sdfg, {})
        sdfg.validate()
        assert lifted == 1, cond
        assert _count_loops(sdfg) == 0
        _assert_single_reduce_with_wcr(sdfg, "lambda a, b: max(a, b)")


def test_conditional_interstate_lt_lifts_to_min():
    for cond in ("B[i] < accum", "accum > B[i]", "B[i] <= accum", "accum >= B[i]"):
        sdfg = _build_conditional_minmax_sdfg(cond)
        sdfg.validate()
        assert _count_loops(sdfg) == 1
        lifted = LoopToReduce().apply_pass(sdfg, {})
        sdfg.validate()
        assert lifted == 1, cond
        assert _count_loops(sdfg) == 0
        _assert_single_reduce_with_wcr(sdfg, "lambda a, b: min(a, b)")


def test_conditional_interstate_unrelated_array_is_not_lifted():
    """Guard compares a different array than the assignment — reject."""
    sdfg = dace.SDFG("interstate_cond_mismatched")
    sdfg.add_symbol("accum", dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_array("C", [N], dace.float64)
    pre = sdfg.add_state("pre", is_start_block=True)
    loop = LoopRegion("loop", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(pre, loop, dace.InterstateEdge())
    cb = ConditionalBlock("cb")
    loop.add_node(cb, is_start_block=True)
    branch = ControlFlowRegion("branch", sdfg=sdfg)
    cb.add_branch(CodeBlock("C[i] > accum"), branch)
    s1 = branch.add_state("s1", is_start_block=True)
    s2 = branch.add_state("s2")
    branch.add_edge(s1, s2, dace.InterstateEdge(assignments={"accum": "B[i]"}))
    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge())
    sdfg.validate()

    assert LoopToReduce().apply_pass(sdfg, {}) is None
    assert _count_loops(sdfg) == 1


def _build_interstate_binop_sdfg(rhs_expr: str, accum_dtype=dace.int32, arr_dtype=dace.int32):
    """Loop body = 2 empty states + interstate edge ``{accum: rhs_expr}``."""
    safe = "".join(c if c.isalnum() else "_" for c in rhs_expr)
    sdfg = dace.SDFG(f"interstate_binop_{safe}")
    sdfg.add_symbol("accum", accum_dtype)
    sdfg.add_array("B", [N], arr_dtype)
    pre = sdfg.add_state("pre", is_start_block=True)
    loop = LoopRegion("loop", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(pre, loop, dace.InterstateEdge())
    s1 = loop.add_state("s1", is_start_block=True)
    s2 = loop.add_state("s2")
    loop.add_edge(s1, s2, dace.InterstateEdge(assignments={"accum": rhs_expr}))
    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge())
    return sdfg


def test_interstate_edge_bitwise_or_is_lifted():
    """``{accum: accum | B[i]}`` -> Reduce with ``|`` WCR."""
    sdfg = _build_interstate_binop_sdfg("accum | B[i]")
    sdfg.validate()
    assert _count_loops(sdfg) == 1
    lifted = LoopToReduce().apply_pass(sdfg, {})
    sdfg.validate()
    assert lifted == 1
    _assert_single_reduce_with_wcr(sdfg, "lambda a, b: a | b")


def test_interstate_edge_bitwise_and_is_lifted():
    """``{accum: accum & B[i]}`` -> Reduce with ``&`` WCR."""
    sdfg = _build_interstate_binop_sdfg("accum & B[i]")
    sdfg.validate()
    assert _count_loops(sdfg) == 1
    lifted = LoopToReduce().apply_pass(sdfg, {})
    sdfg.validate()
    assert lifted == 1
    _assert_single_reduce_with_wcr(sdfg, "lambda a, b: a & b")


def test_interstate_edge_logical_or_is_lifted():
    """``{accum: accum or B[i]}`` -> Reduce with ``|`` WCR."""
    sdfg = _build_interstate_binop_sdfg("accum or B[i]")
    sdfg.validate()
    assert _count_loops(sdfg) == 1
    lifted = LoopToReduce().apply_pass(sdfg, {})
    sdfg.validate()
    assert lifted == 1
    _assert_single_reduce_with_wcr(sdfg, "lambda a, b: a | b")


def test_interstate_edge_logical_and_is_lifted():
    """``{accum: accum and B[i]}`` -> Reduce with ``&`` WCR."""
    sdfg = _build_interstate_binop_sdfg("accum and B[i]")
    sdfg.validate()
    assert _count_loops(sdfg) == 1
    lifted = LoopToReduce().apply_pass(sdfg, {})
    sdfg.validate()
    assert lifted == 1
    _assert_single_reduce_with_wcr(sdfg, "lambda a, b: a & b")


def test_tasklet_body_boolop_or_is_lifted():
    """Tasklet body ``out = a or b`` lifts to an OR reduction."""
    sdfg = dace.SDFG("tasklet_boolop_or")
    sdfg.add_array("A", [1], dace.int32)
    sdfg.add_array("B", [N], dace.int32)
    loop = LoopRegion("loop", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    r_a = state.add_read("A")
    r_b = state.add_read("B")
    w_a = state.add_write("A")
    t = state.add_tasklet("or_t", {"a", "b"}, {"o"}, "o = a or b")
    state.add_edge(r_a, None, t, "a", mm.Memlet("A[0]"))
    state.add_edge(r_b, None, t, "b", mm.Memlet("B[i]"))
    state.add_edge(t, "o", w_a, None, mm.Memlet("A[0]"))
    sdfg.validate()
    assert _count_loops(sdfg) == 1
    lifted = LoopToReduce().apply_pass(sdfg, {})
    sdfg.validate()
    assert lifted == 1
    _assert_single_reduce_with_wcr(sdfg, "lambda a, b: a | b")


def _build_any_pattern_sdfg(assign_const: str = "1", guard: str = "B[i] == 1"):
    """Mirrors FOR_l_600_c_600 (tmp_call_13): a LoopRegion whose body is a
    ConditionalBlock on an array element, with a constant-RHS assignment to
    a symbol."""
    sdfg = dace.SDFG(f"any_pattern_{assign_const}")
    sdfg.add_symbol("tmp_call_13", dace.int32)
    sdfg.add_array("B", [N], dace.int32)
    pre = sdfg.add_state("pre", is_start_block=True)
    loop = LoopRegion("loop", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(pre, loop, dace.InterstateEdge())
    cb = ConditionalBlock("cb")
    loop.add_node(cb, is_start_block=True)
    branch = ControlFlowRegion("branch", sdfg=sdfg)
    cb.add_branch(CodeBlock(guard), branch)
    s1 = branch.add_state("s1", is_start_block=True)
    s2 = branch.add_state("s2")
    branch.add_edge(s1, s2, dace.InterstateEdge(assignments={"tmp_call_13": assign_const}))
    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge())
    return sdfg


def test_any_pattern_not_lifted_without_permissive():
    """Default (non-permissive) mode leaves the ``any`` pattern alone because
    the lift assumes the guard array is 0/1-valued."""
    sdfg = _build_any_pattern_sdfg()
    sdfg.validate()
    assert _count_loops(sdfg) == 1
    assert LoopToReduce().apply_pass(sdfg, {}) is None
    assert _count_loops(sdfg) == 1


def test_any_pattern_lifts_to_or_in_permissive():
    """``{sym: "1"}`` gated by ``arr[f(i)] == 1`` lifts to a bitwise-OR
    reduction over ``arr`` in permissive mode."""
    sdfg = _build_any_pattern_sdfg(assign_const="1", guard="B[i] == 1")
    sdfg.validate()
    lifted = LoopToReduce(permissive=True).apply_pass(sdfg, {})
    sdfg.validate()
    assert lifted == 1
    assert _count_loops(sdfg) == 0
    _assert_single_reduce_with_wcr(sdfg, "lambda a, b: a | b")


def test_all_pattern_lifts_to_and_in_permissive():
    """``{sym: "0"}`` gated by ``arr[f(i)] == 0`` lifts to a bitwise-AND
    reduction in permissive mode."""
    sdfg = _build_any_pattern_sdfg(assign_const="0", guard="B[i] == 0")
    sdfg.validate()
    lifted = LoopToReduce(permissive=True).apply_pass(sdfg, {})
    sdfg.validate()
    assert lifted == 1
    assert _count_loops(sdfg) == 0
    _assert_single_reduce_with_wcr(sdfg, "lambda a, b: a & b")


def test_any_pattern_symbol_bridge_via_tmp_scalar():
    """When the accumulator is a symbol, ``_lift`` introduces a transient
    ``_red_tmp_<sym>`` scalar, seeds it from the symbol, and assigns the
    symbol back on the outgoing interstate edge."""
    from dace.libraries.standard.nodes.reduce import Reduce as _Reduce

    sdfg = _build_any_pattern_sdfg()
    LoopToReduce(permissive=True).apply_pass(sdfg, {})
    sdfg.validate()

    # Bridge scalar exists and is transient.
    bridge_names = [k for k in sdfg.arrays if k.startswith("_red_tmp_tmp_call_13")]
    assert len(bridge_names) == 1
    assert sdfg.arrays[bridge_names[0]].transient

    # Reduce writes to the bridge scalar.
    reduces = [(n, g) for n, g in sdfg.all_nodes_recursive() if isinstance(n, _Reduce)]
    assert len(reduces) == 1
    red, state = reduces[0]
    (out_edge,) = state.out_edges(red)
    assert out_edge.data.data == bridge_names[0]

    # Outgoing interstate edge assigns the original symbol from the bridge.
    for e in sdfg.all_interstate_edges():
        if "tmp_call_13" in (e.data.assignments or {}):
            assert e.data.assignments["tmp_call_13"] == bridge_names[0]
            break
    else:
        raise AssertionError("no interstate edge assigning tmp_call_13 from the bridge")


def build_guard_on_a_loop_written_array(name: str) -> dace.SDFG:
    """``m = max(m, tmp[i])`` guarded by ``tmp[i] > m`` where the loop's preamble writes ``tmp[i] = 2 * A[i]``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_array("tmp", [N], dace.float64, transient=True)
    sdfg.add_scalar("m", dace.float64, transient=True)
    pre = sdfg.add_state("pre", is_start_block=True)
    seed = pre.add_tasklet("seed", {}, {"o"}, "o = -1.0e300")
    pre.add_edge(seed, "o", pre.add_write("m"), None, mm.Memlet("m[0]"))
    loop = LoopRegion("loop", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(pre, loop, dace.InterstateEdge())
    prep = loop.add_state("prep", is_start_block=True)
    double = prep.add_tasklet("double", {"v"}, {"o"}, "o = 2.0 * v")
    prep.add_edge(prep.add_read("A"), None, double, "v", mm.Memlet("A[i]"))
    prep.add_edge(double, "o", prep.add_write("tmp"), None, mm.Memlet("tmp[i]"))
    cb = ConditionalBlock("guard")
    loop.add_node(cb)
    loop.add_edge(prep, cb, dace.InterstateEdge())
    branch = ControlFlowRegion("branch", sdfg=sdfg)
    cb.add_branch(CodeBlock("tmp[i] > m"), branch)
    body = branch.add_state("body", is_start_block=True)
    take = body.add_tasklet("take", {"v"}, {"o"}, "o = v")
    body.add_edge(body.add_read("tmp"), None, take, "v", mm.Memlet("tmp[i]"))
    body.add_edge(take, "o", body.add_write("m"), None, mm.Memlet("m[0]"))
    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge())
    store = post.add_tasklet("store", {"v"}, {"o"}, "o = v")
    post.add_edge(post.add_read("m"), None, store, "v", mm.Memlet("m[0]"))
    post.add_edge(store, "o", post.add_write("out"), None, mm.Memlet("out[0]"))
    sdfg.validate()
    return sdfg


# Reproducer: scalar_conditional_reduction reduced over an array the loop body writes (0f597d68aa)
def test_conditional_max_over_a_loop_written_array_is_not_lifted():
    sdfg = build_guard_on_a_loop_written_array("l2r_guard_on_loop_written_array")
    LoopToReduce().apply_pass(sdfg, {})
    a = np.array([1.0, 5.0, 2.0, 7.0, 3.0])
    out = np.zeros(1)
    sdfg(A=a, out=out, N=a.size)
    assert out[0] == 2.0 * a.max()


def store(state: dace.SDFGState, source: str | None, dest: str, code: str = "o = v", **memlet) -> None:
    """``dest[0] = code`` with ``v`` read from the element ``source``."""
    tasklet = state.add_tasklet("store", {"v"} if source else {}, {"o"}, code)
    if source is not None:
        state.add_edge(state.add_read(source.split("[")[0]), None, tasklet, "v", mm.Memlet(source))
    state.add_edge(tasklet, "o", state.add_write(dest), None, mm.Memlet(data=dest, subset="0", **memlet))


def staged_guard_max(
    name: str,
    fill,
    guard: str = "g > m",
    take: str = "A[i]",
    guard_dtype=dace.float64,
    index: bool = False,
    end: str = "N",
    **update,
) -> dace.SDFG:
    """``if guard: m = take`` over ``i``, where ``fill(loop, guard block)`` adds the states that compute the scalar
    ``g`` or the symbol ``k`` the guard reads. ``index`` also keeps the iteration of the update in ``at``."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_array("where", [1], dace.int64)
    sdfg.add_scalar("m", dace.float64, transient=True)
    sdfg.add_scalar("at", dace.int64, transient=True)
    sdfg.add_scalar("g", guard_dtype, transient=True)
    pre = sdfg.add_state("pre", is_start_block=True)
    store(pre, None, "m", "o = -100.0")
    store(pre, None, "at", "o = 0")
    loop = LoopRegion("loop", f"i < {end}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(pre, loop, dace.InterstateEdge(assignments={"k": "0"}))
    cb = ConditionalBlock("guard")
    loop.add_node(cb)
    fill(loop, cb)
    branch = ControlFlowRegion("branch", sdfg=sdfg)
    cb.add_branch(CodeBlock(guard), branch)
    body = branch.add_state("body", is_start_block=True)
    store(body, take, "m", **update)
    if index:
        store(body, None, "at", "o = i")
    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge())
    store(post, "m[0]", "out")
    store(post, "at[0]", "where")
    sdfg.validate()
    return sdfg


def load(source: str = "A[i]", after: dict[str, str] | None = None, **memlet):
    """One state ``g = source`` before the guard, with the assignments ``after`` on the edge between them."""

    def fill(loop: LoopRegion, cb: ConditionalBlock) -> None:
        prep = loop.add_state("prep", is_start_block=True)
        store(prep, source, "g", **memlet)
        loop.add_edge(prep, cb, dace.InterstateEdge(assignments=after or {}))

    return fill


def load_a_running_sum(loop: LoopRegion, cb: ConditionalBlock) -> None:
    """``g = g + A[i]``."""
    prep = loop.add_state("prep", is_start_block=True)
    add = prep.add_tasklet("add", {"v", "w"}, {"o"}, "o = v + w")
    prep.add_edge(prep.add_read("A"), None, add, "v", mm.Memlet("A[i]"))
    prep.add_edge(prep.add_read("g"), None, add, "w", mm.Memlet("g[0]"))
    prep.add_edge(add, "o", prep.add_write("g"), None, mm.Memlet("g[0]"))
    loop.add_edge(prep, cb, dace.InterstateEdge())


def load_every_third(loop: LoopRegion, cb: ConditionalBlock) -> None:
    """``if i % 3 == 0: g = A[i]``: in the other iterations ``g`` keeps an earlier element."""
    fork = loop.add_state("fork", is_start_block=True)
    prep = loop.add_state("prep")
    store(prep, "A[i]", "g")
    loop.add_edge(fork, prep, dace.InterstateEdge("i % 3 == 0"))
    loop.add_edge(fork, cb, dace.InterstateEdge("i % 3 != 0"))
    loop.add_edge(prep, cb, dace.InterstateEdge())


def bind_every_third(loop: LoopRegion, cb: ConditionalBlock) -> None:
    """``if i % 3 == 0: k = i``."""
    fork = loop.add_state("fork", is_start_block=True)
    join = loop.add_state("join")
    loop.add_edge(fork, join, dace.InterstateEdge("i % 3 == 0", {"k": "i"}))
    loop.add_edge(fork, cb, dace.InterstateEdge("i % 3 != 0"))
    loop.add_edge(join, cb, dace.InterstateEdge())


def bind_twice(loop: LoopRegion, cb: ConditionalBlock) -> None:
    """``k = i; k = k // 2; g = A[i - k]``."""
    first, second, prep = loop.add_state("first", is_start_block=True), loop.add_state("second"), loop.add_state("prep")
    store(prep, "A[i - k]", "g")
    loop.add_edge(first, second, dace.InterstateEdge(assignments={"k": "i"}))
    loop.add_edge(second, prep, dace.InterstateEdge(assignments={"k": "k // 2"}))
    loop.add_edge(prep, cb, dace.InterstateEdge())


def load_at_a_bound_index(loop: LoopRegion, cb: ConditionalBlock) -> None:
    """``k = i; g = A[k]``."""
    first, prep = loop.add_state("first", is_start_block=True), loop.add_state("prep")
    store(prep, "A[k]", "g")
    loop.add_edge(first, prep, dace.InterstateEdge(assignments={"k": "i"}))
    loop.add_edge(prep, cb, dace.InterstateEdge())


def bind_index(loop: LoopRegion, cb: ConditionalBlock) -> None:
    """``k = i``."""
    loop.add_edge(loop.add_state("first", is_start_block=True), cb, dace.InterstateEdge(assignments={"k": "i"}))


#: Rises at every third element, and by less than a float32 keeps at the end
STAGED_INPUT = np.array([5.0, 9.0, 1.0, 9.25, 9.5, 9.5 + 1e-12, 2.0, 9.0])


def staged_result(sdfg: dace.SDFG) -> tuple[float, int]:
    out, where = np.zeros(1), np.zeros(1, np.int64)
    sdfg(A=STAGED_INPUT.copy(), out=out, where=where, N=STAGED_INPUT.size, k=0)
    return float(out[0]), int(where[0])


#: Guards whose scalar or symbol is no element ``take`` reads, with the value and iteration the loop leaves
UNSOUND_GUARDS = {
    "accumulating_load": (dict(fill=load(wcr="lambda a, b: a + b")), 9.0, 7),
    "running_sum": (dict(fill=load_a_running_sum), 9.0, 7),
    "narrowed_to_float32": (dict(fill=load(), guard_dtype=dace.float32), 9.5, 4),
    "narrowed_to_int32": (dict(fill=load(), guard_dtype=dace.int32), 9.0, 1),
    "index_moved_after_the_load": (
        dict(fill=load("A[k]", {"k": "i + 1"}), take="A[k]", end="N - 1"),
        2.0,
        5,
    ),
    "load_in_some_iterations": (dict(fill=load_every_third), 9.25, 3),
    "index_bound_in_some_iterations": (dict(fill=bind_every_third, guard="A[k] > m", take="A[k]"), 9.25, 3),
    "index_bound_twice": (dict(fill=bind_twice, take="A[i - k]"), 9.5, 7),
    "accumulating_update": (dict(fill=load(), wcr="lambda a, b: a + b"), -45.75 + 1e-12, 7),
}


@pytest.mark.parametrize("case", sorted(UNSOUND_GUARDS))
def test_a_guard_that_is_not_the_reduced_element_is_not_lifted(case):
    """Each guard reads another value than the update stores, so the loop is no max over ``A``: LoopToReduce lifted
    all but the running sum, on which its private tracer recursed without end."""
    settings, value, at = UNSOUND_GUARDS[case]
    sdfg = staged_guard_max(f"l2r_{case}", **settings)
    assert not LoopToReduce().apply_pass(sdfg, {})
    assert staged_result(sdfg)[0] == pytest.approx(value, abs=1e-13)


@pytest.mark.parametrize("case", sorted(UNSOUND_GUARDS))
def test_a_guard_that_is_not_the_reduced_element_is_no_arg_max(case):
    """The same guards with the iteration kept: LiftReductions lifted the two narrowed ones."""
    settings, value, at = UNSOUND_GUARDS[case]
    sdfg = staged_guard_max(f"argmax_{case}", index=True, **settings)
    assert not LiftReductions().apply_pass(sdfg, {})
    found, where = staged_result(sdfg)
    assert found == pytest.approx(value, abs=1e-13) and where == at


def test_an_arg_max_that_keeps_its_value_in_a_narrower_scalar_is_not_lifted():
    """``m`` is a float32 of ``A[0]``: ``A[1]``, smaller than ``A[0]`` by less than a float32 keeps, still beats it."""
    sdfg = staged_guard_max("argmax_narrow_carrier", load(), index=True)
    sdfg.arrays["m"].dtype = dace.float32
    seed = next(n for n in sdfg.start_state.nodes() if isinstance(n, dace.nodes.Tasklet) and "100" in n.code.as_string)
    seed.add_in_connector("v")
    seed.code = CodeBlock("o = v")
    sdfg.start_state.add_edge(sdfg.start_state.add_read("A"), None, seed, "v", mm.Memlet("A[0]"))
    sdfg.validate()
    assert not LiftReductions().apply_pass(sdfg, {})
    where = np.zeros(1, np.int64)
    sdfg(A=np.array([1.0 + 2e-12, 1.0 + 1e-12]), out=np.zeros(1), where=where, N=2, k=0)
    assert where[0] == 1


STAGED_GUARDS = {
    "scalar": dict(fill=load()),
    "scalar_at_a_bound_index": dict(fill=load_at_a_bound_index, take="A[k]"),
    "bound_index": dict(fill=bind_index, guard="A[k] > m", take="A[k]"),
}


@pytest.mark.parametrize("case", sorted(STAGED_GUARDS))
def test_a_guard_staged_through_a_scalar_or_an_index_symbol_is_lifted(case):
    sdfg = staged_guard_max(f"l2r_staged_{case}", **STAGED_GUARDS[case])
    assert LoopToReduce().apply_pass(sdfg, {}) == 1
    assert staged_result(sdfg)[0] == STAGED_INPUT.max()


if __name__ == "__main__":
    test_sdfg_api_sum_reduction_is_lifted()
    test_frontend_augassign_length1_array_is_lifted()
    test_frontend_augassign_array_slice_is_lifted()
    test_interstate_edge_direct_index_is_lifted()
    test_conditional_interstate_gt_lifts_to_max()
    test_conditional_interstate_lt_lifts_to_min()
    test_conditional_interstate_unrelated_array_is_not_lifted()
    test_interstate_edge_bitwise_or_is_lifted()
    test_interstate_edge_bitwise_and_is_lifted()
    test_interstate_edge_logical_or_is_lifted()
    test_interstate_edge_logical_and_is_lifted()
    test_tasklet_body_boolop_or_is_lifted()
    test_any_pattern_not_lifted_without_permissive()
    test_any_pattern_lifts_to_or_in_permissive()
    test_all_pattern_lifts_to_and_in_permissive()
    test_any_pattern_symbol_bridge_via_tmp_scalar()
    test_conditional_max_over_a_loop_written_array_is_not_lifted()
    for case in sorted(UNSOUND_GUARDS):
        test_a_guard_that_is_not_the_reduced_element_is_not_lifted(case)
        test_a_guard_that_is_not_the_reduced_element_is_no_arg_max(case)
    test_an_arg_max_that_keeps_its_value_in_a_narrower_scalar_is_not_lifted()
    for case in sorted(STAGED_GUARDS):
        test_a_guard_staged_through_a_scalar_or_an_index_symbol_is_lifted(case)
