# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for LoopToReduce.

Every shape-and-value test runs under both emit modes the pass exposes:
``reduce-libnode`` (the original lift into a ``Reduce`` library node) and
``wcr-scalar`` (lift into ``init -> LoopRegion(WCR-on-scalar body) ->
writeback`` so a downstream ``LoopToMap`` can produce ``#pragma omp
parallel for reduction(op:scalar)``).
"""

import copy

import numpy as np
import pytest

import dace
from dace import memlet as mm
from dace.libraries.standard.nodes.reduce import Reduce
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.dataflow.wcr_conversion import AugAssignToWCR
from dace.transformation.passes.canonicalize.idiom_recognition.carried import LiftReductions, ReductionPhase
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.loop_to_reduce import (
    augassign_to_wcr_in_state,
    collapse_accumulator_chains,
    only_read_modify_written,
    retarget_wcr_accumulators,
)

N = dace.symbol("N")
M = dace.symbol("M")

#: Emit strategies LoopToReduce exposes via its ``prefer`` knob. Each
#: parameterised test runs under both.
_PREFER_MODES = ("reduce-libnode", "wcr-scalar")


@pytest.fixture(params=_PREFER_MODES)
def prefer(request):
    """Yield each emit mode in turn so every shape-and-value test exercises
    both lift forms."""
    return request.param


#: Emit mode for MATCHER-only cases. ``apply_pass`` runs ``_extract`` -- and every refusal it
#: makes -- BEFORE it dispatches on ``prefer``, so a case whose accept/refuse decision is taken
#: there re-runs an identical lift (or an identical no-op) under the second mode. Those cases fix
#: the mode here instead of sweeping it; the emit side of every WCR op stays swept by the tests
#: that do vary the mode: ``+`` by ``test_sdfg_api_sum_reduction_is_lifted``, ``max`` by
#: ``test_conditional_interstate_gt_lifts_to_max``, ``min`` by
#: ``test_conditional_interstate_lt_lifts_to_min``, ``|``/``&`` by the permissive any/all pair, and the
#: symbol-accumulator bridge by ``test_any_pattern_symbol_bridge_via_tmp_scalar``.
#: ``reduce-libnode`` is the stronger single mode for refusals: only it can emit a ``Reduce``,
#: and only under it does a wrong lift change ``_count_loops``.
_MATCHER_ONLY_MODE = "reduce-libnode"


def _count_loops(sdfg: dace.SDFG) -> int:
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, LoopRegion))


def _count_wcr_scalar_targets(sdfg: dace.SDFG, expected_wcr: str) -> int:
    """Count WCR-bearing memlets whose destination AccessNode points at a
    transient ``Scalar`` -- the accumulator shape the wcr-scalar emit
    produces. The memlet's ``data`` names the SOURCE array (``B``); the
    destination Scalar (``_priv_*``) is identified by the dst AccessNode.
    """
    from dace import data
    from dace.sdfg import nodes as _nodes

    n = 0
    for state in sdfg.states():
        for e in state.edges():
            if e.data is None or e.data.wcr != expected_wcr:
                continue
            if not isinstance(e.dst, _nodes.AccessNode):
                continue
            desc = sdfg.arrays.get(e.dst.data)
            if isinstance(desc, data.Scalar) and desc.transient:
                n += 1
    return n


def _expected_loop_count_after_lift(prefer: str, libnode_count: int, wcr_scalar_count: int) -> int:
    """Mode-aware expected ``_count_loops`` after the pass.

    ``reduce-libnode`` removes the loop (replaced by a ``Reduce`` node); ``wcr-scalar``
    replaces it with a fresh LoopRegion of equal extent. Tests pass the value for each
    mode; helper returns whichever applies.
    """
    return libnode_count if prefer == "reduce-libnode" else wcr_scalar_count


def _assert_lifted_with_wcr(sdfg: dace.SDFG, prefer: str, expected_wcr: str):
    """Mode-aware shape check for a lifted reduction with ``expected_wcr``.

    :param sdfg: The post-lift SDFG.
    :param prefer: Emit mode the pass ran under.
    :param expected_wcr: The WCR lambda the lifted reduction carries.
    """
    if prefer == "reduce-libnode":
        reduces = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Reduce)]
        assert len(reduces) == 1, reduces
        (red,) = reduces
        assert red.wcr == expected_wcr, red.wcr
        assert red.identity is None
    else:
        # wcr-scalar emit: exactly one WCR-on-transient-Scalar memlet.
        assert _count_wcr_scalar_targets(sdfg, expected_wcr) == 1, (
            f"wcr-scalar emit must land exactly one WCR-on-Scalar memlet with {expected_wcr!r}; "
            f"sdfg has {_count_wcr_scalar_targets(sdfg, expected_wcr)}"
        )


def _assert_single_sum_reduce_identity_none(sdfg: dace.SDFG, prefer: str = "reduce-libnode"):
    """Backward-compat wrapper: a single ``sum`` reduction was lifted."""
    _assert_lifted_with_wcr(sdfg, prefer, "lambda a, b: a + b")


def test_sdfg_api_sum_reduction_is_lifted(prefer):
    """Hand-built ``for i in range(N): A[0] = A[0] + B[i]``."""
    sdfg = dace.SDFG("sum_reduce_api")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [N], dace.float64)

    loop = LoopRegion("loop", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    sdfg.add_node(loop, is_start_block=True)

    body = loop.add_state("body", is_start_block=True)
    acc_r = body.add_read("A")
    arr_r = body.add_read("B")
    task = body.add_tasklet("add", {"in_a": None, "in_b": None}, {"out": None}, "out = in_a + in_b")
    acc_w = body.add_write("A")
    body.add_edge(acc_r, None, task, "in_a", mm.Memlet("A[0]"))
    body.add_edge(arr_r, None, task, "in_b", mm.Memlet("B[i]"))
    body.add_edge(task, "out", acc_w, None, mm.Memlet("A[0]"))
    sdfg.validate()
    assert _count_loops(sdfg) == 1

    lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer=prefer).apply_pass(sdfg, {})
    sdfg.validate()

    assert lifted == 1
    assert _count_loops(sdfg) == _expected_loop_count_after_lift(prefer, 0, 1)
    _assert_single_sum_reduce_identity_none(sdfg, prefer)


@dace.program
def _frontend_augassign_len1(A: dace.float64[1], B: dace.float64[N]):
    for i in range(N):
        A[0] += B[i]


def test_frontend_augassign_length1_array_is_lifted():
    """Frontend ``A[0] += B[i]`` with ``A`` length-1: pins the ``scalar_like`` accumulator arm.

    Matcher-only -- that arm is decided in ``_extract``. The frontend-staged, embedded-loop
    emit it produces is swept over both modes by ``test_frontend_augassign_array_slice_is_lifted``.

    Compiles and RUNS the lifted SDFG: ``validate()`` alone accepts a lift that left the
    consumed loop variable free, because a free symbol is only fatal inside a NestedSDFG --
    at top level it survives until ``SDFG.arglist`` raises at codegen. Shape assertions on
    their own therefore cannot tell a correct lift from a broken one.
    """
    prefer = _MATCHER_ONLY_MODE
    sdfg = _frontend_augassign_len1.to_sdfg(simplify=True)
    sdfg.validate()
    assert _count_loops(sdfg) >= 1

    lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer=prefer).apply_pass(sdfg, {})
    sdfg.validate()

    assert lifted and lifted >= 1
    _assert_single_sum_reduce_identity_none(sdfg, prefer)

    n = 12
    rng = np.random.default_rng(21)
    b = rng.standard_normal(n)
    a = np.zeros(1)
    sdfg(A=a, B=b.copy(), N=n)
    assert np.isclose(a[0], b.sum()), f"lifted reduction diverged from the oracle: {a[0]} vs {b.sum()}"


@dace.program
def _frontend_augassign_slice(C: dace.float64[M], B: dace.float64[N]):
    for i in range(N):
        C[3] += B[i]


def test_frontend_augassign_array_slice_is_lifted(prefer):
    """``C[k] += B[i]`` with ``C`` multi-element and ``k=3`` loop-invariant.

    Exercises the multi-element-accumulator path: the reduction's output
    memlet must target the single slice ``C[3:4]``, not ``[0:0]``.

    Compiles and RUNS the result (see ``test_frontend_augassign_length1_array_is_lifted`` for
    why shape assertions alone cannot reject a lift that freed the loop variable), and pins
    that every OTHER slot of ``C`` is left untouched.
    """
    sdfg = _frontend_augassign_slice.to_sdfg(simplify=True)
    sdfg.validate()
    assert _count_loops(sdfg) >= 1

    lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer=prefer).apply_pass(sdfg, {})
    sdfg.validate()

    assert lifted and lifted >= 1
    _assert_single_sum_reduce_identity_none(sdfg, prefer)

    if prefer == "reduce-libnode":
        reduces = [(n, g) for n, g in sdfg.all_nodes_recursive() if isinstance(n, Reduce)]
        (red, state) = reduces[0]
        (out_edge,) = state.out_edges(red)
        assert out_edge.data.data == "C"
        assert str(out_edge.data.subset) in {"3", "3:4", "3:3"}

    n, m = 12, 8
    rng = np.random.default_rng(22)
    b = rng.standard_normal(n)
    c = np.zeros(m)
    sdfg(C=c, B=b.copy(), N=n, M=m)
    assert np.isclose(c[3], b.sum()), f"lifted reduction diverged from the oracle: {c[3]} vs {b.sum()}"
    assert np.allclose(np.delete(c, 3), 0.0), f"the lift wrote outside the accumulator slot: {c}"


@dace.program
def _frontend_per_row_inner_reduction(acc: dace.float64[N], B: dace.float64[N, M]):
    for jl in range(N):
        for jm in range(M):
            acc[jl] += B[jl, jm]


def test_per_row_inner_reduction_multidim_is_lifted(prefer):
    """Per-row inner reduction ``acc[jl] += B[jl, jm]`` over ``jm`` (CloudSC ZQPRETOT:
    ``for jl: for jm: zqpretot[jl] += zpfplsx[jl, jm]``). ``B`` is 2-D, so the lift
    expands ONLY the reduction axis ``jm`` (``B[jl, 0:M]``) and keeps ``jl`` as-is.
    Regression: ``_expand_over_loop`` used to reject any subset with a dim independent
    of the reduction axis (computed ``jl - jm`` for ``jl`` and bailed)."""
    import numpy as np

    sdfg = _frontend_per_row_inner_reduction.to_sdfg(simplify=True)
    sdfg.validate()
    assert _count_loops(sdfg) >= 2  # outer jl + inner jm

    lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer=prefer).apply_pass(sdfg, {})
    sdfg.validate()

    assert lifted and lifted >= 1
    _assert_single_sum_reduce_identity_none(sdfg, prefer)
    # The inner jm loop is gone (or replaced by a wcr-scalar inner loop); the
    # per-row outer jl loop survives around the lifted reduction.
    assert _count_loops(sdfg) == _expected_loop_count_after_lift(prefer, 1, 2)

    if prefer == "reduce-libnode":
        reduces = [(n, g) for n, g in sdfg.all_nodes_recursive() if isinstance(n, Reduce)]
        (red, state) = reduces[0]
        (out_edge,) = state.out_edges(red)
        assert out_edge.data.data == "acc"

    # Value-preserving: acc[jl] = sum_jm B[jl, jm].
    n, m = 6, 4
    b = np.random.rand(n, m)
    acc = np.zeros(n)
    sdfg(acc=acc, B=b.copy(), N=n, M=m)
    assert np.allclose(acc, b.sum(axis=1))


def _build_interstate_reduction_sdfg(offset_expr: str):
    """Loop body = 2 empty states + interstate edge ``{accum: accum + B[<offset>]}``."""
    sdfg = dace.SDFG(f"interstate_sum_{offset_expr.replace(' ', '').replace('-', 'm')}")
    sdfg.add_symbol("accum", dace.float64)
    sdfg.add_symbol("N", dace.int64)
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


def test_interstate_edge_direct_index_is_lifted(prefer):
    sdfg = _build_interstate_reduction_sdfg("i")
    sdfg.validate()
    assert _count_loops(sdfg) == 1

    lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer=prefer).apply_pass(sdfg, {})
    sdfg.validate()

    assert lifted == 1
    assert _count_loops(sdfg) == _expected_loop_count_after_lift(prefer, 0, 1)
    _assert_lifted_with_wcr(sdfg, prefer, "lambda a, b: a + b")


def _build_conditional_minmax_sdfg(cond_expr: str):
    """body = ConditionalBlock(cond_expr) > branch of (2 empty states + {accum: B[i]})."""
    safe = "".join(c if c.isalnum() else "_" for c in cond_expr)
    sdfg = dace.SDFG(f"interstate_cond_{safe}")
    sdfg.add_symbol("accum", dace.float64)
    sdfg.add_symbol("N", dace.int64)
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
    """``>``/``>=`` guard, either operand order -> ``max``.

    ``_cmp_to_wcr`` decides before the ``prefer`` dispatch and neither lift branches on the WCR
    op, so the two modes need not be crossed with all four guard forms.
    """
    prefer = "reduce-libnode"
    for cond in ("B[i] > accum", "accum < B[i]", "B[i] >= accum", "accum <= B[i]"):
        sdfg = _build_conditional_minmax_sdfg(cond)
        sdfg.validate()
        assert _count_loops(sdfg) == 1
        lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer=prefer).apply_pass(sdfg, {})
        sdfg.validate()
        assert lifted == 1, cond
        assert _count_loops(sdfg) == _expected_loop_count_after_lift(prefer, 0, 1)
        _assert_lifted_with_wcr(sdfg, prefer, "lambda a, b: max(a, b)")


def test_conditional_interstate_lt_lifts_to_min():
    """``<``/``<=`` guard, either operand order -> ``min``.

    Runs ``wcr-scalar`` so this pair covers both emit modes.
    """
    prefer = "wcr-scalar"
    for cond in ("B[i] < accum", "accum > B[i]", "B[i] <= accum", "accum >= B[i]"):
        sdfg = _build_conditional_minmax_sdfg(cond)
        sdfg.validate()
        assert _count_loops(sdfg) == 1
        lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer=prefer).apply_pass(sdfg, {})
        sdfg.validate()
        assert lifted == 1, cond
        assert _count_loops(sdfg) == _expected_loop_count_after_lift(prefer, 0, 1)
        _assert_lifted_with_wcr(sdfg, prefer, "lambda a, b: min(a, b)")


def test_conditional_interstate_unrelated_array_is_not_lifted():
    """Guard compares a different array than the assignment -- reject (in ``_extract``)."""
    prefer = _MATCHER_ONLY_MODE
    sdfg = dace.SDFG("interstate_cond_mismatched")
    sdfg.add_symbol("accum", dace.float64)
    sdfg.add_symbol("N", dace.int64)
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

    assert LiftReductions(phase=ReductionPhase.SCALARS, prefer=prefer).apply_pass(sdfg, {}) is None
    assert _count_loops(sdfg) == 1


def _build_interstate_binop_sdfg(rhs_expr: str, accum_dtype=dace.int32, arr_dtype=dace.int32):
    """Loop body = 2 empty states + interstate edge ``{accum: rhs_expr}``."""
    safe = "".join(c if c.isalnum() else "_" for c in rhs_expr)
    sdfg = dace.SDFG(f"interstate_binop_{safe}")
    sdfg.add_symbol("accum", accum_dtype)
    sdfg.add_symbol("N", dace.int64)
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


# The four iedge-binop tests below pin ``_extract``'s expression CLASSIFICATION: ``|`` parses to
# ``bitwise_or`` and ``or`` to ``OR`` (likewise ``&``/``and``), four distinct sympy classes across
# two isinstance tuples. That is a matcher decision, and the ``|``/``&`` emit under both modes is
# already pinned by the permissive any/all pair, so they fix the emit mode.


def test_interstate_edge_bitwise_or_is_lifted():
    """``{accum: accum | B[i]}`` -> Reduce with ``|`` WCR."""
    prefer = _MATCHER_ONLY_MODE
    sdfg = _build_interstate_binop_sdfg("accum | B[i]")
    sdfg.validate()
    assert _count_loops(sdfg) == 1
    lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer=prefer).apply_pass(sdfg, {})
    sdfg.validate()
    assert lifted == 1
    _assert_lifted_with_wcr(sdfg, prefer, "lambda a, b: a | b")


def test_interstate_edge_bitwise_and_is_lifted():
    """``{accum: accum & B[i]}`` -> Reduce with ``&`` WCR."""
    prefer = _MATCHER_ONLY_MODE
    sdfg = _build_interstate_binop_sdfg("accum & B[i]")
    sdfg.validate()
    assert _count_loops(sdfg) == 1
    lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer=prefer).apply_pass(sdfg, {})
    sdfg.validate()
    assert lifted == 1
    _assert_lifted_with_wcr(sdfg, prefer, "lambda a, b: a & b")


def test_interstate_edge_logical_or_is_lifted():
    """``{accum: accum or B[i]}`` -> Reduce with ``|`` WCR."""
    prefer = _MATCHER_ONLY_MODE
    sdfg = _build_interstate_binop_sdfg("accum or B[i]")
    sdfg.validate()
    assert _count_loops(sdfg) == 1
    lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer=prefer).apply_pass(sdfg, {})
    sdfg.validate()
    assert lifted == 1
    _assert_lifted_with_wcr(sdfg, prefer, "lambda a, b: a | b")


def test_interstate_edge_logical_and_is_lifted():
    """``{accum: accum and B[i]}`` -> Reduce with ``&`` WCR."""
    prefer = _MATCHER_ONLY_MODE
    sdfg = _build_interstate_binop_sdfg("accum and B[i]")
    sdfg.validate()
    assert _count_loops(sdfg) == 1
    lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer=prefer).apply_pass(sdfg, {})
    sdfg.validate()
    assert lifted == 1
    _assert_lifted_with_wcr(sdfg, prefer, "lambda a, b: a & b")


def test_tasklet_body_boolop_or_is_lifted():
    """Tasklet body ``out = a or b`` lifts to an OR reduction (``_BOOLOP_TO_WCR`` arm).

    Matcher-only: same hand-built accumulator shape as ``test_sdfg_api_sum_reduction_is_lifted``,
    which sweeps both emit modes; only the tasklet-body classification differs.
    """
    prefer = _MATCHER_ONLY_MODE
    sdfg = dace.SDFG("tasklet_boolop_or")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [1], dace.int32)
    sdfg.add_array("B", [N], dace.int32)
    loop = LoopRegion("loop", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    r_a = state.add_read("A")
    r_b = state.add_read("B")
    w_a = state.add_write("A")
    t = state.add_tasklet("or_t", {"a": None, "b": None}, {"o": None}, "o = a or b")
    state.add_edge(r_a, None, t, "a", mm.Memlet("A[0]"))
    state.add_edge(r_b, None, t, "b", mm.Memlet("B[i]"))
    state.add_edge(t, "o", w_a, None, mm.Memlet("A[0]"))
    sdfg.validate()
    assert _count_loops(sdfg) == 1
    lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer=prefer).apply_pass(sdfg, {})
    sdfg.validate()
    assert lifted == 1
    _assert_lifted_with_wcr(sdfg, prefer, "lambda a, b: a | b")


def _build_any_pattern_sdfg(assign_const: str = "1", guard: str = "B[i] == 1"):
    """Mirrors FOR_l_600_c_600 (tmp_call_13): a LoopRegion whose body is a
    ConditionalBlock on an array element, with a constant-RHS assignment to
    a symbol."""
    sdfg = dace.SDFG(f"any_pattern_{assign_const}")
    sdfg.add_symbol("N", dace.int64)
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
    the lift assumes the guard array is 0/1-valued. Refused in ``_extract``."""
    prefer = _MATCHER_ONLY_MODE
    sdfg = _build_any_pattern_sdfg()
    sdfg.validate()
    assert _count_loops(sdfg) == 1
    assert LiftReductions(phase=ReductionPhase.SCALARS, prefer=prefer).apply_pass(sdfg, {}) is None
    assert _count_loops(sdfg) == 1


def test_any_pattern_lifts_to_or_in_permissive(prefer):
    """``{sym: "1"}`` gated by ``arr[f(i)] == 1`` lifts to a bitwise-OR
    reduction over ``arr`` in permissive mode."""
    sdfg = _build_any_pattern_sdfg(assign_const="1", guard="B[i] == 1")
    sdfg.validate()
    lifted = LiftReductions(phase=ReductionPhase.SCALARS, permissive=True, prefer=prefer).apply_pass(sdfg, {})
    sdfg.validate()
    assert lifted == 1
    assert _count_loops(sdfg) == _expected_loop_count_after_lift(prefer, 0, 1)
    _assert_lifted_with_wcr(sdfg, prefer, "lambda a, b: a | b")


def test_all_pattern_lifts_to_and_in_permissive(prefer):
    """``{sym: "0"}`` gated by ``arr[f(i)] == 0`` lifts to a bitwise-AND
    reduction in permissive mode."""
    sdfg = _build_any_pattern_sdfg(assign_const="0", guard="B[i] == 0")
    sdfg.validate()
    lifted = LiftReductions(phase=ReductionPhase.SCALARS, permissive=True, prefer=prefer).apply_pass(sdfg, {})
    sdfg.validate()
    assert lifted == 1
    assert _count_loops(sdfg) == _expected_loop_count_after_lift(prefer, 0, 1)
    _assert_lifted_with_wcr(sdfg, prefer, "lambda a, b: a & b")


def test_any_pattern_symbol_bridge_via_tmp_scalar(prefer):
    """When the accumulator is a symbol, the lift introduces a transient
    bridge scalar (``_red_tmp_<sym>`` for reduce-libnode, ``_priv_<sym>``
    for wcr-scalar), seeds it from the symbol, and assigns the symbol back
    on the outgoing interstate edge."""
    from dace.libraries.standard.nodes.reduce import Reduce as _Reduce

    sdfg = _build_any_pattern_sdfg()
    LiftReductions(phase=ReductionPhase.SCALARS, permissive=True, prefer=prefer).apply_pass(sdfg, {})
    sdfg.validate()

    # Bridge scalar exists and is transient. Naming differs by emit mode.
    bridge_prefix = "_red_tmp_tmp_call_13" if prefer == "reduce-libnode" else "_priv_tmp_call_13"
    bridge_names = [k for k in sdfg.arrays if k.startswith(bridge_prefix)]
    assert len(bridge_names) == 1, f"bridge scalar with prefix {bridge_prefix!r} not found"
    assert sdfg.arrays[bridge_names[0]].transient

    if prefer == "reduce-libnode":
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


# Reduction patterns from the TSVC corpus (group B).
#
# Each test mirrors a real TSVC kernel body and runs the same prelude
# (``TrivialTaskletElimination``) before ``LoopToReduce`` so the entry shape matches
# the pipeline. Patterns the pass can't detect yet are ``xfail`` with a TODO -> flip to
# passing without test edits when the pass is extended.

import pytest

from dace.transformation.dataflow.trivial_tasklet_elimination import TrivialTaskletElimination
from dace.transformation.dataflow.wcr_conversion import WCRToAugAssign
from dace.transformation.passes.pattern_matching import PatternMatchAndApplyRepeated


def _prep_and_lift(sdfg: dace.SDFG, prefer: str) -> int:
    """Run the canonicalize prelude then ``LoopToReduce``, returning the lifted count.

    ``LoopToReduce`` is a pure matcher, so the caller owns every normalization step -- the
    same ones the pipeline's ``reduction_to_wcr_map`` stage spells out around it."""
    PatternMatchAndApplyRepeated([TrivialTaskletElimination()]).apply_pass(sdfg, {})
    PatternMatchAndApplyRepeated([WCRToAugAssign()]).apply_pass(sdfg, {})
    if prefer != "wcr-scalar":
        return LiftReductions(phase=ReductionPhase.SCALARS, prefer=prefer).apply_pass(sdfg, {}) or 0
    lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer=prefer).apply_pass(sdfg, {}) or 0
    collapse_accumulator_chains(sdfg)
    return lifted + (retarget_wcr_accumulators(sdfg) or 0)


# s311 family: array-slot accumulator (sum)


@dace.program
def _array_slot_sum(a: dace.float64[N], sum_out: dace.float64[N]):
    sum_out[0] = 0.0
    for i in range(N):
        sum_out[0] = sum_out[0] + a[i]


def test_array_slot_sum_reduction_is_lifted(prefer):
    """TSVC s311: ``sum_out: float64[N]; for i: sum_out[0] += a[i]``.

    Accumulator descriptor is a multi-element array; only slot ``[0]`` is
    touched. Lifts after the chase-forward extension to ``_extract``.
    """
    sdfg = _array_slot_sum.to_sdfg(simplify=True)
    sdfg.validate()
    assert _count_loops(sdfg) >= 1

    lifted = _prep_and_lift(sdfg, prefer)
    sdfg.validate()

    assert lifted >= 1
    _assert_single_sum_reduce_identity_none(sdfg, prefer)


# s313 / vdotr: array-slot dot-product (compute-then-accumulate)


@dace.program
def _array_slot_dot_product(a: dace.float64[N], b: dace.float64[N], dot: dace.float64[N]):
    dot[0] = 0.0
    for i in range(N):
        dot[0] = dot[0] + a[i] * b[i]


def test_array_slot_dot_product_is_lifted(prefer):
    """TSVC s313/vdotr: ``dot: float64[N]; for i: dot[0] += a[i] * b[i]``.

    Body has two tasklets (multiply then accumulate-add); the ``Reduce`` libnode can't
    wrap arbitrary in-body expressions, so only ``wcr-scalar`` expresses this. In
    ``reduce-libnode`` the single-tasklet matcher refuses (``_extract`` -> ``None``);
    the test pins that as the libnode's domain boundary.
    """
    sdfg = _array_slot_dot_product.to_sdfg(simplify=True)
    sdfg.validate()
    lifted = _prep_and_lift(sdfg, prefer)
    if prefer == "reduce-libnode":
        assert lifted == 0
    else:
        assert lifted >= 1


# s317: array-slot scalar product (no array fold)


@dace.program
def _array_slot_const_product(q: dace.float64[N]):
    q[0] = 1.0
    for i in range(N // 2):
        q[0] = q[0] * 0.99


def test_array_slot_const_product_not_lifted_iv(prefer):
    """TSVC s317 ``q[0] *= 0.99`` is a geometric induction variable, NOT a reduction: there
    is no array to fold, so ``LoopToReduce`` alone (either mode) must refuse it. The O(1)
    closed form ``q[0] *= 0.99**N`` is produced by ``ClosedFormSubstitution`` (run
    before LoopToReduce in the pipeline) -- see
    ``test_geometric_iv_handled_by_induction_pass_not_loop_to_reduce`` and
    tests/passes/induction_variable_substitution_test.py for the passing IV-pass coverage.
    """
    sdfg = _array_slot_const_product.to_sdfg(simplify=True)
    sdfg.validate()
    lifted = _prep_and_lift(sdfg, prefer)
    assert lifted == 0


def _build_interstate_edge_sum_sdfg(start: int, step: int):
    """``for i in range(start, N, step): accum = accum + B[i]``, drained into ``result[0]``."""
    sdfg = dace.SDFG(f"interstate_sum_strided_{start}_{step}")
    sdfg.add_symbol("accum", dace.float64)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_array("result", [1], dace.float64)
    pre = sdfg.add_state("pre", is_start_block=True)
    loop = LoopRegion(
        "loop", condition_expr="i < N", loop_var="i", initialize_expr=f"i = {start}", update_expr=f"i = i + {step}"
    )
    sdfg.add_node(loop)
    sdfg.add_edge(pre, loop, dace.InterstateEdge())
    s1 = loop.add_state("s1", is_start_block=True)
    s2 = loop.add_state("s2")
    loop.add_edge(s1, s2, dace.InterstateEdge(assignments={"accum": "accum + B[i]"}))
    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge())
    drain = sdfg.add_state("drain")
    sdfg.add_edge(post, drain, dace.InterstateEdge())
    t = drain.add_tasklet("drain_t", set(), {"_out"}, "_out = accum")
    drain.add_edge(t, "_out", drain.add_write("result"), None, mm.Memlet("result[0]"))
    return sdfg


@pytest.mark.parametrize("step", (2, 3))
def test_a_strided_interstate_edge_sum_reduces_only_the_visited_elements(step):
    """A step-1 subset folded ``B[1:N]`` for ``range(1, N, step)``: valid SDFG, wrong sum."""
    start = 1
    n = 23
    sdfg = _build_interstate_edge_sum_sdfg(start, step)
    sdfg.validate()
    lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer="reduce-libnode").apply_pass(sdfg, {})
    sdfg.validate()
    assert lifted == 1

    (red, state) = next((nd, g) for nd, g in sdfg.all_nodes_recursive() if isinstance(nd, Reduce))
    steps = sorted(str(rng[2]) for rng in state.in_edges(red)[0].data.subset.ndrange())
    assert steps == [str(step)], f"the reduce must read only the stride-{step} slots; got {steps}"

    rng = np.random.default_rng(step * 100 + start)
    b = rng.standard_normal(n)
    result = np.zeros(1)
    sdfg(B=b.copy(), N=n, accum=0.0, result=result)
    expected = float(b[start:n:step].sum())
    assert np.isclose(result[0], expected), (
        f"the lifted strided sum folded elements the loop never visits: got {result[0]}, expected {expected}"
    )


def _build_conditional_interstate_max_sdfg(start: int, step: int):
    """``for i in range(start, N, step): if B[i] > accum: accum = B[i]``, drained into ``result[0]``."""
    sdfg = dace.SDFG(f"interstate_cond_max_strided_{start}_{step}")
    sdfg.add_symbol("accum", dace.float64)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_array("result", [1], dace.float64)
    pre = sdfg.add_state("pre", is_start_block=True)
    loop = LoopRegion(
        "loop", condition_expr="i < N", loop_var="i", initialize_expr=f"i = {start}", update_expr=f"i = i + {step}"
    )
    sdfg.add_node(loop)
    sdfg.add_edge(pre, loop, dace.InterstateEdge())
    cb = ConditionalBlock("cb")
    loop.add_node(cb, is_start_block=True)
    branch = ControlFlowRegion("branch", sdfg=sdfg)
    cb.add_branch(CodeBlock("B[i] > accum"), branch)
    s1 = branch.add_state("s1", is_start_block=True)
    s2 = branch.add_state("s2")
    branch.add_edge(s1, s2, dace.InterstateEdge(assignments={"accum": "B[i]"}))
    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge())
    drain = sdfg.add_state("drain")
    sdfg.add_edge(post, drain, dace.InterstateEdge())
    t = drain.add_tasklet("drain_t", set(), {"_out"}, "_out = accum")
    drain.add_edge(t, "_out", drain.add_write("result"), None, mm.Memlet("result[0]"))
    return sdfg


@pytest.mark.parametrize("step", (2, 3))
def test_a_strided_conditional_interstate_edge_max_reduces_only_the_visited_elements(step):
    """The maximum sits on slots the loop skips, so a step-1 subset returns it instead of the visited maximum."""
    start = 1
    n = 23
    sdfg = _build_conditional_interstate_max_sdfg(start, step)
    sdfg.validate()
    lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer="reduce-libnode").apply_pass(sdfg, {})
    sdfg.validate()
    assert lifted == 1

    (red, state) = next((nd, g) for nd, g in sdfg.all_nodes_recursive() if isinstance(nd, Reduce))
    steps = sorted(str(rng[2]) for rng in state.in_edges(red)[0].data.subset.ndrange())
    assert steps == [str(step)], f"the reduce must read only the stride-{step} slots; got {steps}"

    b = np.array([float(k) if k in range(start, n, step) else 1000.0 + k for k in range(n)])
    result = np.zeros(1)
    sdfg(B=b.copy(), N=n, accum=-1e18, result=result)
    expected = float(b[start:n:step].max())
    assert np.isclose(result[0], expected), (
        f"the lifted strided max folded elements the loop never visits: got {result[0]}, expected {expected}"
    )


# s4115: gather + sum reduction


@dace.program
def _gather_sum_reduction(a: dace.float64[N], b: dace.float64[N], ip: dace.int32[N], sum_out: dace.float64[N]):
    s = 0.0
    for i in range(N):
        s = s + a[i] * b[ip[i]]
    sum_out[0] = s


def test_gather_sum_reduction_is_lifted(prefer):
    """TSVC s4115: ``s += a[i] * b[ip[i]]`` -- gather + sum.

    Multi-state body: frontend lowers the gather through an iedge ``{ip_index: ip[i]}``
    between two body states. ``reduce-libnode`` refuses on body-shape grounds (can't
    express the in-body gather). ``wcr-scalar`` lifts via the multi-state-chain matcher:
    the iedge stays (the gather depends on it), the compute-then-accumulate chain in the
    second state is rewritten to drop the carry input + add WCR on the privatised scalar,
    and init/writeback states seed/drain the original ``s``.
    """
    sdfg = _gather_sum_reduction.to_sdfg(simplify=True)
    sdfg.validate()
    lifted = _prep_and_lift(sdfg, prefer)
    if prefer == "reduce-libnode":
        assert lifted == 0
    else:
        assert lifted >= 1


# 1D-reduction guard: GEMM-shaped multi-input loops must NOT lift


def test_gemm_innermost_loop_not_lifted_to_reduce(prefer):
    """Textbook GEMM ``C[i, j] += A[i, k] * B[k, j]`` has THREE data reads
    (``C[i, j]``, ``A[i, k]``, ``B[k, j]``), TWO depending on the inner var ``k``.
    ``LoopToReduce``'s matcher handles single-binary-op tasklets with exactly 2 data
    inputs and AT MOST ONE input subset using the loop var -- ``B[k, j]`` trips the
    "multiple arrays" early-out and the loop is refused. The k-loop is semantically a
    1-D reduction per ``(i, j)``, but lifting loses GEMM's multi-array structure;
    downstream library matching/tiling is the right handler. Pins the refusal so the
    matcher isn't widened."""
    N, M, K = (dace.symbol(s) for s in ["NN", "MM", "KK"])

    @dace.program
    def gemm(A: dace.float64[N, K], B: dace.float64[K, M], C: dace.float64[N, M]):
        for i in range(N):
            for j in range(M):
                for k in range(K):
                    C[i, j] += A[i, k] * B[k, j]

    sdfg = gemm.to_sdfg(simplify=True)
    sdfg.validate()
    lifted = _prep_and_lift(sdfg, prefer)
    if prefer == "reduce-libnode":
        # The single-tasklet matcher refuses on body-shape grounds (two tasklets
        # after the frontend splits ``Mul`` and ``Add``). No libnode is emitted.
        assert lifted == 0
    else:
        # ``wcr-scalar``: the multi-tasklet matcher lifts the k-loop into
        # ``init + LoopRegion(WCR-on-scalar body) + writeback``. Downstream ``LoopToMap``
        # produces the ``Map + WCR-on-scalar`` shape ``LiftContractions`` consumes to detect the
        # BLAS contraction. GEMM-vs-scalar-reduction classification is LiftContractions's job
        # (separate parent-Map check), not LoopToReduce's. Pins the lift documenting that.
        assert lifted == 1


def test_matvec_innermost_loop_not_lifted_to_reduce(prefer):
    """Matrix-vector ``y[i] += A[i, j] * x[j]`` -- same shape concern as GEMM,
    just one rank down. Two of the three data reads (``A[i, j]``, ``x[j]``)
    use the inner loop variable; the matcher must refuse the j-loop. Lifting
    it would lose the GEMV pattern recognisable downstream."""
    N, M = (dace.symbol(s) for s in ["NN", "MM"])

    @dace.program
    def matvec(A: dace.float64[N, M], x: dace.float64[M], y: dace.float64[N]):
        for i in range(N):
            for j in range(M):
                y[i] += A[i, j] * x[j]

    sdfg = matvec.to_sdfg(simplify=True)
    sdfg.validate()
    lifted = _prep_and_lift(sdfg, prefer)
    if prefer == "reduce-libnode":
        assert lifted == 0
    else:
        # Same contract as the GEMM test: GEMV-vs-scalar-reduction
        # classification lives in LiftContractions, not here. The lift is the
        # canonical intermediate.
        assert lifted == 1


def test_outer_axis_reduction_per_column_is_lifted(prefer):
    """Genuine 1-D reduction along ``i`` with a single loop-var-dependent read:
    ``c[j] += A[i, j]``. Per fixed ``j``, a standard 1-D fold over ``i`` of ``A[:, j]``
    -- exactly what ``LoopToReduce`` handles. Pins that the GEMM-test refusal doesn't
    over-tighten and reject legitimate 1-D outer-axis reductions."""
    N, M = (dace.symbol(s) for s in ["NN", "MM"])

    @dace.program
    def axis_sum(A: dace.float64[N, M], c: dace.float64[M]):
        for j in range(M):
            for i in range(N):
                c[j] += A[i, j]

    sdfg = axis_sum.to_sdfg(simplify=True)
    sdfg.validate()
    lifted = _prep_and_lift(sdfg, prefer)
    assert lifted >= 1, (
        f"``c[j] += A[i, j]`` (single loop-var-dependent read) must lift as a 1-D reduction along i; got {lifted}."
    )


# masked compound update with gather (multi-state, wcr-scalar only)


@dace.program
def _masked_compound_gather(a: dace.float64[N], idx: dace.int32[N], cond: dace.int32[N], sum_out: dace.float64[1]):
    s = 0.0
    for i in range(N):
        if cond[i] != 0:
            s = s + a[idx[i]]
    sum_out[0] = s


def test_masked_compound_gather_is_lifted(prefer):
    """``for i: if cond[i]: s += a[idx[i]]`` -- non-idempotent (``+``) masked reduction
    with an in-body gather. ``reduce-libnode`` refuses (can't express the in-body mask or
    gather). ``wcr-scalar`` lifts via the chain matcher: the conditional sits inside the
    privatised body and the WCR write fires only when the guard is true.
    """
    import numpy as np

    sdfg = _masked_compound_gather.to_sdfg(simplify=True)
    sdfg.validate()
    lifted = _prep_and_lift(sdfg, prefer)
    if prefer == "reduce-libnode":
        assert lifted == 0
    else:
        assert lifted >= 1
    sdfg.validate()
    n = 16
    rng = np.random.default_rng(0)
    a_arr = rng.standard_normal(n)
    idx_arr = rng.permutation(n).astype(np.int32)
    cond_arr = rng.integers(0, 2, size=n).astype(np.int32)
    expected = float(sum(a_arr[idx_arr[i]] for i in range(n) if cond_arr[i] != 0))
    sum_out = np.zeros(1)
    sdfg(a=a_arr.copy(), idx=idx_arr.copy(), cond=cond_arr.copy(), sum_out=sum_out, N=n)
    assert np.isclose(sum_out[0], expected), f"got {sum_out[0]}, expected {expected}"


# interleaved two-accumulator single loop


@dace.program
def _interleaved_two_accum(A: dace.float64[N], evens_out: dace.float64[1], odds_out: dace.float64[1]):
    evens = 0.0
    odds = 0.0
    for i in range(N // 2):
        evens = evens + A[2 * i]
        odds = odds + A[2 * i + 1]
    evens_out[0] = evens
    odds_out[0] = odds


def test_interleaved_two_accumulators_both_lift(prefer):
    """Single loop with two independent accumulators
    (``evens += A[2*i]; odds += A[2*i+1]``).

    LoopToReduce's matchers are single-accumulator by design, so the pass first splits a loop that writes only
    accumulators into one loop per accumulator (``LoopFission``); both then lift.
    """
    import numpy as np

    sdfg = _interleaved_two_accum.to_sdfg(simplify=True)
    sdfg.validate()
    lifted = _prep_and_lift(sdfg, prefer)
    assert lifted == 2
    sdfg.validate()
    n = 16
    rng = np.random.default_rng(0)
    A_arr = rng.standard_normal(n)
    evens_out = np.zeros(1)
    odds_out = np.zeros(1)
    sdfg(A=A_arr.copy(), evens_out=evens_out, odds_out=odds_out, N=n)
    assert np.isclose(evens_out[0], float(A_arr[::2].sum()))
    assert np.isclose(odds_out[0], float(A_arr[1::2].sum()))


def test_interleaved_two_accumulator_lifts_both_after_loop_fission():
    """``LoopFission`` splits the interleaved 2-accumulator loop into two
    single-accumulator loops; ``LoopToReduce`` then handles each independently.

    Pipeline order for the interleaved case: interleaved -> fission -> reduce. Post-fission
    the lift target is two parallel WCR-scalar loops that downstream ``LoopToMap`` maps
    independently with ``reduction(+:_priv_X)`` clauses.
    """
    import numpy as np

    from dace.transformation.passes.loop_fission import LoopFission

    sdfg = _interleaved_two_accum.to_sdfg(simplify=True)
    sdfg.validate()
    PatternMatchAndApplyRepeated([TrivialTaskletElimination()]).apply_pass(sdfg, {})
    fissioned = LoopFission().apply_pass(sdfg, {})
    assert fissioned, "LoopFission must split the interleaved 2-accumulator loop"
    n_loops_after_fission = sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, LoopRegion))
    assert n_loops_after_fission >= 2, f"expected >= 2 loops after fission, got {n_loops_after_fission}"
    lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer="wcr-scalar").apply_pass(sdfg, {})
    assert lifted == 2, f"both fissioned loops must lift; got {lifted}"
    sdfg.validate()
    rng = np.random.default_rng(0)
    A_arr = rng.standard_normal(n_loops_after_fission * 8)
    n_run = A_arr.size
    evens_out = np.zeros(1)
    odds_out = np.zeros(1)
    sdfg(A=A_arr.copy(), evens_out=evens_out, odds_out=odds_out, N=n_run)
    assert np.isclose(evens_out[0], float(A_arr[::2].sum()))
    assert np.isclose(odds_out[0], float(A_arr[1::2].sum()))


def test_interleaved_dual_strided_lifts_to_two_reduce_nodes():
    """Interleaved dual strided reduction ``evens += A[2*i]; odds += A[2*i+1]``, split by
    ``LoopFission`` into two single-accumulator loops, lifts under ``reduce-libnode`` to
    TWO ``Reduce`` library nodes, each reading a STRIDE-2 subset (``A[0:N:2]`` /
    ``A[1:N:2]``). "Split statements, then detect both as strided reductions": the read
    index ``coeff*i + off`` folds into the reduce subset's step, which the ``Reduce``
    expansions honor.
    """
    import numpy as np

    from dace.transformation.dataflow.trivial_tasklet_elimination import TrivialTaskletElimination
    from dace.transformation.passes.loop_fission import LoopFission

    sdfg = _interleaved_two_accum.to_sdfg(simplify=True)
    sdfg.validate()
    PatternMatchAndApplyRepeated([TrivialTaskletElimination()]).apply_pass(sdfg, {})
    assert LoopFission().apply_pass(sdfg, {}), "LoopFission must split the interleaved 2-accumulator loop"
    lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer="reduce-libnode").apply_pass(sdfg, {})
    assert lifted == 2, f"both fissioned strided loops must lift to Reduce nodes; got {lifted}"
    sdfg.validate()

    # Two Reduce library nodes, each over a stride-2 input subset.
    reduces = [(n, st) for n, st in sdfg.all_nodes_recursive() if isinstance(n, Reduce)]
    assert len(reduces) == 2, f"expected 2 Reduce nodes, got {len(reduces)}"
    steps = sorted(str(rng[2]) for red, st in reduces for rng in st.in_edges(red)[0].data.subset.ndrange())
    assert steps == ["2", "2"], f"each Reduce must read a stride-2 subset; got {steps}"

    n = 16
    rng = np.random.default_rng(0)
    A_arr = rng.standard_normal(n)
    evens_out = np.zeros(1)
    odds_out = np.zeros(1)
    sdfg(A=A_arr.copy(), evens_out=evens_out, odds_out=odds_out, N=n)
    assert np.isclose(evens_out[0], float(A_arr[::2].sum()))
    assert np.isclose(odds_out[0], float(A_arr[1::2].sum()))


# split two strided loops (independent reductions)


@dace.program
def _split_two_strided(A: dace.float64[N], evens_out: dace.float64[1], odds_out: dace.float64[1]):
    evens = 0.0
    odds = 0.0
    for i in range(N // 2):
        evens = evens + A[2 * i]
    for i in range(N // 2):
        odds = odds + A[2 * i + 1]
    evens_out[0] = odds  # intentionally swapped to catch fixture mistakes
    odds_out[0] = odds
    evens_out[0] = evens


@dace.program
def _bounded_array_slot_const_product(q: dace.float64[N]):
    q[0] = 1.0
    for i in range(8):
        q[0] = q[0] * 0.99


def test_geometric_iv_handled_by_induction_pass_not_loop_to_reduce():
    """A bounded, non-growing TSVC s317 shape is NOT a LoopToReduce target -- it's an
    induction-variable closed form ``q[0] *= 0.99**8`` handled by
    ``ClosedFormSubstitution`` (run BEFORE LoopToReduce in the pipeline). After
    ``TTE + IVS`` the loop is gone, so a subsequent LoopToReduce has nothing to lift. The
    ``test_array_slot_const_product_not_lifted_iv`` test pins the inverse: LoopToReduce alone
    must NOT recognise the IV shape.
    """
    import numpy as np

    from dace.transformation.passes.canonicalize.induction_variable_substitution import ClosedFormSubstitution

    sdfg = _bounded_array_slot_const_product.to_sdfg(simplify=True)
    sdfg.validate()
    assert _count_loops(sdfg) >= 1

    PatternMatchAndApplyRepeated([TrivialTaskletElimination()]).apply_pass(sdfg, {})
    substituted = ClosedFormSubstitution().apply_pass(sdfg, {})
    assert substituted == 1, f"IVS must close-form the geometric IV; got {substituted}"
    assert _count_loops(sdfg) == 0, "IVS must eliminate the loop entirely"

    # A subsequent LoopToReduce is a no-op (no loops left).
    lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer="wcr-scalar").apply_pass(sdfg, {})
    assert lifted is None or lifted == 0, f"no loops left to lift, got {lifted}"
    sdfg.validate()

    n = 16
    q = np.zeros(n)
    sdfg(q=q, N=n)
    expected = 1.0 * (0.99**8)
    assert np.isclose(q[0], expected), f"got {q[0]}, expected {expected}"


def test_split_two_strided_loops_both_lift(prefer):
    """Two strided reductions (``evens += A[2*i]``, ``odds += A[2*i+1]``) in two separate
    loops. Each is single-accumulator with stride-2 access; BOTH modes lift both. The read
    index ``coeff*i + off`` folds into a strided reduce subset (``A[0:N:2]`` / ``A[1:N:2]``):
    ``reduce-libnode`` consumes it directly (pure/OpenMP expansions honor the subset step),
    ``wcr-scalar`` keeps a per-iter ``A[2*i]`` WCR write.
    """
    import numpy as np

    sdfg = _split_two_strided.to_sdfg(simplify=True)
    sdfg.validate()
    lifted = _prep_and_lift(sdfg, prefer)
    assert lifted == 2, f"{prefer} must lift both strided loops; got {lifted}"
    sdfg.validate()
    n = 16
    rng = np.random.default_rng(0)
    A_arr = rng.standard_normal(n)
    evens_out = np.zeros(1)
    odds_out = np.zeros(1)
    sdfg(A=A_arr.copy(), evens_out=evens_out, odds_out=odds_out, N=n)
    assert np.isclose(evens_out[0], float(A_arr[::2].sum()))
    assert np.isclose(odds_out[0], float(A_arr[1::2].sum()))


def test_wcr_scalar_refuses_scan_shape_recurrence():
    """``LiftReductions(phase=ReductionPhase.SCALARS, prefer='wcr-scalar')`` must NOT lift a loop-carried recurrence
    (``b[i] = b[i+1] + a[i]``) to a WCR write, even after ``LoopToScan`` rewrote the body
    into a scan shape with a similar ``out = in_carry + in_value`` tasklet.

    Regression: a previous version called ``AugAssignToWCR(permissive=True)`` to catch
    multi-tasklet compute-then-accumulate shapes (s313/s4115). The permissive matcher
    couldn't tell a scan from a reduction and rewrote the recurrence into a WCR write;
    downstream parallelisation then lost the carried dependence -> off-by-one answer
    (``b[0]`` = ``sum(a)`` not ``1.0 + sum(a)``). Pins ``permissive=False`` for the
    ``AugAssignToWCR`` inside ``AccumulatorCopyChainToWCR``.
    """
    import numpy as np

    from dace.transformation.passes.canonicalize.pipeline import build_stages

    NN = dace.symbol("NN")

    @dace.program
    def _recurrence_down(a: dace.float64[NN], b: dace.float64[NN]):
        for i in range(NN - 2, -1, -1):
            b[i] = b[i + 1] + a[i]

    sdfg = _recurrence_down.to_sdfg(simplify=True)
    # Run the canonicalize pre-stages so LoopToScan rewrites the body before
    # LiftReductions(phase=ReductionPhase.SCALARS, wcr-scalar) sees it -- the exact shape the regression
    # surfaced under.
    for label, pass_obj in build_stages():
        if label == "reduction_to_wcr_map":
            break
        if hasattr(pass_obj, "apply_pass"):
            try:
                pass_obj.apply_pass(sdfg, {})
            except Exception:
                pass

    # Now run the wcr-scalar lift with its full prelude. It must NOT create any WCR-bearing
    # write on ``b`` (the recurrence target).
    LiftReductions(phase=ReductionPhase.SCALARS, prefer="wcr-scalar").apply_pass(sdfg, {})
    collapse_accumulator_chains(sdfg)
    retarget_wcr_accumulators(sdfg)
    sdfg.validate()
    bad_wcr = [
        e
        for st in sdfg.states()
        for e in st.edges()
        if e.data is not None and e.data.wcr is not None and e.data.data == "b"
    ]
    assert not bad_wcr, (
        f"LiftReductions(phase=ReductionPhase.SCALARS, wcr-scalar) wrongly placed a WCR write on the recurrence accumulator ``b``: {bad_wcr}"
    )

    n = 21
    rng = np.random.default_rng(7)
    a_arr = rng.random(n)
    expected = np.zeros(n)
    expected[n - 1] = 1.0
    for i in range(n - 2, -1, -1):
        expected[i] = expected[i + 1] + a_arr[i]

    out = np.zeros(n)
    out[n - 1] = 1.0
    sdfg(a=a_arr.copy(), b=out, NN=n)
    assert np.allclose(out, expected), f"recurrence value-preservation broke: got {out[:3]}, expected {expected[:3]}"


def _build_scalarised_scan_writeback(n_sym=N):
    """``c = A[0]; for i in 0..N-2: c = c + A[i]; A[i+1] = c`` -- a prefix-sum scan whose
    vertical carry has been scalarised into ``c`` (the shape CloudSC's flux integral
    ``PFLUX(jk+1) = PFLUX(jk) + term`` collapses to after the pipeline stamps out the
    intra-iteration scalar intermediates). The accumulate ``c = c + A[i]`` looks like a plain
    reduction, but the running value is written BACK into the folded array ``A`` at ``i+1``
    every iteration -- a per-iteration output a single ``Reduce`` cannot reproduce.
    """
    sdfg = dace.SDFG("scalarised_scan_writeback")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [n_sym], dace.float64)
    sdfg.add_scalar("c", dace.float64, transient=True)

    pre = sdfg.add_state("pre", is_start_block=True)
    pre.add_edge(pre.add_read("A"), None, pre.add_write("c"), None, mm.Memlet("A[0]"))

    loop = LoopRegion(
        "loop", condition_expr="i < N - 1", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1"
    )
    sdfg.add_node(loop)
    sdfg.add_edge(pre, loop, dace.InterstateEdge())

    body = loop.add_state("body", is_start_block=True)
    t = body.add_tasklet("acc", {"cin": None, "ain": None}, {"cout": None}, "cout = cin + ain")
    c_w = body.add_write("c")
    body.add_edge(body.add_read("c"), None, t, "cin", mm.Memlet("c[0]"))
    body.add_edge(body.add_read("A"), None, t, "ain", mm.Memlet("A[i]"))
    body.add_edge(t, "cout", c_w, None, mm.Memlet("c[0]"))
    # scan output: the running carry written back into the folded array at the next level.
    body.add_edge(c_w, None, body.add_write("A"), None, mm.Memlet("A[i + 1]"))

    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge())
    sdfg.validate()
    return sdfg


def test_scalarised_scan_writeback_into_folded_array_not_lifted():
    """A scalarised prefix-sum that writes its running carry BACK into the folded array
    (``c = c + A[i]; A[i + 1] = c``) must NOT be lifted to a ``Reduce``.

    Regression: ``_extract`` used to exempt the folded ``array`` from its "writes only the
    accumulator" guard (``allowed = {accum, array, ...}``), so a writeback into that array
    slipped through and the vertical scan was collapsed to a single ``Reduce`` -- the CloudSC
    flux-integral (PFPLSL/PFHPSL) miscompile, ~2.5% error, because a ``Reduce`` emits one final
    value instead of the running per-level sequence. The array is now NOT exempt; the writeback
    is recognised as a scan output and the loop is left for ``LoopToScan``.

    The refusal is ``_extract``'s, taken before ``apply_pass`` dispatches on ``prefer``, so the
    mode is fixed (``_MATCHER_ONLY_MODE``); ``wcr-scalar`` refusing a scan shape is separately
    pinned -- with the full retarget prelude -- by ``test_wcr_scalar_refuses_scan_shape_recurrence``.
    """
    import numpy as np

    from dace.libraries.standard.nodes.reduce import Reduce

    prefer = _MATCHER_ONLY_MODE
    sdfg = _build_scalarised_scan_writeback()
    sdfg.validate()
    assert _count_loops(sdfg) == 1

    lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer=prefer).apply_pass(sdfg, {})
    sdfg.validate()

    assert not lifted, f"scalarised scan writeback must not lift; got {lifted}"
    assert _count_loops(sdfg) == 1, "the scan loop must survive for LoopToScan"
    assert not [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Reduce)], "no Reduce may be emitted"

    # Value preservation: the surviving loop still computes the in-place prefix scan.
    n = 12
    rng = np.random.default_rng(3)
    a = rng.standard_normal(n)
    expected = a.copy()
    c = expected[0]
    for i in range(n - 1):
        c = c + expected[i]
        expected[i + 1] = c
    got = a.copy()
    sdfg(A=got, N=n)
    assert np.allclose(got, expected), f"scan value broke: got {got[:4]}, expected {expected[:4]}"


def _build_transient_scan_writeback(n_sym=N):
    """``c = A[0]; for i in 0..N-2: c = c + A[i]; ZP[i+1] = c`` where ``ZP`` is a TRANSIENT buffer.
    Same prefix-scan-into-writeback shape as ``_build_scalarised_scan_writeback`` but the running
    carry is stamped into a transient (not the folded array). 881e55d79 refused only NON-transient
    writebacks, so this slipped through and collapsed to a ``Reduce`` -- exactly gpu_scc's vertical
    flux double-buffer, whose ``ZPFPLSX`` carry is a transient scratch array.
    """
    sdfg = dace.SDFG("transient_scan_writeback")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [n_sym], dace.float64)
    sdfg.add_array("ZP", [n_sym], dace.float64, transient=True)
    sdfg.add_scalar("c", dace.float64, transient=True)
    pre = sdfg.add_state("pre", is_start_block=True)
    pre.add_edge(pre.add_read("A"), None, pre.add_write("c"), None, mm.Memlet("A[0]"))
    loop = LoopRegion(
        "loop", condition_expr="i < N - 1", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1"
    )
    sdfg.add_node(loop)
    sdfg.add_edge(pre, loop, dace.InterstateEdge())
    body = loop.add_state("body", is_start_block=True)
    t = body.add_tasklet("acc", {"cin": None, "ain": None}, {"cout": None}, "cout = cin + ain")
    cw = body.add_write("c")
    body.add_edge(body.add_read("c"), None, t, "cin", mm.Memlet("c[0]"))
    body.add_edge(body.add_read("A"), None, t, "ain", mm.Memlet("A[i]"))
    body.add_edge(t, "cout", cw, None, mm.Memlet("c[0]"))
    body.add_edge(cw, None, body.add_write("ZP"), None, mm.Memlet("ZP[i + 1]"))  # carry -> transient buffer
    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge())
    sdfg.validate()
    return sdfg


def _build_double_buffer_scan_writeback(n_sym=N):
    """The CloudSC k-caching double-buffer: ``c = c + A[i]; ZP[(i+1)%2] = c`` where ``ZP`` is a 2-slot
    TRANSIENT buffer and the write slot toggles per level via a loop-iedge symbol (``jkip1``). The
    per-level carry is stamped into the ring buffer; a single ``Reduce`` drops the sequence. This is
    the ``ZPFPLSX[jk_ip1]`` flux shape whose *moving transient* slot the plain non-transient guard
    could not see.
    """
    sdfg = dace.SDFG("double_buffer_scan_writeback")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [n_sym], dace.float64)
    sdfg.add_array("ZP", [2], dace.float64, transient=True)
    sdfg.add_scalar("c", dace.float64, transient=True)
    pre = sdfg.add_state("pre", is_start_block=True)
    pre.add_edge(pre.add_read("A"), None, pre.add_write("c"), None, mm.Memlet("A[0]"))
    loop = LoopRegion(
        "loop", condition_expr="i < N - 1", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1"
    )
    sdfg.add_node(loop)
    sdfg.add_edge(pre, loop, dace.InterstateEdge())
    body = loop.add_state("body", is_start_block=True)
    t = body.add_tasklet("acc", {"cin": None, "ain": None}, {"cout": None}, "cout = cin + ain")
    cw = body.add_write("c")
    body.add_edge(body.add_read("c"), None, t, "cin", mm.Memlet("c[0]"))
    body.add_edge(body.add_read("A"), None, t, "ain", mm.Memlet("A[i]"))
    body.add_edge(t, "cout", cw, None, mm.Memlet("c[0]"))
    body.add_edge(cw, None, body.add_write("ZP"), None, mm.Memlet("ZP[(i + 1) % 2]"))  # toggled ring slot
    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge())
    sdfg.validate()
    return sdfg


def test_transient_scan_writeback_not_lifted():
    """A prefix-scan carry stamped into a TRANSIENT buffer at a moving slot (``ZP[i+1] = c``) must NOT
    lift to a ``Reduce`` -- the hole 881e55d79 missed (it exempted transient writebacks). gpu_scc's
    flux double-buffer is a transient, so its scan was collapsed and the per-level flux dropped.
    Mode fixed: the refusal is ``_extract``'s, before the ``prefer`` dispatch.
    """
    from dace.libraries.standard.nodes.reduce import Reduce

    prefer = _MATCHER_ONLY_MODE
    sdfg = _build_transient_scan_writeback()
    assert _count_loops(sdfg) == 1
    lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer=prefer).apply_pass(sdfg, {})
    sdfg.validate()
    assert not lifted, f"transient scan writeback must not lift; got {lifted}"
    assert _count_loops(sdfg) == 1, "the scan loop must survive for LoopToScan"
    assert not [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Reduce)], "no Reduce may be emitted"


def test_double_buffer_carry_scan_not_lifted():
    """The CloudSC k-caching double-buffer (``ZP[(i+1)%2] = c``) must NOT lift to a ``Reduce``: it is
    a genuine sequential recurrence over a ring buffer, not a fold. The modulo slot keeps the ``%``
    form of the moving-slot subset in front of the refusal. Mode fixed: ``_extract`` refuses before
    the ``prefer`` dispatch.
    """
    from dace.libraries.standard.nodes.reduce import Reduce

    prefer = _MATCHER_ONLY_MODE
    sdfg = _build_double_buffer_scan_writeback()
    assert _count_loops(sdfg) == 1
    lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer=prefer).apply_pass(sdfg, {})
    sdfg.validate()
    assert not lifted, f"double-buffer carry must not lift; got {lifted}"
    assert _count_loops(sdfg) == 1, "the recurrence loop must survive"
    assert not [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Reduce)], "no Reduce may be emitted"


# The loop's OWN SDFG decides the lift.
#
# ``all_nodes_recursive`` descends into NestedSDFGs, so the LoopRegions the passes iterate
# may live one level down. Every matcher resolves descriptors BY NAME, so handing it the
# top-level SDFG answers from the wrong repository -- silently, because a same-named outer
# descriptor resolves rather than raising. The fixtures below pin both directions.

N_NEST = dace.symbol("N_NEST")


@dace.program
def _nested_sum_callee(aa: dace.float64[N_NEST], ss: dace.float64[1]):
    for i in range(N_NEST):
        ss[0] = ss[0] + aa[i]


@dace.program
def _nested_sum_caller(x: dace.float64[N_NEST], t: dace.float64[1]):
    _nested_sum_callee(x, t)


@dace.program
def _nested_dot_callee(aa: dace.float64[N_NEST], bb: dace.float64[N_NEST], dd: dace.float64[1]):
    for i in range(N_NEST):
        dd[0] = dd[0] + aa[i] * bb[i]


@dace.program
def _nested_dot_caller(x: dace.float64[N_NEST], y: dace.float64[N_NEST], t: dace.float64[1]):
    _nested_dot_callee(x, y, t)


@dace.program
def _nested_live_write_callee(a: dace.float64[N_NEST], s: dace.float64[1], b: dace.float64[N_NEST]):
    for i in range(N_NEST):
        s[0] = s[0] + a[i]
        b[:] = a


@dace.program
def _nested_live_write_caller(a: dace.float64[N_NEST], s: dace.float64[1], o: dace.float64[N_NEST]):
    b = np.zeros(N_NEST, dtype=np.float64)
    s[0] = s[0] + a[0]  # mints the callee's staging-transient names in the CALLER too
    _nested_live_write_callee(a, s, b)
    o[:] = b


def _loops_inside_nested_sdfgs(sdfg: dace.SDFG):
    """``[(loop.label, owner.name)]`` for every named loop that lives in a NestedSDFG."""
    return [
        (r.label, sd.name)
        for sd in sdfg.all_sdfgs_recursive()
        if sd.parent_sdfg is not None
        for r in sd.all_control_flow_regions()
        if isinstance(r, LoopRegion) and r.loop_variable
    ]


def _nest_without_inlining(prog) -> dace.SDFG:
    """Build ``prog``'s SDFG with the callee kept as a NestedSDFG.

    Everything except ``InlineSDFGs`` runs, so the loop body reaches the single-content-state
    shape the matchers want while the reduction stays one level down -- the shape any caller
    that lifts on an SDFG it did not fully inline hands the pass.
    """
    from dace.transformation.passes.canonicalize.idiom_recognition.lift_preprocess import LiftPreprocess
    from dace.transformation.passes.simplify import SimplifyPass

    sdfg = prog.to_sdfg(simplify=False)
    SimplifyPass(skip={"InlineSDFGs"}, validate=True).apply_pass(sdfg, {})
    LiftPreprocess().apply_pass(sdfg, {})
    return sdfg


def _inner_sdfg(sdfg: dace.SDFG) -> dace.SDFG:
    (inner,) = [sd for sd in sdfg.all_sdfgs_recursive() if sd.parent_sdfg is not None]
    return inner


def _misowned_data(sdfg: dace.SDFG):
    """``[(sdfg.name, state.label, name)]`` for every AccessNode or memlet naming data its
    OWN SDFG does not define. A lift that resolved descriptors against the wrong SDFG
    allocates its scalars in one repository and wires them in the other, leaving exactly
    this residue."""
    bad = []
    for sd in sdfg.all_sdfgs_recursive():
        for state in sd.states():
            bad.extend((sd.name, state.label, n.data) for n in state.data_nodes() if n.data not in sd.arrays)
            bad.extend(
                (sd.name, state.label, e.data.data)
                for e in state.edges()
                if not e.data.is_empty() and e.data.data is not None and e.data.data not in sd.arrays
            )
    return bad


def test_reduce_lift_inside_nested_sdfg_uses_the_nested_sdfgs_arrays(prefer):
    """A reduction inside a NestedSDFG must be matched against THAT SDFG's descriptors.

    ``_extract`` resolves the accumulator with ``accum not in sdfg.arrays -> refuse``. The
    frontend's staging scalar (``ss_slice_plus_aa_slice``) exists only in the callee, so
    against the top-level SDFG the guard fires and a perfectly liftable reduction is
    silently dropped on the floor -- a predicate answering False because it looked in the
    wrong place, not because the shape was unsafe.

    Pins the PROPERTY (the lift happens, lands in the owning SDFG, and the result matches
    the sequential oracle) rather than a count, and guards non-vacuity: if the fixture ever
    stops nesting the loop, or the caller ever gains the callee's names, it proves nothing.
    """
    sdfg = _nest_without_inlining(_nested_sum_caller)
    inner = _inner_sdfg(sdfg)
    assert _loops_inside_nested_sdfgs(sdfg), "fixture no longer nests the reduction loop"
    assert "ss" not in sdfg.arrays, "fixture is vacuous: the caller must NOT define the accumulator"

    lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer=prefer).apply_pass(sdfg, {})
    sdfg.validate()
    assert lifted == 1, f"the nested reduction must lift; got {lifted}"
    # Whatever the emit mode minted belongs to the loop's OWN SDFG, not the top-level one.
    assert not _misowned_data(sdfg), f"the lift wired data across SDFGs: {_misowned_data(sdfg)}"
    if prefer == "reduce-libnode":
        assert [
            sd.name
            for sd in sdfg.all_sdfgs_recursive()
            for st in sd.states()
            for n in st.nodes()
            if isinstance(n, Reduce)
        ] == [inner.name], "the Reduce must be emitted in the nested SDFG"

    n = 24
    rng = np.random.default_rng(1147)
    x = rng.standard_normal(n)
    t = np.zeros(1)
    sdfg(x=x, t=t, N_NEST=n)
    assert np.allclose(t[0], x.sum()), "lifted nested reduction diverged from the sequential oracle"


def test_reduce_refusal_inside_nested_sdfg_ignores_a_same_named_outer_transient():
    """A same-named descriptor in the CALLER must not authorise a lift the callee forbids.

    ``_extract`` refuses a loop that writes any LIVE (non-transient) array besides the
    accumulator: a single ``Reduce`` emits one final value and would drop the per-iteration
    writes. ``b`` is a non-transient connector in the callee -- and a local TRANSIENT in the
    caller. Asked against the top-level SDFG the guard reads the caller's answer, passes,
    and the lift deletes the loop wholesale: ``b`` (hence ``o``) is never written. A wrong
    answer, not a missed one.

    Mode fixed: the live-array guard is ``_extract``'s, evaluated before the ``prefer`` dispatch;
    ``test_reduce_lift_inside_nested_sdfg_uses_the_nested_sdfgs_arrays`` sweeps both modes over the
    positive nested lift (where the emit really does differ per mode).
    """
    prefer = _MATCHER_ONLY_MODE
    sdfg = _nest_without_inlining(_nested_live_write_caller)
    inner = _inner_sdfg(sdfg)
    assert _loops_inside_nested_sdfgs(sdfg), "fixture no longer nests the reduction loop"
    assert sdfg.arrays["b"].transient and not inner.arrays["b"].transient, (
        "fixture is vacuous: the collision must flip the transient flag between the two SDFGs"
    )

    lifted = LiftReductions(phase=ReductionPhase.SCALARS, prefer=prefer).apply_pass(sdfg, {})
    sdfg.validate()
    assert not lifted, f"a loop writing a live array must not lift; got {lifted}"
    assert not [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Reduce)], "no Reduce may be emitted"

    n = 24
    rng = np.random.default_rng(1148)
    a = rng.standard_normal(n)
    s = np.zeros(1)
    o = np.zeros(n)
    sdfg(a=a, s=s, o=o, N_NEST=n)
    assert np.allclose(s[0], a[0] + a.sum()), "accumulator diverged from the sequential oracle"
    assert np.allclose(o, a), "the per-iteration write to the live array was dropped"


def test_retarget_wcr_accumulator_inside_nested_sdfg_uses_the_nested_sdfgs_arrays():
    """Same ownership property for ``retarget_wcr_accumulators``.

    ``_extract_wcr_body`` looks the WCR write's destination up with ``sdfg.arrays.get`` and
    skips it when the descriptor is missing or transient. ``dd`` lives only in the callee,
    so against the top-level SDFG every candidate is skipped and the multi-tasklet dot
    product keeps its serial in-body accumulate instead of the privatised scalar a
    downstream ``LoopToMap`` lowers to ``reduction(+:scalar)``.
    """
    sdfg = _nest_without_inlining(_nested_dot_caller)
    assert _loops_inside_nested_sdfgs(sdfg), "fixture no longer nests the reduction loop"
    assert "dd" not in sdfg.arrays, "fixture is vacuous: the caller must NOT define the accumulator"

    LiftReductions(phase=ReductionPhase.SCALARS, prefer="wcr-scalar").apply_pass(sdfg, {})
    collapse_accumulator_chains(sdfg)
    retargeted = retarget_wcr_accumulators(sdfg)
    sdfg.validate()
    assert retargeted == 1, f"the nested WCR accumulator must be retargeted; got {retargeted}"

    n = 24
    rng = np.random.default_rng(1149)
    x = rng.standard_normal(n)
    y = rng.standard_normal(n)
    t = np.zeros(1)
    sdfg(x=x, y=y, t=t, N_NEST=n)
    assert np.allclose(t[0], x @ y), "retargeted nested dot product diverged from the sequential oracle"


@dace.program
def diagonal_sum(m: dace.float64[N, N], out: dace.float64[1]):
    s = 0.0
    for i in range(N):
        s = s + m[i, i]
    out[0] = s


def test_a_diagonal_read_folds_the_diagonal_only():
    sdfg = diagonal_sum.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    m, out = np.random.default_rng(4).random((6, 6)), np.zeros(1)
    sdfg(m=m, out=out, N=6)
    assert out[0] == pytest.approx(np.trace(m))


def test_an_input_wider_than_the_accumulator_stays_a_loop():
    sdfg = dace.SDFG("reduce_wider_input")
    sdfg.add_array("acc", [1], dace.int64)
    sdfg.add_array("a", [4], dace.float64)
    loop = LoopRegion("scale", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    update = body.add_tasklet("update", {"c": None, "x": None}, {"o": None}, "o = c * x")
    body.add_edge(body.add_read("acc"), None, update, "c", dace.Memlet("acc[0]"))
    body.add_edge(body.add_read("a"), None, update, "x", dace.Memlet("a[i]"))
    body.add_edge(update, "o", body.add_write("acc"), None, dace.Memlet("acc[0]"))
    assert not LiftReductions(phase=ReductionPhase.SCALARS).apply_pass(sdfg, {})


def test_a_staged_sum_a_branch_condition_reads_keeps_its_scalar():
    n = dace.symbol("n")

    @dace.program
    def sum_with_reset(b: dace.float64[n], out: dace.float64[1]):
        s = 0.0
        for i in range(n):
            s = s + b[i]
            if s > 10.0:
                s = 0.0
        out[0] = s

    sdfg = sum_with_reset.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    b, out = np.random.default_rng(0).random(1000), np.zeros(1)
    sdfg(b=b, out=out, n=1000)
    expected = 0.0
    for x in b:
        expected = expected + x
        if expected > 10.0:
            expected = 0.0
    assert out[0] == expected


def run_accumulation(program, reference):
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    rng = np.random.default_rng(0)
    a, b, out = rng.random(1000), rng.random(1000), np.zeros(1)
    sdfg(a=a, b=b, out=out, n=1000)
    s = 0.0
    for x, y in zip(a, b):
        s = reference(s, x, y)
    # Reassociated when lifted: equal up to rounding
    assert np.allclose(out[0], s, rtol=1e-10, atol=0)
    return any(isinstance(node, LoopRegion) for node, _ in sdfg.all_nodes_recursive())


def test_a_sum_chain_over_the_accumulator_is_a_reduction():
    n = dace.symbol("n")

    @dace.program
    def sum_between_operands(a: dace.float64[n], b: dace.float64[n], out: dace.float64[1]):
        s = 0.0
        for i in range(n):
            s = a[i] + s + b[i]
        out[0] = s

    @dace.program
    def signed_sum(a: dace.float64[n], b: dace.float64[n], out: dace.float64[1]):
        s = 0.0
        for i in range(n):
            s = s - a[i] + b[i] - 0.5 * a[i]
        out[0] = s

    assert not run_accumulation(sum_between_operands, lambda s, x, y: x + s + y)
    assert not run_accumulation(signed_sum, lambda s, x, y: s - x + y - 0.5 * x)


def test_a_mixed_operator_update_of_the_accumulator_stays_a_loop():
    n = dace.symbol("n")

    @dace.program
    def scaled_then_added(a: dace.float64[n], b: dace.float64[n], out: dace.float64[1]):
        s = 0.0
        for i in range(n):
            s = s * a[i] + b[i]
        out[0] = s

    @dace.program
    def subtracted_from_an_operand(a: dace.float64[n], b: dace.float64[n], out: dace.float64[1]):
        s = 0.0
        for i in range(n):
            s = a[i] - s + b[i]
        out[0] = s

    assert run_accumulation(scaled_then_added, lambda s, x, y: s * x + y)
    assert run_accumulation(subtracted_from_an_operand, lambda s, x, y: x - s + y)


@dace.program
def _three_running_sums(x: dace.float64[N], y: dace.float64[N], z: dace.float64[N], out: dace.float64[3]):
    sx = 0.0
    sy = 0.0
    sz = 0.0
    for i in range(N):
        sx = sx + x[i]
        sy = sy + y[i]
        sz = sz + z[i]
    out[0] = sx
    out[1] = sy
    out[2] = sz


@dace.program
def _two_scatters(a: dace.float64[N], idx: dace.int32[N], b: dace.float64[N], e: dace.float64[N]):
    for i in range(N):
        k = idx[i]
        b[k] = a[i] * 2.0
        e[k] = a[i] + 1.0


# Reproducer: the accumulator split took ``b[idx[i]]`` for a fixed slot and split the guarded scatter's loop in two
def test_two_scatters_through_a_loop_assigned_index_are_not_accumulators():
    from dace.transformation.passes.loop_to_reduce import writes_only_accumulators

    sdfg = _two_scatters.to_sdfg(simplify=True)
    (loop,) = [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]

    assert not writes_only_accumulators(loop)


def test_three_running_sums_in_one_loop_are_three_reductions():
    """cp2k trs4's three traces share one loop; the matcher takes one update per loop, so the loop stayed sequential
    and summed ``3 * n_block_rows * block_size**2`` products on one thread per iteration (0.098x numba at XL). Each sum
    is split into its own loop and lifted."""
    sdfg = _three_running_sums.to_sdfg(simplify=True)
    lifted = _prep_and_lift(sdfg, "reduce-libnode")
    sdfg.validate()
    assert lifted == 3 and _count_loops(sdfg) == 0
    assert sum(isinstance(node, Reduce) for node, _ in sdfg.all_nodes_recursive()) == 3

    rng = np.random.default_rng(4)
    x, y, z = rng.random(17), rng.random(17), rng.random(17)
    out = np.zeros(3)
    sdfg(x=x, y=y, z=z, out=out, N=17)
    np.testing.assert_allclose(out, [x.sum(), y.sum(), z.sum()])


# scatter: the accumulator SLOT moves per iteration


@dace.program
def scatter_add_by_index(idx: dace.int64[N], val: dace.float64[N], out: dace.float64[M]):
    for i in range(N):
        out[idx[i]] += val[i]


@dace.program
def scatter_add_guarded_bin(radius: dace.float64[N], out: dace.float64[M], lo: dace.float64, hi: dace.float64):
    for i in range(N):
        if lo <= radius[i] and radius[i] <= hi:
            b = int((radius[i] - lo) * M / (hi - lo))
            if b < 0:
                b = 0
            if b > M - 1:
                b = M - 1
            out[b] += 1.0


def test_scatter_by_index_array_is_not_retargeted():
    """``out[idx[i]] += val[i]`` is a SCATTER, not a reduction into one accumulator.

    The slot moves every iteration through a symbol the body assigns, so privatizing it into a
    single scalar collapses every scattered bin onto one. The matcher must refuse it.
    """
    sdfg = scatter_add_by_index.to_sdfg(simplify=True)
    sdfg.validate()
    PatternMatchAndApplyRepeated([TrivialTaskletElimination()]).apply_pass(sdfg, {})
    PatternMatchAndApplyRepeated([WCRToAugAssign()]).apply_pass(sdfg, {})
    collapse_accumulator_chains(sdfg)

    assert retarget_wcr_accumulators(sdfg) is None
    assert _count_wcr_scalar_targets(sdfg, "lambda a, b: a + b") == 0


def test_scatter_with_guarded_bin_index_is_not_retargeted():
    """The same refusal when the moving symbol is assigned INSIDE a guard.

    A histogram computes its bin on an iedge nested in ``if lo <= r <= hi``, so the symbol is not
    on the loop's own edges and a shallow scan of those edges reports the slot as loop-invariant.
    This is the shape that made azimint_hist lose 999 of its 1000 bins with no error raised.
    """
    sdfg = scatter_add_guarded_bin.to_sdfg(simplify=True)
    sdfg.validate()
    PatternMatchAndApplyRepeated([TrivialTaskletElimination()]).apply_pass(sdfg, {})
    PatternMatchAndApplyRepeated([WCRToAugAssign()]).apply_pass(sdfg, {})
    collapse_accumulator_chains(sdfg)

    assert retarget_wcr_accumulators(sdfg) is None
    assert _count_wcr_scalar_targets(sdfg, "lambda a, b: a + b") == 0


def test_guarded_scatter_histogram_keeps_every_bin():
    """The refusal has to hold through the whole canonicalize pipeline, not just this matcher.

    Structure alone would not have caught the original bug end to end: the collapse compiled, ran,
    and returned a full-length array whose entries were simply wrong. The histogram shape is the
    one the corpus actually carries (azimint_hist), and its accumulator is a transient the scatter
    stage leaves sequential, so this measures the retarget refusal and nothing else.
    """
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    n, m = 4096, 64
    rng = np.random.default_rng(0)
    radius = rng.random(n)
    lo, hi = float(radius.min()), float(radius.max())
    bins = np.clip(((radius - lo) * m / (hi - lo)).astype(np.int64), 0, m - 1)
    expected = np.zeros(m)
    np.add.at(expected, bins, 1.0)

    sdfg = scatter_add_guarded_bin.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate_all=False)
    out = np.zeros(m)
    sdfg(radius=radius, out=out, lo=lo, hi=hi, N=n, M=m)

    assert np.allclose(out, expected)


# what the retarget must NOT claim
#
# Two shapes, one origin. A short constant-bounded inner reduction, once ``ShortLoopUnroll``
# flattens it, leaves its accumulate steps sitting directly in the parent body -- one state per
# unrolled term, each carrying the ``read slot -> tasklet -> transient -> write slot`` chain
# ``_extract_multi_state_chain`` claims. Neither shape is a reduction over the OUTER loop, and both
# reached CloudSC's outputs as wrong numbers with nothing raised.
#
# Fixtures are hand-built because this is a shape a PASS leaves behind, not one the frontend emits:
# going through the frontend would let simplify fuse the states into something the matcher never
# sees, and the tests would be green whatever the matcher decided.


def _add_zero_init(cfg, label: str, is_start_block: bool = False):
    """A state whose only job is ``acc = 0.0``, added to ``cfg``."""
    state = cfg.add_state(label, is_start_block=is_start_block)
    task = state.add_tasklet("zero", {}, {"__out"}, "__out = 0.0")
    state.add_edge(task, "__out", state.add_write("acc"), None, mm.Memlet("acc[0]"))
    return state


def _add_accumulate_states(loop: LoopRegion, terms: int, first: bool):
    """``terms`` states, each one ``read acc -> add -> tmp -> write acc``.

    The transient passthrough is what puts the chain past ``AugAssignToWCR``'s 5-node pattern and
    into ``_extract_multi_state_chain``'s reach.

    :param terms: how many accumulate states to chain -- the unrolled inner reduction's extent.
    :param first: whether the first state added starts the loop body.
    :returns: ``(first_state, last_state)`` of the chain.
    """
    head = None
    prev = None
    for k in range(terms):
        state = loop.add_state(f"accumulate_{k}", is_start_block=first and prev is None)
        task = state.add_tasklet("add", {"in_a": None, "in_b": None}, {"__out": None}, "__out = in_a + in_b")
        state.add_edge(state.add_read("acc"), None, task, "in_a", mm.Memlet("acc[0]"))
        state.add_edge(state.add_read("src"), None, task, "in_b", mm.Memlet(f"src[{k}, jl]"))
        through = state.add_access("tmp")
        state.add_edge(task, "__out", through, None, mm.Memlet("tmp[0]"))
        state.add_edge(through, None, state.add_write("acc"), None, mm.Memlet("acc[0]"))
        if prev is not None:
            loop.add_edge(prev, state, dace.InterstateEdge())
        head = head or state
        prev = state
    return head, prev


def _chain_scaffold(label: str, terms: int):
    """The arrays, a ``pre`` state, and an empty ``jl`` loop -- shared by both shapes below."""
    sdfg = dace.SDFG(label)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("src", [terms, N], dace.float64)
    sdfg.add_array("base", [N], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_scalar("acc", dace.float64, transient=True)
    sdfg.add_scalar("tmp", dace.float64, transient=True)
    pre = sdfg.add_state("pre", is_start_block=True)
    loop = LoopRegion(
        "jl_loop", condition_expr="jl < N", loop_var="jl", initialize_expr="jl = 0", update_expr="jl = jl + 1"
    )
    sdfg.add_node(loop)
    return sdfg, pre, loop


def _scratch_slot_loop(terms: int = 1) -> dace.SDFG:
    """CloudSC's ``zexplicit``: ``for jl: acc = 0; acc += src[k, jl]; out[jl] = base[jl] + acc``.

    The init sits IN the body, so the slot is per-iteration scratch and ``jl`` carries nothing.
    """
    sdfg, pre, loop = _chain_scaffold(f"chain_scratch_slot_{terms}", terms)
    sdfg.add_edge(pre, loop, dace.InterstateEdge())

    init = _add_zero_init(loop, "body_init", is_start_block=True)
    first, last = _add_accumulate_states(loop, terms, first=False)
    loop.add_edge(init, first, dace.InterstateEdge())

    tail = loop.add_state("store")
    task = tail.add_tasklet("store", {"in_a": None, "in_b": None}, {"__out": None}, "__out = in_a + in_b")
    tail.add_edge(tail.add_read("base"), None, task, "in_a", mm.Memlet("base[jl]"))
    tail.add_edge(tail.add_read("acc"), None, task, "in_b", mm.Memlet("acc[0]"))
    tail.add_edge(task, "__out", tail.add_write("out"), None, mm.Memlet("out[jl]"))
    loop.add_edge(last, tail, dace.InterstateEdge())

    sdfg.validate()
    return sdfg


def _carried_accumulator_loop(terms: int = 1) -> dace.SDFG:
    """TSVC s4115's ``s``: ``acc = 0; for jl: acc += src[k, jl]; out[0] = acc``.

    The same in-body chain with the init ahead of the loop and the store after it -- a genuine
    loop-carried accumulator, which is what the matcher exists to claim.
    """
    sdfg, pre, loop = _chain_scaffold(f"chain_carried_accumulator_{terms}", terms)
    init = _add_zero_init(sdfg, "init")
    sdfg.add_edge(pre, init, dace.InterstateEdge())
    sdfg.add_edge(init, loop, dace.InterstateEdge())

    _add_accumulate_states(loop, terms, first=True)

    post = sdfg.add_state("store")
    post.add_edge(post.add_read("acc"), None, post.add_write("out"), None, mm.Memlet("acc[0] -> [0]"))
    sdfg.add_edge(loop, post, dace.InterstateEdge())

    sdfg.validate()
    return sdfg


def _run_chain(sdfg: dace.SDFG, terms: int, seed: int):
    """Compile and run a chain fixture on random data.

    :returns: ``(out, src, base)`` so the caller states its own oracle.
    """
    n = 64
    rng = np.random.default_rng(seed)
    src = rng.standard_normal((terms, n))
    base = rng.standard_normal(n)
    out = np.zeros(n)
    sdfg(src=src, base=base, out=out, N=n)
    return out, src, base


def test_body_reinitialized_accumulator_is_not_retargeted():
    """A slot the body overwrites carries nothing across the loop, so there is nothing to retarget.

    CloudSC's ``zexplicit``. To a matcher that looks only at the chain this is indistinguishable
    from a ``jl``-carried reduction; it is not one, because ``acc = 0.0`` sits beside it in the same
    body and ``jl`` is the parallel axis.

    Retargeting hoists that initialization out of the loop, so ``acc`` accumulates ``src`` over
    every ``jl`` and each ``out[jl]`` reads a running total -- on CloudSC, ``tendency_loc_q`` off by
    three orders of magnitude with nothing raised, hence the value assertion.

    ONE term, so the multi-chain refusal cannot stand in for this one.
    """
    sdfg = _scratch_slot_loop(terms=1)
    assert retarget_wcr_accumulators(sdfg) is None, "per-iteration scratch must not be retargeted"
    assert _count_wcr_scalar_targets(sdfg, "lambda a, b: a + b") == 0
    sdfg.validate()

    out, src, base = _run_chain(sdfg, terms=1, seed=4115)
    assert np.allclose(out, base + src.sum(axis=0)), "the scratch slot became a loop-carried sum"


def test_slot_accumulated_twice_per_iteration_is_not_retargeted():
    """Two chains on one slot: the retarget rewrites one and leaves the other on the original.

    The unrolled inner reduction again, this time with a genuinely loop-carried accumulator, so the
    init position cannot be what refuses it. Summing every term across every iteration IS a
    reduction -- just not one expressible by claiming a single chain, so the matcher has to decline.
    Before it did, three terms turned a sum of 1.077926 into 10.059380.
    """
    sdfg = _carried_accumulator_loop(terms=3)
    assert retarget_wcr_accumulators(sdfg) is None, "a slot accumulated twice must not be retargeted"
    assert _count_wcr_scalar_targets(sdfg, "lambda a, b: a + b") == 0
    sdfg.validate()

    out, src, _base = _run_chain(sdfg, terms=3, seed=4117)
    assert np.allclose(out[0], src.sum()), "the multi-chain sum diverged from the sequential oracle"


def test_accumulator_initialized_before_the_loop_is_still_retargeted():
    """The positive control: the same chain IS claimed when it is a real loop-carried accumulator.

    Without this the two refusals above could be had by disabling the matcher outright. Here ``acc``
    is initialized ahead of the loop, read back after it, and touched once per iteration, so it must
    still be privatized into the ``wcr-scalar`` shape ``LoopToMap`` lowers to ``reduction(+:scalar)``.
    """
    sdfg = _carried_accumulator_loop(terms=1)
    assert retarget_wcr_accumulators(sdfg) == 1, "a loop-carried accumulator must still be retargeted"
    assert _count_wcr_scalar_targets(sdfg, "lambda a, b: a + b") >= 1
    sdfg.validate()

    out, src, _base = _run_chain(sdfg, terms=1, seed=4116)
    assert np.allclose(out[0], src.sum()), "retargeting changed the carried sum"


def test_an_accumulator_of_a_pinned_loop_is_not_retargeted():
    """A pinned loop stays a loop: its accumulator gains nothing as a ``wcr-scalar`` (cp2k_density_matrix_trs4's scan
    sums; RevertNonReductionWCR undid them)."""
    sdfg = _carried_accumulator_loop(terms=1)
    next(r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)).pinned_sequential = True
    assert retarget_wcr_accumulators(sdfg) is None


def wcr_write_beside_plain_chain_loop() -> dace.SDFG:
    """``for jl: acc[0] = acc[0] + src[0, jl]; acc[0] += src[1, jl] (WCR)`` on a non-transient ``acc``.

    The shape ``ShortLoopUnroll`` + ``AccumulatorCopyChainToWCR`` leave in seissol_tensor_contraction's
    ``l`` loop: the unrolled ``q`` terms each accumulate into one output slot, and only the last one
    was collapsed to a WCR write. The others stay plain read-modify-write chains on the same slot.
    """
    sdfg = dace.SDFG("wcr_write_beside_plain_chain")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("src", [2, N], dace.float64)
    sdfg.add_array("acc", [1], dace.float64)
    loop = LoopRegion(
        "jl_loop", condition_expr="jl < N", loop_var="jl", initialize_expr="jl = 0", update_expr="jl = jl + 1"
    )
    sdfg.add_node(loop, is_start_block=True)

    plain = loop.add_state("plain_accumulate", is_start_block=True)
    task = plain.add_tasklet("add", {"in_a": None, "in_b": None}, {"__out": None}, "__out = in_a + in_b")
    plain.add_edge(plain.add_read("acc"), None, task, "in_a", mm.Memlet("acc[0]"))
    plain.add_edge(plain.add_read("src"), None, task, "in_b", mm.Memlet("src[0, jl]"))
    plain.add_edge(task, "__out", plain.add_write("acc"), None, mm.Memlet("acc[0]"))

    wcr = loop.add_state("wcr_accumulate")
    task = wcr.add_tasklet("term", {"in_b": None}, {"__out": None}, "__out = in_b")
    wcr.add_edge(wcr.add_read("src"), None, task, "in_b", mm.Memlet("src[1, jl]"))
    wcr.add_edge(task, "__out", wcr.add_write("acc"), None, mm.Memlet("acc[0]", wcr="lambda a, b: a + b"))
    loop.add_edge(plain, wcr, dace.InterstateEdge())

    sdfg.validate()
    return sdfg


def test_wcr_write_beside_a_plain_chain_on_the_same_slot_is_not_retargeted():
    """The retarget redirects the WCR write only; another access to the slot keeps the original array.

    ``_extract_wcr_body`` found the single WCR write on ``acc[0]`` and privatized it, while the plain
    ``acc[0] = acc[0] + src[0, jl]`` chain in the other state went on accumulating into ``acc``. The
    writeback after the loop then overwrote ``acc[0]`` with the private scalar, dropping every
    ``src[0, :]`` term. On seissol_tensor_contraction 8 of the 9 unrolled terms were dropped this way
    and 107032401 of 108321948 outputs were wrong.
    """
    sdfg = wcr_write_beside_plain_chain_loop()
    assert retarget_wcr_accumulators(sdfg) is None, "a slot also accessed by a plain chain was retargeted"
    assert _count_wcr_scalar_targets(sdfg, "lambda a, b: a + b") == 0
    sdfg.validate()

    n = 32
    rng = np.random.default_rng(4118)
    src = rng.standard_normal((2, n))
    acc = np.array([0.5])
    sdfg(src=src, acc=acc, N=n)
    assert np.allclose(acc[0], 0.5 + src.sum()), "the two accumulations into acc[0] diverged from the oracle"


def wcr_write_beside_a_read_of_other_elements_loop() -> dace.SDFG:
    """``for j in range(i): a[i] += bb[j] * a[i - j - 1]`` (WCR): TSVC s118's inner loop.

    The loop reads ``a`` too, but ``a[i - j - 1]`` for ``j`` in ``0..i-1`` is ``a[0:i]``, never the
    ``a[i]`` slot it accumulates into.
    """
    sdfg = dace.SDFG("wcr_write_beside_other_elements")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("bb", [N], dace.float64)
    sdfg.add_symbol("i", dace.int64)
    loop = LoopRegion("j_loop", condition_expr="j < i", loop_var="j", initialize_expr="j = 0", update_expr="j = j + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("accumulate", is_start_block=True)
    task = body.add_tasklet("term", {"x": None, "y": None}, {"__out": None}, "__out = x * y")
    body.add_edge(body.add_read("bb"), None, task, "x", mm.Memlet("bb[j]"))
    body.add_edge(body.add_read("a"), None, task, "y", mm.Memlet("a[i - j - 1]"))
    body.add_edge(task, "__out", body.add_write("a"), None, mm.Memlet("a[i]", wcr="lambda a, b: a + b"))
    sdfg.validate()
    return sdfg


def test_wcr_write_beside_a_read_of_other_elements_is_retargeted():
    """The refusal compared each access with the slot one iteration at a time: ``a[i - j - 1]`` against
    ``a[i]`` is undecidable with ``j`` free, so s118's accumulation stopped being lifted to a reduction.
    Over the loop's range the read is ``a[0:i]``, disjoint from the slot."""
    sdfg = wcr_write_beside_a_read_of_other_elements_loop()
    assert retarget_wcr_accumulators(sdfg) is not None, "a slot no other access touches was refused"
    assert _count_wcr_scalar_targets(sdfg, "lambda a, b: a + b") == 1
    sdfg.validate()

    n, i = 16, 11
    rng = np.random.default_rng(118)
    a, bb = rng.standard_normal(n), rng.standard_normal(n)
    expected = a.copy()
    expected[i] += sum(bb[j] * a[i - j - 1] for j in range(i))
    sdfg(a=a, bb=bb, N=n, i=i)
    assert np.allclose(a, expected)


def running_value_consumer_loop(nested: bool) -> dace.SDFG:
    """``acc = 0; for jl: out[jl] = base[jl] + acc; acc += src[0, jl]`` -- an exclusive scan.

    The chain is the same loop-carried accumulate the positive control claims, but the body also
    READS the running value. With ``nested`` that read sits in a one-trip inner loop, CP2K's shape
    (``alpha[...] += binomial_k_lxa * ...`` inside the ``l`` loop, ``binomial_k_lxa *= ...`` after).
    """
    sdfg, pre, loop = _chain_scaffold(f"chain_running_value_consumer_{int(nested)}", 1)
    init = _add_zero_init(sdfg, "init")
    sdfg.add_edge(pre, init, dace.InterstateEdge())
    sdfg.add_edge(init, loop, dace.InterstateEdge())

    host = loop
    if nested:
        host = LoopRegion(
            "m_loop", condition_expr="m < 1", loop_var="m", initialize_expr="m = 0", update_expr="m = m + 1"
        )
        loop.add_node(host, is_start_block=True)
    consume = host.add_state("consume", is_start_block=True)
    task = consume.add_tasklet("consume", {"in_a": None, "in_b": None}, {"__out": None}, "__out = in_a + in_b")
    consume.add_edge(consume.add_read("base"), None, task, "in_a", mm.Memlet("base[jl]"))
    consume.add_edge(consume.add_read("acc"), None, task, "in_b", mm.Memlet("acc[0]"))
    consume.add_edge(task, "__out", consume.add_write("out"), None, mm.Memlet("out[jl]"))

    first = _add_accumulate_states(loop, 1, first=False)[0]
    loop.add_edge(host if nested else consume, first, dace.InterstateEdge())

    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("nested", [False, True], ids=["sibling_state", "nested_loop"])
def test_accumulator_read_in_the_body_is_not_retargeted(nested):
    """A body that reads the running accumulator is a scan, so the retarget must decline it.

    The retarget accumulates into a private scalar and writes the slot back only after the loop, so
    every read of the slot inside the loop sees the pre-loop seed. CP2K's ``cp2k_grid_integrate``
    hit this through ``binomial_k_lxa``: the ``l`` loop read the running binomial product while the
    ``k`` chain was privatized, every ``lxa == 2`` term lost its binomial factor, and ``hab`` came
    out wrong in 10% of its elements with nothing raised -- hence the value assertion.
    """
    sdfg = running_value_consumer_loop(nested)
    assert retarget_wcr_accumulators(sdfg) is None, "a scan must not be retargeted"
    assert _count_wcr_scalar_targets(sdfg, "lambda a, b: a + b") == 0
    sdfg.validate()

    out, src, base = _run_chain(sdfg, terms=1, seed=4118)
    exclusive = np.concatenate(([0.0], np.cumsum(src[0])[:-1]))
    assert np.allclose(out, base + exclusive), "the body read a stale accumulator"


def test_loop_to_reduce_doesnt_lift_break_loop():
    """LoopToReduce must not pick up a break-loop -- in either emit mode, and without mutating.

    An early exit is a find-FIRST search: any reduction this pass emits scans the whole range, so
    lifting one is a value miscompile rather than a tie mismatch. The no-mutate half is the
    project rule that a pass which does not apply leaves the SDFG bit-identical."""

    @dace.program
    def s481(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N]):
        for i in range(N):
            if d[i] < 0.0:
                break
            a[i] = a[i] + b[i] * c[i]

    for prefer in ("reduce-libnode", "wcr-scalar"):
        sdfg = s481.to_sdfg(simplify=True)
        before = sdfg.to_json()
        res = LiftReductions(phase=ReductionPhase.SCALARS, prefer=prefer).apply_pass(sdfg, {})
        assert res is None
        assert sdfg.to_json() == before, (
            f"LiftReductions(phase=ReductionPhase.SCALARS, {prefer}) refused the loop but still mutated the SDFG"
        )


# ``AugAssignToWCR`` traversal pinning: ``AccumulatorCopyChainToWCR`` used to drive
# ``AugAssignToWCR`` through the generic ``PatternMatchAndApplyRepeated`` VF2 sweep, one
# whole-SDFG match per state per fixpoint round. It now walks the tasklets directly
# (``augassign_to_wcr_candidates`` / ``augassign_to_wcr_in_state``), enumerating the same five
# shapes ``AugAssignToWCR.expressions()`` defines by anchor instead of isomorphism. These
# fixtures pin that the direct walk finds and applies exactly what the generic driver did.


def in_a_loop(sdfg: dace.SDFG) -> dace.SDFGState:
    """A body state of a 4-trip loop: the per-state driver converts a free tasklet only where it repeats."""
    loop = LoopRegion("repeat", "r < 4", "r", "r = 0", "r = r + 1")
    sdfg.add_node(loop, is_start_block=True)
    return loop.add_state("body", is_start_block=True)


def build_free_tasklet_rmw():
    """Expr 0: ``A[0] -> tasklet -> A[0]`` in a loop body, no map, no staging copies."""
    sdfg = dace.SDFG("free_tasklet_rmw")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [6], dace.float64)
    state = in_a_loop(sdfg)
    a_r = state.add_read("A")
    b_r = state.add_read("B")
    a_w = state.add_write("A")
    tasklet = state.add_tasklet("combine", {"__in1": None, "__in2": None}, {"__out": None}, "__out = __in1 + __in2")
    state.add_edge(a_r, None, tasklet, "__in1", mm.Memlet("A[0]"))
    state.add_edge(b_r, None, tasklet, "__in2", mm.Memlet("B[2]"))
    state.add_edge(tasklet, "__out", a_w, None, mm.Memlet("A[0]"))
    sdfg.reset_cfg_list()
    return sdfg


def build_free_map_rmw():
    """Expr 1: ``A[0] -> map_entry -> tasklet -> map_exit -> A[0]``, write subset loop-invariant."""
    sdfg = dace.SDFG("free_map_rmw")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [6], dace.float64)
    state = sdfg.add_state("body", is_start_block=True)
    a_r = state.add_read("A")
    b_r = state.add_read("B")
    a_w = state.add_write("A")
    me, mx = state.add_map("m", dict(i="0:6"))
    tasklet = state.add_tasklet("combine", {"__in1": None, "__in2": None}, {"__out": None}, "__out = __in1 + __in2")
    state.add_memlet_path(a_r, me, tasklet, memlet=mm.Memlet("A[0]"), dst_conn="__in1")
    state.add_memlet_path(b_r, me, tasklet, memlet=mm.Memlet("B[i]"), dst_conn="__in2")
    state.add_memlet_path(tasklet, mx, a_w, memlet=mm.Memlet("A[0]"), src_conn="__out")
    sdfg.reset_cfg_list()
    return sdfg


def build_copy_wrapped_rmw():
    """Expr 2: ``A[0] -> copy_in -> tasklet -> copy_out -> A[0]`` in a loop body, private scalar staging."""
    sdfg = dace.SDFG("copy_wrapped_rmw")
    sdfg.add_array("A", [2], dace.float64)
    sdfg.add_array("B", [6], dace.float64)
    sdfg.add_scalar("a_in", dace.float64, transient=True)
    sdfg.add_scalar("b_in", dace.float64, transient=True)
    sdfg.add_scalar("a_sum", dace.float64, transient=True)
    state = in_a_loop(sdfg)
    a_r = state.add_read("A")
    a_in = state.add_access("a_in")
    b_r = state.add_read("B")
    b_in = state.add_access("b_in")
    tasklet = state.add_tasklet("combine", {"__in1": None, "__in2": None}, {"__out": None}, "__out = __in1 + __in2")
    a_sum = state.add_access("a_sum")
    a_w = state.add_write("A")
    state.add_edge(a_r, None, a_in, None, mm.Memlet("A[0]"))
    state.add_edge(a_in, None, tasklet, "__in1", mm.Memlet("a_in[0]"))
    state.add_edge(b_r, None, b_in, None, mm.Memlet("B[2]"))
    state.add_edge(b_in, None, tasklet, "__in2", mm.Memlet("b_in[0]"))
    state.add_edge(tasklet, "__out", a_sum, None, mm.Memlet("a_sum[0]"))
    state.add_edge(a_sum, None, a_w, None, mm.Memlet("A[0]"))
    sdfg.reset_cfg_list()
    return sdfg


def test_a_read_modify_write_that_runs_once_stays_plain():
    """Outside any loop or map an RMW accumulates nothing, and as a WCR it would lose its order against the
    plain writes a fusion puts beside it (a peeled ``A[N-1] += 1`` next to the map writing ``A[i]``)."""
    sdfg = dace.SDFG("rmw_once")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [6], dace.float64)
    state = sdfg.add_state("once", is_start_block=True)
    tasklet = state.add_tasklet("combine", {"__in1": None, "__in2": None}, {"__out": None}, "__out = __in1 + __in2")
    state.add_edge(state.add_read("A"), None, tasklet, "__in1", mm.Memlet("A[0]"))
    state.add_edge(state.add_read("B"), None, tasklet, "__in2", mm.Memlet("B[2]"))
    state.add_edge(tasklet, "__out", state.add_write("A"), None, mm.Memlet("A[0]"))
    assert augassign_to_wcr_in_state(AugAssignToWCR(), sdfg, state) == 0
    assert not any(e.data.wcr for e in state.edges())


def test_an_accumulation_the_loop_reads_back_stays_plain():
    """``A[0] += B[r]; C[r] = A[0]`` is a scan: as a WCR the read of ``A[0]`` still keeps the loop sequential, so the
    update stays plain (spgemm_hash's running offset; RevertNonReductionWCR undid it)."""
    sdfg = build_free_tasklet_rmw()
    sdfg.add_array("C", [4], dace.float64)
    body = next(iter(sdfg.states()))
    scan = body.parent_graph.add_state_after(body, "scan")
    copy_out = scan.add_tasklet("copy", {"__in": None}, {"__out": None}, "__out = __in")
    scan.add_edge(scan.add_read("A"), None, copy_out, "__in", mm.Memlet("A[0]"))
    scan.add_edge(copy_out, "__out", scan.add_write("C"), None, mm.Memlet("C[r]"))
    sdfg.reset_cfg_list()
    collapse_accumulator_chains(sdfg)
    assert not [e for st in sdfg.states() for e in st.edges() if e.data.wcr]


@dace.program
def scale_owned_rows(x: dace.complex128[M, N], v: dace.complex128[N], out: dace.complex128[M, N]):
    for b in dace.map[0:M]:
        row = np.empty(N, dtype=np.complex128)
        for j in dace.map[0:N]:
            row[j] = x[b, j]
        for j in dace.map[0:N]:
            if v[j].real > 0:
                row[j] = row[j] * v[j]
        out[b, :] = row


def test_an_update_of_a_row_each_map_iteration_owns_stays_plain():
    """``row[j] *= v[j]`` in a branch nest: the nest hands out ``row[j]``, one slot per ``j``, and ``row`` is
    accessed only inside the ``b`` map, one copy per ``b``; nothing repeats the write. As a WCR it was a complex
    product, which no GPU atomic does (QE's vloc_psi_k ``psic[j] = psic[j] * v[j]``)."""
    sdfg = scale_owned_rows.to_sdfg(simplify=True)
    collapse_accumulator_chains(sdfg)
    assert not [e.data for sd in sdfg.all_sdfgs_recursive() for st in sd.states() for e in st.edges() if e.data.wcr]


@pytest.mark.parametrize("build", (build_free_tasklet_rmw, build_free_map_rmw, build_copy_wrapped_rmw))
def test_augassign_traversal_matches_old_generic_driver(build):
    """The direct walk must apply exactly what ``PatternMatchAndApplyRepeated([AugAssignToWCR()])``
    applied, on the same graph, for each anchor shape it enumerates."""
    # Deepcopy from ONE build so unchanged nodes/edges keep the same guid on both sides --
    # two independent ``build()`` calls would mint fresh guids and diverge in ``to_json()``
    # for a reason that has nothing to do with the traversal under test.
    base = build()
    old_sdfg = copy.deepcopy(base)
    new_sdfg = copy.deepcopy(base)

    old_applied = PatternMatchAndApplyRepeated(
        [AugAssignToWCR()], permissive=False, validate=False, validate_all=False
    ).apply_pass(old_sdfg, {})
    old_count = sum(len(v) for v in old_applied.values()) if old_applied else 0

    new_xform = AugAssignToWCR()
    new_count = sum(augassign_to_wcr_in_state(new_xform, new_sdfg, state) for state in list(new_sdfg.states()))

    assert old_count > 0, f"{build.__name__}: fixture did not exercise the old driver"
    assert new_count == old_count, f"{build.__name__}: applied count diverged (old={old_count}, new={new_count})"
    old_sdfg.validate()
    new_sdfg.validate()
    # ``hash_sdfg`` strips guids (freshly minted on every node an ``apply`` creates, so two
    # independently driven runs never share them) and compares everything else structural.
    assert new_sdfg.hash_sdfg() == old_sdfg.hash_sdfg(), (
        f"{build.__name__}: rewritten graph diverged from the old driver"
    )


def test_a_tasklet_computing_more_than_the_fold_is_no_reduction():
    """``acc + 2.0 * a[i]`` folds the doubled array: a ``Reduce`` over the raw one drops the factor."""

    @dace.program
    def doubled_sum(a: dace.float64[N], acc: dace.float64[1]):
        for i in range(N):
            with dace.tasklet:
                x << a[i]
                c << acc[0]
                o >> acc[0]
                o = c + 2.0 * x

    sdfg = doubled_sum.to_sdfg(simplify=True)
    assert LiftReductions(phase=ReductionPhase.SCALARS).apply_pass(sdfg, {}) is None


def test_a_recurrence_the_chain_cannot_split_leaves_the_loop_alone():
    """``acc * 0.5 + a[i]`` is no update of ``acc``: the retarget neither rewrites it nor spins on it."""

    @dace.program
    def decayed_sum(a: dace.float64[N], acc: dace.float64[1]):
        for i in range(N):
            with dace.tasklet:
                x << a[i]
                c << acc[0]
                o >> acc[0]
                o = c * 0.5 + x

    sdfg = decayed_sum.to_sdfg(simplify=True)
    assert retarget_wcr_accumulators(sdfg) is None


def test_a_carried_input_the_tasklet_does_not_feed_is_no_accumulator():
    """``x = y + a[i]; y = c`` reads ``y`` from the previous iteration, but nothing accumulates into it."""

    @dace.program
    def overwritten_seed(a: dace.float64[N], c: dace.float64[1], out: dace.float64[2]):
        x = 0.0
        y = 1.0
        for i in range(N):
            x = y + a[i]
            y = c[0]
        out[0] = x
        out[1] = y

    sdfg = overwritten_seed.to_sdfg(simplify=True)
    LiftReductions(phase=ReductionPhase.SCALARS).apply_pass(sdfg, {})
    a, c, out = np.arange(1.0, 5.0), np.array([7.0]), np.zeros(2)
    sdfg(a=a, c=c, out=out, N=4)
    assert np.allclose(out, [11.0, 7.0])


@pytest.mark.parametrize("second_reader", [False, True])
def test_a_map_fanning_the_accumulator_out_to_another_reader_is_no_pure_update(second_reader):
    """``C[l, j] = A[j]`` beside ``A[j] += B[j]`` reads the running value through the update's own map connector."""
    sdfg = dace.SDFG(f"fan_out_{second_reader}")
    sdfg.add_array("A", [2], dace.float64)
    sdfg.add_array("B", [2], dace.float64)
    sdfg.add_array("C", [4, 2], dace.float64)
    loop = LoopRegion("l", "l < 4", "l", "l = 0", "l = l + 1", sdfg=sdfg)
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    entry, exit_node = state.add_map("m", {"j": "0:2"})
    for conn in ("A", "B"):
        entry.add_in_connector(f"IN_{conn}")
        entry.add_out_connector(f"OUT_{conn}")
        state.add_edge(state.add_read(conn), None, entry, f"IN_{conn}", mm.Memlet(f"{conn}[0:2]"))
    update = state.add_tasklet("update", {"a": None, "b": None}, {"o": None}, "o = a + b")
    state.add_edge(entry, "OUT_A", update, "a", mm.Memlet("A[j]"))
    state.add_edge(entry, "OUT_B", update, "b", mm.Memlet("B[j]"))
    state.add_memlet_path(update, exit_node, state.add_write("A"), src_conn="o", memlet=mm.Memlet("A[j]"))
    if second_reader:
        reader = state.add_tasklet("reader", {"a": None}, {"o": None}, "o = a")
        state.add_edge(entry, "OUT_A", reader, "a", mm.Memlet("A[j]"))
        state.add_memlet_path(reader, exit_node, state.add_write("C"), src_conn="o", memlet=mm.Memlet("C[l, j]"))
    sdfg.validate()
    assert only_read_modify_written(loop, "A") is not second_reader


def test_a_staging_copy_read_after_the_loop_is_kept():
    """``t = s + a[i]; s = t`` folded into ``s`` must not leave a stale ``t`` to a read after the loop."""

    @dace.program
    def staged_sum(a: dace.float64[N], out: dace.float64[2]):
        s = 1.0
        t = 0.0
        for i in range(N):
            t = s + a[i]
            s = t
        out[0] = t
        out[1] = s

    sdfg = staged_sum.to_sdfg(simplify=False)
    LiftReductions(phase=ReductionPhase.SCALARS).apply_pass(sdfg, {})
    collapse_accumulator_chains(sdfg)
    retarget_wcr_accumulators(sdfg)
    a, out = np.arange(1.0, 5.0), np.zeros(2)
    sdfg(a=a, out=out, N=4)
    assert np.allclose(out, [11.0, 11.0])


# Reproducer: the privatized row sum of a transient filled outside its nest (``y = np.zeros_like(x)``) reads y in, so
# no pass drops the fill as dead (DeadFillElimination did before the 11-S2 switch, the rows then summed onto stale
# values).
def test_a_row_sum_seeded_by_an_outer_fill_reads_the_fill():
    nnz = dace.symbol("nnz")

    @dace.program
    def csr_steps(
        ptr: dace.int64[N + 1], idx: dace.int64[nnz], val: dace.float64[nnz], x: dace.float64[N], steps: dace.int64
    ):
        for t in range(steps):
            y = np.zeros_like(x)
            for i in range(N):
                for k in range(ptr[i], ptr[i + 1]):
                    y[i] += val[k] * x[idx[k]]
            x[:] = 0.5 * y

    sdfg = csr_steps.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True, nonnegative_symbols=["N", "nnz", "steps"])
    hidden = [
        (node.label, name)
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.NestedSDFG)
        for name in node.out_connectors
        if name not in node.in_connectors
        for state in node.sdfg.states()
        for read in state.data_nodes()
        if read.data == name and state.out_degree(read) > 0
    ]
    assert not hidden, hidden
    rng = np.random.default_rng(0)
    ptr = np.sort(rng.integers(0, 400, 51))
    ptr[0], ptr[-1] = 0, 400
    idx, val, x = rng.integers(0, 50, 400), rng.random(400), rng.random(50)
    expected = x.copy()
    for t in range(5):
        expected = 0.5 * np.array([val[ptr[i] : ptr[i + 1]] @ expected[idx[ptr[i] : ptr[i + 1]]] for i in range(50)])
    sdfg(ptr=ptr, idx=idx, val=val, x=x, steps=5, N=50, nnz=400)
    assert np.allclose(x, expected)


if __name__ == "__main__":
    test_two_scatters_through_a_loop_assigned_index_are_not_accumulators()
    test_a_sum_chain_over_the_accumulator_is_a_reduction()
    test_a_mixed_operator_update_of_the_accumulator_stays_a_loop()
    test_a_staged_sum_a_branch_condition_reads_keeps_its_scalar()
    test_sdfg_api_sum_reduction_is_lifted("reduce-libnode")
    test_sdfg_api_sum_reduction_is_lifted("wcr-scalar")
    test_frontend_augassign_length1_array_is_lifted()
    test_frontend_augassign_array_slice_is_lifted("reduce-libnode")
    test_frontend_augassign_array_slice_is_lifted("wcr-scalar")
    test_interstate_edge_direct_index_is_lifted("reduce-libnode")
    test_interstate_edge_direct_index_is_lifted("wcr-scalar")
    test_conditional_interstate_gt_lifts_to_max()
    test_conditional_interstate_lt_lifts_to_min()
    test_conditional_interstate_unrelated_array_is_not_lifted()
    test_interstate_edge_bitwise_or_is_lifted()
    test_interstate_edge_bitwise_and_is_lifted()
    test_interstate_edge_logical_or_is_lifted()
    test_interstate_edge_logical_and_is_lifted()
    test_tasklet_body_boolop_or_is_lifted()
    test_any_pattern_not_lifted_without_permissive()
    test_any_pattern_lifts_to_or_in_permissive("reduce-libnode")
    test_any_pattern_lifts_to_or_in_permissive("wcr-scalar")
    test_all_pattern_lifts_to_and_in_permissive("reduce-libnode")
    test_all_pattern_lifts_to_and_in_permissive("wcr-scalar")
    test_any_pattern_symbol_bridge_via_tmp_scalar("reduce-libnode")
    test_any_pattern_symbol_bridge_via_tmp_scalar("wcr-scalar")
    test_array_slot_sum_reduction_is_lifted("reduce-libnode")
    test_array_slot_sum_reduction_is_lifted("wcr-scalar")
    test_reduce_lift_inside_nested_sdfg_uses_the_nested_sdfgs_arrays("reduce-libnode")
    test_reduce_lift_inside_nested_sdfg_uses_the_nested_sdfgs_arrays("wcr-scalar")
    test_reduce_refusal_inside_nested_sdfg_ignores_a_same_named_outer_transient()
    test_retarget_wcr_accumulator_inside_nested_sdfg_uses_the_nested_sdfgs_arrays()
    test_a_diagonal_read_folds_the_diagonal_only()
    test_an_input_wider_than_the_accumulator_stays_a_loop()
    test_three_running_sums_in_one_loop_are_three_reductions()
    test_per_row_inner_reduction_multidim_is_lifted("reduce-libnode")
    test_per_row_inner_reduction_multidim_is_lifted("wcr-scalar")
    test_array_slot_dot_product_is_lifted("reduce-libnode")
    test_array_slot_dot_product_is_lifted("wcr-scalar")
    test_array_slot_const_product_not_lifted_iv("reduce-libnode")
    test_array_slot_const_product_not_lifted_iv("wcr-scalar")
    test_a_strided_interstate_edge_sum_reduces_only_the_visited_elements(2)
    test_a_strided_interstate_edge_sum_reduces_only_the_visited_elements(3)
    test_a_strided_conditional_interstate_edge_max_reduces_only_the_visited_elements(2)
    test_a_strided_conditional_interstate_edge_max_reduces_only_the_visited_elements(3)
    test_gather_sum_reduction_is_lifted("reduce-libnode")
    test_gather_sum_reduction_is_lifted("wcr-scalar")
    test_gemm_innermost_loop_not_lifted_to_reduce("reduce-libnode")
    test_gemm_innermost_loop_not_lifted_to_reduce("wcr-scalar")
    test_matvec_innermost_loop_not_lifted_to_reduce("reduce-libnode")
    test_matvec_innermost_loop_not_lifted_to_reduce("wcr-scalar")
    test_outer_axis_reduction_per_column_is_lifted("reduce-libnode")
    test_outer_axis_reduction_per_column_is_lifted("wcr-scalar")
    test_masked_compound_gather_is_lifted("reduce-libnode")
    test_masked_compound_gather_is_lifted("wcr-scalar")
    test_interleaved_two_accumulators_both_lift("reduce-libnode")
    test_interleaved_two_accumulators_both_lift("wcr-scalar")
    test_interleaved_two_accumulator_lifts_both_after_loop_fission()
    test_interleaved_dual_strided_lifts_to_two_reduce_nodes()
    test_geometric_iv_handled_by_induction_pass_not_loop_to_reduce()
    test_split_two_strided_loops_both_lift("reduce-libnode")
    test_split_two_strided_loops_both_lift("wcr-scalar")
    test_wcr_scalar_refuses_scan_shape_recurrence()
    test_scalarised_scan_writeback_into_folded_array_not_lifted()
    test_transient_scan_writeback_not_lifted()
    test_double_buffer_carry_scan_not_lifted()
    test_scatter_by_index_array_is_not_retargeted()
    test_scatter_with_guarded_bin_index_is_not_retargeted()
    test_guarded_scatter_histogram_keeps_every_bin()
    test_body_reinitialized_accumulator_is_not_retargeted()
    test_slot_accumulated_twice_per_iteration_is_not_retargeted()
    test_accumulator_initialized_before_the_loop_is_still_retargeted()
    test_an_accumulator_of_a_pinned_loop_is_not_retargeted()
    test_wcr_write_beside_a_plain_chain_on_the_same_slot_is_not_retargeted()
    test_wcr_write_beside_a_read_of_other_elements_is_retargeted()
    test_accumulator_read_in_the_body_is_not_retargeted(False)
    test_accumulator_read_in_the_body_is_not_retargeted(True)
    test_loop_to_reduce_doesnt_lift_break_loop()
    test_a_read_modify_write_that_runs_once_stays_plain()
    test_an_accumulation_the_loop_reads_back_stays_plain()
    test_an_update_of_a_row_each_map_iteration_owns_stays_plain()
    test_augassign_traversal_matches_old_generic_driver(build_free_tasklet_rmw)
    test_augassign_traversal_matches_old_generic_driver(build_free_map_rmw)
    test_augassign_traversal_matches_old_generic_driver(build_copy_wrapped_rmw)
    test_a_tasklet_computing_more_than_the_fold_is_no_reduction()
    test_a_recurrence_the_chain_cannot_split_leaves_the_loop_alone()
    test_a_carried_input_the_tasklet_does_not_feed_is_no_accumulator()
    test_a_map_fanning_the_accumulator_out_to_another_reader_is_no_pure_update(False)
    test_a_map_fanning_the_accumulator_out_to_another_reader_is_no_pure_update(True)
    test_a_staging_copy_read_after_the_loop_is_kept()
    test_a_row_sum_seeded_by_an_outer_fill_reads_the_fill()
