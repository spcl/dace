# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Strengthening test for LiftReductions tie-breaking on non-strict comparisons.

The sequential source ``if a[i] OP x: x = a[i]; index = i`` picks a different one
of several equal extremes depending on the guard's strictness: a strict ``>`` /
``<`` never updates on a tie, so it keeps the FIRST occurrence; a non-strict
``>=`` / ``<=`` DOES update, so it keeps the LAST. The default ``ArgReduce`` scan
(``tie='first'``) is strict and so first-occurrence only, while ``LiftReductions`` maps
BOTH ``ast.Gt`` and ``ast.GtE`` to Max (see ``recurrence.GUARDED_FOLDS``).

LiftReductions resolves this with ``ArgReduce(tie='last')`` for the non-strict shape, a
forward scan with the same non-strict comparison, so both forms lift and each keeps
its own sequential tie semantics, NaN data included. These tests build argmax/argmin
loops over arrays whose extreme appears at MORE THAN ONE position and assert the
lift fires and the value AND index are bit-exact with the sequential reference.
"""

import numpy as np
import pytest

import dace
from dace.frontend.python.parser import DaceProgram
from dace.libraries.standard.nodes import Reduce
from dace.properties import CodeBlock
from dace.sdfg.state import BreakBlock, ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize.idiom_recognition.carried import LiftReductions, ReductionPhase

N = dace.symbol("N")


def _num_loops(sdfg):
    return sum(1 for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable)


def _build_symbol_argmax_index_ge(label: str, op: str = ">="):
    """Symbol-carrier argmax WITH index (TSVC s315 shape) under a parametric guard.

    Mirrors the existing test's ``build_symbol_argmax_index_sdfg`` but with a
    parametric operator so we can exercise ``>=`` / ``<=`` tie-breaking.
    """
    sdfg = dace.SDFG(label)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("result", [1], dace.float64)
    sdfg.add_array("idx_result", [1], dace.int64)
    sdfg.add_symbol("x", dace.float64)
    sdfg.add_symbol("index", dace.int64)
    sdfg.add_symbol("a_index", dace.float64)

    init_state = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion(
        label + "_loop", initialize_expr="i = 1", condition_expr="i < N", update_expr="i = i + 1", loop_var="i"
    )
    sdfg.add_node(loop)
    sdfg.add_edge(init_state, loop, dace.InterstateEdge(assignments={"x": "a[0]", "index": "0"}))

    start_blk = loop.add_state("start", is_start_block=True)
    cond_prep = loop.add_state("cond_prep")
    cond_block = ConditionalBlock("cond_block")
    loop.add_node(cond_block)
    loop.add_edge(start_blk, cond_prep, dace.InterstateEdge(assignments={"a_index": "a[i]"}))
    loop.add_edge(cond_prep, cond_block, dace.InterstateEdge())
    cond_code = f"(a_index {op} x)"

    true_branch = ControlFlowRegion(label + "_true")
    cond_block.add_branch(CodeBlock(cond_code), true_branch)
    t1 = true_branch.add_state("t1", is_start_block=True)
    t2 = true_branch.add_state("t2")
    true_branch.add_edge(t1, t2, dace.InterstateEdge(assignments={"x": "a[i]", "index": "i"}))

    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge())
    wv = post.add_write("result")
    tv = post.add_tasklet("write_val", {}, {"__o"}, "__o = x", language=dace.dtypes.Language.Python)
    post.add_edge(tv, "__o", wv, None, dace.Memlet(data="result", subset="0"))
    wi = post.add_write("idx_result")
    ti = post.add_tasklet("write_idx", {}, {"__o"}, "__o = index", language=dace.dtypes.Language.Python)
    post.add_edge(ti, "__o", wi, None, dace.Memlet(data="idx_result", subset="0"))
    return sdfg


def _sequential_argextreme(a, op: str):
    """Reference for ``x=a[0]; index=0; for i in 1..: if a[i] OP x: x=a[i]; index=i``."""
    x = a[0]
    index = 0
    for i in range(1, len(a)):
        hit = {">": a[i] > x, ">=": a[i] >= x, "<": a[i] < x, "<=": a[i] <= x}[op]
        if hit:
            x = a[i]
            index = i
    return x, index


# ``a`` has its max 3.0 at 0 AND 2, and its min -1.0 at 1 AND 3, so every guard's
# tie choice is observable: strict keeps the first, non-strict the last.
_TIE_ARRAY = np.array([3.0, -1.0, 3.0, -1.0])


@pytest.mark.parametrize("op,expected_idx", [(">", 0), (">=", 2), ("<", 1), ("<=", 3)])
def test_index_tie_breaking_matches_sequential(op: str, expected_idx: int) -> None:
    """An argmax/argmin-with-index loop over an array with a REPEATED extreme must
    lift AND report the index its own sequential guard would: FIRST occurrence for
    the strict ``>`` / ``<``, LAST for the non-strict ``>=`` / ``<=``.
    """
    from dace.libraries.standard.nodes import ArgReduce

    a = _TIE_ARRAY.copy()
    n = a.shape[0]
    exp_val, exp_idx = _sequential_argextreme(a, op)
    assert exp_idx == expected_idx  # sanity: the reference itself picks the tie we expect

    sdfg = _build_symbol_argmax_index_ge(f"tie_{LiftReductions.__name__}_{expected_idx}", op=op)
    sdfg.validate()
    res = LiftReductions(phase=ReductionPhase.ARG_REDUCTIONS).apply_pass(sdfg, {})
    assert res == 1, f"argmax-with-index under {op!r} must lift (a refusal costs the parallelism)"
    sdfg.validate()
    assert _num_loops(sdfg) == 0, "the sequential loop must be gone"
    assert sum(1 for nd, _ in sdfg.all_nodes_recursive() if isinstance(nd, ArgReduce)) == 1

    val = np.zeros(1)
    idx = np.zeros(1, dtype=np.int64)
    sdfg(a=a, result=val, idx_result=idx, N=n)
    assert val[0] == exp_val, f"value: got {val[0]}, expected {exp_val}"
    assert idx[0] == exp_idx, f"index: got {idx[0]}, expected {exp_idx} (guard {op!r})"


@pytest.mark.parametrize("op", [">", ">=", "<", "<="])
def test_index_lift_bit_exact_on_random_and_all_equal(op: str) -> None:
    """The lifted arg-reduce is bit-exact with the sequential loop on random data
    (no ties) and on an ALL-EQUAL array (maximal ties -- every position is an
    extreme, so the tie rule alone decides: index 0 strict, N-1 non-strict)."""
    rng = np.random.default_rng(315)
    tag = {">": "gt", ">=": "ge", "<": "lt", "<=": "le"}[op]
    cases = (rng.standard_normal(24), np.full(9, 2.5), np.array([1.0, 1.0, 5.0, 5.0, 5.0, 1.0]))
    for k, a in enumerate(cases):
        exp_val, exp_idx = _sequential_argextreme(a, op)
        # A distinct SDFG name per case -- same-named builds share a .dacecache dir.
        sdfg = _build_symbol_argmax_index_ge(f"bitexact_{tag}_{k}", op=op)
        assert LiftReductions(phase=ReductionPhase.ARG_REDUCTIONS).apply_pass(sdfg, {}) == 1
        sdfg.validate()
        val = np.zeros(1)
        idx = np.zeros(1, dtype=np.int64)
        sdfg(a=a.copy(), result=val, idx_result=idx, N=a.shape[0])
        assert val[0] == exp_val, f"{op}: value {val[0]} != {exp_val}"
        assert idx[0] == exp_idx, f"{op}: index {idx[0]} != {exp_idx}"


_AL = dace.symbol("AL")


def _build_strided_abs_argmax_index_sdfg(label: str, op: str):
    """TSVC s318 shape: abs-transformed argmax/argmin WITH index over the strided
    gather ``a[k + (i-1)*inc]`` that ``InductionVariableSubstitution`` leaves
    (``k`` bound pre-loop to ``inc``, so the gather is ``a[inc*i]``). Mirrors the
    existing test's builder, with a parametric guard for the tie semantics."""
    sdfg = dace.SDFG(label)
    sdfg.add_symbol("AL", dace.int64)
    sdfg.add_array("a", [_AL], dace.float64)
    sdfg.add_array("result", [1], dace.float64)
    sdfg.add_array("idx_result", [1], dace.int64)
    sdfg.add_symbol("N", dace.int64)
    for s, t in (
        ("x", dace.float64),
        ("index", dace.int64),
        ("a_index", dace.float64),
        ("inc", dace.int32),
        ("k", dace.int32),
    ):
        sdfg.add_symbol(s, t)

    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion(
        label + "_loop", initialize_expr="i = 1", condition_expr="i < N", update_expr="i = i + 1", loop_var="i"
    )
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge(assignments={"x": "abs(a[0])", "index": "0", "k": "inc"}))

    sb = loop.add_state("start", is_start_block=True)
    cp = loop.add_state("cond_prep")
    cb = ConditionalBlock("cb")
    loop.add_node(cb)
    loop.add_edge(sb, cp, dace.InterstateEdge(assignments={"a_index": "a[k + (i - 1) * inc]"}))
    loop.add_edge(cp, cb, dace.InterstateEdge())
    tb = ControlFlowRegion(label + "_true")
    cb.add_branch(CodeBlock(f"(abs(a_index) {op} x)"), tb)
    t1 = tb.add_state("t1", is_start_block=True)
    t2 = tb.add_state("t2")
    tb.add_edge(t1, t2, dace.InterstateEdge(assignments={"x": "abs(a_index)", "index": "i"}))

    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge())
    tv = post.add_tasklet("wv", {}, {"__o"}, "__o = x", language=dace.dtypes.Language.Python)
    post.add_edge(tv, "__o", post.add_write("result"), None, dace.Memlet("result[0]"))
    ti = post.add_tasklet("wi", {}, {"__o"}, "__o = index", language=dace.dtypes.Language.Python)
    post.add_edge(ti, "__o", post.add_write("idx_result"), None, dace.Memlet("idx_result[0]"))
    return sdfg


@pytest.mark.parametrize("op,expected_idx", [(">", 0), (">=", 4), ("<", 1), ("<=", 5)])
def test_strided_abs_index_tie_breaking_s318(op: str, expected_idx: int) -> None:
    """The strided abs+index path (TSVC s318) lifts under BOTH guards and keeps each
    guard's occurrence: FIRST for the strict one, LAST for the non-strict one."""
    from dace.libraries.standard.nodes import ArgReduce

    inc, n = 2, 6
    al = inc * (n - 1) + 4
    # |a[inc*j]| for j in 0..5 == [3, 1, 3, 1, 3, 1]: the max 3 repeats at j=0,2,4
    # and the min 1 at j=1,3,5, so every guard's tie choice is observable.
    a = np.zeros(al)
    for j, v in enumerate([3.0, -1.0, 3.0, 1.0, -3.0, 1.0]):
        a[inc * j] = v

    sdfg = _build_strided_abs_argmax_index_sdfg(f"s318_tie_{expected_idx}", op=op)
    sdfg.validate()
    assert LiftReductions(phase=ReductionPhase.ARG_REDUCTIONS).apply_pass(sdfg, {}) == 1, (
        f"strided abs-argmax-with-index under {op!r} must lift"
    )
    sdfg.validate()
    assert _num_loops(sdfg) == 0
    assert sum(1 for nd, _ in sdfg.all_nodes_recursive() if isinstance(nd, ArgReduce)) == 1

    val = np.zeros(1)
    idx = np.zeros(1, dtype=np.int64)
    sdfg(a=a.copy(), result=val, idx_result=idx, N=n, inc=inc, AL=al)

    # Sequential reference over the same reduction set (seed j=0, then i=1..n-1).
    strided = np.abs(a[[inc * j for j in range(n)]])
    exp_val, exp_idx = _sequential_argextreme(strided, op)
    assert exp_idx == expected_idx  # sanity: the reference itself picks the tie we expect
    assert val[0] == exp_val, f"value: got {val[0]}, expected {exp_val}"
    assert idx[0] == exp_idx, f"index: got {idx[0]}, expected {exp_idx} (guard {op!r})"


@pytest.mark.parametrize("op,strict", [(">", True), (">=", False)])
def test_2d_index_tie_breaking_matches_sequential(op, strict):
    """The 2-D nest (TSVC s3110) must lift under BOTH guards, with the flat
    ArgReduce's decomposed (xindex, yindex) matching the sequential nest's
    row-major tie choice: first occurrence for ``>``, last for ``>=``."""
    from dace.libraries.standard.nodes import ArgReduce
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    M = dace.symbol("M")

    if strict:

        @dace.program
        def argmax2d(aa: dace.float64[M, M], out: dace.float64[3]):
            maxv = aa[0, 0]
            xindex = 0
            yindex = 0
            for i in range(M):
                for j in range(M):
                    if aa[i, j] > maxv:
                        maxv = aa[i, j]
                        xindex = i
                        yindex = j
            out[0] = maxv
            out[1] = float(xindex)
            out[2] = float(yindex)
    else:

        @dace.program
        def argmax2d(aa: dace.float64[M, M], out: dace.float64[3]):
            maxv = aa[0, 0]
            xindex = 0
            yindex = 0
            for i in range(M):
                for j in range(M):
                    if aa[i, j] >= maxv:
                        maxv = aa[i, j]
                        xindex = i
                        yindex = j
            out[0] = maxv
            out[1] = float(xindex)
            out[2] = float(yindex)

    sdfg = argmax2d.to_sdfg(simplify=True)
    sdfg.name = f"argmax2d_{'strict' if strict else 'non_strict'}"
    canonicalize(sdfg, validate=True, peel_limit=4)
    assert sum(1 for nd, _ in sdfg.all_nodes_recursive() if isinstance(nd, ArgReduce)) == 1, "2-D nest must lift"
    assert _num_loops(sdfg) == 0

    m = 5
    # A repeated max placed at two row-major positions, so the tie rule is observable.
    aa = np.zeros((m, m))
    aa[1, 3] = 9.0
    aa[3, 2] = 9.0
    out = np.zeros(3)
    sdfg(aa=aa.copy(), out=out, M=m)

    # Sequential reference for the exact nest above.
    maxv, xi, yi = aa[0, 0], 0, 0
    for i in range(m):
        for j in range(m):
            if (aa[i, j] > maxv) if strict else (aa[i, j] >= maxv):
                maxv, xi, yi = aa[i, j], i, j
    assert (xi, yi) == ((1, 3) if strict else (3, 2))  # sanity: the guards disagree here
    assert out[0] == maxv, f"value: got {out[0]}, expected {maxv}"
    assert (int(out[1]), int(out[2])) == (xi, yi), f"index: got ({out[1]}, {out[2]}), expected ({xi}, {yi})"


# The ``tie_break`` knob: BOTH tie rules selectable, 'infer' the default.


@pytest.mark.parametrize("op,expected_idx", [(">", 0), (">=", 2), ("<", 1), ("<=", 3)])
def test_default_tie_break_is_infer_and_reproduces_the_guard(op: str, expected_idx: int) -> None:
    """The knob's DEFAULT must leave today's behaviour untouched: ``tie_break``
    defaults to ``'infer'``, and an explicit ``'infer'`` resolves ``last_wins``
    to exactly the guard-strictness inference (non-strict -> last-wins)."""
    assert LiftReductions(phase=ReductionPhase.ARG_REDUCTIONS).tie_break == "infer", (
        "the default must not move the corpus"
    )
    inferred = op in (">=", "<=")
    for pass_instance in (
        LiftReductions(phase=ReductionPhase.ARG_REDUCTIONS),
        LiftReductions(phase=ReductionPhase.ARG_REDUCTIONS, tie_break="infer"),
    ):
        sdfg = _build_symbol_argmax_index_ge(f"infer_{expected_idx}", op=op)
        loop = next(r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable)
        m = pass_instance._match(loop, sdfg)
        assert m is not None
        assert m.last_wins is inferred, f"{op!r}: inferred last_wins {m.last_wins}, expected {inferred}"


# Each case pins the tie rule AGAINST the guard's own strictness, so the knob is
# the only thing that can produce the expected index: ``ref_op`` is the guard
# whose sequential semantics the knob-pinned lift must now match (same reduction
# direction, opposite strictness).
@pytest.mark.parametrize(
    "op,knob,ref_op",
    [
        (">=", "first", ">"),
        (">", "last", ">="),
        ("<=", "first", "<"),
        ("<", "last", "<="),
    ],
)
def test_tie_break_knob_overrides_the_inferred_rule(op: str, knob: str, ref_op: str) -> None:
    """``tie_break='first'`` / ``'last'`` select the tie semantics explicitly,
    overriding the inference. On an array with a REPEATED extreme the two rules
    disagree, so the knob is directly observable in the returned index."""
    from dace.libraries.standard.nodes import ArgReduce

    a = _TIE_ARRAY.copy()
    exp_val, exp_idx = _sequential_argextreme(a, ref_op)
    inferred_val, inferred_idx = _sequential_argextreme(a, op)
    assert exp_idx != inferred_idx  # sanity: the knob really is what decides here

    sdfg = _build_symbol_argmax_index_ge(f"knob_{knob}_{exp_idx}", op=op)
    sdfg.validate()
    assert LiftReductions(phase=ReductionPhase.ARG_REDUCTIONS, tie_break=knob).apply_pass(sdfg, {}) == 1, (
        f"{op!r} under tie_break={knob!r} must still lift"
    )
    sdfg.validate()
    assert _num_loops(sdfg) == 0
    assert sum(1 for nd, _ in sdfg.all_nodes_recursive() if isinstance(nd, ArgReduce)) == 1

    val = np.zeros(1)
    idx = np.zeros(1, dtype=np.int64)
    sdfg(a=a, result=val, idx_result=idx, N=a.shape[0])
    assert val[0] == exp_val, f"value: got {val[0]}, expected {exp_val}"
    assert idx[0] == exp_idx, f"tie_break={knob!r} on guard {op!r}: index {idx[0]} != {exp_idx}"


@pytest.mark.parametrize("knob", ["first", "last"])
def test_tie_break_knob_is_a_noop_for_the_value_only_shape(knob: str) -> None:
    """Without an index carrier the tie rule is unobservable -- both choices yield
    the same extreme VALUE -- so ``last_wins`` stays False whatever the knob
    says."""

    @dace.program
    def s314(a: dace.float64[N], result: dace.float64[1]):
        x = a[0]
        for i in range(1, N):
            if a[i] >= x:
                x = a[i]
        result[0] = x

    sdfg = s314.to_sdfg(simplify=True)
    loop = next(r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable)
    m = LiftReductions(phase=ReductionPhase.ARG_REDUCTIONS, tie_break=knob)._match(loop, sdfg)
    assert m is not None and m.idx_carrier_name is None
    assert m.last_wins is False, "no index tracked -> the tie rule is unobservable"


# Break / early-exit loops: refused, under EVERY tie rule.

NB = dace.symbol("NB")


@dace.program
def _break_argmax_value_only(a: dace.float64[NB], result: dace.float64[1]):
    """A find-FIRST search, NOT a reduction: it stops at the first element that
    beats the seed, so ``x`` ends up holding that element -- not ``max(a)``."""
    x = a[0]
    for i in range(1, NB):
        if a[i] > x:
            x = a[i]
            break
    result[0] = x


# ``a[1] == 1.0`` is the first element exceeding the seed ``a[0] == 0.0``, so the
# sequential loop exits there with x == 1.0; a whole-range Reduce(Max) would say
# 5.0. The two answers differ, so a wrong lift cannot hide.
_BREAK_ARRAY = np.array([0.0, 1.0, 5.0, 2.0])


def _sequential_break_argmax(a):
    """Reference for ``x = a[0]; for i in 1..: if a[i] > x: x = a[i]; break``."""
    x = a[0]
    for i in range(1, a.shape[0]):
        if a[i] > x:
            x = a[i]
            break
    return x


def test_break_loop_is_not_lifted_to_a_whole_range_reduce() -> None:
    """A break/early-exit loop must NOT be lifted by LiftReductions (DEFAULT pass, no
    knob involved). It is a find-first search whose carrier holds the value at the
    EXIT iteration, while every arg-reduce this pass emits scans the whole range.

    Before the break guard this loop LIFTED and miscompiled the VALUE: the
    data-carrier true-branch check counts only non-empty ``SDFGState`` s, so the
    ``BreakBlock`` slipped through and the loop became ``max(a) == 5.0`` instead
    of the sequential ``1.0``. This is a wrong VALUE, not merely a wrong tie.

    Nothing in the pipeline rewrites a break loop, so refusing here costs no parallelism:
    the loop reaches this pass sequential and stays sequential.
    """
    sdfg = _break_argmax_value_only.to_sdfg(simplify=True)
    sdfg.name = "break_argmax_value_only_refused"
    assert any(isinstance(nd, BreakBlock) for nd, _ in sdfg.all_nodes_recursive()), "the break must survive to the pass"
    assert _num_loops(sdfg) == 1

    assert LiftReductions(phase=ReductionPhase.ARG_REDUCTIONS).apply_pass(sdfg, {}) is None, (
        "a break loop is a find-first, not a reduction"
    )
    assert _num_loops(sdfg) == 1, "the sequential break loop must be left alone"
    assert sum(1 for nd, _ in sdfg.all_nodes_recursive() if isinstance(nd, Reduce)) == 0
    sdfg.validate()

    # And it still computes the sequential answer.
    a = _BREAK_ARRAY.copy()
    exp = _sequential_break_argmax(a)
    assert exp == 1.0 and np.max(a) == 5.0  # sanity: the two candidate answers differ
    out = np.zeros(1)
    sdfg(a=a.copy(), result=out, NB=a.shape[0])
    assert out[0] == exp, f"got {out[0]}, expected the sequential {exp} (a whole-range Reduce(Max) gives 5.0)"


@pytest.mark.parametrize("knob", ["infer", "first", "last"])
def test_break_loop_is_refused_under_every_tie_break(knob: str) -> None:
    """The knob cannot buy a break loop a lift: the break refusal precedes any
    tie-rule resolution, so ``tie_break='last'`` can never force a last-wins scan
    onto a search that is first-wins by definition."""
    sdfg = _break_argmax_value_only.to_sdfg(simplify=True)
    sdfg.name = f"break_argmax_value_only_refused_{knob}"
    assert LiftReductions(phase=ReductionPhase.ARG_REDUCTIONS, tie_break=knob).apply_pass(sdfg, {}) is None
    assert _num_loops(sdfg) == 1
    out = np.zeros(1)
    sdfg(a=_BREAK_ARRAY.copy(), result=out, NB=_BREAK_ARRAY.shape[0])
    assert out[0] == _sequential_break_argmax(_BREAK_ARRAY)


def _build_symbol_argmax_index_with_break(label: str, op: str):
    """The s315 argmax-with-index shape plus a ``break`` in the true branch --
    a find-first-that-beats-the-seed that also records its position."""
    sdfg = _build_symbol_argmax_index_ge(label, op=op)
    true_branch = next(
        br for r in sdfg.all_control_flow_regions() if isinstance(r, ConditionalBlock) for _c, br in r.branches
    )
    brk = BreakBlock("brk")
    true_branch.add_node(brk)
    true_branch.add_edge(next(n for n in true_branch.nodes() if n.label == "t2"), brk, dace.InterstateEdge())
    return sdfg


@pytest.mark.parametrize("knob", ["infer", "first", "last"])
@pytest.mark.parametrize("op", [">", ">="])
def test_break_with_index_loop_is_refused_under_every_tie_break(op: str, knob: str) -> None:
    """The index-tracking break shape is refused too, so ``last_wins`` is never
    resolved for a break-derived loop -- the knob cannot force a last-wins scan
    onto a search that is first-wins by definition.

    (This shape was ALREADY refused before the break guard: the symbol-carrier
    true-branch check rejects any non-``SDFGState`` node. The test pins that
    property so it cannot regress -- the value-only path above is the one that
    actually miscompiled.)
    """
    tag = {">": "gt", ">=": "ge"}[op]
    sdfg = _build_symbol_argmax_index_with_break(f"brkidx_{tag}_{knob}", op=op)
    loop = next(r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable)
    assert LiftReductions(phase=ReductionPhase.ARG_REDUCTIONS, tie_break=knob)._match(loop, sdfg) is None, (
        "a break-derived loop must never reach a tie rule"
    )


# The same s318 tie question, but on FRONTEND-built programs.
#
# Every tie test above hands the pass a hand-built SDFG carrying the gather in
# its already-closed form ``a[inc*i]``. That is the shape LiftReductions sees only
# AFTER induction-variable closure, so a fixture cannot tell whether the tie rule
# survives the frontend's own lowering of ``abs`` and the guard. These build the
# loop with ``@dace.program`` instead: strict ``>`` must keep the FIRST occurrence
# of the extreme, non-strict ``>=`` the LAST, and the lifted answer must equal the
# sequential one for BOTH value and index.

NA = dace.symbol("NA")
NI = dace.symbol("NI")
INC = dace.symbol("INC")


@dace.program
def _s318_strict(a: dace.float64[NA], result: dace.float64[1], idx_result: dace.int64[1]):
    index = 0
    maxv = abs(a[0])
    for i in range(1, NI):
        v = abs(a[INC * i])
        if v > maxv:
            index = i
            maxv = v
    result[0] = maxv
    idx_result[0] = index


@dace.program
def _s318_non_strict(a: dace.float64[NA], result: dace.float64[1], idx_result: dace.int64[1]):
    index = 0
    maxv = abs(a[0])
    for i in range(1, NI):
        v = abs(a[INC * i])
        if v >= maxv:
            index = i
            maxv = v
    result[0] = maxv
    idx_result[0] = index


def check_s318_frontend_tie(prog: DaceProgram, op: str, expected_idx: int) -> None:
    from dace.libraries.standard.nodes import ArgReduce

    inc, n_iter = 2, 6
    # |a[inc*j]| for j in 0..5 == [3, 1, 3, 1, 3, 1]: the max repeats at j=0,2,4,
    # so strict keeps 0 and non-strict keeps 4 -- the tie choice is observable.
    a = np.zeros(inc * n_iter)
    for j, v in enumerate([3.0, -1.0, 3.0, 1.0, -3.0, 1.0]):
        a[inc * j] = v

    exp_val, exp_idx = _sequential_argextreme(np.abs(a[[inc * j for j in range(n_iter)]]), op)
    assert exp_idx == expected_idx  # sanity: the reference itself picks the tie we expect

    sdfg = prog.to_sdfg(simplify=True)
    assert _num_loops(sdfg) == 1
    assert LiftReductions(phase=ReductionPhase.ARG_REDUCTIONS).apply_pass(sdfg, {}) == 1, (
        f"frontend s318 under {op!r} must lift"
    )
    sdfg.validate()
    assert _num_loops(sdfg) == 0
    assert sum(1 for nd, _ in sdfg.all_nodes_recursive() if isinstance(nd, ArgReduce)) == 1

    val = np.zeros(1)
    idx = np.zeros(1, dtype=np.int64)
    sdfg(a=a.copy(), result=val, idx_result=idx, NA=a.size, NI=n_iter, INC=inc)
    assert val[0] == exp_val, f"value: got {val[0]}, expected {exp_val}"
    assert int(idx[0]) == exp_idx, f"index: got {int(idx[0])}, expected {exp_idx} (guard {op!r})"


def test_s318_frontend_strict_guard_keeps_the_first_extreme():
    check_s318_frontend_tie(_s318_strict, ">", 0)


def test_s318_frontend_non_strict_guard_keeps_the_last_extreme():
    check_s318_frontend_tie(_s318_non_strict, ">=", 4)


@dace.program
def _min_from_first(a: dace.float64[N], result: dace.float64[1]):
    x = a[0]
    for i in range(N):
        if a[i] < x:
            x = a[i]
    result[0] = x


# Reproducer: Canon fixes and performance work (canon-wip WIP 1-32) (eabfcf9196)
def test_a_scan_starting_at_the_seed_element_is_lifted():
    """``x = a[0]; for i in range(N)``: the seed is the loop's own first element rather than ``a[start - 1]``,
    which does not exist; canonicalize still lifts the scan to a Reduce over ``a[0:N]`` (azimint_hist's range)."""
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = _min_from_first.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=True)
    assert not [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]
    assert [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Reduce)]
    a = np.random.default_rng(11).random(97)
    result = np.zeros(1)
    sdfg(a=a, result=result, N=a.size)
    assert result[0] == a.min()


# NaN data: a comparison with NaN is false, so the loop keeps a NaN seed and never takes any other NaN.


def _nan_cases(n):
    base = np.round(2 * np.random.default_rng(0xB21 + n).standard_normal(n))
    cases = {"ties": base}
    for name, where in (("nan_first", [0]), ("nan_mid", [n // 2]), ("nan_last", [n - 1]), ("nan_odd", slice(1, n, 2))):
        cases[name] = base.copy()
        cases[name][where] = np.nan
    return cases


def _assert_lifted_without_a_reversed_copy(sdfg, tie):
    from dace.libraries.standard.nodes import ArgReduce

    assert _num_loops(sdfg) == 0, "the sequential loop must be gone"
    (node,) = [nd for nd, _ in sdfg.all_nodes_recursive() if isinstance(nd, ArgReduce)]
    assert node.tie == tie, f"the lift must ask the scan for tie={tie!r}, got {node.tie!r}"
    copies = [name for sd in sdfg.all_sdfgs_recursive() for name, desc in sd.arrays.items() if desc.transient]
    assert not [name for name in copies if "_rev" in name or "_argfi_buf" in name], f"reversed copies: {copies}"


@pytest.mark.parametrize("op", [">", ">=", "<", "<="])
def test_index_lift_follows_the_loop_on_nan_data(op: str) -> None:
    tag = {">": "gt", ">=": "ge", "<": "lt", "<=": "le"}[op]
    sdfg = _build_symbol_argmax_index_ge(f"nan_index_{tag}", op=op)
    assert LiftReductions(phase=ReductionPhase.ARG_REDUCTIONS).apply_pass(sdfg, {}) == 1
    sdfg.validate()
    _assert_lifted_without_a_reversed_copy(sdfg, "last" if op in (">=", "<=") else "first")
    csdfg = sdfg.compile()
    for n in (2, 9, 4097):
        for name, a in _nan_cases(n).items():
            exp_val, exp_idx = _sequential_argextreme(a, op)
            val, idx = np.zeros(1), np.zeros(1, dtype=np.int64)
            csdfg(a=a.copy(), result=val, idx_result=idx, N=n)
            assert idx[0] == exp_idx and np.array_equal(val, [exp_val], equal_nan=True), (
                f"{name} n={n} {op!r}: got ({val[0]}, {idx[0]}), the loop gives ({exp_val}, {exp_idx})"
            )


@pytest.mark.parametrize("op", [">", ">="])
def test_strided_abs_index_lift_follows_the_loop_on_nan_data(op: str) -> None:
    inc, n = 2, 9
    sdfg = _build_strided_abs_argmax_index_sdfg(f"nan_s318_{'ge' if op == '>=' else 'gt'}", op=op)
    assert LiftReductions(phase=ReductionPhase.ARG_REDUCTIONS).apply_pass(sdfg, {}) == 1
    sdfg.validate()
    _assert_lifted_without_a_reversed_copy(sdfg, "last" if op == ">=" else "first")
    csdfg = sdfg.compile()
    for name, strided in _nan_cases(n).items():
        a = np.zeros(inc * n)
        a[::inc] = strided
        exp_val, exp_idx = _sequential_argextreme(np.abs(strided), op)
        val, idx = np.zeros(1), np.zeros(1, dtype=np.int64)
        csdfg(a=a, result=val, idx_result=idx, N=n, inc=inc, AL=a.size)
        assert idx[0] == exp_idx and np.array_equal(val, [exp_val], equal_nan=True), (
            f"{name} {op!r}: got ({val[0]}, {idx[0]}), the loop gives ({exp_val}, {exp_idx})"
        )


MN = dace.symbol("MN")


@dace.program
def _nest_ge(aa: dace.float64[MN, MN], out: dace.float64[3]):
    maxv = aa[0, 0]
    xindex = 0
    yindex = 0
    for i in range(MN):
        for j in range(MN):
            if aa[i, j] >= maxv:
                maxv = aa[i, j]
                xindex = i
                yindex = j
    out[0] = maxv
    out[1] = float(xindex)
    out[2] = float(yindex)


def test_2d_non_strict_nest_lift_follows_the_loop_on_nan_data():
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = _nest_ge.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, peel_limit=4)
    _assert_lifted_without_a_reversed_copy(sdfg, "last")
    csdfg = sdfg.compile()
    m = 7
    for name, flat in _nan_cases(m * m).items():
        exp_val, exp_idx = _sequential_argextreme(flat, ">=")
        out = np.zeros(3)
        csdfg(aa=flat.reshape(m, m).copy(), out=out, MN=m)
        got = (int(out[1]), int(out[2]))
        assert got == divmod(exp_idx, m) and np.array_equal(out[:1], [exp_val], equal_nan=True), (
            f"{name}: got {out}, the loop gives ({exp_val}, {divmod(exp_idx, m)})"
        )


# A masked argmin into array elements (CloudSC's species sort): ``if mask[k, n] and a[k, n] < best[k]: idx[k] = n;
# best[k] = a[k, n]``, the column loop over ``k`` inside or outside the loop over ``n``.

K = dace.symbol("K")


@dace.program
def species_sort(ratio: dace.float64[K, 5], order: dace.int64[K, 5], mask: dace.bool_[K, 5], zmin: dace.float64[K]):
    for m in range(5):
        for k in range(K):
            zmin[k] = 1e32
        for n in range(5):
            for k in range(K):
                if mask[k, n] and ratio[k, n] < zmin[k]:
                    order[k, m] = n
                    zmin[k] = ratio[k, n]
        for k in range(K):
            mask[k, order[k, m]] = False


def sequential_species_sort(ratio):
    order, mask, zmin = (
        np.full(ratio.shape, -999, dtype=np.int64),
        np.ones(ratio.shape, dtype=bool),
        np.zeros(len(ratio)),
    )
    for m in range(5):
        zmin[:] = 1e32
        for n in range(5):
            for k in range(len(ratio)):
                if mask[k, n] and ratio[k, n] < zmin[k]:
                    order[k, m] = n
                    zmin[k] = ratio[k, n]
        for k in range(len(ratio)):
            mask[k, order[k, m]] = False
    return order, mask, zmin


def test_species_sort_canonicalizes_its_masked_argmin_and_keeps_the_first_tie():
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = species_sort.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    guards = [b for sd in sdfg.all_sdfgs_recursive() for b in sd.all_control_flow_blocks()]
    assert not [b for b in guards if isinstance(b, ConditionalBlock)], "the guarded argmin loop must be lifted"
    ratio = np.round(2 * np.random.default_rng(7).random((33, 5)))  # three values over five species: ties
    order, mask, zmin = np.zeros((33, 5), dtype=np.int64), np.ones((33, 5), dtype=bool), np.zeros(33)
    sdfg(ratio=ratio, order=order, mask=mask, zmin=zmin, K=33)
    want_order, want_mask, want_zmin = sequential_species_sort(ratio)
    assert np.array_equal(order, want_order)
    assert np.array_equal(mask, want_mask)
    assert np.array_equal(zmin, want_zmin)


@dace.program
def species_sort_from_one(
    ratio: dace.float64[K, 6], order: dace.int64[K, 5], mask: dace.bool_[K, 6], zmin: dace.float64[K]
):
    """CloudSC's species sort as Fortran counts: species ``JN = 1..5``, column 0 unused."""
    for m in range(5):
        for k in range(K):
            zmin[k] = 1e32
        for n in range(1, 6):
            for k in range(K):
                if mask[k, n] and ratio[k, n] < zmin[k]:
                    order[k, m] = n
                    zmin[k] = ratio[k, n]
        for k in range(K):
            mask[k, order[k, m]] = False


# Reproducer: the masked argmin took only idx = n, so after NormalizeLoopAndMapOrigin (order = n + 1) CloudSC's species
# sort stayed a loop and its kinds test counted a fifth unknown loop (dace-fortran CI, cloudsc_fortran_kinds, 5b74516f70)
def test_a_species_sort_from_one_lifts_its_masked_argmin():
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = species_sort_from_one.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    guards = [b for sd in sdfg.all_sdfgs_recursive() for b in sd.all_control_flow_blocks()]
    assert not [b for b in guards if isinstance(b, ConditionalBlock)], "the guarded argmin loop must be lifted"
    ratio = np.round(2 * np.random.default_rng(7).random((33, 6)))
    order, mask, zmin = np.zeros((33, 5), dtype=np.int64), np.ones((33, 6), dtype=bool), np.zeros(33)
    sdfg(ratio=ratio, order=order, mask=mask, zmin=zmin, K=33)
    want_order, want_mask, want_zmin = sequential_species_sort(ratio[:, 1:])
    assert np.array_equal(order, want_order + 1)
    assert np.array_equal(mask[:, 1:], want_mask)
    assert np.array_equal(zmin, want_zmin)


@dace.program
def masked_argmin_columns_inside(
    a: dace.float64[K, 6], mask: dace.bool_[K, 6], best: dace.float64[K], idx: dace.int32[K, 2]
):
    for n in range(6):
        for k in range(K):
            if mask[k, n] and a[k, n] < best[k]:
                idx[k, 1] = n
                best[k] = a[k, n]


@dace.program
def masked_argmin_columns_outside(
    a: dace.float64[K, 6], mask: dace.bool_[K, 6], best: dace.float64[K], idx: dace.int32[K, 2]
):
    for k in range(K):
        for n in range(6):
            if mask[k, n] and a[k, n] < best[k]:
                idx[k, 1] = n
                best[k] = a[k, n]


@dace.program
def masked_argmin_non_strict(
    a: dace.float64[K, 6], mask: dace.bool_[K, 6], best: dace.float64[K], idx: dace.int32[K, 2]
):
    for n in range(6):
        for k in range(K):
            if mask[k, n] and a[k, n] <= best[k]:
                idx[k, 1] = n
                best[k] = a[k, n]


@dace.program
def masked_argmin_mask_reads_the_carrier(
    a: dace.float64[K, 6], mask: dace.bool_[K, 6], best: dace.float64[K], idx: dace.int32[K, 2]
):
    for n in range(6):
        for k in range(K):
            if best[k] > 0.5 and a[k, n] < best[k]:
                idx[k, 1] = n
                best[k] = a[k, n]


def masked_argmin_case():
    """Ties, NaN, fully masked rows and rows no element of which beats the seed."""
    rng = np.random.default_rng(29)
    a = np.round(2 * rng.random((24, 6)))
    a[1, 2] = a[2, 0] = np.nan
    a[3] = 7.0  # above every seed
    mask = rng.random((24, 6)) < 0.7
    mask[4] = False
    best = np.full(24, 3.0)
    best[5] = np.nan
    return a, mask, best, np.full((24, 2), -1, dtype=np.int32)


def sequential_masked_argmin(a, mask, best, idx, non_strict, gate):
    best, idx = best.copy(), idx.copy()
    for k in range(len(a)):
        for n in range(a.shape[1]):
            passes = (a[k, n] <= best[k]) if non_strict else (a[k, n] < best[k])
            if (best[k] > 0.5 if gate else mask[k, n]) and passes:
                idx[k, 1] = n
                best[k] = a[k, n]
    return best, idx


@pytest.mark.parametrize(
    "program,non_strict,gated,lifts",
    [
        (masked_argmin_columns_inside, False, False, True),
        (masked_argmin_columns_outside, False, False, True),
        (masked_argmin_non_strict, True, False, True),
        # The carrier read in the mask changes with every update: no filter of the data, so no argmin.
        (masked_argmin_mask_reads_the_carrier, False, True, False),
    ],
)
def test_masked_argmin_into_array_elements_matches_the_loop(
    program: DaceProgram, non_strict: bool, gated: bool, lifts: bool
) -> None:
    sdfg = program.to_sdfg(simplify=True)
    assert LiftReductions(phase=ReductionPhase.ARG_REDUCTIONS).apply_pass(sdfg, {}) == (1 if lifts else None)
    sdfg.validate()
    assert _num_loops(sdfg) == (1 if lifts else 2), "a lift leaves the column loop only"
    a, mask, best, idx = masked_argmin_case()
    want_best, want_idx = sequential_masked_argmin(a, mask, best, idx, non_strict, gated)
    sdfg(a=a, mask=mask, best=best, idx=idx, K=len(a))
    np.testing.assert_array_equal(best, want_best)
    np.testing.assert_array_equal(idx, want_idx)


if __name__ == "__main__":
    for _op, _idx in ((">", 0), (">=", 2), ("<", 1), ("<=", 3)):
        test_index_tie_breaking_matches_sequential(_op, _idx)
        test_index_lift_bit_exact_on_random_and_all_equal(_op)
        test_index_lift_follows_the_loop_on_nan_data(_op)
    for _op, _idx in ((">", 0), (">=", 4), ("<", 1), ("<=", 5)):
        test_strided_abs_index_tie_breaking_s318(_op, _idx)
    test_strided_abs_index_lift_follows_the_loop_on_nan_data(">")
    test_strided_abs_index_lift_follows_the_loop_on_nan_data(">=")
    test_2d_index_tie_breaking_matches_sequential(">", True)
    test_2d_index_tie_breaking_matches_sequential(">=", False)
    for _op, _idx in ((">", 0), (">=", 2), ("<", 1), ("<=", 3)):
        test_default_tie_break_is_infer_and_reproduces_the_guard(_op, _idx)
    for _op, _knob, _ref_op in (
        (">=", "first", ">"),
        (">", "last", ">="),
        ("<=", "first", "<"),
        ("<", "last", "<="),
    ):
        test_tie_break_knob_overrides_the_inferred_rule(_op, _knob, _ref_op)
    for _knob in ("first", "last"):
        test_tie_break_knob_is_a_noop_for_the_value_only_shape(_knob)
    test_break_loop_is_not_lifted_to_a_whole_range_reduce()
    for _knob in ("infer", "first", "last"):
        test_break_loop_is_refused_under_every_tie_break(_knob)
        for _op in (">", ">="):
            test_break_with_index_loop_is_refused_under_every_tie_break(_op, _knob)
    test_s318_frontend_strict_guard_keeps_the_first_extreme()
    test_s318_frontend_non_strict_guard_keeps_the_last_extreme()
    test_2d_non_strict_nest_lift_follows_the_loop_on_nan_data()
    test_a_scan_starting_at_the_seed_element_is_lifted()
    test_species_sort_canonicalizes_its_masked_argmin_and_keeps_the_first_tie()
    test_a_species_sort_from_one_lifts_its_masked_argmin()
    test_masked_argmin_into_array_elements_matches_the_loop(masked_argmin_columns_inside, False, False, True)
    test_masked_argmin_into_array_elements_matches_the_loop(masked_argmin_columns_outside, False, False, True)
    test_masked_argmin_into_array_elements_matches_the_loop(masked_argmin_non_strict, True, False, True)
    test_masked_argmin_into_array_elements_matches_the_loop(masked_argmin_mask_reads_the_carrier, False, True, False)
    print("ok")
