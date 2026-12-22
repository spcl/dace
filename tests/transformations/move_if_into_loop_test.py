# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for MoveIfIntoLoop: push a loop-invariant guarding conditional into
the loop body (`if c: for i: body` -> `for i: if c: body`). Conservative:
single branch, no else, branch region is exactly one LoopRegion, and the
condition is loop-invariant. Kernels use the dace Python frontend; every
test checks numerical equivalence against a deep-copied pre-pass run for
both the taken and not-taken condition.
"""

import copy
from unittest import mock

import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.analysis.loop_analysis import upward_exposed_reads
from dace.transformation.passes.move_if_into_loop import MoveIfIntoLoop
from tests.sdfg.cfg_list_in_place_test import assert_tree_consistent


def assert_cfg_list_matches_reset(sdfg: dace.SDFG) -> None:
    """The kept CFG list and ids equal a fresh copy's after ``reset_cfg_list``, and every parent pointer holds."""
    fresh = copy.deepcopy(sdfg)
    fresh.reset_cfg_list()
    kept = [(type(r).__name__, r.label, r.cfg_id) for r in sdfg.cfg_list]
    assert kept == [(type(r).__name__, r.label, r.cfg_id) for r in fresh.cfg_list]
    assert_tree_consistent(sdfg)


N = dace.symbol("N")
M = dace.symbol("M")


@dace.program
def guarded_loop(a: dace.float64[N], b: dace.float64[N], c: dace.int32[1]):
    if c[0] > 0:
        for i in range(N):
            b[i] = a[i] + 1.0


@dace.program
def loop_var_in_cond(a: dace.float64[N], b: dace.float64[N]):
    # Condition depends on the loop variable -> NOT loop-invariant: refuse.
    for i in range(N):
        if i < 5:
            b[i] = a[i] + 1.0


@dace.program
def nested_guards(a: dace.float64[N], b: dace.float64[N], c: dace.int32[1], d: dace.float64[1]):
    if c[0] > 0:
        if d[0] * d[0] + 1.0 < 100.0:
            for i in range(N):
                b[i] = a[i] * 3.0 - 2.0


def _loops(sdfg):
    return [c for c in sdfg.all_control_flow_regions(recursive=True) if isinstance(c, LoopRegion)]


def _conds(sdfg):
    return [c for c in sdfg.all_control_flow_regions(recursive=True) if isinstance(c, ConditionalBlock)]


def test_move_if_into_loop_basic():
    """`if c: for i: b=a+1` -> `for i: if c: b=a+1`; valid + numerically
    identical for c taken and not-taken."""
    n = 12
    a = np.random.rand(n)
    base = guarded_loop.to_sdfg(simplify=True)
    for cval in (1, 0):
        ref = np.full(n, 7.0)
        copy.deepcopy(base)(a=a.copy(), b=ref, c=np.array([cval], np.int32), N=n)

        sdfg = guarded_loop.to_sdfg(simplify=True)
        assert MoveIfIntoLoop().apply_pass(sdfg, {}) is not None
        sdfg.validate()
        assert_cfg_list_matches_reset(sdfg)
        # The loop is now hoisted to top level with the conditional inside it.
        loops = _loops(sdfg)
        assert len(loops) == 1
        assert any(isinstance(n_, ConditionalBlock) for n_ in loops[0].all_control_flow_regions(recursive=True))

        out = np.full(n, 7.0)
        sdfg(a=a.copy(), b=out, c=np.array([cval], np.int32), N=n)
        assert np.allclose(out, ref), f"mismatch for c={cval}: {out} vs {ref}"
        if cval > 0:
            assert np.allclose(out, a + 1.0)
        else:
            assert np.allclose(out, 7.0)


def test_move_if_into_loop_refuses_loop_variant_condition():
    """A condition depending on the loop variable is not loop-invariant:
    the pass must not move it (no-op), staying valid + correct."""
    n = 10
    a = np.random.rand(n)
    sdfg = loop_var_in_cond.to_sdfg(simplify=True)
    assert MoveIfIntoLoop().apply_pass(sdfg, {}) is None
    sdfg.validate()
    b = np.zeros(n)
    sdfg(a=a.copy(), b=b, N=n)
    exp = np.zeros(n)
    exp[:5] = a[:5] + 1.0
    assert np.allclose(b, exp)


def test_move_if_into_loop_nested_guards_cascade():
    """`if c: if d-expr: for i: body` -> `for i: if c: if d-expr: body`:
    the fixpoint pushes both guards in (innermost first, then outer),
    valid + numerically identical for every condition combination."""
    n = 9
    a = np.random.rand(n)
    base = nested_guards.to_sdfg(simplify=True)
    for cval, dval in ((1, 2.0), (0, 2.0), (1, 50.0), (0, 50.0)):
        ref = np.full(n, 4.0)
        copy.deepcopy(base)(a=a.copy(), b=ref, c=np.array([cval], np.int32), d=np.array([dval], np.float64), N=n)

        sdfg = nested_guards.to_sdfg(simplify=True)
        assert MoveIfIntoLoop().apply_pass(sdfg, {}) is not None
        sdfg.validate()
        loops = _loops(sdfg)
        assert len(loops) == 1
        # Both conditionals ended up inside the (now top-level) loop.
        inner_conds = [r for r in loops[0].all_control_flow_regions(recursive=True) if isinstance(r, ConditionalBlock)]
        assert len(inner_conds) >= 2
        assert not any(isinstance(r, ConditionalBlock) for r in sdfg.nodes() if isinstance(r, ConditionalBlock))

        out = np.full(n, 4.0)
        sdfg(a=a.copy(), b=out, c=np.array([cval], np.int32), d=np.array([dval], np.float64), N=n)
        assert np.allclose(out, ref), f"mismatch c={cval} d={dval}"
        if cval > 0 and dval * dval + 1.0 < 100.0:
            assert np.allclose(out, a * 3.0 - 2.0)
        else:
            assert np.allclose(out, 4.0)


_MIL_N = dace.symbol("_MIL_N")


@dace.program
def _guard_over_bound_dependent_loop(
    a: dace.float64[_MIL_N], b: dace.float64[_MIL_N], c: dace.float64[_MIL_N], kk: dace.int32
):
    if kk > 0:
        for i in range(_MIL_N - kk):
            a[i] = a[i + kk] + b[i] * c[i]


@pytest.mark.parametrize("kk", [3, 0])
# Reproducer: fix(canonicalize): correctness fixes in LICM, move-if, symbol-prop, split-tasklets (aaed2278a9)
def test_refuses_when_prep_produces_loop_bound(kk):
    """Reproducer (TSVC s162): the guarded loop's trip count ``_MIL_N - kk`` is a
    prep value the loop condition consumes. ``_move`` sinks the prep into the body,
    so pushing the guard in would leave the first condition check reading an
    uninitialized bound. MoveIfIntoLoop must refuse this shape; either way the
    transformed SDFG must match the un-transformed reference (taken and not-taken)."""
    n = 64
    rng = np.random.default_rng(0)
    base = {name: rng.random(n) for name in "abc"}

    ref = _guard_over_bound_dependent_loop.to_sdfg(simplify=True)
    cand = copy.deepcopy(ref)
    MoveIfIntoLoop().apply_pass(cand, {})
    cand.validate()

    ra = {name: arr.copy() for name, arr in base.items()}
    ref(**ra, kk=kk, _MIL_N=n)
    ca = {name: arr.copy() for name, arr in base.items()}
    cand(**ca, kk=kk, _MIL_N=n)
    for name in "abc":
        assert np.allclose(ra[name], ca[name]), f"{name} (kk={kk}): MoveIfIntoLoop changed the result"


@dace.program
def carried_prep(a: dace.float64[N], b: dace.float64[N], c: dace.int32[1], acc: dace.float64[1]):
    # The guarded prep updates ``acc`` FROM ITS OWN previous value, so running it once and running
    # it N times differ. Sinking it into the loop body runs it once per iteration.
    if c[0] > 0:
        acc[0] = acc[0] * 2.0
        for i in range(N):
            b[i] = a[i] + acc[0]


def guard_scalars_then_loops() -> tuple[dace.SDFG, ConditionalBlock]:
    """``if c > 0: { for k in 0, 1: { big_k = d[0] > k; for i: if big_k: out_k[i] = a[i] + 1.0 } }``, each guard scalar
    written by a bare state ahead of the loop that reads it."""
    sdfg = dace.SDFG("guard_scalars_then_loops")
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_symbol("c", dace.int32)
    for name in ("a", "out_0", "out_1"):
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_array("d", [1], dace.float64)
    guard = ConditionalBlock("guard")
    sdfg.add_node(guard, is_start_block=True)
    region = ControlFlowRegion("guarded", sdfg=sdfg)
    guard.add_branch(CodeBlock("c > 0"), region)
    previous = None
    for k in range(2):
        sdfg.add_scalar(f"big_{k}", dace.bool_, transient=True)
        pre = region.add_state(f"pre_{k}", is_start_block=previous is None)
        compare = pre.add_tasklet("compare", {"x"}, {"y"}, f"y = x > {k}.0")
        pre.add_edge(pre.add_read("d"), None, compare, "x", dace.Memlet("d[0]"))
        pre.add_edge(compare, "y", pre.add_write(f"big_{k}"), None, dace.Memlet(f"big_{k}[0]"))
        loop = LoopRegion(f"sweep_{k}", "i < N", "i", "i = 0", "i = i + 1")
        region.add_node(loop)
        region.add_edge(pre, loop, dace.InterstateEdge())
        if previous is not None:
            region.add_edge(previous, pre, dace.InterstateEdge())
        previous = loop
        selected = ConditionalBlock(f"selected_{k}")
        loop.add_node(selected, is_start_block=True)
        branch = ControlFlowRegion(f"selected_body_{k}", sdfg=sdfg)
        selected.add_branch(CodeBlock(f"big_{k}"), branch)
        store = branch.add_state(f"store_{k}", is_start_block=True)
        add = store.add_tasklet("add", {"x"}, {"y"}, "y = x + 1.0")
        store.add_edge(store.add_read("a"), None, add, "x", dace.Memlet("a[i]"))
        store.add_edge(add, "y", store.add_write(f"out_{k}"), None, dace.Memlet(f"out_{k}[i]"))
    return sdfg, guard


# Reproducer: CloudSC's guard scalar ``if_cond_349`` was written under one copy of the guard and read under another, so
# no write dominated the read and the block loop around them stayed sequential
def test_a_scalar_a_bare_state_writes_and_a_later_loop_reads_stays_under_one_guard():
    sdfg, guard = guard_scalars_then_loops()
    sdfg.validate()
    assert MoveIfIntoLoop().apply_pass(sdfg, {}) is None
    assert guard in sdfg.nodes()
    sdfg.validate()
    for cval, dval in ((1, 2.0), (1, 0.5), (0, 2.0)):
        a, d = np.random.rand(8), np.array([dval])
        out_0, out_1 = np.full(8, 3.0), np.full(8, 3.0)
        want_0 = a + 1.0 if cval > 0 and dval > 0.0 else np.full(8, 3.0)
        want_1 = a + 1.0 if cval > 0 and dval > 1.0 else np.full(8, 3.0)
        sdfg(a=a, out_0=out_0, out_1=out_1, d=d, c=cval, N=8)
        assert np.allclose(out_0, want_0) and np.allclose(out_1, want_1), (cval, dval)


# Reproducer: Fix ordering-edge, WCR and View handling across the simplify and canonicalize passes (4d46aa8edf)
def test_refuses_a_prep_that_carries_its_own_value():
    """``_move`` re-runs the prep every iteration, so the chain must be idempotent.

    The existing guard compared the prep's reads against the LOOP's writes only. A prep that reads
    what the PREP updates passes that check and is then applied once per iteration: ``acc`` is
    doubled N times instead of once, and every ``b[i]`` reads a different multiplier.
    """
    n = 7
    rng = np.random.default_rng(0)
    a = rng.random(n)

    sdfg = carried_prep.to_sdfg(simplify=True)
    assert MoveIfIntoLoop().apply_pass(sdfg, {}) is None, "a prep carrying its own value must not sink"
    sdfg.validate()

    for cval in (1, 0):
        acc = np.array([3.0], np.float64)
        out = np.zeros(n)
        sdfg(a=a.copy(), b=out, c=np.array([cval], np.int32), acc=acc, N=n)
        if cval > 0:
            assert np.allclose(acc, 6.0), f"the prep must run exactly once, acc={acc[0]}"
            assert np.allclose(out, a + 6.0), f"got {out[:3]}"
        else:
            assert np.allclose(acc, 3.0), "the guard was false: the prep must not run"


# Reproducer: Fix ordering-edge, WCR and View handling across the simplify and canonicalize passes (4d46aa8edf)
def test_staged_prep_still_sinks():
    """Guard against over-reach: a prep that reads what an EARLIER prep state wrote recomputes the
    same value from the same loop-invariant inputs, so it stays idempotent and must still move.
    ``nested_guards`` is exactly that shape -- its condition is materialised in stages."""
    sdfg = nested_guards.to_sdfg(simplify=True)
    assert MoveIfIntoLoop().apply_pass(sdfg, {}) is not None, "a staged, idempotent prep must still sink"
    sdfg.validate()


@dace.program
def many_guarded_loops(a: dace.float64[N], b: dace.float64[N], c: dace.int32[1]):
    if c[0] > 0:
        for i in range(N):
            b[i] = a[i] + 1.0
    if c[0] > 1:
        for i in range(N):
            a[i] = b[i] * 2.0
    if c[0] > 2:
        for i in range(N):
            b[i] = a[i] - 3.0


def test_the_cfg_list_is_never_rebuilt_by_the_pass(monkeypatch):
    """Every block a move adds used to rebuild the CFG list of the whole tree -- 11808 rebuilds, 83% of
    the pass on warpx_field_gather. The graph operations keep it exact in place."""
    sdfg = many_guarded_loops.to_sdfg(simplify=True)
    lists = [sdfg.cfg_list]
    original = dace.sdfg.state.AbstractControlFlowRegion.reset_cfg_list

    def recorded(self):
        result = original(self)
        if sdfg.cfg_list is not lists[-1]:
            lists.append(sdfg.cfg_list)
        return result

    monkeypatch.setattr(dace.sdfg.state.AbstractControlFlowRegion, "reset_cfg_list", recorded)
    assert MoveIfIntoLoop().apply_pass(sdfg, {}) == 3
    assert len(lists) == 1, len(lists)
    assert sdfg.cfg_list == list(sdfg.all_control_flow_regions(recursive=True))
    sdfg.validate()


@dace.program
def guarded_imperfect_nest(a: dace.float64[N], b: dace.float64[N], c: dace.int32[1], d: dace.float64[1]):
    if c[0] > 0:
        for i in range(N):
            b[i] = a[i] + 1.0
        d[0] = 3.0


def test_imperfect_nest_keeps_the_cfg_list_of_a_fresh_reset():
    """Each sibling of an imperfect nest gets its own guard; the tree stays exact and the values hold."""
    n = 8
    a = np.random.rand(n)
    base = guarded_imperfect_nest.to_sdfg(simplify=True)
    for cval in (1, 0):
        ref_b, ref_d = np.full(n, 7.0), np.zeros(1)
        copy.deepcopy(base)(a=a.copy(), b=ref_b, c=np.array([cval], np.int32), d=ref_d, N=n)

        sdfg = guarded_imperfect_nest.to_sdfg(simplify=True)
        assert MoveIfIntoLoop().apply_pass(sdfg, {}) is not None
        sdfg.validate()
        assert_cfg_list_matches_reset(sdfg)
        assert not any(isinstance(b, ConditionalBlock) for b in sdfg.nodes())

        out_b, out_d = np.full(n, 7.0), np.zeros(1)
        sdfg(a=a.copy(), b=out_b, c=np.array([cval], np.int32), d=out_d, N=n)
        assert np.allclose(out_b, ref_b) and np.allclose(out_d, ref_d), cval


def test_push_moves_only_the_guard_it_is_given():
    """Of two stacked guards, pushing the inner one leaves the outer one guarding the loop it now wraps."""
    n = 9
    a = np.random.rand(n)
    base = nested_guards.to_sdfg(simplify=True)
    sdfg = nested_guards.to_sdfg(simplify=True)
    (outer,) = [c for c in sdfg.nodes() if isinstance(c, ConditionalBlock)]
    (inner,) = [c for c in _conds(sdfg) if c is not outer]

    assert MoveIfIntoLoop.push(inner)

    sdfg.validate()
    (loop,) = _loops(sdfg)
    assert loop.parent_graph is outer.branches[0][1]
    for cval, dval in ((1, 2.0), (1, 50.0), (0, 2.0)):
        ref, out = np.full(n, 4.0), np.full(n, 4.0)
        scalars = dict(c=np.array([cval], np.int32), d=np.array([dval], np.float64), N=n)
        copy.deepcopy(base)(a=a.copy(), b=ref, **scalars)
        sdfg(a=a.copy(), b=out, **scalars)
        assert np.allclose(out, ref), (cval, dval)


def test_push_refuses_a_guard_that_reads_the_loop_variable():
    sdfg = loop_var_in_cond.to_sdfg(simplify=True)
    (cond,) = _conds(sdfg)
    before = sdfg.to_json()

    assert not MoveIfIntoLoop.push(cond)
    assert sdfg.to_json() == before


def guarded_prep_sdfg(name: str) -> tuple[dace.SDFG, ConditionalBlock, ControlFlowRegion, LoopRegion]:
    """``if c > 0: for i in 0..4: <body>`` over ``x[4]`` and ``A[1]``, the loop still empty."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("x", [4], dace.float64)
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_symbol("c", dace.int32)
    guard = ConditionalBlock("guard")
    region = ControlFlowRegion("taken")
    guard.add_branch(CodeBlock("c > 0"), region)
    sdfg.add_node(guard, is_start_block=True)
    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    region.add_node(loop, is_start_block=True)
    return sdfg, guard, region, loop


def test_a_prep_reading_the_slot_the_loop_updates_stays_ahead_of_the_loop():
    """``g = A[0]`` once before the loop, not once per iteration of a loop that bumps ``A[0]``."""
    sdfg, guard, region, loop = guarded_prep_sdfg("prep_reads_updated_slot")
    sdfg.add_symbol("g", dace.float64)
    prep = region.add_state("prep", is_start_block=True)
    region.add_edge(prep, loop, dace.InterstateEdge(assignments={"g": "A[0]"}))
    body = loop.add_state("body", is_start_block=True)
    store = body.add_tasklet("store", {}, {"o": None}, "o = g")
    body.add_edge(store, "o", body.add_write("x"), None, dace.Memlet("x[i]"))
    bump = body.add_tasklet("bump", {"q": None}, {"o": None}, "o = q + 1")
    body.add_edge(body.add_read("A"), None, bump, "q", dace.Memlet("A[0]"))
    body.add_edge(bump, "o", body.add_write("A"), None, dace.Memlet("A[0]"))
    sdfg.validate()

    assert MoveIfIntoLoop().apply_pass(sdfg, {}) is None
    assert guard in sdfg.nodes()


def test_a_counter_read_past_a_false_guard_keeps_the_guard_around_the_loop():
    """``i`` keeps its value under a false guard; a loop outside the guard would leave its exit value there."""
    sdfg, guard, region, loop = guarded_prep_sdfg("counter_read_past_guard")
    sdfg.add_array("y", [1], dace.float64)
    body = loop.add_state("body", is_start_block=True)
    store = body.add_tasklet("store", {}, {"o": None}, "o = 1")
    body.add_edge(store, "o", body.add_write("x"), None, dace.Memlet("x[i]"))
    sdfg.add_state_before(guard, "start", is_start_block=True, assignments={"i": "5"})
    after = sdfg.add_state_after(guard, "after")
    use = after.add_tasklet("use", {}, {"o": None}, "o = i")
    after.add_edge(use, "o", after.add_write("y"), None, dace.Memlet("y[0]"))
    sdfg.validate()

    assert MoveIfIntoLoop().apply_pass(sdfg, {}) is None
    assert guard in sdfg.nodes()


def test_a_read_an_ordering_edge_puts_after_its_writer_is_not_upward_exposed():
    """Canonicalization reads a scalar through a second access node ordered after its writer by an empty memlet.
    Counting that read as exposed made MapLoopInterchange call the scalar loop-carried (spcl/NestForge#29)."""
    sdfg = dace.SDFG("ordered_scalar_read")
    sdfg.add_array("x", [1], dace.float64)
    sdfg.add_array("y", [1], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    sdfg.add_scalar("u", dace.float64, transient=True)
    state = sdfg.add_state()
    write = state.add_tasklet("write", {"a": None}, {"b": None}, "b = a")
    state.add_edge(state.add_read("x"), None, write, "a", dace.Memlet("x[0]"))
    written = state.add_access("t")
    state.add_edge(write, "b", written, None, dace.Memlet("t[0]"))
    read_again = state.add_access("t")
    state.add_nedge(written, read_again, dace.Memlet())
    use = state.add_tasklet("use", {"a": None, "c": None}, {"b": None}, "b = a + c")
    state.add_edge(read_again, None, use, "a", dace.Memlet("t[0]"))
    state.add_edge(state.add_read("u"), None, use, "c", dace.Memlet("u[0]"))
    state.add_edge(use, "b", state.add_write("y"), None, dace.Memlet("y[0]"))

    exposed = upward_exposed_reads(state)

    assert exposed == {"x", "u"}, exposed


@dace.program
def s3_snapshot_prep(items: dace.int64[N], goal: dace.int64[1], ways: dace.int64[M], prev: dace.int64[M]):
    """0/1-knapsack count: the guarded branch snapshots ``ways`` into ``prev`` and then updates
    ``ways`` from that snapshot. The snapshot is prep for the inner loop, but the inner loop
    clobbers its source, so re-running it per iteration is not the same program."""
    g = goal[0]
    for d in range(N):
        v = items[d]
        if v <= g:
            prev[:] = ways
            for s in range(M - v):
                ways[s + v] = ways[s + v] + prev[s]


def _s3_oracle(items, goal, ways0, m):
    ways = ways0.copy()
    for v in items:
        if v <= goal:
            prev = ways.copy()
            for s in range(m - v):
                ways[s + v] += prev[s]
    return ways


# Reproducer: Fix ordering-edge, WCR and View handling across the simplify and canonicalize passes (4d46aa8edf)
def test_prep_that_reads_loop_written_data_is_not_sunk():
    """The prep state must stay OUTSIDE the loop.

    ``_move`` re-runs prep on every iteration. ``prev[:] = ways`` is only a snapshot if it runs
    once; re-snapshotting mid-update lets one item be counted twice within its own pass, which
    counts multisets instead of subsets.
    """
    m = 12
    items = np.array([2, 3, 5, 7], np.int64)
    ways0 = np.zeros(m, np.int64)
    ways0[0] = 1

    sdfg = s3_snapshot_prep.to_sdfg(simplify=True)
    before = len(_conds(sdfg))
    assert before >= 1, "the guard must survive parsing for this test to mean anything"
    assert MoveIfIntoLoop().apply_pass(sdfg, {}) is None, (
        "MoveIfIntoLoop must decline: the prep state reads data the loop writes"
    )
    sdfg.validate()

    ways = ways0.copy()
    sdfg(items=items.copy(), goal=np.array([m - 1], np.int64), ways=ways, prev=np.zeros(m, np.int64), N=len(items), M=m)
    assert np.array_equal(ways, _s3_oracle(items, m - 1, ways0, m)), "0/1 counts must survive the pass"


@dace.program
def three_guards(a: dace.float64[N], b: dace.float64[N], c: dace.int32[3]):
    if c[0] > 0:
        for i in range(N):
            b[i] = a[i] + 1.0
    if c[1] > 0:
        for j in range(N):
            b[j] = b[j] * 2.0
    if c[2] > 0:
        for k in range(N):
            b[k] = b[k] - a[k]


def three_guards_inside_and_after() -> dace.SDFG:
    """Three guarded loops in a nested SDFG, and three more after the state that nests it."""
    sdfg = three_guards.to_sdfg(simplify=True)
    inner = three_guards.to_sdfg(simplify=True)
    inner.name = "three_guards_inside"
    state = sdfg.add_state_before(sdfg.start_block, "nesting", is_start_block=True)
    node = state.add_nested_sdfg(inner, {"a": None, "b": None, "c": None}, {"b": None}, symbol_mapping={"N": "N"})
    for name in ("a", "b", "c"):
        state.add_edge(state.add_read(name), None, node, name, sdfg.make_array_memlet(name))
    state.add_edge(node, "b", state.add_write("b"), None, sdfg.make_array_memlet("b"))
    return sdfg


def test_the_symbols_of_a_block_are_collected_once_over_all_moves() -> None:
    """Whether a counter is used outside its loop is asked per guard: each move asked every state of the SDFG again."""
    sdfg = three_guards.to_sdfg(simplify=True)
    states = len(list(sdfg.states()))
    with mock.patch.object(SDFGState, "used_symbols", autospec=True, side_effect=SDFGState.used_symbols) as used:
        assert MoveIfIntoLoop().apply_pass(sdfg, {}) == 3
    walked = [call for call in used.call_args_list if call.kwargs == {"all_symbols": True, "with_contents": True}]
    assert len(walked) <= states


def test_the_kept_symbols_are_those_a_new_walk_finds() -> None:
    """Also of a state nesting an SDFG whose guards moved."""
    sdfg = three_guards_inside_and_after()
    sdfg.validate()
    index = loop_analysis.symbol_use_sites
    asked = []

    def compare(asked_sdfg: dace.SDFG, block_symbols: dict | None = None) -> tuple[dict[str, set[int]], set[str]]:
        kept = index(asked_sdfg, block_symbols)
        assert kept == index(asked_sdfg)
        asked.append(asked_sdfg)
        return kept

    with mock.patch.object(loop_analysis, "symbol_use_sites", autospec=True, side_effect=compare):
        assert MoveIfIntoLoop().apply_pass(sdfg, {}) == 6
    assert len(set(asked)) == 2
    sdfg.validate()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
    test_move_if_into_loop_basic()
    test_move_if_into_loop_refuses_loop_variant_condition()
    test_move_if_into_loop_nested_guards_cascade()
    test_refuses_a_prep_that_carries_its_own_value()
    test_staged_prep_still_sinks()
    test_imperfect_nest_keeps_the_cfg_list_of_a_fresh_reset()
    test_push_moves_only_the_guard_it_is_given()
    test_push_refuses_a_guard_that_reads_the_loop_variable()
    test_a_prep_reading_the_slot_the_loop_updates_stays_ahead_of_the_loop()
    test_a_counter_read_past_a_false_guard_keeps_the_guard_around_the_loop()
    test_a_read_an_ordering_edge_puts_after_its_writer_is_not_upward_exposed()
    test_prep_that_reads_loop_written_data_is_not_sunk()
    test_the_symbols_of_a_block_are_collected_once_over_all_moves()
    test_the_kept_symbols_are_those_a_new_walk_finds()
