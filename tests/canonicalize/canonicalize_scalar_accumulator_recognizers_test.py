# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scalar accumulators match the reduction and counter recognizers like their symbol form."""

import numpy as np

import dace
from dace import memlet as mm
from dace.libraries.standard.nodes.reduce import Reduce
from dace.libraries.standard.nodes.scan import Scan
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize.idiom_recognition.lift_scans import LiftScans
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.loop_to_reduce import LoopToReduce

N = dace.symbol("N", dtype=dace.int64)


def scalar_tasklet_max_sdfg(accum_kind: str) -> dace.SDFG:
    sdfg = dace.SDFG(f"scalar_tasklet_max_{accum_kind}")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [N], dace.float64)
    if accum_kind == "scalar":
        sdfg.add_scalar("m", dace.float64, transient=True)
        subset = "m[0]"
    else:
        sdfg.add_array("m", [1], dace.float64, transient=True)
        subset = "m[0]"
    pre = sdfg.add_state("pre", is_start_block=True)
    seed = pre.add_tasklet("seed", {}, {"o"}, "o = -1.0e300")
    pre.add_edge(seed, "o", pre.add_write("m"), None, mm.Memlet(subset))
    loop = LoopRegion("loop", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(pre, loop, dace.InterstateEdge())
    cb = ConditionalBlock("guard")
    loop.add_node(cb, is_start_block=True)
    branch = ControlFlowRegion("branch", sdfg=sdfg)
    cb.add_branch(CodeBlock("A[i] > m"), branch)
    body = branch.add_state("body", is_start_block=True)
    read = body.add_read("A")
    update = body.add_tasklet("take", {"v"}, {"o"}, "o = v")
    body.add_edge(read, None, update, "v", mm.Memlet("A[i]"))
    body.add_edge(update, "o", body.add_write("m"), None, mm.Memlet(subset))
    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge())
    sdfg.validate()
    return sdfg


@dace.program
def guarded_cell_counter(m: dace.float64[N], start: dace.int64[N], cnt: dace.int64[1]):
    n = 0
    for i in range(N):
        start[i] = n
        if m[i] > 0.0:
            n = n + 1
    cnt[0] = n


@dace.program
def guarded_counter_read_after_bump(m: dace.float64[N], start: dace.int64[N], cnt: dace.int64[1]):
    n = 0
    for i in range(N):
        if m[i] > 0.0:
            n = n + 1
        start[i] = n
    cnt[0] = n


@dace.program
def counter_read_after_bump(m: dace.float64[N], start: dace.int64[N], cnt: dace.int64[1]):
    n = 0
    for i in range(N):
        n = n + 2
        start[i] = n * 3
    cnt[0] = n


@dace.program
def bumped_counter_staged_and_stored(m: dace.float64[N], start: dace.int64[N]):
    n = 0
    for i in range(N):
        t = n
        if m[i] > 0.0:
            t = n + 1
            n = t
        start[i] = t


@dace.program
def counter_read_after_bump_in_a_branch(m: dace.float64[N], start: dace.int64[N], cnt: dace.int64[1]):
    n = 0
    for i in range(N):
        n = n + 1
        if m[i] > 0.0:
            start[i] = n
    cnt[0] = n


def test_loop_to_reduce_lifts_a_guarded_scalar_tasklet_accumulator():
    """A transient Scalar or shape-[1] accumulator set by a tasklet under a guard becomes a max Reduce."""
    for kind in ("scalar", "array1"):
        sdfg = scalar_tasklet_max_sdfg(kind)
        assert LoopToReduce().apply_pass(sdfg, {}) == 1
        sdfg.validate()
        reduces = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, Reduce)]
        assert len(reduces) == 1
        assert reduces[0].wcr == "lambda a, b: max(a, b)" and reduces[0].identity is None
        assert not any(isinstance(node, LoopRegion) for node, _ in sdfg.all_nodes_recursive())


def test_lift_scans_lifts_a_guarded_scalar_counter_accumulator():
    """A scalar counter (never an index) under a data guard becomes an exclusive scan of its increments."""
    sdfg = guarded_cell_counter.to_sdfg(simplify=False)
    assert "n" not in sdfg.symbols and isinstance(sdfg.arrays["n"], dace.data.Scalar)
    canonicalize(sdfg, validate=True)
    scans = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, Scan)]
    loops = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, LoopRegion) and not node.pinned_by]
    assert len(scans) == 1 and not loops

    size = 37
    m = np.random.default_rng(0).uniform(-1.0, 1.0, size)
    start, cnt = np.zeros(size, np.int64), np.zeros(1, np.int64)
    sdfg(m=m, start=start, cnt=cnt, N=size)
    taken = m > 0.0
    assert np.array_equal(start, np.concatenate([[0], np.cumsum(taken)[:-1]]))
    assert cnt[0] == int(taken.sum())


# Reproducer: a read after the scalar counter's update saw the exclusive value (start one step behind)
def test_a_counter_read_after_its_bump_sees_the_inclusive_value():
    size = 37
    m = np.random.default_rng(0).uniform(-1.0, 1.0, size)
    wanted = (
        (guarded_counter_read_after_bump, np.cumsum(m > 0.0)),
        (counter_read_after_bump, 6 * np.arange(1, size + 1)),
    )
    for program, want in wanted:
        sdfg = program.to_sdfg(simplify=False)
        canonicalize(sdfg, validate=True)
        start, cnt = np.zeros(size, np.int64), np.zeros(1, np.int64)
        sdfg(m=m, start=start, cnt=cnt, N=size)
        assert np.array_equal(start, want)
        assert cnt[0] == want[-1] // (3 if program is counter_read_after_bump else 1)


# Reproducer: the lift dropped the scalar staging the update, and with it the store of the bumped value
def test_a_scalar_staging_the_bump_is_kept_when_the_body_reads_it():
    size = 37
    m = np.random.default_rng(0).uniform(-1.0, 1.0, size)
    sdfg = bumped_counter_staged_and_stored.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=True)
    start = np.zeros(size, np.int64)
    sdfg(m=m, start=start, N=size)
    assert np.array_equal(start, np.cumsum(m > 0.0))


@dace.program
def counter_reset_by_data(w: dace.int64[N], start: dace.int64[N], cnt: dace.int64[1]):
    n = 0
    for i in range(N):
        start[i] = n
        n = n + w[i]
        if w[i] == 0:
            n = 0
    cnt[0] = n


# Reproducer (never remove): the scalar counter lift summed the steps and dropped the reset (review of LiftScans)
def test_a_reset_of_a_scalar_counter_is_not_dropped():
    sdfg = counter_reset_by_data.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=True)
    w = np.random.default_rng(1).integers(0, 4, 37)
    start, cnt = np.zeros(37, np.int64), np.zeros(1, np.int64)
    sdfg(w=w, start=start, cnt=cnt, N=37)
    n, want = 0, np.zeros(37, np.int64)
    for i in range(37):
        want[i] = n
        n = 0 if w[i] == 0 else n + w[i]
    np.testing.assert_array_equal(start, want)
    assert cnt[0] == n


@dace.program
def counter_over_a_filled_array(a: dace.int64[N], start: dace.int64[N], cnt: dace.int64[1]):
    doubled = np.zeros_like(a)
    n = 0
    for i in range(N):
        if a[i] > 0:
            doubled[i] = a[i] * 2
        start[i] = n
        n = n + doubled[i]
    cnt[0] = n


# Reproducer (never remove): the increments loop dropped the state that fills the addend (review of LiftScans)
def test_a_scalar_counter_over_an_array_the_loop_fills_sums_the_new_values():
    sdfg = counter_over_a_filled_array.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=True)
    a = np.random.default_rng(2).integers(-5, 6, 37)
    start, cnt = np.zeros(37, np.int64), np.zeros(1, np.int64)
    sdfg(a=a, start=start, cnt=cnt, N=37)
    steps = np.where(a > 0, 2 * a, 0)
    np.testing.assert_array_equal(start, np.cumsum(steps) - steps)
    assert cnt[0] == steps.sum()


@dace.program
def counter_gated_by_a_running_sum(w: dace.int64[N], start: dace.int64[N], cnt: dace.int64[1]):
    seen = 0
    n = 0
    for i in range(N):
        seen = seen + w[i]
        if seen > 40:
            start[i] = n
            n = n + w[i]
    cnt[0] = n


# Reproducer (never remove): the increments loop and the loop both added into the sum that gates the counter
# (review of LiftScans)
def test_a_counter_gated_by_a_running_sum_adds_each_term_once():
    sdfg = counter_gated_by_a_running_sum.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=True)
    w = np.random.default_rng(4).integers(0, 5, 37)
    start, cnt = np.zeros(37, np.int64), np.zeros(1, np.int64)
    sdfg(w=w, start=start, cnt=cnt, N=37)
    taken = np.cumsum(w) > 40
    steps = np.where(taken, w, 0)
    np.testing.assert_array_equal(start, np.where(taken, np.cumsum(steps) - steps, 0))
    assert cnt[0] == steps.sum()


def counter_beside_carried_symbols() -> tuple[dace.SDFG, LoopRegion]:
    """``out[i] = n + j; n += w[i]``, with ``j`` and ``k`` doubled on an edge of the body."""
    sdfg = dace.SDFG("counter_beside_carried_symbols")
    for name in ("N", "j", "k"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("w", [N], dace.int64)
    sdfg.add_array("out", [N], dace.int64)
    sdfg.add_scalar("n", dace.int64, transient=True)
    pre = sdfg.add_state("pre", is_start_block=True)
    seed = pre.add_tasklet("seed", {}, {"o"}, "o = 0")
    pre.add_edge(seed, "o", pre.add_write("n"), None, mm.Memlet("n[0]"))
    loop = LoopRegion("loop", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(pre, loop, dace.InterstateEdge(assignments={"j": "0", "k": "0"}))
    store = loop.add_state("store", is_start_block=True)
    write = store.add_tasklet("write", {"v"}, {"o"}, "o = v + j")
    store.add_edge(store.add_read("n"), None, write, "v", mm.Memlet("n[0]"))
    store.add_edge(write, "o", store.add_write("out"), None, mm.Memlet("out[i]"))
    update = loop.add_state("update")
    add = update.add_tasklet("add", {"a", "b"}, {"o"}, "o = a + b")
    update.add_edge(update.add_read("n"), None, add, "a", mm.Memlet("n[0]"))
    update.add_edge(update.add_read("w"), None, add, "b", mm.Memlet("w[i]"))
    update.add_edge(add, "o", update.add_write("n"), None, mm.Memlet("n[0]"))
    loop.add_edge(store, update, dace.InterstateEdge(assignments={"j": "2 * j + 1", "k": "2 * k + 1"}))
    sdfg.validate()
    return sdfg, loop


# Reproducer (never remove): the increments loop advanced the carried symbols, and the loop went on from there
# (review of LiftScans)
def test_a_scalar_counter_beside_carried_symbols_is_left_alone():
    sdfg, loop = counter_beside_carried_symbols()
    assert LiftScans().match(sdfg, loop) is None


# Reproducer (never remove): a branch behind the counter's update stopped the lift with "no attribute 'all_states'"
def test_a_counter_read_in_a_branch_after_its_bump_sees_the_inclusive_value():
    size = 37
    m = np.random.default_rng(0).uniform(-1.0, 1.0, size)
    sdfg = counter_read_after_bump_in_a_branch.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=True, peel_limit=4)
    start, cnt = np.zeros(size, np.int64), np.zeros(1, np.int64)
    sdfg(m=m, start=start, cnt=cnt, N=size)
    assert np.array_equal(start, np.where(m > 0.0, np.arange(1, size + 1), 0))
    assert cnt[0] == size


if __name__ == "__main__":
    test_a_counter_read_in_a_branch_after_its_bump_sees_the_inclusive_value()
    test_loop_to_reduce_lifts_a_guarded_scalar_tasklet_accumulator()
    test_lift_scans_lifts_a_guarded_scalar_counter_accumulator()
    test_a_counter_read_after_its_bump_sees_the_inclusive_value()
    test_a_scalar_staging_the_bump_is_kept_when_the_body_reads_it()
