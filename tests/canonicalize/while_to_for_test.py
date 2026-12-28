# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""WhileToFor: a while loop that counts gets its counter, and the program computes what it did."""

import numpy as np

import dace
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.canonicalize.while_to_for import WhileToFor, read_outside

N = dace.symbol("N")


def loops(sdfg: dace.SDFG) -> list[LoopRegion]:
    return [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]


@dace.program
def unrolled_then_remainder(a: dace.float64[N], b: dace.float64[N]):
    i = 0
    while i + 4 <= N:
        b[i] = a[i] + 1.0
        b[i + 1] = a[i + 1] + 1.0
        b[i + 2] = a[i + 2] + 1.0
        b[i + 3] = a[i + 3] + 1.0
        i += 4
    while i < N:
        b[i] = a[i] + 1.0
        i += 1


@dace.program
def unrolled_sum_then_tail(a: dace.float64[N], out: dace.float64[1]):
    i = 0
    s0 = 0.0
    s1 = 0.0
    while i + 2 <= N:
        s0 += a[i]
        s1 += a[i + 1]
        i += 2
    tail = 0.0
    while i < N:
        tail += a[i]
        i += 1
    out[0] = s0 + s1 + tail


@dace.program
def counter_read_after(a: dace.float64[N], out: dace.int64[1]):
    i = 0
    while i < N:
        a[i] = a[i] * 2.0
        i += 3
    out[0] = i


@dace.program
def bump_then_read(a: dace.float64[N], b: dace.float64[N]):
    i = 0
    while i < N - 1:
        i += 1
        b[i] = a[i]


@dace.program
def doubling(a: dace.float64[N]):
    i = 1
    while i < N:
        a[i] = 1.0
        i = i * 2


@dace.program
def scan_to_sentinel(a: dace.uint16[N], out: dace.int64[1]):
    i = 0
    while i < N and int(a[i]) != 65535:
        i += 1
    out[0] = i


def test_both_loops_of_an_unrolled_body_and_its_remainder_get_a_counter():
    sdfg = unrolled_then_remainder.to_sdfg(simplify=True)
    assert WhileToFor().apply_pass(sdfg, {}) == 2
    sdfg.validate()
    assert all(loop.loop_variable for loop in loops(sdfg))


def test_canonical_unrolled_loops_compute_the_reference_and_go_parallel():
    sdfg = unrolled_then_remainder.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, validate_all=False, target="cpu")
    assert not [loop for loop in loops(sdfg) if not loop.loop_variable], "a while loop survived canonicalization"
    assert any(isinstance(n, dace.nodes.MapEntry) for n, _ in sdfg.all_nodes_recursive())
    rng = np.random.default_rng(3)
    for n in (0, 1, 3, 4, 7, 9, 64):
        a, b = rng.standard_normal(n), np.zeros(n)
        sdfg(a=a, b=b, N=n)
        assert np.array_equal(b, a + 1.0), n


def test_a_remainder_loop_starts_where_the_unrolled_loop_stopped_across_a_state():
    """unroll_reduction_11_accs: ``tail = 0`` sits between the loops, so the remainder's start is one edge further
    back than its entry edge; every element is summed exactly once."""
    sdfg = unrolled_sum_then_tail.to_sdfg(simplify=True)
    assert WhileToFor().apply_pass(sdfg, {}) == 2
    canonicalize(sdfg, validate=True, validate_all=False, target="cpu")
    for n in (0, 1, 2, 5, 8):
        a, out = np.arange(1.0, n + 1.0), np.zeros(1)
        sdfg(a=a, out=out, N=n)
        assert out[0] == n * (n + 1) / 2, (n, out)


def test_the_counter_ends_at_its_exit_value():
    """``i`` read after the loop is the first value that fails ``i < N``: a multiple of 3, not the last one taken."""
    sdfg = counter_read_after.to_sdfg(simplify=True)
    assert WhileToFor().apply_pass(sdfg, {}) == 1
    canonicalize(sdfg, validate=True, validate_all=False, target="cpu")
    for n in (0, 1, 3, 5, 9):
        a, out = np.ones(n), np.zeros(1, np.int64)
        sdfg(a=a, out=out, N=n)
        assert out[0] == -(-n // 3) * 3, (n, out)
        assert np.array_equal(a, np.where(np.arange(n) % 3 == 0, 2.0, 1.0)), n


def test_a_counter_read_after_its_bump_is_left_alone():
    """The body reads ``i`` after bumping it, so the bump is not the last thing an iteration does to it."""
    sdfg = bump_then_read.to_sdfg(simplify=True)
    assert WhileToFor().apply_pass(sdfg, {}) is None


def test_a_counter_that_does_not_step_by_a_constant_is_left_alone():
    sdfg = doubling.to_sdfg(simplify=True)
    assert WhileToFor().apply_pass(sdfg, {}) is None


def test_a_loop_whose_condition_reads_data_computes_the_reference():
    """The body assigns a symbol of the condition a comparison (``int(a[i]) != 65535``, gromacs nbnxm's exclusion
    scan):
    a truth value is no counter, and canonicalization must not subtract a symbol from it."""
    sdfg = scan_to_sentinel.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, validate_all=False, target="cpu")
    for a in (np.array([1, 2, 65535, 4]), np.array([1, 2, 3]), np.array([65535]), np.zeros(0)):
        a = a.astype(np.uint16)
        out = np.zeros(1, np.int64)
        sdfg(a=a, out=out, N=a.size)
        hits = np.flatnonzero(a == 65535)
        assert out[0] == (hits[0] if hits.size else a.size), (a, out)


# Reproducer (never remove): a symbol only a later branch condition reads was not counted as read outside the loop.
def test_a_branch_condition_reads_a_symbol_outside_the_loop():
    sdfg = dace.SDFG("condition_reads_symbol")
    sdfg.add_symbol("k", dace.int64)
    loop = LoopRegion("loop", "k < 8", inverted=False)
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True)
    check = ConditionalBlock("check")
    sdfg.add_node(check)
    sdfg.add_edge(loop, check, dace.InterstateEdge())
    branch = ControlFlowRegion("then", sdfg=sdfg)
    check.add_branch(dace.properties.CodeBlock("k > 4"), branch)
    branch.add_state("nothing", is_start_block=True)
    assert read_outside(loop, "k", skip_body=True)


def bound_written_by_the_body() -> dace.SDFG:
    """``i = 0; while i < lim[0]: lim[0] -= 1; i += 1; out[0] = i``."""
    sdfg = dace.SDFG("bound_written_by_the_body")
    sdfg.add_array("lim", [1], dace.int32)
    sdfg.add_array("out", [1], dace.int64)
    sdfg.add_symbol("i", dace.int64)
    before = sdfg.add_state("before", is_start_block=True)
    loop = LoopRegion("w", "i < lim[0]")
    sdfg.add_node(loop)
    sdfg.add_edge(before, loop, dace.InterstateEdge(assignments={"i": "0"}))
    body = loop.add_state("shrink", is_start_block=True)
    shrink = body.add_tasklet("shrink", {"a"}, {"b"}, "b = a - 1")
    body.add_edge(body.add_read("lim"), None, shrink, "a", dace.Memlet("lim[0]"))
    body.add_edge(shrink, "b", body.add_write("lim"), None, dace.Memlet("lim[0]"))
    loop.add_edge(body, loop.add_state("bumped"), dace.InterstateEdge(assignments={"i": "i + 1"}))
    after = sdfg.add_state("after")
    sdfg.add_edge(loop, after, dace.InterstateEdge())
    store = after.add_tasklet("store", {}, {"o"}, "o = i")
    after.add_edge(store, "o", after.add_write("out"), None, dace.Memlet("out[0]"))
    return sdfg


# Reproducer (never remove): the exit value was evaluated with the bound the body had left behind.
def test_a_counter_read_after_a_loop_that_writes_its_bound():
    for through_canonicalize in (False, True):
        sdfg = bound_written_by_the_body()
        if through_canonicalize:
            canonicalize(sdfg, validate=True)
        else:
            WhileToFor().apply_pass(sdfg, {})
        for start in (0, 1, 2, 9):
            lim, out = np.array([start], np.int32), np.zeros(1, np.int64)
            sdfg(lim=lim, out=out)
            want_lim, i = start, 0
            while i < want_lim:
                want_lim -= 1
                i += 1
            assert (lim[0], out[0]) == (want_lim, i), (start, through_canonicalize, lim, out)


if __name__ == "__main__":
    test_both_loops_of_an_unrolled_body_and_its_remainder_get_a_counter()
    test_canonical_unrolled_loops_compute_the_reference_and_go_parallel()
    test_a_remainder_loop_starts_where_the_unrolled_loop_stopped_across_a_state()
    test_the_counter_ends_at_its_exit_value()
    test_a_counter_read_after_its_bump_is_left_alone()
    test_a_counter_that_does_not_step_by_a_constant_is_left_alone()
    test_a_loop_whose_condition_reads_data_computes_the_reference()
    test_a_branch_condition_reads_a_symbol_outside_the_loop()
    test_a_counter_read_after_a_loop_that_writes_its_bound()
