# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""MoveIfIntoLoop's payoff test compares a guarded loop's range with the ranges of the loops beside it."""

import numpy as np

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.move_if_into_loop import MoveIfIntoLoop, enclosed_in_loop

N, M = (dace.symbol(name) for name in ("N", "M"))


@dace.program
def guard_beside_offset_loop(a: dace.float64[N], b: dace.float64[N], flag: dace.int64):
    for j in range(M, N):
        b[j] = a[j] + 1.0
    if flag > 0:
        for i in range(N):
            a[i] = a[i] * 2.0


@dace.program
def nested_guards_inside_loop(a: dace.float64[N], c1: dace.int64[M], c2: dace.int64[M]):
    for j in range(M):
        if c1[j] > 0:
            if c2[j] > 0:
                for i in range(N):
                    a[i] = a[i] + 1.0


@dace.program
def top_level_nested_guards(a: dace.float64[N], f1: dace.int64, f2: dace.int64):
    if f1 > 0:
        if f2 > 0:
            for i in range(N):
                a[i] = a[i] + 1.0


@dace.program
def guard_inside_if_else_in_loop(a: dace.float64[N], c1: dace.int64[M], c2: dace.int64[M]):
    for j in range(M):
        if c1[j] > 0:
            if c2[j] > 0:
                for i in range(N):
                    a[i] = a[i] + 1.0
        else:
            a[0] = a[0] + 2.0


def test_loop_bounds_compare_as_values_not_lengths():
    """Reproducer: the ranges were compared as lengths, assumed positive, and the start ``0`` against ``M`` made the
    solver raise ``Inconsistent assumptions`` (velocity_tendencies failed to canonicalize)."""
    sdfg = guard_beside_offset_loop.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    rng = np.random.default_rng(0)
    for flag in (0, 1):
        a, b = rng.random(6), np.zeros(6)
        ref_a, ref_b = a.copy(), b.copy()
        ref_b[2:] = ref_a[2:] + 1.0
        if flag:
            ref_a *= 2.0
        sdfg(a=a, b=b, flag=flag, N=6, M=2)
        assert np.allclose(a, ref_a) and np.allclose(b, ref_b)


def test_nested_single_branch_guards_inside_loop_perfect_the_nest():
    sdfg = nested_guards_inside_loop.to_sdfg(simplify=True)
    blocks = [b for b in sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock)]
    assert len(blocks) == 2 and all(enclosed_in_loop(b) for b in blocks)
    assert MoveIfIntoLoop(payoff=True).apply_pass(sdfg, {}) == 2
    outer_loops = [b for b in sdfg.nodes() if isinstance(b, LoopRegion)]
    assert len(outer_loops) == 1
    inner_loops = [b for b in outer_loops[0].nodes() if isinstance(b, LoopRegion)]
    assert len(inner_loops) == 1


def test_top_level_and_if_else_nested_guards_stay_outside_inner_loop():
    top_sdfg = top_level_nested_guards.to_sdfg(simplify=True)
    top_blocks = [b for b in top_sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock)]
    assert len(top_blocks) == 2 and not any(enclosed_in_loop(b) for b in top_blocks)
    assert MoveIfIntoLoop(payoff=True).apply_pass(top_sdfg, {}) is None

    branch_sdfg = guard_inside_if_else_in_loop.to_sdfg(simplify=True)
    inner_blocks = [
        b for b in branch_sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock) and len(b.branches) == 1
    ]
    assert len(inner_blocks) == 1 and not enclosed_in_loop(inner_blocks[0])
    assert MoveIfIntoLoop(payoff=True).apply_pass(branch_sdfg, {}) is None


def test_a_guard_load_at_an_index_the_body_rebinds_stays_before_the_loop():
    """Reproducer: ``s = c[k]; if s > 0: for j: k = p[j]; b[i, k] += 1`` re-read ``c[k]`` at the ``k`` of the last ``j``."""
    sdfg = dace.SDFG("guard_load_at_a_rebound_index")
    for name, shape, dtype in (("c", [N], dace.float64), ("p", [N], dace.int64), ("b", [N, N], dace.float64)):
        sdfg.add_array(name, shape, dtype)
    sdfg.add_scalar("s", dace.float64, transient=True)
    sdfg.add_symbol("k", dace.int64)
    outer = LoopRegion("outer", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_edge(sdfg.add_state(is_start_block=True), outer, dace.InterstateEdge(assignments={"k": "0"}))
    load = outer.add_state("load", is_start_block=True)
    load.add_nedge(load.add_read("c"), load.add_write("s"), dace.Memlet("c[k] -> s[0]"))
    guard = ConditionalBlock("guard")
    outer.add_edge(load, guard, dace.InterstateEdge())
    branch = ControlFlowRegion("branch", sdfg=sdfg)
    guard.add_branch(CodeBlock("s > 0"), branch)
    inner = LoopRegion("inner", "j < N", "j", "j = 0", "j = j + 1")
    branch.add_node(inner, is_start_block=True)
    bind, body = inner.add_state("bind", is_start_block=True), inner.add_state("body")
    inner.add_edge(bind, body, dace.InterstateEdge(assignments={"k": "p[j]"}))
    add = body.add_tasklet("add", {"v"}, {"o"}, "o = v + 1")
    body.add_edge(body.add_read("b"), None, add, "v", dace.Memlet("b[i, k]"))
    body.add_edge(add, "o", body.add_write("b"), None, dace.Memlet("b[i, k]"))
    sdfg.validate()
    MoveIfIntoLoop().apply_pass(sdfg, {})

    n = 4
    c, p, b = np.array([1.0, -1.0, 1.0, 1.0]), np.array([2, 1, 0, 3]), np.zeros((n, n))
    expected, k = np.zeros((n, n)), 0
    for i in range(n):
        if c[k] > 0:
            for j in range(n):
                k = p[j]
                expected[i, k] += 1
    sdfg(c=c, p=p, b=b, N=n)
    assert np.array_equal(b, expected)


if __name__ == "__main__":
    test_loop_bounds_compare_as_values_not_lengths()
    test_a_guard_load_at_an_index_the_body_rebinds_stays_before_the_loop()
