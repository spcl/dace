# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""MoveIfIntoLoop's payoff test compares a guarded loop's range with the ranges of the loops beside it."""

import numpy as np

import dace
from dace.sdfg.state import ConditionalBlock, LoopRegion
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


if __name__ == "__main__":
    test_loop_bounds_compare_as_values_not_lengths()
