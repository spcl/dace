# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A map folding each column down its rows becomes a loop over rows around a map over the columns."""

import ast
import copy

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.reduce import Reduce
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, LoopRegion, SDFGState
from dace.transformation.passes.analysis.loop_analysis import carried_symbol
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization.interchange_column_folds import (
    InterchangeColumnFolds,
    guard_expression,
)
from dace.transformation.passes.finalize.finalize import finalize_for_target

N, K = (dace.symbol(name, dace.int64, positive=True) for name in ("N", "K"))


@dace.program
def column_argmax(scores: dace.float64[N, K], out: dace.int64[K]):
    for k in range(K):
        best = scores[0, k]
        out[k] = 0
        for r in range(1, N):
            if best == best and (scores[r, k] != scores[r, k] or scores[r, k] > best):
                best = scores[r, k]
                out[k] = r


@dace.program
def row_argmax(scores: dace.float64[K, N], out: dace.int64[K]):
    for k in range(K):
        best = scores[k, 0]
        out[k] = 0
        for r in range(1, N):
            if best == best and (scores[k, r] != scores[k, r] or scores[k, r] > best):
                best = scores[k, r]
                out[k] = r


@dace.program
def column_max_and_argmax(scores: dace.float64[N, K], out: dace.int64[K], top: dace.float64[K]):
    for k in range(K):
        best = scores[0, k]
        out[k] = 0
        for r in range(1, N):
            if best == best and (scores[r, k] != scores[r, k] or scores[r, k] > best):
                best = scores[r, k]
                out[k] = r
    top[:] = np.max(scores, axis=0)


def run(program: dace.frontend.python.parser.DaceProgram, axis: int) -> int | None:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    applied = InterchangeColumnFolds().apply_pass(copy.deepcopy(sdfg), {})
    finalize_for_target(sdfg, "cpu")
    rng = np.random.default_rng(3)
    # few distinct values: ties, where the first row must win
    scores = rng.integers(0, 5, (40, 40)).astype(np.float64)
    out = np.full(40, -1, np.int64)
    sdfg(scores=scores, out=out, N=40, K=40)
    np.testing.assert_array_equal(out, np.argmax(scores, axis=axis))
    return applied


# Reproducer: viterbi's np.max(scores, axis=0) read the 512 MiB scores again after the argmax fold had its maximum
# (viterbi, XL, ault19 vit2 927325)
def test_a_column_max_takes_the_maximum_the_fold_carries():
    sdfg = column_max_and_argmax.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    assert not [n for n, owner in sdfg.all_nodes_recursive() if isinstance(n, Reduce)], "the maximum is reduced again"
    scores = np.random.default_rng(5).random((40, 30))
    out, top = np.full(30, -1, np.int64), np.zeros(30)
    sdfg(scores=scores, out=out, top=top, N=40, K=30)
    np.testing.assert_array_equal(out, np.argmax(scores, axis=0))
    np.testing.assert_array_equal(top, np.max(scores, axis=0))


# Reproducer: viterbi's column argmax walked log_trans down a column per map iteration, 31.9 s vs numba 2.1 s
# (viterbi, XL, ault19 vit1 927324)
def test_a_column_fold_moves_its_rows_outside_the_map():
    assert run(column_argmax, 0) == 1


def test_a_row_fold_keeps_its_rows_inside_the_map():
    assert run(row_argmax, 1) is None


@dace.program
def guarded_column_sweep(aa: dace.float64[N, N], bb: dace.float64[N, N]):
    for i in range(N):
        if aa[0, i] > 0.0:
            for j in range(1, N):
                aa[j, i] = aa[j - 1, i] + bb[j, i]


def test_a_guard_operand_the_fold_only_reads_is_not_an_output_of_it():
    """The column copy of ``aa[0, i]`` left the fold through an output nothing wrote, and the loop comment blamed
    writes to it."""
    sdfg = guarded_column_sweep.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.NestedSDFG):
            written = {n.data for s in node.sdfg.states() for n in s.data_nodes() if s.in_degree(n) > 0}
            assert set(node.out_connectors) <= written

    rng = np.random.default_rng(7)
    aa, bb = rng.random((20, 20)) - 0.5, rng.random((20, 20))
    want = aa.copy()
    for i in np.flatnonzero(want[0] > 0.0):
        for j in range(1, 20):
            want[j, i] = want[j - 1, i] + bb[j, i]
    sdfg(aa=aa, bb=bb, N=20)
    np.testing.assert_allclose(aa, want)


def guarded_loop(into: dict[str, str], after: dict[str, str]) -> tuple[ConditionalBlock, LoopRegion]:
    """A loop ``before -> guard(t) -> body`` with the given assignments on the edge into the guard and after it."""
    loop = LoopRegion("rows", "i < 4", "i", "i = 0", "i = i + 1")
    dace.SDFG("guarded_rows").add_node(loop, is_start_block=True)
    before, body = SDFGState("before"), SDFGState("body")
    guard = ConditionalBlock("guard")
    guard.add_branch(CodeBlock("t"), dace.sdfg.state.ControlFlowRegion("then"))
    loop.add_node(before, is_start_block=True)
    loop.add_node(guard)
    loop.add_node(body)
    loop.add_edge(before, guard, dace.InterstateEdge(assignments=into))
    loop.add_edge(guard, body, dace.InterstateEdge(assignments=after))
    return guard, loop


# Reproducer: guard_expression took the last assignment of a name anywhere in the loop, so a guard whose name was
# reassigned after the condition was read as the later value (guard-only: no end-to-end miscompile was built)
@pytest.mark.parametrize(
    "into, after, resolved",
    [
        ({"t": "x > c"}, {}, "x > c"),
        ({"t": "x > c"}, {"t": "x < c"}, None),
        ({}, {"t": "x > c"}, None),
    ],
)
def test_a_guard_name_is_resolved_only_from_its_single_assignment_into_the_guard(into, after, resolved):
    guard, loop = guarded_loop(into, after)
    expression = guard_expression(guard.branches[0][0], guard, loop)
    if resolved is None:
        assert expression is None
    else:
        assert ast.dump(expression) == ast.dump(ast.parse(resolved, mode="eval").body)


def chained_loop(second: dict[str, str], third: dict[str, str]) -> tuple[ConditionalBlock, LoopRegion]:
    """A loop ``first -> second -> guard(flag) -> body`` with the given assignments on the edges into the last two."""
    guard, loop = guarded_loop(third, {})
    guard.branches[0] = (CodeBlock("flag"), guard.branches[0][1])
    first = SDFGState("first")
    loop.add_node(first, is_start_block=True)
    loop.add_edge(first, next(b for b in loop.nodes() if b.label == "before"), dace.InterstateEdge(assignments=second))
    return guard, loop


def test_a_guard_is_resolved_through_the_flags_of_its_iteration():
    """viterbi's NaN test: the flag names another flag of the same iteration, on edges of their own."""
    guard, loop = chained_loop({"t": "x > c"}, {"flag": "c == c and (x != x or t)"})
    assert carried_symbol(loop) is None
    resolved = guard_expression(guard.branches[0][0], guard, loop)
    assert ast.unparse(resolved) == "c == c and (x != x or x > c)"


def test_a_flag_read_before_it_is_assigned_is_carried():
    """``flag = t`` ahead of ``t = x > c`` holds the ``t`` of the row before."""
    guard, loop = chained_loop({"flag": "t"}, {"t": "x > c"})
    assert carried_symbol(loop) == "t"
    assert guard_expression(guard.branches[0][0], guard, loop) is None


if __name__ == "__main__":
    test_a_column_fold_moves_its_rows_outside_the_map()
    test_a_row_fold_keeps_its_rows_inside_the_map()
    test_a_column_max_takes_the_maximum_the_fold_carries()
    test_a_guard_operand_the_fold_only_reads_is_not_an_output_of_it()
    test_a_guard_name_is_resolved_only_from_its_single_assignment_into_the_guard({"t": "x > c"}, {}, "x > c")
    test_a_guard_name_is_resolved_only_from_its_single_assignment_into_the_guard({"t": "x > c"}, {"t": "x < c"}, None)
    test_a_guard_name_is_resolved_only_from_its_single_assignment_into_the_guard({}, {"t": "x > c"}, None)
    test_a_guard_is_resolved_through_the_flags_of_its_iteration()
    test_a_flag_read_before_it_is_assigned_is_carried()
