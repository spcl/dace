# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy

import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.interstate import MapLoopInterchange, MoveLoopIntoMap

N, T, K = (dace.symbol(s) for s in "NTK")


@dace.program
def map_loop(A: dace.float64[T, N]):
    for i in dace.map[0:N]:
        for t in range(1, T):
            A[t, i] = A[t - 1, i] + 1.0


@dace.program
def map_triangle_loop(A: dace.float64[N, N]):
    for i in dace.map[0:N]:
        for t in range(i + 1, N):
            A[t, i] = A[t - 1, i] + 1.0


@dace.program
def map_loop_break(A: dace.float64[T, N]):
    for i in dace.map[0:N]:
        for t in range(1, T):
            if A[t - 1, i] > K:
                break
            A[t, i] = A[t - 1, i] + 1.0


@dace.program
def loop_map(A: dace.float64[T, N]):
    for t in range(1, T):
        for i in dace.map[0:N]:
            A[t, i] = A[t - 1, i] + 1.0


@dace.program
def scale_then_map_loop(A: dace.float64[T, N], B: dace.float64[N]):
    for i in dace.map[0:N]:
        B[i] = B[i] * 2.0
    for i in dace.map[0:N]:
        for t in range(1, T):
            A[t, i] = A[t - 1, i] + B[i]


def run(sdfg: dace.SDFG, **arguments) -> np.ndarray:
    A = np.random.default_rng(0).random((arguments["T"], arguments["N"]))
    sdfg(A=A, **arguments)
    return A


def test_the_loop_moves_outside_the_map_and_computes_the_same_values():
    sdfg = map_loop.to_sdfg(simplify=True)
    reference = copy.deepcopy(sdfg)

    assert sdfg.apply_transformations(MapLoopInterchange) == 1

    (loop,) = sdfg.nodes()
    (state,) = loop.nodes()
    assert isinstance(loop, LoopRegion) and loop.loop_variable == "t"
    assert any(isinstance(n, nodes.MapEntry) for n in state.nodes())
    assert np.allclose(run(sdfg, N=5, T=4), run(reference, N=5, T=4), rtol=0, atol=0)


def test_the_interchange_undoes_move_loop_into_map():
    sdfg = loop_map.to_sdfg(simplify=True)
    reference = copy.deepcopy(sdfg)
    assert sdfg.apply_transformations(MoveLoopIntoMap) == 1

    assert sdfg.apply_transformations(MapLoopInterchange) == 1

    assert [type(b) for b in sdfg.nodes()] == [LoopRegion]
    assert np.allclose(run(sdfg, N=5, T=4), run(reference, N=5, T=4), rtol=0, atol=0)


def test_a_loop_whose_bound_reads_the_map_parameter_stays_inside():
    """Each map iteration runs a different trip count, which one loop outside the map cannot express."""
    sdfg = map_triangle_loop.to_sdfg(simplify=True)

    assert sdfg.apply_transformations(MapLoopInterchange) == 0


def test_a_loop_that_breaks_from_inside_a_branch_stays_inside():
    """A break ends one map iteration's loop early; outside the map it would end every iteration's."""
    sdfg = map_loop_break.to_sdfg(simplify=True)

    assert sdfg.apply_transformations(MapLoopInterchange) == 0


def test_a_map_sharing_its_state_is_split_off_and_only_it_runs_inside_the_loop():
    """The loop repeats the map's state, so the map that writes ``B`` moves to a state before it first."""
    sdfg = scale_then_map_loop.to_sdfg(simplify=True)
    (state,) = sdfg.nodes()
    assert sum(isinstance(n, nodes.MapEntry) for n in state.nodes()) == 2
    reference = copy.deepcopy(sdfg)
    B = np.random.default_rng(1).random(5)
    expected_B = B.copy()
    expected = run(reference, N=5, T=4, B=expected_B)

    assert sdfg.apply_transformations(MapLoopInterchange) == 1

    before, loop = sdutil.dfs_topological_sort(sdfg)
    (inside,) = loop.nodes()
    assert isinstance(loop, LoopRegion) and loop.loop_variable == "t"
    assert [type(n) for n in before.nodes() if isinstance(n, nodes.MapEntry)] == [nodes.MapEntry]
    assert sum(isinstance(n, nodes.MapEntry) for n in inside.nodes()) == 1
    assert np.array_equal(run(sdfg, N=5, T=4, B=B), expected)
    assert np.array_equal(B, expected_B)


def rows_through_a_position(reader: str, set_first: bool) -> dace.SDFG:
    """``map j: for k in 0:4: if c > 0: out[j, p] = 1`` and ``p = k + 1``, after the branch or (``set_first``) in it.

    ``reader`` is where ``p`` is read: in a ``memlet``, in a ``tasklet``, or in the ``mapping`` of a nested SDFG."""
    body = dace.SDFG("body")
    body.add_array("out", [4, 8], dace.float64)
    for name in ("p", "c", "j"):
        body.add_symbol(name, dace.int64)
    loop = LoopRegion("loop", "k < 4", "k", "k = 0", "k = k + 1", sdfg=body)
    body.add_node(loop, is_start_block=True)
    guard = ConditionalBlock("guard", sdfg=body)
    loop.add_node(guard, is_start_block=True)
    branch = ControlFlowRegion("branch", sdfg=body)
    guard.add_branch(CodeBlock("c > 0"), branch)
    entered = branch.add_state("entered", is_start_block=True)
    state = branch.add_state("store")
    assignment = {"p": "k + 1"}
    branch.add_edge(entered, state, dace.InterstateEdge(assignments=assignment if set_first else {}))
    loop.add_edge(guard, loop.add_state("end"), dace.InterstateEdge(assignments={} if set_first else assignment))
    if reader == "mapping":
        inner = dace.SDFG("inner")
        inner.add_array("out", [4, 8], dace.float64)
        inner.add_symbol("row", dace.int64)
        inner.add_symbol("at", dace.int64)
        store = inner.add_state(is_start_block=True)
        one = store.add_tasklet("one", {}, {"o"}, "o = 1.0")
        store.add_edge(one, "o", store.add_write("out"), None, dace.Memlet("out[row, at]"))
        node = state.add_nested_sdfg(inner, {}, {"out"}, {"row": "j", "at": "p"})
        state.add_edge(node, "out", state.add_write("out"), None, dace.Memlet("out[0:4, 0:8]"))
    else:
        code, index = ("o = 1.0", "p") if reader == "memlet" else ("o = p + 1.0", "k")
        tasklet = state.add_tasklet("store", {}, {"o"}, code)
        state.add_edge(tasklet, "o", state.add_write("out"), None, dace.Memlet(f"out[j, {index}]"))

    sdfg = dace.SDFG(f"rows_through_a_position_{reader}")
    sdfg.add_array("out", [4, 8], dace.float64)
    arguments = ["c", "j"] if set_first else ["p", "c", "j"]
    for name in arguments[:-1]:
        sdfg.add_symbol(name, dace.int64)
    outer = sdfg.add_state(is_start_block=True)
    entry, exit_node = outer.add_map("rows", {"j": "0:4"})
    call = outer.add_nested_sdfg(body, {}, {"out"}, {name: name for name in arguments})
    outer.add_nedge(entry, call, dace.Memlet())
    outer.add_memlet_path(call, exit_node, outer.add_write("out"), src_conn="out", memlet=dace.Memlet("out[j, 0:8]"))
    return sdfg


# Reproducer: a symbol read only by a state inside a branch did not count as read, the loop moved out of the map, and
# ``p`` started over in every iteration: row 0 became [1, 0, 0, 0] instead of [1, 1, 1, 1].
@pytest.mark.parametrize("reader", ["memlet", "tasklet", "mapping"])
def test_a_loop_whose_branch_reads_a_symbol_of_the_iteration_before_stays_inside(reader: str) -> None:
    sdfg = rows_through_a_position(reader, set_first=False)
    assert sdfg.apply_transformations(MapLoopInterchange) == 0
    out = np.zeros((4, 8))
    sdfg(out=out, p=0, c=1)
    row = [1, 2, 3, 4] if reader == "tasklet" else [1, 1, 1, 1]
    np.testing.assert_array_equal(out, [row + [0] * 4] * 4)


def test_a_symbol_set_in_the_branch_that_reads_it_carries_nothing() -> None:
    sdfg = rows_through_a_position("memlet", set_first=True)
    assert sdfg.apply_transformations(MapLoopInterchange) == 1
    out = np.zeros((4, 8))
    sdfg(out=out, c=1)
    np.testing.assert_array_equal(out, [[0, 1, 1, 1, 1, 0, 0, 0]] * 4)
