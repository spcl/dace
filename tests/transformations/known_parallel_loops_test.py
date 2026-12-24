# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Loop lowering, fusion and lifting keep their program results: loops whose index assignment or nested accesses
change are refused, fusion still runs the fused body correctly, and a lowered map over a SMALL symbol stays
sequential."""

import unittest.mock

import numpy as np

import dace
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.subsets import Range
from dace.transformation.dataflow.map_for_loop import MapToForLoop
from dace.transformation.interstate import loop_fusion
from dace.transformation.interstate.loop_fusion import LoopFusion
from dace.transformation.interstate.loop_to_map import LoopToMap
from dace.transformation.passes.canonicalize.normalization.iteration_domains import NormalizeIterationDomains
from dace.transformation.passes.parallelization.parallelize_loops import ParallelizeLoops

N = dace.symbol("N")
K = dace.symbol("K")


@dace.program
def permute(A: dace.float64[N], idx: dace.int64[N], B: dace.float64[N]):
    for i in dace.map[0:N]:
        B[idx[i]] = A[i]


@dace.program
def same_point(A: dace.float64[N], B: dace.float64[N], C: dace.float64[N]):
    for i in dace.map[0:N]:
        B[i] = A[i] + 1.0
    for i in dace.map[0:N]:
        C[i] = B[i] * 2.0


@dace.program
def read_behind(A: dace.float64[N], B: dace.float64[N], C: dace.float64[N]):
    for i in dace.map[1:N]:
        B[i] = A[i] + 1.0
    for i in dace.map[1:N]:
        C[i] = B[i - 1] * 2.0


@dace.program
def shifted_halves(A: dace.float64[3 * N]):
    for i in dace.map[0:N]:
        A[i + N] = A[i] + 1.0
    for i in dace.map[N : 2 * N]:
        A[i + N] = A[i] + 1.0


@dace.program
def small_scatter(A: dace.float64[K], idx: dace.int64[K], B: dace.float64[K]):
    for i in dace.map[0:K]:
        B[idx[i]] = A[i]


def lowered(program) -> tuple[dace.SDFG, list[LoopRegion]]:
    """``program``'s SDFG with every map lowered to a loop, adjacent loops as direct siblings."""
    sdfg = program.to_sdfg(simplify=True)
    while entries := [n for st in sdfg.states() for n in st.nodes() if isinstance(n, nodes.MapEntry)]:
        MapToForLoop.apply_to(sdfg, map_entry=entries[0])
    sdfg.simplify()
    return sdfg, [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]


# Reproducer: a lowered map over a SMALL symbol stays sequential; the SMALL-scale rule has no bypass
def test_a_lowered_map_over_a_small_symbol_stays_sequential():
    sdfg, loops = lowered(small_scatter)
    sdfg.set_symbol_scale("K", dace.symbolic.Scale.SMALL)
    options = {"keep_small_loops_sequential": True}
    assert len(loops) == 1
    assert not LoopToMap.can_be_applied_to(loops[0].sdfg, options=options, loop=loops[0])
    n = 12
    A = np.random.rand(n)
    idx = np.arange(n, dtype=np.int64)[::-1].copy()
    B = np.zeros(n)
    sdfg(A=A, idx=idx, B=B, K=n)
    ref = np.empty(n)
    ref[idx] = A
    assert np.allclose(B, ref)


def fuse(sdfg: dace.SDFG, first: LoopRegion, second: LoopRegion) -> None:
    instance = LoopFusion()
    graph = first.parent_graph
    instance.setup_match(
        sdfg, graph.cfg_id, -1, {LoopFusion.first: graph.node_id(first), LoopFusion.second: graph.node_id(second)}, 0
    )
    with unittest.mock.patch.object(loop_fusion, "loop_parallelizes", autospec=True, return_value=False):
        assert instance.can_be_applied(graph, 0, sdfg)
    instance.apply(graph, sdfg)


def test_fusing_two_lowered_loops_at_the_same_point_keeps_the_result():
    sdfg, loops = lowered(same_point)
    fuse(sdfg, *sorted(loops, key=lambda loop: loop.parent_graph.node_id(loop)))
    fused = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]
    assert len(fused) == 1
    n = 16
    A, B, C = np.random.rand(n), np.zeros(n), np.zeros(n)
    sdfg(A=A, B=B, C=C, N=n)
    assert np.allclose(C, (A + 1.0) * 2.0)


def test_fusing_a_read_behind_carries_a_dependence():
    """``C[i] = B[i - 1]`` after ``B[i] = ...``: legal to fuse, and iteration ``i`` then reads ``i - 1``'s write."""
    sdfg, loops = lowered(read_behind)
    fuse(sdfg, *sorted(loops, key=lambda loop: loop.parent_graph.node_id(loop)))
    fused = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]
    assert len(fused) == 1
    n = 16
    A, B, C = np.random.rand(n), np.zeros(n), np.zeros(n)
    sdfg(A=A, B=B, C=C, N=n)
    ref = np.zeros(n)
    ref[2:] = (A[1:-1] + 1.0) * 2.0
    assert np.allclose(C[2:], ref[2:])


def test_adjacent_halves_fuse_side_by_side_once_normalized():
    """``[0, N)`` and ``[N, 2N)`` of ``A[i + N] = A[i] + 1``: normalized to ``[0, N)`` and fused side by side, each
    iteration reads only its own."""
    sdfg, loops = lowered(shifted_halves)
    NormalizeIterationDomains().apply_pass(sdfg, {})
    loops = sorted(loops, key=lambda loop: loop.parent_graph.node_id(loop))
    fuse(sdfg, *loops)
    fused = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]
    assert len(fused) == 1
    n = 8
    A = np.random.rand(3 * n)
    ref = A.copy()
    ref[n : 2 * n] = ref[:n] + 1.0
    ref[2 * n :] = ref[n : 2 * n] + 1.0
    sdfg(A=A, N=n)
    assert np.allclose(A, ref)


def index_assignment_loop(assignment: str) -> tuple[dace.SDFG, LoopRegion]:
    """``for i: k = <assignment>; a[i] = a[k] + x[i]`` over two states, so ``k`` is an interstate assignment."""
    sdfg = dace.SDFG("index_assignment_loop")
    sdfg.add_array("a", [8], dace.float64)
    sdfg.add_array("x", [8], dace.float64)
    sdfg.add_symbol("k", dace.int64)
    loop = LoopRegion("loop", "i < 8", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    first = loop.add_state("assign", is_start_block=True)
    second = loop.add_state("update")
    loop.add_edge(first, second, dace.InterstateEdge(assignments={"k": assignment}))
    tasklet = second.add_tasklet("upd", {"__ak": None, "__x": None}, {"__a": None}, "__a = __ak + __x")
    second.add_edge(second.add_read("a"), None, tasklet, "__ak", dace.Memlet("a[k]"))
    second.add_edge(second.add_read("x"), None, tasklet, "__x", dace.Memlet("x[i]"))
    second.add_edge(tasklet, "__a", second.add_write("a"), None, dace.Memlet("a[i]"))
    return sdfg, loop


def test_a_loop_whose_index_assignment_reads_behind_is_refused():
    """``k = i`` reads this iteration's element, ``k = i - 1`` the previous iteration's store."""
    sdfg, loop = index_assignment_loop("i")
    assert LoopToMap.can_be_applied_to(sdfg, loop=loop)
    for edge in loop.all_interstate_edges():
        if "k" in edge.data.assignments:
            edge.data.assignments["k"] = "i - 1"
    assert not LoopToMap.can_be_applied_to(sdfg, loop=loop)


@dace.program
def carrying_transient(out: dace.float64[N], x: dace.float64[N]):
    tmp = dace.define_local([1], dace.float64)
    tmp[0] = 0.0
    for i in range(N):
        tmp[0] = tmp[0] + x[i]
        out[i] = tmp[0]


def test_a_loop_carrying_a_transient_refuses_the_lift():
    sdfg = carrying_transient.to_sdfg(simplify=True)
    (loop,) = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]
    assert not LoopToMap.can_be_applied_to(sdfg, loop=loop)
    x = np.arange(8, dtype=np.float64)
    out = np.zeros(8)
    sdfg(out=out, x=x, N=8)
    assert np.array_equal(out, np.cumsum(x))


def nested_sdfg_loop() -> tuple[dace.SDFG, LoopRegion, dace.SDFG]:
    """``for i in 1..7: kern(a, x, i)`` where ``kern`` reads ``a[i]``, reads ``x[i]`` and writes ``a[i]``: the
    loop's top-level memlets are the bounding ``a[i]``/``x[i]``, the nested body's own edges are scoped."""
    inner = dace.SDFG("kern")
    inner.add_array("a", [8], dace.float64)
    inner.add_array("x", [8], dace.float64)
    inner.add_symbol("i", dace.int64)
    body = inner.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("upd", {"__ak": None, "__x": None}, {"__a": None}, "__a = __ak + __x")
    body.add_edge(body.add_read("a"), None, tasklet, "__ak", dace.Memlet("a[i]"))
    body.add_edge(body.add_read("x"), None, tasklet, "__x", dace.Memlet("x[i]"))
    body.add_edge(tasklet, "__a", body.add_write("a"), None, dace.Memlet("a[i]"))
    sdfg = dace.SDFG("nested_loop")
    sdfg.add_array("a", [8], dace.float64)
    sdfg.add_array("x", [8], dace.float64)
    loop = LoopRegion("loop", "i < 8", "i", "i = 1", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    kern = state.add_nested_sdfg(inner, inputs={"a", "x"}, outputs={"a"}, symbol_mapping={"i": "i"})
    state.add_edge(state.add_read("a"), None, kern, "a", dace.Memlet("a[i]"))
    state.add_edge(state.add_read("x"), None, kern, "x", dace.Memlet("x[i]"))
    state.add_edge(kern, "a", state.add_write("a"), None, dace.Memlet("a[i]"))
    return sdfg, loop, inner


def move_nested_access(inner: dace.SDFG, which: str, subset: str) -> None:
    """Rewrite one of ``kern``'s scoped ``a`` edges (its read, or its write) to ``subset``, leaving the loop's
    propagated bounding memlets as they were."""
    for state in inner.states():
        for edge in state.edges():
            if which == "read" and isinstance(edge.src, nodes.AccessNode) and edge.data.data == "a":
                edge.data.subset = Range.from_string(subset)
                return
            if which == "write" and isinstance(edge.src, nodes.Tasklet) and edge.data.data == "a":
                edge.data.subset = Range.from_string(subset)
                return
    raise AssertionError(f"no nested {which} edge on a")


def test_a_loop_whose_nested_read_moves_refuses_the_lift():
    """``a[i]`` read become ``a[i - 1]`` inside the nested body: iteration ``i`` reads the store of ``i - 1``, so the
    probe re-derives the nested accesses and refuses."""
    sdfg, loop, inner = nested_sdfg_loop()
    assert LoopToMap.can_be_applied_to(sdfg, loop=loop)
    move_nested_access(inner, "read", "i - 1")
    assert not LoopToMap.can_be_applied_to(sdfg, loop=loop)
    a = np.zeros(8)
    a[0] = 10.0
    x = np.arange(1, 9, dtype=np.float64)
    sdfg(a=a, x=x)
    ref = np.zeros(8)
    ref[0] = 10.0
    for i in range(1, 8):
        ref[i] = ref[i - 1] + x[i]
    assert np.array_equal(a, ref)


def test_a_loop_whose_nested_write_moves_refuses_the_lift():
    """The write moved to ``a[i - 1]`` under a bounding ``a[i]`` write: iteration ``i`` stores where iteration
    ``i - 1`` reads its own element, so the lift is refused."""
    sdfg, loop, inner = nested_sdfg_loop()
    assert LoopToMap.can_be_applied_to(sdfg, loop=loop)
    move_nested_access(inner, "write", "i - 1")
    assert not LoopToMap.can_be_applied_to(sdfg, loop=loop)


def test_a_loop_with_a_zero_step_is_never_mapped():
    """``i = i + 0`` has no direction: a stride-0 map range is meaningless (and the lift's last-iteration
    arithmetic divides by the step), so the probe refuses it and ``ParallelizeLoops`` leaves it."""
    sdfg = dace.SDFG("zero_step_loop")
    sdfg.add_array("a", [8], dace.float64)
    sdfg.add_array("x", [8], dace.float64)
    loop = LoopRegion("loop", "i < 8", "i", "i = 0", "i = i + 0")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    tasklet = state.add_tasklet("upd", {"__x": None}, {"__a": None}, "__a = __x")
    state.add_edge(state.add_read("x"), None, tasklet, "__x", dace.Memlet("x[i]"))
    state.add_edge(tasklet, "__a", state.add_write("a"), None, dace.Memlet("a[i]"))
    assert not LoopToMap.can_be_applied_to(sdfg, loop=loop)
    ParallelizeLoops().apply_pass(sdfg, {})
    assert not any(isinstance(node, nodes.MapEntry) for node, unused in sdfg.all_nodes_recursive())


if __name__ == "__main__":
    test_a_lowered_map_over_a_small_symbol_stays_sequential()
    test_fusing_two_lowered_loops_at_the_same_point_keeps_the_result()
    test_fusing_a_read_behind_carries_a_dependence()
    test_adjacent_halves_fuse_side_by_side_once_normalized()
    test_a_loop_whose_index_assignment_reads_behind_is_refused()
    test_a_loop_carrying_a_transient_refuses_the_lift()
    test_a_loop_whose_nested_read_moves_refuses_the_lift()
    test_a_loop_whose_nested_write_moves_refuses_the_lift()
    test_a_loop_with_a_zero_step_is_never_mapped()
