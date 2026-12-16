# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A map lowered to a loop stays known-parallel: ``LoopToMap`` lifts it without a dependence test, and loop fusion
keeps the mark only where both loops are parallel and their bodies meet at the same iteration."""

import numpy as np

import dace
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.subsets import Range
from dace.transformation.dataflow.map_for_loop import MapToForLoop
from dace.transformation.interstate.loop_fusion import LoopFusion
from dace.transformation.interstate.loop_to_map import LoopToMap
from dace.transformation.passes.analysis import loop_analysis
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


def test_a_lowered_map_is_known_parallel_and_lifts_without_a_dependence_test():
    """``B[idx[i]]`` is a scatter no dependence test clears; the map it came from says it is independent."""
    sdfg, loops = lowered(permute)
    assert (
        len(loops) == 1
        and loop_analysis.is_known_parallel(loops[0])
        and "B" in loop_analysis.conflict_free_writes(loops[0])
    )
    assert LoopToMap.can_be_applied_to(loops[0].sdfg, loop=loops[0])
    loop_analysis.forget_known_parallel(loops[0])
    loop_analysis.record_conflict_free_writes(loops[0], ())
    assert not LoopToMap.can_be_applied_to(loops[0].sdfg, loop=loops[0])


def test_the_known_parallel_mark_is_an_analysis_cache_not_ir():
    sdfg, loops = lowered(permute)
    assert loop_analysis.is_known_parallel(loops[0])
    serialized = loops[0].to_json()
    assert (
        not {"known_parallel", "known_parallel_signature", "conflict_free_writes", "conflict_free_header"}
        & serialized["attributes"].keys()
    )


# Reproducer: Known-parallel loops: the signature is the header plus the elements one iteration touches... (b38615fa87)
def test_a_known_parallel_loop_over_a_small_symbol_is_still_mapped():
    """The SMALL-scale rule keeps a loop a loop only when its independence is unknown: a lowered map is mapped back,
    and the CPU specialization decides whether it runs single-core."""
    sdfg, loops = lowered(small_scatter)
    sdfg.set_symbol_scale("K", dace.symbolic.Scale.SMALL)
    options = {"keep_small_loops_sequential": True}
    assert len(loops) == 1 and loop_analysis.is_known_parallel(loops[0])
    assert LoopToMap.can_be_applied_to(loops[0].sdfg, options=options, loop=loops[0])
    loop_analysis.forget_known_parallel(loops[0])
    assert not LoopToMap.can_be_applied_to(loops[0].sdfg, options=options, loop=loops[0])


def test_a_rewritten_body_keeps_the_conflict_free_writes_and_a_new_header_drops_both_marks():
    """A body rewrite that keeps what an iteration touches keeps the mark; one that reads another iteration's element
    drops it. Neither can make two iterations' scatters collide, so ``B`` stays conflict-free; a header swap (an
    interchange) means another iteration space, for which nothing was ever known."""
    sdfg, loops = lowered(permute)
    loop = loops[0]
    loop_analysis.mark_known_parallel(loop, {"B"})
    loop.add_state("rewritten")
    assert loop_analysis.is_known_parallel(loop)
    ahead = loop.add_state("read_ahead")
    ahead.add_edge(ahead.add_read("A"), None, ahead.add_write("B"), None, dace.Memlet("A[i + 1]", other_subset="i"))
    assert not loop_analysis.is_known_parallel(loop)
    assert loop_analysis.conflict_free_writes(loop) == {"B"}
    loop.update_statement = dace.properties.CodeBlock(f"{loop.loop_variable} = {loop.loop_variable} + 2")
    assert not loop_analysis.conflict_free_writes(loop)


def fuse(sdfg: dace.SDFG, first: LoopRegion, second: LoopRegion) -> None:
    instance = LoopFusion()
    graph = first.parent_graph
    instance.setup_match(
        sdfg, graph.cfg_id, -1, {LoopFusion.first: graph.node_id(first), LoopFusion.second: graph.node_id(second)}, 0
    )
    instance.defer_doall = False
    assert instance.can_be_applied(graph, 0, sdfg)
    instance.apply(graph, sdfg)


def test_fusing_two_known_parallel_loops_at_the_same_point_stays_known_parallel():
    sdfg, loops = lowered(same_point)
    fuse(sdfg, *sorted(loops, key=lambda loop: loop.parent_graph.node_id(loop)))
    fused = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]
    assert len(fused) == 1 and loop_analysis.is_known_parallel(fused[0])
    n = 16
    A, B, C = np.random.rand(n), np.zeros(n), np.zeros(n)
    sdfg(A=A, B=B, C=C, N=n)
    assert np.allclose(C, (A + 1.0) * 2.0)


def test_fusing_a_read_behind_carries_a_dependence_and_drops_the_mark():
    """``C[i] = B[i - 1]`` after ``B[i] = ...``: legal to fuse, but iteration ``i`` now reads ``i - 1``'s write."""
    sdfg, loops = lowered(read_behind)
    assert all(loop_analysis.is_known_parallel(loop) for loop in loops)
    fuse(sdfg, *sorted(loops, key=lambda loop: loop.parent_graph.node_id(loop)))
    fused = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]
    assert len(fused) == 1 and fused[0].known_parallel_signature is None
    n = 16
    A, B, C = np.random.rand(n), np.zeros(n), np.zeros(n)
    sdfg(A=A, B=B, C=C, N=n)
    ref = np.zeros(n)
    ref[2:] = (A[1:-1] + 1.0) * 2.0
    assert np.allclose(C[2:], ref[2:])


def test_a_known_parallel_loop_does_not_fuse_with_a_sequential_one():
    sdfg, loops = lowered(same_point)
    first, second = sorted(loops, key=lambda loop: loop.parent_graph.node_id(loop))
    loop_analysis.forget_known_parallel(second)
    second.pinned_by = "a test pin"
    instance = LoopFusion()
    graph = first.parent_graph
    instance.setup_match(
        sdfg, graph.cfg_id, -1, {LoopFusion.first: graph.node_id(first), LoopFusion.second: graph.node_id(second)}, 0
    )
    instance.defer_doall = False
    assert not instance.can_be_applied(graph, 0, sdfg)


def test_a_known_parallel_loop_fuses_with_a_provably_parallel_one_which_becomes_known_parallel():
    """True with False: the False loop is proven parallel, so it is marked known-parallel and the pair fuses as two
    known-parallel loops."""
    sdfg, loops = lowered(same_point)
    first, second = sorted(loops, key=lambda loop: loop.parent_graph.node_id(loop))
    loop_analysis.forget_known_parallel(second)
    fuse(sdfg, first, second)
    fused = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]
    assert len(fused) == 1 and loop_analysis.is_known_parallel(fused[0])


def test_mixing_is_allowed_when_the_option_is_off():
    sdfg, loops = lowered(same_point)
    first, second = sorted(loops, key=lambda loop: loop.parent_graph.node_id(loop))
    loop_analysis.forget_known_parallel(second)
    second.pinned_by = "a test pin"
    instance = LoopFusion()
    instance.dont_mix_known_parallel = False
    graph = first.parent_graph
    instance.setup_match(
        sdfg, graph.cfg_id, -1, {LoopFusion.first: graph.node_id(first), LoopFusion.second: graph.node_id(second)}, 0
    )
    instance.defer_doall = False
    assert instance.can_be_applied(graph, 0, sdfg)
    instance.apply(graph, sdfg)
    fused = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]
    assert len(fused) == 1 and fused[0].known_parallel_signature is None


def test_adjacent_halves_fuse_side_by_side_once_normalized_and_stay_known_parallel():
    """``[0, N)`` and ``[N, 2N)`` of ``A[i + N] = A[i] + 1``: concatenated, iteration ``i + N`` reads iteration ``i``'s
    write; normalized to ``[0, N)`` and fused side by side, each iteration reads only its own."""
    sdfg, loops = lowered(shifted_halves)
    NormalizeIterationDomains().apply_pass(sdfg, {})
    loops = sorted(loops, key=lambda loop: loop.parent_graph.node_id(loop))
    fuse(sdfg, *loops)
    fused = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]
    assert len(fused) == 1 and loop_analysis.is_known_parallel(fused[0])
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


def test_a_marked_loop_whose_index_assignment_changes_drops_the_mark():
    """``a[k]`` widens over the body symbol ``k`` in the signature, so the assignment's value must carry the mark:
    ``k = i`` reads this iteration's element, ``k = i - 1`` the previous iteration's store."""
    sdfg, loop = index_assignment_loop("i")
    assert LoopToMap.can_be_applied_to(sdfg, loop=loop)
    loop_analysis.mark_known_parallel(loop)
    assert loop_analysis.is_known_parallel(loop)
    for edge in loop.all_interstate_edges():
        if "k" in edge.data.assignments:
            edge.data.assignments["k"] = "i - 1"
    assert not loop_analysis.is_known_parallel(loop)
    assert not LoopToMap.can_be_applied_to(sdfg, loop=loop)


@dace.program
def carrying_transient(out: dace.float64[N], x: dace.float64[N]):
    tmp = dace.define_local([1], dace.float64)
    tmp[0] = 0.0
    for i in range(N):
        tmp[0] = tmp[0] + x[i]
        out[i] = tmp[0]


def test_a_marked_loop_carrying_a_transient_still_refuses_the_lift():
    """The signature covers non-transient accesses only, so a body rewritten to accumulate through a transient
    keeps the mark of the loop it came from; the probe re-derives the carry and refuses."""
    sdfg = carrying_transient.to_sdfg(simplify=True)
    (loop,) = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]
    assert not LoopToMap.can_be_applied_to(sdfg, loop=loop)
    loop_analysis.mark_known_parallel(loop)
    assert loop_analysis.is_known_parallel(loop)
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
    propagated bounding memlets -- and so its signature -- as they were, as a rewrite of the nested body before
    propagation would."""
    for state in inner.states():
        for edge in state.edges():
            if which == "read" and isinstance(edge.src, nodes.AccessNode) and edge.data.data == "a":
                edge.data.subset = Range.from_string(subset)
                return
            if which == "write" and isinstance(edge.src, nodes.Tasklet) and edge.data.data == "a":
                edge.data.subset = Range.from_string(subset)
                return
    raise AssertionError(f"no nested {which} edge on a")


def test_a_marked_loop_whose_nested_read_moves_still_refuses_the_lift():
    """``a[i]`` read become ``a[i - 1]`` inside the nested body: the signature digests only the bounding ``a[i]``,
    so the mark survives, but the probe re-derives the nested accesses and refuses -- iteration ``i`` reads the
    store of iteration ``i - 1``."""
    sdfg, loop, inner = nested_sdfg_loop()
    assert LoopToMap.can_be_applied_to(sdfg, loop=loop)
    loop_analysis.mark_known_parallel(loop)
    move_nested_access(inner, "read", "i - 1")
    assert loop_analysis.is_known_parallel(loop)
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


def test_a_marked_loop_whose_nested_write_moves_still_refuses_the_lift():
    """The write moved to ``a[i - 1]`` under a bounding ``a[i]`` write: iteration ``i`` stores where iteration
    ``i - 1`` reads its own element, so the lift is refused though the signature is unchanged."""
    sdfg, loop, inner = nested_sdfg_loop()
    assert LoopToMap.can_be_applied_to(sdfg, loop=loop)
    loop_analysis.mark_known_parallel(loop)
    move_nested_access(inner, "write", "i - 1")
    assert loop_analysis.is_known_parallel(loop)
    assert not LoopToMap.can_be_applied_to(sdfg, loop=loop)


def test_a_loop_with_a_zero_step_is_never_mapped():
    """``i = i + 0`` has no direction: a stride-0 map range is meaningless (and the lift's last-iteration
    arithmetic divides by the step), so the probe refuses it marked or not and ``ParallelizeLoops`` leaves it."""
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
    loop_analysis.mark_known_parallel(loop)
    assert not LoopToMap.can_be_applied_to(sdfg, loop=loop)
    ParallelizeLoops().apply_pass(sdfg, {})
    assert not any(isinstance(node, nodes.MapEntry) for node, unused in sdfg.all_nodes_recursive())


if __name__ == "__main__":
    test_a_lowered_map_is_known_parallel_and_lifts_without_a_dependence_test()
    test_a_known_parallel_loop_over_a_small_symbol_is_still_mapped()
    test_a_rewritten_body_keeps_the_conflict_free_writes_and_a_new_header_drops_both_marks()
    test_the_known_parallel_mark_is_an_analysis_cache_not_ir()
    test_fusing_two_known_parallel_loops_at_the_same_point_stays_known_parallel()
    test_fusing_a_read_behind_carries_a_dependence_and_drops_the_mark()
    test_a_known_parallel_loop_does_not_fuse_with_a_sequential_one()
    test_a_known_parallel_loop_fuses_with_a_provably_parallel_one_which_becomes_known_parallel()
    test_mixing_is_allowed_when_the_option_is_off()
    test_adjacent_halves_fuse_side_by_side_once_normalized_and_stay_known_parallel()
    test_a_marked_loop_whose_index_assignment_changes_drops_the_mark()
    test_a_marked_loop_carrying_a_transient_still_refuses_the_lift()
    test_a_marked_loop_whose_nested_read_moves_still_refuses_the_lift()
    test_a_marked_loop_whose_nested_write_moves_still_refuses_the_lift()
    test_a_loop_with_a_zero_step_is_never_mapped()
