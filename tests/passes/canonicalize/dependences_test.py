# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for the shared dependence analysis (canonicalize.dependences).

Programs whose dependence facts no pass-level test pins (the descending sweep, the doall pair, a flow
between loops over different ranges, shared map axes, map then reduce) are asserted here at the
dependence level. A program whose dependence only matters through one pass decision is tested by that
pass's test file (loop_distribution, split_statements_ordered, fuse_loops). Hand-built SDFGs cover what
no member program shows alone: the WCR read, the ordering edge and the symbol chain.
"""

import dace
from dace import subsets
from dace.sdfg import nodes
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import LoopRegion, SDFGState
from dace.transformation.passes.canonicalize.dependences import (
    Dependence,
    DepKind,
    Statement,
    components,
    compute_statements,
    nested_loop_carried_buffers,
    pair_distance,
    region_setup,
    statement_dependences,
    statement_scope_params,
    subsets_may_overlap,
)

N = dace.symbol("N")


def dependences(body, axes):
    if isinstance(body, SDFGState):
        statements = compute_statements(body)
        scope_params = statement_scope_params(body, statements)
        smt = None
        state_params = {name for params in scope_params for name in params}
        bound = set(axes) | state_params
        params_of = [set(params) for params in scope_params]
    else:
        statements, params_of, bound, smt = region_setup(body, axes)
    return statements, statement_dependences(statements, axes, params_of, bound, smt)


def written_names(statement: Statement) -> set[str]:
    """Containers ``statement`` writes."""
    return {name for name, subset in statement.writes}


def read_names(statement: Statement) -> set[str]:
    """Containers ``statement`` reads."""
    return {name for name, subset in statement.reads}


def find_deps(statements: list[Statement], deps: list[Dependence], name: str, kind: DepKind) -> list[Dependence]:
    """The ``kind`` dependences on ``name`` between the statements that touch it."""
    matches: list[Dependence] = []
    for dep in deps:
        if dep.kind != kind:
            continue
        if (
            kind == DepKind.FLOW
            and name in written_names(statements[dep.src])
            and name in read_names(statements[dep.dst])
        ):
            matches.append(dep)
        elif (
            kind == DepKind.ANTI
            and name in read_names(statements[dep.src])
            and name in written_names(statements[dep.dst])
        ):
            matches.append(dep)
        elif (
            kind == DepKind.OUTPUT
            and name in written_names(statements[dep.src])
            and name in written_names(statements[dep.dst])
        ):
            matches.append(dep)
    return matches


def nonzero(deps: list[Dependence]) -> list[Dependence]:
    """Dependences with a known nonzero distance: the ones that block reordering."""
    return [dep for dep in deps if dep.distance is not None and any(part != 0 for part in dep.distance)]


def only_compute_state(loop: LoopRegion) -> SDFGState:
    """The loop body's single non-empty state (all fixtures here have exactly one)."""
    states = [block for block in loop.states() if block.nodes()]
    assert len(states) == 1
    return states[0]


def top_loop(sdfg: dace.SDFG) -> LoopRegion:
    """The single top-level loop (all region fixtures here have exactly one)."""
    loops = [block for block in sdfg.nodes() if isinstance(block, LoopRegion)]
    assert len(loops) == 1
    return loops[0]


# A forward sweep feeding a backward sweep in the same outer iteration.


@dace.program
def ascending_then_descending_index(p: dace.float64[N, N], a: dace.float64[N, N], b: dace.float64[N, N]):
    for i in range(N):
        for j in range(1, N - 1):
            p[i, j] = a[i, j] + 1.0
        for k in range(N - 2):
            b[i, k] = p[i, N - 3 - k] + 1.0


def test_descending_consumer_of_ascending_producer_is_a_zero_flow():
    """The backward sweep reads the forward sweep's row in the same outer iteration: FLOW 0, split."""
    sdfg = ascending_then_descending_index.to_sdfg(simplify=True)
    statements, deps = dependences(top_loop(sdfg), ("i",))
    assert len(statements) == 2
    matches = [dep for dep in find_deps(statements, deps, "p", DepKind.FLOW) if (dep.src, dep.dst) == (0, 1)]
    assert len(matches) == 1
    assert matches[0].distance is not None and all(part == 0 for part in matches[0].distance)
    assert components(statements, deps) == [[0], [1]]


# Sibling loops, copied from tests/passes/canonicalize/fuse_loops_test.py.


@dace.program
def doall_pair(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N]):
    for i in range(N):
        b[i] = a[i] * c[i]
    for i in range(N):
        d[i] = a[i] + c[i]


@dace.program
def diff_range(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in range(1, N):
        a[i] = a[i - 1] + c[i]
    for i in range(2, N):
        b[i] = b[i - 1] + a[i]


def loop_pair(sdfg: dace.SDFG) -> tuple[list[Statement], list[Dependence], int, int]:
    """The statements, dependences and indices of the two top-level loops."""
    statements, deps = dependences(sdfg, ("i",))
    loops = [index for index, statement in enumerate(statements) if isinstance(statement.node, LoopRegion)]
    assert len(loops) == 2
    return statements, deps, loops[0], loops[1]


def test_doall_pair_has_no_cross_or_carried_dependences():
    """Two independently parallel loops share only reads and carry nothing across iterations.

    Same-iteration scalar plumbing inside each loop reports an unknown self dependence (it is
    not a carry, but telling the two apart is the forwarding analysis's job, not this
    one's); what matters here is that nothing crosses between the loops and nothing carries.
    """
    sdfg = doall_pair.to_sdfg(simplify=True)
    statements, deps = dependences(sdfg, ("i",))
    assert [dep for dep in deps if dep.src != dep.dst] == []
    assert nonzero(deps) == []


def test_different_ranges_still_share_a_zero_flow():
    """Range equality is the fusion pass's refusal, not the analysis's: the flow itself is 0."""
    sdfg = diff_range.to_sdfg(simplify=True)
    statements, deps, first, second = loop_pair(sdfg)
    matches = [dep for dep in find_deps(statements, deps, "a", DepKind.FLOW) if (dep.src, dep.dst) == (first, second)]
    assert len(matches) == 1
    assert matches[0].distance is not None and all(part == 0 for part in matches[0].distance)


# Shared axes, copied from tests/passes/canonicalize/fuse_maps_at_shared_axes_test.py.


@dace.program
def row_then_columns(A: dace.float64[N, 8], B: dace.float64[N]):
    T = dace.define_local((N, 8), dtype=dace.float64)
    for i, k in dace.map[0:N, 0:8]:
        T[i, k] = A[i, k] * 2.0
    for j in dace.map[0:N]:
        B[j] = T[j, 4] + T[j, 7]


@dace.program
def next_row(A: dace.float64[N, 8], B: dace.float64[N]):
    T = dace.define_local((N, 8), dtype=dace.float64)
    for k, i in dace.map[0:8, 0:N]:
        T[i, k] = A[i, k] * 2.0
    for j in dace.map[0 : N - 1]:
        B[j] = T[j + 1, 4]


def map_state(sdfg: dace.SDFG) -> SDFGState:
    """The single state holding the producer and consumer maps."""
    states = [state for state in sdfg.states() if sum(isinstance(node, nodes.MapEntry) for node in state.nodes()) >= 2]
    assert len(states) == 1
    return states[0]


def test_producer_consumer_over_a_shared_axis_is_a_zero_flow():
    """The consumer reads the row the producer writes in the same iteration: FLOW 0."""
    sdfg = row_then_columns.to_sdfg(simplify=True)
    statements, deps = dependences(map_state(sdfg), ("i",))
    assert len(statements) == 2
    matches = find_deps(statements, deps, "T", DepKind.FLOW)
    assert len(matches) == 1
    assert (matches[0].src, matches[0].dst) == (0, 1)
    assert matches[0].distance is not None and all(part == 0 for part in matches[0].distance)


def test_shifted_consumer_read_is_a_nonzero_flow():
    """The consumer reads the next iteration's row: FLOW, nonzero, so no fused iteration holds it."""
    sdfg = next_row.to_sdfg(simplify=True)
    statements, deps = dependences(map_state(sdfg), ("i",))
    assert len(statements) == 2
    matches = find_deps(statements, deps, "T", DepKind.FLOW)
    assert len(matches) == 1
    assert (matches[0].src, matches[0].dst) == (0, 1)
    assert matches[0].distance is not None and all(part != 0 for part in matches[0].distance)


# Hand-built shapes no member program shows alone.


def build_map_then_reduce() -> dace.SDFG:
    """A map producing ``tmp`` and a reduction consuming it over a range."""
    sdfg = dace.SDFG("map_then_reduce")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", (N,), dace.float64)
    sdfg.add_array("out", (1,), dace.float64)
    sdfg.add_transient("tmp", (N,), dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("prod", {"i": "0:N"})
    square = state.add_tasklet("square", {"x"}, {"y"}, "y = x * x")
    state.add_memlet_path(state.add_read("a"), entry, square, dst_conn="x", memlet=dace.Memlet("a[i]"))
    tmp = state.add_access("tmp")
    state.add_memlet_path(square, exit_node, tmp, src_conn="y", memlet=dace.Memlet("tmp[i]"))
    red = state.add_reduce("lambda x, y: x + y", None, identity=0)
    state.add_edge(tmp, None, red, "_in", dace.Memlet("tmp[0:N]"))
    state.add_edge(red, "_out", state.add_write("out"), None, dace.Memlet("out[0]"))
    sdfg.validate()
    return sdfg


def test_map_then_reduce_is_a_flow_with_unknown_distance():
    """The reduction reads the whole produced range, so the hand-off has no single distance."""
    sdfg = build_map_then_reduce()
    (state,) = sdfg.states()
    statements, deps = dependences(state, ("i",))
    assert len(statements) == 2
    matches = find_deps(statements, deps, "tmp", DepKind.FLOW)
    assert len(matches) == 1
    assert (matches[0].src, matches[0].dst) == (0, 1)
    assert matches[0].distance is None


def build_wcr_map() -> dace.SDFG:
    """A map accumulating into ``acc`` through a write-conflict resolution."""
    sdfg = dace.SDFG("wcr_map")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", (N,), dace.float64)
    sdfg.add_array("acc", (N,), dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("accum", {"i": "0:N"})
    add = state.add_tasklet("add", {"x"}, {"o"}, "o = x")
    state.add_memlet_path(state.add_read("a"), entry, add, dst_conn="x", memlet=dace.Memlet("a[i]"))
    acc = state.add_access("acc")
    state.add_memlet_path(add, exit_node, acc, src_conn="o", memlet=dace.Memlet("acc[i]", wcr="lambda a, b: a + b"))
    sdfg.validate()
    return sdfg


def test_wcr_counts_as_a_read_and_a_write():
    """A WCR reads its destination: the accumulating scope carries itself with distance 0."""
    sdfg = build_wcr_map()
    (state,) = sdfg.states()
    statements, deps = dependences(state, ("i",))
    assert len(statements) == 1
    assert "acc" in read_names(statements[0]) and "acc" in written_names(statements[0])
    matches = find_deps(statements, deps, "acc", DepKind.FLOW)
    assert len(matches) == 1
    assert (matches[0].src, matches[0].dst) == (0, 0)
    assert matches[0].distance is not None and all(part == 0 for part in matches[0].distance)


def build_unordered_pair() -> dace.SDFG:
    """Two tasklets writing different arrays, ordered only by an empty memlet."""
    sdfg = dace.SDFG("unordered_pair")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", (N,), dace.float64)
    sdfg.add_array("b", (N,), dace.float64)
    state = sdfg.add_state()
    first = state.add_tasklet("one", {}, {"o"}, "o = 1.0")
    second = state.add_tasklet("two", {}, {"o"}, "o = 2.0")
    state.add_edge(first, "o", state.add_write("a"), None, dace.Memlet("a[0]"))
    state.add_edge(second, "o", state.add_write("b"), None, dace.Memlet("b[0]"))
    state.add_nedge(first, second, dace.Memlet())
    sdfg.validate()
    return sdfg


def test_ordering_edges_carry_no_dependence():
    """Empty memlets order without data: two disjoint writes stay independent."""
    sdfg = build_unordered_pair()
    (state,) = sdfg.states()
    statements, deps = dependences(state, ())
    assert len(statements) == 2
    assert deps == []


def build_symbol_chain() -> dace.SDFG:
    """Three states where the middle one is charged with ``k`` from its entering edge."""
    sdfg = dace.SDFG("symbol_chain")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", (N,), dace.float64)
    sdfg.add_array("b", (N,), dace.float64)
    sdfg.add_symbol("k", dace.int64)
    loop = LoopRegion("chain", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    first = loop.add_state("s0", is_start_block=True)
    second = loop.add_state("s1")
    third = loop.add_state("s2")
    tasklet = first.add_tasklet("w0", {}, {"o"}, "o = 1.0")
    first.add_edge(tasklet, "o", first.add_write("a"), None, dace.Memlet("a[i]"))
    tasklet = second.add_tasklet("w1", {}, {"o"}, "o = 2.0")
    second.add_edge(tasklet, "o", second.add_write("a"), None, dace.Memlet("a[i]"))
    tasklet = third.add_tasklet("r2", {}, {"o"}, "o = k + 1.0")
    third.add_edge(tasklet, "o", third.add_write("b"), None, dace.Memlet("b[i]"))
    loop.add_edge(first, second, InterstateEdge(assignments={"k": "i"}))
    loop.add_edge(second, third, InterstateEdge())
    sdfg.validate()
    return sdfg


def test_symbol_assignment_couples_the_reader_to_the_charged_block():
    """The edge assigning ``k`` charges its destination, which the later reader depends on."""
    sdfg = build_symbol_chain()
    (loop,) = [block for block in sdfg.nodes() if isinstance(block, LoopRegion)]
    statements, deps = dependences(loop, ("i",))
    assert len(statements) == 3
    matches = find_deps(statements, deps, "k", DepKind.FLOW)
    assert [(match.src, match.dst) for match in matches] == [(1, 2)]
    assert matches[0].distance is None


def test_interstate_array_read_is_kept_when_block_also_writes_via_memlet() -> None:
    """A block that writes ``zmin`` via a memlet and reads ``zmin`` via an interstate edge must report the read."""
    sdfg = dace.SDFG("interstate_read_with_memlet_write")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("zmin_val", dace.float64)
    sdfg.add_array("zmin", (N,), dace.float64)
    outer = LoopRegion("outer", "m < 5", "m", "m = 0", "m = m + 1")
    sdfg.add_node(outer, is_start_block=True)
    init_loop = LoopRegion("init", "k0 < N", "k0", "k0 = 0", "k0 = k0 + 1")
    outer.add_node(init_loop, is_start_block=True)
    s_init = init_loop.add_state("s_init", is_start_block=True)
    t_init = s_init.add_tasklet("t_init", {}, {"o"}, "o = 1e32")
    s_init.add_edge(t_init, "o", s_init.add_write("zmin"), None, dace.Memlet("zmin[k0]"))

    upd_loop = LoopRegion("upd", "k1 < N", "k1", "k1 = 0", "k1 = k1 + 1")
    outer.add_node(upd_loop)
    s_read = upd_loop.add_state("s_read", is_start_block=True)
    s_write = upd_loop.add_state("s_write")
    upd_loop.add_edge(s_read, s_write, InterstateEdge(assignments={"zmin_val": "zmin[k1]"}))
    t_upd = s_write.add_tasklet("t_upd", {}, {"o"}, "o = zmin_val + 1.0")
    s_write.add_edge(t_upd, "o", s_write.add_write("zmin"), None, dace.Memlet("zmin[k1]"))
    outer.add_edge(init_loop, upd_loop, InterstateEdge())
    sdfg.validate()

    statements, deps = dependences(outer, ("m",))
    assert "zmin" in read_names(statements[1])
    assert find_deps(statements, deps, "zmin", DepKind.FLOW)
    assert components(statements, deps) == [[0, 1]]


def test_dependences_are_deterministic():
    """The same body reports the same statements and dependences on every run."""
    sdfg = ascending_then_descending_index.to_sdfg(simplify=True)
    first = dependences(top_loop(sdfg), ("i",))
    second = dependences(top_loop(sdfg), ("i",))
    assert [(statement.node, statement.reads, statement.writes) for statement in first[0]] == [
        (statement.node, statement.reads, statement.writes) for statement in second[0]
    ]
    assert first[1] == second[1]


K = dace.symbol("K")


@dace.program
def guarded_slot_then_symbolic_read(a: dace.float64[N], b: dace.float64[N], x: dace.float64[4], f: dace.int64):
    for i in range(N):
        if f != 0 and K == 2:
            x[1] = a[i] * 0.002
        b[i] = a[i] * x[K - 1]


def test_a_slot_and_a_symbolic_index_that_may_meet_stay_one_component():
    """``x[1]`` and ``x[K - 1]`` meet at ``K = 2``: ``2 - K`` is no proof of disjointness, so the store and the read
    stay in one loop (distributing them made every iteration read the last iteration's ``x[1]``, race_free_forms)."""
    sdfg = guarded_slot_then_symbolic_read.to_sdfg(simplify=True)
    loop = top_loop(sdfg)
    statements, deps = dependences(loop, (loop.loop_variable,))
    assert len(components(statements, deps)) == 1


def test_an_axis_named_in_several_dimensions_keeps_its_forced_distance():
    """``out[i, i // 2 + 1, i // 2 + 1]`` against ``out[i, i // 2 + 1, 0]``: the first dimension forces distance 0,
    which the floored dimensions cannot move, and ``i // 2 + 2`` is provably apart from ``i // 2 + 1`` there
    (canonicalize_compound_nest lost all three of its maps to unknown distances)."""
    write = subsets.Range.from_string("i, py_floor(i, 2) + 1, py_floor(i, 2) + 1")
    read = subsets.Range.from_string("i, py_floor(i, 2) + 1, 0")
    assert pair_distance(write, read, ("i",), {}, {"i"}) == (0,)
    apart = subsets.Range.from_string("i, py_floor(i, 2) + 1, py_floor(i, 2) + 2")
    assert not subsets_may_overlap(write, apart, {"i"}, set(), None)
    assert subsets_may_overlap(write, read, {"i"}, set(), None)


def test_a_nested_while_loop_has_only_its_condition_as_bounds():
    """A while loop nested in the distributed loop has no init statement: its condition bounds it (QE vexx raised
    ``'NoneType' object has no attribute 'get_free_symbols'`` in loop distribution)."""
    sdfg = dace.SDFG("nested_while")
    sdfg.add_array("acc", [1], dace.float64)
    outer = LoopRegion("outer", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(outer, is_start_block=True)
    inner = LoopRegion("inner", "acc[0] < 10.0")
    outer.add_node(inner, is_start_block=True)
    body = inner.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("bump", {"a"}, {"b"}, "b = a + 1.0")
    body.add_edge(body.add_read("acc"), None, tasklet, "a", dace.Memlet("acc[0]"))
    body.add_edge(tasklet, "b", body.add_write("acc"), None, dace.Memlet("acc[0]"))
    assert nested_loop_carried_buffers(outer, {"acc"}) == {"acc"}


if __name__ == "__main__":
    test_descending_consumer_of_ascending_producer_is_a_zero_flow()
    test_doall_pair_has_no_cross_or_carried_dependences()
    test_different_ranges_still_share_a_zero_flow()
    test_producer_consumer_over_a_shared_axis_is_a_zero_flow()
    test_shifted_consumer_read_is_a_nonzero_flow()
    test_map_then_reduce_is_a_flow_with_unknown_distance()
    test_wcr_counts_as_a_read_and_a_write()
    test_ordering_edges_carry_no_dependence()
    test_symbol_assignment_couples_the_reader_to_the_charged_block()
    test_interstate_array_read_is_kept_when_block_also_writes_via_memlet()
    test_dependences_are_deterministic()
    test_a_slot_and_a_symbolic_index_that_may_meet_stay_one_component()
    test_an_axis_named_in_several_dimensions_keeps_its_forced_distance()
    test_a_nested_while_loop_has_only_its_condition_as_bounds()
    print("dependences tests ok")
