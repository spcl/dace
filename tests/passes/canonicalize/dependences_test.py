# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for the shared dependence analysis (canonicalize.dependences).

Each member family contributes the programs its passes were written for (copied from the
member test files, which keep passing unchanged): loop_distribution (nest granularity),
split_statements_ordered (statement order), fuse_loops (same-range siblings),
fuse_maps_at_shared_axes (shared axes) and mapreduce (map then reduce). Every test builds
the SDFG with the same ``to_sdfg(simplify=True)`` prefix the member tests use, calls
``dependences`` and asserts the dependence the member acts on. Hand-built SDFGs cover what
no member program shows alone: the WCR read, the ordering edge and the symbol chain.
"""

import dace
from dace.sdfg import nodes
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import LoopRegion, SDFGState
from dace.transformation.passes.canonicalize.dependences import (
    Dependence,
    DepKind,
    Statement,
    components,
    dependences,
)

N = dace.symbol("N")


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


def zero(deps: list[Dependence]) -> list[Dependence]:
    """Dependences with a known all-zero distance: the same-iteration hand-offs."""
    return [dep for dep in deps if dep.distance is not None and all(part == 0 for part in dep.distance)]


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


# Corpus nests, copied from tests/passes/canonicalize/loop_distribution_test.py.


@dace.program
def backward_carried(x: dace.float64[N, N], t: dace.float64[N, N], b: dace.float64[N, N]):
    for i in range(1, N):
        for j in range(N):
            t[j, i] = x[j, i - 1] * 2.0
        for j in range(N):
            x[j, i] = b[j, i] + 1.0


@dace.program
def ascending_then_descending_index(p: dace.float64[N, N], a: dace.float64[N, N], b: dace.float64[N, N]):
    for i in range(N):
        for j in range(1, N - 1):
            p[i, j] = a[i, j] + 1.0
        for k in range(N - 2):
            b[i, k] = p[i, N - 3 - k] + 1.0


@dace.program
def range_footprint(x: dace.float64[N, N], t: dace.float64[N], b: dace.float64[N, N]):
    for i in range(N):
        x[:, i] = b[:, i] * 2.0
        for j in range(N):
            t[i] = t[i] + x[j, i]


@dace.program
def per_iteration_producer(x: dace.float64[N, N], t: dace.float64[N, N], b: dace.float64[N, N]):
    for i in range(N):
        for j in range(N):
            x[j, i] = b[j, i] + 1.0
        for j in range(N):
            t[j, i] = x[j, i] * 2.0


@dace.program
def chain_plus_independent(
    p: dace.float64[N, N], q: dace.float64[N, N], r: dace.float64[N, N], s: dace.float64[N, N], a: dace.float64[N, N]
):
    for i in range(N):
        for j in range(N):
            s[j, i] = a[j, i] * 4.0
        for j in range(N):
            p[j, i] = a[j, i] + 1.0
        for j in range(N):
            q[j, i] = p[j, i] * 2.0
        for j in range(N):
            r[j, i] = q[j, i] + 3.0


@dace.program
def straddled_component(x: dace.float64[N, N], t: dace.float64[N, N], s: dace.float64[N, N], a: dace.float64[N, N]):
    for i in range(1, N):
        for j in range(N):
            t[j, i] = x[j, i - 1] * 2.0
        for j in range(N):
            s[j, i] = a[j, i] * 4.0
        for j in range(N):
            x[j, i] = a[j, i] + 1.0


def test_backward_cross_child_read_is_a_nonzero_anti():
    """The fused reader sees the column the sibling writes one iteration later: ANTI, not zero."""
    sdfg = backward_carried.to_sdfg(simplify=True)
    statements, deps = dependences(top_loop(sdfg), ("i",))
    assert len(statements) == 2
    matches = find_deps(statements, deps, "x", DepKind.ANTI)
    assert len(matches) == 1
    assert matches[0].distance is not None and all(part != 0 for part in matches[0].distance)


def test_per_iteration_producer_consumer_is_a_zero_flow():
    """Both sides pin the parent index, so each iteration owns its column: FLOW, distance 0."""
    sdfg = per_iteration_producer.to_sdfg(simplify=True)
    statements, deps = dependences(top_loop(sdfg), ("i",))
    assert len(statements) == 2
    matches = find_deps(statements, deps, "x", DepKind.FLOW)
    assert len(matches) == 1
    assert matches[0].distance is not None and all(part == 0 for part in matches[0].distance)


def test_descending_consumer_of_ascending_producer_is_a_zero_flow():
    """The backward sweep reads the forward sweep's row in the same outer iteration: FLOW 0, split."""
    sdfg = ascending_then_descending_index.to_sdfg(simplify=True)
    statements, deps = dependences(top_loop(sdfg), ("i",))
    assert len(statements) == 2
    matches = [dep for dep in find_deps(statements, deps, "p", DepKind.FLOW) if (dep.src, dep.dst) == (0, 1)]
    assert len(matches) == 1
    assert matches[0].distance is not None and all(part == 0 for part in matches[0].distance)
    assert components(statements, deps) == [[0], [1]]


def test_range_footprint_is_an_unknown_flow():
    """A child writing a whole slice per iteration cannot be pinned: FLOW, distance unknown."""
    sdfg = range_footprint.to_sdfg(simplify=True)
    statements, deps = dependences(top_loop(sdfg), ("i",))
    assert len(statements) == 2
    matches = find_deps(statements, deps, "x", DepKind.FLOW)
    assert len(matches) == 1
    assert matches[0].distance is None


def test_four_children_link_only_along_the_chain():
    """Four components: the independent first child touches no dependence, the chain links."""
    sdfg = chain_plus_independent.to_sdfg(simplify=True)
    statements, deps = dependences(top_loop(sdfg), ("i",))
    assert len(statements) == 4
    for name in ("p", "q"):
        matches = find_deps(statements, deps, name, DepKind.FLOW)
        assert len(matches) == 1
        assert matches[0].distance is not None and all(part == 0 for part in matches[0].distance)
    assert find_deps(statements, deps, "s", DepKind.FLOW) == []
    assert find_deps(statements, deps, "s", DepKind.ANTI) == []
    assert find_deps(statements, deps, "s", DepKind.OUTPUT) == []
    assert find_deps(statements, deps, "r", DepKind.FLOW) == []
    assert find_deps(statements, deps, "r", DepKind.ANTI) == []


def test_component_straddling_an_independent_sibling():
    """The first and third children share one dependence across the independent middle child."""
    sdfg = straddled_component.to_sdfg(simplify=True)
    statements, deps = dependences(top_loop(sdfg), ("i",))
    assert len(statements) == 3
    matches = find_deps(statements, deps, "x", DepKind.ANTI)
    assert [(match.src, match.dst) for match in matches] == [(0, 2)]
    assert matches[0].distance is not None and all(part != 0 for part in matches[0].distance)
    assert find_deps(statements, deps, "s", DepKind.FLOW) == []
    assert find_deps(statements, deps, "s", DepKind.ANTI) == []


# Statement pairs, copied from tests/passes/canonicalize/split_statements_ordered_test.py.


@dace.program
def read_ahead(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N]):
    for i in range(N - 1):
        a[i] = a[i] * c[i]
        b[i] = b[i] + a[i + 1] * d[i]


@dace.program
def same_index(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N]):
    for i in range(1, N):
        a[i] = a[i] + c[i] * d[i]
        b[i] = b[i - 1] + a[i] + d[i]


@dace.program
def pulls_both_ways(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in range(1, N - 1):
        a[i] = a[i] * c[i] + b[i + 1]
        b[i] = b[i] * c[i] + a[i + 1]


@dace.program
def carried_scalar(a: dace.float64[N], b: dace.float64[N]):
    s = 0.0
    for i in range(N):
        s = s + a[i]
        b[i] = s


def test_read_ahead_flow_is_negative():
    """The reader wants the element the writer produces one iteration later: FLOW, distance -1."""
    sdfg = read_ahead.to_sdfg(simplify=True)
    statements, deps = dependences(only_compute_state(top_loop(sdfg)), ("i",))
    matches = find_deps(statements, deps, "a", DepKind.FLOW)
    assert len(matches) == 1
    assert matches[0].distance is not None and len(matches[0].distance) == 1
    assert matches[0].distance[0] == -1


def test_same_index_flow_is_zero_and_carry_is_nonzero():
    """Same-index hand-off is FLOW 0; the prefix sum inside the consumer is a nonzero self carry."""
    sdfg = same_index.to_sdfg(simplify=True)
    statements, deps = dependences(only_compute_state(top_loop(sdfg)), ("i",))
    matches = find_deps(statements, deps, "a", DepKind.FLOW)
    assert len(matches) == 1
    assert matches[0].distance is not None and all(part == 0 for part in matches[0].distance)
    carries = find_deps(statements, deps, "b", DepKind.ANTI)
    assert len(carries) == 1
    assert carries[0].distance is not None and all(part != 0 for part in carries[0].distance)


def test_contradictory_directions_stay_together():
    """Each statement reads ahead of the other's write: both directions are nonzero."""
    sdfg = pulls_both_ways.to_sdfg(simplify=True)
    statements, deps = dependences(only_compute_state(top_loop(sdfg)), ("i",))
    flows = find_deps(statements, deps, "a", DepKind.FLOW)
    assert len(flows) == 1
    assert len(nonzero(flows)) == 1
    antis = find_deps(statements, deps, "b", DepKind.ANTI)
    assert len(nonzero(antis)) == 1


def test_carried_scalar_is_unknown():
    """A scalar every iteration rewrites has no iteration to pin the hand-off to: unknown."""
    sdfg = carried_scalar.to_sdfg(simplify=True)
    statements, deps = dependences(only_compute_state(top_loop(sdfg)), ("i",))
    matches = find_deps(statements, deps, "s", DepKind.FLOW)
    assert len(matches) == 1
    assert matches[0].distance is None


# Sibling loops, copied from tests/passes/canonicalize/fuse_loops_test.py.


@dace.program
def fuse_ok(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in range(1, N):
        a[i] = a[i - 1] + c[i]
    for i in range(1, N):
        b[i] = b[i - 1] + a[i]


@dace.program
def refuse_fwd(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in range(1, N - 1):
        a[i] = a[i - 1] + c[i]
    for i in range(1, N - 1):
        b[i] = b[i - 1] + a[i + 1]


@dace.program
def refuse_anti(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in range(1, N):
        b[i] = b[i - 1] + a[i - 1]
    for i in range(1, N):
        a[i] = a[i - 1] + c[i]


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


def test_fusable_pair_has_a_zero_flow_and_two_carries():
    """The consumer reads what the producer just wrote (FLOW 0); each loop carries itself."""
    sdfg = fuse_ok.to_sdfg(simplify=True)
    statements, deps, first, second = loop_pair(sdfg)
    matches = [dep for dep in find_deps(statements, deps, "a", DepKind.FLOW) if (dep.src, dep.dst) == (first, second)]
    assert len(matches) == 1
    assert matches[0].distance is not None and all(part == 0 for part in matches[0].distance)
    for loop in (first, second):
        own = [dep for dep in deps if dep.src == loop and dep.dst == loop and dep.kind == DepKind.FLOW]
        assert len(nonzero(own)) == 1


def test_read_ahead_flow_blocks_fusion():
    """The consumer reads an element the producer writes one iteration later: FLOW, nonzero."""
    sdfg = refuse_fwd.to_sdfg(simplify=True)
    statements, deps, first, second = loop_pair(sdfg)
    matches = [dep for dep in find_deps(statements, deps, "a", DepKind.FLOW) if (dep.src, dep.dst) == (first, second)]
    assert len(matches) == 1
    assert matches[0].distance is not None and all(part != 0 for part in matches[0].distance)


def test_read_behind_anti_blocks_fusion():
    """The first loop reads what the second overwrites earlier in the sweep: ANTI, nonzero."""
    sdfg = refuse_anti.to_sdfg(simplify=True)
    statements, deps, first, second = loop_pair(sdfg)
    matches = [dep for dep in find_deps(statements, deps, "a", DepKind.ANTI) if (dep.src, dep.dst) == (first, second)]
    assert len(matches) == 1
    assert matches[0].distance is not None and all(part != 0 for part in matches[0].distance)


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
    state.add_edge(tmp, None, red, None, dace.Memlet("tmp[0:N]"))
    state.add_edge(red, None, state.add_write("out"), None, dace.Memlet("out[0]"))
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
    sdfg = chain_plus_independent.to_sdfg(simplify=True)
    first = dependences(top_loop(sdfg), ("i",))
    second = dependences(top_loop(sdfg), ("i",))
    assert [(statement.node, statement.reads, statement.writes) for statement in first[0]] == [
        (statement.node, statement.reads, statement.writes) for statement in second[0]
    ]
    assert first[1] == second[1]


if __name__ == "__main__":
    test_backward_cross_child_read_is_a_nonzero_anti()
    test_per_iteration_producer_consumer_is_a_zero_flow()
    test_descending_consumer_of_ascending_producer_is_a_zero_flow()
    test_range_footprint_is_an_unknown_flow()
    test_four_children_link_only_along_the_chain()
    test_component_straddling_an_independent_sibling()
    test_read_ahead_flow_is_negative()
    test_same_index_flow_is_zero_and_carry_is_nonzero()
    test_contradictory_directions_stay_together()
    test_carried_scalar_is_unknown()
    test_doall_pair_has_no_cross_or_carried_dependences()
    test_fusable_pair_has_a_zero_flow_and_two_carries()
    test_read_ahead_flow_blocks_fusion()
    test_read_behind_anti_blocks_fusion()
    test_different_ranges_still_share_a_zero_flow()
    test_producer_consumer_over_a_shared_axis_is_a_zero_flow()
    test_shifted_consumer_read_is_a_nonzero_flow()
    test_map_then_reduce_is_a_flow_with_unknown_distance()
    test_wcr_counts_as_a_read_and_a_write()
    test_ordering_edges_carry_no_dependence()
    test_symbol_assignment_couples_the_reader_to_the_charged_block()
    test_interstate_array_read_is_kept_when_block_also_writes_via_memlet()
    test_dependences_are_deterministic()
    print("dependences tests ok")
