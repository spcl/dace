# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A buffer refilled by a loop is private to an iteration only if the iteration stored what it reads before the read."""

import types

import numpy as np
import pytest
from ordered_set import OrderedSet

import dace
from dace import nodes, subsets, symbolic
from dace.libraries.blas import Gemm
from dace.properties import CodeBlock
from dace.sdfg.propagation import propagate_memlets_sdfg
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, ReturnBlock
from dace.transformation.interstate import LoopToMap
from dace.transformation.interstate.loop_to_map import (
    NameUses,
    assigned_ahead,
    certain_sweep,
    joined,
    read_before_written,
    stored_in_edge,
)
from dace.transformation.passes.buffer_expansion import BufferExpansion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.parallelization.parallelize_loops import ParallelizeLoops
from dace.transformation.passes.undefined_stores import DropUndefinedStores

N, M = dace.symbol("N"), dace.symbol("M")
ROWS, COLUMNS = 16, 40


@dace.program
def store_under_a_varying_condition(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        if idx[i] > 15:
            row[0] = A[i, 0]
        for k in range(1, M):
            row[k] = A[i, k]
        for j in range(1, M):
            B[i, j] = row[j] + row[j - 1]


@dace.program
def store_under_a_fixed_condition(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        if N > 7:
            row[0] = A[i, idx[0]]
        for k in range(1, M):
            row[k] = A[i, k]
        for j in range(1, M):
            B[i, j] = row[j] + row[j - 1]


@dace.program
def store_and_read_under_one_condition(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        if idx[i] > 15:
            for k in range(M):
                row[k] = A[i, k]
        if idx[i] > 15:
            for j in range(1, M):
                B[i, j] = row[j] + row[j - 1]


@dace.program
def varying_trip_count(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        for k in range(idx[i]):
            row[k] = A[i, k]
        for j in range(M):
            B[i, j] = row[j]


@dace.program
def varying_trip_count_read_back(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        for k in range(idx[i]):
            row[k] = A[i, k]
        for j in range(idx[i]):
            B[i, j] = row[j]


@dace.program
def read_ahead_of_the_store_in_one_loop(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        for j in range(M):
            row[j] = A[i, j]
            B[i, j] = row[idx[j]]


@dace.program
def read_mirrored_in_one_loop(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        for j in range(M):
            row[j] = A[i, j] + idx[j]
            B[i, j] = row[M - 1 - j]


@dace.program
def whole_read_between_the_stores(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        for b in range(M):
            row[b] = A[i, b] + idx[b]
            for j in range(M):
                B[i, j] = B[i, j] + row[j] * (b + 1)


@dace.program
def recurrence(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        row[0] = A[i, 0] + idx[0]
        for k in range(1, M):
            row[k] = row[k - 1] * 0.5 + A[i, k]
        for j in range(M):
            B[i, j] = row[j]


@dace.program
def search_between_the_store_and_the_read(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        for k in range(idx[i]):
            row[k] = A[i, k] + idx[k]
        s = 0.0
        for j in range(M):
            if A[i, j] > 0.9:
                break
            s = s * 0.5 + A[i, j]
        for j in range(idx[i]):
            B[i, j] = row[j] + s


@dace.program
def search_ahead_of_the_store(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        s = 0.0
        for j in range(M):
            if A[i, j] > 0.9:
                break
            s = s * 0.5 + A[i, j]
        for k in range(idx[i]):
            row[k] = A[i, k] + idx[k]
        for j in range(idx[i]):
            B[i, j] = row[j] + s


@dace.program
def store_loop_that_may_stop(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        for k in range(M):
            if A[i, k] > 0.9:
                break
            row[k] = A[i, k] + idx[k]
        for j in range(M):
            B[i, j] = row[j]


@dace.program
def store_loop_that_may_skip(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        for k in range(M):
            if A[i, k] > 0.9:
                continue
            row[k] = A[i, k] + idx[k]
        for j in range(M):
            B[i, j] = row[j]


@dace.program
def whole_store_behind_a_break(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        for b in range(M):
            if A[i, b] > 0.5:
                break
            for k in range(M):
                row[k] = A[i, k] * b + idx[k]
        for j in range(M):
            B[i, j] = row[j]


@dace.program
def whole_store_in_varying_trips(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        for b in range(idx[i]):
            for k in range(M):
                row[k] = A[i, k] * b + idx[k]
        for j in range(M):
            B[i, j] = row[j]


@dace.program
def whole_store_in_fixed_trips(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        for b in range(idx[0]):
            for k in range(M):
                row[k] = A[i, k] * b + idx[k]
        for j in range(M):
            B[i, j] = row[j]


@dace.program
def whole_store_in_certain_trips(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        for b in range(M):
            for k in range(M):
                row[k] = A[i, k] * b + idx[k]
        for j in range(M):
            B[i, j] = row[j]


@dace.program
def stop_between_the_store_and_the_read(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        s = 1.0
        for b in range(4):
            for k in range(idx[i]):
                row[k] = A[i, k] * b + s
            if s > 3.0:
                break
            for j in range(idx[i]):
                s = s * 0.5 + row[j]
                B[i, j] = B[i, j] + row[j]


@dace.program
def stop_ahead_of_the_store_and_the_read(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        s = 1.0
        for b in range(4):
            if s > 3.0:
                break
            for k in range(idx[i]):
                row[k] = A[i, k] * b + s
            for j in range(idx[i]):
                s = s * 0.5 + row[j]
                B[i, j] = B[i, j] + row[j]


@dace.program
def store_loop_that_stops_at_one_place(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        for k in range(M):
            if idx[k] > 30:
                break
            row[k] = A[i, k]
        for j in range(M):
            B[i, j] = row[j]


@dace.program
def stop_ahead_of_the_store(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        if A[i, 0] > 0.95:
            break
        for k in range(M):
            row[k] = A[i, k] + idx[k]
        for j in range(M):
            B[i, j] = row[j]


def lifted_over_rows(sdfg: dace.SDFG) -> bool:
    """Whether a top-level map runs over the ``N`` rows."""
    return any(
        isinstance(node, nodes.MapEntry) and node.map.range.size()[0] == N
        for state in sdfg.states()
        for node in state.nodes()
    )


@pytest.mark.parametrize(
    "program, lifted",
    [
        (store_under_a_varying_condition, False),
        (store_under_a_fixed_condition, True),
        (store_and_read_under_one_condition, True),
        (varying_trip_count, False),
        (varying_trip_count_read_back, True),
        (read_ahead_of_the_store_in_one_loop, False),
        (read_mirrored_in_one_loop, False),
        (whole_read_between_the_stores, False),
        (recurrence, True),
        (search_between_the_store_and_the_read, True),
        (search_ahead_of_the_store, True),
        (store_loop_that_may_stop, False),
        (store_loop_that_may_skip, False),
        (whole_store_behind_a_break, False),
        (whole_store_in_varying_trips, False),
        (whole_store_in_fixed_trips, True),
        (whole_store_in_certain_trips, True),
        (stop_between_the_store_and_the_read, True),
        (stop_ahead_of_the_store_and_the_read, True),
        (store_loop_that_stops_at_one_place, False),
        (stop_ahead_of_the_store, False),
    ],
)
def test_a_loop_lifts_only_if_each_iteration_reads_its_own_or_the_outside_value(program, lifted):
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, target="cpu")
    assert lifted_over_rows(sdfg) == lifted
    a = np.random.default_rng(0).random((ROWS, COLUMNS))
    order = np.random.default_rng(1).permutation(COLUMNS)
    names = {**program.f.__globals__, "N": ROWS, "M": COLUMNS}
    # Trip counts of zero in no, some and all rows
    for idx in (order, np.where(order % 3 == 0, 0, order), np.zeros_like(order)):
        expected, b = np.zeros_like(a), np.zeros_like(a)
        types.FunctionType(program.f.__code__, names)(a, expected, idx)
        sdfg(A=a, B=b, idx=idx, N=ROWS, M=COLUMNS)
        assert np.allclose(b, expected)


@dace.program
def trips_ahead_of_a_stop(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        for k in range(M):
            if A[i, k] > 0.9:
                break
            row[k] = A[i, k] + idx[k]
            for j in range(k + 1):
                B[i, j] = B[i, j] + row[j]


@dace.program
def trips_that_may_skip_the_store(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        for k in range(M):
            if A[i, k] > 0.9:
                continue
            row[k] = A[i, k] + idx[k]
            for j in range(k + 1):
                B[i, j] = B[i, j] + row[j]


@pytest.mark.parametrize("program, private", [(trips_ahead_of_a_stop, True), (trips_that_may_skip_the_store, False)])
def test_the_trips_before_a_read_stored_theirs_unless_a_continue_skipped_it(program, private):
    """``row[j]`` for ``j <= k``: a break in an earlier trip would have ended the loop ahead of the read."""
    sdfg = program.to_sdfg(simplify=True)
    rows = next(r for r in sdfg.nodes() if isinstance(r, LoopRegion) and r.loop_variable == "i")
    assert ("row" not in read_before_written(rows, OrderedSet(["row"]))) == private


# Reproducer: v1.1.10 and v1.2.0 before the exposed-read proof mapped the rows: wrong values from row 1 on
@dace.program
def refilled_by_count(a: dace.float64[N, M], b: dace.float64[N, M], n: dace.int64[N], flag: dace.int64):
    t = np.empty(M)
    for i in range(N):
        for j in range(n[i]):
            t[j] = a[i, j] * 2
        for k in range(M):
            b[i, k] = t[k] + 1


@dace.program
def refilled_by_count_under_a_flag(a: dace.float64[N, M], b: dace.float64[N, M], n: dace.int64[N], flag: dace.int64):
    t = np.empty(M)
    for i in range(N):
        if flag > 0:
            for j in range(n[i]):
                t[j] = a[i, j] * 2
            for k in range(M):
                b[i, k] = t[k] + 1


# Reproducer: 383f9d59a5: the band loop became a map although each fill is shorter than the one before
@dace.program
def refilled_by_a_shrinking_fill(a: dace.float64[N, M], b: dace.float64[N, M], n: dace.int64[N], flag: dace.int64):
    t = np.empty(M)
    for i in range(N):
        if flag > 0:
            for j in range(M - i):
                t[j] = a[i, j] * 2
            for k in range(M):
                b[i, k] = t[k] + 1


@dace.program
def refilled_through_an_index(a: dace.float64[N, M], b: dace.float64[N, M], n: dace.int64[N], flag: dace.int64):
    t = np.ones(M)
    for i in range(N):
        for j in range(i + 1):
            t[n[j] // 2] = a[i, j] * 2
        for k in range(M):
            b[i, k] = t[k] + 1


def lifted_alone(sdfg: dace.SDFG) -> None:
    sdfg.apply_transformations_repeated(LoopToMap)


def lifted_with_expanded_buffers(sdfg: dace.SDFG) -> None:
    ParallelizeLoops().apply_pass(sdfg, {})


def lifted_alone_then_expanded(sdfg: dace.SDFG) -> None:
    sdfg.apply_transformations_repeated(LoopToMap)
    BufferExpansion().apply_pass(sdfg, {})


@pytest.mark.parametrize("lift", [canonicalize, lifted_alone, lifted_with_expanded_buffers, lifted_alone_then_expanded])
@pytest.mark.parametrize(
    "program",
    [refilled_by_count, refilled_by_count_under_a_flag, refilled_by_a_shrinking_fill, refilled_through_an_index],
)
def test_a_buffer_a_later_row_refills_in_part_keeps_the_rows_in_order(program, lift):
    """``t`` is created once. Row 0 fills it whole, later rows only in part and read what an earlier row left there.
    LoopToMap alone leaves whole-container memlets around the inner loops it lifts first."""
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name += f"_{lift.__name__}"
    lift(sdfg)
    assert not lifted_over_rows(sdfg)
    rng = np.random.default_rng(0)
    a, n = rng.random((ROWS, COLUMNS)), rng.integers(0, COLUMNS, ROWS)
    n[0] = COLUMNS
    names = {**program.f.__globals__, "N": ROWS, "M": COLUMNS}
    expected, b = np.zeros_like(a), np.zeros_like(a)
    types.FunctionType(program.f.__code__, names)(a, expected, n, 1)
    sdfg(a=a, b=b, n=n, flag=1, N=ROWS, M=COLUMNS)
    assert np.array_equal(b, expected)


def certain_boxes(state: dace.SDFGState, edge) -> list[str]:
    return [str(box) for box in stored_in_edge(state, edge, state.sdfg.facts(), lambda condition: False)]


@pytest.mark.parametrize("beta, boxes", [(0, ["0:4, 0:4"]), (1, [])])
def test_a_library_node_that_adds_to_its_output_stores_nothing_new(beta, boxes):
    sdfg = dace.SDFG(f"product_{beta}")
    for name in "abc":
        sdfg.add_array(name, [4, 4], dace.float64)
    state = sdfg.add_state()
    node = Gemm("product", beta=beta)
    state.add_node(node)
    for name in "ab":
        state.add_edge(state.add_read(name), None, node, f"_{name}", dace.Memlet(f"{name}[0:4, 0:4]"))
    edge = state.add_edge(node, "_c", state.add_write("c"), None, dace.Memlet("c[0:4, 0:4]"))
    assert certain_boxes(state, edge) == boxes


@pytest.mark.parametrize("copied, boxes", [("a", ["i"]), ("t", [])])
def test_a_copy_out_of_a_map_entry_stores_and_the_container_handed_in_does_not(copied, boxes):
    """``t[i] = a[i]`` through the map entry stores, an edge that brings ``t`` itself into the scope does not."""
    sdfg = dace.SDFG(f"copy_of_{copied}_in_a_map")
    for name in "at":
        sdfg.add_array(name, [8], dace.float64)
    state = sdfg.add_state()
    entry, leave = state.add_map("rows", {"i": "0:8"})
    inside = state.add_access("t")
    memlet = dace.Memlet(data=copied, subset="i", other_subset="i")
    state.add_memlet_path(state.add_read(copied), entry, inside, memlet=memlet)
    state.add_memlet_path(inside, leave, state.add_write("t"), memlet=dace.Memlet("t[i]"))
    assert certain_boxes(state, state.in_edges(inside)[0]) == boxes


@pytest.mark.parametrize("stored, boxes", [(8, ["0:8"]), (5, [])])
def test_a_view_stores_its_array_only_if_all_of_the_view_was_stored(stored, boxes):
    sdfg = dace.SDFG(f"view_{stored}")
    sdfg.add_array("a", [8], dace.float64)
    sdfg.add_view("v", [8], dace.float64)
    state = sdfg.add_state()
    view = state.add_access("v")
    store = {"o": dace.Memlet("v[j]")}
    state.add_mapped_tasklet(
        "ones", {"j": f"0:{stored}"}, {}, "o = 1.0", store, output_nodes={"v": view}, external_edges=True
    )
    edge = state.add_edge(view, "views", state.add_write("a"), None, dace.Memlet("a[0:8]"))
    assert certain_boxes(state, edge) == boxes


def loop_with_a_store_that_may_be_skipped(nested: bool, skipped: bool) -> dace.SDFG:
    """``row[k] = A[i, k]`` plus one for all ``k`` (``if skipped``: ``A[i, k]``, only where it exceeds 0.5), then ``B[i, :] = row``; ``row`` is filled ahead."""
    sdfg = dace.SDFG(f"store_nested_{nested}_skipped_{skipped}")
    sdfg.add_array("A", [N, COLUMNS], dace.float64)
    sdfg.add_array("B", [N, COLUMNS], dace.float64)
    sdfg.add_transient("row", [COLUMNS], dace.float64)
    fill = sdfg.add_state("fill", is_start_block=True)
    fill.add_mapped_tasklet(
        "ones", {"k": f"0:{COLUMNS}"}, {}, "o = 1.0", {"o": dace.Memlet("row[k]")}, external_edges=True
    )
    loop = LoopRegion("rows", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(fill, loop, dace.InterstateEdge())
    store = loop.add_state("store", is_start_block=True)
    use = loop.add_state_after(store, "use")
    use.add_mapped_tasklet(
        "read",
        {"k": f"0:{COLUMNS}"},
        {"x": dace.Memlet("row[k]")},
        "y = x",
        {"y": dace.Memlet("B[i, k]")},
        external_edges=True,
    )
    code = "if x > 0.5:\n    y = x" if skipped else "y = x + 1.0"
    if not nested:
        store.add_mapped_tasklet(
            "maybe",
            {"k": f"0:{COLUMNS}"},
            {"x": dace.Memlet("A[i, k]")},
            code,
            {"y": dace.Memlet("row[k]", dynamic=skipped)},
            external_edges=True,
        )
        return sdfg
    body = dace.SDFG("body")
    body.add_symbol("i", dace.int64)
    body.add_array("a", [N, COLUMNS], dace.float64)
    body.add_array("r", [COLUMNS], dace.float64)
    body.add_state().add_mapped_tasklet(
        "maybe",
        {"k": f"0:{COLUMNS}"},
        {"x": dace.Memlet("a[i, k]")},
        code,
        {"y": dace.Memlet("r[k]", dynamic=skipped)},
        external_edges=True,
    )
    node = store.add_nested_sdfg(body, {"a"}, {"r"}, {"N": N, "i": "i"})
    store.add_edge(store.add_read("A"), None, node, "a", dace.Memlet(f"A[0:N, 0:{COLUMNS}]"))
    store.add_edge(node, "r", store.add_write("row"), None, dace.Memlet(f"row[0:{COLUMNS}]"))
    return sdfg


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("skipped", [False, True])
def test_a_store_a_tasklet_may_skip_does_not_make_the_buffer_private(nested, skipped):
    sdfg = loop_with_a_store_that_may_be_skipped(nested, skipped)
    sdfg.validate()
    canonicalize(sdfg, validate=True, target="cpu")
    assert lifted_over_rows(sdfg) != skipped
    a = np.random.default_rng(3).random((ROWS, COLUMNS))
    expected, row = np.zeros_like(a), np.ones(COLUMNS)
    for i in range(ROWS):
        row = np.where(a[i] > 0.5, a[i], row) if skipped else a[i] + 1.0
        expected[i] = row
    b = np.zeros_like(a)
    sdfg(A=a, B=b, N=ROWS)
    assert np.allclose(b, expected)


def copied(region, label: str, source: str, target: str, start: bool = False, bound: str = "m") -> dace.SDFGState:
    """A state of ``region`` that copies ``source`` to ``target`` for ``k`` in ``0:bound``."""
    state = region.add_state(label, is_start_block=start)
    inputs, outputs = {"x": dace.Memlet(source)}, {"y": dace.Memlet(target)}
    state.add_mapped_tasklet(label, {"k": f"0:{bound}"}, inputs, "y = x", outputs, external_edges=True)
    return state


def chained(region, *blocks, assignments: dict[str, str] | None = None) -> None:
    """Connects ``blocks`` in order; ``assignments`` are those of the last edge."""
    for position, (first, second) in enumerate(zip(blocks, blocks[1:])):
        last = position == len(blocks) - 2
        region.add_edge(first, second, dace.InterstateEdge(assignments=assignments if last else None))


def branch_of(region, label: str, condition: str) -> tuple[ConditionalBlock, ControlFlowRegion]:
    block, body = ConditionalBlock(label), ControlFlowRegion(f"{label}_body", sdfg=region.sdfg)
    region.add_node(block)
    block.add_branch(CodeBlock(condition), body)
    return block, body


def loop_that_moves_a_name(kind: str) -> tuple[dace.SDFG, LoopRegion]:
    """``row[0:m] = A[i, 0:m]`` and ``B[i, 0:m] = row[0:m]`` in a loop over ``i``, with ``m`` moved in between."""
    sdfg = dace.SDFG(f"moved_name_{kind}")
    for name in ("P", "Q"):
        sdfg.add_array(name, [ROWS], dace.int64)
    for name in ("A", "B"):
        sdfg.add_array(name, [ROWS, COLUMNS], dace.float64)
    sdfg.add_transient("row", [COLUMNS], dace.float64)
    fill = sdfg.add_state("fill", is_start_block=True)
    ones = {"o": dace.Memlet("row[k]")}
    fill.add_mapped_tasklet("ones", {"k": f"0:{COLUMNS}"}, {}, "o = 1.0", ones, external_edges=True)
    loop = LoopRegion("rows", f"i < {ROWS}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(fill, loop, dace.InterstateEdge(assignments={"m": "1"} if kind == "guard" else None))
    first = loop.add_state("first", is_start_block=True)
    if kind == "guard":
        # The first condition reads the ``m`` of the iteration before
        block, body = branch_of(loop, "stores", "m > 20")
        copied(body, "store", "A[i, k]", "row[k]", start=True, bound=str(COLUMNS))
        chained(loop, first, block)
        other, body = branch_of(loop, "reads", "m > 20")
        copied(body, "read", "row[k]", "B[i, k]", start=True, bound=str(COLUMNS))
        chained(loop, block, other, assignments={"m": "Q[i]"})
        return sdfg, loop
    if kind == "swept":
        # The body of the loop that stores moves the name in its bound
        store = LoopRegion("store", "j < m", "j", "j = 0", "j = j + 1")
        loop.add_node(store)
        element = store.add_state("element", is_start_block=True)
        element.add_nedge(element.add_read("A"), element.add_write("row"), dace.Memlet("A[i, j] -> [j]"))
        chained(store, element, store.add_state("moved"), assignments={"m": "Q[i]"})
    else:
        store = copied(loop, "store", "A[i, k]", "row[k]")
    chained(loop, first, store, assignments={"m": "P[i]"})
    if kind == "inner":
        inner = LoopRegion("twice", "j < 2", "j", "j = 0", "j = j + 1")
        loop.add_node(inner)
        chained(loop, store, inner)
        ahead = inner.add_state("ahead", is_start_block=True)
        chained(inner, ahead, copied(inner, "read", "row[k]", "B[i, k]"), assignments={"m": "Q[i]"})
        return sdfg, loop
    read = copied(loop, "read", "row[k]", "B[i, k]")
    if kind == "branch":
        block, body = branch_of(loop, "even", "i % 2 == 0")
        chained(body, body.add_state("a", is_start_block=True), body.add_state("b"), assignments={"m": "Q[i]"})
        chained(loop, store, block, read)
    elif kind == "counter":
        inner = LoopRegion("counts", "m < Q[i]", "m", "m = 0", "m = m + 1")
        last = inner.add_state("last", is_start_block=True)
        last.add_nedge(last.add_read("A"), last.add_write("B"), dace.Memlet(f"A[i, m] -> [i, {COLUMNS - 1}]"))
        loop.add_node(inner)
        chained(loop, store, inner, read)
    else:
        chained(loop, store, read, assignments={"m": "Q[i]"} if kind == "edge" else None)
    return sdfg, loop


@pytest.mark.parametrize("kind", ["plain", "edge", "branch", "inner", "counter", "swept", "guard"])
def test_a_name_that_moves_between_the_store_and_the_read_names_other_elements(kind):
    rng = np.random.default_rng(0)
    p, q = rng.integers(1, COLUMNS // 2, ROWS), rng.integers(COLUMNS // 2, COLUMNS, ROWS)
    if kind == "guard":
        q[::3] = 3
    a, expected, row = rng.random((ROWS, COLUMNS)), np.zeros((ROWS, COLUMNS)), np.ones(COLUMNS)
    m = 1
    for i in range(ROWS):
        if kind == "guard":
            stored, m = COLUMNS if m > 20 else 0, q[i]
            read = COLUMNS if m > 20 else 0
        else:
            stored = q[i] if kind == "swept" else p[i]
            read = {"plain": p[i], "branch": p[i] if i % 2 else q[i]}.get(kind, q[i])
        row[:stored] = a[i, :stored]
        expected[i, :read] = row[:read]
        if kind == "counter":
            expected[i, COLUMNS - 1] = a[i, q[i] - 1]

    sdfg, loop = loop_that_moves_a_name(kind)
    propagate_memlets_sdfg(sdfg)
    sdfg.validate()
    assert ("row" in read_before_written(loop, OrderedSet(["row"]))) == (kind != "plain")
    for canonical in (False, True):
        if canonical:
            canonicalize(sdfg, validate=True, target="cpu")
            if kind == "plain":
                assert not any(isinstance(region, LoopRegion) for region in sdfg.all_control_flow_regions())
        b = np.zeros_like(a)
        sdfg(A=a.copy(), B=b, P=p.copy(), Q=q.copy())
        assert np.array_equal(b, expected)


def test_a_dynamic_memlet_around_a_map_only_bounds_what_the_map_stores():
    """``m`` is unknown when the map is built, so the memlet behind it is ``row(dyn)[0:COLUMNS]``."""
    sdfg, loop = loop_that_moves_a_name("edge")
    whole = [
        e.data for state in loop.states() for n in state.data_nodes() for e in state.in_edges(n) if n.data == "row"
    ]
    assert [(memlet.dynamic, memlet.num_elements()) for memlet in whole] == [(True, COLUMNS)]
    assert list(read_before_written(loop, OrderedSet(["row"]))) == ["row"]


def test_a_counter_read_ahead_of_its_loop_holds_what_the_iteration_before_left():
    """``row[j] = A[i, 0]`` stores ``row[5]`` in the first iteration and ``row[3]`` in every later one."""
    sdfg = dace.SDFG("counter_left_over")
    for name in ("A", "B"):
        sdfg.add_array(name, [ROWS, COLUMNS], dace.float64)
    sdfg.add_transient("row", [COLUMNS], dace.float64)
    fill = sdfg.add_state("fill", is_start_block=True)
    ones = {"o": dace.Memlet("row[k]")}
    fill.add_mapped_tasklet("ones", {"k": f"0:{COLUMNS}"}, {}, "o = 1.0", ones, external_edges=True)
    loop = LoopRegion("rows", f"i < {ROWS}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(fill, loop, dace.InterstateEdge(assignments={"j": "5"}))
    store = loop.add_state("store", is_start_block=True)
    store.add_nedge(store.add_read("A"), store.add_write("row"), dace.Memlet("A[i, 0] -> [j]"))
    inner = LoopRegion("counts", "j < 3", "j", "j = 0", "j = j + 1")
    loop.add_node(inner)
    last = inner.add_state("last", is_start_block=True)
    last.add_nedge(last.add_read("A"), last.add_write("B"), dace.Memlet("A[i, j] -> [i, 0]"))
    chained(loop, store, inner, copied(loop, "read", "row[k + 1]", "B[i, k + 1]", bound=str(COLUMNS - 1)))
    sdfg.validate()

    outside = set()
    assert list(read_before_written(loop, OrderedSet(["row"]), from_outside=outside)) == ["row"]
    assert not outside
    a = np.random.default_rng(0).random((ROWS, COLUMNS))
    row, expected = np.ones(COLUMNS), np.zeros_like(a)
    for i in range(ROWS):
        row[3 if i else 5] = a[i, 0]
        expected[i] = row
    expected[:, 0] = a[:, 2]
    canonicalize(sdfg, validate=True, target="cpu")
    b = np.zeros_like(a)
    sdfg(A=a.copy(), B=b)
    assert np.array_equal(b, expected)


def fill_state(region, label: str, value: str, start: bool) -> dace.SDFGState:
    state = region.add_state(label, is_start_block=start)
    target = {"o": dace.Memlet("r[k]")}
    state.add_mapped_tasklet(label, {"k": f"0:{COLUMNS}"}, {}, f"o = {value}", target, external_edges=True)
    return state


@pytest.mark.parametrize("skipped", [False, True])
def test_a_called_function_that_returns_in_each_arm_stores_what_every_arm_stores(skipped):
    """``row = f(A[i, 0])`` with ``f`` returning from both arms of an ``if``; ``skipped``: one arm returns first."""
    sdfg = dace.SDFG(f"returning_callee_{skipped}")
    for name in ("A", "B"):
        sdfg.add_array(name, [ROWS, COLUMNS], dace.float64)
    sdfg.add_transient("row", [COLUMNS], dace.float64)
    loop = LoopRegion("rows", f"i < {ROWS}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    called = dace.SDFG("called")
    called.add_array("a", [ROWS, COLUMNS], dace.float64)
    called.add_symbol("i", dace.int64)
    called.add_array("r", [COLUMNS], dace.float64)
    block = ConditionalBlock("choose")
    called.add_node(block, is_start_block=True)
    for label, condition in (("high", CodeBlock("a[i, 0] > 0.5")), ("low", None)):
        arm = ControlFlowRegion(label, sdfg=called)
        block.add_branch(condition, arm)
        leave = ReturnBlock(f"leave_{label}")
        if skipped and label == "low":
            arm.add_node(leave, is_start_block=True)
            arm.add_edge(leave, fill_state(arm, f"fill_{label}", "2.0", start=False), dace.InterstateEdge())
        else:
            stored = fill_state(arm, f"fill_{label}", "3.0" if condition else "2.0", start=True)
            arm.add_node(leave)
            arm.add_edge(stored, leave, dace.InterstateEdge())
    store = loop.add_state("store", is_start_block=True)
    node = store.add_nested_sdfg(called, {"a"}, {"r"}, {"i": "i"})
    store.add_edge(store.add_read("A"), None, node, "a", dace.Memlet(f"A[0:{ROWS}, 0:{COLUMNS}]"))
    store.add_edge(node, "r", store.add_write("row"), None, dace.Memlet(f"row[0:{COLUMNS}]", dynamic=True))
    chained(loop, store, copied(loop, "read", "row[k]", "B[i, k]", bound=str(COLUMNS)))
    sdfg.validate()
    assert ("row" in read_before_written(loop, OrderedSet(["row"]))) == skipped


def guarded_two_maps_down(state, label: str, inputs: dict[str, str], output: str, code: str) -> None:
    """``if flag: output[p, k] = code`` over ``p`` and ``k``, each a map whose body is a nested SDFG."""
    shape = [2, COLUMNS]

    def body(name: str, symbols: tuple[str, ...]) -> dace.SDFG:
        inner = dace.SDFG(name)
        inner.add_array("flag", [1], dace.bool_)
        for data in (*inputs, output):
            inner.add_array(data, [ROWS, COLUMNS] if data == "A" else shape, dace.float64)
        for symbol in symbols:
            inner.add_symbol(symbol, dace.int64)
        return inner

    innermost = body(f"{label}_innermost", ("i", "p", "k"))
    block, arm = branch_of(innermost, "guard", "flag")
    innermost.start_block = innermost.node_id(block)
    leaf = arm.add_state("leaf", is_start_block=True)
    tasklet = leaf.add_tasklet("compute", {f"in_{data}" for data in inputs}, {"out"}, code)
    for data, subset in inputs.items():
        leaf.add_edge(leaf.add_read(data), None, tasklet, f"in_{data}", dace.Memlet(f"{data}[{subset}]"))
    leaf.add_edge(tasklet, "out", leaf.add_write(output), None, dace.Memlet(f"{output}[p, k]"))

    def mapped(where, name: str, param: str, size: int, inside: dace.SDFG, outer: tuple[str, ...]) -> None:
        entry, leave = where.add_map(name, {param: f"0:{size}"})
        node = where.add_nested_sdfg(inside, {"flag", *inputs}, {output}, {x: x for x in (*outer, param)})
        for data in ("flag", *inputs):
            extent = "0" if data == "flag" else f"0:{ROWS}, 0:{COLUMNS}" if data == "A" else f"0:2, 0:{COLUMNS}"
            where.add_memlet_path(
                where.add_read(data), entry, node, dst_conn=data, memlet=dace.Memlet(f"{data}[{extent}]")
            )
        stored = dace.Memlet(f"{output}[0:2, 0:{COLUMNS}]", dynamic=True)
        where.add_memlet_path(node, leave, where.add_write(output), src_conn=output, memlet=stored)

    middle = body(f"{label}_middle", ("i", "p"))
    mapped(middle.add_state("inner", is_start_block=True), "columns", "k", COLUMNS, innermost, ("i", "p"))
    mapped(state, "parts", "p", 2, middle, ("i",))


@pytest.mark.parametrize("kind", ["given", "ordered", "computed", "moved"])
def test_a_guard_two_nested_sdfgs_down_ties_the_read_to_the_store(kind):
    """``if flag: row = A[i]`` and ``if flag: C = row`` in one iteration; ``moved`` computes ``flag`` anew in between,
    ``ordered`` puts another node ahead of the load of ``flag`` with an empty edge."""
    sdfg = dace.SDFG(f"guard_two_down_{kind}")
    sdfg.add_array("A", [ROWS, COLUMNS], dace.float64)
    sdfg.add_array("C", [2, COLUMNS], dace.float64)
    sdfg.add_array("flag", [1], dace.bool_, transient=kind in ("computed", "moved"))
    sdfg.add_transient("row", [2, COLUMNS], dace.float64)
    loop = LoopRegion("rows", f"i < {ROWS}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    first, store, between, read = (loop.add_state(n, is_start_block=n == "first") for n in ("first", "s", "b", "r"))
    chained(loop, first, store, between, read)
    for state, column in ((first, 0), (between, 1)):
        if kind == "moved" or (kind == "computed" and column == 0):
            test = state.add_tasklet("test", {"a", "b"}, {"o"}, "o = a > 0.5 or b > 0.5")
            state.add_edge(state.add_read("A"), None, test, "a", dace.Memlet(f"A[i, {column}]"))
            state.add_edge(state.add_read("A"), None, test, "b", dace.Memlet(f"A[i, {column + 2}]"))
            state.add_edge(test, "o", state.add_write("flag"), None, dace.Memlet("flag[0]"))
    guarded_two_maps_down(store, "store", {"A": "i, k"}, "row", "out = in_A")
    guarded_two_maps_down(read, "read", {"row": "p, k"}, "C", "out = in_row")
    if kind == "ordered":
        for state in (store, read):
            for node in [n for n in state.data_nodes() if n.data == "flag"]:
                state.add_nedge(state.add_read("A"), node, dace.Memlet())
    sdfg.validate()
    assert ("row" in read_before_written(loop, OrderedSet(["row"]))) == (kind == "moved")


def test_an_ordering_edge_ahead_of_the_assignment_reads_no_old_value():
    """The first state only orders ``flag`` before ``other``, the second one computes it."""
    sdfg = dace.SDFG("ordered_flag")
    for name in ("flag", "other"):
        sdfg.add_array(name, [1], dace.int64)
    loop = LoopRegion("rows", f"i < {ROWS}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    first, second = loop.add_state("first", is_start_block=True), loop.add_state("second")
    chained(loop, first, second)
    first.add_nedge(first.add_read("flag"), first.add_access("other"), dace.Memlet())
    second.add_edge(
        second.add_tasklet("t", {}, {"o"}, "o = i"), "o", second.add_write("flag"), None, dace.Memlet("flag[0]")
    )
    assert assigned_ahead(loop, "flag", NameUses(loop, None))


def test_an_ordering_edge_out_of_a_store_reads_nothing():
    """``if A[i, 0] > 0.5: row = A[i]`` and nothing reads ``row``. The state orders another store behind it (CloudSC's
    ``zfrzmax``)."""
    sdfg = dace.SDFG("ordered_store")
    for name in ("A", "B"):
        sdfg.add_array(name, [ROWS, COLUMNS], dace.float64)
    sdfg.add_transient("row", [COLUMNS], dace.float64)
    loop = LoopRegion("rows", f"i < {ROWS}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("store", is_start_block=True)
    source, target = {"x": dace.Memlet("A[i, k]")}, {"y": dace.Memlet("row[k]", dynamic=True)}
    unused, unused2, leave = state.add_mapped_tasklet(
        "maybe", {"k": f"0:{COLUMNS}"}, source, "if x > 0.5:\n    y = x", target, external_edges=True
    )
    (stored,) = state.successors(leave)
    behind = state.add_tasklet("behind", {}, {"o"}, "o = 1.0")
    state.add_nedge(stored, behind, dace.Memlet())
    state.add_edge(behind, "o", state.add_write("B"), None, dace.Memlet("B[i, 0]"))
    sdfg.validate()
    assert not read_before_written(loop, OrderedSet(["row"]))


def guarded_map(state, source, target, flag: str, load: str, store: str, flag_node=None, inside: str = "") -> None:
    """``if flag: target[store] = source[load]`` for ``k`` in ``0:COLUMNS`` between two access nodes of ``state``. The flag
    is read from ``flag_node``, by default a node of its own, and named ``inside`` in the nested SDFG, by default as
    outside."""
    inside = inside or flag
    inner = dace.SDFG(f"guarded_{flag}_{target.data}")
    for symbol in ("i", "k"):
        inner.add_symbol(symbol, dace.int64)
    inner.add_array(inside, [1], dace.bool_)
    for name in (source.data, target.data):
        inner.add_array(name, state.sdfg.arrays[name].shape, dace.float64)
    block, arm = branch_of(inner, "guard", inside)
    leaf = arm.add_state("leaf", is_start_block=True)
    tasklet = leaf.add_tasklet("copy", {"x"}, {"y"}, "y = x")
    leaf.add_edge(leaf.add_read(source.data), None, tasklet, "x", dace.Memlet(f"{source.data}[{load}]"))
    leaf.add_edge(tasklet, "y", leaf.add_write(target.data), None, dace.Memlet(f"{target.data}[{store}]"))
    entry, leave = state.add_map(inner.name, {"k": f"0:{COLUMNS}"})
    node = state.add_nested_sdfg(inner, {inside, source.data}, {target.data}, {"i": "i", "k": "k"})
    outer_load, outer_store = (index.replace("k", f"0:{COLUMNS}") for index in (load, store))
    memlets = [dace.Memlet(f"{flag}[0]"), dace.Memlet(f"{source.data}[{outer_load}]", dynamic=True)]
    flag_node = flag_node or state.add_read(flag)
    state.add_memlet_path(flag_node, entry, node, dst_conn=inside, memlet=memlets[0])
    state.add_memlet_path(source, entry, node, dst_conn=source.data, memlet=memlets[1])
    stored = dace.Memlet(f"{target.data}[{outer_store}]", dynamic=True)
    state.add_memlet_path(node, leave, target, src_conn=target.data, memlet=stored)


def copied_ones(sdfg: dace.SDFG) -> dace.SDFGState:
    """The first state of ``sdfg``, which stores 1 into all of ``row``."""
    state = sdfg.add_state("ones", is_start_block=True)
    outputs = {"o": dace.Memlet("row[k]")}
    state.add_mapped_tasklet("ones", {"k": f"0:{COLUMNS}"}, {}, "o = 1.0", outputs, external_edges=True)
    return state


def conditional_map(region, label: str, condition: str, source: str, target: str) -> dace.SDFGState:
    """A state of ``region``: ``if condition: target = source`` for ``k`` in ``0:COLUMNS``, the branch in a nested SDFG."""
    state = region.add_state(label)
    names = (source.split("[")[0], target.split("[")[0])
    inner = dace.SDFG(f"{label}_body")
    for symbol in ("i", "k", "m"):
        inner.add_symbol(symbol, dace.int64)
    for name in names:
        inner.add_array(name, state.sdfg.arrays[name].shape, dace.float64)
    arm = branch_of(inner, "guard", condition)[1]
    leaf = arm.add_state("leaf", is_start_block=True)
    tasklet = leaf.add_tasklet("copy", {"x"}, {"y"}, "y = x")
    leaf.add_edge(leaf.add_read(names[0]), None, tasklet, "x", dace.Memlet(source))
    leaf.add_edge(tasklet, "y", leaf.add_write(names[1]), None, dace.Memlet(target))
    entry, leave = state.add_map(label, {"k": f"0:{COLUMNS}"})
    node = state.add_nested_sdfg(inner, {names[0]}, {names[1]}, {"i": "i", "k": "k", "m": "m"})
    loaded = dace.Memlet(source.replace("k", f"0:{COLUMNS}"), dynamic=True)
    state.add_memlet_path(state.add_read(names[0]), entry, node, dst_conn=names[0], memlet=loaded)
    stored = dace.Memlet(target.replace("k", f"0:{COLUMNS}"), dynamic=True)
    state.add_memlet_path(node, leave, state.add_write(names[1]), src_conn=names[1], memlet=stored)
    return state


# Reproducer: ls3df_scf (__inl2_na): the loop over the fragments ran in order, about 5x slower
@pytest.mark.parametrize("array", [False, True])
@pytest.mark.parametrize(
    "between", ["nothing", "other", "edge", "branch", "inner_loop", "container", "other_condition", "weaker_condition"]
)
def test_a_condition_ties_a_read_to_a_store_until_something_it_reads_changes(between, array):
    """``m = 0; m = m + P[i]; if m - 1: row[:] = A[i]; if m - 1: B[i] = row[:]``. ``m`` has two values in an iteration, but
    one from the store to the read, unless ``between`` assigns it. With ``array`` the condition is ``C[m] > 0`` on a branch
    of the loop, and a write of ``C`` changes it too."""
    condition = "C[m] > 0" if array else "m - 1"

    def guarded_copy(label: str, condition: str, source: str, target: str):
        if not array:
            return conditional_map(loop, label, condition, source, target)
        block, arm = branch_of(loop, label, condition)
        copied(arm, f"{label}_state", source, target, start=True, bound=str(COLUMNS))
        return block

    sdfg = dace.SDFG(f"condition_until_{between}_{array}")
    for name in ("P", "Q", "C"):
        sdfg.add_array(name, [ROWS], dace.int64)
    for name in ("A", "B"):
        sdfg.add_array(name, [ROWS, COLUMNS], dace.float64)
    sdfg.add_transient("row", [COLUMNS], dace.float64)
    before = copied_ones(sdfg)
    loop = LoopRegion("rows", f"i < {ROWS}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(before, loop, dace.InterstateEdge())
    first, second = loop.add_state("first", is_start_block=True), loop.add_state("second")
    stronger = f"({condition}) and i > 3" if between == "weaker_condition" else condition
    store = guarded_copy("store", stronger, "A[i, k]", "row[k]")
    loop.add_edge(first, second, dace.InterstateEdge(assignments={"m": "0"}))
    loop.add_edge(second, store, dace.InterstateEdge(assignments={"m": "m + P[i]"}))
    middle = loop.add_state("middle")
    if between == "branch":
        middle, arm = branch_of(loop, "even", "i % 2 == 0")
        chained(arm, arm.add_state("a", is_start_block=True), arm.add_state("b"), assignments={"m": "Q[i]"})
    elif between == "inner_loop":
        middle = LoopRegion("twice", "j < 2", "j", "j = 0", "j = j + 1")
        loop.add_node(middle)
        chained(middle, middle.add_state("a", is_start_block=True), middle.add_state("b"), assignments={"m": "Q[i]"})
    elif between == "container":
        change = middle.add_tasklet("change", set(), {"o"}, "o = 1")
        middle.add_edge(change, "o", middle.add_write("C"), None, dace.Memlet("C[m]"))
    later = "m + 1" if between == "other_condition" else condition
    read = guarded_copy("read", later, "row[k]", "B[i, k]")
    loop.add_edge(store, middle, dace.InterstateEdge())
    assigned = {"edge": {"m": "Q[i]"}, "other": {"n": "Q[i]"}}.get(between, {})
    loop.add_edge(middle, read, dace.InterstateEdge(assignments=assigned))
    for state in [
        s for s in loop.nodes() if isinstance(s, dace.SDFGState) and s.label == "middle" and not loop.in_edges(s)
    ]:
        loop.remove_node(state)
    sdfg.validate()
    same_value = between in ("nothing", "other") or (between == "container" and not array)
    assert ("row" not in read_before_written(loop, OrderedSet(["row"]))) == same_value

    p, q = np.arange(ROWS) % 3, np.arange(ROWS)[::-1] % 5
    a = np.random.default_rng(0).random((ROWS, COLUMNS))
    results = []
    for lifted in (False, True):
        if lifted:
            sdfg.name += "_lifted"
            sdfg.apply_transformations_repeated(LoopToMap)
        b, c = np.zeros_like(a), np.arange(ROWS) % 2
        sdfg(P=p, Q=q, C=c, A=a, B=b)
        results.append(b)
    assert np.array_equal(*results)


@pytest.mark.parametrize("kind", ["computed_here", "overwritten_here", "old_value", "read_between"])
def test_a_guard_the_state_computes_ties_a_load_only_to_a_store_under_the_same_value(kind):
    """``f = A[i, 0] > 0.5; if f: row[0] = A[i]; if f: B[i] = row[0]`` in one state. ``overwritten_here`` stores a dead
    ``False`` into ``f`` first (CloudSC's ``if_cond_349``). ``old_value`` stores ``row`` in the state before, under the ``f``
    from before it is computed. ``read_between`` lets the store read ``f`` ahead of its last write."""
    sdfg = dace.SDFG(f"guard_in_state_{kind}")
    for name in ("A", "B"):
        sdfg.add_array(name, [ROWS, COLUMNS], dace.float64)
    sdfg.add_array("f", [1], dace.bool_)
    sdfg.add_transient("row", [2, COLUMNS], dace.float64)
    loop = LoopRegion("rows", f"i < {ROWS}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    before = loop.add_state("before", is_start_block=True)
    state = loop.add_state_after(before, "all")

    def computed(ahead) -> dace.nodes.AccessNode:
        test = state.add_tasklet("test", {"a"}, {"o"}, "o = a > 0.5")
        state.add_edge(state.add_read("A"), None, test, "a", dace.Memlet("A[i, 0]"))
        flag = state.add_access("f")
        state.add_edge(test, "o", flag, None, dace.Memlet("f[0]"))
        if ahead is not None:
            state.add_nedge(ahead, test, dace.Memlet())
        return flag

    first = None
    if kind in ("overwritten_here", "read_between"):
        clear = state.add_tasklet("clear", {}, {"o"}, "o = False")
        first = state.add_access("f")
        state.add_edge(clear, "o", first, None, dace.Memlet("f[0]"))
    row = state.add_access("row")
    if kind == "read_between":
        guarded_map(state, state.add_read("A"), row, "f", "i, k", "0, k", flag_node=first)
        flag = computed(row)
    else:
        flag = computed(first)
        if kind == "old_value":
            guarded_map(before, before.add_read("A"), before.add_write("row"), "f", "i, k", "0, k")
        else:
            guarded_map(state, state.add_read("A"), row, "f", "i, k", "0, k", flag_node=flag)
    guarded_map(state, row, state.add_write("B"), "f", "0, k", "i, k", flag_node=flag)
    sdfg.validate()
    private = kind in ("computed_here", "overwritten_here")
    assert ("row" in read_before_written(loop, OrderedSet(["row"]))) != private


@pytest.mark.parametrize("renamed", [False, True])
@pytest.mark.parametrize("crossed", [False, True])
def test_each_load_in_the_state_of_its_store_is_judged_under_its_own_guard(crossed, renamed):
    """``if f: row[0] = A[i]; if g: row[1] = A[i]; if f: B[i] = row[0]; if g: C[i] = row[1]`` in one state (CloudSC's
    ``zlcust``). ``crossed`` swaps the guards of the two loads. ``renamed`` names the guard of a load inside its nested
    SDFG after the other guard: the scalar outside decides, whatever the connector is called."""
    sdfg = dace.SDFG(f"one_state_two_guards_{crossed}_{renamed}")
    for name in ("A", "B", "C"):
        sdfg.add_array(name, [ROWS, COLUMNS], dace.float64)
    for name in ("f", "g"):
        sdfg.add_array(name, [1], dace.bool_)
    sdfg.add_transient("row", [2, COLUMNS], dace.float64)
    loop = LoopRegion("rows", f"i < {ROWS}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("all", is_start_block=True)
    row = state.add_access("row")
    guarded_map(state, state.add_read("A"), row, "f", "i, k", "0, k")
    guarded_map(state, state.add_read("A"), row, "g", "i, k", "1, k")
    first, second = ("g", "f") if crossed else ("f", "g")
    inside = (second, first) if renamed else (first, second)
    guarded_map(state, row, state.add_write("B"), first, "0, k", "i, k", inside=inside[0])
    guarded_map(state, row, state.add_write("C"), second, "1, k", "i, k", inside=inside[1])
    sdfg.validate()
    assert ("row" in read_before_written(loop, OrderedSet(["row"]))) == crossed


POINT = subsets.Range([(symbolic.pystr_to_symbolic("j + 1"),) * 2 + (1,)])
WIDE = subsets.Range([(symbolic.pystr_to_symbolic("j"), symbolic.pystr_to_symbolic("j + 3"), 1)])


@pytest.mark.parametrize(
    "box, bounds, swept",
    [
        (POINT, (0, "K - 1", 1), "1:K + 1"),
        (WIDE, (0, "K - 1", 1), None),
        (WIDE, (0, 4, 1), "0:8"),
        (POINT, (0, "K - 1", 2), None),
        (subsets.Range.from_string("0:4"), (0, 4, 1), None),
        (subsets.Range.from_string("2*j"), (0, 4, 1), None),
    ],
)
def test_a_sweep_that_may_make_no_trip_claims_no_wide_box(box, bounds, swept):
    first, last, step = (symbolic.pystr_to_symbolic(b) for b in bounds)
    result = certain_sweep(box, "j", (first, last, step), symbolic.Facts.none())
    assert result == (None if swept is None else subsets.Range.from_string(swept))


@pytest.mark.parametrize(
    "box, known, swept",
    [
        ("n*j:n*j + n", True, "0:n*K"),
        ("n*j:n*j + n", False, None),
        ("n*j:n*j + n - 1", True, None),
        ("n*j:n*j + n + 1", True, None),
    ],
)
def test_blocks_side_by_side_are_one_box(box, known, swept):
    """``row[n * j + i]`` for all ``i`` in ``0:n``: a block as wide as the step leaves no gap, for ``n = 0`` too."""
    zero, n = symbolic.pystr_to_symbolic("0"), symbolic.pystr_to_symbolic("n")
    facts = symbolic.Facts([symbolic.Relation(symbolic.RelationKind.LE, zero, n)] if known else [], frozenset({"n"}))
    bounds = tuple(symbolic.pystr_to_symbolic(bound) for bound in ("0", "K - 1", "1"))
    result = certain_sweep(subsets.Range.from_string(box), "j", bounds, facts)
    assert (result is None) == (swept is None)
    if swept is not None:
        (low, high, step), (first, last, stride) = result.ranges[0], subsets.Range.from_string(swept).ranges[0]
        assert symbolic.simplify(low - first) == 0 and symbolic.simplify(high - last) == 0 and step == stride


# Reproducer: lavamd lost its map over the boxes once the memlet around a map was no proof of what the map stores
@dace.program
def flat_blocks(A: dace.float64[N, M], B: dace.float64[N, M], idx: dace.int64[N]):
    for i in range(N):
        count = idx[i]
        row = np.empty(M * (count + 1), dtype=np.float64)
        for k in dace.map[0 : count + 1]:
            for j in dace.map[0:M]:
                row[k * M + j] = A[i, j] + k
        for j in range(M * (count + 1)):
            B[i, 0] += row[j]


@pytest.mark.parametrize("dropped", [False, True])
def test_a_flat_buffer_filled_in_blocks_is_private(dropped):
    sdfg = flat_blocks.to_sdfg(simplify=True)
    sdfg.name += f"_{dropped}"
    if dropped:
        DropUndefinedStores().apply_pass(sdfg, {})
    canonicalize(sdfg)
    assert lifted_over_rows(sdfg)
    a, b, idx = np.random.default_rng(0).random((ROWS, COLUMNS)), np.zeros((ROWS, COLUMNS)), np.arange(ROWS) % 4
    sdfg(A=a, B=b, idx=idx, N=ROWS, M=COLUMNS)
    blocks = idx + 1
    assert np.allclose(b[:, 0], blocks * a.sum(axis=1) + COLUMNS * idx * blocks / 2) and not b[:, 1:].any()


def test_a_box_an_empty_sweep_emptied_is_not_swept_again():
    """``row[j + k]`` for ``k`` in ``0:K`` and ``j`` in ``0:4`` stores nothing for ``K = 0``."""
    k, j = (symbolic.pystr_to_symbolic(b) for b in ("k", "j"))
    box = certain_sweep(
        subsets.Range([(j + k, j + k, 1)]), "k", (0, symbolic.pystr_to_symbolic("K - 1"), 1), symbolic.Facts.none()
    )
    assert box is not None
    assert certain_sweep(box, "j", (0, 3, 1), symbolic.Facts.none()) is None


# Reproducer (never remove): the end of a tile map is a ``SymExpr``, which the sweep put into ``subs`` and raised
# SympifyError (icon_aes_graupel: lane maps of the microphysics nests)
def test_a_sweep_to_the_symexpr_end_of_a_tile_map():
    end = symbolic.SymExpr("Min(N, 3)", "3")
    result = certain_sweep(POINT, "j", (0, end, 1), symbolic.Facts.none())
    assert str(result) == "1:Min(3, N) + 2"


# Reproducer (never remove): the lanes of a tile map stored nothing, so no write of a whole array was proven and no
# buffer shared (icon_aes_graupel: 64 fields over all levels)
@pytest.mark.parametrize("last, swept", [("K - 1", "0:K"), (6, "0:7")])
def test_lanes_as_wide_as_their_step_are_one_box(last, swept):
    lane = subsets.Range([(symbolic.pystr_to_symbolic("j"), symbolic.pystr_to_symbolic("j + 1"), 1)])
    result = certain_sweep(lane, "j", (0, symbolic.pystr_to_symbolic(last), 2), symbolic.Facts.none())
    assert result == subsets.Range.from_string(swept)


def slice_writer() -> dace.SDFG:
    """``out[0:4] = inp[0:4] + 1``."""
    inner = dace.SDFG("increment_of_four")
    inner.add_array("inp", [4], dace.float64)
    inner.add_array("out", [4], dace.float64)
    inner.add_state("body", is_start_block=True).add_mapped_tasklet(
        "increment",
        {"j": "0:4"},
        {"x": dace.Memlet("inp[j]")},
        "y = x + 1",
        {"y": dace.Memlet("out[j]")},
        external_edges=True,
    )
    return inner


# Reproducer (never remove): a nest that stored ``tmp[4:8]`` through a connector of 4 elements counted as storing
# ``tmp[0:4]``, the indices of its body, so a loop reading the last iteration's ``tmp[0:4]`` became a map
@pytest.mark.parametrize("read, carried", [("0:4", True), ("4:8", False)])
def test_a_slice_connector_stores_the_slice_of_the_container(read, carried):
    sdfg = dace.SDFG(f"slice_connector_{read[0]}")
    sdfg.add_array("A", ["K", 4], dace.float64)
    sdfg.add_array("B", ["K", 4], dace.float64)
    sdfg.add_array("tmp", [8], dace.float64, transient=True)
    sdfg.add_symbol("K", dace.int64)
    loop = LoopRegion("loop", "k < K", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    store = loop.add_state("store", is_start_block=True)
    call = store.add_nested_sdfg(slice_writer(), {"inp": None}, {"out": None})
    store.add_edge(store.add_read("A"), None, call, "inp", dace.Memlet("A[k, 0:4]"))
    store.add_edge(call, "out", store.add_write("tmp"), None, dace.Memlet("tmp[4:8]"))
    use = loop.add_state_after(store, "use")
    use.add_edge(
        use.add_read("tmp"), None, use.add_write("B"), None, dace.Memlet(f"tmp[{read}]", other_subset="k, 0:4")
    )
    keep = loop.add_state_after(use, "keep")
    keep.add_edge(keep.add_read("A"), None, keep.add_write("tmp"), None, dace.Memlet("A[k, 0:4]", other_subset="0:4"))
    sdfg.validate()

    lifted = sdfg.apply_transformations_repeated(LoopToMap)

    assert lifted == (0 if carried else 1)
    a, b = np.random.default_rng(0).random((8, 4)), np.zeros((8, 4))
    sdfg(A=a, B=b, K=8)
    # The first iteration reads ``tmp[0:4]`` before any value is in it
    assert np.allclose(b[1:], a[:-1]) if carried else np.allclose(b, a + 1)


def test_single_elements_join_to_the_box_that_holds_them_all():
    """36 single stores of a 6x6 table gave all 441 rectangles in it, and every read was compared with each."""
    elements = [subsets.Range([(i, i, 1), (j, j, 1)]) for i in range(6) for j in range(6)]
    assert [str(box) for box in joined(elements)] == ["0:6, 0:6"]


def test_a_part_beside_one_of_unknown_length_is_kept():
    """``0:4`` and ``4:n`` join to ``0:n``, which holds less than ``0:4`` for ``n = 2``."""
    n = symbolic.pystr_to_symbolic("n")
    boxes = joined([subsets.Range([(0, 3, 1)]), subsets.Range([(4, n - 1, 1)])])
    assert sorted(str(box) for box in boxes) == ["0:4", "0:n"]


if __name__ == "__main__":
    pytest.main([__file__])
