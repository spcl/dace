# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A buffer refilled by a loop is private to an iteration only if the iteration stored what it reads before the read."""

import types

import numpy as np
import pytest

import dace
from dace import nodes, subsets, symbolic
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate.loop_to_map import certain_sweep
from dace.transformation.passes.canonicalize.pipeline import canonicalize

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
    ],
)
def test_a_loop_lifts_only_if_each_iteration_reads_its_own_or_the_outside_value(program, lifted):
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, target="cpu")
    assert lifted_over_rows(sdfg) == lifted
    a = np.random.default_rng(0).random((ROWS, COLUMNS))
    idx = np.random.default_rng(1).permutation(COLUMNS)
    expected, b = np.zeros_like(a), np.zeros_like(a)
    names = {**program.f.__globals__, "N": ROWS, "M": COLUMNS}
    types.FunctionType(program.f.__code__, names)(a, expected, idx)
    sdfg(A=a, B=b, idx=idx, N=ROWS, M=COLUMNS)
    assert np.allclose(b, expected)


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


def test_a_box_an_empty_sweep_emptied_is_not_swept_again():
    """``row[j + k]`` for ``k`` in ``0:K`` and ``j`` in ``0:4`` stores nothing for ``K = 0``."""
    k, j = (symbolic.pystr_to_symbolic(b) for b in ("k", "j"))
    box = certain_sweep(
        subsets.Range([(j + k, j + k, 1)]), "k", (0, symbolic.pystr_to_symbolic("K - 1"), 1), symbolic.Facts.none()
    )
    assert box is not None
    assert certain_sweep(box, "j", (0, 3, 1), symbolic.Facts.none()) is None


if __name__ == "__main__":
    pytest.main([__file__])
