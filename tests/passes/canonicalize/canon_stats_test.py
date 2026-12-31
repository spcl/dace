# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``canonicalize(sdfg, stats=...)``: which stage settled each loop, and the time spent in total and in the solvers."""

import json

import pytest

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.annotate_loop_kinds import witness_search
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N, K, NNZ = (dace.symbol(name) for name in ("N", "K", "NNZ"))


@dace.program
def hybrid_sparse(
    row_ptr: dace.int32[N + 1], col: dace.int32[NNZ], val: dace.float64[NNZ], x: dace.float64[N], y: dace.float64[N]
):
    for i in range(N):
        s = 0.0
        for k in range(row_ptr[i], row_ptr[i + 1]):
            s += val[k] * x[col[k]]
        if i < K:
            y[i] = s
        else:
            y[i] = s + y[i - 1]


@dace.program
def carried_window(a: dace.float64[N], bb: dace.float64[N, N]):
    for i in range(1, N):
        for j in range(i):
            a[i] += bb[j, i] * a[i - j - 1]


@dace.program
def wavefront(A: dace.float64[N, N]):
    for i in range(1, N):
        for j in range(1, N):
            A[i, j] = A[i - 1, j] + A[i, j - 1]


def test_stats_name_the_stage_of_every_loop():
    stats = {}
    canonicalize(hybrid_sparse.to_sdfg(simplify=True), stats=stats)
    assert stats["kernel"].endswith("hybrid_sparse")
    assert stats["loops_in"] == 2
    assert stats["seconds"] > 0
    # The recurrence a split exposes is lifted to a scan; the rest maps at level one.
    assert stats["outcomes"]["lift:LiftScans"] == 1, stats
    assert stats["outcomes"]["level1"] >= 1, stats
    assert not stats["remaining"], stats
    assert all(settled["stage"] and settled["unit"] for settled in stats["settled"])


def test_a_loop_left_sequential_names_its_proof():
    stats = {}
    canonicalize(carried_window.to_sdfg(simplify=True), stats=stats)
    assert [loop["outcome"] for loop in stats["remaining"]] == ["sequential_witness"], stats
    assert stats["classes"]["sequential"] == 1, stats
    assert stats["z3_seconds"] > 0, stats


def mixed_accumulations(first: str, second: str) -> LoopRegion:
    """``for i: a[0] = a[0] <first> x[i]; a[0] = a[0] <second> x[i]``, both as WCR writes."""
    sdfg = dace.SDFG("mixed_accumulations")
    sdfg.add_array("a", [1], dace.float64)
    sdfg.add_array("x", [20], dace.float64)
    loop = LoopRegion("loop", "i < 20", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("first", is_start_block=True)
    for operator in (first, second):
        tasklet = state.add_tasklet("fold", {"value"}, {"out"}, "out = value")
        state.add_edge(state.add_read("x"), None, tasklet, "value", dace.Memlet("x[i]"))
        state.add_edge(
            tasklet, "out", state.add_write("a"), None, dace.Memlet("a[0]", wcr=f"lambda p, q: p {operator} q")
        )
        state = loop.add_state_after(state, "second")
    sdfg.validate()
    return loop


@pytest.mark.parametrize("second, ordered", [("+", False), ("*", True)])
def test_accumulations_of_two_operators_into_one_element_are_a_conflict(second, ordered):
    """``a += x`` commutes with itself, not with ``a *= x``: the loop of both has an order to name."""
    assert (witness_search(mixed_accumulations("+", second)).label is not None) == ordered


def test_a_skewed_nest_is_level_two_and_times_isl():
    stats = {}
    canonicalize(wavefront.to_sdfg(simplify=True), stats=stats)
    assert stats["outcomes"]["level2"] >= 1, stats
    assert {loop["outcome"] for loop in stats["remaining"]} == {"wavefront"}, stats
    assert stats["classes"]["wavefront"] >= 1, stats
    assert stats["isl_seconds"] > 0, stats


def test_stats_append_one_json_line_and_change_nothing(tmp_path):
    path = tmp_path / "stats.jsonl"
    plain, recorded = (hybrid_sparse.to_sdfg(simplify=True) for _ in range(2))
    canonicalize(plain)
    canonicalize(recorded, stats=str(path))
    canonicalize(hybrid_sparse.to_sdfg(simplify=True), stats=str(path))
    lines = path.read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["kernel"].endswith("hybrid_sparse")
    assert plain.generate_code()[0].clean_code == recorded.generate_code()[0].clean_code


if __name__ == "__main__":
    import pathlib
    import tempfile

    test_stats_name_the_stage_of_every_loop()
    test_a_loop_left_sequential_names_its_proof()
    test_accumulations_of_two_operators_into_one_element_are_a_conflict("+", False)
    test_accumulations_of_two_operators_into_one_element_are_a_conflict("*", True)
    test_a_skewed_nest_is_level_two_and_times_isl()
    with tempfile.TemporaryDirectory() as directory:
        test_stats_append_one_json_line_and_change_nothing(pathlib.Path(directory))
