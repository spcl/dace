# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""When a parallel map may start its team is decided where it is known: the ``if`` clause of OpenMP is left for sizes only
the run knows, and a loop that never gets a team is a sequential one, also in the generated code."""

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import DecideCpuParallelAxes
from dace.transformation.passes.cpu_specialization.hoist_parallel_region import HoistParallelRegion
from dace.transformation.passes.cpu_specialization.machine import give_team

N = dace.symbol("N", dtype=dace.int64)
MULTICORE, SEQUENTIAL = dtypes.ScheduleType.CPU_Multicore, dtypes.ScheduleType.Sequential


@pytest.mark.parametrize(
    "work, team, clause", [(1025, True, None), (1024, False, None), (0, False, None), (N, True, "N >= 1025")]
)
def test_only_a_size_nobody_knows_leaves_a_clause(work, team: bool, clause: str | None) -> None:
    shared = nodes.Map("shared", ["i"], dace.subsets.Range([(0, N - 1, 1)]))
    assert give_team(shared, work, 1025, dace.SDFG("nothing_known").facts()) == team
    assert (None if shared.omp_parallel_if is None else str(shared.omp_parallel_if)) == clause


def fill(region, name: str, size: str, schedule: dtypes.ScheduleType) -> dace.SDFGState:
    state = region.add_state(name, is_start_block=region.number_of_nodes() == 0)
    store = {"o": dace.Memlet(f"{name}[i]")}
    state.add_mapped_tasklet(name, {"i": f"0:{size}"}, {}, "o = 1", store, external_edges=True, schedule=schedule)
    return state


def schedules(sdfg: dace.SDFG) -> dict[str, dtypes.ScheduleType]:
    return {
        node.map.label: node.map.schedule
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry)
    }


@pytest.mark.parametrize(
    "size, schedule, guarded",
    [("Min(N, 100)", SEQUENTIAL, False), ("Max(N, 300)", MULTICORE, False), ("N", MULTICORE, True)],
)
def test_a_map_gets_the_schedule_its_bounds_decide(size: str, schedule: dtypes.ScheduleType, guarded: bool) -> None:
    sdfg = dace.SDFG("bounded_map")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [size], dace.float64)
    state = fill(sdfg, "a", size, dtypes.ScheduleType.Default)
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    (entry,) = [node for node in state.nodes() if isinstance(node, nodes.MapEntry)]
    assert entry.map.schedule == schedule
    assert (entry.map.omp_parallel_if is not None) == guarded


@pytest.mark.parametrize("other_map", [False, True])
def test_a_loop_whose_maps_never_fill_one_thread_gets_no_team(other_map: bool) -> None:
    """1000 iterations are less than one thread's share. Between the maps of an outer loop the team got ``if(false)``,
    alone it took every thread."""
    sdfg = dace.SDFG(f"small_shares_{other_map}")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [1000], dace.float64)
    sdfg.add_array("b", ["N"], dace.float64)
    steps = LoopRegion("steps", "t < 3 and b[0] < 3", "t", "t = 0", "t = t + 1")
    sdfg.add_node(steps, is_start_block=True)
    sweeps = LoopRegion("sweeps", "s < 2", "s", "s = 0", "s = s + 1")
    steps.add_node(sweeps, is_start_block=True)
    fill(sweeps, "a", "1000", MULTICORE)
    if other_map:
        steps.add_edge(sweeps, fill(steps, "b", "N", MULTICORE), dace.InterstateEdge())
    HoistParallelRegion().apply_pass(sdfg, {})
    assert schedules(sdfg) == {"a_map": SEQUENTIAL} | ({"b_map": MULTICORE} if other_map else {})
    assert "if(false)" not in sdfg.generate_code()[0].clean_code
    a, b = np.zeros(1000), np.zeros(8)
    sdfg(a=a, b=b, N=8)
    assert (a == 1).all() and (b == other_map).all()


def rows_in_a_loop(rows: str, columns: str, code: str = "o = 1", other_map: bool = False) -> dace.SDFG:
    """``for t < 3 and b[0] < 3 { for s < 2 { shared map i in 0:rows { map j in columns: a[i, j] = 1 } }; map over b }``."""
    sdfg = dace.SDFG("rows_in_a_loop")
    for name in ("N", "M"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("a", ["Max(M, 1000)", "N"], dace.float64)
    sdfg.add_array("b", ["N"], dace.float64)
    steps = LoopRegion("steps", "t < 3 and b[0] < 3", "t", "t = 0", "t = t + 1")
    sdfg.add_node(steps, is_start_block=True)
    sweeps = LoopRegion("sweeps", "s < 2", "s", "s = 0", "s = s + 1")
    steps.add_node(sweeps, is_start_block=True)
    state = sweeps.add_state("body", is_start_block=True)
    rows_entry, rows_exit = state.add_map("rows", {"i": f"0:{rows}"}, schedule=MULTICORE)
    entry, exit_ = state.add_map("columns", {"j": columns}, schedule=SEQUENTIAL)
    tasklet = state.add_tasklet("store", {}, {"o"}, code)
    state.add_nedge(rows_entry, entry, dace.Memlet())
    state.add_nedge(entry, tasklet, dace.Memlet())
    path = (tasklet, exit_, rows_exit, state.add_write("a"))
    state.add_memlet_path(*path, src_conn="o", memlet=dace.Memlet("a[i, j]"))
    if other_map:
        steps.add_edge(sweeps, fill(steps, "b", "N", MULTICORE), dace.InterstateEdge())
    HoistParallelRegion().apply_pass(sdfg, {})
    return sdfg


def team(sdfg: dace.SDFG) -> nodes.Map | None:
    maps = [node.map for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)]
    return next((shared for shared in maps if shared.schedule == dtypes.ScheduleType.CPU_Persistent), None)


@pytest.mark.parametrize("columns", ["i:N", "i*8:Min(N, (i+1)*8)"])
def test_rows_of_unknown_length_keep_their_team(columns: str) -> None:
    """1000 rows of ``i:N`` counted as 1000 iterations, and all of them ran on one thread for any ``N``."""
    sdfg = rows_in_a_loop("1000", columns)
    assert schedules(sdfg)["rows"] == MULTICORE
    assert team(sdfg).omp_team_work.subs({"N": 10**6}) >= 1000


def test_a_reopened_team_compares_the_work_of_the_longest_rows() -> None:
    """The team started ``if((M) >= 1025)``: 1000 rows of a million elements ran on one thread."""
    clause = team(rows_in_a_loop("M", "i:N", other_map=True)).omp_parallel_if
    text = clause.as_string if hasattr(clause, "as_string") else str(clause)
    assert eval(text, {"M": 1000, "N": 10**6, "Max": max, "Min": min})
    assert not eval(text, {"M": 10, "N": 10, "Max": max, "Min": min})


@pytest.mark.parametrize("code, one_thread", [("o = sqrt(2.0)", True), ("o = simulate(i)", False)])
def test_few_iterations_of_unknown_cost_keep_their_team(code: str, one_thread: bool) -> None:
    sdfg = rows_in_a_loop("100", "0:8", code)
    assert schedules(sdfg)["rows"] == (SEQUENTIAL if one_thread else MULTICORE)
    reopened = team(rows_in_a_loop("M", "0:8", code, other_map=True))
    assert (reopened.omp_parallel_if is not None) == one_thread


def test_few_iterations_around_a_loop_keep_their_team() -> None:
    """Each of 1000 iterations runs three trips of a loop: more than one thread's share."""
    sdfg = dace.SDFG("few_iterations_around_a_loop")
    sdfg.add_array("a", [1000, 3], dace.float64)
    sweeps = LoopRegion("sweeps", "s < 2", "s", "s = 0", "s = s + 1")
    sdfg.add_node(sweeps, is_start_block=True)
    state = sweeps.add_state("body", is_start_block=True)
    body = dace.SDFG("body")
    body.add_symbol("i", dace.int64)
    body.add_array("b", [1000, 3], dace.float64)
    trips = LoopRegion("trips", "k < 3", "k", "k = 0", "k = k + 1")
    body.add_node(trips, is_start_block=True)
    store = trips.add_state("store", is_start_block=True)
    store.add_edge(
        store.add_tasklet("one", {}, {"o"}, "o = 1"), "o", store.add_write("b"), None, dace.Memlet("b[i, k]")
    )
    entry, exit_ = state.add_map("rows", {"i": "0:1000"}, schedule=MULTICORE)
    nest = state.add_nested_sdfg(body, {}, {"b"}, {"i": "i"})
    state.add_nedge(entry, nest, dace.Memlet())
    state.add_memlet_path(nest, exit_, state.add_write("a"), src_conn="b", memlet=dace.Memlet("a[i, 0:3]"))
    HoistParallelRegion().apply_pass(sdfg, {})
    assert schedules(sdfg)["rows"] == MULTICORE


if __name__ == "__main__":
    pytest.main([__file__])
