# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Decide fork/join parallelism: region guards and hoisted team caps."""

import numpy as np
import sympy

import dace
from dace import dtypes
from dace.sdfg import nodes as nd
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.cpu_specialization.decide_fork_join_parallelism import DecideForkJoinParallelism
from dace.transformation.passes.cpu_specialization.hoist_parallel_region import HoistParallelRegion

N = dace.symbol("N")


def one_map_sdfg(name, shape, ranges):
    sdfg = dace.SDFG(name)
    for dim in shape:
        for sym in dace.symbolic.free_symbols_and_functions(dim):
            label = str(sym)
            if label not in sdfg.symbols and label not in sdfg.arrays:
                sdfg.add_symbol(label, dace.int64)
    sdfg.add_array("a", shape, dace.float64)
    state = sdfg.add_state("body", is_start_block=True)
    state.add_mapped_tasklet(
        "body",
        {f"__i{i}": r for i, r in enumerate(ranges)},
        {},
        "out = 1.0",
        {"out": dace.Memlet("a[__i0]")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def test_importable_as_registered_pass():
    from dace.transformation import pass_pipeline as ppl

    assert issubclass(DecideForkJoinParallelism, ppl.Pass)
    assert DecideForkJoinParallelism().modifies() & ppl.Modifies.Nodes


def test_default_zero_leaves_symbolic_parallel_without_guard():
    sdfg = one_map_sdfg("fork_join_default", [N], ["0:N"])
    assert DecideForkJoinParallelism().apply_pass(sdfg, {}) is None
    entry = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nd.MapEntry))
    assert entry.map.schedule == dtypes.ScheduleType.CPU_Multicore
    assert entry.map.omp_parallel_if is None


def test_pinned_threshold_guards_symbolic_and_clears_at_zero():
    sdfg = one_map_sdfg("fork_join_guarded", [N], ["0:N"])
    with dace.config.set_temporary("compiler", "cpu", "parallel_min_work_per_region", value=256):
        assert DecideForkJoinParallelism().apply_pass(sdfg, {}) == 1
    entry = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nd.MapEntry))
    assert entry.map.omp_parallel_if is not None
    assert "256" in str(entry.map.omp_parallel_if)
    with dace.config.set_temporary("compiler", "cpu", "parallel_min_work_per_region", value=0):
        assert DecideForkJoinParallelism().apply_pass(sdfg, {}) == 1
    assert entry.map.omp_parallel_if is None
    assert DecideForkJoinParallelism().apply_pass(sdfg, {}) is None


def loop_region(container, label, end, var="it"):
    region = LoopRegion(
        label,
        initialize_expr=f"{var} = 0",
        condition_expr=f"{var} < {end}",
        update_expr=f"{var} = {var} + 1",
        loop_var=var,
    )
    container.add_node(region, is_start_block=len(container.nodes()) == 0)
    return region


def test_team_capped_once_and_idempotent():
    sdfg = dace.SDFG("fork_join_team")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    outer = loop_region(sdfg, "outer", "N")
    state = outer.add_state("body", is_start_block=True)
    entry, exit_node = state.add_map("m", {"i": "0:N"}, schedule=dtypes.ScheduleType.CPU_Multicore)
    tasklet = state.add_tasklet("t", {}, {"out"}, "out = 1.0")
    state.add_nedge(entry, tasklet, dace.Memlet())
    state.add_edge(tasklet, "out", exit_node, "IN_a", dace.Memlet("a[i]"))
    exit_node.add_in_connector("IN_a")
    exit_node.add_out_connector("OUT_a")
    state.add_edge(exit_node, "OUT_a", state.add_write("a"), None, dace.Memlet("a[0:N]"))
    sdfg.validate()
    with dace.config.set_temporary("compiler", "cpu", "parallel_min_work_per_thread", value=1024):
        assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
        team = next(
            n
            for n, _ in sdfg.all_nodes_recursive()
            if isinstance(n, nd.MapEntry) and n.map.schedule == dtypes.ScheduleType.CPU_Persistent
        )
        raw = team.map.omp_team_work
        assert raw == sympy.Max(0, N) / 1024
        assert DecideForkJoinParallelism().apply_pass(sdfg, {}) is None


def test_team_baked_from_raw_when_hoist_ran_unbounded():
    sdfg = dace.SDFG("fork_join_team_raw")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    state = sdfg.add_state("body", is_start_block=True)
    entry, _ = state.add_map("team", {"i": "0:1"}, schedule=dtypes.ScheduleType.CPU_Persistent)
    entry.map.omp_team_work = sympy.Max(0, N)
    with dace.config.set_temporary("compiler", "cpu", "parallel_min_work_per_thread", value=1024):
        assert DecideForkJoinParallelism().apply_pass(sdfg, {}) == 1
        assert entry.map.omp_team_work == sympy.Max(0, N) / 1024
        assert DecideForkJoinParallelism().apply_pass(sdfg, {}) is None


def test_guard_and_team_numerics_match_reference():
    sdfg = one_map_sdfg("fork_join_numeric", [N], ["0:N"])
    with dace.config.set_temporary("compiler", "cpu", "parallel_min_work_per_region", value=256):
        DecideForkJoinParallelism().apply_pass(sdfg, {})
    for count in (12, 4096):
        out = np.zeros(count)
        sdfg(a=out, N=count)
        assert np.array_equal(out, np.ones(count))


if __name__ == "__main__":
    test_importable_as_registered_pass()
    test_default_zero_leaves_symbolic_parallel_without_guard()
    test_pinned_threshold_guards_symbolic_and_clears_at_zero()
    test_team_capped_once_and_idempotent()
    test_team_baked_from_raw_when_hoist_ran_unbounded()
    test_guard_and_team_numerics_match_reference()
