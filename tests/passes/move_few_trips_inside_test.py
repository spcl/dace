# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A map of few iterations that only repeats one long fold runs inside it."""

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.sdfg import nodes
from dace.transformation.passes.cpu_specialization.move_few_trips_inside import MoveFewTripsInside
from dace.transformation.passes.finalize.finalize import finalize_for_target

N = dace.symbol("N", dtype=dace.int64)
SUM = "lambda a, b: a + b"


def repeated_fold(name: str, trips: str = "5", target: str = "rho[g]") -> dace.SDFG:
    """``map a: { s = 2 * w[a]; map g: target += s * q[g] }``."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("w", [trips], dace.float64)
    sdfg.add_array("q", [N], dace.float64)
    sdfg.add_array("rho", [trips, N] if "a," in target else [N], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state()
    atoms, atoms_exit = state.add_map("atoms", {"a": f"0:{trips}"}, schedule=dtypes.ScheduleType.Default)
    grid, grid_exit = state.add_map("grid", {"g": "0:N"}, schedule=dtypes.ScheduleType.Default)
    weight = state.add_tasklet("weight", {"i"}, {"o"}, "o = 2 * i")
    fold = state.add_tasklet("fold", {"x", "y"}, {"o"}, "o = x * y")
    value = state.add_access("s")
    state.add_memlet_path(state.add_read("w"), atoms, weight, dst_conn="i", memlet=dace.Memlet("w[a]"))
    state.add_edge(weight, "o", value, None, dace.Memlet("s[0]"))
    state.add_memlet_path(value, grid, fold, dst_conn="x", memlet=dace.Memlet("s[0]"))
    state.add_memlet_path(state.add_read("q"), atoms, grid, fold, dst_conn="y", memlet=dace.Memlet("q[g]"))
    memlet = dace.Memlet(target, wcr=SUM)
    state.add_memlet_path(fold, grid_exit, atoms_exit, state.add_write("rho"), src_conn="o", memlet=memlet)
    sdfg.validate()
    return sdfg


def map_params(sdfg: dace.SDFG) -> list[tuple[str, ...]]:
    return sorted(tuple(n.map.params) for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))


# Reproducer: the atoms stayed outside as a loop, each trip read the whole table again (qe_addusxx_g, 64 threads: 8.1 ms,
# 5.9 ms in 1.1.10)
def test_the_team_shares_the_long_axis_out_once_and_repeats_inside():
    sdfg = repeated_fold("few_trips_inside")
    finalize_for_target(sdfg, "cpu", validate=True)
    teams = [
        (tuple(n.map.params), state.entry_node(n), state.parent_graph)
        for n, state in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.CPU_Multicore
    ]
    # One team, opened once: no map and no loop around it
    assert len(teams) == 1 and "a" not in teams[0][0] and teams[0][1:] == (None, sdfg), teams

    rng = np.random.default_rng(0)
    w, q, rho = rng.random(5), rng.random(1000), np.ones(1000)
    sdfg(w=w, q=q, rho=rho, N=1000)
    np.testing.assert_allclose(rho, 1 + 2 * w.sum() * q, rtol=1e-12)


def test_the_values_of_the_few_iterations_are_computed_ahead():
    sdfg = repeated_fold("few_trips_values")
    assert MoveFewTripsInside().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert map_params(sdfg) == [("a",), ("a", "g")]


@pytest.mark.parametrize(
    ("trips", "target"),
    [("N", "rho[g]"), ("5", "rho[a, g]"), ("5", "rho[0]")],
    ids=["many_trips", "own_rows", "shared_element"],
)
def test_other_nests_stay(trips: str, target: str):
    """Many iterations feed the team themselves, a target they index is no repetition, and a fold into one element
    is no share of the long map."""
    sdfg = repeated_fold(f"few_trips_stay_{trips}_{len(target)}", trips, target)
    assert MoveFewTripsInside().apply_pass(sdfg, {}) is None
    assert map_params(sdfg) == [("a",), ("g",)]


if __name__ == "__main__":
    test_the_team_shares_the_long_axis_out_once_and_repeats_inside()
    test_the_values_of_the_few_iterations_are_computed_ahead()
    for case in (("N", "rho[g]"), ("5", "rho[a, g]"), ("5", "rho[0]")):
        test_other_nests_stay(*case)
