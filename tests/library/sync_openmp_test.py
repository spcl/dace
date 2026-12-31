# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The ``OpenMP`` implementation of the ``Sync`` library node: ``#pragma omp barrier`` for the team of a
``CPU_Persistent`` region, nothing where one thread runs, and an error inside a worksharing map."""

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.sync import Sync, SyncScope

NTHREADS = 4


def phases_sdfg(name: str, schedule: dace.ScheduleType, scope: SyncScope, implementation: str = "OpenMP") -> dace.SDFG:
    """Thread ``t`` writes ``A[t]``, waits at the barrier, then reads its neighbor's ``A[(t + 1) % 4]``."""
    inner = dace.SDFG(f"{name}_phases")
    inner.add_symbol("t", dace.int64)
    inner.add_array("A", (NTHREADS,), dace.float64)
    inner.add_array("B", (NTHREADS,), dace.float64)
    write = inner.add_state("write", is_start_block=True)
    task = write.add_tasklet("write", {}, {"a"}, "a = t + 1")
    write.add_edge(task, "a", write.add_write("A"), None, dace.Memlet("A[t]"))
    wait = inner.add_state_after(write, "wait")
    barrier = Sync("barrier", scope=scope)
    barrier.implementation = implementation
    wait.add_node(barrier)
    read = inner.add_state_after(wait, "read")
    task = read.add_tasklet("read", {"a"}, {"b"}, "b = a")
    read.add_edge(read.add_read("A"), None, task, "a", dace.Memlet(f"A[(t + 1) % {NTHREADS}]"))
    read.add_edge(task, "b", read.add_write("B"), None, dace.Memlet("B[t]"))

    sdfg = dace.SDFG(name)
    sdfg.add_array("A", (NTHREADS,), dace.float64)
    sdfg.add_array("B", (NTHREADS,), dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("team", {"t": f"0:{NTHREADS}"}, schedule=schedule)
    if schedule in dace.dtypes.CPU_SCHEDULES:
        entry.map.schedule = schedule.replace(num_threads=NTHREADS)
    nsdfg = state.add_nested_sdfg(inner, {"A": None}, {"A": None, "B": None}, symbol_mapping={"t": "t"})
    state.add_memlet_path(state.add_read("A"), entry, nsdfg, dst_conn="A", memlet=dace.Memlet(f"A[0:{NTHREADS}]"))
    for out in ("A", "B"):
        state.add_memlet_path(
            nsdfg, exit_, state.add_write(out), src_conn=out, memlet=dace.Memlet(f"{out}[0:{NTHREADS}]")
        )
    return sdfg


def test_team_barrier_orders_the_phases():
    sdfg = phases_sdfg("omp_team_barrier", dace.ScheduleType.CPU_Persistent, SyncScope.BLOCK)
    code = sdfg.generate_code()[0].clean_code
    assert "#pragma omp parallel num_threads(4)" in code
    assert code.count("#pragma omp barrier") == 1

    a, b = np.zeros(NTHREADS), np.zeros(NTHREADS)
    sdfg(A=a, B=b)
    assert np.array_equal(a, np.arange(1, NTHREADS + 1))
    assert np.array_equal(b, np.roll(np.arange(1, NTHREADS + 1), -1))


def test_warp_barrier_on_a_cpu_waits_for_nobody():
    sdfg = phases_sdfg("omp_warp_barrier", dace.ScheduleType.CPU_Persistent, SyncScope.WARP)
    assert "#pragma omp barrier" not in sdfg.generate_code()[0].clean_code


def test_one_thread_needs_no_barrier():
    sdfg = phases_sdfg("omp_sequential_barrier", dace.ScheduleType.Sequential, SyncScope.BLOCK)
    assert "#pragma omp barrier" not in sdfg.generate_code()[0].clean_code
    sdfg.compile()


def test_worksharing_map_cannot_hold_a_barrier():
    sdfg = phases_sdfg("omp_worksharing_barrier", dace.ScheduleType.CPU_Multicore, SyncScope.BLOCK)
    with pytest.raises(ValueError, match="worksharing"):
        sdfg.expand_library_nodes()


def test_grid_barrier_in_a_team_is_a_team_barrier():
    sdfg = phases_sdfg("omp_grid_barrier", dace.ScheduleType.CPU_Persistent, SyncScope.GRID)
    assert sdfg.generate_code()[0].clean_code.count("#pragma omp barrier") == 1


def test_an_automatic_barrier_in_a_team_is_a_team_barrier():
    """``Auto`` picks the OpenMP barrier inside a CPU team rather than the GPU grid barrier."""
    sdfg = phases_sdfg("omp_auto_barrier", dace.ScheduleType.CPU_Persistent, SyncScope.GRID, implementation="Auto")
    code = sdfg.generate_code()[0].clean_code
    assert code.count("#pragma omp barrier") == 1 and "cooperative_groups" not in code


N = 64


def two_loops_sdfg(name: str, read: str, barrier: bool, split: bool = False) -> dace.SDFG:
    """A team runs ``A[i] = x[i] + 1`` then ``B[i] = 2 * A[read]``, two static ``omp for`` loops over ``0:N`` in one
    state with no barrier between them, and, with ``barrier``, a grid ``Sync`` in a state after them. ``split`` puts the
    second loop into a state of its own."""
    body = dace.SDFG(f"{name}_body")
    for array, size in (("x", N), ("A", N + 1), ("B", N)):
        body.add_array(array, (size,), dace.float64)
    stage = body.add_state("stage", is_start_block=True)
    a_node = stage.add_access("A")
    for label, inputs, code, outputs, input_nodes, output_nodes in (
        ("first", {"v": dace.Memlet("x[i]")}, "a = v + 1", {"a": dace.Memlet("A[i]")}, {}, {"A": a_node}),
        ("second", {"a": dace.Memlet(f"A[{read}]")}, "b = 2 * a", {"b": dace.Memlet("B[i]")}, {"A": a_node}, {}),
    ):
        if split and label == "second":
            stage = body.add_state_after(stage, "stage_two")
            a_node = stage.add_access("A")
            input_nodes = {"A": a_node}
        tasklet, entry, exit_ = stage.add_mapped_tasklet(
            label,
            {"i": f"0:{N}"},
            inputs,
            code,
            outputs,
            schedule=dace.ScheduleType.CPU_Multicore,
            input_nodes=input_nodes,
            output_nodes=output_nodes,
            external_edges=True,
        )
        entry.map.schedule = entry.map.schedule.replace(schedule=dace.OMPScheduleType.Static)
    if barrier:
        body.add_state_after(stage, "wait").add_node(Sync("barrier", scope=SyncScope.GRID))

    sdfg = dace.SDFG(name)
    for array, size in (("x", N), ("A", N + 1), ("B", N)):
        sdfg.add_array(array, (size,), dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("team", {"t": "0:1"}, schedule=dace.ScheduleType.CPU_Persistent)
    if schedule in dace.dtypes.CPU_SCHEDULES:
        entry.map.schedule = schedule.replace(num_threads=NTHREADS)
    nsdfg = state.add_nested_sdfg(body, {"x": None, "A": None}, {"A": None, "B": None})
    for array in ("x", "A"):
        state.add_memlet_path(
            state.add_read(array),
            entry,
            nsdfg,
            dst_conn=array,
            memlet=dace.Memlet.from_array(array, sdfg.arrays[array]),
        )
    for array in ("A", "B"):
        state.add_memlet_path(
            nsdfg,
            exit_,
            state.add_write(array),
            src_conn=array,
            memlet=dace.Memlet.from_array(array, sdfg.arrays[array]),
        )
    return sdfg


def test_loops_of_a_region_with_explicit_barriers_end_without_their_own():
    """The team holds a ``Sync``, so its producer placed every barrier: both loops are ``nowait``. The second reads
    only the element the same iteration of the first wrote, and a static schedule gives a thread the same iterations
    of both, so no barrier is missing."""
    sdfg = two_loops_sdfg("omp_explicit_barriers", "i", barrier=True)
    sdfg.validate()
    code = sdfg.generate_code()[0].clean_code
    assert code.count("nowait schedule(static)") == 2 and code.count("#pragma omp barrier") == 1

    x, a, b = np.arange(N, dtype=np.float64), np.zeros(N + 1), np.zeros(N)
    sdfg(x=x, A=a, B=b)
    assert np.array_equal(b, 2 * (x + 1))


def test_a_loop_reading_another_iterations_element_without_a_barrier_is_refused():
    sdfg = two_loops_sdfg("omp_explicit_barriers_race", "i + 1", barrier=True)
    sdfg.validate()
    with pytest.raises(dace.sdfg.InvalidSDFGError, match="first_map .* second_map .* shares A"):
        sdfg.generate_code()


# Reproducer (never remove): a loop without its barrier raced with a loop of the next state, which validation never
# looked at (sync nowait_violations, B12 review)
@pytest.mark.parametrize("read,refused", [("i + 1", True), ("i", False)])
def test_a_loop_of_the_next_state_needs_the_barrier_too(read, refused):
    sdfg = two_loops_sdfg(f"omp_split_{'race' if refused else 'same'}", read, barrier=True, split=True)
    sdfg.validate()
    if refused:
        with pytest.raises(dace.sdfg.InvalidSDFGError, match="first_map .* second_map .* shares A"):
            sdfg.generate_code()
    else:
        sdfg.generate_code()


def test_loops_of_a_region_without_barriers_keep_their_own():
    sdfg = two_loops_sdfg("omp_implicit_barriers", "i + 1", barrier=False)
    sdfg.validate()
    code = sdfg.generate_code()[0].clean_code
    assert code.count("schedule(static)") == 2 and "nowait" not in code


if __name__ == "__main__":
    test_team_barrier_orders_the_phases()
    test_warp_barrier_on_a_cpu_waits_for_nobody()
    test_one_thread_needs_no_barrier()
    test_worksharing_map_cannot_hold_a_barrier()
    test_grid_barrier_in_a_team_is_a_team_barrier()
    test_an_automatic_barrier_in_a_team_is_a_team_barrier()
    test_loops_of_a_region_with_explicit_barriers_end_without_their_own()
    test_a_loop_reading_another_iterations_element_without_a_barrier_is_refused()
    test_loops_of_a_region_without_barriers_keep_their_own()
