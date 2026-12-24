# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The finalization judges a graph that starts an OpenMP team inside another one, which then has one thread. It refuses the
graph where every thread of the outer team would run the inner one and write the same memory, and warns where the
values stay right."""

import warnings
from unittest import mock

import pytest

import dace
from dace.libraries.standard.nodes.scatter_reduce import ScatterReduce
from dace.transformation.passes.analysis import scatter_privatization
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import assert_no_nested_parallel_maps, finalize_for_target
from dace.transformation.passes.gpu_specialization import scatter_reduce_passes

N = dace.symbol("N")
M = dace.symbol("M")
CPU = dace.DeviceType.CPU


@dace.program
def indirect_sum(ip: dace.int64[N], src: dace.float64[N], bins: dace.float64[M]):
    for i in range(N):
        bins[ip[i]] += src[i]


def scatter_in_one_team() -> dace.SDFG:
    """A scatter with a copy of its rows per thread: worksharing loops nested in one ``CPU_Persistent`` map."""
    sdfg = indirect_sum.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, target="cpu")
    with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
        assert scatter_reduce_passes.privatize_cpu_scatters(sdfg) == 1
    return sdfg


def blind_to_outer_states():
    """The lift as it was when it did not see the team around the nested SDFG that holds a map."""
    return mock.patch.object(scatter_reduce_passes, "enclosing_maps", lambda entry, state: [])


def accept_silently(sdfg: dace.SDFG) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert_no_nested_parallel_maps(sdfg, CPU)


def test_worksharing_loops_of_one_team_are_accepted():
    accept_silently(scatter_in_one_team())


def test_a_scatter_lifted_again_inside_its_team_is_refused():
    sdfg = scatter_in_one_team()
    with blind_to_outer_states():
        assert scatter_reduce_passes.privatize_cpu_scatters(sdfg) == 1
    with pytest.raises(ValueError, match="Nested parallelism: CPU_Persistent map"):
        assert_no_nested_parallel_maps(sdfg, CPU)


def test_a_scatter_node_with_a_copy_per_thread_inside_a_team_is_refused():
    sdfg = scatter_in_one_team()
    with blind_to_outer_states():
        assert scatter_reduce_passes.LiftCPUScatterToScatterReduce().apply_pass(sdfg, {}) == 1
    [node] = [n for n, owner in sdfg.all_nodes_recursive() if isinstance(n, ScatterReduce)]
    node.implementation = "atomics"
    accept_silently(sdfg)
    node.implementation = "thread_private"
    with pytest.raises(ValueError, match="ScatterReduce"):
        assert_no_nested_parallel_maps(sdfg, CPU)


def row_sums(outer: dace.ScheduleType, reduction: dace.ScheduleType, keeps_total: bool = False) -> dace.SDFG:
    """``sums[i] = sum(a[i, :])`` by a ``Reduce`` in the nested SDFG of a map over ``i``; with ``keeps_total`` the Reduce
    writes a transient of the nested SDFG, which a tasklet copies out."""
    inner = dace.SDFG("row_sum")
    inner.add_array("row", [N], dace.float64)
    inner.add_array("total", [1], dace.float64)
    body = inner.add_state()
    node = body.add_reduce("lambda a, b: a + b", None, 0.0)
    node.schedule = reduction
    body.add_nedge(body.add_read("row"), node, dace.Memlet("row[0:N]"))
    if keeps_total:
        inner.add_transient("own", [1], dace.float64)
        own = body.add_access("own")
        copy = body.add_tasklet("copy", {"x"}, {"y"}, "y = x")
        body.add_nedge(node, own, dace.Memlet("own[0]"))
        body.add_edge(own, None, copy, "x", dace.Memlet("own[0]"))
        body.add_edge(copy, "y", body.add_write("total"), None, dace.Memlet("total[0]"))
    else:
        body.add_nedge(node, body.add_write("total"), dace.Memlet("total[0]"))

    sdfg = dace.SDFG("row_sums")
    sdfg.add_array("a", [M, N], dace.float64)
    sdfg.add_array("sums", [M], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"i": "0:M"}, schedule=outer)
    nested = state.add_nested_sdfg(inner, {"row"}, {"total"}, {"N": "N"})
    state.add_memlet_path(state.add_read("a"), entry, nested, dst_conn="row", memlet=dace.Memlet("a[i, 0:N]"))
    state.add_memlet_path(nested, exit_node, state.add_write("sums"), src_conn="total", memlet=dace.Memlet("sums[i]"))
    return sdfg


@pytest.mark.parametrize("outer", [dace.ScheduleType.CPU_Multicore, dace.ScheduleType.CPU_Persistent])
def test_a_sequential_library_node_inside_a_parallel_map_is_accepted(outer: dace.ScheduleType):
    accept_silently(row_sums(outer, dace.ScheduleType.Sequential))


def test_a_parallel_library_node_that_writes_what_its_team_shares_is_refused():
    sdfg = row_sums(dace.ScheduleType.CPU_Persistent, dace.ScheduleType.CPU_Multicore)
    with pytest.raises(ValueError, match="CPU_Multicore Reduce .* write sums"):
        assert_no_nested_parallel_maps(sdfg, CPU)


def test_a_parallel_library_node_that_writes_memory_of_its_thread_warns():
    sdfg = row_sums(dace.ScheduleType.CPU_Persistent, dace.ScheduleType.CPU_Multicore, keeps_total=True)
    with pytest.warns(UserWarning, match="repeats all of it on memory of its own"):
        assert_no_nested_parallel_maps(sdfg, CPU)


def test_a_library_node_that_writes_a_buffer_of_the_whole_program_is_refused():
    sdfg = row_sums(dace.ScheduleType.CPU_Persistent, dace.ScheduleType.CPU_Multicore, keeps_total=True)
    [inner] = [nested for nested in sdfg.all_sdfgs_recursive() if nested is not sdfg]
    inner.arrays["own"].lifetime = dace.AllocationLifetime.Persistent
    with pytest.raises(ValueError, match="write own"):
        assert_no_nested_parallel_maps(sdfg, CPU)


def test_a_parallel_library_node_inside_a_parallel_loop_warns():
    sdfg = row_sums(dace.ScheduleType.CPU_Multicore, dace.ScheduleType.CPU_Multicore)
    with pytest.warns(UserWarning, match="One thread runs it, once per iteration"):
        assert_no_nested_parallel_maps(sdfg, CPU)


def test_the_finalization_checks_without_validation():
    sdfg = scatter_in_one_team()
    with blind_to_outer_states():
        scatter_reduce_passes.privatize_cpu_scatters(sdfg)
    with pytest.raises(ValueError, match="Nested parallelism"):
        finalize_for_target(sdfg, "cpu", validate=False)
