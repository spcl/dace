# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The finalization refuses a graph that starts an OpenMP team inside another one: the inner team has one thread, so
every thread of the outer one would run all of its iterations."""

from unittest import mock

import pytest

import dace
from dace.libraries.standard.nodes import Reduce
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


def test_worksharing_loops_of_one_team_are_accepted():
    assert_no_nested_parallel_maps(scatter_in_one_team(), CPU)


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
    assert_no_nested_parallel_maps(sdfg, CPU)
    node.implementation = "thread_private"
    with pytest.raises(ValueError, match="ScatterReduce"):
        assert_no_nested_parallel_maps(sdfg, CPU)


@pytest.mark.parametrize("outer", [dace.ScheduleType.CPU_Multicore, dace.ScheduleType.CPU_Persistent])
def test_a_parallel_library_node_inside_a_parallel_map_is_refused(outer: dace.ScheduleType):
    inner = dace.SDFG("row_sum")
    inner.add_array("row", [N], dace.float64)
    inner.add_array("total", [1], dace.float64)
    body = inner.add_state()
    reduction = body.add_reduce("lambda a, b: a + b", None, 0.0)
    assert isinstance(reduction, Reduce)
    body.add_nedge(body.add_read("row"), reduction, dace.Memlet("row[0:N]"))
    body.add_nedge(reduction, body.add_write("total"), dace.Memlet("total[0]"))

    sdfg = dace.SDFG("row_sums")
    sdfg.add_array("a", [M, N], dace.float64)
    sdfg.add_array("sums", [M], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"i": "0:M"}, schedule=outer)
    nested = state.add_nested_sdfg(inner, {"row"}, {"total"}, {"N": "N"})
    state.add_memlet_path(state.add_read("a"), entry, nested, dst_conn="row", memlet=dace.Memlet("a[i, 0:N]"))
    state.add_memlet_path(nested, exit_node, state.add_write("sums"), src_conn="total", memlet=dace.Memlet("sums[i]"))

    reduction.schedule = dace.ScheduleType.Sequential
    assert_no_nested_parallel_maps(sdfg, CPU)
    reduction.schedule = dace.ScheduleType.CPU_Multicore
    with pytest.raises(ValueError, match="Nested parallelism: CPU_Multicore Reduce"):
        assert_no_nested_parallel_maps(sdfg, CPU)


def test_the_finalization_checks_without_validation():
    sdfg = scatter_in_one_team()
    with blind_to_outer_states():
        scatter_reduce_passes.privatize_cpu_scatters(sdfg)
    with pytest.raises(ValueError, match="Nested parallelism"):
        finalize_for_target(sdfg, "cpu", validate=False)
