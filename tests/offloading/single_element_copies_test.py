# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A single-element copy moves into the map that reads it, unless the map takes it as something other than data."""

import sys

import numpy as np
import pytest
from shared_graphs import copy_that_adds_to_an_array, dots_added_up_by_a_host_map, kernel_range_read_from_an_array

import dace
from dace import Memlet
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.offloading import OffloadToAccelerator
from dace.transformation.passes.offloading.single_element import read_elements_in_kernels

LENGTH = 16


def copy_into_map(dynamic_range: bool) -> tuple[dace.SDFG, dace.nodes.MapEntry]:
    """``L[0] -> s -> map``, where ``s`` is the extent of the map (a dynamic input) or a value its tasklet reads."""
    sdfg = dace.SDFG(f"copy_into_map_{dynamic_range}")
    sdfg.add_array("L", [1], dace.int32)
    sdfg.add_array("out", [LENGTH], dace.float64)
    sdfg.add_scalar("s", dace.int32, transient=True)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:n" if dynamic_range else f"0:{LENGTH}"})
    scalar = state.add_access("s")
    state.add_edge(state.add_read("L"), None, scalar, None, Memlet("L[0]"))
    if dynamic_range:
        entry.add_in_connector("n")
        state.add_edge(scalar, None, entry, "n", Memlet("s[0]"))
        tasklet = state.add_tasklet("t", {}, {"o"}, "o = 1.0")
        state.add_edge(entry, None, tasklet, None, Memlet())
    else:
        tasklet = state.add_tasklet("t", {"v"}, {"o"}, "o = v")
        entry.add_in_connector("IN_s")
        entry.add_out_connector("OUT_s")
        state.add_edge(scalar, None, entry, "IN_s", Memlet("s[0]"))
        state.add_edge(entry, "OUT_s", tasklet, "v", Memlet("s[0]"))
    exit_.add_in_connector("IN_out")
    exit_.add_out_connector("OUT_out")
    state.add_edge(tasklet, "o", exit_, "IN_out", Memlet("out[i]"))
    state.add_edge(exit_, "OUT_out", state.add_write("out"), None, Memlet(f"out[0:{LENGTH}]"))
    sdfg.validate()
    return sdfg, entry


def test_a_copy_read_through_a_pass_through_connector_moves_into_the_map():
    sdfg, entry = copy_into_map(dynamic_range=False)

    read_elements_in_kernels(sdfg)

    sdfg.validate()
    (edge,) = [e for e in sdfg.start_state.in_edges(entry) if not e.data.is_empty()]
    assert isinstance(edge.src, dace.nodes.AccessNode) and edge.src.data == "L", edge.src


def test_a_copy_feeding_a_dynamic_map_input_stays_where_it_is():
    """Moving it drops the connector the map range names, which turns ``n`` into a free symbol."""
    sdfg, entry = copy_into_map(dynamic_range=True)

    read_elements_in_kernels(sdfg)

    assert "n" in entry.in_connectors, sorted(entry.in_connectors)
    (edge,) = [e for e in sdfg.start_state.in_edges(entry) if e.dst_conn == "n"]
    assert edge.src.data == "s", edge.src


# Reproducer (never remove): an ordering edge into a scalar became an empty memlet on a data connector (ac20c6ffd0)
def test_an_ordering_edge_into_a_scalar_is_not_a_copy():
    """``X -(empty)-> s -> map`` orders ``s`` after ``X`` and copies nothing; routed through the map it would be an empty
    memlet on a data connector, which breaks connector type inference (ICON velocity tendencies, ``maxvcfl -> dtime``)."""
    sdfg, entry = copy_into_map(dynamic_range=False)
    state = sdfg.start_state
    (copy,) = [e for e in state.edges() if isinstance(e.src, dace.nodes.AccessNode) and e.src.data == "L"]
    state.remove_edge(copy)
    state.add_nedge(copy.src, copy.dst, Memlet())

    read_elements_in_kernels(sdfg)

    sdfg.validate()
    (edge,) = [e for e in state.in_edges(entry) if e.dst_conn == "IN_s"]
    assert edge.src.data == "s" and not edge.data.is_empty(), edge


# Reproducer (never remove): code generation refuses to accumulate from device to device or host memory (#2553)
@pytest.mark.parametrize("build", [copy_that_adds_to_an_array, dots_added_up_by_a_host_map])
def test_no_copy_accumulates(build):
    sdfg = build()
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    accumulating = [
        edge
        for nested in sdfg.all_sdfgs_recursive()
        for state in nested.states()
        for edge in state.edges()
        if edge.data.wcr is not None
    ]
    assert accumulating, "the sum is lost"
    assert not any(
        isinstance(edge.src, dace.nodes.AccessNode) and isinstance(edge.dst, dace.nodes.AccessNode)
        for edge in accumulating
    )


# Reproducer (never remove): the host read the range of the kernel it launches through a device pointer (#2553)
@pytest.mark.parametrize("written_by_a_kernel", [False, True])
def test_the_host_reads_a_kernel_range_from_host_memory(written_by_a_kernel):
    sdfg = kernel_range_read_from_an_array(written_by_a_kernel)
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    ((entry, state),) = [
        (node, state)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and node.map.label == "scale"
    ]
    (edge,) = [edge for edge in state.in_edges(entry) if edge.dst_conn == "end"]
    assert sdfg.arrays[edge.data.data].storage == dace.StorageType.Default


@pytest.mark.gpu
@pytest.mark.parametrize("written_by_a_kernel", [False, True])
def test_a_kernel_range_read_from_an_array_computes_what_numpy_computes(written_by_a_kernel):
    sdfg = kernel_range_read_from_an_array(written_by_a_kernel)
    sdfg.apply_gpu_transformations()
    A, B = np.random.default_rng(0).random(8), np.zeros(8)
    sdfg(A=A, B=B, N=8)
    extent = 5 if written_by_a_kernel else 3
    np.testing.assert_array_equal(B, np.where(np.arange(8) < extent, 4 * A, 0))


if __name__ == "__main__":
    test_a_copy_read_through_a_pass_through_connector_moves_into_the_map()
    test_a_copy_feeding_a_dynamic_map_input_stays_where_it_is()
    test_an_ordering_edge_into_a_scalar_is_not_a_copy()
    test_no_copy_accumulates(copy_that_adds_to_an_array)
    test_no_copy_accumulates(dots_added_up_by_a_host_map)
    for written_by_a_kernel in (False, True):
        test_the_host_reads_a_kernel_range_from_host_memory(written_by_a_kernel)
    if len(sys.argv) > 1 and sys.argv[1] == "gpu":
        for written_by_a_kernel in (False, True):
            test_a_kernel_range_read_from_an_array_computes_what_numpy_computes(written_by_a_kernel)
