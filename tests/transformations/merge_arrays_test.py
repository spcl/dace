# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import numpy as np

import dace
from dace.transformation.dataflow import InMergeArrays, OutMergeArrays


def test_in_merge_arrays_removes_duplicate_reads():
    sdfg = dace.SDFG("in_merge_arrays")
    sdfg.add_array("A", [10], dace.float64)
    sdfg.add_array("B", [10], dace.float64)
    state = sdfg.add_state()
    first = state.add_read("A")
    second = state.add_read("A")
    output = state.add_write("B")
    entry, exit_node = state.add_map("map", {"i": "0:10"})
    tasklet = state.add_tasklet("add", {"x": dace.float64, "y": dace.float64}, {"z": dace.float64}, "z = x + y")
    state.add_memlet_path(first, entry, tasklet, memlet=dace.Memlet("A[i]"), dst_conn="x")
    state.add_memlet_path(second, entry, tasklet, memlet=dace.Memlet("A[i]"), dst_conn="y")
    state.add_memlet_path(tasklet, exit_node, output, memlet=dace.Memlet("B[i]"), src_conn="z")

    assert sdfg.apply_transformations_repeated(InMergeArrays) > 0
    assert len([node for node in state.data_nodes() if node.data == "A"]) == 1
    sdfg.validate()

    values = np.arange(10, dtype=np.float64)
    result = np.empty(10, dtype=np.float64)
    sdfg(A=values, B=result)
    np.testing.assert_allclose(result, 2 * values)


def test_out_merge_arrays_removes_duplicate_writes():
    sdfg = dace.SDFG("out_merge_arrays")
    sdfg.add_array("A", [10], dace.float64)
    sdfg.add_array("B", [10], dace.float64)
    state = sdfg.add_state()
    source = state.add_read("A")
    first = state.add_write("B")
    second = state.add_write("B")
    entry, exit_node = state.add_map("map", {"i": "0:10"})
    first_tasklet = state.add_tasklet("first", {"x": dace.float64}, {"z": dace.float64}, "z = x + 1")
    second_tasklet = state.add_tasklet("second", {"x": dace.float64}, {"z": dace.float64}, "z = x + 1")
    state.add_memlet_path(source, entry, first_tasklet, memlet=dace.Memlet("A[i]"), dst_conn="x")
    state.add_memlet_path(source, entry, second_tasklet, memlet=dace.Memlet("A[i]"), dst_conn="x")
    state.add_memlet_path(first_tasklet, exit_node, first, memlet=dace.Memlet("B[i]"), src_conn="z")
    state.add_memlet_path(second_tasklet, exit_node, second, memlet=dace.Memlet("B[i]"), src_conn="z")

    assert sdfg.apply_transformations_repeated(OutMergeArrays) > 0
    assert len([node for node in state.data_nodes() if node.data == "B"]) == 1
    sdfg.validate()

    values = np.arange(10, dtype=np.float64)
    result = np.empty(10, dtype=np.float64)
    sdfg(A=values, B=result)
    np.testing.assert_allclose(result, values + 1)


if __name__ == "__main__":
    test_in_merge_arrays_removes_duplicate_reads()
    test_out_merge_arrays_removes_duplicate_writes()
