# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The schedule of a GPU reduction over a non-contiguous axis, for the warp sizes of both GPU backends."""

from unittest import mock

import pytest

import dace


# Reproducer (never remove): with 64 lanes, half of the outputs were left out and the shared buffer was overrun (#2259)
@pytest.mark.parametrize("warp_size", (32, 64))
def test_the_strided_reduction_follows_the_warp_size(warp_size):
    """One lane computes one output, so the grid, the block and the shared buffer all follow the warp. The warps of the
    block share the reduced axis: each thread steps by their number."""
    sdfg = dace.SDFG(f"strided_reduction_{warp_size}")
    sdfg.add_array("A", [100, 256], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("B", [256], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    node = state.add_reduce("lambda a, b: a + b", [0], 0)
    node.implementation = "GPUAuto"
    state.add_nedge(state.add_read("A"), node, dace.Memlet("A[0:100, 0:256]"))
    state.add_nedge(node, state.add_write("B"), dace.Memlet("B[0:256]"))
    with mock.patch("dace.codegen.common.gpu_warp_size", return_value=warp_size):
        sdfg.expand_library_nodes()

    maps = [n.map for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    accumulate = next(m for m in maps if m.params == ["_b0", "_b1"])
    assert accumulate.range.size() == [512 // warp_size, warp_size]
    assert [m.range[0][2] for m in maps if m.label == "reduce_values"] == [512 // warp_size]
    assert [m.range.size() for m in maps if m.schedule == dace.ScheduleType.GPU_Device] == [[256 // warp_size]]
    buffers = [
        n.desc(parent).shape
        for n, parent in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.AccessNode) and n.data == "s_mem"
    ]
    assert (warp_size,) in buffers


if __name__ == "__main__":
    for lanes in (32, 64):
        test_the_strided_reduction_follows_the_warp_size(lanes)
