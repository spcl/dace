# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A test for the MapToForLoop transformation."""

import numpy as np

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.dataflow import MapExpansion, MapToForLoop


@dace.program
def map2for(A: dace.float64[20, 20, 20]):
    for k in range(1, 19):
        for i, j in dace.map[0:20, 0:20]:
            with dace.tasklet:
                inp << A[i, j, k]
                inp2 << A[i, j, k - 1]
                out >> A[i, j, k + 1]
                out = inp + inp2


def test_map2for_overlap():
    A = np.random.rand(20, 20, 20)
    expected = np.copy(A)
    for k in range(1, 19):
        expected[:, :, k + 1] = expected[:, :, k] + expected[:, :, k - 1]

    sdfg = map2for.to_sdfg()
    assert sdfg.apply_transformations([MapExpansion, MapToForLoop]) == 2
    sdfg(A=A)
    assert np.allclose(A, expected)


def test_dynamic_range_source_shared_with_outside_computation():
    sdfg = dace.SDFG("shared_dynamic_range_source")
    sdfg.add_array("bounds", (2,), dace.int64)
    sdfg.add_array("mapped", (8,), dace.float64)
    state = sdfg.add_state()

    bounds = state.add_read("bounds")
    map_entry, map_exit = state.add_map("converted", [("i", "0:n")])
    map_entry.add_in_connector("n")
    state.add_edge(bounds, None, map_entry, "n", dace.Memlet("bounds[0]"))

    body = state.add_tasklet("body", {"bound": dace.int64}, {"out": dace.float64}, "out = bound")
    state.add_nedge(map_entry, body, dace.Memlet())
    map_entry.add_scope_connectors("bound")
    state.add_edge(bounds, None, map_entry, "IN_bound", dace.Memlet("bounds[1]"))
    state.add_edge(map_entry, "OUT_bound", body, "bound", dace.Memlet("bounds[1]"))
    map_exit.add_scope_connectors("mapped")
    state.add_edge(body, "out", map_exit, "IN_mapped", dace.Memlet("mapped[i]"))
    state.add_edge(map_exit, "OUT_mapped", state.add_write("mapped"), None, dace.Memlet("mapped[0:8]"))

    nested_node, nested_state = MapToForLoop.apply_to(sdfg, map_entry=map_entry)

    nested_bounds = [node for node in nested_state.data_nodes() if node.data == "bounds"]
    assert len(nested_bounds) == 1
    assert len(list(nested_state.edges_between(nested_bounds[0], body))) == 1
    loops = [block for block in nested_node.sdfg.nodes() if isinstance(block, LoopRegion)]
    assert len(loops) == 1
    assert loops[0].start_block is nested_state
    sdfg.validate()


if __name__ == "__main__":
    test_map2for_overlap()
    test_dynamic_range_source_shared_with_outside_computation()
