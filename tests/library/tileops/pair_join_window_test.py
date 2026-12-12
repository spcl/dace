# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A scalar ``pair_join`` may write its pair into a window of a larger array: one complex element ``Z[1, 0:2]`` of a
``(3, 2)`` buffer. Validation judged the output by its descriptor alone and refused the window. Only a tile DSL
(``dace/codegen/python/kernel.py``) lowers a join, so the check is validation."""

import dace
from dace.libraries.tileops import TileBinop


def join_into_window() -> dace.SDFG:
    sdfg = dace.SDFG("pair_join_window")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_array("Z", [3, 2], dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    node = TileBinop(name="join", widths=(1,), op="pair_join")
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_a", dace.Memlet("A[0:1]"))
    state.add_edge(state.add_read("B"), None, node, "_b", dace.Memlet("B[0:1]"))
    state.add_edge(node, "_c", state.add_write("Z"), None, dace.Memlet("Z[1, 0:2]"))
    return sdfg


def test_a_join_writes_one_pair_of_a_larger_array():
    join_into_window().validate()


if __name__ == "__main__":
    test_a_join_writes_one_pair_of_a_larger_array()
