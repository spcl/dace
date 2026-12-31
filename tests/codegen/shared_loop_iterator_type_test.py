# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Loops with the same iterator share one C++ variable, whose type must serve them all."""

import numpy as np

import dace
from dace.sdfg.state import LoopRegion


# Reproducer (never remove): the iterator took the unsigned type of the second loop, and the first loop never ended
def test_a_loop_down_to_zero_ends_beside_a_loop_to_an_unsigned_bound() -> None:
    sdfg = dace.SDFG("shared_iterator")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_symbol("n", dace.int32)
    sdfg.add_symbol("m", dace.uint32)
    down = LoopRegion("down", "i >= 0", "i", "i = n - 1", "i = i - 1")
    up = LoopRegion("up", "i < m", "i", "i = 0", "i = i + 1")
    sdfg.add_node(down, is_start_block=True)
    sdfg.add_node(up)
    sdfg.add_edge(down, up, dace.InterstateEdge())
    for loop in (down, up):
        body = loop.add_state(f"{loop.label}_body", is_start_block=True)
        add = body.add_tasklet("add", {"x": None}, {"o": None}, "o = x + 1")
        body.add_edge(body.add_read("A"), None, add, "x", dace.Memlet("A[i]"))
        body.add_edge(add, "o", body.add_write("A"), None, dace.Memlet("A[i]"))
    # Checked first: a wrong type makes the program run forever or crash
    code = sdfg.generate_code()[0].clean_code
    assert "uint i;" not in code and "uint32_t i;" not in code

    values = np.zeros(8)
    sdfg(A=values, n=8, m=8)
    np.testing.assert_array_equal(values, 2.0)


# Reproducer (never remove): a single loop down to 0 from an unsigned bound declared an unsigned iterator and never ended
def test_a_loop_down_to_zero_from_an_unsigned_bound_ends() -> None:
    sdfg = dace.SDFG("unsigned_countdown")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_symbol("n", dace.uint32)
    loop = LoopRegion("down", "i >= 0", "i", "i = n - 1", "i = i - 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    add = body.add_tasklet("add", {"x": None}, {"o": None}, "o = x + 1")
    body.add_edge(body.add_read("A"), None, add, "x", dace.Memlet("A[i]"))
    body.add_edge(add, "o", body.add_write("A"), None, dace.Memlet("A[i]"))
    # Checked first: a wrong type makes the program run forever or crash
    assert loop.new_symbols(sdfg.symbols)["i"] == dace.int64

    values = np.zeros(8)
    sdfg(A=values, n=8)
    np.testing.assert_array_equal(values, 1.0)


if __name__ == "__main__":
    test_a_loop_down_to_zero_from_an_unsigned_bound_ends()
    test_a_loop_down_to_zero_ends_beside_a_loop_to_an_unsigned_bound()
