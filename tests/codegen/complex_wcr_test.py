# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for write-conflicted reductions on complex types."""

import numpy as np

import dace


def test_reduce_node_complex_sum():
    """A library Reduce node over a complex array must compile and compute the correct value."""
    sdfg = dace.SDFG("reduce_node_complex_sum")
    sdfg.add_array("a", (1024,), dace.complex128)
    sdfg.add_array("out", (1,), dace.complex128)
    state = sdfg.add_state("main", is_start_block=True)
    red = state.add_reduce("lambda x, y: x + y", axes=None, identity=0)
    state.add_edge(state.add_read("a"), None, red, "_in", dace.Memlet("a[0:1024]"))
    state.add_edge(red, "_out", state.add_write("out"), None, dace.Memlet("out[0]"))
    sdfg.validate()

    a = np.random.rand(1024) + 1j * np.random.rand(1024)
    out = np.zeros(1, dtype=np.complex128)
    sdfg(a=a, out=out)
    assert np.allclose(out[0], a.sum())


if __name__ == "__main__":
    test_reduce_node_complex_sum()
