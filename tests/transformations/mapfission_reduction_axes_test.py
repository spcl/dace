# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""MapFission gives a map-local buffer one leading dimension per map parameter. A reduction over that buffer counts
its axes from the first dimension, so they move with it."""

import numpy as np

import dace
from dace.libraries.standard.nodes.reduce import Reduce
from dace.memlet import Memlet
from dace.transformation.dataflow import MapFission


def doubled_rows_summed() -> dace.SDFG:
    """``for i: e = 2 * A[i, :]; s[i] = sum(e)`` with ``e`` a ``(1, W)`` buffer of one iteration."""
    sdfg = dace.SDFG("doubled_rows_summed")
    sdfg.add_array("A", (3, 5), dace.float64)
    sdfg.add_array("s", (3,), dace.float64)
    sdfg.add_transient("e", (1, 5), dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("rows", {"i": "0:3"})
    inner_entry, inner_exit = state.add_map("double", {"j": "0:5"})
    tasklet = state.add_tasklet("twice", {"a"}, {"o"}, "o = 2 * a")
    buffer = state.add_access("e")
    reduce = state.add_reduce("lambda x, y: x + y", [1], 0)
    state.add_memlet_path(state.add_read("A"), entry, inner_entry, tasklet, dst_conn="a", memlet=Memlet("A[i, j]"))
    state.add_memlet_path(tasklet, inner_exit, buffer, src_conn="o", memlet=Memlet("e[0, j]"))
    state.add_edge(buffer, None, reduce, "_in", Memlet("e[0, 0:5]"))
    state.add_memlet_path(reduce, exit_, state.add_write("s"), src_conn="_out", memlet=Memlet("s[i]"))
    sdfg.validate()
    return sdfg


def test_reduction_axes_follow_the_dimensions_fission_adds():
    sdfg = doubled_rows_summed()

    assert sdfg.apply_transformations(MapFission) == 1

    (reduce,) = [node for node, parent in sdfg.all_nodes_recursive() if isinstance(node, Reduce)]
    assert reduce.axes == [2]
    A = np.arange(15.0).reshape(3, 5)
    s = np.zeros(3)
    sdfg(A=A.copy(), s=s)
    np.testing.assert_allclose(s, 2 * A.sum(axis=1), rtol=1e-15)


if __name__ == "__main__":
    test_reduction_axes_follow_the_dimensions_fission_adds()
