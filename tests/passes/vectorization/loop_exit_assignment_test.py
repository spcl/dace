# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``k = N`` after a loop over ``k`` leaves ``k`` the iterator inside the loop."""

import numpy as np

import dace
from dace.libraries.tileops.dispatch import detect_host_isa
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim


def rows_then_exit_value() -> dace.SDFG:
    sdfg = dace.SDFG("rows_then_exit_value")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", ["N", 16], dace.float64)
    sdfg.add_array("B", ["N", 16], dace.float64)
    sdfg.add_array("last", [1], dace.int64)
    loop = LoopRegion("rows", "k < N", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("row", is_start_block=True).add_mapped_tasklet(
        "scale",
        {"i": "0:16"},
        {"a": dace.Memlet("A[k, i]")},
        "o = a * a + 1.0",
        {"o": dace.Memlet("B[k, i]")},
        external_edges=True,
    )
    after = sdfg.add_state("after")
    sdfg.add_edge(loop, after, dace.InterstateEdge(assignments={"k": "N"}))
    tasklet = after.add_tasklet("exit_value", {}, {"o"}, "o = k")
    after.add_edge(tasklet, "o", after.add_write("last"), None, dace.Memlet("last[0]"))
    return sdfg


# Reproducer (never remove): the vectorizer declared the loop variable a symbol, then read it as ``N`` in the loop
# (householder_qr)
def test_loop_exit_assignment_leaves_the_iterator_in_the_loop():
    a = np.arange(48, dtype=np.float64).reshape(3, 16)
    b = np.zeros_like(a)
    last = np.zeros(1, dtype=np.int64)

    sdfg = rows_then_exit_value()
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=detect_host_isa(), validate=True)).apply_pass(sdfg, {})
    sdfg(A=a, B=b, last=last, N=3)

    np.testing.assert_array_equal(b, a * a + 1.0)
    assert last[0] == 3


if __name__ == "__main__":
    test_loop_exit_assignment_leaves_the_iterator_in_the_loop()
