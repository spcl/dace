# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A lifted state scan keeps the state a later read needs."""

import numpy as np

import dace
from dace.libraries.standard.nodes.state_scan import StateScan
from dace.transformation.passes.canonicalize.pipeline import canonicalize


@dace.program
def state_across_blocks(trans: dace.int64[3, 2], x: dace.int64[64], out: dace.int64[4]):
    state = 0
    for t in range(4):
        for i in range(16):
            state = trans[state, x[16 * t + i]]
        out[t] = state


# Reproducer (never remove): the GPU lift wired the next state's reader to the scan and dropped the write-back, so
# each iteration of the outer loop started again from the first state (review of LiftScans)
def test_a_state_carried_by_an_outer_loop_is_written_back():
    sdfg = state_across_blocks.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, target="gpu")
    assert any(isinstance(node, StateScan) for node, _ in sdfg.all_nodes_recursive())

    trans = np.array([[1, 0], [2, 1], [0, 2]], dtype=np.int64)
    x = np.random.default_rng(5).integers(0, 2, 64)
    out = np.zeros(4, dtype=np.int64)
    sdfg(trans=trans, x=x, out=out)

    expected, state = np.zeros(4, dtype=np.int64), 0
    for t in range(4):
        for i in range(16):
            state = trans[state, x[16 * t + i]]
        expected[t] = state
    np.testing.assert_array_equal(out, expected)


if __name__ == "__main__":
    test_a_state_carried_by_an_outer_loop_is_written_back()
