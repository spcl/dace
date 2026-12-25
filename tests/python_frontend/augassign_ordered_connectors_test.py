# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scalar ``+=`` builds its tasklet connectors in source order, without a set."""

import warnings

import numpy as np

import dace

N = dace.symbol("N")


@dace.program
def scalar_sum(b: dace.float64[N], out: dace.float64[1]):
    s = 0.0
    for i in range(N):
        s += b[i]
    out[0] = s


def test_scalar_augassign_tasklet_connectors_are_ordered_and_match_numpy():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sdfg = scalar_sum.to_sdfg(simplify=False)
    assert not [w for w in caught if "Using sets for connectors" in str(w.message)]
    tasklets = [
        node
        for nested in sdfg.all_sdfgs_recursive()
        for state in nested.states()
        for node in state.nodes()
        if isinstance(node, dace.nodes.Tasklet) and "__in1" in node.in_connectors
    ]
    assert tasklets, "scalar augassign tasklet missing"
    for tasklet in tasklets:
        names = list(tasklet.in_connectors.keys())
        assert names[:2] == ["__in1", "__in2"]
        assert len(names) == len(set(names))

    rng = np.random.default_rng(0)
    b = rng.random(64)
    out = np.zeros(1)
    sdfg(b=b.copy(), out=out, N=64)
    assert np.allclose(out[0], np.sum(b))


if __name__ == "__main__":
    test_scalar_augassign_tasklet_connectors_are_ordered_and_match_numpy()
