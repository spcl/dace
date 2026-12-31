# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A dependency token into a scan's update tasklet orders it but is no operand of the scan."""

import numpy as np

import dace
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")


@dace.program
def prefix(a: dace.float64[N], b: dace.float64[N]):
    for i in range(1, N):
        a[i] = a[i - 1] + b[i]


def test_scan_update_with_a_dependency_token_still_lifts_and_computes_the_prefix():
    """Reproducer (dace-relayout k09 AoSoA): the token edge has no connector and sorted() met None."""
    sdfg = prefix.to_sdfg(simplify=True)
    updates = [
        (state, node)
        for state in sdfg.states()
        for node in state.nodes()
        if isinstance(node, nodes.Tasklet) and "+" in node.code.as_string
    ]
    assert len(updates) == 1
    state, update = updates[0]
    state.add_order(state.add_tasklet("first", {}, {}, ""), update)
    canonicalize(sdfg, validate=True)
    a, b = np.random.rand(16), np.random.rand(16)
    reference = a.copy()
    for i in range(1, 16):
        reference[i] = reference[i - 1] + b[i]
    sdfg(a=a, b=b, N=16)
    assert np.allclose(a, reference)
