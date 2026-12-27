# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The remainder of a split map runs after its interior: both pieces write one container."""

import numpy as np

import dace
from dace import graphlib as nx
from dace.libraries.tileops.dispatch import detect_host_isa
from dace.sdfg import nodes
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

N = dace.symbol("N")


@dace.program
def doubled(a: dace.float64[N], b: dace.float64[N]):
    for i in dace.map[0:N]:
        b[i] = a[i] * 2.0


def test_the_remainder_is_ordered_after_the_interior():
    sdfg = doubled.to_sdfg(simplify=True)
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=detect_host_isa())).apply_pass(sdfg, {})

    (state,) = [s for s in sdfg.states() if any(isinstance(n, nodes.MapEntry) for n in s.nodes())]
    interior, remainder = sorted(
        (n for n in state.nodes() if isinstance(n, nodes.MapEntry)), key=lambda n: n.map.range[0][0] != 0
    )
    assert remainder in nx.descendants(state.nx, state.exit_node(interior))

    b = np.zeros(19)
    sdfg(a=np.arange(19.0), b=b, N=19)
    np.testing.assert_array_equal(b, 2.0 * np.arange(19.0))


if __name__ == "__main__":
    test_the_remainder_is_ordered_after_the_interior()
