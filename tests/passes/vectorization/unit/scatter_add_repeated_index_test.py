# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A tile that adds into one element from several lanes keeps every addend."""

import numpy as np

import dace
from dace.libraries.tileops import TileScatter
from dace.libraries.tileops.dispatch import detect_host_isa
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

N = dace.symbol("N")
M = dace.symbol("M")


@dace.program
def scatter_add(f: dace.float64[M], nodes: dace.int64[N, 8], v: dace.float64[N, 8]):
    for i in range(N):
        for c in range(8):
            f[nodes[i, c]] = f[nodes[i, c]] + v[i, c]


# The shape of lulesh's nodal force scatter: distinct nodes per corner only where the program's guard proves it
def test_lanes_with_the_same_index_all_add():
    sdfg = scatter_add.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=True, target="cpu")
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=detect_host_isa())).apply_pass(sdfg, {})
    assert any(isinstance(node, TileScatter) for node, _ in sdfg.all_nodes_recursive())

    n, m = 40, 11
    rng = np.random.default_rng(0)
    nodes = rng.integers(0, m, (n, 8))
    v = rng.integers(1, 9, (n, 8)).astype(np.float64)
    f = np.zeros(m)
    sdfg(f=f, nodes=nodes.copy(), v=v.copy(), N=n, M=m)
    expected = np.zeros(m)
    np.add.at(expected, nodes, v)
    np.testing.assert_array_equal(f, expected)


if __name__ == "__main__":
    test_lanes_with_the_same_index_all_add()
