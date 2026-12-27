# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The index and broadcast tiles of the vectorizer are ``TileIota`` nodes, not tasklets with a C++ lane loop."""

import numpy as np

import dace
from dace.libraries.tileops import TileIota
from dace.libraries.tileops.dispatch import detect_host_isa
from dace.sdfg import nodes
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

N = dace.symbol("N")
M = dace.symbol("M")


@dace.program
def modular_gather(a: dace.float64[M], b: dace.float64[N]):
    for i in dace.map[0:N]:
        b[i] = a[(i * 3) % M] * 2.0


def test_an_expression_gather_has_no_cpp_tasklet():
    sdfg = modular_gather.to_sdfg(simplify=True)
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=detect_host_isa())).apply_pass(sdfg, {})

    all_nodes = [pair[0] for pair in sdfg.all_nodes_recursive()]
    assert any(isinstance(node, TileIota) for node in all_nodes)
    assert not [n for n in all_nodes if isinstance(n, nodes.Tasklet) and n.language != dace.Language.Python]
    a = np.arange(7.0)
    b = np.zeros(19)
    sdfg(a=a, b=b, N=19, M=7)
    np.testing.assert_array_equal(b, 2.0 * a[(np.arange(19) * 3) % 7])


if __name__ == "__main__":
    test_an_expression_gather_has_no_cpp_tasklet()
