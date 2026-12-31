# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A divisor built from several sizes is one value for all lanes. Its partial products are not an accumulator,
so the tiled map must not fold the lanes of one of them."""

import numpy as np

import dace
from dace.libraries.tileops import TileReduce
from dace.memlet import Memlet
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim


def test_a_product_of_sizes_is_not_folded_over_the_lanes():
    sdfg = dace.SDFG("divide_by_size_product")
    for name in ("N", "M", "L", "K"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("x", ("N",), dace.float64)
    sdfg.add_array("y", ("N",), dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "body",
        {"i": "0:N"},
        {"a": Memlet("x[i]")},
        "o = a / dace.float64(M * L * (K // 2))",
        {"o": Memlet("y[i]")},
        external_edges=True,
    )

    VectorizeCPUMultiDim(VectorizeConfig(widths=(4,), target_isa=ISA.SCALAR, expand_tile_nodes=False)).apply_pass(
        sdfg, {}
    )

    assert not any(isinstance(node, TileReduce) for node, parent in sdfg.all_nodes_recursive())
    x = np.arange(1.0, 7.0)
    y = np.zeros(6)
    sdfg(x=x, y=y, N=6, M=3, L=2, K=8)
    np.testing.assert_allclose(y, x / 24, rtol=1e-15)


if __name__ == "__main__":
    test_a_product_of_sizes_is_not_folded_over_the_lanes()
