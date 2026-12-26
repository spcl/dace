# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A logical result stored in an integer array vectorizes."""

import numpy as np

import dace
from dace.libraries.tileops.dispatch import detect_host_isa
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim


def inverted_mask() -> dace.SDFG:
    sdfg = dace.SDFG("inverted_mask")
    sdfg.add_array("flag", [20], dace.bool_)
    sdfg.add_array("mask", [20], dace.int8)
    sdfg.add_state("s").add_mapped_tasklet(
        "invert",
        {"i": "0:20"},
        {"a": dace.Memlet("flag[i]")},
        "o = not a",
        {"o": dace.Memlet("mask[i]")},
        external_edges=True,
    )
    return sdfg


# Reproducer (never remove): the tile node refused bool -> int8 as narrowing and the graph was invalid (qe_cegterg)
def test_logical_result_stored_as_integer_vectorizes():
    flag = np.arange(20) % 3 == 0
    mask = np.full(20, -1, dtype=np.int8)

    sdfg = inverted_mask()
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=detect_host_isa(), validate=True)).apply_pass(sdfg, {})
    sdfg(flag=flag, mask=mask)

    np.testing.assert_array_equal(mask, (~flag).astype(np.int8))


if __name__ == "__main__":
    test_logical_result_stored_as_integer_vectorizes()
