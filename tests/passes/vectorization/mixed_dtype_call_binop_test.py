# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A two-operand call casts its operands to one dtype, as an infix operator does."""

import numpy as np
import pytest

import dace
from dace.libraries.tileops.dispatch import detect_host_isa
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim


def call_over_mixed_integers(function: str) -> dace.SDFG:
    sdfg = dace.SDFG(f"{function}_over_mixed_integers")
    sdfg.add_array("x", [20], dace.int32)
    sdfg.add_array("n", [20], dace.int64)
    sdfg.add_array("y", [20], dace.int64)
    sdfg.add_state("s").add_mapped_tasklet(
        "call",
        {"i": "0:20"},
        {"a": dace.Memlet("x[i]"), "b": dace.Memlet("n[i]")},
        f"o = {function}(a, b)",
        {"o": dace.Memlet("y[i]")},
        external_edges=True,
    )
    return sdfg


# Reproducer (never remove): the tiler raised on an int32 and an int64 operand of py_mod (cp2k_grid_integrate)
@pytest.mark.parametrize("function, reference", [("py_mod", np.mod), ("min", np.minimum)])
def test_call_over_mixed_integers_vectorizes_to_the_same_values(function, reference):
    x = np.arange(-10, 10, dtype=np.int32)
    n = np.full(20, 7, dtype=np.int64)
    y = np.zeros(20, dtype=np.int64)

    sdfg = call_over_mixed_integers(function)
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=detect_host_isa(), validate=True)).apply_pass(sdfg, {})
    sdfg(x=x, n=n, y=y)

    np.testing.assert_array_equal(y, reference(x, n))


if __name__ == "__main__":
    test_call_over_mixed_integers_vectorizes_to_the_same_values("py_mod", np.mod)
    test_call_over_mixed_integers_vectorizes_to_the_same_values("min", np.minimum)
