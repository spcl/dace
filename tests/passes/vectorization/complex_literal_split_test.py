# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The suffix of a complex literal is no name, so splitting a tasklet reads it from no container."""

import numpy as np

import dace
from dace.libraries.tileops.dispatch import detect_host_isa
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim


def complex_from_parts() -> dace.SDFG:
    sdfg = dace.SDFG("complex_from_parts")
    for name in ("x", "y"):
        sdfg.add_array(name, [20], dace.float64)
    sdfg.add_array("z", [20], dace.complex128)
    sdfg.add_state("s").add_mapped_tasklet(
        "combine",
        {"i": "0:20"},
        {"a": dace.Memlet("x[i]"), "b": dace.Memlet("y[i]")},
        "o = a + 1j * b",
        {"o": dace.Memlet("z[i]")},
        external_edges=True,
    )
    return sdfg


# Reproducer (never remove): SplitTasklets read the ``j`` of ``1j`` as an operand and left an invalid graph
# (mandelbrot, stockham_fft, qe_addusxx_g)
def test_complex_literal_vectorizes_to_the_same_values():
    x = np.linspace(-1.0, 1.0, 20)
    y = np.linspace(2.0, 3.0, 20)
    z = np.zeros(20, dtype=np.complex128)

    sdfg = complex_from_parts()
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=detect_host_isa(), validate=True)).apply_pass(sdfg, {})
    sdfg(x=x, y=y, z=z)

    np.testing.assert_array_equal(z, x + 1j * y)


if __name__ == "__main__":
    test_complex_literal_vectorizes_to_the_same_values()
