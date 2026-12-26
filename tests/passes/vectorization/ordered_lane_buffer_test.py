# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A per-iteration buffer read and written at constant elements splits into scalars, ordering edges or not."""

import numpy as np

import dace
from dace.libraries.tileops.dispatch import detect_host_isa
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim


def two_stages() -> dace.SDFG:
    """``k = (2 x[i], 3 x[i]); y[i] = k[0] + k[1]``, the writes of ``k`` ordered after a third tasklet."""
    sdfg = dace.SDFG("two_stages")
    for name in ("x", "y", "z"):
        sdfg.add_array(name, [32], dace.float64)
    sdfg.add_array("k", [2], dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("rows", {"i": "0:32"})
    read = state.add_read("x")
    first = state.add_tasklet("first", {"a"}, {"o"}, "o = a + 1.0")
    state.add_memlet_path(read, entry, first, dst_conn="a", memlet=dace.Memlet("x[i]"))
    state.add_memlet_path(first, exit_, state.add_write("z"), src_conn="o", memlet=dace.Memlet("z[i]"))
    buffer = state.add_access("k")
    for element, code in enumerate(("o = a * 2.0", "o = a * 3.0")):
        scale = state.add_tasklet(f"scale{element}", {"a"}, {"o"}, code)
        state.add_memlet_path(read, entry, scale, dst_conn="a", memlet=dace.Memlet("x[i]"))
        state.add_edge(scale, "o", buffer, None, dace.Memlet(f"k[{element}]"))
    state.add_nedge(first, buffer, dace.Memlet())
    add = state.add_tasklet("add", {"a", "b"}, {"o"}, "o = a + b")
    state.add_edge(buffer, None, add, "a", dace.Memlet("k[0]"))
    state.add_edge(buffer, None, add, "b", dace.Memlet("k[1]"))
    state.add_memlet_path(add, exit_, state.add_write("y"), src_conn="o", memlet=dace.Memlet("y[i]"))
    return sdfg


# Reproducer (never remove): one ordering edge on the buffer kept it whole, and the vectorizer raised
# UnwidenableLaneBuffer (rk4_ensemble)
def test_ordered_lane_buffer_vectorizes_to_the_same_values():
    x = np.linspace(-1.0, 1.0, 32)
    y = np.zeros(32)
    z = np.zeros(32)

    sdfg = two_stages()
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=detect_host_isa(), validate=True)).apply_pass(sdfg, {})
    sdfg(x=x, y=y, z=z)

    np.testing.assert_array_equal(y, x * 2.0 + x * 3.0)
    np.testing.assert_array_equal(z, x + 1.0)


if __name__ == "__main__":
    test_ordered_lane_buffer_vectorizes_to_the_same_values()
