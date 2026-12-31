# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``a[off[r] + col[i]]`` under an ``i`` tile: the read that is one per row stays a symbol of the index."""

import numpy as np

import dace
from dace.libraries.tileops.dispatch import detect_host_isa
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim


def row_offset_gather() -> dace.SDFG:
    body = dace.SDFG("body")
    body.add_array("a", [64], dace.float64)
    body.add_array("off", [2], dace.int64)
    body.add_array("col", [32], dace.int64)
    body.add_array("b", [2, 32], dace.float64)
    for symbol in ("r", "i", "p", "q"):
        body.add_symbol(symbol, dace.int64)
    head = body.add_state("head", is_start_block=True)
    use = body.add_state_after(head, "use", assignments={"p": "off[r]", "q": "col[i]"})
    use.add_edge(use.add_read("a"), None, use.add_write("b"), None, dace.Memlet("a[p + q] -> [r, i]"))

    sdfg = dace.SDFG("row_offset_gather")
    sdfg.add_array("a", [64], dace.float64)
    sdfg.add_array("off", [2], dace.int64)
    sdfg.add_array("col", [32], dace.int64)
    sdfg.add_array("b", [2, 32], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("rows", {"r": "0:2", "i": "0:32"})
    nested = state.add_nested_sdfg(body, {"a", "off", "col"}, {"b"})
    for name, subset in (("a", "a[0:64]"), ("off", "off[0:2]"), ("col", "col[0:32]")):
        state.add_memlet_path(state.add_read(name), entry, nested, dst_conn=name, memlet=dace.Memlet(subset))
    state.add_memlet_path(nested, exit_, state.add_write("b"), src_conn="b", memlet=dace.Memlet("b[0:2, 0:32]"))
    return sdfg


# Reproducer (never remove): no index tile was built for a sum of a per-row and a per-lane read
# (cp2k_grid_integrate)
def test_index_summing_a_row_read_and_a_lane_read_vectorizes():
    a = np.linspace(0.0, 1.0, 64)
    off = np.array([3, 30], dtype=np.int64)
    col = (np.arange(32, dtype=np.int64) * 7) % 32
    b = np.zeros((2, 32))

    sdfg = row_offset_gather()
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=detect_host_isa(), validate=True)).apply_pass(sdfg, {})
    sdfg(a=a, off=off, col=col, b=b)

    np.testing.assert_array_equal(b, a[off[:, None] + col[None, :]])


if __name__ == "__main__":
    test_index_summing_a_row_read_and_a_lane_read_vectorizes()
