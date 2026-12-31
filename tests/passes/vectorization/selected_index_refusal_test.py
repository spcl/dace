# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An index chosen by a condition on per-lane data has no index tile: the map stays scalar."""

import numpy as np

import dace
from dace.libraries.tileops.dispatch import detect_host_isa
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim


def clamped_gather() -> dace.SDFG:
    """``j = k[i]; b[i] = a[min(j, 7)]`` with the clamp written into the index, as scalar-to-symbol promotion does."""
    body = dace.SDFG("body")
    body.add_array("a", [8], dace.float64)
    body.add_array("k", [32], dace.int64)
    body.add_array("b", [32], dace.float64)
    body.add_symbol("i", dace.int64)
    body.add_scalar("held", dace.int64, transient=True)
    load = body.add_state("load", is_start_block=True)
    load.add_edge(load.add_read("k"), None, load.add_write("held"), None, dace.Memlet("k[i]"))
    body.add_symbol("j", dace.int64)
    use = body.add_state_after(load, "use", assignments={"j": "held"})
    use.add_edge(use.add_read("a"), None, use.add_write("b"), None, dace.Memlet("a[IfExpr(j > 7, 7, j)] -> [i]"))

    sdfg = dace.SDFG("clamped_gather")
    sdfg.add_array("a", [8], dace.float64)
    sdfg.add_array("k", [32], dace.int64)
    sdfg.add_array("b", [32], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("lanes", {"i": "0:32"})
    nested = state.add_nested_sdfg(body, {"a", "k"}, {"b"})
    state.add_memlet_path(state.add_read("a"), entry, nested, dst_conn="a", memlet=dace.Memlet("a[0:8]"))
    state.add_memlet_path(state.add_read("k"), entry, nested, dst_conn="k", memlet=dace.Memlet("k[0:32]"))
    state.add_memlet_path(nested, exit_, state.add_write("b"), src_conn="b", memlet=dace.Memlet("b[0:32]"))
    return sdfg


# Reproducer (never remove): the clamped index became one tasklet on tiles that no tile op lowers, raised after the
# maps were rewritten (histogram_equalization)
def test_index_chosen_per_lane_stays_scalar():
    a = np.linspace(1.0, 2.0, 8)
    k = np.arange(32, dtype=np.int64) % 11
    b = np.zeros(32)

    sdfg = clamped_gather()
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=detect_host_isa(), validate=True)).apply_pass(sdfg, {})
    sdfg(a=a, k=k, b=b)

    np.testing.assert_array_equal(b, a[np.minimum(k, 7)])


if __name__ == "__main__":
    test_index_chosen_per_lane_stays_scalar()
