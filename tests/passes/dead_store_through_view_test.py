# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""EliminateDeadStores keeps a zero fill that a WCR accumulates onto through a View of the filled array."""

import numpy as np

import dace
from dace.transformation.passes.canonicalize.dead_stores import EliminateDeadStores

N = dace.symbol("N")
K = dace.symbol("K")


def accumulate_through_a_view() -> dace.SDFG:
    """``tmp = 0; v = view(tmp); v[i] += a[k, i] for k, i; out = tmp`` in one state, the shape a pure TensorDot
    expansion leaves: the fill orders the reads with empty edges, and the GEMM sums into the view of its output."""
    sdfg = dace.SDFG("accumulate_through_a_view")
    sdfg.add_array("a", [K, N], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_transient("tmp", [N], dace.float64)
    sdfg.add_view("v", [N], dace.float64)
    state = sdfg.add_state()
    zeroed = state.add_access("tmp")
    state.add_mapped_tasklet(
        "fill",
        {"i": "0:N"},
        {},
        "__z = 0",
        {"__z": dace.Memlet("tmp[i]")},
        external_edges=True,
        output_nodes={"tmp": zeroed},
    )
    a = state.add_read("a")
    state.add_nedge(zeroed, a, dace.Memlet())
    view = state.add_access("v")
    state.add_mapped_tasklet(
        "sum",
        {"k": "0:K", "i": "0:N"},
        {"__a": dace.Memlet("a[k, i]")},
        "__s = __a",
        {"__s": dace.Memlet("v[i]", wcr="lambda x, y: x + y")},
        external_edges=True,
        input_nodes={"a": a},
        output_nodes={"v": view},
    )
    summed = state.add_access("tmp")
    state.add_edge(view, "views", summed, None, dace.Memlet("tmp[0:N]"))
    state.add_nedge(summed, state.add_write("out"), dace.Memlet("tmp[0:N]"))
    sdfg.validate()
    return sdfg


# Reproducer: EliminateDeadStores(peel=False) dropped the zero fill of a pure TensorDot's output that the GEMM sums
# into through a view: the view's binding counted as a copy overwriting the array (conv2d_gn_scale_maxpool_clamp,
# error 7e-16 to 0.88, Tactics roadmap item 7)
def test_a_fill_a_wcr_sums_onto_through_a_view_is_kept():
    sdfg = accumulate_through_a_view()
    EliminateDeadStores(peel=False).apply_pass(sdfg, {})
    sdfg.validate()
    # Fresh heap memory often reads as zero, so the values alone may not show a dropped fill
    maps = sorted(pair[0].map.label for pair in sdfg.all_nodes_recursive() if isinstance(pair[0], dace.nodes.MapEntry))
    assert maps == ["fill_map", "sum_map"], maps
    a = np.random.default_rng(3).standard_normal((4, 9))
    out = np.full(9, np.nan)
    sdfg(a=a, out=out, N=9, K=4)
    assert np.allclose(out, a.sum(axis=0))


if __name__ == "__main__":
    test_a_fill_a_wcr_sums_onto_through_a_view_is_kept()
