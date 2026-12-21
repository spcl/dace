# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A pure-WCR reduction map nested in a top-level map lifts to a Reduce inside the outer map."""

import numpy as np

import dace
from dace import nodes
from dace.transformation.passes.vectorization.lift_map_reduction import LiftMapReductionToReduce

M, N = 6, 10


def row_sums(inner_slot: str = "i") -> dace.SDFG:
    sdfg = dace.SDFG("row_sums_nested_wcr")
    sdfg.add_array("A", [M, N], dace.float64)
    sdfg.add_array("out", [M], dace.float64)
    st = sdfg.add_state("main", is_start_block=True)
    ome, omx = st.add_map("rows", dict(i=f"0:{M}"))
    ime, imx = st.add_map("cols", dict(k=f"0:{N}"))
    t = st.add_tasklet("prod", {"a"}, {"o"}, "o = a")
    st.add_memlet_path(st.add_access("A"), ome, ime, t, dst_conn="a", memlet=dace.Memlet("A[i, k]"))
    st.add_memlet_path(
        t,
        imx,
        omx,
        st.add_access("out"),
        src_conn="o",
        memlet=dace.Memlet(f"out[{inner_slot}]", wcr="lambda x, y: x + y"),
    )
    return sdfg


def test_nested_reduction_lifts_inside_outer_map():
    sdfg = row_sums()
    assert (
        LiftMapReductionToReduce(nested_only=True, pure_wcr_only=True, wcr_free_output=True).apply_pass(sdfg, {}) == 1
    )
    sdfg.validate()
    st = sdfg.nodes()[0]
    reds = [n for n in st.nodes() if isinstance(n, nodes.LibraryNode) and type(n).__name__ == "Reduce"]
    assert len(reds) == 1
    assert st.entry_node(reds[0]) is not None
    # The WCR stays on the outer map's boundary.
    assert any(e.data.wcr is not None for e in st.in_edges(st.exit_node(st.entry_node(reds[0]))))
    A = np.random.rand(M, N)
    out = np.zeros(M)
    sdfg(A=A, out=out)
    assert np.allclose(out, A.sum(axis=1))


def test_non_injective_destination_is_not_lifted():
    sdfg = row_sums(inner_slot="0")
    assert (
        LiftMapReductionToReduce(nested_only=True, pure_wcr_only=True, wcr_free_output=True).apply_pass(sdfg, {})
        is None
    )


if __name__ == "__main__":
    test_nested_reduction_lifts_inside_outer_map()
    test_non_injective_destination_is_not_lifted()
