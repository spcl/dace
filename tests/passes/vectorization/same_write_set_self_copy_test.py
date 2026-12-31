# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""If-converting a self-copy (``a[0, j] = a[N-1, j]``) must preserve the source subset when redirecting the write."""

import numpy as np

import dace
from dace.transformation.passes.vectorization.same_write_set_if_else_to_ite_cfg import SameWriteSetIfElseToITECFG

NP = dace.symbol("NP", dtype=dace.int64, positive=True)


def test_if_convert_self_copy_preserves_source_subset():
    """``if flag >= 2: a[0, j] = a[3, j]`` inside a map body, with a ``flag`` per lane: one all lanes share stays a branch.
    Redirecting the destination AccessNode to ``_then_a`` must keep ``a[3, j]`` as the read subset rather than
    overwriting ``subset`` with ``[0]`` and leaving ``other_subset`` (``a[0, j]``) as the source."""
    sdfg = dace.SDFG("self_copy_if_convert")
    sdfg.add_symbol("NP", dace.int64)
    sdfg.add_symbol("flag", dace.int64)
    sdfg.add_array("a", [4, NP], dace.float64)

    body = dace.SDFG("body")
    body.add_symbol("NP", dace.int64)
    body.add_symbol("flag", dace.int64)
    body.add_symbol("j", dace.int64)
    body.add_array("a", [4, NP], dace.float64)
    cb = dace.sdfg.state.ConditionalBlock("guard", sdfg=body, parent=body)
    then_cfg = dace.sdfg.state.ControlFlowRegion("then_arm", sdfg=body)
    then_st = then_cfg.add_state("copy_st", is_start_block=True)
    then_st.add_nedge(
        then_st.add_read("a"),
        then_st.add_write("a"),
        dace.Memlet(data="a", subset="3, j", other_subset="0, j"),
    )
    cb.add_branch(dace.properties.CodeBlock("flag >= 2"), then_cfg)
    body.add_node(cb, is_start_block=True)

    outer = sdfg.add_state("outer", is_start_block=True)
    me, mx = outer.add_map("cols", {"j": "0:NP"})
    ns = outer.add_nested_sdfg(body, {"a"}, {"a"}, symbol_mapping={"NP": "NP", "flag": "flag + j", "j": "j"})
    outer.add_memlet_path(outer.add_read("a"), me, ns, dst_conn="a", memlet=dace.Memlet("a[0:4, 0:NP]"))
    outer.add_memlet_path(ns, mx, outer.add_write("a"), src_conn="a", memlet=dace.Memlet("a[0:4, 0:NP]"))

    assert SameWriteSetIfElseToITECFG().apply_pass(sdfg, {}) == 1

    # Check the compute_then state reads a[3, j], NOT a[0, j]
    ct_state = next(s for s in body.states() if s.label.startswith("compute_then_"))
    read_edges = [
        e
        for e in ct_state.edges()
        if isinstance(e.src, dace.nodes.AccessNode) and e.src.data == "a" and not e.data.is_empty()
    ]
    assert len(read_edges) == 1
    src_sub = read_edges[0].data.get_src_subset(read_edges[0], ct_state)
    assert str(src_sub) == "3, j", f"Expected read from a[3, j], got {src_sub}"

    # Numerical check on CPU
    a = np.arange(24, dtype=np.float64).reshape(4, 6).copy()
    expected = a.copy()
    expected[0, 2:] = expected[-1, 2:]
    sdfg(a=a, NP=6, flag=0)
    np.testing.assert_allclose(a, expected)
