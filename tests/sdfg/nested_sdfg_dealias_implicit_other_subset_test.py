# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Rebasing a connector that gains dimensions moves a copy out of it whose memlet leaves its side implicit."""

import numpy as np

import dace
from dace.sdfg import SDFG, dealias, nodes

LEN, K = 8, 4


def per_iteration_buffer_copied_out() -> SDFG:
    """Per map iteration ``jb``: ``w[k] = k + jb``, then the copy ``w -> b[0:LEN, jb]`` whose memlet names only ``b``.
    The outer ``W`` already has the ``jb`` dim the connector ``w`` lacks."""
    inner = SDFG("implicit_other_subset_inner")
    inner.add_symbol("jb", dace.int64)
    inner.add_array("w", [LEN], dace.float64)
    inner.add_array("b", [LEN, K], dace.float64)
    state = inner.add_state()
    state.add_mapped_tasklet(
        "fill", {"k": f"0:{LEN}"}, {}, "o = k + jb", {"o": dace.Memlet("w[k]")}, external_edges=True
    )
    w_node = next(n for n in state.data_nodes() if n.data == "w")
    state.add_edge(w_node, None, state.add_write("b"), None, dace.Memlet(f"b[0:{LEN}, jb]"))

    top = SDFG("implicit_other_subset")
    top.add_transient("W", [LEN, K], dace.float64)
    top.add_array("B", [LEN, K], dace.float64)
    outer = top.add_state()
    entry, exit_ = outer.add_map("outer", {"jb": f"0:{K}"})
    node = outer.add_nested_sdfg(inner, {}, {"w": None, "b": None}, symbol_mapping={"jb": "jb"})
    outer.add_nedge(entry, node, dace.Memlet())
    outer.add_memlet_path(node, exit_, outer.add_write("W"), src_conn="w", memlet=dace.Memlet(f"W[0:{LEN}, jb]"))
    outer.add_memlet_path(node, exit_, outer.add_write("B"), src_conn="b", memlet=dace.Memlet(f"B[0:{LEN}, jb]"))
    return top


def test_copy_out_of_a_rebased_connector_reads_only_its_slab():
    sdfg = per_iteration_buffer_copied_out()
    node = next(n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG))

    dealias.rebase_connector(node, "w", insert={1: dace.symbol("jb")})

    state = node.sdfg.start_state
    copy_edge = next(e for e in state.edges() if e.data.data == "b")
    assert tuple(node.sdfg.arrays["w"].shape) == (LEN, K)
    assert str(copy_edge.data.src_subset) == f"0:{LEN}, jb"
    B = np.zeros((LEN, K))
    sdfg(B=B)
    assert np.array_equal(B, np.add.outer(np.arange(LEN), np.arange(K)))


if __name__ == "__main__":
    test_copy_out_of_a_rebased_connector_reads_only_its_slab()
