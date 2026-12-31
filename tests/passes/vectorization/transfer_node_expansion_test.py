# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The vectorizer makes a map of a copy or fill that is a loop nest of its own. One inside a map, or with an
implementation chosen for it, stays a library node."""

import numpy as np

import dace
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
from dace.libraries.standard.nodes.fill.node import FillLibraryNode
from dace.memlet import Memlet
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim


def add_copy(state: dace.SDFGState, node: CopyLibraryNode, src, dst, subset: str, outer=None) -> None:
    """``dst[subset] = src[subset]`` through ``node``, inside the map ``outer`` if given."""
    read, write = state.add_read(src), state.add_write(dst)
    into = [read] if outer is None else [read, outer[0]]
    out_of = [write] if outer is None else [outer[1], write]
    state.add_memlet_path(*into, node, memlet=Memlet(f"{src}[{subset}]"), dst_conn=node.INPUT_CONNECTOR_NAME)
    state.add_memlet_path(node, *out_of, memlet=Memlet(f"{dst}[{subset}]"), src_conn=node.OUTPUT_CONNECTOR_NAME)


def transfers() -> dace.SDFG:
    sdfg = dace.SDFG("transfers")
    for name in ("A", "B"):
        sdfg.add_array(name, (4, 8, 8), dace.float64)
    for name in ("C", "D", "E", "F"):
        sdfg.add_array(name, (64,), dace.float64)
    state = sdfg.add_state()
    blocks = state.add_map("blocks", {"b": "0:4"})
    add_copy(state, CopyLibraryNode("block_copy"), "A", "B", "b, 0:8, 0:8", outer=blocks)
    chosen = CopyLibraryNode("chosen_copy")
    chosen.implementation = "MemcpyCPU"
    add_copy(state, chosen, "C", "D", "0:64")
    add_copy(state, CopyLibraryNode("plain_copy"), "C", "E", "0:64")
    fill = FillLibraryNode("plain_fill", value=3)
    state.add_node(fill)
    state.add_edge(fill, fill.OUTPUT_CONNECTOR_NAME, state.add_write("F"), None, Memlet("F[0:64]"))
    return sdfg


def test_only_a_transfer_that_is_its_own_loop_nest_becomes_a_map():
    sdfg = transfers()
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=ISA.SCALAR, expand_tile_nodes=False)).apply_pass(
        sdfg, {}
    )

    kept = [
        n.label
        for n in (pair[0] for pair in sdfg.all_nodes_recursive())
        if isinstance(n, (CopyLibraryNode, FillLibraryNode))
    ]
    # Tile loads and stores are copy nodes of their own class
    assert sorted(label for label in kept if label.endswith(("_copy", "_fill"))) == ["block_copy", "chosen_copy"]

    A = np.arange(256, dtype=np.float64).reshape(4, 8, 8)
    C = np.arange(64, dtype=np.float64)
    B, D, E, F = np.zeros_like(A), np.zeros(64), np.zeros(64), np.zeros(64)
    sdfg(A=A, B=B, C=C, D=D, E=E, F=F)
    np.testing.assert_array_equal(B, A)
    np.testing.assert_array_equal(D, C)
    np.testing.assert_array_equal(E, C)
    np.testing.assert_array_equal(F, np.full(64, 3.0))


if __name__ == "__main__":
    test_only_a_transfer_that_is_its_own_loop_nest_becomes_a_map()
