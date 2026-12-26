# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A contraction cannot write what it still reads: the node is refused instead of computing from its own output."""

import pytest

import dace
from dace.libraries.blas import BatchedMatMul, Einsum


def einsum(subscripts: str) -> Einsum:
    node = Einsum("einsum", inputs={"_a", "_b"}, outputs={"_out"})
    node.einsum_str = subscripts
    return node


def in_place(node: dace.nodes.LibraryNode, out_conn: str, shape: list[int]) -> dace.SDFG:
    """``node`` reading ``A`` twice and writing it."""
    sdfg = dace.SDFG("in_place")
    sdfg.add_array("A", shape, dace.float64)
    state = sdfg.add_state()
    state.add_node(node)
    for connector in ("_a", "_b"):
        state.add_edge(state.add_read("A"), None, node, connector, dace.Memlet.from_array("A", sdfg.arrays["A"]))
    state.add_edge(node, out_conn, state.add_write("A"), None, dace.Memlet.from_array("A", sdfg.arrays["A"]))
    return sdfg


@pytest.mark.parametrize(
    "node, out_conn, shape",
    [(BatchedMatMul("batched"), "_c", [3, 4, 4]), (einsum("ij,jk->ik"), "_out", [4, 4])],
    ids=["batched", "einsum"],
)
def test_a_contraction_into_its_operand_is_refused(node, out_conn: str, shape: list[int]) -> None:
    with pytest.raises(Exception, match="overlaps"):
        in_place(node, out_conn, shape).validate()


def test_an_elementwise_einsum_in_place_stays() -> None:
    in_place(einsum("ij,ij->ij"), "_out", [4, 4]).validate()


if __name__ == "__main__":
    test_a_contraction_into_its_operand_is_refused(BatchedMatMul("batched"), "_c", [3, 4, 4])
    test_a_contraction_into_its_operand_is_refused(einsum("ij,jk->ik"), "_out", [4, 4])
    test_an_elementwise_einsum_in_place_stays()
