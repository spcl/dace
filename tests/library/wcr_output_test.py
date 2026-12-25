# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A write-conflict resolution on the output of a linear algebra node adds its result to what the output holds."""

import numpy as np
import pytest

import dace
from dace.libraries.blas import BatchedMatMul, Dot, Einsum, MatMul
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.blas.nodes.gemv import Gemv
from dace.libraries.linalg import TensorDot

ADD = "lambda x, y: x + y"


def einsum(subscripts: str) -> Einsum:
    node = Einsum("einsum", inputs={"_a", "_b"}, outputs={"_out"})
    node.einsum_str = subscripts
    return node


# node, its inputs (connector -> container, subset), its output connector, the output window and what it computes
CASES = {
    "gemm": (lambda: Gemm("gemm"), {"_a": "A[0:5, 0:6]", "_b": "B[0:6, 0:5]"}, "_c", "C[1:6, 2:7]", np.matmul),
    "gemv": (lambda: Gemv("gemv"), {"_A": "A[0:5, 0:6]", "_x": "v[0:6]"}, "_y", "w[0:10:2]", np.matmul),
    "dot": (lambda: Dot("dot"), {"_x": "v[0:6]", "_y": "B[0:6, 1]"}, "_result", "w[3]", np.dot),
    "batched": (
        lambda: BatchedMatMul("batched"),
        {"_a": "S[0:3, 0:4, 0:4]", "_b": "S[0:3, 0:4, 0:4]"},
        "_c",
        "T[0:3, 0:4, 1:5]",
        np.matmul,
    ),
    "tensordot": (
        lambda: TensorDot("tensordot", [1], [0]),
        {"_left_tensor": "A[0:5, 0:6]", "_right_tensor": "B[0:6, 0:5]"},
        "_out_tensor",
        "C[0:10:2, 0:5]",
        np.matmul,
    ),
    "einsum": (lambda: einsum("ij,j->i"), {"_a": "A[0:5, 0:6]", "_b": "v[0:6]"}, "_out", "w[0:5]", np.matmul),
    "vecdot": (lambda: MatMul("matmul"), {"_a": "A[2, 0:6]", "_b": "v[0:6]"}, "_c", "w[7]", np.matmul),
}
SHAPES = {"A": [5, 6], "B": [6, 5], "C": [10, 8], "S": [3, 4, 4], "T": [3, 4, 6], "v": [6], "w": [10]}


def window(memlet: str) -> tuple[str, tuple]:
    name, subset = memlet[:-1].split("[")
    parts = (tuple(int(x) for x in part.split(":")) for part in subset.split(","))
    return name, tuple(part[0] if len(part) == 1 else slice(*part) for part in parts)


@pytest.mark.parametrize("case", CASES)
def test_the_result_is_added_to_the_output(case: str) -> None:
    make, inputs, out_conn, output, reference = CASES[case]
    sdfg = dace.SDFG(f"wcr_output_{case}")
    state = sdfg.add_state()
    node = make()
    state.add_node(node)
    for connector, memlet in {**inputs, out_conn: output}.items():
        name, _ = window(memlet)
        if name not in sdfg.arrays:
            sdfg.add_array(name, SHAPES[name], dace.float64)
        if connector == out_conn:
            state.add_edge(node, connector, state.add_write(name), None, dace.Memlet(memlet, wcr=ADD))
        else:
            state.add_edge(state.add_read(name), None, node, connector, dace.Memlet(memlet))
    sdfg.validate()

    data = {name: np.random.default_rng(i).random(SHAPES[name]) for i, name in enumerate(sdfg.arrays)}
    operands = [data[name][subset] for name, subset in map(window, inputs.values())]
    name, subset = window(output)
    expected = data[name].copy()
    expected[subset] += reference(*operands)
    sdfg(**data)
    np.testing.assert_allclose(data[name], expected, rtol=1e-12)


if __name__ == "__main__":
    for chosen in CASES:
        test_the_result_is_added_to_the_output(chosen)
