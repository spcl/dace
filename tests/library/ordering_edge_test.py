# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
"""An empty ordering memlet into or out of a library node is not a data operand.

A pass that orders a node after another write adds such an edge. The validation of a library node counted every edge
into and out of it, so the ordering edge failed with "more than one input" (banded_mmt's Transpose).
"""

from collections.abc import Callable

import numpy as np
import pytest

import dace
from dace.libraries import blas, linalg, standard

M, N, K = 4, 5, 3

Operands = tuple[dict[str, tuple[int, ...]], dict[str, tuple[int, ...]]]


def transpose() -> tuple[dace.nodes.LibraryNode, Operands, Callable]:
    return linalg.Transpose("t", dace.float64), ({"_inp": (M, N)}, {"_out": (N, M)}), lambda i: i["_inp"].T


def dot() -> tuple[dace.nodes.LibraryNode, Operands, Callable]:
    ops = {"_x": (N,), "_y": (N,)}, {"_result": (1,)}
    return blas.Dot("dot"), ops, lambda i: np.array([i["_x"] @ i["_y"]])


def gemm() -> tuple[dace.nodes.LibraryNode, Operands, Callable]:
    ops = {"_a": (M, K), "_b": (K, N)}, {"_c": (M, N)}
    return blas.Gemm("gemm", alpha=1.0, beta=0.0), ops, lambda i: i["_a"] @ i["_b"]


def matmul() -> tuple[dace.nodes.LibraryNode, Operands, Callable]:
    ops = {"_a": (M, K), "_b": (K, N)}, {"_c": (M, N)}
    return blas.MatMul("matmul"), ops, lambda i: i["_a"] @ i["_b"]


def batched_matmul() -> tuple[dace.nodes.LibraryNode, Operands, Callable]:
    ops = {"_a": (2, M, K), "_b": (2, K, N)}, {"_c": (2, M, N)}
    return blas.BatchedMatMul("bmm"), ops, lambda i: i["_a"] @ i["_b"]


def gemv() -> tuple[dace.nodes.LibraryNode, Operands, Callable]:
    ops = {"_A": (M, N), "_x": (N,)}, {"_y": (M,)}
    return blas.Gemv("gemv"), ops, lambda i: i["_A"] @ i["_x"]


def ger() -> tuple[dace.nodes.LibraryNode, Operands, Callable]:
    ops = {"_A": (M, N), "_x": (M,), "_y": (N,)}, {"_res": (M, N)}
    return blas.Ger("ger"), ops, lambda i: i["_A"] + np.outer(i["_x"], i["_y"])


def axpy() -> tuple[dace.nodes.LibraryNode, Operands, Callable]:
    ops = {"_x": (N,), "_y": (N,)}, {"_res": (N,)}
    return blas.Axpy("axpy", a=2.0, n=N), ops, lambda i: 2.0 * i["_x"] + i["_y"]


def reduce() -> tuple[dace.nodes.LibraryNode, Operands, Callable]:
    node = standard.Reduce("reduce", "lambda a, b: a + b", axes=[0], identity=0)
    return node, ({None: (M, N)}, {None: (N,)}), lambda i: i[None].sum(axis=0)


def tensordot() -> tuple[dace.nodes.LibraryNode, Operands, Callable]:
    node = linalg.TensorDot("tensordot", left_axes=[1], right_axes=[0])
    ops = {"_left_tensor": (M, K), "_right_tensor": (K, N)}, {"_out_tensor": (M, N)}
    return node, ops, lambda i: i["_left_tensor"] @ i["_right_tensor"]


CASES = [transpose, dot, gemm, matmul, batched_matmul, gemv, ger, axpy, reduce, tensordot]


def build(case: Callable, order_in: bool, order_out: bool) -> tuple[dace.SDFG, dict[str, np.ndarray], Callable]:
    node, (ins, outs), expected = case()
    sdfg = dace.SDFG(f"ordering_{case.__name__}_{int(order_in)}{int(order_out)}")
    state = sdfg.add_state()
    state.add_node(node)
    for conn, shape in ins.items():
        name = f"in_{conn}" if conn else "in_data"
        sdfg.add_array(name, shape, dace.float64)
        state.add_edge(state.add_read(name), None, node, conn, dace.Memlet.from_array(name, sdfg.arrays[name]))
    for conn, shape in outs.items():
        name = f"out_{conn}" if conn else "out_data"
        sdfg.add_array(name, shape, dace.float64)
        state.add_edge(node, conn, state.add_write(name), None, dace.Memlet.from_array(name, sdfg.arrays[name]))
    if order_in:
        sdfg.add_array("gate_before", [1], dace.float64)
        state.add_nedge(state.add_read("gate_before"), node, dace.Memlet())
    if order_out:
        sdfg.add_array("gate_after", [1], dace.float64)
        state.add_nedge(node, state.add_write("gate_after"), dace.Memlet())
    return sdfg, {f"in_{c}" if c else "in_data": s for c, s in ins.items()}, expected


@pytest.mark.parametrize("order_in, order_out", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.__name__)
def test_ordering_edge_is_not_an_operand(case: Callable, order_in: bool, order_out: bool):
    sdfg, in_shapes, expected = build(case, order_in, order_out)
    sdfg.validate()
    rng = np.random.default_rng(0)
    args = {name: rng.random(shape) for name, shape in in_shapes.items()}
    node_in = {
        (c or None): args[f"in_{c}" if c else "in_data"] for c in (k[3:] if k != "in_data" else None for k in args)
    }
    (out_name,) = [n for n in sdfg.arrays if n.startswith("out_")]
    out = np.zeros(sdfg.arrays[out_name].shape)
    if order_in:
        args["gate_before"] = np.zeros(1)
    if order_out:
        args["gate_after"] = np.zeros(1)
    sdfg(**args, **{out_name: out})
    assert np.allclose(out, expected(node_in))


if __name__ == "__main__":
    for case in CASES:
        for flags in [(False, False), (True, False), (False, True), (True, True)]:
            test_ordering_edge_is_not_an_operand(case, *flags)
