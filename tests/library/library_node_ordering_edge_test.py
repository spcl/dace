# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An empty ordering memlet into or out of a library node is not a data operand.

A pass that orders a node after another write adds such an edge. The validation of a library node counted every edge
into and out of it, so the ordering edge failed with "more than one input" (banded_mmt's Transpose). Every node is
built with no ordering edge, one into it, one out of it, and both; each validates, compiles, and returns what the
version without ordering edges returns, and what NumPy returns where the node's layout convention is plain.
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import pytest

import dace
from dace.libraries import blas, lapack, linalg, standard

M, N, K = 4, 5, 3
RNG = np.random.default_rng(0)
DIAGONAL_DOMINANT = RNG.random((N, N)) + N * np.eye(N)
SYMMETRIC_POSITIVE = DIAGONAL_DOMINANT @ DIAGONAL_DOMINANT.T
SYMMETRIC = DIAGONAL_DOMINANT + DIAGONAL_DOMINANT.T
PIVOTS = np.arange(1, N + 1, dtype=np.int32)


class Case(NamedTuple):
    node: dace.nodes.LibraryNode
    #: Connector (None for the default one) to the operand read through it
    inputs: dict[str | None, np.ndarray]
    #: Connector to the shape and type of the container written through it
    outputs: dict[str | None, tuple[tuple[int, ...], type]]
    #: Connector to what NumPy returns there; absent where only the baseline check applies
    expected: dict[str | None, np.ndarray]
    #: Output connector to the input connector whose container it overwrites, for LAPACK calls that work in place
    in_place: dict[str, str] = {}


def rand(*shape: int) -> np.ndarray:
    return RNG.random(shape)


def build(case: Callable[[], Case]) -> Case:
    """The case with the same operands every time."""
    global RNG
    RNG = np.random.default_rng(1)
    return case()


def out(*shape: int, dtype: type = np.float64) -> tuple[tuple[int, ...], type]:
    return shape, dtype


def transpose() -> Case:
    a = rand(M, N)
    return Case(linalg.Transpose("t", dace.float64), {"_inp": a}, {"_out": out(N, M)}, {"_out": a.T})


def dot() -> Case:
    x, y = rand(N), rand(N)
    return Case(blas.Dot("dot"), {"_x": x, "_y": y}, {"_result": out(1)}, {"_result": np.array([x @ y])})


def gemm() -> Case:
    a, b = rand(M, K), rand(K, N)
    return Case(blas.Gemm("gemm", alpha=1.0, beta=0.0), {"_a": a, "_b": b}, {"_c": out(M, N)}, {"_c": a @ b})


def matmul() -> Case:
    a, b = rand(M, K), rand(K, N)
    return Case(blas.MatMul("matmul"), {"_a": a, "_b": b}, {"_c": out(M, N)}, {"_c": a @ b})


def batched_matmul() -> Case:
    a, b = rand(2, M, K), rand(2, K, N)
    return Case(blas.BatchedMatMul("bmm"), {"_a": a, "_b": b}, {"_c": out(2, M, N)}, {"_c": a @ b})


def gemv() -> Case:
    a, x = rand(M, N), rand(N)
    return Case(blas.Gemv("gemv"), {"_A": a, "_x": x}, {"_y": out(M)}, {"_y": a @ x})


def ger() -> Case:
    a, x, y = rand(M, N), rand(M), rand(N)
    expected = {"_res": a + np.outer(x, y)}
    return Case(blas.Ger("ger"), {"_A": a, "_x": x, "_y": y}, {"_res": out(M, N)}, expected)


def axpy() -> Case:
    x, y = rand(N), rand(N)
    return Case(blas.Axpy("axpy", a=2.0, n=N), {"_x": x, "_y": y}, {"_res": out(N)}, {"_res": 2.0 * x + y})


def reduce() -> Case:
    a = rand(M, N)
    node = standard.Reduce("reduce", "lambda a, b: a + b", axes=[0], identity=0)
    return Case(node, {"_in": a}, {"_out": out(N)}, {"_out": a.sum(axis=0)})


def tensordot() -> Case:
    a, b = rand(M, K), rand(K, N)
    node = linalg.TensorDot("tensordot", left_axes=[1], right_axes=[0])
    return Case(node, {"_left_tensor": a, "_right_tensor": b}, {"_out_tensor": out(M, N)}, {"_out_tensor": a @ b})


def cholesky() -> Case:
    expected = {"_b": np.linalg.cholesky(SYMMETRIC_POSITIVE)}
    return Case(linalg.Cholesky("cholesky"), {"_a": SYMMETRIC_POSITIVE}, {"_b": out(N, N)}, expected)


def inv() -> Case:
    expected = {"_aout": np.linalg.inv(DIAGONAL_DOMINANT)}
    return Case(linalg.Inv("inv"), {"_ain": DIAGONAL_DOMINANT}, {"_aout": out(N, N)}, expected)


def solve() -> Case:
    b = rand(N, 2)
    expected = {"_bout": np.linalg.solve(DIAGONAL_DOMINANT, b)}
    return Case(linalg.Solve("solve"), {"_ain": DIAGONAL_DOMINANT, "_bin": b}, {"_bout": out(N, 2)}, expected)


def triangular_solve() -> Case:
    a, b = np.triu(DIAGONAL_DOMINANT), rand(N, 2)
    expected = {"_x": np.linalg.solve(a, b)}
    return Case(linalg.TriangularSolve("trsm"), {"_a": a, "_b": b}, {"_x": out(N, 2)}, expected)


def eigh() -> Case:
    expected = {"_w": np.linalg.eigvalsh(SYMMETRIC)}
    return Case(linalg.Eigh("eigh"), {"_a": SYMMETRIC}, {"_w": out(N), "_v": out(N, N)}, expected)


def getrf() -> Case:
    factors = DIAGONAL_DOMINANT.copy()  # diagonally dominant: no row is exchanged
    for k in range(N):
        factors[k + 1 :, k] /= factors[k, k]
        factors[k + 1 :, k + 1 :] -= np.outer(factors[k + 1 :, k], factors[k, k + 1 :])
    outputs = {"_xout": out(N, N), "_ipiv": out(N, dtype=np.int32), "_res": out(1, dtype=np.int32)}
    expected = {"_xout": factors, "_ipiv": PIVOTS, "_res": np.zeros(1)}
    return Case(lapack.Getrf("getrf"), {"_xin": DIAGONAL_DOMINANT}, outputs, expected, {"_xout": "_xin"})


def getrs() -> Case:
    rhs = rand(N)
    inputs = {"_a": DIAGONAL_DOMINANT, "_rhs_in": rhs, "_ipiv": PIVOTS}
    outputs = {"_rhs_out": out(N), "_res": out(1, dtype=np.int32)}
    lower, upper = np.tril(DIAGONAL_DOMINANT, -1) + np.eye(N), np.triu(DIAGONAL_DOMINANT)
    expected = {"_rhs_out": np.linalg.solve(upper, np.linalg.solve(lower, rhs)), "_res": np.zeros(1)}
    return Case(lapack.Getrs("getrs"), inputs, outputs, expected, {"_rhs_out": "_rhs_in"})


def getri() -> Case:
    outputs = {"_xout": out(N, N), "_res": out(1, dtype=np.int32)}
    return Case(lapack.Getri("getri"), {"_xin": DIAGONAL_DOMINANT, "_ipiv": PIVOTS}, outputs, {})


def potrf() -> Case:
    outputs = {"_xout": out(N, N), "_res": out(1, dtype=np.int32)}
    return Case(lapack.Potrf("potrf"), {"_xin": SYMMETRIC_POSITIVE}, outputs, {})


def broadcast() -> Case:
    x = rand(N)
    node = standard.Broadcast("broadcast")
    return Case(node, {"_src": x}, {"_dst": out(M, N)}, {"_dst": np.tile(x, (M, 1))})


CASES = [
    transpose,
    dot,
    gemm,
    matmul,
    batched_matmul,
    gemv,
    ger,
    axpy,
    reduce,
    tensordot,
    cholesky,
    inv,
    solve,
    triangular_solve,
    eigh,
    getrf,
    getrs,
    getri,
    potrf,
    broadcast,
]
ORDERING = [(False, False), (True, False), (False, True), (True, True)]


def container(prefix: str, conn: str | None) -> str:
    return f"{prefix}_{conn or 'data'}"


def run(case: Callable[[], Case], order_in: bool, order_out: bool) -> dict[str | None, np.ndarray]:
    spec = build(case)
    sdfg = dace.SDFG(f"ordering_{case.__name__}_{int(order_in)}{int(order_out)}")
    state = sdfg.add_state()
    state.add_node(spec.node)
    args: dict[str, np.ndarray] = {}
    for conn, value in spec.inputs.items():
        name = container("in", conn)
        sdfg.add_array(name, value.shape, dace.dtypes.typeclass(value.dtype.type))
        state.add_edge(state.add_read(name), None, spec.node, conn, dace.Memlet.from_array(name, sdfg.arrays[name]))
        args[name] = value.copy()
    results: dict[str | None, np.ndarray] = {}
    for conn, (shape, dtype) in spec.outputs.items():
        if conn in spec.in_place:
            name = container("in", spec.in_place[conn])
        else:
            name = container("out", conn)
            sdfg.add_array(name, shape, dace.dtypes.typeclass(dtype))
            args[name] = np.zeros(shape, dtype)
        state.add_edge(spec.node, conn, state.add_write(name), None, dace.Memlet.from_array(name, sdfg.arrays[name]))
        results[conn] = args[name]
    if order_in:
        sdfg.add_array("gate_before", [1], dace.float64)
        state.add_nedge(state.add_read("gate_before"), spec.node, dace.Memlet())
        args["gate_before"] = np.zeros(1)
    if order_out:
        sdfg.add_array("gate_after", [1], dace.float64)
        state.add_nedge(spec.node, state.add_write("gate_after"), dace.Memlet())
        args["gate_after"] = np.zeros(1)
    sdfg.validate()
    sdfg(**args)
    return results


@pytest.mark.parametrize("order_in, order_out", ORDERING[1:])
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.__name__)
def test_ordering_edge_is_not_an_operand(case: Callable[[], Case], order_in: bool, order_out: bool):
    ordered = run(case, order_in, order_out)
    plain = run(case, False, False)
    for conn, value in ordered.items():
        assert np.allclose(value, plain[conn], equal_nan=True), conn
    for conn, expected in build(case).expected.items():
        assert np.allclose(ordered[conn], expected), conn


if __name__ == "__main__":
    for case in CASES:
        for flags in ORDERING[1:]:
            test_ordering_edge_is_not_an_operand(case, *flags)
