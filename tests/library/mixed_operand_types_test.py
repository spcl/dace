# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A vendor BLAS routine takes one element type, so an operand of another type is converted before the call."""

import numpy as np
import pytest

import dace
from dace.libraries.blas.nodes.axpy import Axpy
from dace.libraries.blas.nodes.batched_matmul import BatchedMatMul
from dace.libraries.blas.nodes.dot import Dot
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.blas.nodes.gemv import Gemv
from dace.libraries.blas.nodes.ger import Ger
from dace.libraries.linalg.nodes.tensordot import TensorDot

PAIRS = [(np.float32, np.float64), (np.float64, np.float32), (np.float32, np.float32)]
IMPLEMENTATIONS = [
    pytest.param("pure", id="pure"),
    pytest.param("OpenBLAS", id="OpenBLAS"),
    pytest.param("cuBLAS", marks=pytest.mark.gpu, id="cuBLAS"),
]


def operands(shapes, types):
    rng = np.random.default_rng(1)
    return [rng.random(shape).astype(t) for shape, t in zip(shapes, types)]


def check(node, inputs, output, implementation, expected):
    """Runs ``node`` with ``inputs`` (connector to array) and one output connector, and compares it with ``expected``."""
    sdfg = dace.SDFG("mixed_operand_types")
    state = sdfg.add_state()
    state.add_node(node)
    connector, out = output
    for conn, array in inputs.items():
        sdfg.add_array(conn[1:], array.shape, dace.dtype_to_typeclass(array.dtype.type))
        state.add_edge(
            state.add_read(conn[1:]), None, node, conn, dace.Memlet.from_array(conn[1:], sdfg.arrays[conn[1:]])
        )
    sdfg.add_array("out", out.shape, dace.dtype_to_typeclass(out.dtype.type))
    state.add_edge(node, connector, state.add_write("out"), None, dace.Memlet.from_array("out", sdfg.arrays["out"]))
    node.implementation = implementation
    if implementation == "cuBLAS":
        sdfg.apply_gpu_transformations()
    sdfg.expand_library_nodes()
    out_value = out.copy()
    sdfg(**{conn[1:]: array for conn, array in inputs.items()}, out=out_value)
    np.testing.assert_allclose(out_value, expected, rtol=1e-5)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("first, second", PAIRS)
def test_gemv(implementation, first, second):
    a, x = operands([(5, 4), (4,)], [first, second])
    y = np.zeros(5, np.float64)
    check(Gemv("gemv"), {"_A": a, "_x": x}, ("_y", y), implementation, a.astype(y.dtype) @ x.astype(y.dtype))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("first, second", PAIRS)
def test_ger(implementation, first, second):
    x, y, a = operands([(5,), (4,), (5, 4)], [first, second, np.float64])
    node = Ger("ger")
    node.alpha = 1.0
    out = np.zeros((5, 4), np.float64)
    expected = a + np.outer(x.astype(np.float64), y.astype(np.float64))
    check(node, {"_x": x, "_y": y, "_A": a}, ("_res", out), implementation, expected)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("first, second", PAIRS)
def test_axpy(implementation, first, second):
    x, y = operands([(6,), (6,)], [first, second])
    node = Axpy("axpy")
    node.a = 2.0
    node.n = 6
    out = np.zeros(6, np.float64)
    check(node, {"_x": x, "_y": y}, ("_res", out), implementation, 2.0 * x.astype(np.float64) + y.astype(np.float64))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("first, second", PAIRS)
@pytest.mark.parametrize("node_type", [Gemm, BatchedMatMul], ids=["gemm", "batched"])
def test_matrix_products(node_type, implementation, first, second):
    batch = (3,) if node_type is BatchedMatMul else ()
    a, b = operands([batch + (4, 5), batch + (5, 2)], [first, second])
    out = np.zeros(batch + (4, 2), np.float64)
    expected = a.astype(np.float64) @ b.astype(np.float64)
    check(node_type("product"), {"_a": a, "_b": b}, ("_c", out), implementation, expected)


# Reproducer (never remove): a float32 batch halved by a float64 scalar times float32 weights did not compile
# (swin_transformer_v2 at float32)
def test_frontend_batched_product_of_a_float64_value_and_float32_weights():
    """NumPy makes the quotient float64, so the product reads its float32 weights in another type."""

    @dace.program
    def scaled_product(x: dace.float32[2, 4, 5], w: dace.float32[3, 5], out: dace.float32[2, 4, 3]):
        z = x / np.sqrt(2.0)
        out[:] = z @ np.transpose(w)

    x, w = operands([(2, 4, 5), (3, 5)], [np.float32, np.float32])
    out = np.zeros((2, 4, 3), np.float32)
    with dace.config.set_temporary("library", "blas", "default_implementation", value="OpenBLAS"):
        scaled_product.to_sdfg()(x=x, w=w, out=out)
    np.testing.assert_allclose(out, (x / np.sqrt(2.0)) @ w.T, rtol=1e-5)


# Reproducer (never remove): a dot or tensor product of a float64 and a float32 operand was refused as invalid
@pytest.mark.parametrize("implementation", [*IMPLEMENTATIONS, "pure_accumulate"])
@pytest.mark.parametrize("first, second", PAIRS)
def test_dot(implementation, first, second):
    x, y = operands([(6,), (6,)], [first, second])
    out = np.zeros(1, np.float64)
    check(Dot("dot"), {"_x": x, "_y": y}, ("_result", out), implementation, x.astype(out.dtype) @ y.astype(out.dtype))


@pytest.mark.parametrize("implementation", ["pure", "TTGT"])
@pytest.mark.parametrize("first, second", PAIRS)
def test_tensordot(implementation, first, second):
    a, b = operands([(3, 4, 5), (5, 2)], [first, second])
    node = TensorDot("tensordot", left_axes=[2], right_axes=[0])
    out = np.zeros((3, 4, 2), np.float64)
    expected = np.tensordot(a.astype(out.dtype), b.astype(out.dtype), axes=1)
    check(node, {"_left_tensor": a, "_right_tensor": b}, ("_out_tensor", out), implementation, expected)


if __name__ == "__main__":
    for implementation in ("pure", "OpenBLAS"):
        for first, second in PAIRS:
            test_gemv(implementation, first, second)
            test_ger(implementation, first, second)
            test_axpy(implementation, first, second)
            test_matrix_products(Gemm, implementation, first, second)
            test_matrix_products(BatchedMatMul, implementation, first, second)
    test_frontend_batched_product_of_a_float64_value_and_float32_weights()
    for first, second in PAIRS:
        for implementation in ("pure", "pure_accumulate", "OpenBLAS"):
            test_dot(implementation, first, second)
        for implementation in ("pure", "TTGT"):
            test_tensordot(implementation, first, second)
