# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A vendor BLAS routine takes one element type, so an operand of another type is converted before the call."""

import numpy as np
import pytest
import scipy.linalg

import dace
from dace.libraries.blas.nodes.axpy import Axpy
from dace.libraries.blas.nodes.batched_matmul import BatchedMatMul
from dace.libraries.blas.nodes.dot import Dot
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.blas.nodes.gemv import Gemv
from dace.libraries.blas.nodes.ger import Ger
from dace.libraries.blas.nodes.scal import Scal
from dace.libraries.blas.nodes.symm import Symm
from dace.libraries.blas.nodes.symv import Symv
from dace.libraries.blas.nodes.syr2k import Syr2k
from dace.libraries.blas.nodes.syrk import Syrk
from dace.libraries.linalg.nodes.tensordot import TensorDot
from dace.libraries.linalg.nodes.triangular_solve import TriangularSolve

PAIRS = [(np.float32, np.float64), (np.float64, np.float32), (np.float32, np.float32)]
IMPLEMENTATIONS = [
    pytest.param("pure", id="pure"),
    pytest.param("OpenBLAS", id="OpenBLAS"),
    pytest.param("cuBLAS", marks=pytest.mark.gpu, id="cuBLAS"),
]


def operands(shapes, types):
    rng = np.random.default_rng(1)
    return [rng.random(shape).astype(t) for shape, t in zip(shapes, types)]


def check(node, inputs, output, implementation, expected, in_place=None):
    """Runs ``node`` with ``inputs`` (connector to array) and one output connector, and compares it with ``expected``.

    :param in_place: An input connector whose container the output writes too.
    """
    sdfg = dace.SDFG("mixed_operand_types")
    state = sdfg.add_state()
    state.add_node(node)
    connector, out = output
    for conn, array in inputs.items():
        strides = [stride // array.itemsize for stride in array.strides]
        sdfg.add_array(conn[1:], array.shape, dace.dtype_to_typeclass(array.dtype.type), strides=strides)
        state.add_edge(
            state.add_read(conn[1:]), None, node, conn, dace.Memlet.from_array(conn[1:], sdfg.arrays[conn[1:]])
        )
    target = "out" if in_place is None else in_place[1:]
    if in_place is None:
        sdfg.add_array("out", out.shape, dace.dtype_to_typeclass(out.dtype.type))
    state.add_edge(node, connector, state.add_write(target), None, dace.Memlet.from_array(target, sdfg.arrays[target]))
    node.implementation = implementation
    if implementation == "cuBLAS":
        sdfg.apply_gpu_transformations()
    sdfg.expand_library_nodes()
    arguments = {conn[1:]: array.copy(order="K") for conn, array in inputs.items()}
    if in_place is None:
        arguments["out"] = out.copy()
    sdfg(**arguments)
    out_value = arguments[target]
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


# Reproducer (never remove): the symmetric and triangular nodes refused operands of two element types
MIXED_THREE = [
    pytest.param((np.float32, np.float64, np.float64), np.float64, id="A32"),
    pytest.param((np.float64, np.float32, np.float64), np.float64, id="B32"),
    pytest.param((np.float64, np.float64, np.float32), np.float64, id="C32"),
    pytest.param((np.float32, np.float32, np.float64), np.float32, id="out32"),
    pytest.param((np.float64, np.complex64, np.complex128), np.complex128, id="complex"),
]


def symmetric(array):
    return np.tril(array) + np.tril(array, -1).T


def updated_triangle(full, prior):
    return np.where(np.tri(full.shape[0], dtype=bool), full, prior)


def check_symm(implementation, types, out_type):
    a, b, c = operands([(4, 4), (4, 3), (4, 3)], types)
    a = symmetric(a)
    out = np.zeros((4, 3), out_type)
    expected = 2 * a.astype(out_type) @ b.astype(out_type) + 3 * c.astype(out_type)
    check(Symm("symm", alpha=2, beta=3), {"_A": a, "_B": b, "_Cin": c}, ("_Cout", out), implementation, expected)


def check_symv(implementation, types, out_type):
    if out_type == np.complex128:  # CBLAS and cuBLAS have no complex symv
        implementation = "pure"
    a, x, y = operands([(4, 4), (4,), (4,)], types)
    a = symmetric(a)
    out = np.zeros(4, out_type)
    expected = 2 * a.astype(out_type) @ x.astype(out_type) + 3 * y.astype(out_type)
    check(Symv("symv", alpha=2, beta=3), {"_A": a, "_x": x, "_yin": y}, ("_yout", out), implementation, expected)


def check_syrk(implementation, types, out_type):
    a, c = operands([(4, 3), (4, 4)], types[1:])
    out = np.zeros((4, 4), out_type)
    wide = a.astype(out_type)
    expected = updated_triangle(2 * wide @ wide.T + 3 * c.astype(out_type), c.astype(out_type))
    check(Syrk("syrk", alpha=2, beta=3), {"_A": a, "_Cin": c}, ("_Cout", out), implementation, expected)


def check_syr2k(implementation, types, out_type):
    a, b, c = operands([(4, 3), (4, 3), (4, 4)], types)
    out = np.zeros((4, 4), out_type)
    wa, wb = a.astype(out_type), b.astype(out_type)
    expected = updated_triangle(2 * (wa @ wb.T + wb @ wa.T) + 3 * c.astype(out_type), c.astype(out_type))
    check(Syr2k("syr2k", alpha=2, beta=3), {"_A": a, "_B": b, "_Cin": c}, ("_Cout", out), implementation, expected)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("types, out_type", MIXED_THREE)
@pytest.mark.parametrize("run", [check_symm, check_symv, check_syrk, check_syr2k])
def test_symmetric_products(run, types, out_type, implementation):
    run(implementation, types, out_type)


# Reproducer (never remove): scal refused an input of another element type than its output
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("first, second", PAIRS)
def test_scal(implementation, first, second):
    (x,) = operands([(6,)], [first])
    out = np.zeros(6, second)
    check(Scal("scal", a=2), {"_x": x}, ("_res", out), implementation, 2 * x.astype(second))


# A column-major operand of another type stays column-major: the routine reads all its matrices in one layout
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_column_major_operand_of_another_type(implementation):
    a, b, c = (np.asfortranarray(x) for x in operands([(4, 4), (4, 3), (4, 3)], [np.float32, np.float64, np.float64]))
    a = np.asfortranarray(symmetric(a))
    expected = a.astype(np.float64) @ b
    check(Symm("symm"), {"_A": a, "_B": b, "_Cin": c}, ("_Cout", c), implementation, expected, in_place="_Cin")


# The node updates its prior operand's container, and reads another operand in another type
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_in_place_update_with_an_operand_of_another_type(implementation):
    a, c = operands([(4, 3), (4, 4)], [np.float32, np.float64])
    expected = updated_triangle(a.astype(np.float64) @ a.T.astype(np.float64) + c, c)
    check(Syrk("syrk", beta=1), {"_A": a, "_Cin": c}, ("_Cout", c), implementation, expected, in_place="_Cin")


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("node_type", [Gemm, Gemv], ids=["gemm", "gemv"])
def test_prior_operand_of_another_type(node_type, implementation):
    columns = (2,) if node_type is Gemm else ()
    a, b, prior = operands([(5, 4), (4,) + columns, (5,) + columns], [np.float64, np.float64, np.float32])
    node = node_type("product", beta=2)
    connectors = ("_a", "_b", "_c") if node_type is Gemm else ("_A", "_x", "_y")
    out = ("_c" if node_type is Gemm else "_y", np.zeros_like(prior, np.float64))
    check(node, dict(zip(connectors, (a, b, prior))), out, implementation, a @ b + 2 * prior.astype(np.float64))


TRIANGULAR = [
    pytest.param((np.float32, np.float64), np.float64, id="A32"),
    pytest.param((np.float64, np.float32), np.float64, id="b32"),
    pytest.param((np.float64, np.float64), np.float32, id="out32"),
    pytest.param((np.float32, np.complex64), np.complex64, id="complex"),
]


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("columns", [(), (3,)], ids=["vector", "matrix"])
@pytest.mark.parametrize("types, out_type", TRIANGULAR)
def test_triangular_solve(types, out_type, columns, implementation):
    a, b = operands([(4, 4), (4,) + columns], types)
    a += 4 * np.eye(4, dtype=a.dtype)
    out = np.zeros_like(b, dtype=out_type)
    expected = np.linalg.solve(np.tril(a).astype(out_type), b.astype(out_type))
    check(TriangularSolve("trsv", lower=True), {"_a": a, "_b": b}, ("_x", out), implementation, expected)


def test_block_lapack_refuses_two_element_types():
    """The in-kernel kernels take one element type, and no copy can be allocated inside a kernel."""
    sdfg = dace.SDFG("block_types")
    sdfg.add_array("a", [4, 4], dace.float32)
    sdfg.add_array("b", [4], dace.float64)
    sdfg.add_array("x", [4], dace.float64)
    state = sdfg.add_state()
    node = TriangularSolve("trsv", lower=True)
    for connector, name in (("_a", "a"), ("_b", "b")):
        state.add_edge(state.add_read(name), None, node, connector, dace.Memlet.from_array(name, sdfg.arrays[name]))
    state.add_edge(node, "_x", state.add_write("x"), None, dace.Memlet("x[0:4]"))
    block = TriangularSolve.implementations["CUDA (block)"]
    assert "element types" in block.refusal(node, state, sdfg)


# Reproducer (never remove): solve_triangular of a float64 matrix and a float32 right-hand side was refused as invalid
@pytest.mark.parametrize("first, second", PAIRS)
def test_frontend_solve_triangular(first, second):
    a_type, b_type = dace.dtype_to_typeclass(first), dace.dtype_to_typeclass(second)
    result = dace.dtype_to_typeclass(np.result_type(first, second).type)

    @dace.program
    def solve(a: a_type[4, 4], b: b_type[4], x: result[4]):
        x[:] = scipy.linalg.solve_triangular(a, b, lower=True)

    a, b = operands([(4, 4), (4,)], [first, second])
    a += 4 * np.eye(4, dtype=a.dtype)
    x = np.zeros(4, np.result_type(first, second))
    sdfg = solve.to_sdfg()
    sdfg(a=a, b=b, x=x)
    np.testing.assert_allclose(x, scipy.linalg.solve_triangular(a, b, lower=True), rtol=1e-5)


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

    for implementation in ("pure", "OpenBLAS"):
        for run in (check_symm, check_symv, check_syrk, check_syr2k):
            for case in MIXED_THREE:
                test_symmetric_products(run, *case.values, implementation)
        for columns in ((), (3,)):
            for case in TRIANGULAR:
                test_triangular_solve(*case.values, columns, implementation)
    for first, second in PAIRS:
        test_frontend_solve_triangular(first, second)
        test_block_lapack_refuses_two_element_types()
        for implementation in ("pure", "OpenBLAS"):
            test_scal(implementation, first, second)
    for implementation in ("pure", "OpenBLAS"):
        test_column_major_operand_of_another_type(implementation)
        test_in_place_update_with_an_operand_of_another_type(implementation)
        test_prior_operand_of_another_type(Gemm, implementation)
        test_prior_operand_of_another_type(Gemv, implementation)
