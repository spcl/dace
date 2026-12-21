# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A BLAS coefficient computed at run time is data: ``DemoteNonStructuralSymbols`` wires it to the scalar connector
of the node, while a size property of the node stays symbolic."""

import numpy as np
import pytest

import dace
from dace.libraries.blas import nodes as blas
from dace.libraries.blas.environments import intel_mkl, openblas
from dace.libraries.blas.nodes import axpy as axpy_nodes
from dace.transformation.passes.canonicalize.normalization.demote_non_structural_symbols import (
    DemoteNonStructuralSymbols,
)

IMPLEMENTATIONS = ["pure"] + (["OpenBLAS"] if openblas.OpenBLAS.is_installed() else [])
# An in-place C (nonzero beta) lowers through the vendor expansion for these too, not just the pure one.
GEMM_BETA_IMPLEMENTATIONS = IMPLEMENTATIONS + (["MKL"] if intel_mkl.IntelMKL.is_installed() else [])
S, T = dace.symbol("s"), dace.symbol("t")
M, K, N = 4, 3, 5
RNG = np.random.default_rng(0)


def program(name: str, arrays: dict[str, tuple], coefficients: dict[str, str], dtype=dace.float64):
    """An SDFG whose first edge assigns each symbol of ``coefficients`` from ``xs`` and whose second state is empty."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("xs", [2], dtype)
    for array, shape in arrays.items():
        sdfg.add_array(array, list(shape), dtype)
    for symbol in coefficients:
        sdfg.add_symbol(symbol, dtype)
    first = sdfg.add_state("first")
    state = sdfg.add_state_after(first, "compute", assignments=coefficients)
    return sdfg, state


def connect(state: dace.SDFGState, node: dace.nodes.LibraryNode, inputs: dict[str, str], output: tuple[str, str]):
    state.add_node(node)
    for array, connector in inputs.items():
        state.add_edge(state.add_read(array), None, node, connector, dace.Memlet(array))
    state.add_edge(node, output[0], state.add_write(output[1]), None, dace.Memlet(output[1]))


def demote(sdfg: dace.SDFG) -> None:
    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {})


def wired_source(sdfg: dace.SDFG, state: dace.SDFGState, node: dace.nodes.LibraryNode, connector: str) -> str:
    """The container feeding ``connector``, which must be a scalar the demotion wired."""
    (edge,) = state.in_edges_by_connector(node, connector)
    assert isinstance(sdfg.arrays[edge.data.data], dace.data.Scalar)
    return edge.data.data


def library_node(state: dace.SDFGState) -> dace.nodes.LibraryNode:
    (node,) = [n for n in state.nodes() if isinstance(n, dace.nodes.LibraryNode)]
    return node


def gemm_program(coefficients: dict[str, str], alpha, beta, implementation: str):
    sdfg, state = program("gemm_coefficients", {"A": (M, K), "B": (K, N), "C": (M, N)}, coefficients)
    node = blas.Gemm("gemm", alpha=alpha, beta=beta)
    node.implementation = implementation
    inputs = {"A": "_a", "B": "_b"}
    if beta != 0:
        inputs["C"] = "_c"
    connect(state, node, inputs, ("_c", "C"))
    return sdfg, state, node


def gemv_program(coefficients: dict[str, str], alpha, beta, implementation: str):
    sdfg, state = program("gemv_coefficients", {"A": (M, K), "x": (K,), "y": (M,)}, coefficients)
    node = blas.Gemv("gemv", alpha=alpha, beta=beta)
    node.implementation = implementation
    inputs = {"A": "_A", "x": "_x"}
    if beta != 0:
        inputs["y"] = "_y"
    connect(state, node, inputs, ("_y", "y"))
    return sdfg, state, node


def axpy_program(coefficients: dict[str, str], alpha, implementation: str):
    sdfg, state = program("axpy_coefficients", {"x": (N,), "y": (N,), "res": (N,)}, coefficients)
    node = blas.Axpy("axpy", a=alpha, n=N)
    node.implementation = implementation
    connect(state, node, {"x": "_x", "y": "_y"}, ("_res", "res"))
    return sdfg, state, node


def ger_program(coefficients: dict[str, str], alpha, implementation: str):
    sdfg, state = program("ger_coefficients", {"A": (M, N), "x": (M,), "y": (N,)}, coefficients)
    node = blas.Ger("ger", alpha=alpha)
    node.implementation = implementation
    connect(state, node, {"A": "_A", "x": "_x", "y": "_y"}, ("_res", "A"))
    return sdfg, state, node


def scal_program(coefficients: dict[str, str], alpha, implementation: str):
    sdfg, state = program("scal_coefficients", {"x": (N,), "res": (N,)}, coefficients)
    node = blas.Scal("scal", a=alpha)
    node.implementation = implementation
    connect(state, node, {"x": "_x"}, ("_res", "res"))
    return sdfg, state, node


def symm_program(coefficients: dict[str, str], alpha, beta, implementation: str):
    sdfg, state = program("symm_coefficients", {"A": (M, M), "B": (M, N), "C": (M, N)}, coefficients)
    node = blas.Symm("symm", alpha=alpha, beta=beta)
    node.implementation = implementation
    connect(state, node, {"A": "_A", "B": "_B", "C": "_Cin"}, ("_Cout", "C"))
    return sdfg, state, node


def symv_program(coefficients: dict[str, str], alpha, beta, implementation: str):
    sdfg, state = program("symv_coefficients", {"A": (M, M), "x": (M,), "y": (M,)}, coefficients)
    node = blas.Symv("symv", alpha=alpha, beta=beta)
    node.implementation = implementation
    connect(state, node, {"A": "_A", "x": "_x", "y": "_yin"}, ("_yout", "y"))
    return sdfg, state, node


def syrk_program(coefficients: dict[str, str], alpha, beta, implementation: str):
    sdfg, state = program("syrk_coefficients", {"A": (M, K), "C": (M, M)}, coefficients)
    node = blas.Syrk("syrk", alpha=alpha, beta=beta)
    node.implementation = implementation
    connect(state, node, {"A": "_A", "C": "_Cin"}, ("_Cout", "C"))
    return sdfg, state, node


def einsum_program(coefficients: dict[str, str], alpha, beta):
    sdfg, state = program("einsum_coefficients", {"A": (M, K), "B": (K, N), "C": (M, N)}, coefficients)
    node = blas.Einsum("einsum")
    node.einsum_str = "ij,jk->ik"
    node.alpha, node.beta = alpha, beta
    node.add_in_connector("a")
    node.add_in_connector("b")
    node.add_out_connector("c")
    connect(state, node, {"A": "a", "B": "b"}, ("c", "C"))
    return sdfg, state, node


def matmul_program(coefficients: dict[str, str], alpha, beta, shapes: tuple):
    sdfg, state = program("matmul_coefficients", dict(zip(("A", "B", "C"), shapes)), coefficients)
    node = blas.MatMul("matmul", alpha=alpha, beta=beta)
    connect(state, node, {"A": "_a", "B": "_b"}, ("_c", "C"))
    return sdfg, state, node


def batched_matmul_program(coefficients: dict[str, str], alpha, beta, implementation: str):
    sdfg, state = program("batched_matmul_coefficients", {"A": (2, M, K), "B": (2, K, N), "C": (2, M, N)}, coefficients)
    node = blas.BatchedMatMul("bmm")
    node.alpha, node.beta = alpha, beta
    node.implementation = implementation
    connect(state, node, {"A": "_a", "B": "_b"}, ("_c", "C"))
    return sdfg, state, node


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_gemm_runtime_alpha_becomes_connector(implementation: str):
    sdfg, state, unused = gemm_program({"s": "xs[0] * 2"}, S, 0, implementation)
    demote(sdfg)
    node = library_node(state)
    assert "s" not in sdfg.symbols and node.alpha == 1 and node.alpha_input
    wired_source(sdfg, state, node, "_alpha")
    a, b, c = RNG.random((M, K)), RNG.random((K, N)), np.zeros((M, N))
    xs = np.array([1.5, 0.0])
    sdfg(A=a, B=b, C=c, xs=xs)
    assert np.allclose(c, 3.0 * a @ b)


@pytest.mark.parametrize("implementation", GEMM_BETA_IMPLEMENTATIONS)
def test_gemm_runtime_beta_becomes_connector(implementation: str):
    sdfg, state, unused = gemm_program({"t": "xs[1]"}, 1, T, implementation)
    demote(sdfg)
    node = library_node(state)
    assert "t" not in sdfg.symbols and node.beta == 1 and node.beta_input
    wired_source(sdfg, state, node, "_beta")
    a, b, c = RNG.random((M, K)), RNG.random((K, N)), RNG.random((M, N))
    expected = a @ b + 0.5 * c
    sdfg(A=a, B=b, C=c, xs=np.array([0.0, 0.5]))
    assert np.allclose(c, expected)


def test_gemm_wired_alpha_composes_with_symbolic_property():
    sdfg, state, node = gemm_program({"s": "xs[0]"}, S, 0, "pure")
    sdfg.add_scalar("two", dace.float64)
    node.add_coefficient_connector("_alpha")
    state.add_edge(state.add_read("two"), None, node, "_alpha", dace.Memlet("two[0]"))
    demote(sdfg)
    wired_source(sdfg, state, node, "_alpha")
    a, b, c = RNG.random((M, K)), RNG.random((K, N)), np.zeros((M, N))
    sdfg(A=a, B=b, C=c, xs=np.array([1.5, 0.0]), two=2.0)
    assert node.alpha == 1 and np.allclose(c, 3.0 * a @ b)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_gemv_runtime_alpha_becomes_connector(implementation: str):
    sdfg, state, unused = gemv_program({"s": "xs[0] * 2"}, S, 0, implementation)
    demote(sdfg)
    node = library_node(state)
    assert "s" not in sdfg.symbols and node.alpha == 1
    wired_source(sdfg, state, node, "_alpha")
    a, x, y = RNG.random((M, K)), RNG.random(K), np.zeros(M)
    sdfg(A=a, x=x, y=y, xs=np.array([1.5, 0.0]))
    assert np.allclose(y, 3.0 * a @ x)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_gemv_runtime_beta_becomes_connector(implementation: str):
    sdfg, state, unused = gemv_program({"t": "xs[1]"}, 1, T, implementation)
    demote(sdfg)
    node = library_node(state)
    assert "t" not in sdfg.symbols and node.beta == 1
    wired_source(sdfg, state, node, "_beta")
    a, x, y = RNG.random((M, K)), RNG.random(K), RNG.random(M)
    expected = a @ x + 0.5 * y
    sdfg(A=a, x=x, y=y, xs=np.array([0.0, 0.5]))
    assert np.allclose(y, expected)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_axpy_runtime_alpha_becomes_connector(implementation: str):
    sdfg, state, unused = axpy_program({"s": "xs[0] * 2"}, S, implementation)
    demote(sdfg)
    node = library_node(state)
    assert "s" not in sdfg.symbols and node.a == 1
    wired_source(sdfg, state, node, "_alpha")
    x, y, res = RNG.random(N), RNG.random(N), np.zeros(N)
    sdfg(x=x, y=y, res=res, xs=np.array([1.5, 0.0]))
    assert np.allclose(res, 3.0 * x + y)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_syr2k_runtime_coefficients_become_connectors(implementation: str):
    sdfg, state = program("syr2k_coefficients", {"A": (M, K), "B": (M, K), "C": (M, M)}, {"s": "xs[0]", "t": "xs[1]"})
    node = blas.Syr2k("syr2k", alpha=S, beta=T)
    node.implementation = implementation
    connect(state, node, {"A": "_A", "B": "_B", "C": "_Cin"}, ("_Cout", "C"))
    demote(sdfg)
    assert "s" not in sdfg.symbols and "t" not in sdfg.symbols and node.alpha == 1 and node.beta == 1
    wired_source(sdfg, state, node, "_alpha")
    wired_source(sdfg, state, node, "_beta")
    a, b, c = RNG.random((M, K)), RNG.random((M, K)), RNG.random((M, M))
    expected = np.where(np.tril(np.ones((M, M))) > 0, 2.0 * (a @ b.T + b @ a.T) + 0.5 * c, c)
    sdfg(A=a, B=b, C=c, xs=np.array([2.0, 0.5]))
    assert np.allclose(c, expected)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_ger_runtime_alpha_becomes_connector(implementation: str):
    sdfg, state, unused = ger_program({"s": "xs[0] * 2"}, S, implementation)
    demote(sdfg)
    node = library_node(state)
    assert "s" not in sdfg.symbols and node.alpha == 1
    wired_source(sdfg, state, node, "_alpha")
    a, x, y = RNG.random((M, N)), RNG.random(M), RNG.random(N)
    expected = a + 3.0 * np.outer(x, y)
    sdfg(A=a, x=x, y=y, xs=np.array([1.5, 0.0]))
    assert np.allclose(a, expected)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_scal_runtime_alpha_becomes_connector(implementation: str):
    sdfg, state, unused = scal_program({"s": "xs[0] * 2"}, S, implementation)
    demote(sdfg)
    node = library_node(state)
    assert "s" not in sdfg.symbols and node.a == 1
    wired_source(sdfg, state, node, "_alpha")
    x, res = RNG.random(N), np.zeros(N)
    sdfg(x=x, res=res, xs=np.array([1.5, 0.0]))
    assert np.allclose(res, 3.0 * x)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_symm_runtime_coefficients_become_connectors(implementation: str):
    sdfg, state, unused = symm_program({"s": "xs[0] * 2", "t": "xs[1]"}, S, T, implementation)
    demote(sdfg)
    node = library_node(state)
    assert "s" not in sdfg.symbols and "t" not in sdfg.symbols and node.alpha == 1 and node.beta == 1
    wired_source(sdfg, state, node, "_alpha")
    wired_source(sdfg, state, node, "_beta")
    a = RNG.random((M, M))
    a = a + a.T
    b, c = RNG.random((M, N)), RNG.random((M, N))
    expected = 3.0 * a @ b + 0.5 * c
    sdfg(A=a, B=b, C=c, xs=np.array([1.5, 0.5]))
    assert np.allclose(c, expected)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_symv_runtime_coefficients_become_connectors(implementation: str):
    sdfg, state, unused = symv_program({"s": "xs[0] * 2", "t": "xs[1]"}, S, T, implementation)
    demote(sdfg)
    node = library_node(state)
    assert "s" not in sdfg.symbols and "t" not in sdfg.symbols and node.alpha == 1 and node.beta == 1
    wired_source(sdfg, state, node, "_alpha")
    wired_source(sdfg, state, node, "_beta")
    a = RNG.random((M, M))
    a = a + a.T
    x, y = RNG.random(M), RNG.random(M)
    expected = 3.0 * a @ x + 0.5 * y
    sdfg(A=a, x=x, y=y, xs=np.array([1.5, 0.5]))
    assert np.allclose(y, expected)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_syrk_runtime_coefficients_become_connectors(implementation: str):
    sdfg, state, unused = syrk_program({"s": "xs[0] * 2", "t": "xs[1]"}, S, T, implementation)
    demote(sdfg)
    node = library_node(state)
    assert "s" not in sdfg.symbols and "t" not in sdfg.symbols and node.alpha == 1 and node.beta == 1
    wired_source(sdfg, state, node, "_alpha")
    wired_source(sdfg, state, node, "_beta")
    a, c = RNG.random((M, K)), RNG.random((M, M))
    expected = np.where(np.tril(np.ones((M, M))) > 0, 3.0 * a @ a.T + 0.5 * c, c)
    sdfg(A=a, C=c, xs=np.array([1.5, 0.5]))
    assert np.allclose(c, expected)


def test_einsum_runtime_coefficients_become_connectors():
    sdfg, state, unused = einsum_program({"s": "xs[0] * 2", "t": "xs[1]"}, S, T)
    demote(sdfg)
    node = library_node(state)
    assert "s" not in sdfg.symbols and "t" not in sdfg.symbols and node.alpha == 1 and node.beta == 1
    wired_source(sdfg, state, node, "_alpha")
    wired_source(sdfg, state, node, "_beta")
    a, b, c = RNG.random((M, K)), RNG.random((K, N)), RNG.random((M, N))
    expected = 3.0 * a @ b + 0.5 * c
    sdfg(A=a, B=b, C=c, xs=np.array([1.5, 0.5]))
    assert np.allclose(c, expected)


@pytest.mark.parametrize("shapes", [((M, K), (K, N), (M, N)), ((2, M, K), (2, K, N), (2, M, N)), ((M, K), (K,), (M,))])
def test_matmul_runtime_alpha_becomes_connector(shapes: tuple):
    sdfg, state, unused = matmul_program({"s": "xs[0] * 2"}, S, 0, shapes)
    demote(sdfg)
    state = next(s for s in sdfg.states() if any(isinstance(n, dace.nodes.LibraryNode) for n in s.nodes()))
    node = library_node(state)
    assert "s" not in sdfg.symbols and node.alpha == 1
    sdfg.expand_library_nodes(recursive=False)
    specialized = library_node(state)
    assert specialized is not node
    wired_source(sdfg, state, specialized, "_alpha")
    specialized.implementation = "pure"
    a, b, c = RNG.random(shapes[0]), RNG.random(shapes[1]), np.zeros(shapes[2])
    sdfg(A=a, B=b, C=c, xs=np.array([1.5, 0.0]))
    assert np.allclose(c, 3.0 * (a @ b))


@pytest.mark.parametrize("shapes", [((M, K), (K, N), (M, N)), ((2, M, K), (2, K, N), (2, M, N))])
def test_matmul_runtime_beta_becomes_connector(shapes: tuple):
    sdfg, state, unused = matmul_program({"t": "xs[1]"}, 1, T, shapes)
    demote(sdfg)
    state = next(s for s in sdfg.states() if any(isinstance(n, dace.nodes.LibraryNode) for n in s.nodes()))
    node = library_node(state)
    assert "t" not in sdfg.symbols and node.beta == 1
    sdfg.expand_library_nodes(recursive=False)
    specialized = library_node(state)
    assert specialized is not node
    wired_source(sdfg, state, specialized, "_beta")
    specialized.implementation = "pure"
    a, b, c = RNG.random(shapes[0]), RNG.random(shapes[1]), RNG.random(shapes[2])
    expected = a @ b + 0.5 * c
    sdfg(A=a, B=b, C=c, xs=np.array([0.0, 0.5]))
    assert np.allclose(c, expected)


def test_matmul_dot_refuses_a_wired_coefficient():
    sdfg, state, unused = matmul_program({"s": "xs[0] * 2"}, S, 0, ((M,), (M,), (1,)))
    demote(sdfg)
    node = library_node(state)
    assert "s" not in sdfg.symbols and node.alpha == 1
    with pytest.raises(NotImplementedError, match="Dot takes no alpha or beta"):
        sdfg.expand_library_nodes()


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_batched_matmul_runtime_alpha_becomes_connector(implementation: str):
    sdfg, state, unused = batched_matmul_program({"s": "xs[0] * 2"}, S, 0, implementation)
    demote(sdfg)
    node = library_node(state)
    assert "s" not in sdfg.symbols and node.alpha == 1
    wired_source(sdfg, state, node, "_alpha")
    a, b, c = RNG.random((2, M, K)), RNG.random((2, K, N)), np.zeros((2, M, N))
    sdfg(A=a, B=b, C=c, xs=np.array([1.5, 0.0]))
    assert np.allclose(c, 3.0 * (a @ b))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_batched_matmul_runtime_beta_becomes_connector(implementation: str):
    sdfg, state, unused = batched_matmul_program({"t": "xs[1]"}, 1, T, implementation)
    demote(sdfg)
    node = library_node(state)
    assert "t" not in sdfg.symbols and node.beta == 1
    wired_source(sdfg, state, node, "_beta")
    a, b, c = RNG.random((2, M, K)), RNG.random((2, K, N)), RNG.random((2, M, N))
    expected = a @ b + 0.5 * c
    sdfg(A=a, B=b, C=c, xs=np.array([0.0, 0.5]))
    assert np.allclose(c, expected)


@pytest.mark.parametrize("kind", ["gemm", "gemv"])
def test_pblas_expansion_refuses_a_wired_coefficient(kind: str):
    if kind == "gemm":
        sdfg, state, unused = gemm_program({"s": "xs[0] * 2"}, S, 0, "PBLAS")
    else:
        sdfg, state, unused = gemv_program({"s": "xs[0] * 2"}, S, 0, "PBLAS")
    demote(sdfg)
    node = library_node(state)
    assert "s" not in sdfg.symbols and node.alpha == 1
    with pytest.raises(NotImplementedError, match="PBLAS"):
        sdfg.expand_library_nodes()


@pytest.mark.parametrize("kind", ["gemm", "gemv"])
def test_pblas_expansion_keeps_unit_coefficients(kind: str):
    if kind == "gemm":
        sdfg, state, unused = gemm_program({}, 1, 0, "PBLAS")
    else:
        sdfg, state, unused = gemv_program({}, 1, 0, "PBLAS")
    sdfg.expand_library_nodes()
    assert any(isinstance(n, dace.nodes.NestedSDFG) for n in state.nodes())


def test_gemv_alpha_expression_is_computed_by_a_tasklet():
    sdfg, state, unused = gemv_program({"s": "xs[0]"}, 3 * S + 1, 0, "pure")
    demote(sdfg)
    node = library_node(state)
    assert "s" not in sdfg.symbols and node.alpha == 1
    wired_source(sdfg, state, node, "_alpha")
    a, x, y = RNG.random((M, K)), RNG.random(K), np.zeros(M)
    sdfg(A=a, x=x, y=y, xs=np.array([2.0, 0.0]))
    assert np.allclose(y, 7.0 * a @ x)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("dtype", [np.float32, np.complex128])
def test_axpy_alpha_expression_has_the_operand_type(implementation: str, dtype):
    sdfg, state = program(
        "axpy_typed", {"x": (N,), "y": (N,), "res": (N,)}, {"s": "xs[0]"}, dace.dtype_to_typeclass(dtype)
    )
    node = blas.Axpy("axpy", a=2 * S, n=N)
    node.implementation = implementation
    connect(state, node, {"x": "_x", "y": "_y"}, ("_res", "res"))
    demote(sdfg)
    scale = wired_source(sdfg, state, node, "_alpha")
    assert sdfg.arrays[scale].dtype == dace.dtype_to_typeclass(dtype)
    x, y, res = RNG.random(N).astype(dtype), RNG.random(N).astype(dtype), np.zeros(N, dtype)
    xs = np.array([1.5, 0.0], dtype)
    sdfg(x=x, y=y, res=res, xs=xs)
    assert np.allclose(res, 3.0 * x + y, rtol=1e-5)


def test_size_property_stays_symbolic():
    k = dace.symbol("k")
    sdfg, state = program("axpy_size", {"x": (N,), "y": (N,), "res": (N,)}, {"s": "xs[0]"})
    sdfg.add_symbol("k", dace.int32)
    sdfg.edges()[0].data.assignments["k"] = "5"
    node = blas.Axpy("axpy", a=S, n=k)
    connect(state, node, {"x": "_x", "y": "_y"}, ("_res", "res"))
    assert node.structural_free_symbols == {"k"} and node.free_symbols == {"k", "s"}
    demote(sdfg)
    assert "k" in sdfg.symbols and "s" not in sdfg.symbols
    assert node.a == 1 and node.n == k


def test_block_expansion_refuses_a_wired_coefficient():
    sdfg, state, node = axpy_program({"s": "xs[0]"}, S, "pure")
    demote(sdfg)
    assert axpy_nodes.ExpandAxpyCUDABlock.unsupported(node, state, sdfg) is not None


if __name__ == "__main__":
    for implementation in IMPLEMENTATIONS:
        test_gemm_runtime_alpha_becomes_connector(implementation)
        test_gemv_runtime_alpha_becomes_connector(implementation)
        test_gemv_runtime_beta_becomes_connector(implementation)
        test_axpy_runtime_alpha_becomes_connector(implementation)
        test_syr2k_runtime_coefficients_become_connectors(implementation)
        test_ger_runtime_alpha_becomes_connector(implementation)
        test_scal_runtime_alpha_becomes_connector(implementation)
        test_symm_runtime_coefficients_become_connectors(implementation)
        test_symv_runtime_coefficients_become_connectors(implementation)
        test_syrk_runtime_coefficients_become_connectors(implementation)
        test_batched_matmul_runtime_alpha_becomes_connector(implementation)
        test_batched_matmul_runtime_beta_becomes_connector(implementation)
    for shapes in [((M, K), (K, N), (M, N)), ((2, M, K), (2, K, N), (2, M, N)), ((M, K), (K,), (M,))]:
        test_matmul_runtime_alpha_becomes_connector(shapes)
    for shapes in [((M, K), (K, N), (M, N)), ((2, M, K), (2, K, N), (2, M, N))]:
        test_matmul_runtime_beta_becomes_connector(shapes)
    for kind in ("gemm", "gemv"):
        test_pblas_expansion_refuses_a_wired_coefficient(kind)
        test_pblas_expansion_keeps_unit_coefficients(kind)
    test_einsum_runtime_coefficients_become_connectors()
    test_matmul_dot_refuses_a_wired_coefficient()
    for implementation in GEMM_BETA_IMPLEMENTATIONS:
        test_gemm_runtime_beta_becomes_connector(implementation)
    test_gemm_wired_alpha_composes_with_symbolic_property()
    test_gemv_alpha_expression_is_computed_by_a_tasklet()
    for implementation in IMPLEMENTATIONS:
        for dtype in (np.float32, np.complex128):
            test_axpy_alpha_expression_has_the_operand_type(implementation, dtype)
    test_size_property_stays_symbolic()
    test_block_expansion_refuses_a_wired_coefficient()
