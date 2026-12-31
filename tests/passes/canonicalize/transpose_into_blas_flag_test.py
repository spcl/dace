# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""After finalize, a matrix transpose whose only reader is a BLAS operand is that operand's transpose flag."""

import numpy as np

import dace
from dace.libraries.blas.nodes.matmul import MatMul
from dace.libraries.linalg.nodes.transpose import Transpose
from dace.libraries.linalg.nodes.ttranspose import TensorTranspose
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target
from dace.transformation.passes.finalize.transpose_into_blas_flag import transposes_as_blas_flags

G, P, S = (dace.symbol(s) for s in "GPS")


def transposes(sdfg: dace.SDFG) -> list:
    return [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, (Transpose, TensorTranspose))]


def finalized(program) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg)
    return finalize_for_target(sdfg, "cpu")


def test_a_transposed_gemm_operand_is_read_in_place():
    """kleinman_bylander_nonlocal's ``beta @ (dij @ (beta.T @ psi))``: no 116 MB copy of ``beta``, the GEMM transposes
    it by its flag."""

    @dace.program
    def nonlocal_apply(
        beta: dace.float64[G, P], psi: dace.float64[G, S], dij: dace.float64[P, P], out: dace.float64[G, S]
    ):
        overlap = beta.T @ psi
        out[:] = beta @ (dij @ overlap)

    sdfg = finalized(nonlocal_apply)
    assert not transposes(sdfg)
    rng = np.random.default_rng(6)
    beta, psi, dij = rng.random((40, 7)), rng.random((40, 5)), rng.random((7, 7))
    out = np.zeros((40, 5))
    sdfg(beta=beta, psi=psi, dij=dij, out=out, G=40, P=7, S=5)
    np.testing.assert_allclose(out, beta @ (dij @ (beta.T @ psi)))


def test_a_transpose_an_elementwise_map_reads_stays_a_copy():
    @dace.program
    def shifted(beta: dace.float64[G, P], out: dace.float64[P, G]):
        out[:] = np.transpose(beta) + 1.0

    sdfg = finalized(shifted)
    beta = np.random.default_rng(7).random((40, 7))
    out = np.zeros((7, 40))
    sdfg(beta=beta, out=out, G=40, P=7)
    np.testing.assert_allclose(out, beta.T + 1.0)


def test_a_gemm_on_a_window_of_a_transpose_keeps_the_transpose():
    """The operand is ``T[0:2, 0:2]``: flipping the flag would hand the GEMM all of ``A``."""
    sdfg = dace.SDFG("transpose_window_operand")
    sdfg.add_array("A", [3, 5], dace.float64)
    sdfg.add_array("B", [2, 4], dace.float64)
    sdfg.add_array("C", [2, 4], dace.float64)
    sdfg.add_array("T", [5, 3], dace.float64, transient=True)
    state = sdfg.add_state()
    temp = state.add_access("T")
    transpose = Transpose("transpose", dtype=dace.float64)
    state.add_edge(state.add_read("A"), None, transpose, "_inp", dace.Memlet("A[0:3, 0:5]"))
    state.add_edge(transpose, "_out", temp, None, dace.Memlet("T[0:5, 0:3]"))
    gemm = MatMul("gemm")
    state.add_edge(temp, None, gemm, "_a", dace.Memlet("T[0:2, 0:2]"))
    state.add_edge(state.add_read("B"), None, gemm, "_b", dace.Memlet("B[0:2, 0:4]"))
    state.add_edge(gemm, "_c", state.add_write("C"), None, dace.Memlet("C[0:2, 0:4]"))

    assert transposes_as_blas_flags(sdfg) == 0
    assert transposes(sdfg) == [transpose]


def test_a_transpose_two_products_read_folds_into_both():
    """quatrex_rgf's ``xr.T`` feeds two products: each takes it by its flag and the copy is gone."""
    sdfg = dace.SDFG("transpose_two_products")
    for name, shape in (("A", [3, 5]), ("B", [3, 4]), ("C", [5, 4]), ("D", [4, 5]), ("E", [4, 3])):
        sdfg.add_array(name, shape, dace.float64)
    sdfg.add_array("T", [5, 3], dace.float64, transient=True)
    state = sdfg.add_state()
    temp = state.add_access("T")
    transpose = Transpose("transpose", dtype=dace.float64)
    state.add_edge(state.add_read("A"), None, transpose, "_inp", dace.Memlet("A[0:3, 0:5]"))
    state.add_edge(transpose, "_out", temp, None, dace.Memlet("T[0:5, 0:3]"))
    left, right = MatMul("left"), MatMul("right")
    state.add_edge(temp, None, left, "_a", dace.Memlet("T[0:5, 0:3]"))
    state.add_edge(state.add_read("B"), None, left, "_b", dace.Memlet("B[0:3, 0:4]"))
    state.add_edge(left, "_c", state.add_write("C"), None, dace.Memlet("C[0:5, 0:4]"))
    state.add_edge(state.add_read("D"), None, right, "_a", dace.Memlet("D[0:4, 0:5]"))
    state.add_edge(temp, None, right, "_b", dace.Memlet("T[0:5, 0:3]"))
    state.add_edge(right, "_c", state.add_write("E"), None, dace.Memlet("E[0:4, 0:3]"))

    assert transposes_as_blas_flags(sdfg) == 1
    assert not transposes(sdfg) and "T" not in sdfg.arrays
    assert (left.transA, left.transB, right.transA, right.transB) == (True, False, False, True)
    rng = np.random.default_rng(8)
    A, B, D = rng.random((3, 5)), rng.random((3, 4)), rng.random((4, 5))
    C, E = np.zeros((5, 4)), np.zeros((4, 3))
    sdfg(A=A, B=B, C=C, D=D, E=E)
    np.testing.assert_allclose(C, A.T @ B)
    np.testing.assert_allclose(E, D @ A.T)


def test_a_transposed_view_whose_size_is_spelled_unlike_its_extents_folds():
    """ls3df_scf's ``proj.reshape(-1, nproj).T @ psi``: the view's ``total_size`` is ``nproj*(Lb**3 - 1) + nproj``."""
    sdfg = dace.SDFG("transpose_of_reshaped_view")
    sdfg.add_array("A", [G, G, G, P], dace.float64)
    sdfg.add_array("B", [G**3, S], dace.float64)
    sdfg.add_array("C", [P, S], dace.float64)
    sdfg.add_view("V", [G**3, P], dace.float64)
    sdfg.arrays["V"].total_size = P * (G**3 - 1) + P
    sdfg.add_array("T", [P, G**3], dace.float64, transient=True)
    state = sdfg.add_state()
    view, temp = state.add_access("V"), state.add_access("T")
    state.add_edge(state.add_read("A"), None, view, "views", dace.Memlet.from_array("A", sdfg.arrays["A"]))
    transpose = Transpose("transpose", dtype=dace.float64)
    state.add_edge(view, None, transpose, "_inp", dace.Memlet.from_array("V", sdfg.arrays["V"]))
    state.add_edge(transpose, "_out", temp, None, dace.Memlet.from_array("T", sdfg.arrays["T"]))
    product = MatMul("product")
    state.add_edge(temp, None, product, "_a", dace.Memlet.from_array("T", sdfg.arrays["T"]))
    state.add_edge(state.add_read("B"), None, product, "_b", dace.Memlet.from_array("B", sdfg.arrays["B"]))
    state.add_edge(product, "_c", state.add_write("C"), None, dace.Memlet.from_array("C", sdfg.arrays["C"]))

    assert transposes_as_blas_flags(sdfg) == 1
    assert not transposes(sdfg) and product.transA
    rng = np.random.default_rng(9)
    A, B, C = rng.random((3, 3, 3, 7)), rng.random((27, 5)), np.zeros((7, 5))
    sdfg(A=A, B=B, C=C, G=3, P=7, S=5)
    np.testing.assert_allclose(C, A.reshape(27, 7).T @ B)


def test_a_transpose_read_again_after_its_source_is_rewritten_stays_a_copy():
    """``t = A.T; C = t @ B; A = C; E = t @ C``: folded, the second product would read ``A`` unordered with its write."""
    sdfg = dace.SDFG("transpose_source_rewritten")
    for name in "ABCE":
        sdfg.add_array(name, [4, 4], dace.float64)
    sdfg.add_array("T", [4, 4], dace.float64, transient=True)
    state = sdfg.add_state()
    temp, mid = state.add_access("T"), state.add_access("C")
    transpose = Transpose("transpose", dtype=dace.float64)
    state.add_edge(state.add_read("A"), None, transpose, "_inp", dace.Memlet("A[0:4, 0:4]"))
    state.add_edge(transpose, "_out", temp, None, dace.Memlet("T[0:4, 0:4]"))
    first, second = MatMul("first"), MatMul("second")
    state.add_edge(temp, None, first, "_a", dace.Memlet("T[0:4, 0:4]"))
    state.add_edge(state.add_read("B"), None, first, "_b", dace.Memlet("B[0:4, 0:4]"))
    state.add_edge(first, "_c", mid, None, dace.Memlet("C[0:4, 0:4]"))
    state.add_edge(mid, None, state.add_write("A"), None, dace.Memlet("C[0:4, 0:4]"))
    state.add_edge(temp, None, second, "_a", dace.Memlet("T[0:4, 0:4]"))
    state.add_edge(mid, None, second, "_b", dace.Memlet("C[0:4, 0:4]"))
    state.add_edge(second, "_c", state.add_write("E"), None, dace.Memlet("E[0:4, 0:4]"))

    assert transposes_as_blas_flags(sdfg) == 0
    rng = np.random.default_rng(10)
    A, B = rng.random((4, 4)), rng.random((4, 4))
    C, E, before = np.zeros((4, 4)), np.zeros((4, 4)), A.copy()
    sdfg(A=A, B=B, C=C, E=E)
    np.testing.assert_allclose(E, before.T @ (before.T @ B))


if __name__ == "__main__":
    test_a_gemm_on_a_window_of_a_transpose_keeps_the_transpose()
    test_a_transposed_gemm_operand_is_read_in_place()
    test_a_transpose_an_elementwise_map_reads_stays_a_copy()
    test_a_transpose_two_products_read_folds_into_both()
    test_a_transposed_view_whose_size_is_spelled_unlike_its_extents_folds()
    test_a_transpose_read_again_after_its_source_is_rewritten_stays_a_copy()
