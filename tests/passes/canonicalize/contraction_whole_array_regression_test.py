# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Whole-array ``Einsum`` stays generic where the loop-form premises are missing.

Nonsymmetric square GEMM, distinct-array rank-k shapes, asymmetric preinitialized outputs, and noncanonical
full-cardinality ranges must not reach ``Symm``/``Syrk``/``Syr2k``: the universal generic lowering computes the
whole matrix.
"""

import numpy as np

import dace
from dace import subsets
from dace.libraries.blas.nodes.einsum import Einsum, SpecializeEinsum
from dace.libraries.blas.nodes.symm import Symm
from dace.libraries.blas.nodes.syr2k import Syr2k
from dace.libraries.blas.nodes.syrk import Syrk
from dace.transformation.passes.canonicalize.idiom_recognition import contraction as analysis


def add_einsum(state, name, inputs, output, einsum_str, alpha=1.0, beta=0.0):
    node = Einsum(name)
    node.einsum_str = einsum_str
    node.alpha = alpha
    node.beta = beta
    for conn in inputs:
        node.add_in_connector(conn)
    node.add_out_connector(output[0])
    state.add_node(node)
    for conn, array in inputs.items():
        state.add_edge(state.add_read(array), None, node, conn, dace.Memlet(array))
    state.add_edge(node, output[0], state.add_write(output[1]), None, dace.Memlet(output[1]))
    return node


def assert_generic(node, state, sdfg):
    expanded = SpecializeEinsum.expansion(node, state, sdfg)
    assert not any(isinstance(n, (Symm, Syrk, Syr2k)) for st in expanded.states() for n in st.nodes())
    return expanded


def test_nonsymmetric_square_gemm_is_generic() -> None:
    m, n = 4, 3
    sdfg = dace.SDFG("nonsymm_square_generic")
    sdfg.add_array("A", [m, m], dace.float64)
    sdfg.add_array("B", [m, n], dace.float64)
    sdfg.add_array("C", [m, n], dace.float64)
    state = sdfg.add_state()
    node = add_einsum(state, "einsum", {"_ein00": "A", "_ein01": "B"}, ("_out", "C"), "ik,kj->ij", alpha=1.5, beta=1.2)
    assert analysis.contraction_from_einsum(node, state, sdfg) is not None
    assert_generic(node, state, sdfg)
    a = np.arange(m * m, dtype=np.float64).reshape(m, m)
    b = (np.arange(m * n, dtype=np.float64).reshape(m, n) + 100.0) / 10.0
    c0 = (np.arange(m * n, dtype=np.float64).reshape(m, n) + 1000.0) / 100.0
    want = 1.5 * (a @ b) + 1.2 * c0
    c = c0.copy()
    sdfg(A=a.copy(), B=b.copy(), C=c)
    assert np.allclose(c, want)


def test_distinct_array_single_product_is_generic() -> None:
    n, k = 3, 2
    sdfg = dace.SDFG("distinct_single_product_generic")
    sdfg.add_array("A", [n, k], dace.float64)
    sdfg.add_array("B", [n, k], dace.float64)
    sdfg.add_array("C", [n, n], dace.float64)
    state = sdfg.add_state()
    node = add_einsum(state, "einsum", {"_ein00": "A", "_ein01": "B"}, ("_out", "C"), "ik,jk->ij", alpha=1.0, beta=0.0)
    assert_generic(node, state, sdfg)
    a = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    b = np.array([[6.0, 5.0], [4.0, 3.0], [2.0, 1.0]])
    c = np.zeros((n, n))
    sdfg(A=a.copy(), B=b.copy(), C=c)
    assert np.allclose(c, a @ b.T)


def test_syrk_shape_with_asymmetric_output_is_generic() -> None:
    n, k = 3, 2
    sdfg = dace.SDFG("syrk_shape_generic")
    sdfg.add_array("A", [n, k], dace.float64)
    sdfg.add_array("C", [n, n], dace.float64)
    state = sdfg.add_state()
    node = Einsum("einsum")
    node.einsum_str = "ik,jk->ij"
    node.alpha = 1.0
    node.beta = 1.0
    for conn in ("_ein00", "_ein01"):
        node.add_in_connector(conn)
    node.add_out_connector("_out")
    state.add_node(node)
    read = state.add_read("A")
    state.add_edge(read, None, node, "_ein00", dace.Memlet("A"))
    state.add_edge(read, None, node, "_ein01", dace.Memlet("A"))
    state.add_edge(node, "_out", state.add_write("C"), None, dace.Memlet("C"))
    assert_generic(node, state, sdfg)
    a = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    c0 = np.array([[100.0, 1.0, 2.0], [3.0, 104.0, 5.0], [6.0, 7.0, 108.0]])
    want = (a @ a.T) + c0
    c = c0.copy()
    sdfg(A=a.copy(), C=c)
    assert np.allclose(c, want)


def test_syr2k_shape_with_asymmetric_output_is_generic() -> None:
    n, k = 3, 2
    sdfg = dace.SDFG("syr2k_shape_generic")
    sdfg.add_array("A", [n, k], dace.float64)
    sdfg.add_array("B", [n, k], dace.float64)
    sdfg.add_array("C", [n, n], dace.float64)
    state = sdfg.add_state()
    node = add_einsum(state, "einsum", {"_ein00": "A", "_ein01": "B"}, ("_out", "C"), "ik,jk->ij", alpha=1.0, beta=1.0)
    assert_generic(node, state, sdfg)
    a = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    b = np.array([[6.0, 5.0], [4.0, 3.0], [2.0, 1.0]])
    c0 = np.array([[100.0, 1.0, 2.0], [3.0, 104.0, 5.0], [6.0, 7.0, 108.0]])
    want = (a @ b.T) + c0
    c = c0.copy()
    sdfg(A=a.copy(), B=b.copy(), C=c)
    assert np.allclose(c, want)


def test_noncanonical_ranges_are_not_whole_array() -> None:
    assert analysis.covers_whole_array(subsets.Range([(0, 3, 1)]), [4])
    assert not analysis.covers_whole_array(subsets.Range([(0, 1, 1)]), [4])
    assert not analysis.covers_whole_array(subsets.Range([(3, 0, -1)]), [4])
    assert not analysis.covers_whole_array(subsets.Range([(1, 4, 1)]), [4])
    assert not analysis.covers_whole_array(subsets.Range([(0, 2, 2)]), [2])
    assert not analysis.covers_whole_array(subsets.Range([(0, 3, 2)]), [2])
    assert not analysis.covers_whole_array(subsets.Range([(3, 0, -1), (0, 2, 1)]), [4, 3])


def test_reversed_memlet_does_not_form_contraction() -> None:
    sdfg = dace.SDFG("reversed_memlet_rejected")
    sdfg.add_array("A", [4, 4], dace.float64)
    sdfg.add_array("B", [4, 4], dace.float64)
    sdfg.add_array("C", [4, 4], dace.float64)
    state = sdfg.add_state()
    node = Einsum("e")
    node.einsum_str = "ik,kj->ij"
    node.add_in_connector("_ein00")
    node.add_in_connector("_ein01")
    node.add_out_connector("_out")
    state.add_node(node)
    state.add_edge(
        state.add_read("A"), None, node, "_ein00", dace.Memlet(data="A", subset=subsets.Range([(3, 0, -1), (0, 3, 1)]))
    )
    state.add_edge(state.add_read("B"), None, node, "_ein01", dace.Memlet("B"))
    state.add_edge(node, "_out", state.add_write("C"), None, dace.Memlet("C"))
    assert analysis.contraction_from_einsum(node, state, sdfg) is None


if __name__ == "__main__":
    test_nonsymmetric_square_gemm_is_generic()
    test_distinct_array_single_product_is_generic()
    test_syrk_shape_with_asymmetric_output_is_generic()
    test_syr2k_shape_with_asymmetric_output_is_generic()
    test_noncanonical_ranges_are_not_whole_array()
    test_reversed_memlet_does_not_form_contraction()
