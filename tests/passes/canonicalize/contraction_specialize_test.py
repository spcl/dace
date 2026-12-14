# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Predicates on ``Contraction`` and their ``SpecializeEinsum`` expansions.

Each test builds the einsum of a member program (transpose, batched) or a former whole-array Symm/Syrk/Syr2k
shape, checks the predicate the shape needs, and expands the einsum. Transpose and batched keep their nodes;
square-GEMM and rank-k shapes stay generic: the whole-array route cannot establish value symmetry, the
two-summand structure, or triangular output, so the universal generic lowering handles them full-matrix.
"""

import numpy as np

import dace
from dace import subsets
from dace.libraries.blas.nodes.batched_matmul import BatchedMatMul
from dace.libraries.blas.nodes.einsum import Einsum, SpecializeEinsum
from dace.libraries.blas.nodes.symm import Symm
from dace.libraries.blas.nodes.syr2k import Syr2k
from dace.libraries.blas.nodes.syrk import Syrk
from dace.libraries.linalg.nodes.transpose import Transpose
from dace.transformation.passes.canonicalize.idiom_recognition import contraction as analysis


def add_einsum(state, name, inputs, output, einsum_str, alpha=1.0, beta=0.0):
    """An ``Einsum`` node wired to full arrays: ``inputs`` maps connector to array, ``output`` is ``(conn, array)``."""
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


def expansion_of(node, state, sdfg):
    """The ``SpecializeEinsum`` expansion of ``node``."""
    return SpecializeEinsum.expansion(node, state, sdfg)


def test_permutation_expands_to_transpose() -> None:
    """The transpose nest's ``ij->ji`` is a permutation and expands to a ``Transpose`` computing ``A.T``."""
    sdfg = dace.SDFG("perm_specialize")
    sdfg.add_array("A", [7, 5], dace.float64)
    sdfg.add_array("B", [5, 7], dace.float64)
    state = sdfg.add_state()
    node = add_einsum(state, "einsum", {"_ein00": "A"}, ("_out", "B"), "ij->ji")

    contraction = analysis.contraction_from_einsum(node, state, sdfg)
    assert contraction is not None and analysis.is_permutation(contraction)
    assert analysis.shared_batch_axis(contraction) is None
    assert analysis.rank_k_update(contraction, sdfg) is None
    assert analysis.symmetric_operand(contraction, sdfg) is None

    expanded = expansion_of(node, state, sdfg)
    assert any(isinstance(n, Transpose) for st in expanded.states() for n in st.nodes())

    sdfg.expand_library_nodes()
    rng = np.random.default_rng(0)
    a = rng.random((7, 5))
    b = np.zeros((5, 7))
    sdfg(A=a, B=b)
    assert np.allclose(b, a.T)


def test_square_gemm_stays_generic() -> None:
    """``ik,kj->ij`` with a square first operand stays generic: shape alone never implies symmetry."""
    m, n = 6, 5
    sdfg = dace.SDFG("symm_specialize")
    sdfg.add_array("A", [m, m], dace.float64)
    sdfg.add_array("B", [m, n], dace.float64)
    sdfg.add_array("C", [m, n], dace.float64)
    state = sdfg.add_state()
    node = add_einsum(state, "einsum", {"_ein00": "A", "_ein01": "B"}, ("_out", "C"), "ik,kj->ij", alpha=1.5, beta=1.2)

    contraction = analysis.contraction_from_einsum(node, state, sdfg)
    assert contraction is not None and not analysis.is_permutation(contraction)
    found = analysis.symmetric_operand(contraction, sdfg)
    assert found is not None and found.array == "A"
    assert analysis.rank_k_update(contraction, sdfg) is None
    assert analysis.shared_batch_axis(contraction) is None

    expanded = expansion_of(node, state, sdfg)
    assert not any(isinstance(n, Symm) for st in expanded.states() for n in st.nodes())

    # No explicit ``expand_library_nodes``: the generic lowering validates through the compile path; an explicit
    # full expand hits a pre-existing unused-symbols validation (also seen on the stock non-square GEMM).
    rng = np.random.default_rng(1)
    raw = rng.random((m, m))
    a = np.tril(raw) + np.tril(raw, -1).T
    b, c = rng.random((m, n)), rng.random((m, n))
    want = 1.5 * (a @ b) + 1.2 * c
    sdfg(A=a, B=b, C=c)
    assert np.allclose(c, want)


def test_rank_k_shapes_stay_generic() -> None:
    """``ik,jk->ij`` rank-k shapes stay generic full-matrix: no triangular write, no double product."""
    n, k = 6, 4
    rng = np.random.default_rng(2)

    sdfg = dace.SDFG("syrk_specialize")
    sdfg.add_array("A", [n, k], dace.float64)
    sdfg.add_array("C", [n, n], dace.float64)
    state = sdfg.add_state()
    node = Einsum("einsum")
    node.einsum_str = "ik,jk->ij"
    node.alpha = 1.5
    node.beta = 1.2
    for conn in ("_ein00", "_ein01"):
        node.add_in_connector(conn)
    node.add_out_connector("_out")
    state.add_node(node)
    read = state.add_read("A")
    state.add_edge(read, None, node, "_ein00", dace.Memlet("A"))
    state.add_edge(read, None, node, "_ein01", dace.Memlet("A"))
    state.add_edge(node, "_out", state.add_write("C"), None, dace.Memlet("C"))

    contraction = analysis.contraction_from_einsum(node, state, sdfg)
    assert contraction is not None
    assert analysis.rank_k_update(contraction, sdfg) == "syrk"
    assert analysis.symmetric_operand(contraction, sdfg) is None
    assert analysis.shared_batch_axis(contraction) is None

    expanded = expansion_of(node, state, sdfg)
    assert not any(isinstance(n, Syrk) for st in expanded.states() for n in st.nodes())
    assert not any(isinstance(n, (Syrk, Syr2k, Symm)) for st in expanded.states() for n in st.nodes())

    # No explicit ``expand_library_nodes`` here either (see above): run through the compile path.
    a, c = rng.random((n, k)), rng.random((n, n))
    want = 1.5 * (a @ a.T) + 1.2 * c
    sdfg(A=a, C=c)
    assert np.allclose(c, want)

    sdfg2 = dace.SDFG("syr2k_specialize")
    sdfg2.add_array("A", [n, k], dace.float64)
    sdfg2.add_array("B", [n, k], dace.float64)
    sdfg2.add_array("C", [n, n], dace.float64)
    state2 = sdfg2.add_state()
    node2 = add_einsum(
        state2, "einsum", {"_ein00": "A", "_ein01": "B"}, ("_out", "C"), "ik,jk->ij", alpha=1.5, beta=1.2
    )

    contraction2 = analysis.contraction_from_einsum(node2, state2, sdfg2)
    assert contraction2 is not None
    assert analysis.rank_k_update(contraction2, sdfg2) == "syr2k"

    expanded2 = expansion_of(node2, state2, sdfg2)
    assert not any(isinstance(n, Syr2k) for st in expanded2.states() for n in st.nodes())
    assert not any(isinstance(n, (Syrk, Syr2k, Symm)) for st in expanded2.states() for n in st.nodes())

    a, b, c = rng.random((n, k)), rng.random((n, k)), rng.random((n, n))
    want = 1.5 * (a @ b.T) + 1.2 * c
    sdfg2(A=a, B=b, C=c)
    assert np.allclose(c, want)


def test_shared_batch_axis_expands_to_batched_matmul() -> None:
    """``bik,bkj->bij`` shares ``b`` across every operand and the output: one ``BatchedMatMul``."""
    b, m, n, k = 3, 6, 5, 4
    sdfg = dace.SDFG("batch_specialize")
    sdfg.add_array("A", [b, m, k], dace.float64)
    sdfg.add_array("B", [b, k, n], dace.float64)
    sdfg.add_array("C", [b, m, n], dace.float64)
    state = sdfg.add_state()
    node = add_einsum(state, "einsum", {"_ein00": "A", "_ein01": "B"}, ("_out", "C"), "bik,bkj->bij")

    contraction = analysis.contraction_from_einsum(node, state, sdfg)
    assert contraction is not None and not analysis.is_permutation(contraction)
    assert analysis.shared_batch_axis(contraction) == "b"
    assert analysis.rank_k_update(contraction, sdfg) is None
    assert analysis.symmetric_operand(contraction, sdfg) is None

    expanded = expansion_of(node, state, sdfg)
    assert any(isinstance(n, BatchedMatMul) for st in expanded.states() for n in st.nodes())

    sdfg.expand_library_nodes()
    rng = np.random.default_rng(3)
    a, bmat = rng.random((b, m, k)), rng.random((b, k, n))
    c = np.zeros((b, m, n))
    sdfg(A=a, B=bmat, C=c)
    assert np.allclose(c, a @ bmat)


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
    test_permutation_expands_to_transpose()
    test_square_gemm_stays_generic()
    test_rank_k_shapes_stay_generic()
    test_shared_batch_axis_expands_to_batched_matmul()
    test_noncanonical_ranges_are_not_whole_array()
    test_reversed_memlet_does_not_form_contraction()
