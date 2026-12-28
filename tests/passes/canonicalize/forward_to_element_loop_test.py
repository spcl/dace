# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``ForwardToElement``: a loop staging its sum in a scalar accumulates into the output element instead."""

import numpy as np

import dace
from dace.libraries.blas.nodes.einsum import Einsum
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.forward_to_element import ForwardToElement
from dace.transformation.passes.canonicalize.pipeline import canonicalize

M, N, K = (dace.symbol(s, dace.int64, positive=True) for s in "MNK")


@dace.program
def staged_product(A: dace.float64[M, K], B: dace.float64[N, K], C: dace.float64[M, N]):
    for i in range(M):
        for j in range(N):
            acc = 0.0
            for l in range(K):
                acc += A[i, l] * B[j, l]
            C[i, j] = acc


@dace.program
def staged_conjugate_overlap(A: dace.complex128[M, K], B: dace.complex128[N, K], C: dace.complex128[M, N]):
    for i in range(M):
        for j in range(N):
            acc = 0.0 + 0.0j
            for l in range(K):
                acc = acc + np.conj(A[i, l]) * B[j, l]
            C[i, j] = acc


@dace.program
def staged_offset_overlap(psi: dace.complex128[M, K], sc: dace.complex128[M, M], nb: dace.int64, nc: dace.int64):
    for i in range(nc):
        for j in range(nb + nc):
            acc = 0.0 + 0j
            for l in range(K):
                acc = acc + np.conj(psi[i + nb, l]) * psi[j, l]
            sc[i + nb, j] = acc


@dace.program
def staged_sum_read_by_the_loop(A: dace.float64[M, K], C: dace.float64[M]):
    for i in range(M):
        acc = 0.0
        for l in range(K):
            acc += A[i, l] * C[i]
        C[i] = acc


@dace.program
def staged_sum_kept_after(A: dace.float64[M, K], B: dace.float64[K], C: dace.float64[M], D: dace.float64[M]):
    for i in range(M):
        acc = 0.0
        for l in range(K):
            acc += A[i, l] * B[l]
        C[i] = acc
        D[i] = acc * 2.0


@dace.program
def staged_row_sum(A: dace.float64[M, K], C: dace.float64[M]):
    for i in range(M):
        acc = 0.0
        for l in range(K):
            acc += A[i, l]
        C[i] = acc


@dace.program
def staged_maximum_of_products(A: dace.float64[M, K], B: dace.float64[M, K], C: dace.float64[1]):
    acc = 0.0
    for i in range(M):
        for l in range(K):
            acc = max(acc, abs(A[i, l] * B[i, l]))
    C[0] = acc


@dace.program
def calls_staged_product(A: dace.float64[M, K], B: dace.float64[N, K], C: dace.float64[M, N]):
    staged_product(A, B, C)


def operands(m: int, n: int, k: int, dtype: type) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((m, k)), rng.standard_normal((n, k))
    if dtype is np.complex128:
        a, b = a + 1j * rng.standard_normal((m, k)), b + 1j * rng.standard_normal((n, k))
    return a, b


def test_a_product_staged_in_a_scalar_lifts_like_the_direct_spelling():
    """``acc = 0; acc += A[i, l] * B[j, l]; C[i, j] = acc`` canonicalizes to one ``Einsum``, as ``C[i, j] += ...``
    does; it stayed a nest of two maps before."""
    sdfg = canonicalize(staged_product.to_sdfg(simplify=False), target="cpu")
    assert sum(isinstance(n, Einsum) for n, owner in sdfg.all_nodes_recursive()) == 1
    a, b = operands(4, 6, 11, np.float64)
    c = np.zeros((4, 6))
    sdfg(A=a, B=b, C=c, M=4, N=6, K=11)
    assert np.allclose(c, a @ b.T, rtol=1e-13, atol=1e-13)


def test_a_staged_conjugate_overlap_lifts_to_one_einsum():
    """QE cegterg's ``_matmul_cA_Bt``, spelled ``acc = acc + conj(A[i, l]) * B[j, l]`` (the sum goes through a staging
    scalar before it reaches ``acc``): one contraction."""
    sdfg = canonicalize(staged_conjugate_overlap.to_sdfg(simplify=False), target="cpu")
    assert sum(isinstance(n, Einsum) for n, owner in sdfg.all_nodes_recursive()) == 1
    a, b = operands(5, 3, 17, np.complex128)
    c = np.zeros((5, 3), dtype=np.complex128)
    sdfg(A=a, B=b, C=c, M=5, N=3, K=17)
    assert np.allclose(c, np.conj(a) @ b.T, rtol=1e-13, atol=1e-13)


def test_a_staged_overlap_at_an_offset_lifts_to_one_einsum():
    """cegterg's new-band rows ``sc[nbase + i, j]``: the frontend binds ``i + nb`` on the edge into the copy, after
    the loop, and the operand reads rows from ``nb`` on. One contraction over the shifted ranges."""
    sdfg = canonicalize(staged_offset_overlap.to_sdfg(simplify=False), target="cpu")
    assert sum(isinstance(n, Einsum) for n, owner in sdfg.all_nodes_recursive()) == 1
    m, k, nb, nc = 9, 13, 3, 4
    psi, other = operands(m, 1, k, np.complex128)
    sc = np.zeros((m, m), dtype=np.complex128)
    want = sc.copy()
    want[nb : nb + nc, : nb + nc] = np.conj(psi[nb : nb + nc]) @ psi[: nb + nc].T
    sdfg(psi=psi, sc=sc, nb=nb, nc=nc, M=m, K=k)
    assert np.allclose(sc, want, rtol=1e-13, atol=1e-13)


def test_the_staged_scalar_becomes_the_output_element():
    """The pass alone: the scalar is gone, the loop accumulates into ``C[i, j]``, and the values stay."""
    sdfg = staged_product.to_sdfg(simplify=True)
    assert ForwardToElement().apply_pass(sdfg, {}) == 1
    assert "acc" not in sdfg.arrays
    a, b = operands(3, 4, 7, np.float64)
    c = np.full((3, 4), 5.0)
    sdfg(A=a, B=b, C=c, M=3, N=4, K=7)
    assert np.allclose(c, a @ b.T, rtol=1e-13, atol=1e-13)


def test_an_output_the_loop_reads_keeps_its_staged_sum():
    """The loop reads ``C[i]``: accumulating into it would feed partial sums back, so nothing is forwarded."""
    sdfg = staged_sum_read_by_the_loop.to_sdfg(simplify=True)
    assert ForwardToElement().apply_pass(sdfg, {}) is None
    a, other = operands(3, 1, 5, np.float64)
    c = np.arange(1.0, 4.0)
    want = (a * c[:, None]).sum(axis=1)
    sdfg(A=a, C=c, M=3, K=5)
    assert np.allclose(c, want)


def test_a_staged_sum_read_after_the_copy_stays_staged():
    """``acc`` is read again after ``C[i] = acc``: the scalar keeps its own value, so nothing is forwarded."""
    sdfg = staged_sum_kept_after.to_sdfg(simplify=True)
    assert ForwardToElement().apply_pass(sdfg, {}) is None
    assert any(isinstance(n, nodes.AccessNode) and n.data == "acc" for n, owner in sdfg.all_nodes_recursive())


def test_a_plain_row_sum_keeps_its_register_scalar():
    """A sum of one array's values is no contraction: forwarding it would make the row's output element the
    accumulator, a memory update per term and a zero-fill the reduction does not absorb (two parallel regions)."""
    sdfg = staged_row_sum.to_sdfg(simplify=True)
    assert ForwardToElement().apply_pass(sdfg, {}) is None
    assert "acc" in sdfg.arrays


def test_a_maximum_of_products_keeps_its_register_scalar():
    """Reproducer: a ``max`` update over products passed as a contraction and moved into ``C[0]``, so the parallel
    loop then carried a dependence on ``C[0]`` instead of a max reduction (ICON's CFL clipping)."""
    sdfg = staged_maximum_of_products.to_sdfg(simplify=True)
    assert ForwardToElement().apply_pass(sdfg, {}) is None
    assert "acc" in sdfg.arrays


def test_a_staged_product_inside_a_nested_sdfg_forwards():
    """Reproducer: the pass paired a nested SDFG's loop with its parent's descriptors and raised ``KeyError: 'acc'``
    (the GPU canonicalization of a map whose body sums in a staged scalar)."""
    outer = calls_staged_product.to_sdfg(simplify=False)
    inner = next(n.sdfg for n, parent in outer.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG))
    inner.simplify()
    assert ForwardToElement().apply_pass(outer, {}) == 1
    assert not any(name.startswith("acc") for name in inner.arrays)
    a, b = operands(5, 4, 3, np.float64)
    c = np.zeros((5, 4))
    outer(A=a, B=b, C=c, M=5, N=4, K=3)
    assert np.allclose(c, a @ b.T)


# Reproducer (never remove): the accumulator a later condition reads was removed, leaving the condition naming
# nothing (InvalidSDFGError in canonicalize).
def test_an_accumulator_a_later_condition_reads_stays_staged():
    n = dace.symbol("n")

    @dace.program
    def condition_after(A: dace.float64[n, n], B: dace.float64[n], C: dace.float64[n], D: dace.float64[n]):
        for i in range(n):
            acc = 0.0
            for j in range(n):
                acc += A[i, j] * B[j]
            C[i] = acc
            if acc > 0:
                D[i] = 1.0

    A, B = np.arange(36.0).reshape(6, 6) - 10, np.arange(6.0) - 2
    for simplify in (False, True):
        C, D = np.zeros(6), np.zeros(6)
        sdfg = condition_after.to_sdfg(simplify=simplify)
        canonicalize(sdfg)
        sdfg(A=A, B=B, C=C, D=D, n=6)
        np.testing.assert_allclose(C, A @ B)
        np.testing.assert_array_equal(D, A @ B > 0)


if __name__ == "__main__":
    test_a_product_staged_in_a_scalar_lifts_like_the_direct_spelling()
    test_a_staged_conjugate_overlap_lifts_to_one_einsum()
    test_a_staged_overlap_at_an_offset_lifts_to_one_einsum()
    test_the_staged_scalar_becomes_the_output_element()
    test_an_output_the_loop_reads_keeps_its_staged_sum()
    test_a_staged_sum_read_after_the_copy_stays_staged()
    test_a_plain_row_sum_keeps_its_register_scalar()
    test_a_maximum_of_products_keeps_its_register_scalar()
    test_a_staged_product_inside_a_nested_sdfg_forwards()
    test_an_accumulator_a_later_condition_reads_stays_staged()
