# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Canonicalization lifts a perfect loop/map nest around one contraction to one ``Einsum`` (``LoopToEinsum``)."""

import numpy as np
import pytest

import dace
from dace.codegen import common
from dace.libraries.blas import nodes as blas
from dace.libraries.linalg.nodes.tensordot import TensorDot
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.canonicalize.idiom_recognition.loop_to_einsum import LoopToEinsum
from dace.transformation.passes.canonicalize.pipeline import canonicalize

NB, N, K, M = (dace.symbol(s, dace.int64) for s in ("NB", "N", "K", "M"))
SIZES = dict(NB=5, N=6, K=7, M=8)
CONTRACTIONS = (blas.Einsum, blas.MatMul, blas.Gemm, blas.BatchedMatMul, blas.Gemv, blas.Dot, TensorDot)


def contraction_nodes(sdfg: dace.SDFG) -> list:
    return [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, CONTRACTIONS)]


def assert_one_lifted_einsum(sdfg: dace.SDFG, einsum_str: str, beta: float) -> None:
    found = contraction_nodes(sdfg)
    assert [type(n) for n in found] == [blas.Einsum], found
    assert found[0].einsum_str == einsum_str
    assert float(found[0].beta) == beta
    assert not any(isinstance(r, LoopRegion) for r in sdfg.all_control_flow_regions(recursive=True))
    assert not any(isinstance(n, dace.nodes.MapEntry) for n, _ in sdfg.all_nodes_recursive())


def assert_not_lifted(sdfg: dace.SDFG) -> None:
    assert not any(isinstance(n, blas.Einsum) for n in contraction_nodes(sdfg))


def canonical(program) -> dace.SDFG:
    return canonicalize(program.to_sdfg(simplify=False))


def random(*shape: int) -> np.ndarray:
    return np.random.default_rng(len(shape) * 31 + sum(shape)).random(shape)


def test_map_of_gemms_with_a_shared_operand_becomes_one_contraction():
    @dace.program
    def n2c_map_gemm(A: dace.float64[NB, N, K], B: dace.float64[K, M], C: dace.float64[NB, N, M]):
        for b in dace.map[0:NB]:
            C[b] = A[b] @ B

    sdfg = canonical(n2c_map_gemm)
    assert_one_lifted_einsum(sdfg, "aik,kj->aij", 0.0)
    A, B, C = random(5, 6, 7), random(7, 8), np.zeros((5, 6, 8))
    sdfg(A=A, B=B, C=C, **SIZES)
    assert np.allclose(C, A @ B)


def test_two_level_map_nest_of_gemms_becomes_one_contraction():
    @dace.program
    def n2c_map2_gemm(A: dace.float64[NB, M, N, K], B: dace.float64[K, M], C: dace.float64[NB, M, N, M]):
        for b, c in dace.map[0:NB, 0:M]:
            C[b, c] = A[b, c] @ B

    sdfg = canonical(n2c_map2_gemm)
    assert_one_lifted_einsum(sdfg, "abik,kj->abij", 0.0)
    A, B, C = random(5, 8, 6, 7), random(7, 8), np.zeros((5, 8, 6, 8))
    sdfg(A=A, B=B, C=C, **SIZES)
    assert np.allclose(C, A @ B)


def test_sequential_accumulating_loop_contracts_its_variable():
    @dace.program
    def n2c_loop_acc(A: dace.float64[NB, N, K], B: dace.float64[NB, K, M], C: dace.float64[N, M]):
        for k in range(NB):
            C[:] += A[k] @ B[k]

    sdfg = canonical(n2c_loop_acc)
    assert_one_lifted_einsum(sdfg, "aik,akj->ij", 1.0)
    A, B, C = random(5, 6, 7), random(5, 7, 8), random(6, 8)
    expected = C + np.einsum("bik,bkj->ij", A, B)
    sdfg(A=A, B=B, C=C, **SIZES)
    assert np.allclose(C, expected)


def test_loop_of_gemms_after_a_zero_init_takes_beta_zero():
    @dace.program
    def n2c_loop_init(A: dace.float64[NB, N, K], B: dace.float64[NB, K, M], C: dace.float64[N, M]):
        C[:] = 0
        for k in range(NB):
            C += A[k] @ B[k]

    sdfg = canonical(n2c_loop_init)
    assert_one_lifted_einsum(sdfg, "aik,akj->ij", 0.0)
    A, B, C = random(5, 6, 7), random(5, 7, 8), np.full((6, 8), np.nan)
    sdfg(A=A, B=B, C=C, **SIZES)
    assert np.allclose(C, np.einsum("bik,bkj->ij", A, B))


def test_loop_over_map_of_einsums_becomes_one_contraction():
    @dace.program
    def n2c_loop_map_einsum(A: dace.float64[K, NB, N, K], B: dace.float64[K, K, M], C: dace.float64[NB, N, M]):
        for k in range(K):
            for b in dace.map[0:NB]:
                C[b] += np.einsum("ij,jk->ik", A[k, b], B[k])

    sdfg = canonical(n2c_loop_map_einsum)
    assert_one_lifted_einsum(sdfg, "abik,akj->bij", 1.0)
    A, B, C = random(7, 5, 6, 7), random(7, 7, 8), random(5, 6, 8)
    expected = C + np.einsum("kbij,kjl->bil", A, B)
    sdfg(A=A, B=B, C=C, **SIZES)
    assert np.allclose(C, expected)


def test_loop_of_dots_onto_a_scalar_becomes_one_contraction():
    @dace.program
    def n2c_loop_dot_scalar(A: dace.float64[N, K], out: dace.float64[1]):
        s = 0.0
        for i in range(N):
            s = s + A[i, :] @ A[i, :]
        out[0] = s

    sdfg = canonical(n2c_loop_dot_scalar)
    assert_one_lifted_einsum(sdfg, "ak,ak->", 1.0)
    A, out = random(6, 7), np.full(1, np.nan)
    sdfg(A=A, out=out, **SIZES)
    assert np.allclose(out[0], np.sum(A * A))


def test_a_loop_lift_reads_an_operand_used_twice_without_an_isolated_node():
    """``A[i, :] @ A[i, :]`` names ``A`` twice: the lift leaves no unconnected access node (jfnk_bratu failed
    validation with "Isolated node")."""

    @dace.program
    def n2c_operand_twice(A: dace.float64[N, K], out: dace.float64[1]):
        for i in range(N):
            for k in range(K):
                out[0] += A[i, k] * A[i, k]

    sdfg = n2c_operand_twice.to_sdfg(simplify=True)
    assert LoopToEinsum().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert all(state.degree(n) > 0 for state in sdfg.states() for n in state.nodes())
    A, out = random(6, 7), np.zeros(1)
    sdfg(A=A, out=out, **SIZES)
    assert np.allclose(out[0], np.sum(A * A))


def test_loop_of_dots_onto_an_array_element_becomes_one_contraction():
    @dace.program
    def n2c_loop_dot_element(A: dace.float64[N, M, K], B: dace.float64[N, M, K], out: dace.float64[N]):
        for i in range(N):
            for j in range(M):
                out[i] = out[i] + A[i, j, :] @ B[i, j, :]

    sdfg = canonical(n2c_loop_dot_element)
    assert_one_lifted_einsum(sdfg, "bak,bak->b", 1.0)
    A, B, out = random(6, 8, 7), random(6, 8, 7), random(6)
    expected = out + np.einsum("ijk,ijk->i", A, B)
    sdfg(A=A, B=B, out=out, **SIZES)
    assert np.allclose(out, expected)


def test_map_of_dots_with_a_wcr_sum_output_becomes_one_contraction():
    @dace.program
    def n2c_map_dot_wcr(A: dace.float64[N, K], B: dace.float64[N, K], out: dace.float64[1]):
        for i in dace.map[0:N]:
            out[0] += A[i, :] @ B[i, :]

    sdfg = canonical(n2c_map_dot_wcr)
    assert_one_lifted_einsum(sdfg, "ak,ak->", 1.0)
    A, B, out = random(6, 7), random(6, 7), random(1)
    expected = out[0] + np.sum(A * B)
    sdfg(A=A, B=B, out=out, **SIZES)
    assert np.allclose(out[0], expected)


def test_strided_index_is_not_lifted():
    @dace.program
    def n2c_strided(A: dace.float64[2 * NB, N, K], B: dace.float64[K, M], C: dace.float64[NB, N, M]):
        for b in dace.map[0:NB]:
            C[b] = A[2 * b] @ B

    sdfg = canonical(n2c_strided)
    assert_not_lifted(sdfg)
    A, B, C = random(10, 6, 7), random(7, 8), np.zeros((5, 6, 8))
    sdfg(A=A, B=B, C=C, **SIZES)
    assert np.allclose(C, A[::2] @ B)


def test_second_tasklet_in_the_body_is_not_lifted():
    @dace.program
    def n2c_second_tasklet(
        A: dace.float64[NB, N, K], B: dace.float64[K, M], C: dace.float64[NB, N, M], D: dace.float64[NB]
    ):
        for b in dace.map[0:NB]:
            C[b] = A[b] @ B
            D[b] = A[b, 0, 0] * 2.0

    sdfg = canonical(n2c_second_tasklet)
    assert_not_lifted(sdfg)
    A, B, C, D = random(5, 6, 7), random(7, 8), np.zeros((5, 6, 8)), np.zeros(5)
    sdfg(A=A, B=B, C=C, D=D, **SIZES)
    assert np.allclose(C, A @ B) and np.allclose(D, 2 * A[:, 0, 0])


def test_triangular_nest_lifts_only_its_rectangular_inner_loop():
    @dace.program
    def n2c_triangular(A: dace.float64[NB, NB, N, K], B: dace.float64[K, M], C: dace.float64[NB, NB, N, M]):
        for i in range(NB):
            for j in range(i + 1):
                C[i, j] = A[i, j] @ B

    sdfg = canonical(n2c_triangular)
    found = contraction_nodes(sdfg)
    assert [type(n) for n in found] == [blas.Einsum] and found[0].einsum_str == "aik,kj->aij"
    assert any(isinstance(r, LoopRegion) for r in sdfg.all_control_flow_regions(recursive=True)) or any(
        isinstance(n, dace.nodes.MapEntry) for n, _ in sdfg.all_nodes_recursive()
    )
    A, B, C = random(5, 5, 6, 7), random(7, 8), np.zeros((5, 5, 6, 8))
    expected = np.tril(np.ones((5, 5)))[:, :, None, None] * (A @ B)
    sdfg(A=A, B=B, C=C, **SIZES)
    assert np.allclose(C, expected)


def test_overlapping_outputs_are_not_lifted():
    @dace.program
    def n2c_overlap(A: dace.float64[NB, N, K], B: dace.float64[K, M], C: dace.float64[NB, N, M]):
        for b in range(NB):
            C[b // 2] = A[b] @ B

    sdfg = canonical(n2c_overlap)
    assert_not_lifted(sdfg)
    A, B, C = random(5, 6, 7), random(7, 8), np.zeros((5, 6, 8))
    expected = C.copy()
    for b in range(5):
        expected[b // 2] = A[b] @ B
    sdfg(A=A, B=B, C=C, **SIZES)
    assert np.allclose(C, expected)


def test_operand_written_in_the_nest_is_not_lifted():
    @dace.program
    def n2c_operand_written(A: dace.float64[NB, N, N], B: dace.float64[N, N]):
        for b in range(NB - 1):
            A[b + 1] = A[b] @ B

    sdfg = canonical(n2c_operand_written)
    assert_not_lifted(sdfg)
    A, B = random(5, 6, 6), random(6, 6)
    expected = A.copy()
    for b in range(4):
        expected[b + 1] = expected[b] @ B
    sdfg(A=A, B=B, **SIZES)
    assert np.allclose(A, expected)


def test_non_accumulating_loop_whose_variable_is_not_in_the_output_is_not_lifted():
    @dace.program
    def n2c_last_writer(A: dace.float64[NB, N, K], B: dace.float64[K, M], C: dace.float64[N, M]):
        for b in range(NB):
            C[:] = A[b] @ B

    sdfg = canonical(n2c_last_writer)
    assert_not_lifted(sdfg)
    A, B, C = random(5, 6, 7), random(7, 8), np.zeros((6, 8))
    sdfg(A=A, B=B, C=C, **SIZES)
    assert np.allclose(C, A[4] @ B)


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_map_lift_stays_ordered_after_the_store_of_the_prior_value():
    """``X[:] = b`` then ``X[i] += A[i, k] * x[k]`` in one state: the einsum (beta=1) reads ``X`` in place, so it has
    to stay ordered after the copy of ``b``."""

    @dace.program
    def n2c_map_dot_after_copy(A: dace.float64[N, K], x: dace.float64[K], b: dace.float64[N], X: dace.float64[N]):
        X[:] = b
        for i, k in dace.map[0:N, 0:K]:
            X[i] += A[i, k] * x[k]

    sdfg = n2c_map_dot_after_copy.to_sdfg(simplify=False)
    assert LoopToEinsum().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    (einsum,) = [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, blas.Einsum)]
    assert float(einsum.beta) == 1.0
    A, x, b, X = random(6, 7), random(7), random(6), np.full(6, np.nan)
    sdfg(A=A, x=x, b=b, X=X, N=6, K=7)
    assert np.allclose(X, b + A @ x)


@pytest.mark.gpu
def test_gpu_map_of_gemms_becomes_a_vendor_tensor_contraction():
    vendor = "hipTENSOR" if common.get_gpu_backend() == "hip" else "cuTENSOR"

    @dace.program
    def n2c_gpu_map_gemm(A: dace.float32[NB, N, K], B: dace.float32[K, M], C: dace.float32[NB, N, M]):
        for b in dace.map[0:NB]:
            C[b] = A[b] @ B

    sdfg = canonicalize(n2c_gpu_map_gemm.to_sdfg(simplify=False), target="gpu")
    assert_one_lifted_einsum(sdfg, "aik,kj->aij", 0.0)
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    assert [n.implementation for n in contraction_nodes(sdfg) if isinstance(n, TensorDot)] == [vendor]
    import cupy  # Only present on GPU runners.

    A, B = random(5, 6, 7).astype(np.float32), random(7, 8).astype(np.float32)
    C = cupy.zeros((5, 6, 8), dtype=cupy.float32)
    sdfg(A=cupy.asarray(A), B=cupy.asarray(B), C=C, **SIZES)
    assert np.allclose(cupy.asnumpy(C), A @ B, rtol=1e-5)


if __name__ == "__main__":
    test_map_of_gemms_with_a_shared_operand_becomes_one_contraction()
    test_two_level_map_nest_of_gemms_becomes_one_contraction()
    test_sequential_accumulating_loop_contracts_its_variable()
    test_loop_of_gemms_after_a_zero_init_takes_beta_zero()
    test_loop_over_map_of_einsums_becomes_one_contraction()
    test_loop_of_dots_onto_a_scalar_becomes_one_contraction()
    test_a_loop_lift_reads_an_operand_used_twice_without_an_isolated_node()
    test_loop_of_dots_onto_an_array_element_becomes_one_contraction()
    test_map_of_dots_with_a_wcr_sum_output_becomes_one_contraction()
    test_strided_index_is_not_lifted()
    test_second_tasklet_in_the_body_is_not_lifted()
    test_triangular_nest_lifts_only_its_rectangular_inner_loop()
    test_overlapping_outputs_are_not_lifted()
    test_operand_written_in_the_nest_is_not_lifted()
    test_non_accumulating_loop_whose_variable_is_not_in_the_output_is_not_lifted()
    test_map_lift_stays_ordered_after_the_store_of_the_prior_value()
    test_gpu_map_of_gemms_becomes_a_vendor_tensor_contraction()
