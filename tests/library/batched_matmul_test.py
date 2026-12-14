# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import re
import warnings

import numpy as np
import pytest

import dace
from dace.libraries import blas
from dace.libraries.blas.nodes.batched_matmul import BatchedMatMul
from dace.library import change_default


@pytest.mark.parametrize(
    "implementation, dtype",
    [
        pytest.param("pure", dace.float32),
        pytest.param("pure", dace.float64),
        pytest.param("rowwise", dace.float64),
        pytest.param("MKL", dace.float32, marks=pytest.mark.mkl),
        pytest.param("MKL", dace.float64, marks=pytest.mark.mkl),
        pytest.param("cuBLAS", dace.float32, marks=pytest.mark.gpu),
        pytest.param("cuBLAS", dace.float64, marks=pytest.mark.gpu),
        pytest.param("OpenBLAS", dace.float32, marks=pytest.mark.lapack),
        pytest.param("OpenBLAS", dace.float64, marks=pytest.mark.lapack),
    ],
)
def test_batchmm(implementation: str, dtype):
    """Test standard 3D batched matmul: [b, m, k] @ [b, k, n]"""
    b, m, n, k = tuple(dace.symbol(k) for k in "bmnk")

    @dace.program
    def bmm(A: dtype[b, m, k], B: dtype[b, k, n], C: dtype[b, m, n]):
        C[:] = A @ B

    with change_default(blas, implementation):
        sdfg = bmm.to_sdfg()
        sdfg.simplify()
        sdfg.expand_library_nodes()

        b, m, n, k = 3, 32, 31, 30

        x = np.random.rand(b, m, k).astype(dtype.as_numpy_dtype())
        y = np.random.rand(b, k, n).astype(dtype.as_numpy_dtype())
        z = np.zeros([b, m, n]).astype(dtype.as_numpy_dtype())

        csdfg = sdfg.compile()
        csdfg(A=x, B=y, C=z, b=b, m=m, n=n, k=k)

        ref = x @ y

        assert np.allclose(ref, z)


@pytest.mark.parametrize(
    "implementation, dtype",
    [
        pytest.param("pure", dace.float32),
        pytest.param("pure", dace.float64),
        pytest.param("rowwise", dace.float64),
        pytest.param("MKL", dace.float32, marks=pytest.mark.mkl),
        pytest.param("MKL", dace.float64, marks=pytest.mark.mkl),
        pytest.param("cuBLAS", dace.float32, marks=pytest.mark.gpu),
        pytest.param("cuBLAS", dace.float64, marks=pytest.mark.gpu),
        pytest.param("OpenBLAS", dace.float32, marks=pytest.mark.lapack),
        pytest.param("OpenBLAS", dace.float64, marks=pytest.mark.lapack),
    ],
)
def test_batchmm_broadcast_rhs(implementation: str, dtype):
    """Test 3D batched matmul with broadcast on RHS: [b, m, k] @ [k, n]"""
    b, m, n, k = tuple(dace.symbol(k) for k in "bmnk")

    @dace.program
    def bmm_broadcast(A: dtype[b, m, k], B: dtype[k, n], C: dtype[b, m, n]):
        C[:] = A @ B

    with change_default(blas, implementation):
        sdfg = bmm_broadcast.to_sdfg()
        sdfg.simplify()
        sdfg.expand_library_nodes()

        b, m, n, k = 3, 16, 32, 64

        x = np.random.rand(b, m, k).astype(dtype.as_numpy_dtype())
        y = np.random.rand(k, n).astype(dtype.as_numpy_dtype())
        z = np.zeros([b, m, n]).astype(dtype.as_numpy_dtype())

        csdfg = sdfg.compile()
        csdfg(A=x, B=y, C=z, b=b, m=m, n=n, k=k)

        ref = x @ y

        assert np.allclose(ref, z)


@pytest.mark.parametrize(
    "implementation, dtype",
    [
        pytest.param("pure", dace.float32),
        pytest.param("pure", dace.float64),
        pytest.param("rowwise", dace.float64),
        pytest.param("MKL", dace.float32, marks=pytest.mark.mkl),
        pytest.param("MKL", dace.float64, marks=pytest.mark.mkl),
        pytest.param("cuBLAS", dace.float32, marks=pytest.mark.gpu),
        pytest.param("cuBLAS", dace.float64, marks=pytest.mark.gpu),
        pytest.param("OpenBLAS", dace.float32, marks=pytest.mark.lapack),
        pytest.param("OpenBLAS", dace.float64, marks=pytest.mark.lapack),
    ],
)
def test_batchmm_broadcast_lhs(implementation: str, dtype):
    """Test 3D batched matmul with broadcast on LHS: [m, k] @ [b, k, n]"""
    b, m, n, k = tuple(dace.symbol(k) for k in "bmnk")

    @dace.program
    def bmm_broadcast(A: dtype[m, k], B: dtype[b, k, n], C: dtype[b, m, n]):
        C[:] = A @ B

    with change_default(blas, implementation):
        sdfg = bmm_broadcast.to_sdfg()
        sdfg.simplify()
        sdfg.expand_library_nodes()

        b, m, n, k = 3, 16, 32, 64

        x = np.random.rand(m, k).astype(dtype.as_numpy_dtype())
        y = np.random.rand(b, k, n).astype(dtype.as_numpy_dtype())
        z = np.zeros([b, m, n]).astype(dtype.as_numpy_dtype())

        csdfg = sdfg.compile()
        csdfg(A=x, B=y, C=z, b=b, m=m, n=n, k=k)

        ref = x @ y

        assert np.allclose(ref, z)


@pytest.mark.parametrize(
    "implementation, dtype",
    [
        pytest.param("pure", dace.float32),
        pytest.param("pure", dace.float64),
        pytest.param("rowwise", dace.float64),
        pytest.param("MKL", dace.float32, marks=pytest.mark.mkl),
        pytest.param("MKL", dace.float64, marks=pytest.mark.mkl),
        pytest.param("cuBLAS", dace.float32, marks=pytest.mark.gpu),
        pytest.param("cuBLAS", dace.float64, marks=pytest.mark.gpu),
        pytest.param("OpenBLAS", dace.float32, marks=pytest.mark.lapack),
        pytest.param("OpenBLAS", dace.float64, marks=pytest.mark.lapack),
    ],
)
def test_batchmm_4d(implementation: str, dtype):
    """Test 4D batched matmul: [b1, b2, m, k] @ [b1, b2, k, n]"""
    b1, b2, m, n, k = 4, 2, 64, 128, 64

    @dace.program
    def bmm_4d(A: dtype[b1, b2, m, k], B: dtype[b1, b2, k, n], C: dtype[b1, b2, m, n]):
        C[:] = A @ B

    with change_default(blas, implementation):
        sdfg = bmm_4d.to_sdfg()
        sdfg.simplify()
        sdfg.expand_library_nodes()

        x = np.random.rand(b1, b2, m, k).astype(dtype.as_numpy_dtype())
        y = np.random.rand(b1, b2, k, n).astype(dtype.as_numpy_dtype())
        z = np.zeros([b1, b2, m, n]).astype(dtype.as_numpy_dtype())

        csdfg = sdfg.compile()
        csdfg(A=x, B=y, C=z)

        ref = x @ y

        assert np.allclose(ref, z)


@pytest.mark.parametrize(
    "implementation, dtype",
    [
        pytest.param("pure", dace.float32),
        pytest.param("pure", dace.float64),
        pytest.param("rowwise", dace.float64),
        pytest.param("MKL", dace.float32, marks=pytest.mark.mkl),
        pytest.param("MKL", dace.float64, marks=pytest.mark.mkl),
        pytest.param("cuBLAS", dace.float32, marks=pytest.mark.gpu),
        pytest.param("cuBLAS", dace.float64, marks=pytest.mark.gpu),
        pytest.param("OpenBLAS", dace.float32, marks=pytest.mark.lapack),
        pytest.param("OpenBLAS", dace.float64, marks=pytest.mark.lapack),
    ],
)
def test_batchmm_4d_broadcast_rhs(implementation: str, dtype):
    """Test 4D batched matmul with broadcast on RHS: [b1, b2, m, k] @ [k, n]"""
    b1, b2, m, n, k = 4, 2, 64, 128, 64

    @dace.program
    def bmm_4d_broadcast(A: dtype[b1, b2, m, k], B: dtype[k, n], C: dtype[b1, b2, m, n]):
        C[:] = A @ B

    with change_default(blas, implementation):
        sdfg = bmm_4d_broadcast.to_sdfg()
        sdfg.simplify()
        sdfg.expand_library_nodes()

        x = np.random.rand(b1, b2, m, k).astype(dtype.as_numpy_dtype())
        y = np.random.rand(k, n).astype(dtype.as_numpy_dtype())
        z = np.zeros([b1, b2, m, n]).astype(dtype.as_numpy_dtype())

        csdfg = sdfg.compile()
        csdfg(A=x, B=y, C=z)

        ref = x @ y

        assert np.allclose(ref, z)


@pytest.mark.parametrize(
    "implementation, dtype",
    [
        pytest.param("pure", dace.float32),
        pytest.param("pure", dace.float64),
        pytest.param("rowwise", dace.float64),
        pytest.param("MKL", dace.float32, marks=pytest.mark.mkl),
        pytest.param("MKL", dace.float64, marks=pytest.mark.mkl),
        pytest.param("cuBLAS", dace.float32, marks=pytest.mark.gpu),
        pytest.param("cuBLAS", dace.float64, marks=pytest.mark.gpu),
        pytest.param("OpenBLAS", dace.float32, marks=pytest.mark.lapack),
        pytest.param("OpenBLAS", dace.float64, marks=pytest.mark.lapack),
    ],
)
def test_batchmm_4d_broadcast_lhs(implementation: str, dtype):
    """Test 4D batched matmul with broadcast on LHS: [m, k] @ [b1, b2, k, n]"""
    b1, b2, m, n, k = 4, 2, 64, 128, 64

    @dace.program
    def bmm_4d_broadcast(A: dtype[m, k], B: dtype[b1, b2, k, n], C: dtype[b1, b2, m, n]):
        C[:] = A @ B

    with change_default(blas, implementation):
        sdfg = bmm_4d_broadcast.to_sdfg()
        sdfg.simplify()
        sdfg.expand_library_nodes()

        x = np.random.rand(m, k).astype(dtype.as_numpy_dtype())
        y = np.random.rand(b1, b2, k, n).astype(dtype.as_numpy_dtype())
        z = np.zeros([b1, b2, m, n]).astype(dtype.as_numpy_dtype())

        csdfg = sdfg.compile()
        csdfg(A=x, B=y, C=z)

        ref = x @ y

        assert np.allclose(ref, z)


@pytest.mark.mkl
@pytest.mark.parametrize("dtype, rtol", [(dace.complex64, 1e-5), (dace.complex128, 1e-12)])
def test_batchmm_complex_mkl(dtype, rtol: float):
    """MKL's ``?gemm_batch`` takes MKL_Complex8/16 coefficients and operands by value, not dace::complex."""
    b, m, n, k = tuple(dace.symbol(k) for k in "bmnk")

    @dace.program
    def bmm_complex(A: dtype[b, m, k], B: dtype[b, k, n], C: dtype[b, m, n]):
        C[:] = A @ B

    sdfg = bmm_complex.to_sdfg()
    sdfg.name = f"bmm_complex_mkl_{dtype.to_string()}"
    with change_default(blas, "MKL"):
        sdfg.expand_library_nodes()

    rng = np.random.default_rng(0)
    npdtype = dtype.as_numpy_dtype()
    x = (rng.standard_normal((3, 32, 30)) + 1j * rng.standard_normal((3, 32, 30))).astype(npdtype)
    y = (rng.standard_normal((3, 30, 31)) + 1j * rng.standard_normal((3, 30, 31))).astype(npdtype)
    z = np.zeros((3, 32, 31), dtype=npdtype)
    sdfg(A=x, B=y, C=z, b=3, m=32, n=31, k=30)

    ref = x @ y
    np.testing.assert_allclose(z, ref, rtol=rtol, atol=rtol * np.abs(ref).max())


def create_bmm_sdfg(dtype, A_shape, B_shape, C_shape, alpha, beta, implementation, sdfg_name):
    sdfg = dace.SDFG(sdfg_name)
    state = sdfg.add_state()
    for sym in dace.symbolic.symlist([*A_shape, *B_shape, *C_shape, alpha, beta]).values():
        if sym.name not in sdfg.symbols and sym.name not in sdfg.arrays:
            sdfg.add_symbol(sym)
    A, A_arr = sdfg.add_array("A", A_shape, dtype)
    B, B_arr = sdfg.add_array("B", B_shape, dtype)
    C, C_arr = sdfg.add_array("C", C_shape, dtype)

    rA = state.add_read("A")
    rB = state.add_read("B")
    wC = state.add_write("C")

    libnode = BatchedMatMul("_BatchedMatMul_")
    libnode.alpha = alpha
    libnode.beta = beta
    libnode.implementation = implementation
    state.add_node(libnode)

    state.add_edge(rA, None, libnode, "_a", dace.Memlet.from_array(A, A_arr))
    state.add_edge(rB, None, libnode, "_b", dace.Memlet.from_array(B, B_arr))
    state.add_edge(libnode, "_c", wC, None, dace.Memlet.from_array(C, C_arr))

    return sdfg


@pytest.mark.parametrize(
    "implementation, dtype",
    [
        pytest.param("pure", dace.float32),
        pytest.param("pure", dace.float64),
        pytest.param("rowwise", dace.float64),
        pytest.param("MKL", dace.float32, marks=pytest.mark.mkl),
        pytest.param("MKL", dace.float64, marks=pytest.mark.mkl),
        pytest.param("OpenBLAS", dace.float32, marks=pytest.mark.lapack),
        pytest.param("OpenBLAS", dace.float64, marks=pytest.mark.lapack),
    ],
)
def test_batchmm_alpha(implementation: str, dtype):
    """alpha != 1 must scale A @ B: every CPU expansion used to hard-code alpha=1 and drop node.alpha."""
    b, m, n, k = 3, 32, 31, 30
    alpha = 2.5

    sdfg = create_bmm_sdfg(
        dtype,
        [b, m, k],
        [b, k, n],
        [b, m, n],
        alpha,
        0.0,
        implementation,
        f"bmm_alpha_{implementation}_{dtype.to_string()}",
    )

    rng = np.random.default_rng(0)
    x = rng.random((b, m, k)).astype(dtype.as_numpy_dtype())
    y = rng.random((b, k, n)).astype(dtype.as_numpy_dtype())
    z = np.zeros((b, m, n), dtype=dtype.as_numpy_dtype())

    sdfg(A=x, B=y, C=z)

    ref = alpha * (x @ y)
    np.testing.assert_allclose(z, ref, rtol=1e-5)


@pytest.mark.parametrize(
    "implementation, dtype, rtol",
    [
        pytest.param("pure", dace.complex64, 1e-5),
        pytest.param("pure", dace.complex128, 1e-12),
        pytest.param("MKL", dace.complex64, 1e-5, marks=pytest.mark.mkl),
        pytest.param("MKL", dace.complex128, 1e-12, marks=pytest.mark.mkl),
        pytest.param("OpenBLAS", dace.complex64, 1e-5, marks=pytest.mark.lapack),
        pytest.param("OpenBLAS", dace.complex128, 1e-12, marks=pytest.mark.lapack),
    ],
)
def test_batchmm_alpha_complex(implementation: str, dtype, rtol: float):
    """A complex alpha != 1 must scale A @ B; MKL additionally routes it through MKL_Complex8/16."""
    b, m, n, k = 3, 32, 30, 31
    alpha = complex(1.5, -0.5)

    sdfg = create_bmm_sdfg(
        dtype,
        [b, m, k],
        [b, k, n],
        [b, m, n],
        alpha,
        0.0,
        implementation,
        f"bmm_alpha_complex_{implementation}_{dtype.to_string()}",
    )

    rng = np.random.default_rng(0)
    npdtype = dtype.as_numpy_dtype()
    x = (rng.standard_normal((b, m, k)) + 1j * rng.standard_normal((b, m, k))).astype(npdtype)
    y = (rng.standard_normal((b, k, n)) + 1j * rng.standard_normal((b, k, n))).astype(npdtype)
    z = np.zeros((b, m, n), dtype=npdtype)

    sdfg(A=x, B=y, C=z)

    ref = alpha * (x @ y)
    np.testing.assert_allclose(z, ref, rtol=rtol, atol=rtol * np.abs(ref).max())


@pytest.mark.parametrize(
    "implementation, dtype",
    [
        pytest.param("pure", dace.float64),
        pytest.param("rowwise", dace.float64),
        pytest.param("MKL", dace.float64, marks=pytest.mark.mkl),
        pytest.param("OpenBLAS", dace.float64, marks=pytest.mark.lapack),
        pytest.param("hipBLAS", dace.float64, marks=pytest.mark.gpu),
    ],
)
@pytest.mark.parametrize("beta", [0.0, 1.0, 0.5])
def test_batchmm_beta(implementation: str, dtype, beta: float):
    """beta scales the PRIOR value of C in place: BatchedMatMul carries no _cin connector (see
    BatchedMatMul.__init__), so every expansion reads and writes C through its sole "_c" connector,
    mirroring Gemm(cin=False). Result must equal alpha * A @ B + beta * C0 for beta in {0, 1, 0.5}."""
    b, m, n, k = 2, 4, 5, 3
    alpha = 1.5

    beta_tag = str(beta).replace(".", "p")
    sdfg = create_bmm_sdfg(
        dtype,
        [b, m, k],
        [b, k, n],
        [b, m, n],
        alpha,
        beta,
        implementation,
        f"bmm_beta_{implementation}_{dtype.to_string()}_{beta_tag}",
    )

    rng = np.random.default_rng(0)
    x = rng.random((b, m, k)).astype(dtype.as_numpy_dtype())
    y = rng.random((b, k, n)).astype(dtype.as_numpy_dtype())
    c0 = rng.random((b, m, n)).astype(dtype.as_numpy_dtype())
    z = c0.copy()

    sdfg(A=x, B=y, C=z)

    ref = alpha * (x @ y) + beta * c0
    np.testing.assert_allclose(z, ref, rtol=1e-5)


def test_batchmm_symbolic_alpha_pure():
    """A symbolic alpha (a runtime coefficient, as LiftContractions's __einsum_alpha) must reach the pure
    expansion as an expression instead of failing in float()."""
    b, m, n, k = 2, 4, 5, 3
    alpha = dace.symbol("alpha", dace.float64)
    sdfg = create_bmm_sdfg(dace.float64, [b, m, k], [b, k, n], [b, m, n], alpha, 0.0, "pure", "bmm_symbolic_alpha")
    sdfg.add_symbol("alpha", dace.float64)
    rng = np.random.default_rng(0)
    x, y = rng.random((b, m, k)), rng.random((b, k, n))
    z = np.zeros((b, m, n))
    sdfg(A=x, B=y, C=z, alpha=2.5)
    np.testing.assert_allclose(z, 2.5 * (x @ y), rtol=1e-12)


#: The OpenBLAS lowering's batch loop under an OpenMP team.
SHARED_BATCH = re.compile(r"#pragma omp parallel for\s+for \(int __ib = 0;")


def test_batchmm_unit_column_rhs_keeps_its_k_dimension():
    """``B[b, k, 1]`` is a batch of k-by-1 matrices, not a (b, k) matrix: no k-mode warning, NumPy's product."""
    b, m, k = (dace.symbol(s, dace.int64, positive=True) for s in "bmk")
    symbolic = create_bmm_sdfg(dace.float64, [b, m, k], [b, k, 1], [b, m, 1], 1, 0, "pure", "bmm_unit_column_sym")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        symbolic.validate()

    sdfg = create_bmm_sdfg(dace.float64, [2, 4, 3], [2, 3, 1], [2, 4, 1], 1, 0, "pure", "bmm_unit_column")
    rng = np.random.default_rng(0)
    A, B = rng.random((2, 4, 3)), rng.random((2, 3, 1))
    C = np.zeros((2, 4, 1))
    sdfg(A=A, B=B, C=C)
    np.testing.assert_allclose(C, A @ B)


def lowered_code(program) -> str:
    with change_default(blas, "OpenBLAS"):
        sdfg = program.to_sdfg()
        return sdfg.generate_code()[0].clean_code


@pytest.mark.lapack
def test_a_top_level_batched_matmul_shares_out_its_batch():
    """A top-level node over a batch that is not SMALL runs one single-core GEMM per element in an OpenMP team."""
    b, m, n, k = (dace.symbol(s) for s in "bmnk")

    @dace.program
    def top_bmm(A: dace.float64[b, m, k], B: dace.float64[b, k, n], C: dace.float64[b, m, n]):
        C[:] = A @ B

    assert SHARED_BATCH.search(lowered_code(top_bmm))
    rng = np.random.default_rng(3)
    A, B = rng.random((64, 3, 40)), rng.random((64, 40, 2))
    C = np.zeros((64, 3, 2))
    with change_default(blas, "OpenBLAS"):
        top_bmm(A=A, B=B, C=C)
    np.testing.assert_allclose(C, A @ B)


@pytest.mark.lapack
def test_an_einsum_batched_matmul_at_top_level_shares_out_its_batch():
    """The Einsum's expansion nests the BatchedMatMul two SDFGs down; it still runs at the Einsum's schedule
    (examinimd: ``np.sum(w[:, :, None] * d, axis=1)`` ran 10976 single GEMMs in a row)."""
    N = dace.symbol("N")

    @dace.program
    def rowsum(w: dace.float64[N, N], d: dace.float64[N, N, 3], out: dace.float64[N, 3]):
        out[:] = np.einsum("ij,ijk->ik", w, d)

    assert SHARED_BATCH.search(lowered_code(rowsum))
    rng = np.random.default_rng(5)
    w, d = rng.random((96, 96)), rng.random((96, 96, 3))
    out = np.zeros((96, 3))
    with change_default(blas, "OpenBLAS"):
        rowsum(w=w, d=d, out=out)
    np.testing.assert_allclose(out, np.einsum("ij,ijk->ik", w, d))


@pytest.mark.lapack
def test_a_small_batch_keeps_the_sequential_loop():
    """A literal batch below ``SMALL_CONSTANT_EXTENT`` leaves the threaded BLAS call as the parallel axis."""
    m, n, k = (dace.symbol(s) for s in "mnk")

    @dace.program
    def small_batch(A: dace.float64[4, m, k], B: dace.float64[4, k, n], C: dace.float64[4, m, n]):
        C[:] = A @ B

    code = lowered_code(small_batch)
    assert "__ib" in code
    assert not SHARED_BATCH.search(code)
    # One product at a time: only a tiny one beats the BLAS call
    assert "&& (m * n * k) <= 16;" in code


@pytest.mark.lapack
def test_a_batched_matmul_under_a_sequential_loop_shares_out_its_batch():
    """A sequential loop is no reason to run the node on one core: under it the node is the axis of parallelism."""
    m, n, k = (dace.symbol(s) for s in "mnk")

    @dace.program
    def looped(A: dace.float64[64, m, k], B: dace.float64[64, k, n], C: dace.float64[64, m, n], T: dace.int64):
        for _ in range(T):
            C[:] = C + A @ B

    assert SHARED_BATCH.search(lowered_code(looped))


@pytest.mark.lapack
def test_products_beside_others_on_the_team_inline_up_to_sixteen_cubed():
    """Under a parallel map the products run concurrently, which a pthreads OpenBLAS serializes: 6x6 blocks inline."""
    # Reproducer: cp2k_density_matrix_trs4's 6x6 block products called cblas_dgemm from 32 threads (0.05x numba).
    n, s = (dace.symbol(name) for name in "ns")

    @dace.program
    def block_row(A: dace.float64[3, s, s], B: dace.float64[3, s, s], C: dace.float64[3, s, s]):
        C[:] = A @ B

    @dace.program
    def blocks(A: dace.float64[n, 3, s, s], B: dace.float64[n, 3, s, s], C: dace.float64[n, 3, s, s]):
        for i in dace.map[0:n]:
            block_row(A[i], B[i], C[i])

    code = lowered_code(blocks)
    assert "&& (s * s * s) <= 4096;" in code and "cblas_dgemm(" in code
    rng = np.random.default_rng(31)
    for size in (6, 17):
        A, B = rng.random((5, 3, size, size)), rng.random((5, 3, size, size))
        C = np.zeros((5, 3, size, size))
        with change_default(blas, "OpenBLAS"):
            blocks(A=A, B=B, C=C)
        np.testing.assert_allclose(C, A @ B, rtol=1e-12)


@pytest.mark.lapack
def test_symbolic_products_dispatch_small_and_large_shapes():
    b, m, n, k = (dace.symbol(s, dace.int64, positive=True) for s in "bmnk")
    alpha, beta = 2.5, 0.5
    sdfg = create_bmm_sdfg(
        dace.float64,
        [b, m, k],
        [b, k, n],
        [b, m, n],
        alpha,
        beta,
        "OpenBLAS",
        "bmm_runtime_small_large_dispatch",
    )
    code = sdfg.generate_code()[0].clean_code
    # The batch is the OpenMP team: its products run concurrently
    assert "const bool __bmm_small = m <= 16 && n <= 16 && k <= 16 && (m * n * k) <= 4096;" in code
    small_branch = code.index("if (__bmm_small) {")
    blas_call = code.index("cblas_dgemm(")
    large_branch = code.rindex("} else {", 0, blas_call)
    assert small_branch < large_branch < blas_call
    small_code = code[small_branch:large_branch]
    row_loop = small_code.rindex("for (int64_t __bmm_i")
    reduction_loop = small_code.index("for (int64_t __bmm_k", row_loop)
    column_loop = small_code.index("for (int64_t __bmm_j", reduction_loop)
    assert row_loop < reduction_loop < column_loop
    rng = np.random.default_rng(29)
    for md, nd, kd in ((2, 2, 2), (4, 4, 1), (2, 3, 3), (3, 5, 4), (33, 5, 4)):
        a = rng.random((3, md, kd))
        bval = rng.random((3, kd, nd))
        c0 = rng.random((3, md, nd))
        c = c0.copy()
        sdfg(A=a, B=bval, C=c, b=3, m=md, n=nd, k=kd)
        np.testing.assert_allclose(c, alpha * (a @ bval) + beta * c0, rtol=1e-12, atol=1e-12)


def test_small_products_of_a_large_batch_expand_inline():
    """lulesh's ``einsum('eik,ek->ei')`` over numElem elements is a batch of 4x8 products: one BLAS call per element
    cost more than the product (105M calls at preset L). Each small product takes the inline ``rowwise`` nest."""
    from dace.transformation.passes.canonicalize.finalize import canonicalize_set_fast_implementations

    N = dace.symbol("N")

    @dace.program
    def corner_products(gam: dace.float64[N, 4, 8], xd: dace.float64[N, 8, 1], out: dace.float64[N, 4, 1]):
        out[:] = gam @ xd

    sdfg = corner_products.to_sdfg()
    canonicalize_set_fast_implementations(sdfg, dace.DeviceType.CPU)
    products = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, BatchedMatMul)]
    assert [node.implementation for node in products] == ["rowwise"]
    rng = np.random.default_rng(7)
    gam, xd = rng.random((50, 4, 8)), rng.random((50, 8, 1))
    out = np.zeros((50, 4, 1))
    sdfg(gam=gam, xd=xd, out=out, N=50)
    np.testing.assert_allclose(out, gam @ xd)


def test_bmm_nested_symbols_exclude_scope_and_skip_defined_query():
    """The nested SDFG reuses the parent's symbols through the shared wrapper helper: a scope-bound
    ``ii`` is excluded and the common path performs no ``symbols_defined_at`` query."""
    from unittest.mock import patch

    from dace.libraries.blas.nodes.batched_matmul import ExpandBatchedMatMulPure
    from dace.libraries.standard.nodes.copy.common import _declare_wrapper_symbols
    from dace.sdfg.state import SDFGState

    b, m, n, k = (dace.symbol(s, dace.int64, positive=True) for s in "bmnk")
    sdfg = create_bmm_sdfg(dace.float64, [b, m, k], [b, k, n], [b, m, n], 1, 0, "pure", "bmm_common_lazy")
    state = next(iter(sdfg.states()))
    (node,) = [nd for nd in state.nodes() if isinstance(nd, BatchedMatMul)]
    calls: list = []
    orig = SDFGState.symbols_defined_at

    def counting(self, node_arg, *args, **kwargs):
        if self is state and node_arg is node:
            calls.append(1)
        return orig(self, node_arg, *args, **kwargs)

    with patch.object(SDFGState, "symbols_defined_at", counting):
        nested = ExpandBatchedMatMulPure.make_sdfg(node, state, sdfg)
    assert calls == [], f"common path queried defined symbols {len(calls)} times"
    for name in ("b", "m", "n", "k"):
        assert name in nested.symbols, f"{name} missing from {sorted(nested.symbols)}"

    parent = dace.SDFG("bmm_scope_parent")
    parent.add_symbol("N", dace.int64)
    scope_state = parent.add_state()
    entry, exit_node = scope_state.add_map("outer", {"ii": "0:2"})
    inner = scope_state.add_tasklet("dummy", set(), {"o"}, "o = 1")
    scope_state.add_nedge(entry, inner, dace.Memlet())
    scope_state.add_nedge(inner, exit_node, dace.Memlet())
    wrapper = dace.SDFG("bmm_scope_wrapper")
    scope_calls: list = []

    def scope_counting(self, node_arg, *args, **kwargs):
        if self is scope_state and node_arg is inner:
            scope_calls.append(1)
        return orig(self, node_arg, *args, **kwargs)

    with patch.object(SDFGState, "symbols_defined_at", scope_counting):
        _declare_wrapper_symbols(
            wrapper, scope_state, inner, [dace.symbol("N"), dace.symbol("ii"), dace.symbol("N") + 1]
        )
    assert scope_calls == [], f"scope exclusion still queried defined {len(scope_calls)} times"
    assert "N" in wrapper.symbols, f"N missing from {sorted(wrapper.symbols)}"
    assert "ii" not in wrapper.symbols, f"scope param leaked into {sorted(wrapper.symbols)}"


if __name__ == "__main__":
    test_products_beside_others_on_the_team_inline_up_to_sixteen_cubed()
    test_symbolic_products_dispatch_small_and_large_shapes()
    test_small_products_of_a_large_batch_expand_inline()
    test_batchmm_unit_column_rhs_keeps_its_k_dimension()
    test_a_top_level_batched_matmul_shares_out_its_batch()
    test_an_einsum_batched_matmul_at_top_level_shares_out_its_batch()
    test_a_small_batch_keeps_the_sequential_loop()
    test_a_batched_matmul_under_a_sequential_loop_shares_out_its_batch()
    test_batchmm("pure", dace.float32)
    test_batchmm("pure", dace.float64)
    test_batchmm("rowwise", dace.float64)
    test_batchmm("MKL", dace.float32)
    test_batchmm("MKL", dace.float64)
    test_batchmm("cuBLAS", dace.float32)
    test_batchmm("cuBLAS", dace.float64)
    test_batchmm_broadcast_rhs("pure", dace.float32)
    test_batchmm_broadcast_rhs("pure", dace.float64)
    test_batchmm_broadcast_rhs("rowwise", dace.float64)
    test_batchmm_broadcast_rhs("MKL", dace.float32)
    test_batchmm_broadcast_rhs("MKL", dace.float64)
    test_batchmm_broadcast_rhs("cuBLAS", dace.float32)
    test_batchmm_broadcast_rhs("cuBLAS", dace.float64)
    test_batchmm_broadcast_lhs("pure", dace.float32)
    test_batchmm_broadcast_lhs("pure", dace.float64)
    test_batchmm_broadcast_lhs("rowwise", dace.float64)
    test_batchmm_broadcast_lhs("MKL", dace.float32)
    test_batchmm_broadcast_lhs("MKL", dace.float64)
    test_batchmm_broadcast_lhs("cuBLAS", dace.float32)
    test_batchmm_broadcast_lhs("cuBLAS", dace.float64)
    test_batchmm_4d("pure", dace.float32)
    test_batchmm_4d("pure", dace.float64)
    test_batchmm_4d("rowwise", dace.float64)
    test_batchmm_4d("MKL", dace.float32)
    test_batchmm_4d("MKL", dace.float64)
    test_batchmm_4d("cuBLAS", dace.float32)
    test_batchmm_4d("cuBLAS", dace.float64)
    test_batchmm_4d_broadcast_rhs("pure", dace.float32)
    test_batchmm_4d_broadcast_rhs("pure", dace.float64)
    test_batchmm_4d_broadcast_rhs("rowwise", dace.float64)
    test_batchmm_4d_broadcast_rhs("MKL", dace.float32)
    test_batchmm_4d_broadcast_rhs("MKL", dace.float64)
    test_batchmm_4d_broadcast_rhs("cuBLAS", dace.float32)
    test_batchmm_4d_broadcast_rhs("cuBLAS", dace.float64)
    test_batchmm_4d_broadcast_lhs("pure", dace.float32)
    test_batchmm_4d_broadcast_lhs("pure", dace.float64)
    test_batchmm_4d_broadcast_lhs("rowwise", dace.float64)
    test_batchmm_4d_broadcast_lhs("MKL", dace.float32)
    test_batchmm_4d_broadcast_lhs("MKL", dace.float64)
    test_batchmm_4d_broadcast_lhs("cuBLAS", dace.float32)
    test_batchmm_4d_broadcast_lhs("cuBLAS", dace.float64)
    test_batchmm("OpenBLAS", dace.float32)
    test_batchmm("OpenBLAS", dace.float64)
    test_batchmm_broadcast_rhs("OpenBLAS", dace.float32)
    test_batchmm_broadcast_rhs("OpenBLAS", dace.float64)
    test_batchmm_broadcast_lhs("OpenBLAS", dace.float32)
    test_batchmm_broadcast_lhs("OpenBLAS", dace.float64)
    test_batchmm_4d("OpenBLAS", dace.float32)
    test_batchmm_4d("OpenBLAS", dace.float64)
    test_batchmm_4d_broadcast_rhs("OpenBLAS", dace.float32)
    test_batchmm_4d_broadcast_rhs("OpenBLAS", dace.float64)
    test_batchmm_4d_broadcast_lhs("OpenBLAS", dace.float32)
    test_batchmm_4d_broadcast_lhs("OpenBLAS", dace.float64)
    test_batchmm_complex_mkl(dace.complex64, 1e-5)
    test_batchmm_complex_mkl(dace.complex128, 1e-12)
    test_batchmm_alpha("pure", dace.float32)
    test_batchmm_alpha("pure", dace.float64)
    test_batchmm_alpha("rowwise", dace.float64)
    test_batchmm_alpha("MKL", dace.float32)
    test_batchmm_alpha("MKL", dace.float64)
    test_batchmm_alpha("OpenBLAS", dace.float32)
    test_batchmm_alpha("OpenBLAS", dace.float64)
    test_batchmm_alpha_complex("pure", dace.complex64, 1e-5)
    test_batchmm_alpha_complex("pure", dace.complex128, 1e-12)
    test_batchmm_alpha_complex("MKL", dace.complex64, 1e-5)
    test_batchmm_alpha_complex("MKL", dace.complex128, 1e-12)
    test_batchmm_alpha_complex("OpenBLAS", dace.complex64, 1e-5)
    test_batchmm_alpha_complex("OpenBLAS", dace.complex128, 1e-12)
    test_batchmm_beta("pure", dace.float64, 0.0)
    test_batchmm_beta("pure", dace.float64, 1.0)
    test_batchmm_beta("pure", dace.float64, 0.5)
    test_batchmm_beta("rowwise", dace.float64, 0.0)
    test_batchmm_beta("rowwise", dace.float64, 1.0)
    test_batchmm_beta("rowwise", dace.float64, 0.5)
    test_batchmm_beta("MKL", dace.float64, 0.0)
    test_batchmm_beta("MKL", dace.float64, 1.0)
    test_batchmm_beta("MKL", dace.float64, 0.5)
    test_batchmm_beta("OpenBLAS", dace.float64, 0.0)
    test_batchmm_beta("OpenBLAS", dace.float64, 1.0)
    test_batchmm_beta("OpenBLAS", dace.float64, 0.5)
    test_batchmm_beta("hipBLAS", dace.float64, 0.0)
    test_batchmm_beta("hipBLAS", dace.float64, 1.0)
    test_batchmm_beta("hipBLAS", dace.float64, 0.5)
    test_batchmm_symbolic_alpha_pure()
    test_bmm_nested_symbols_exclude_scope_and_skip_defined_query()
