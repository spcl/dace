# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``LU`` and ``LUSolve`` return scipy's ``lu_factor`` factors and 0-based pivots and ``lu_solve`` solutions, square and
non-square, on every implementation; the column-major GPU solvers get there through explicit transposes, not a
factorization of ``A^T``."""

import numpy as np
import pytest
import scipy.linalg

import dace
from dace.frontend.python.common import DaceSyntaxError
from dace.libraries.linalg import LU, LUSolve

N = dace.symbol("N")
HOST = ["pure", "OpenBLAS"]


@dace.program
def factor_tall(a: dace.float64[7, 4], lu: dace.float64[7, 4], piv: dace.int32[4]):
    factors, pivots = scipy.linalg.lu_factor(a)
    lu[:] = factors
    piv[:] = pivots


@dace.program
def factor_wide(a: dace.float64[4, 7], lu: dace.float64[4, 7], piv: dace.int32[4]):
    factors, pivots = scipy.linalg.lu_factor(a)
    lu[:] = factors
    piv[:] = pivots


@dace.program
def factor_square(a: dace.float64[N, N], lu: dace.float64[N, N], piv: dace.int32[N]):
    factors, pivots = scipy.linalg.lu_factor(a, check_finite=False)
    lu[:] = factors
    piv[:] = pivots


@dace.program
def solve_vector(a: dace.float64[N, N], b: dace.float64[N], x: dace.float64[N]):
    x[:] = scipy.linalg.lu_solve(scipy.linalg.lu_factor(a), b)


@dace.program
def solve_transposed(a: dace.float64[N, N], b: dace.float64[N, 3], x: dace.float64[N, 3]):
    x[:] = scipy.linalg.lu_solve(scipy.linalg.lu_factor(a), b, trans=1)


@dace.program
def solve_conjugate(a: dace.complex128[N, N], b: dace.complex128[N, 3], x: dace.complex128[N, 3]):
    x[:] = scipy.linalg.lu_solve(scipy.linalg.lu_factor(a), b, trans=2)


SIZE = 8


def with_implementation(program, implementation: str, gpu: bool = False) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = f"{sdfg.name}_{implementation}"
    if gpu:
        sdfg.apply_gpu_transformations()
    found = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, (LU, LUSolve))]
    assert found, "the scipy spelling must reach the LU nodes"
    for node in found:
        node.implementation = implementation
    return sdfg


#: Program -> the input shape (``N`` = SIZE) of a.
FACTORS = {factor_tall: (7, 4), factor_wide: (4, 7), factor_square: (SIZE, SIZE)}


def check_factor(program, implementation: str, gpu: bool = False) -> None:
    shape = FACTORS[program]
    a = np.random.default_rng(sum(shape)).random(shape)
    lu = np.full(shape, np.nan)
    piv = np.full(min(shape), -7, dtype=np.int32)
    with_implementation(program, implementation, gpu)(a=a.copy(), lu=lu, piv=piv, N=SIZE)
    want_lu, want_piv = scipy.linalg.lu_factor(a)
    np.testing.assert_array_equal(piv, want_piv)
    np.testing.assert_allclose(lu, want_lu, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("implementation", HOST)
@pytest.mark.parametrize("program", list(FACTORS), ids=[p.name for p in FACTORS])
def test_a_factorization_is_scipys_lu_and_0_based_pivots(program, implementation: str):
    check_factor(program, implementation)


@pytest.mark.gpu
@pytest.mark.parametrize("program", list(FACTORS), ids=[p.name for p in FACTORS])
def test_the_gpu_solver_factors_a_not_its_transpose(program):
    # Reproducer: cuSOLVER read the row-major buffer as its transpose; a non-square one even with its extents swapped
    check_factor(program, "cuSolverDn", gpu=True)


#: Program -> (rhs shape, dtype, trans).
SOLVES = {
    solve_vector: ((SIZE,), np.float64, 0),
    solve_transposed: ((SIZE, 3), np.float64, 1),
    solve_conjugate: ((SIZE, 3), np.complex128, 2),
}


def check_solve(program, implementation: str, gpu: bool = False) -> None:
    shape, dtype, trans = SOLVES[program]
    rng = np.random.default_rng(len(shape) + trans)
    a, b = rng.random((SIZE, SIZE)).astype(dtype), rng.random(shape).astype(dtype)
    if dtype is np.complex128:
        a, b = a + 1j * rng.random(a.shape), b + 1j * rng.random(b.shape)
    x = np.full_like(b, np.nan)
    with_implementation(program, implementation, gpu)(a=a, b=b.copy(), x=x, N=SIZE)
    want = scipy.linalg.lu_solve(scipy.linalg.lu_factor(a), b, trans=trans)
    np.testing.assert_allclose(x, want, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("implementation", HOST)
@pytest.mark.parametrize("program", list(SOLVES), ids=[p.name for p in SOLVES])
def test_a_solve_is_scipys_lu_solve(program, implementation: str):
    check_solve(program, implementation)


@pytest.mark.gpu
@pytest.mark.parametrize("program", list(SOLVES), ids=[p.name for p in SOLVES])
def test_the_gpu_solver_solves_each_trans(program):
    check_solve(program, "cuSolverDn", gpu=True)


def test_the_python_backend_calls_scipy():
    sdfg = factor_tall.to_sdfg(simplify=True)
    a = np.random.default_rng(3).random((7, 4))
    lu, piv = np.zeros((7, 4)), np.zeros(4, dtype=np.int32)
    with dace.config.set_temporary("compiler", "backend", value="python"):
        compiled = sdfg.compile()
    assert "scipy.linalg.lu_factor(" in compiled.path.read_text()
    compiled(a=a, lu=lu, piv=piv)
    want_lu, want_piv = scipy.linalg.lu_factor(a)
    np.testing.assert_array_equal(piv, want_piv)
    np.testing.assert_allclose(lu, want_lu, rtol=1e-13)


@dace.program
def bad_trans(a: dace.float64[N, N], b: dace.float64[N], x: dace.float64[N]):
    x[:] = scipy.linalg.lu_solve(scipy.linalg.lu_factor(a), b, trans=3)


@dace.program
def factors_not_a_pair(a: dace.float64[N, N], b: dace.float64[N], x: dace.float64[N]):
    x[:] = scipy.linalg.lu_solve(a, b)


@pytest.mark.parametrize("program, message", [(bad_trans, "trans must be"), (factors_not_a_pair, r"\(lu, piv\)")])
def test_a_bad_argument_is_refused(program, message: str):
    with pytest.raises(DaceSyntaxError, match=message):
        program.to_sdfg()


if __name__ == "__main__":
    for prog in FACTORS:
        for impl in HOST:
            test_a_factorization_is_scipys_lu_and_0_based_pivots(prog, impl)
        test_the_gpu_solver_factors_a_not_its_transpose(prog)
    for prog in SOLVES:
        for impl in HOST:
            test_a_solve_is_scipys_lu_solve(prog, impl)
        test_the_gpu_solver_solves_each_trans(prog)
    test_the_python_backend_calls_scipy()
    test_a_bad_argument_is_refused(bad_trans, "trans must be")
    test_a_bad_argument_is_refused(factors_not_a_pair, r"\(lu, piv\)")
