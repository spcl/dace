# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The Cholesky spellings of numpy and scipy reach the ``Cholesky`` node and return what the libraries return: the
requested triangle, zeros in the other one, a stack factored one matrix at a time. Every host implementation runs;
the vendor GPU solver runs where a CUDA GPU is."""

import numpy as np
import pytest
import scipy.linalg

import dace
from dace.frontend.python.common import DaceSyntaxError
from dace.libraries.linalg import Cholesky

N = dace.symbol("N")
SIZE = 7
#: ``python``: the Python backend, whose expansion calls ``numpy.linalg.cholesky``.
HOST_IMPLEMENTATIONS = ["pure", "OpenBLAS", "python"]


@dace.program
def numpy_lower(a: dace.float64[N, N], out: dace.float64[N, N]):
    out[:] = np.linalg.cholesky(a)


@dace.program
def numpy_upper(a: dace.float64[N, N], out: dace.float64[N, N]):
    out[:] = np.linalg.cholesky(a, upper=True)


@dace.program
def numpy_stack(a: dace.float64[3, N, N], out: dace.float64[3, N, N]):
    out[:] = np.linalg.cholesky(a)


@dace.program
def numpy_stack_upper(a: dace.float64[2, 3, N, N], out: dace.float64[2, 3, N, N]):
    out[:] = np.linalg.cholesky(a, upper=True)


@dace.program
def scipy_default(a: dace.float64[N, N], out: dace.float64[N, N]):
    out[:] = scipy.linalg.cholesky(a)


@dace.program
def scipy_lower(a: dace.float64[N, N], out: dace.float64[N, N]):
    out[:] = scipy.linalg.cholesky(a, lower=True, check_finite=False)


@dace.program
def scipy_cho_factor(a: dace.float64[N, N], out: dace.float64[N, N]):
    c, lower = scipy.linalg.cho_factor(a)
    out[:] = c


def spd(*batch: int) -> np.ndarray:
    """A symmetric positive-definite matrix, or a stack of them."""
    x = np.random.default_rng(len(batch)).random((*batch, SIZE, SIZE))
    return x @ np.swapaxes(x, -1, -2) + SIZE * np.eye(SIZE)


#: Program, input batch shape, what numpy/scipy return.
SPELLINGS = {
    "numpy_lower": (numpy_lower, (), np.linalg.cholesky),
    "numpy_upper": (numpy_upper, (), lambda a: np.linalg.cholesky(a, upper=True)),
    "numpy_stack": (numpy_stack, (3,), np.linalg.cholesky),
    "numpy_stack_upper": (numpy_stack_upper, (2, 3), lambda a: np.linalg.cholesky(a, upper=True)),
    "scipy_default": (scipy_default, (), scipy.linalg.cholesky),
    "scipy_lower": (scipy_lower, (), lambda a: scipy.linalg.cholesky(a, lower=True)),
    "scipy_cho_factor": (scipy_cho_factor, (), lambda a: np.triu(scipy.linalg.cho_factor(a)[0])),
}


def compiled(program, implementation: str, gpu: bool = False) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = f"{sdfg.name}_{implementation}"
    if gpu:
        sdfg.apply_gpu_transformations()
    nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, Cholesky)]
    assert len(nodes) == 1, "one spelling is one Cholesky node, a stack one inside a map"
    if implementation != "python":
        nodes[0].implementation = implementation
    return sdfg


def run(sdfg: dace.SDFG, implementation: str, a: np.ndarray, out: np.ndarray) -> None:
    backend = "python" if implementation == "python" else "cpp"
    with dace.config.set_temporary("compiler", "backend", value=backend):
        compiled = sdfg.compile()
    compiled(a=a.copy(), out=out, N=SIZE)


@pytest.mark.parametrize("implementation", HOST_IMPLEMENTATIONS)
@pytest.mark.parametrize("spelling", sorted(SPELLINGS))
def test_a_cholesky_spelling_returns_what_the_library_returns(spelling: str, implementation: str):
    program, batch, reference = SPELLINGS[spelling]
    sdfg = compiled(program, implementation)
    a = spd(*batch)
    out = np.full_like(a, np.nan)  # the other triangle must be written as zeros, not left
    run(sdfg, implementation, a, out)
    np.testing.assert_allclose(out, reference(a), rtol=1e-12, atol=1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("spelling", ["numpy_lower", "numpy_upper", "numpy_stack", "scipy_default"])
def test_a_cholesky_spelling_on_the_gpu_solver_returns_what_the_library_returns(spelling: str):
    program, batch, reference = SPELLINGS[spelling]
    sdfg = compiled(program, "cuSolverDn", gpu=True)
    a = spd(*batch)
    out = np.full_like(a, np.nan)
    sdfg(a=a.copy(), out=out, N=SIZE)
    np.testing.assert_allclose(out, reference(a), rtol=1e-12, atol=1e-12)


def test_a_stacked_matrix_is_factored_with_its_own_strides():
    # Reproducer: Cholesky refused (pure) or crashed on (vendor) a matrix of a stack, its descriptor never cut to
    # the matrix's strides
    sdfg = compiled(numpy_stack, "OpenBLAS")
    entry = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert [e.map.label for e in entry] == ["cholesky_batch"]
    a = spd(3)
    out = np.zeros_like(a)
    sdfg(a=a.copy(), out=out, N=SIZE)
    np.testing.assert_allclose(out, np.linalg.cholesky(a), rtol=1e-12)


@dace.program
def runtime_upper(a: dace.float64[N, N], out: dace.float64[N, N], flag: dace.bool_):
    out[:] = np.linalg.cholesky(a, upper=flag)


@dace.program
def runtime_lower(a: dace.float64[N, N], out: dace.float64[N, N], flag: dace.bool_):
    out[:] = scipy.linalg.cholesky(a, lower=flag)


@dace.program
def vector_input(a: dace.float64[N], out: dace.float64[N]):
    out[:] = np.linalg.cholesky(a)


@pytest.mark.parametrize("program", [runtime_upper, runtime_lower])
def test_a_triangle_chosen_at_run_time_is_refused(program):
    with pytest.raises(DaceSyntaxError, match="constant bool"):
        program.to_sdfg()


def test_a_vector_is_refused():
    with pytest.raises(ValueError, match="at least a 2-dimensional"):
        vector_input.to_sdfg()


if __name__ == "__main__":
    for name in sorted(SPELLINGS):
        for impl in HOST_IMPLEMENTATIONS:
            test_a_cholesky_spelling_returns_what_the_library_returns(name, impl)
    for name in ["numpy_lower", "numpy_upper", "numpy_stack", "scipy_default"]:
        test_a_cholesky_spelling_on_the_gpu_solver_returns_what_the_library_returns(name)
    test_a_stacked_matrix_is_factored_with_its_own_strides()
    for prog in (runtime_upper, runtime_lower):
        test_a_triangle_chosen_at_run_time_is_refused(prog)
    test_a_vector_is_refused()
