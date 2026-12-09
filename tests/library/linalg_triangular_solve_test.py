# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``TriangularSolve`` returns what ``scipy.linalg.solve_triangular`` returns for every flag (triangle, ``trans``,
unit diagonal) and right-hand side (vector, matrix), on every implementation; ``scipy.linalg.solve_triangular`` and
``scipy.linalg.cho_solve`` reach it from the frontend; ``LoopToTriangularSolve`` lifts the substitution loops and
leaves every other loop alone."""

import itertools

import numpy as np
import pytest
import scipy.linalg

import dace
from dace.frontend.python.common import DaceSyntaxError
from dace.libraries.linalg import TriangularSolve
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.idiom_recognition.loop_to_triangular_solve import LoopToTriangularSolve
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")
SIZE = 9
COLUMNS = 3
#: (lower, trans, unit_diagonal, vector)
FLAGS = list(itertools.product((True, False), (0, 1, 2), (False, True), (True, False)))


def operands(dtype: type, vector: bool, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A well-conditioned matrix and a right-hand side."""
    rng = np.random.default_rng(seed)
    a = rng.random((SIZE, SIZE)) + SIZE * np.eye(SIZE)
    b = rng.random(SIZE if vector else (SIZE, COLUMNS))
    if dtype is np.complex128:
        a, b = a + 1j * rng.random(a.shape), b + 1j * rng.random(b.shape)
    return a.astype(dtype), b.astype(dtype)


def node_sdfg(implementation: str, dtype: dace.typeclass, lower: bool, trans: int, unit: bool, vector: bool):
    sdfg = dace.SDFG(f"trsv_{implementation}_{dtype.to_string()}_{int(lower)}{trans}{int(unit)}{int(vector)}")
    shape = [SIZE] if vector else [SIZE, COLUMNS]
    sdfg.add_array("a", [SIZE, SIZE], dtype)
    sdfg.add_array("b", shape, dtype)
    sdfg.add_array("x", shape, dtype)
    state = sdfg.add_state()
    node = TriangularSolve("solve", lower, trans, unit)
    node.implementation = implementation
    for name, conn in (("a", "_a"), ("b", "_b")):
        state.add_edge(state.add_read(name), None, node, conn, dace.Memlet.from_array(name, sdfg.arrays[name]))
    state.add_edge(node, "_x", state.add_write("x"), None, dace.Memlet.from_array("x", sdfg.arrays["x"]))
    if implementation in ("cuBLAS", "hipBLAS"):
        sdfg.apply_gpu_transformations()
    return sdfg


def check_node(implementation: str, dtype: dace.typeclass, lower: bool, trans: int, unit: bool, vector: bool):
    a, b = operands(np.complex128 if dtype == dace.complex128 else np.float64, vector)
    x = np.full_like(b, np.nan)
    node_sdfg(implementation, dtype, lower, trans, unit, vector)(a=a, b=b.copy(), x=x)
    want = scipy.linalg.solve_triangular(a, b, trans=trans, lower=lower, unit_diagonal=unit)
    np.testing.assert_allclose(x, want, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("implementation", ["pure", "OpenBLAS"])
@pytest.mark.parametrize("lower, trans, unit, vector", FLAGS)
def test_every_flag_solves_as_scipy_on_the_host(implementation: str, lower: bool, trans: int, unit: bool, vector: bool):
    check_node(implementation, dace.float64, lower, trans, unit, vector)


@pytest.mark.parametrize("implementation", ["pure", "OpenBLAS"])
@pytest.mark.parametrize("lower, trans", [(True, 2), (False, 2), (False, 1)])
def test_a_complex_system_conjugates_where_asked(implementation: str, lower: bool, trans: int):
    check_node(implementation, dace.complex128, lower, trans, False, False)


@pytest.mark.gpu
@pytest.mark.parametrize("lower, trans, unit, vector", FLAGS)
def test_every_flag_solves_as_scipy_on_cublas(lower: bool, trans: int, unit: bool, vector: bool):
    # A row-major operand is the column-major transpose: the solve runs on the right with the other triangle
    check_node("cuBLAS", dace.float64, lower, trans, unit, vector)


@pytest.mark.gpu
@pytest.mark.parametrize("lower", [True, False])
def test_a_complex_conjugate_solve_on_cublas_needs_no_copy(lower: bool):
    check_node("cuBLAS", dace.complex128, lower, 2, False, False)


def test_the_python_backend_calls_scipy():
    sdfg = node_sdfg("pure", dace.float64, True, 1, False, False)  # the Python backend takes its own expansion
    a, b = operands(np.float64, False)
    x = np.zeros_like(b)
    with dace.config.set_temporary("compiler", "backend", value="python"):
        compiled = sdfg.compile()
    assert "scipy.linalg.solve_triangular(" in compiled.path.read_text()
    compiled(a=a, b=b, x=x)
    np.testing.assert_allclose(x, scipy.linalg.solve_triangular(a, b, trans=1, lower=True), rtol=1e-12)


# Frontend


@dace.program
def solve_lower_transposed(a: dace.float64[N, N], b: dace.float64[N, 3], out: dace.float64[N, 3]):
    out[:] = scipy.linalg.solve_triangular(a, b, trans="T", lower=True)


@dace.program
def solve_upper_unit(a: dace.float64[N, N], b: dace.float64[N], out: dace.float64[N]):
    out[:] = scipy.linalg.solve_triangular(a, b, unit_diagonal=True, check_finite=False)


@dace.program
def cho_solve_lower(a: dace.float64[N, N], b: dace.float64[N], out: dace.float64[N]):
    out[:] = scipy.linalg.cho_solve(scipy.linalg.cho_factor(a, lower=True), b)


@dace.program
def cho_solve_upper(a: dace.float64[N, N], b: dace.float64[N, 3], out: dace.float64[N, 3]):
    out[:] = scipy.linalg.cho_solve((scipy.linalg.cholesky(a), False), b)


def spd() -> np.ndarray:
    a, _ = operands(np.float64, True)
    return a @ a.T


FRONTEND = {
    "solve_lower_transposed": (
        solve_lower_transposed,
        lambda a, b: scipy.linalg.solve_triangular(a, b, trans="T", lower=True),
        False,
        False,
    ),
    "solve_upper_unit": (
        solve_upper_unit,
        lambda a, b: scipy.linalg.solve_triangular(a, b, unit_diagonal=True),
        True,
        False,
    ),
    "cho_solve_lower": (
        cho_solve_lower,
        lambda a, b: scipy.linalg.cho_solve(scipy.linalg.cho_factor(a, lower=True), b),
        True,
        True,
    ),
    "cho_solve_upper": (
        cho_solve_upper,
        lambda a, b: scipy.linalg.cho_solve(scipy.linalg.cho_factor(a), b),
        False,
        True,
    ),
}


@pytest.mark.parametrize("spelling", sorted(FRONTEND))
def test_a_scipy_spelling_returns_what_scipy_returns(spelling: str):
    program, reference, vector, positive_definite = FRONTEND[spelling]
    a, b = operands(np.float64, vector, seed=4)
    if positive_definite:
        a = spd()
    out = np.full_like(b, np.nan)
    sdfg = program.to_sdfg(simplify=True)
    solves = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, TriangularSolve)]
    assert len(solves) == (2 if spelling.startswith("cho") else 1)
    sdfg(a=a, b=b.copy(), out=out, N=SIZE)
    np.testing.assert_allclose(out, reference(a, b), rtol=1e-11, atol=1e-12)


@dace.program
def bad_trans(a: dace.float64[N, N], b: dace.float64[N], out: dace.float64[N]):
    out[:] = scipy.linalg.solve_triangular(a, b, trans=3)


@dace.program
def runtime_lower(a: dace.float64[N, N], b: dace.float64[N], out: dace.float64[N], flag: dace.bool_):
    out[:] = scipy.linalg.solve_triangular(a, b, lower=flag)


@dace.program
def unpacked_lower(a: dace.float64[N, N], b: dace.float64[N], out: dace.float64[N]):
    # the frontend binds an unpacked ``lower`` to a runtime scalar, so the triangle is unknown at build time
    c, lower = scipy.linalg.cho_factor(a)
    out[:] = scipy.linalg.cho_solve((c, lower), b)


@pytest.mark.parametrize(
    "program, message",
    [(bad_trans, "trans must be"), (runtime_lower, "constant bool"), (unpacked_lower, "constant bool")],
)
def test_a_bad_argument_is_refused(program, message: str):
    with pytest.raises(DaceSyntaxError, match=message):
        program.to_sdfg()


# Detection


@dace.program
def trisolv(L: dace.float64[N, N], x: dace.float64[N], b: dace.float64[N]):
    """The npbench / HPCAgent-Bench spelling of polybench trisolv."""
    for i in range(N):
        x[i] = (b[i] - L[i, :i] @ x[:i]) / L[i, i]


@dace.program
def trisolv_loops(L: dace.float64[N, N], x: dace.float64[N], b: dace.float64[N]):
    for i in range(N):
        x[i] = b[i]
        for j in range(i):
            x[i] -= L[i, j] * x[j]
        x[i] = x[i] / L[i, i]


@dace.program
def back_in_place(U: dace.float64[N, N], b: dace.float64[N]):
    for k in range(N - 1, -1, -1):
        for j in range(k + 1, N):
            b[k] -= U[k, j] * b[j]
        b[k] /= U[k, k]


@dace.program
def transposed_unit(U: dace.float64[N, N], x: dace.float64[N], b: dace.float64[N]):
    """``U^T x = b`` with a unit diagonal: the column of ``U`` above row ``i``, no division."""
    for i in range(N):
        x[i] = b[i] - U[:i, i] @ x[:i]


@dace.program
def multi_rhs(L: dace.float64[N, N], X: dace.float64[N, 4], B: dace.float64[N, 4]):
    for i in range(N):
        for c in range(4):
            s = B[i, c]
            for j in range(i):
                s -= L[i, j] * X[j, c]
            X[i, c] = s / L[i, i]


#: Program -> (lower, trans, unit_diagonal) of the lifted node, and the reference over (matrix, rhs).
LIFTS = {
    trisolv: ((True, 0, False), lambda a, b: scipy.linalg.solve_triangular(a, b, lower=True)),
    trisolv_loops: ((True, 0, False), lambda a, b: scipy.linalg.solve_triangular(a, b, lower=True)),
    back_in_place: ((False, 0, False), lambda a, b: scipy.linalg.solve_triangular(a, b)),
    transposed_unit: ((False, 1, True), lambda a, b: scipy.linalg.solve_triangular(a, b, trans=1, unit_diagonal=True)),
    multi_rhs: ((True, 0, False), lambda a, b: scipy.linalg.solve_triangular(a, b, lower=True)),
}


def normalized(program) -> dace.SDFG:
    """``program`` as ``lift_semantics`` receives it: the phases before it, no lift run."""
    sdfg = program.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=True, target="gpu", stages=["ingest", "normalize_statements"])
    return sdfg


def run_lifted(program, sdfg: dace.SDFG, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    names = list(program.f.__code__.co_varnames[: program.f.__code__.co_argcount])
    if len(names) == 2:  # in place
        out = b.copy()
        sdfg(**{names[0]: a, names[1]: out}, N=SIZE)
        return out
    out = np.full_like(b, np.nan)
    sdfg(**{names[0]: a, names[1]: out, names[2]: b.copy()}, N=SIZE)
    return out


@pytest.mark.parametrize("program", list(LIFTS), ids=[p.name for p in LIFTS])
def test_a_substitution_loop_lifts_to_one_node_that_solves(program):
    # Reproducer: trisolv stayed a serial loop of dot products
    sdfg = normalized(program)
    assert LoopToTriangularSolve().apply_pass(sdfg, {}) == 1
    (node,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, TriangularSolve)]
    flags, reference = LIFTS[program]
    assert (node.lower, node.trans, node.unit_diagonal) == flags
    # normalization may fission off the ``x[i] = b[i]`` copy loop; no loop reads the matrix any more
    matrix = program.f.__code__.co_varnames[0]
    loops = [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    assert not any(
        n.data == matrix for loop in loops for n, _ in loop.all_nodes_recursive() if isinstance(n, nodes.AccessNode)
    )
    a, b = operands(np.float64, program is not multi_rhs, seed=5)
    if program is multi_rhs:
        b = np.random.default_rng(6).random((SIZE, 4))
    np.testing.assert_allclose(run_lifted(program, sdfg, a, b), reference(a, b), rtol=1e-12, atol=1e-12)


@dace.program
def plus_update(L: dace.float64[N, N], x: dace.float64[N], b: dace.float64[N]):
    for i in range(N):
        x[i] = (b[i] + L[i, :i] @ x[:i]) / L[i, i]


@dace.program
def partial_range(L: dace.float64[N, N], x: dace.float64[N], b: dace.float64[N]):
    for i in range(N - 1):
        x[i] = (b[i] - L[i, :i] @ x[:i]) / L[i, i]


@dace.program
def wrong_diagonal(L: dace.float64[N, N], x: dace.float64[N], b: dace.float64[N]):
    for i in range(N):
        x[i] = (b[i] - L[i, :i] @ x[:i]) / L[i, 0]


@dace.program
def second_output(L: dace.float64[N, N], x: dace.float64[N], b: dace.float64[N], d: dace.float64[N]):
    for i in range(N):
        x[i] = (b[i] - L[i, :i] @ x[:i]) / L[i, i]
        d[i] = x[i]


@dace.program
def matrix_written(L: dace.float64[N, N], x: dace.float64[N], b: dace.float64[N]):
    for i in range(N):
        x[i] = (b[i] - L[i, :i] @ x[:i]) / L[i, i]
        L[i, i] = 1.0


@dace.program
def rhs_rewritten(L: dace.float64[N, N], x: dace.float64[N], b: dace.float64[N]):
    for i in range(N):
        x[i] = (b[i] - L[i, :i] @ x[:i]) / L[i, i]
        b[N - 1 - i] = 0.0  # a later iteration reads it: no fission can separate the store


@pytest.mark.parametrize("program", [plus_update, partial_range, wrong_diagonal, matrix_written, rhs_rewritten])
def test_a_loop_that_is_not_a_substitution_is_left_alone(program):
    sdfg = normalized(program)
    assert not LoopToTriangularSolve().apply_pass(sdfg, {})
    assert not [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, TriangularSolve)]


def test_a_second_output_is_split_off_and_still_written():
    # normalization fissions ``d[i] = x[i]`` into its own loop, so only the substitution lifts
    sdfg = normalized(second_output)
    assert LoopToTriangularSolve().apply_pass(sdfg, {}) == 1
    a, b = operands(np.float64, True, seed=7)
    x, d = np.full_like(b, np.nan), np.full_like(b, np.nan)
    sdfg(L=a, x=x, b=b.copy(), d=d, N=SIZE)
    want = scipy.linalg.solve_triangular(a, b, lower=True)
    np.testing.assert_allclose(x, want, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(d, x)


if __name__ == "__main__":
    for flags in FLAGS:
        for impl in ("pure", "OpenBLAS"):
            test_every_flag_solves_as_scipy_on_the_host(impl, *flags)
        test_every_flag_solves_as_scipy_on_cublas(*flags)
    for impl in ("pure", "OpenBLAS"):
        for low, tr in [(True, 2), (False, 2), (False, 1)]:
            test_a_complex_system_conjugates_where_asked(impl, low, tr)
    for low in (True, False):
        test_a_complex_conjugate_solve_on_cublas_needs_no_copy(low)
    test_the_python_backend_calls_scipy()
    for name in sorted(FRONTEND):
        test_a_scipy_spelling_returns_what_scipy_returns(name)
    test_a_bad_argument_is_refused(bad_trans, "trans must be")
    test_a_bad_argument_is_refused(runtime_lower, "constant bool")
    test_a_bad_argument_is_refused(unpacked_lower, "constant bool")
    for prog in LIFTS:
        test_a_substitution_loop_lifts_to_one_node_that_solves(prog)
    test_a_second_output_is_split_off_and_still_written()
    for prog in (plus_update, partial_range, wrong_diagonal, matrix_written, rhs_rewritten):
        test_a_loop_that_is_not_a_substitution_is_left_alone(prog)
