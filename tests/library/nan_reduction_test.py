# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``numpy.max``, ``numpy.maximum`` and their minima return NaN where an operand is NaN. Python's ``max`` does not."""

import re
import warnings

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.frontend.operations import NAN_PROPAGATING_WCR, detect_reduction_type
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR
from dace.transformation.passes.canonicalize.pipeline import canonicalize

M, N = 6, 100


@dace.program
def full(A: dace.float64[M, N], B: dace.float64[M, N], C: dace.float64[M, N]):
    C[0, 0] = np.max(A)
    C[0, 1] = np.min(A)
    C[0, 2] = np.max(np.abs(A - B))


@dace.program
def method(A: dace.float64[M, N], B: dace.float64[M, N], C: dace.float64[M, N]):
    C[0, 0] = A.max()
    C[0, 1] = np.minimum.reduce(A[1])


@dace.program
def rows(A: dace.float64[M, N], B: dace.float64[M, N], C: dace.float64[M, N]):
    C[:, 0] = np.max(A, axis=1)
    C[:, 1] = np.min(A, axis=1)


@dace.program
def columns(A: dace.float64[M, N], B: dace.float64[M, N], C: dace.float64[M, N]):
    C[0, :] = np.max(A, axis=0)
    C[1, :] = np.min(A, axis=0)


@dace.program
def elementwise(A: dace.float64[M, N], B: dace.float64[M, N], C: dace.float64[M, N]):
    C[:] = np.maximum(A, B) + np.minimum(B, A) + np.maximum(0.5, A) + np.minimum(A, 0.5)


@dace.program
def running(A: dace.float64[M, N], B: dace.float64[M, N], C: dace.float64[M, N]):
    largest = A[0, 0]
    for i in range(1, N):
        largest = np.maximum(largest, A[0, i])
    C[0, 0] = largest


@dace.program
def python_max(A: dace.float64[M, N], B: dace.float64[M, N], C: dace.float64[M, N]):
    largest = A[0, 0]
    for i in range(1, N):
        largest = max(largest, A[0, i])
    C[0, 0] = largest


@dace.program
def python_max_accumulator_second(A: dace.float64[M, N], B: dace.float64[M, N], C: dace.float64[M, N]):
    largest = A[0, 0]
    for i in range(1, N):
        largest = max(A[0, i], largest)
    C[0, 0] = largest


@dace.program
def clipped(A: dace.float64[M, N], B: dace.float64[M, N], C: dace.float64[M, N]):
    C[:] = np.clip(A, B, 0.9) + np.clip(A, 0.1, B) + np.clip(A, 0.1, 0.9)


# Reproducer (never remove): m = max(x, m) became max(m, x) and kept another NaN; np.clip dropped a NaN bound (1.2.1)
PROGRAMS = (full, method, rows, columns, elementwise, running, python_max, python_max_accumulator_second, clipped)


def assert_as_numpy(program, sdfg: dace.SDFG) -> None:
    compiled = sdfg.compile()
    for position in (None, (0, 0), (1, 7), (0, N - 1)):
        a, b = (np.random.default_rng(seed).random((M, N)) for seed in (1, 2))
        if position is not None:
            a[position] = np.nan
        want, got = np.zeros((M, N)), np.zeros((M, N))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            program.f(a, b, want)
        compiled(A=a, B=b, C=got)
        assert np.array_equal(got, want, equal_nan=True), f"NaN at {position}"


# Reproducer (never remove): np.max, np.maximum and their minima dropped a NaN (release notes of 1.2.1)
@pytest.mark.parametrize("program", PROGRAMS, ids=lambda program: program.name)
@pytest.mark.parametrize("canonical", (False, True), ids=("simplified", "canonical"))
def test_a_nan_is_the_result_as_in_numpy(program, canonical: bool):
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name += "_canonical" if canonical else ""
    if canonical:
        canonicalize(sdfg)
    assert_as_numpy(program, sdfg)


@pytest.mark.gpu
@pytest.mark.parametrize("program", PROGRAMS, ids=lambda program: program.name)
def test_a_nan_is_the_result_on_the_gpu(program):
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name += "_gpu"
    sdfg.apply_gpu_transformations()
    assert_as_numpy(program, sdfg)


def test_a_fold_that_keeps_a_nan_is_one_parallel_vector_loop():
    """Not one atomic update per element, which an unknown reduction operator gets."""
    sdfg = canonicalize(full.to_sdfg(simplify=True))
    sdfg.expand_library_nodes()
    code = sdfg.generate_code()[0].clean_code
    assert re.search(r"reduction\(max_or_nan:", code), code
    assert "reduce_atomic" not in code, code


def test_integers_keep_the_plain_reduction():
    @dace.program
    def integer_max(A: dace.int64[N]):
        return np.max(A)

    kinds = [
        detect_reduction_type(node.wcr)
        for node, _ in integer_max.to_sdfg(simplify=False).all_nodes_recursive()
        if isinstance(node, dace.nodes.LibraryNode)
    ]
    assert kinds == [dtypes.ReductionType.Max]


def test_the_operator_is_known_in_every_spelling():
    larger, smaller = dtypes.ReductionType.Max_Or_NaN, dtypes.ReductionType.Min_Or_NaN
    assert detect_reduction_type(NAN_PROPAGATING_WCR[larger]) == larger
    assert detect_reduction_type(NAN_PROPAGATING_WCR[smaller]) == smaller
    assert detect_reduction_type("lambda old, new: new if (new != new or old < new) else old") == larger
    assert detect_reduction_type("lambda x, y: x if (x != x or x < y) else y") == smaller
    assert detect_reduction_type("lambda a, b: b if (a != a or b > a) else a") == dtypes.ReductionType.Custom


# Reproducer (never remove): the accumulator of a NaN-keeping max was seeded with the lowest finite value
@pytest.mark.parametrize("kind", (dtypes.ReductionType.Max_Or_NaN, dtypes.ReductionType.Min_Or_NaN))
def test_the_seed_of_a_nan_keeping_fold_is_an_infinity(kind: dtypes.ReductionType):
    far = -np.inf if kind == dtypes.ReductionType.Max_Or_NaN else np.inf
    sdfg = dace.SDFG(f"seed_{kind.name}")
    sdfg.add_array("values", [N], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_scalar("acc", dace.float64, transient=True)
    state = sdfg.add_state(is_start_block=True)
    wcr = NAN_PROPAGATING_WCR[kind]
    state.add_mapped_tasklet(
        "fold",
        {"i": f"0:{N}"},
        {"v": dace.Memlet("values[i]")},
        "o = v",
        {"o": dace.Memlet("acc[0]", wcr=wcr)},
        external_edges=True,
    )
    after = sdfg.add_state_after(state)
    after.add_nedge(after.add_read("acc"), after.add_write("out"), dace.Memlet("acc[0]"))
    assert NormalizeWCR().seed_accumulator(sdfg, "acc", wcr, {state})
    out = np.zeros(1)
    sdfg(values=np.full(N, far), out=out)
    assert out[0] == far


if __name__ == "__main__":
    for tested in PROGRAMS:
        for canonical_form in (False, True):
            test_a_nan_is_the_result_as_in_numpy(tested, canonical_form)
        test_a_nan_is_the_result_on_the_gpu(tested)
    test_a_fold_that_keeps_a_nan_is_one_parallel_vector_loop()
    test_integers_keep_the_plain_reduction()
    test_the_operator_is_known_in_every_spelling()
    test_the_seed_of_a_nan_keeping_fold_is_an_infinity(dtypes.ReductionType.Max_Or_NaN)
    test_the_seed_of_a_nan_keeping_fold_is_an_infinity(dtypes.ReductionType.Min_Or_NaN)
