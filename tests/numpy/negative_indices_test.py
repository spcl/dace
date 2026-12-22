# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
import copy
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import dace

N = dace.symbol("N")
M = dace.symbol("M")

nextgen_only = pytest.mark.skipif(
    not dace.Config.get_bool("frontend", "use_nextgen"), reason="Not supported by the classic frontend"
)


def check_runtime_indices(function: Callable, *arguments: Any) -> str:
    """
    Compares a function that uses indices of unknown sign with Python.

    :param function: The function, which is not a DaCe program yet.
    :param arguments: The arguments. The function may modify them.
    :return: The generated code.
    """
    expected_arguments = copy.deepcopy(arguments)
    expected = function(*expected_arguments)
    with dace.config.set_temporary("frontend", "runtime_negative_indices", value=True):
        sdfg = dace.program(function).to_sdfg()
    code = sdfg.generate_code()[0].clean_code
    results = copy.deepcopy(arguments)
    sizes = {name: size for name, size in zip(("N", "M"), arguments[0].shape) if name in sdfg.free_symbols}
    result = sdfg(**dict(zip(sdfg.arg_names, results)), **sizes)
    for actual, reference in zip(results, expected_arguments):
        assert np.array_equal(actual, reference)
    if expected is not None:
        assert np.array_equal(np.ravel(result), np.ravel(expected))
    return code


@dace.program
def negative_index(A: dace.int64[10]):
    return A[-2]


def test_negative_index():
    A = np.random.randint(0, 100, size=10, dtype=np.int64)
    out = negative_index(A)
    assert out[0] == A[-2]


@dace.program
def runtime_negative_index(A: dace.int64[10], i: dace.int64):
    return A[i]


@nextgen_only
def test_runtime_negative_index():
    A = np.random.randint(0, 100, size=10, dtype=np.int64)

    with dace.config.set_temporary("frontend", "runtime_negative_indices", value=True):
        sdfg = runtime_negative_index.to_sdfg(A, np.int64(-2), simplify=False)
        code = sdfg.generate_code()[0].clean_code
        out = sdfg(A=A, i=np.int64(-2))

    # The wraparound has to reach generated code, in whichever shape the read
    # lowered to: ``py_mod`` on the subset of a promoted index symbol, or the
    # conditional a tasklet carries when the read lowers as indirection.
    assert "py_mod(" in code or "< 0) ? " in code
    assert out[0] == A[-2]


@dace.program
def nested_negative_index(A: dace.int64[10]):
    out = np.ndarray([2], dtype=np.int64)
    for i in dace.map[0:2]:
        out[i] = A[-1]
    return out


def test_nested_negative_index():
    A = np.random.randint(0, 100, size=10, dtype=np.int64)
    out = nested_negative_index(A)
    assert out[0] == A[-1]
    assert out[1] == A[-1]


@dace.program
def negative_range(A: dace.int64[10]):
    return A[-5:-1]


def test_negative_range():
    A = np.random.randint(0, 100, size=10, dtype=np.int64)
    out = negative_range(A)
    assert np.array_equal(out, A[-5:-1])


@dace.program
def nested_negative_range(A: dace.int64[10]):
    out = np.ndarray([10], dtype=np.int64)
    for i in dace.map[0:2]:
        out[i * 5 : i * 5 + 5] = A[-6:-1]
    return out


def test_nested_negative_range():
    A = np.random.randint(0, 100, size=10, dtype=np.int64)
    out = nested_negative_range(A)
    assert np.array_equal(out[:5], A[-6:-1])
    assert np.array_equal(out[5:], A[-6:-1])


@dace.program
def runtime_nested_negative_range(A: dace.int64[10], offset: dace.int64, offset2: dace.int64):
    out = np.ndarray([10], dtype=np.int64)
    for i in dace.map[0:2]:
        out[i * 5 : i * 5 + 5] = np.sum(A[offset:offset2])
    return out


def test_runtime_nested_negative_range():
    A = np.random.randint(0, 100, size=10, dtype=np.int64)

    with dace.config.set_temporary("frontend", "runtime_negative_indices", value=True):
        sdfg = runtime_nested_negative_range.to_sdfg(A, np.int64(-6), np.int64(-1), simplify=False)
        runtime_code = sdfg.generate_code()[0].clean_code
        out = sdfg(A=A, offset=np.int64(-6), offset2=np.int64(-1))

    expected = np.full(5, np.sum(A[-6:-1]), dtype=np.int64)
    assert "py_mod(" not in runtime_code.split("reduce_1_1_6", 1)[-1]
    assert np.array_equal(out[:5], expected)
    assert np.array_equal(out[5:], expected)


@dace.program
def jacobi_2d(A: dace.float64[10, 10], B: dace.float64[10, 10]):
    for t in range(1, 10):
        B[1:-1, 1:-1] = 0.2 * (A[1:-1, 1:-1] + A[1:-1, :-2] + A[1:-1, 2:] + A[2:, 1:-1] + A[:-2, 1:-1])
        A[1:-1, 1:-1] = 0.2 * (B[1:-1, 1:-1] + B[1:-1, :-2] + B[1:-1, 2:] + B[2:, 1:-1] + B[:-2, 1:-1])


def test_jacobi_2d():
    A = np.ones([10, 10], dtype=np.float64)
    B = np.ones([10, 10], dtype=np.float64)
    Ar = np.ones([10, 10], dtype=np.float64)
    Br = np.ones([10, 10], dtype=np.float64)
    jacobi_2d(A, B)
    for t in range(1, 10):
        Br[1:-1, 1:-1] = 0.2 * (Ar[1:-1, 1:-1] + Ar[1:-1, :-2] + Ar[1:-1, 2:] + Ar[2:, 1:-1] + Ar[:-2, 1:-1])
        Ar[1:-1, 1:-1] = 0.2 * (Br[1:-1, 1:-1] + Br[1:-1, :-2] + Br[1:-1, 2:] + Br[2:, 1:-1] + Br[:-2, 1:-1])
    assert np.allclose(A, Ar)
    assert np.allclose(B, Br)


@nextgen_only
def test_runtime_scalar_index():
    def write(a: dace.float64[N], i: dace.int64):
        a[i] = 100

    def accumulate(a: dace.float64[N], i: dace.int64):
        a[-i] += 5
        a[i - 3] = a[i - 4] + 1

    def two_dimensions(a: dace.float64[N, M], i: dace.int64, j: dace.int64):
        a[i, j] = a[j, i] + 1
        a[i - 1] = a[i]
        a[:, j - 1] += a[:, i]

    values = np.arange(10.0)
    check_runtime_indices(write, values, -1)
    check_runtime_indices(write, values, 3)
    check_runtime_indices(accumulate, values, 2)
    check_runtime_indices(two_dimensions, np.arange(30.0).reshape(5, 6).copy(), -1, -2)


@nextgen_only
def test_runtime_index_from_data():
    def write(a: dace.int64[N]):
        a[a[0]] = 100

    def accumulate(a: dace.int64[N]):
        a[a[0]] += a[a[2] - 1]

    def computed(a: dace.int64[N]):
        k = a[0] - 1
        a[k] = a[a[1] - 5]

    def loop(a: dace.float64[N, M], indices: dace.int64[4]):
        for i in range(4):
            a[indices[i], i - 2] = a[i, indices[i]] + 2

    def parallel(a: dace.float64[N], indices: dace.int64[4], b: dace.float64[N]):
        for i in dace.map[0:4]:
            b[indices[i]] = a[indices[i] - 1]

    indices = np.array([-1, 3, -4, 2], dtype=np.int64)
    values = np.arange(10.0)
    for function in (write, accumulate, computed):
        check_runtime_indices(function, np.array([-1, 3, -4, 2, -2, 0, 1, -3], dtype=np.int64))
    check_runtime_indices(loop, np.arange(30.0).reshape(5, 6).copy(), indices)
    check_runtime_indices(parallel, values, indices, np.zeros(10))


@nextgen_only
def test_runtime_index_in_condition():
    def branch(a: dace.float64[N], i: dace.int64, indices: dace.int64[4]):
        if a[i] > 5 and a[indices[0] - 1] > 5:
            a[i - 1] = 0

    def loop(a: dace.float64[N], i: dace.int64):
        while a[i] > 5:
            a[i] -= 1

    values = np.arange(10.0)
    check_runtime_indices(branch, values, -1, np.array([-1, 3, -4, 2], dtype=np.int64))
    check_runtime_indices(loop, values, -1)


@nextgen_only
def test_runtime_index_in_tasklet():
    def program(a: dace.float64[N], i: dace.int64, indices: dace.int64[4], b: dace.float64[N]):
        with dace.tasklet:
            value << a[i]
            result >> b[i]
            result = value + 1
        for j in dace.map[1:4]:
            with dace.tasklet:
                value << a[indices[j]]
                result >> b[indices[j]]
                result = value + 1

    values = np.arange(10.0)
    results = np.zeros(10)
    with dace.config.set_temporary("frontend", "runtime_negative_indices", value=True):
        dace.program(program)(values, -1, np.array([0, 3, -4, 2], dtype=np.int64), results)
    expected = np.zeros(10)
    expected[[-1, 3, -4, 2]] = values[[-1, 3, -4, 2]] + 1
    assert np.array_equal(results, expected)


@nextgen_only
def test_runtime_slice_bounds():
    def write(a: dace.float64[N], k: dace.int64):
        a[-k:] = 5
        a[:-k] += a[k:]

    def read(a: dace.float64[N], k: dace.int64):
        return np.sum(a[-k:]) + 2 * np.sum(a[:-k]) + 3 * np.sum(a[k:])

    def loop(a: dace.float64[N]):
        for i in range(1, 3):
            a[-i - 2 : -i] += 1

    values = np.arange(10.0)
    for function in (write, read):
        check_runtime_indices(function, values, 3)
    check_runtime_indices(loop, values)


@nextgen_only
def test_runtime_index_loop_variable():
    def negative(a: dace.float64[N], b: dace.float64[N]):
        for i in range(-2, 0):
            a[i] = i
        for i in range(2, -3, -1):
            a[i] += i
        for i in dace.map[1:4]:
            b[-i] = i

    def previous(a: dace.float64[N], b: dace.float64[N], k: dace.int64):
        for i in range(a.shape[0]):
            b[i] = a[i] - a[i - 1]
        for i in dace.map[0 : a.shape[0]]:
            b[i - k] += a[i - k]

    def reassigned(a: dace.float64[N]):
        for i in range(3):
            i = i - 5
            a[i] = i

    def after_loop(a: dace.float64[N]):
        for i in range(4, -1, -1):
            a[i] = i + 0.5
        a[i - 1] = 50

    values = np.arange(10.0)
    check_runtime_indices(negative, values, np.zeros(10))
    check_runtime_indices(previous, values, np.zeros(10), 3)
    check_runtime_indices(reassigned, values)
    check_runtime_indices(after_loop, values)


def wrapped_subsets(function: Callable) -> list[str]:
    """
    Finds the indices that the frontend adjusts at run time.

    :param function: The function, which is not a DaCe program yet.
    :return: The subsets with such indices.
    """
    with dace.config.set_temporary("frontend", "runtime_negative_indices", value=True):
        sdfg = dace.program(function).to_sdfg(simplify=False)
    states = [state for each in sdfg.all_sdfgs_recursive() for state in each.states()]
    edges = [edge for state in states for edge in state.edges() if not edge.data.is_empty()]
    subsets = [str(edge.data.subset) for edge in edges]
    return [subset for subset in subsets if "pyindex" in subset or "IfExpr" in subset]


@nextgen_only
def test_nonnegative_indices_are_unchanged():
    def loops(a: dace.float64[N, M], n: dace.int64):
        for i in range(1, N):
            for j in range(i + 1):
                a[i - 1, i - j] = a[N - 1 - i, 2 * j]
            for j in range(M - 1, -1, -1):
                a[i, j] = a[(i + j) // 2, (i * j) % M]
        for i in range(n):
            a[i, i + 1] = 0

    def maps(a: dace.float64[N, M], b: dace.float64[N * M]):
        for i, j in dace.map[1:N, 0:M]:
            a[N - i, j] = b[i * M + j]

    def slices(a: dace.float64[N, M], b: dace.float64[N + 1]):
        b[N] = b[0]
        for i in range(1, N - 1):
            a[i, 1 : M - 1] = a[i - 1, 1 : M - 1]
            b[0 : N - 2] = b[2:N]
            k = i + 1
            a[k, 0:k] = a[k - 2, i - 1]

    for function in (loops, maps, slices):
        assert wrapped_subsets(function) == []


@nextgen_only
def test_possibly_negative_indices():
    def argument(a: dace.float64[N], b: dace.float64[N], k: dace.int64):
        for i in range(N):
            b[i] = a[i - k]

    def bounds(a: dace.float64[N], b: dace.float64[N], k: dace.int64):
        for i in range(k, N):
            b[i] = 0

    def previous(a: dace.float64[N], b: dace.float64[N]):
        for i in range(N):
            b[i] = a[i - 1]

    def small_array(a: dace.float64[N]):
        a[N - 2] = 1

    def nested(a: dace.float64[N], b: dace.float64[N]):
        for i in range(N):
            for j in range(i + 1):
                b[i] += a[i - 2 * j]

    for function in (argument, bounds, previous, small_array, nested):
        assert wrapped_subsets(function), function.__name__


@nextgen_only
def test_indices_known_from_conditions():
    def guarded(a: dace.float64[N], b: dace.float64[N], k: dace.int64):
        for i in range(len(a)):
            if i > 0 and i != 5:
                b[i] = a[i - 1]
            if i < 2:
                continue
            b[i] += a[i - 2]
        if k >= 0:
            a[k] = 1

    def otherwise(a: dace.float64[N], b: dace.float64[N]):
        for i in range(N):
            if i == 0:
                b[i] = 0
            else:
                b[i] = a[i - 1]

    def halves(a: dace.float64[N], b: dace.float64[N]):
        for i in range(len(a) // 2):
            b[i] = a[len(a) - 1 - i]

    def blocks(a: dace.float64[N]):
        for i in range(0, N, 4):
            for j in range(i, min(i + 4, N)):
                a[j] = i

    def always_negative(a: dace.float64[N], k: dace.int64):
        if k < 0:
            a[k] = 1

    for function in (guarded, otherwise, halves, blocks, always_negative):
        assert wrapped_subsets(function) == [], function.__name__
    values = np.random.rand(10)
    for k in (-3, 0, 4):
        check_runtime_indices(guarded, values, np.zeros(10), k)
        check_runtime_indices(always_negative, values, k)
    check_runtime_indices(halves, values, np.zeros(10))


@nextgen_only
def test_conditions_that_say_too_little():
    def changed(a: dace.float64[N], k: dace.int64):
        if k >= 0:
            k = k - 5
            a[k] = 1

    def changed_in_loop(a: dace.float64[N], k: dace.int64):
        if k >= 0:
            for i in range(3):
                a[k] = 1
                k = k - 1

    def after_branch(a: dace.float64[N], k: dace.int64):
        if k >= 0:
            a[0] = 1
        a[k] = 1

    def either(a: dace.float64[N], k: dace.int64):
        if k >= 0 or a[0] > 0:
            a[k] = 1

    def not_equal(a: dace.float64[N], k: dace.int64):
        if k != 0:
            a[k - 1] = 1

    for function in (changed, changed_in_loop, after_branch, either, not_equal):
        for k in (-3, -1, 0, 1, 2):
            check_runtime_indices(function, np.random.rand(10), k)


@nextgen_only
def test_indices_known_from_assertions():
    def assertion(a: dace.float64[N]):
        assert N > 7
        for k in range(N - 1, N):
            a[k - 1] = 1

    def weak_assertion(a: dace.float64[N]):
        assert N > 0
        for k in range(N - 1, N):
            a[k - 1] = 1

    def conditional_assertion(a: dace.float64[N], b: dace.bool):
        if b:
            assert N > 7
        for k in range(N - 1, N):
            a[k - 1] = 1

    assert wrapped_subsets(assertion) == []
    assert wrapped_subsets(weak_assertion)
    assert wrapped_subsets(conditional_assertion)

    program = dace.program(assertion)
    values = np.zeros(8)
    program(values)
    assert np.array_equal(values, [0, 0, 0, 0, 0, 0, 1, 0])
    with pytest.raises(AssertionError):
        program(np.zeros(7))


if __name__ == "__main__":
    test_negative_index()
    if dace.Config.get_bool("frontend", "use_nextgen"):
        test_runtime_negative_index()
    test_nested_negative_index()
    test_negative_range()
    test_nested_negative_range()
    test_jacobi_2d()
    if dace.Config.get_bool("frontend", "use_nextgen"):
        test_runtime_scalar_index()
        test_runtime_index_from_data()
        test_runtime_index_in_condition()
        test_runtime_index_in_tasklet()
        test_runtime_slice_bounds()
        test_runtime_index_loop_variable()
        test_nonnegative_indices_are_unchanged()
        test_possibly_negative_indices()
        test_indices_known_from_conditions()
        test_conditions_that_say_too_little()
        test_indices_known_from_assertions()
