# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Operations that are compiled have the results and exceptions of NumPy and CPython: indices, slices, broadcasting,
universal functions, and operators of Python numbers and NumPy scalars.
"""

import copy
import re
import warnings

import numpy as np
import pytest

import dace
from dace.transformation.interstate import LoopToMap

N, M = dace.symbol("N"), dace.symbol("M")


@pytest.fixture
def strict_python():
    """Runs a test in the mode in which a program checks values that are only known when it runs."""
    with dace.config.set_temporary("frontend", "strict_python", value=True):
        yield


def _run(function, args):
    try:
        return function(*args)
    except Exception as error:
        return error


def _assert_equal(actual, expected):
    if isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for each in zip(actual, expected):
            _assert_equal(*each)
        return
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.dtype == expected.dtype
    assert np.squeeze(actual).shape == np.squeeze(expected).shape
    np.testing.assert_allclose(np.squeeze(actual), np.squeeze(expected), rtol=1e-6)


def compare(function, *args, callbacks=0, reference=None):
    """
    Compares the result, exception and arguments of a program with those of Python.

    :param callbacks: The number of callbacks that the program needs.
    :param reference: A function with the results that the program must have, if they differ from those of Python.
    """
    expected_args, actual_args = copy.deepcopy(args), copy.deepcopy(args)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = _run(reference or function, expected_args)
    with (
        dace.config.set_temporary("frontend", "strict_fallback", value=True),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always")
        actual = _run(dace.program(function), actual_args)
    if isinstance(expected, Exception) or isinstance(actual, Exception):
        assert isinstance(expected, type(actual)), f"{actual!r} instead of {expected!r}"
    elif expected is not None:
        _assert_equal(actual, expected)
    for each in zip(actual_args, expected_args):
        _assert_equal(*each)
    messages = [str(each.message) for each in caught if "creating callback" in str(each.message)]
    assert len(messages) == callbacks, "\n".join(messages)


VALUES = np.arange(6.0)
REPEATED = np.array([1, 3, 3, 3, 5])


# Index arrays


def test_accumulation_with_repeated_indices():
    """
    An update through an index array counts every occurrence of an index, as ``numpy.add.at`` does. NumPy itself only
    applies the last update of an element. The value is computed before the first update.
    """

    def program(A, indices, v):
        A[indices] += 1.0
        A[indices] *= A[indices] + v
        A[[0, 0, -1, 5]] -= v[1:]

    def every_occurrence(A, indices, v):
        np.add.at(A, indices, 1.0)
        np.multiply.at(A, indices, A[indices] + v)
        np.subtract.at(A, [0, 0, -1, 5], v[1:])

    compare(program, np.zeros(6), REPEATED, np.arange(5.0), reference=every_occurrence)


def test_ordered_update_with_repeated_indices():
    """Operators whose result depends on the order of the updates are applied once to each element, as in NumPy."""

    def program(A, indices):
        A[indices] //= 2.0
        A[indices] **= 2

    compare(program, np.arange(6.0) + 9, REPEATED)


def test_scatter_with_repeated_indices():
    def program(A, indices, v):
        for _ in range(20):
            A[indices] = v
        A[[0, 0, 2]] = v[:3]

    large = np.zeros(20000, np.int64)
    large[1::2] = 1
    compare(program, np.zeros(6), REPEATED, np.arange(5.0))
    compare(program, np.zeros(6), large, np.arange(20000.0))


@pytest.mark.parametrize("name, is_sequential", [("repeated", True), ("unique", False), ("same_value", False)])
def test_schedule_of_scatter(name, is_sequential):
    def repeated(A: dace.float64[6], v: dace.float64[3]):
        A[[0, 1, -6]] = v

    def unique(A: dace.float64[6], v: dace.float64[3]):
        A[[0, 1, -1]] = v

    def same_value(A: dace.float64[6], v: dace.float64[3]):
        A[[0, 1, -6]] += v[0]

    sdfg = dace.program(locals()[name]).to_sdfg(simplify=False)
    maps = [node.map for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.MapEntry)]
    schedules = [each.schedule for each in maps if "scatter" in each.label]
    assert schedules == [dace.ScheduleType.Sequential if is_sequential else dace.ScheduleType.Default]


def test_index_array_on_axis_of_size_one():
    def program(A, columns):
        A[:, columns] += 1
        return A[:, columns], A[columns, columns]

    def every_occurrence(A, columns):
        np.add.at(A, (slice(None), columns), 1)  # Counts each of the three indices
        return A[:, columns], A[columns, columns]

    compare(program, np.arange(5.0).reshape(5, 1), np.zeros(3, np.int64), reference=every_occurrence)


def test_mask_of_one_axis():
    def program(A, mask, B):
        B[mask] = A[mask] * 2
        selected = A[mask]
        return selected.ndim, selected.sum()

    compare(program, VALUES.reshape(6, 1).copy(), VALUES > 2, np.zeros((6, 1)))
    with dace.config.set_temporary("frontend", "boolean_index_strategy", value="exact"):
        compare(program, VALUES.reshape(6, 1).copy(), VALUES > 2, np.zeros((6, 1)))


@pytest.mark.usefixtures("strict_python")
@pytest.mark.parametrize("count", [1, 2, 3])
def test_number_of_masked_values(count):
    def program(A, mask, v):
        A[mask] = v
        return 0

    values = VALUES.copy()
    expected = values.copy()
    if count == 3:  # The program modifies the array before it finds the error
        with pytest.raises(ValueError, match="boolean array indexing assignment"):
            dace.program(program)(values, VALUES > 3, np.ones(count))
    else:
        compare(program, expected, VALUES > 3, np.ones(count))


# Slices and indices


@pytest.mark.parametrize("bounds", [(2, 5), (0, 6), (-3, 6), (1, -2), (-5, -2), (3, 3)])
def test_bounds_of_slices(bounds):
    def program(A, n, m):
        return A[n:m], A[n:m:2]

    def backwards(A, n, m):
        return A[n:m:-1], A[n:m:-2]

    compare(program, VALUES, *bounds)
    if bounds in ((2, 5), (-5, -2)):
        compare(backwards, VALUES, *reversed(bounds))


def test_constant_bounds_of_slices():
    def program(A):
        return A[2:6], A[-6:3], A[6:].shape[0], A[4:2].shape[0]

    compare(program, VALUES)


def test_write_to_slice():
    def program(A, n):
        A[:n] = A[:n] * 2
        A[n:] += 1

    for n in (3, 6, 0, -2):
        compare(program, VALUES, n)


def test_bounds_are_not_checked():
    def program(A: dace.float64[N], B: dace.float64[20]):
        total = A[1:-1] + A[2:] * A[:-2]
        for i in range(0, 20, 5):
            total[0] += np.sum(B[i : i + 5])
        for i in range(1, A.shape[0] - 1):
            total[0] += np.sum(A[i - 1 : i + 2])
        return total

    def unknown(A: dace.float64[N], n: dace.int64, k: dace.int64):
        total = np.sum(A[:n])
        for i in range(0, 6, k):
            total += np.sum(A[i : i + k])
        return total

    for each in (program, unknown):
        sdfg = dace.program(each).to_sdfg(simplify=False)
        subsets = [str(edge.data.subset) for state in sdfg.states() for edge in state.edges()]
        assert not any("Min" in text or "Max" in text for text in subsets)
        assert any("pyindex" in text for text in subsets) == (each is unknown)
    compare(program, VALUES, np.arange(20.0))
    compare(unknown, VALUES, 4, 2)
    compare(unknown, VALUES, -1, 3)


def test_constant_index_out_of_range():
    def program(A, condition):
        if condition:
            A[6] = 1.0
        return A[5]

    compare(program, VALUES, False, callbacks=1)
    compare(program, VALUES, True, callbacks=1)


def test_condition_on_slice():
    def program(A):
        if A[1:3]:
            return 1
        return 0

    compare(program, VALUES, callbacks=1)


def test_split_returns_views():
    def program(A, B):
        first, second = np.split(A, 2)
        first[0] = 100
        second += 1
        parts = np.split(B, [1, 3], axis=1)
        parts[1][:] = 7
        rows = np.vsplit(B, 2)
        rows[1][0, 0] = 5
        A[1] = 50
        return first * 2, np.split(A + 1, 3)[1]

    compare(program, VALUES, np.arange(8.0).reshape(2, 4))


# Broadcasting


@pytest.mark.usefixtures("strict_python")
@pytest.mark.parametrize("sizes", [(6, 6), (6, 1), (1, 6), (6, 3), (1, 1)])
def test_symbolic_sizes(sizes):
    def program(A: dace.float64[N], B: dace.float64[M]):
        C = np.zeros((2, A.shape[0]))
        C[0] = A + 1
        return A[::-1] * B - B[::-1]

    compare(program, *(np.arange(1.0, size + 1) for size in sizes))


@pytest.mark.usefixtures("strict_python")
@pytest.mark.parametrize("sizes", [(6, 6), (6, 1), (1, 6), (6, 3)])
def test_target_with_symbolic_size(sizes):
    def program(A: dace.float64[N], B: dace.float64[M]):
        A[:] = B
        A += B

    compare(program, *(np.arange(1.0, size + 1) for size in sizes))


@pytest.mark.usefixtures("strict_python")
@pytest.mark.parametrize("bounds", [(3, 3), (3, 1), (3, 2), (-3, 3)])
def test_sizes_of_slices(bounds):
    def program(A, B, n, m):
        A[:n] = B[:m]
        return np.sum(A[:n] * B[:m])

    compare(program, VALUES, VALUES * 2, *bounds)


@pytest.mark.usefixtures("strict_python")
def test_check_in_nested_map():
    @dace.program
    def program(A: dace.float64[N], indices: dace.int64[4], size: dace.int64, out: dace.float64[4, 4]):
        for i in dace.map[0:4]:
            start = indices[i]
            for _ in dace.map[0:1]:
                out[i, :] = A[start : start + size]

    A, out = np.arange(10.0), np.zeros((4, 4))
    program(A, np.arange(4), 4, out)
    assert np.array_equal(out, np.arange(4)[:, None] + np.arange(4))
    with pytest.raises(ValueError, match="could not be broadcast"):
        program(A, np.arange(4), 3, out)


# Universal functions and library calls


def test_positional_output():
    def program(A, D, E):
        C = np.add(A, A, D)
        C[0] = 9
        E[1] = np.multiply(A, 3, D)
        return C

    compare(program, VALUES, np.zeros(6), np.zeros((2, 6)))


def test_output_of_other_type():
    def program(A, D):
        np.add(A, A, D)

    compare(program, VALUES, np.zeros(6, np.float32))
    compare(program, VALUES, np.zeros((3, 6)))
    compare(program, VALUES, np.zeros(6, np.int64), callbacks=1)
    compare(program, VALUES, np.zeros(1), callbacks=1)


def test_ufunc_methods():
    def program(A, B):
        C = np.full(6, -1.0)
        np.add(A, A, C, where=A > 2)
        return C, np.add.accumulate(A), np.add.accumulate(B, dtype=np.int64), np.multiply.outer(A, A[:2])

    compare(program, VALUES, np.full(4, 2**30, np.int32))


def test_type_of_ufunc():
    def program(A, B):
        return A.sum(dtype=np.uint8), np.add.reduce(A, dtype=np.float32), np.add(B, B, dtype=np.int64)

    compare(program, np.array([200, 100], np.uint8), np.full(2, 2**30, np.int32))


def test_masked_reduction():
    def program(A):
        return np.add.reduce(A, where=A > 2)

    compare(program, VALUES, callbacks=1)


def test_linear_algebra():
    def program(A, b):
        return np.linalg.solve(A, b), np.tensordot(A, A, axes=1)

    sdfg = dace.program(program).to_sdfg(np.eye(3), np.ones(3), simplify=False)
    solvers = [node for node, _ in sdfg.all_nodes_recursive() if type(node).__name__ == "Solve"]
    compare(program, np.eye(3) + 0.5, np.arange(3.0), callbacks=0 if solvers else 1)


# Python numbers and NumPy scalars


@pytest.mark.parametrize("operands", [(5, 0), (5.0, 0.0), (5, 0.0), (5, -3), (5.5, 2), (np.float64(5), np.float64(0))])
def test_division(operands):
    def divide(a, b):
        return a / b

    def floor(a, b):
        return a // b

    def modulo(a, b):
        return a % b

    with dace.config.set_temporary("frontend", "strict_python", value=True):
        for each in (divide, floor, modulo):
            compare(each, *operands)


def test_operator_with_none():
    """An operator with None raises the exception of Python when it runs, also if the code is not simplified."""

    @dace.program
    def program(A: dace.float64[3], value: float | None, apply: dace.bool_):
        if apply:
            return A * value
        return A + 1

    A = np.arange(3.0)
    sdfg = program.to_sdfg(A, None, True, simplify=False)
    np.testing.assert_array_equal(sdfg(A=A, apply=False), A + 1)
    with pytest.raises(TypeError, match=re.escape("unsupported operand type(s) for *: 'float' and 'NoneType'")):
        sdfg(A=A, apply=True)


def test_array_with_another_type():
    """A copy of an array with another element type converts the elements, also if the code is not simplified."""

    @dace.program
    def program(A: dace.float64[4]):
        B = np.array(A, dtype=np.int32)
        C = np.asarray(A, dtype=np.float32)
        return B, C

    A = np.arange(4.0) + 0.75
    B, C = program.to_sdfg(simplify=False)(A=A)
    assert B.dtype == np.int32 and C.dtype == np.float32
    np.testing.assert_array_equal(B, A.astype(np.int32))
    np.testing.assert_array_equal(C, A.astype(np.float32))


def test_result_of_function_with_another_type():
    """The integer that a function returns is converted to the type of the array, also if the code is not simplified."""

    def double(value):
        return value * 2

    @dace.program
    def program(A: dace.float64[4]):
        for i in range(4):
            A[i] = double(i)

    A = np.zeros(4)
    program.to_sdfg(simplify=False)(A=A)
    np.testing.assert_array_equal(A, [0.0, 2.0, 4.0, 6.0])


def test_masked_ufunc_into_returned_array():
    """The output of a ufunc with a mask can be the array that the program returns, also if the code is not simplified."""

    @dace.program
    def program(A: dace.float64[6]):
        C = np.full(6, -1.0)
        np.add(A, A, C, where=A > 2)
        return C, np.add.accumulate(A)

    A = np.arange(6.0)
    sdfg = program.to_sdfg(simplify=False)
    sdfg.validate()
    C, accumulated = sdfg(A=A)
    np.testing.assert_array_equal(C, [-1.0, -1.0, -1.0, 6.0, 8.0, 10.0])
    np.testing.assert_array_equal(accumulated, np.add.accumulate(A))


def test_division_by_zero_is_not_checked_by_default():
    """Without ``frontend.strict_python``, only a constant zero divisor raises an exception."""

    @dace.program
    def divide(a, b):
        return a / b

    @dace.program
    def constant(a):
        return a / 0

    assert np.isinf(divide(5.0, 0.0))
    assert divide(5.0, 2.0) == 2.5
    with pytest.raises(ZeroDivisionError):
        constant(5.0)


@pytest.mark.parametrize("strict", [False, True])
def test_loop_with_division_becomes_a_map(strict):
    """The check of a divisor is a branch that leaves the program, so that the loop stays a loop in the strict mode."""

    @dace.program
    def program(A: dace.float64[20], B: dace.float64[20], s, t):
        for i in range(A.shape[0]):
            A[i] = B[i] * (t / s)

    A, B = np.zeros(20), np.arange(20.0)
    with dace.config.set_temporary("frontend", "strict_python", value=strict):
        sdfg = program.to_sdfg(A, B, 4.0, 2.0, simplify=True)
        assert sdfg.apply_transformations_repeated(LoopToMap) == (0 if strict else 1)
        sdfg(A=A, B=B, s=4.0, t=2.0)
        assert np.allclose(A, B * 0.5)
        if strict:
            with pytest.raises(ZeroDivisionError):
                sdfg(A=A, B=B, s=0.0, t=2.0)


def test_division_of_numpy_integers_by_zero():
    def program(a, b, A):
        return a // b, a % b, A // A[0], A % A[0]

    compare(program, np.int64(5), np.int64(0), np.arange(3))


def test_division_in_inlined_program():
    @dace.program
    def divide(a, b):
        return a / b

    def program(a, b):
        return divide(a, b) + 1

    compare(program, 1.0, 2.0)
    with dace.config.set_temporary("frontend", "strict_python", value=True):
        compare(program, 1.0, 0.0)


def test_boolean_arithmetic():
    def program(a):
        t = a > 3
        return t + t + 1, t * 10, t * t, t + t

    def signs(a):
        t = a > 3
        return -t, ~t, t & t, t - t

    compare(program, 5)
    compare(program, np.int64(5))
    compare(program, VALUES)
    compare(signs, 5)


@pytest.mark.parametrize("dtype", [np.float32, np.int8])
def test_type_of_python_numbers(dtype):
    def program(A, a):
        total = A * 0
        for i in range(3):
            total = total + A * i
        return A * a, a + A, A * A.shape[0], total, np.add(A, a), np.maximum(a, A), A[1] * a

    compare(program, np.arange(4, dtype=dtype), 2)
    compare(program, np.arange(4, dtype=dtype), 2.5)
    compare(program, np.arange(4, dtype=dtype), np.float64(2.5))
    compare(program, np.arange(4, dtype=dtype), np.int64(2))


def test_type_of_argument_is_not_cached():
    @dace.program
    def program(a, b):
        return a / b

    with dace.config.set_temporary("frontend", "strict_python", value=True):
        with np.errstate(all="ignore"):
            assert np.isinf(program(np.float64(1), np.float64(0)))
        with pytest.raises(ZeroDivisionError):
            program(1.0, 0.0)


@pytest.mark.usefixtures("strict_python")
def test_integers_out_of_bounds():
    def literal(A):
        return A + 200

    def variable(A, n):
        return A + n

    def comparison(A):
        return A > 200, A == -1

    compare(literal, np.arange(3, dtype=np.int8), callbacks=1)
    compare(literal, np.arange(3, dtype=np.uint8))
    compare(variable, np.arange(3, dtype=np.int8), 200)
    compare(variable, np.arange(3, dtype=np.int8), 100)
    compare(comparison, np.arange(3, dtype=np.uint8))


def test_sizes_and_values_are_not_checked_by_default():
    """
    Without ``frontend.strict_python``, a program does not check sizes and values that are only known when it runs, so
    that it contains no branch that raises an exception. Errors that are known when it is compiled are still raised.
    """

    @dace.program
    def program(A: dace.float64[N], B: dace.float64[M], C: dace.int8[3], mask: dace.bool[N], n: dace.int64):
        A[mask] = B
        first, second = B
        return A * B + first + second, C + n

    @dace.program
    def constant(C: dace.int8[3]):
        return C + 200

    arguments = np.ones(4), np.ones(2), np.ones(3, np.int8), np.full(4, True), 5
    for strict in (False, True):
        with dace.config.set_temporary("frontend", "strict_python", value=strict):
            sdfg = program.to_sdfg(*arguments, simplify=False)
        raised = [text for text in sdfg.callback_sources.values() if "raise " in text]
        assert len(raised) > 3 if strict else not raised
    with pytest.raises(OverflowError):
        constant(np.ones(3, np.int8))


if __name__ == "__main__":
    pytest.main([__file__])
