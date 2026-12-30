# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests that values and types of results are the same as in NumPy 2."""

import numpy as np
import pytest

import dace
from dace import data, dtypes


def _check(function, *arguments: np.ndarray) -> None:
    """Compares a program with NumPy, for arguments with the types of the given arrays."""
    descriptors = [data.Array(dtypes.dtype_to_typeclass(array.dtype.type), array.shape) for array in arguments]
    function.__annotations__ = dict(zip(function.__code__.co_varnames, descriptors))
    expected = function(*(array.copy() for array in arguments))
    results = dace.program(function)(*(array.copy() for array in arguments))
    if not isinstance(expected, tuple):
        expected, results = (expected,), (results,)
    assert len(results) == len(expected)
    for result, value in zip(results, expected):
        assert result.dtype == value.dtype
        assert np.allclose(result, value)


def _values(dtype: type) -> np.ndarray:
    return np.array([[1, 2, 3], [5, 7, 11]], dtype)


@pytest.mark.parametrize("dtype", (np.int8, np.uint8, np.int32, np.int64, np.float32))
def test_operators_with_numbers(dtype):

    def numbers(a):
        return a * 2, a // 2, a**2, a % 2, 2 * a, a / 2, a + 1

    _check(numbers, _values(dtype))


@pytest.mark.parametrize("types", ((np.int8, np.uint8), (np.int32, np.uint32), (np.float32, np.int32)))
def test_operators_with_other_types(types):

    def operators(a, b):
        return a * b, a // b, a + b, a % b

    _check(operators, _values(types[0]), _values(types[1])[::-1].copy())


def test_integer_power():
    """Powers of integers are integers, which double precision could not represent, if the exponent is unsigned."""

    def power(a, b):
        return a**b, 3**b, np.power(a, b)

    exponents = np.array([[5, 4, 3], [2, 1, 0]], np.uint8)
    _check(power, _values(np.uint8), exponents)
    exponents[0, 2] = 39
    _check(lambda a, b: a**b, _values(np.int64), exponents)


@pytest.mark.parametrize("dtype", (np.int32, np.int64))
def test_power_of_unknown_sign(dtype):
    """As opposed to NumPy, the result has a floating-point type unless the exponent is known to be nonnegative."""

    @dace.program
    def power(a, b, n):
        return a**b, np.power(a, b), a**n, 2**b, n**n

    a, b = np.array([1, 2, 4], dtype), np.array([-1, 3, -2], dtype)
    results = power(a, b, dtype(-3))
    assert all(result.dtype == np.float64 for result in results)
    for result, expected in zip(results, (a ** b.astype(float), a ** b.astype(float), a**-3.0, 2.0**b, (-3.0) ** -3)):
        assert np.allclose(result, expected)


def test_negative_literal_power():
    """NumPy raises an error in this case."""

    @dace.program
    def inverse(a: dace.int32[4]):
        return a**-1

    assert np.allclose(inverse(np.array([1, 2, 4, 5], np.int32)), [1, 0.5, 0.25, 0.2])


def test_negative_unsigned_integer():

    def negative(a):
        return -a

    _check(negative, _values(np.uint8))


@pytest.mark.parametrize("dtype", (np.int8, np.uint8, np.int32, np.bool_, np.float32))
def test_reductions(dtype):

    def reductions(a):
        return np.sum(a, axis=0), a.sum(axis=1), np.mean(a, axis=0), a.mean(axis=1), np.add.accumulate(a)

    _check(reductions, _values(dtype))


def test_accumulate_order():
    """The previous result is the first operand."""

    def accumulate(a):
        return np.subtract.accumulate(a), np.add.accumulate(a, axis=1)

    _check(accumulate, _values(np.int64))


def test_sum_of_small_integers():
    """The sum does not fit the type of the values."""

    def total(a):
        return np.sum(a, axis=0), a.sum(axis=0), np.multiply.reduce(a)

    _check(total, np.full((5, 2), 100, np.int8))


@pytest.mark.parametrize("dtype", (np.int32, np.float32, np.bool_))
def test_logical_reductions(dtype):

    def logical(a):
        return np.any(a, axis=0), np.all(a, axis=0), a.any(axis=1), a.all(axis=1)

    _check(logical, np.array([[0, 2, 1], [0, 3, 0]], dtype))


def test_index_of_extremum():

    def indices(a):
        return np.argmax(a, axis=0), a.argmin(axis=1)

    _check(indices, _values(np.float32))


@pytest.mark.parametrize("dtype", (np.int8, np.int16, np.int32))
def test_functions_of_integers(dtype):

    def functions(a, b):
        return np.exp(a), np.arctan2(a, b), np.logaddexp(a, b), np.isfinite(a)

    _check(functions, _values(dtype), _values(dtype)[::-1].copy())


@pytest.mark.skipif(not dace.Config.get_bool("frontend", "use_nextgen"), reason="The classic frontend uses float64")
def test_number_in_variable():
    """A variable that refers to a Python number is the same as the number."""

    def scale(a):
        factor = 0.5
        product = factor * 3.0
        return a * factor, product + a

    _check(scale, _values(np.float32))

    def accumulate(a):
        total = 0.5
        for i in range(3):
            total = total + a[0, i]
        return a * total

    # The variable refers to a value of the array as well
    program = dace.program(accumulate)
    assert program.to_sdfg(_values(np.float32)).arrays["__return"].dtype == dace.float64


if __name__ == "__main__":
    for dtype in (np.int8, np.uint8, np.int32, np.int64, np.float32):
        test_operators_with_numbers(dtype)
    for types in ((np.int8, np.uint8), (np.int32, np.uint32), (np.float32, np.int32)):
        test_operators_with_other_types(types)
    for dtype in (np.uint8, np.int32, np.int64):
        test_integer_power(dtype)
    test_negative_literal_power()
    test_negative_unsigned_integer()
    for dtype in (np.int8, np.uint8, np.int32, np.bool_, np.float32):
        test_reductions(dtype)
    test_accumulate_order()
    test_sum_of_small_integers()
    for dtype in (np.int32, np.float32, np.bool_):
        test_logical_reductions(dtype)
    test_index_of_extremum()
    for dtype in (np.int8, np.int16, np.int32):
        test_functions_of_integers(dtype)
    if dace.Config.get_bool("frontend", "use_nextgen"):
        test_number_in_variable()
