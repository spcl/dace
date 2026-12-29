# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Python checks whether the result of a callback has its declared type, if this is a DaCe type. A value that does not fit is
an error, instead of an undefined value in the program. Other hints, such as ``int``, do not change the value.
"""

import numpy as np
import pytest

import dace
from dace import dtypes

VALUE = []


def in_python(function):
    """A decorator that DaCe does not know, so that the function runs in Python."""
    return function


@in_python
def as_int() -> dace.int64:
    return VALUE[0]


@in_python
def as_float() -> dace.float64:
    return VALUE[0]


@in_python
def as_bool() -> dace.bool_:
    return VALUE[0]


@in_python
def value():
    return VALUE[0]


@dace.program
def program_int():
    x = as_int()
    return x + 1


@dace.program
def program_float():
    x = as_float()
    return x + 1


@dace.program
def program_bool(A: dace.int64[2]):
    flag = as_bool()
    if flag:
        A[0] = 5


@dace.program
def program_array(A: dace.int64[3]):
    x: dace.int64[3] = value()
    A[:] = x


@pytest.mark.parametrize("program, result", [(program_int, 3), (program_int, np.int32(-4)), (program_int, True)])
def test_integer(program, result):
    VALUE[:] = [result]
    assert program() == result + 1


@pytest.mark.parametrize("result", [2.5, 2.0, None, "3", 2**70, 1j])
def test_not_an_integer(result):
    VALUE[:] = [result]
    with pytest.raises(TypeError, match="declares the type of the result as"):
        program_int()


@pytest.mark.parametrize("result", [3, 2.5, np.float32(1.5), np.int64(4), np.array([1.25]), float("inf")])
def test_float(result):
    VALUE[:] = [result]
    assert program_float() == float(np.asarray(result).item()) + 1


@pytest.mark.parametrize("result", [None, "3", 1j, np.complex64(1), np.ones(3)])
def test_not_a_float(result):
    VALUE[:] = [result]
    with pytest.raises(TypeError, match="declares the type of the result as"):
        program_float()


def test_bool():
    for result in (True, False, np.bool_(True), 0, 1):
        A = np.zeros(2, dtype=np.int64)
        VALUE[:] = [result]
        program_bool(A)
        assert A[0] == (5 if result else 0)
    for result in (None, 2, "a"):
        A = np.zeros(2, dtype=np.int64)
        VALUE[:] = [result]
        with pytest.raises(TypeError):
            program_bool(A)
        assert A[0] == 0


def test_array():
    A = np.zeros(3, dtype=np.int64)
    for result in (np.arange(3), [1, 2, 3], np.array([1.0, 2.0, 4.0]), np.arange(3, dtype=np.uint8)):
        VALUE[:] = [result]
        program_array(A)
        assert np.array_equal(A, result)
    A[:] = 7
    for result in (np.array([0.5, 1, 2]), np.array([np.nan, 1, 2]), np.array([1j, 1, 2]), ["a", "b", "c"]):
        VALUE[:] = [result]
        with pytest.raises(TypeError, match="declares the type of the result as"):
            program_array(A)
        assert np.array_equal(A, [7, 7, 7])


@in_python
def hinted_as_int(x) -> int:
    return x / 2


def test_python_hints_are_ignored():
    @dace.program
    def return_hint(a: dace.float64):
        y = hinted_as_int(a)
        return y + 0.0

    @dace.program
    def annotation(a: dace.float64):
        y: int = hinted_as_int(a)
        return y + 0.0

    @dace.program
    def declaration(a: dace.float64):
        y: int
        y = hinted_as_int(a)
        return y + 0.0

    for program in (return_hint, annotation, declaration):
        assert program(5.0) == program.f(5.0) == 2.5
        assert program(6.0) == program.f(6.0) == 3.0


def test_array_of_objects():
    """The array of the program does not contain any objects before the first assignment."""

    def helper(n):
        return list(range(n))

    @dace.program
    def program(A: dace.float64[4]):
        for i in range(3):
            a = helper(10)
            b = a[2:5]
            A[i] = b[1]

    for _ in range(3):
        A = np.zeros(4)
        program(A)
        assert np.array_equal(A, [3, 3, 3, 0])


def test_ranges():
    assert dtypes._checked_result(255, dace.uint8) == 255
    assert dtypes._checked_result(1e300, dace.float32) == 1e300  # Loses precision, as a declared type
    for number, dtype in ((256, dace.uint8), (-1, dace.uint64), (2**31, dace.int32)):
        with pytest.raises(TypeError):
            dtypes._checked_result(number, dtype)


if __name__ == "__main__":
    pytest.main([__file__])
