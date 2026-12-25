# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests that nested programs have the same meaning as Python functions, and that they are inlined."""

from collections.abc import Callable
from typing import Any

import numpy as np

import dace
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def _check(program: Callable[..., Any], expected: Callable[[np.ndarray], Any], callbacks: int = 0) -> None:
    """
    Compares the results of a program with another function.

    :param program: The program, which has an argument of type ``float64[8]``.
    :param expected: A function that returns the expected result, and changes its argument as the program should.
    :param callbacks: The expected number of callbacks.
    """
    compiled = dace.program(program)
    actual_argument, expected_argument = np.arange(1.0, 9.0), np.arange(1.0, 9.0)
    tree = compiled.to_schedule_tree(actual_argument)
    nodes = [node for node in tree.preorder_traversal() if isinstance(node, tn.PythonCallbackNode)]
    assert len(nodes) == callbacks

    actual, reference = compiled(actual_argument), expected(expected_argument)
    assert np.array_equal(actual_argument, expected_argument)
    assert (actual is None) == (reference is None)
    if reference is not None:
        actual, reference = [each if isinstance(each, tuple) else (each,) for each in (actual, reference)]
        assert len(actual) == len(reference)
        assert all(np.allclose(np.squeeze(a), b) for a, b in zip(actual, reference))


def test_parameter_with_name_of_loop_variable():
    """An argument that uses a symbol of the caller, for a parameter with the same name."""

    @dace.program
    def element(b, i):
        return b[i]

    def program(a: dace.float64[8]):
        result = 0.0
        for i in range(3):
            result = result * 10 + element(a, 2 * i) + element(a, i + 1)
        return result

    _check(program, lambda a: (a[0] + a[1]) * 100 + (a[2] + a[2]) * 10 + a[4] + a[3])


def test_parameter_with_name_of_map_parameter():

    @dace.program
    def element(b, i):
        return b[i]

    def program(a: dace.float64[8]):
        result = np.zeros(4)
        for i in dace.map[0:4]:
            result[i] = element(a, 2 * i)
        return result

    _check(program, lambda a: a[::2])


def test_loop_variable_with_name_of_argument():

    @dace.program
    def weighted_sum(b, i):
        result = 0.0
        for j in range(4):
            result = result + b[i] * j
        return result

    def program(a: dace.float64[8]):
        result = 0.0
        for j in range(3):
            result = result * 10 + weighted_sum(a, j)
        return result

    _check(program, lambda a: a[0] * 600 + a[1] * 60 + a[2] * 6)


def test_loops_with_the_same_variable():

    @dace.program
    def increment(b):
        for i in range(4):
            b[i] = b[i] + 1

    def program(a: dace.float64[8]):
        for i in range(3):
            increment(a)
        for i in range(2):
            for i in range(2):
                a[i + 4] += 1
        for i in range(2):
            for i in dace.map[0:2]:
                a[i + 6] = a[i + 6] + 1

    def expected(a):
        a += [3, 3, 3, 3, 2, 2, 2, 2]

    _check(program, expected)


def test_local_variable_with_name_of_loop_variable():

    @dace.program
    def write_third(b):
        i = 2
        b[i] = b[i] + 1

    def program(a: dace.float64[8]):
        for i in range(3):
            write_third(a)

    def expected(a):
        a[2] += 3

    _check(program, expected)


def test_assigned_parameter():
    """Assigning a parameter does not change the variable of the caller, and later uses see the new value."""

    @dace.program
    def fill(b, k):
        for _ in range(2):
            b[k] = 5
            k = k + 1

    @dace.program
    def next_value(x: dace.float64):
        x = x + 1
        return x

    @dace.program
    def next_array(x):
        x = x + 1
        x += 1
        return x

    def program(a: dace.float64[8]):
        fill(a, 1)
        for i in range(2):
            fill(a, 2 * i + 4)
        y = a[0]
        z = next_value(y)
        w = next_array(a)
        return y * 10 + z, w

    def expected(a):
        a[[1, 2, 4, 5, 6, 7]] = 5
        return a[0] * 11 + 1, a + 2

    _check(program, expected)


def test_nested_result_in_loop():

    @dace.program
    def double(x):
        return x * 2

    def program(a: dace.float64[8]):
        scalar = 1.0
        array = a
        for i in range(3):
            scalar = double(scalar)
            array = double(array)
        return scalar, array

    _check(program, lambda a: (8.0, a * 8))


@dace.program
def _call_later_function(b):
    return _later_function(b) + 1


def test_function_defined_later():

    def program(a: dace.float64[8]):
        return _call_later_function(a)

    _check(program, lambda a: a * 3 + 1)


@dace.program
def _later_function(b):
    return b * 3


def test_callback_calls_python_function():
    """A callback calls the original function of a program, which accepts any argument."""

    @dace.program
    def scale(x, factor):
        return x * factor["value"]

    def program(a: dace.float64[8]):
        b: dace.float64[4] = scale(a[2:6], {"value": 2})
        return b

    _check(program, lambda a: a[2:6] * 2, callbacks=1)


def test_callback_uses_symbol_of_caller():
    @dace.program
    def write(b, i):
        b[i] = float(str(i))

    def program(a: dace.float64[8]):
        for i in range(3):
            write(a, i + 1)
        for i in dace.map[4:6]:
            write(a, i)

    def expected(a):
        a[[1, 2, 3, 4, 5]] = [1, 2, 3, 4, 5]

    _check(program, expected, callbacks=2)


def test_return_in_loop():

    @dace.program
    def find(b, value):
        for i in range(8):
            if b[i] > value:
                return i
        return -1

    @dace.program
    def find_product(b, value):
        for i in range(8):
            j = 0
            while j < 8:
                if b[i] * b[j] > value:
                    return i, b[j]
                j += 1
        return 8, 0.0

    @dace.program
    def clear(b):
        for i in range(8):
            if b[i] > 3:
                return
            b[i] = 0
        b[0] = 100

    def program(a: dace.float64[8]):
        positions = 0
        for i in range(3):
            positions = positions * 10 + find(a, 4 * i)
        i, value = find_product(a, 20)
        clear(a)
        return positions, i, value

    def expected(a):
        a[:3] = 0
        return 0 * 100 + 4 * 10 - 1, 2, 7.0

    _check(program, expected)


def test_return_nested_tuple():

    @dace.program
    def two(b):
        return b[0] + 1, b[1]

    def program(a: dace.float64[8]):
        return two(a)

    _check(program, lambda a: (2.0, 2.0))


def test_return_none():

    @dace.program
    def write(b):
        ...
        b[0] = 9
        return None

    def program(a: dace.float64[8]):
        write(a)
        x = write(a)
        if x is None:
            a[1] = 50
        return None

    def expected(a):
        a[:2] = 9, 50

    _check(program, expected)


if __name__ == "__main__":
    test_parameter_with_name_of_loop_variable()
    test_parameter_with_name_of_map_parameter()
    test_loop_variable_with_name_of_argument()
    test_loops_with_the_same_variable()
    test_local_variable_with_name_of_loop_variable()
    test_assigned_parameter()
    test_nested_result_in_loop()
    test_function_defined_later()
    test_callback_calls_python_function()
    test_callback_uses_symbol_of_caller()
    test_return_in_loop()
    test_return_nested_tuple()
    test_return_none()
