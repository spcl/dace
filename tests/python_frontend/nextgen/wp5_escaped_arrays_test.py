# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Python functions can keep arrays of the program while it runs, and the functions and the program see each other's changes.
"""

import numpy as np
import pytest

import dace

KEPT = []


def in_python(function):
    """A decorator that DaCe does not know, so that the function runs in Python."""
    return function


@in_python
def keep(array):
    KEPT.append(array)


@in_python
def change_kept():
    KEPT[0][1] = 50


@in_python
def total() -> dace.float64:
    return float(sum(each.sum() for each in KEPT))


def compare(program, *args):
    """Compares results and arguments with CPython. The program inspects the kept arrays while it runs."""

    def run(function):
        KEPT.clear()
        copies = [each.copy() if isinstance(each, np.ndarray) else each for each in args]
        result = np.copy(function(*copies))
        KEPT.clear()  # The arrays belong to the program, which may have freed them
        return [result, *copies]

    expected = run(program.f)
    for _ in range(2):
        for a, b in zip(expected, run(program)):
            np.testing.assert_allclose(np.ravel(b), np.ravel(a))


def test_nested_sdfg():
    @dace.program
    def inner(B: dace.float64[1000]):
        keep(B)
        B[0] = 5

    @dace.program
    def program(A: dace.float64[1000]):
        B = A * 2
        inner(B)
        B[1] = 9
        return total()

    compare(program, np.arange(1000.0))
    with dace.config.set_temporary("frontend", "function_call_regions", value=False):
        compare(program, np.arange(1000.0))


def test_later_callbacks_access_kept_arrays():
    @dace.program
    def program(A: dace.float64[1000]):
        B = A + 1
        keep(B)
        B[0] = 100
        before = total()
        change_kept()
        return before + B[1]

    compare(program, np.arange(1000.0))


def test_new_value():
    """A new value for a name does not change the array that Python kept."""

    @dace.program
    def program(A: dace.float64[1000], n: dace.int64):
        B = A * 2
        keep(B)
        B = A * 3
        if n > 1:
            keep(B)
            B = A * 4
        B[0] = 5
        return B[1] + total()

    compare(program, np.arange(1000.0), 4)


if __name__ == "__main__":
    pytest.main([__file__])
