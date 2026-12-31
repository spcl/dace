# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests for the callbacks that protect a program from values that a called function replaces.

A check is only necessary if Python code can run during the call. The programs in the first part must not have callbacks,
and those in the second part have the same shape but need them: without them, the result would be wrong.
"""

import numpy as np
import pytest

import dace
from tests.callback_report import generated_callbacks
from tests.python_frontend.sdfg_callback_replacement_test import apply_callback


class Holder:
    def __init__(self, value=1.0):
        self.array = np.full(4, value)
        self.other = np.full(4, 5.0)
        self.count = 0

    @property
    def current(self):
        return self.array

    def swap(self):
        self.array, self.other = self.other, self.array


FUNCTIONS = {}


def opaque():
    """Calls a function in a way that the analysis of called functions cannot follow."""
    return eval("FUNCTIONS['opaque']()")


def unknown_decorator(function):
    """Prevents DaCe from compiling a function."""
    return function


# Checks that are not necessary


def test_compiled_callee_with_unknown_argument():
    @dace.program
    def nested(array, factor):
        array[:] = array[:] * factor

    @dace.program
    def program(holders: dace.compiletime, factor):
        for holder in dace.unroll(holders):
            nested(holder.current, factor)

    holders = [Holder(1.0), Holder(2.0)]
    assert not generated_callbacks(program.to_sdfg(holders, 3.0, simplify=False))
    program(holders, 3.0)
    assert np.array_equal(holders[0].array, np.full(4, 3.0))
    assert np.array_equal(holders[1].array, np.full(4, 6.0))


def test_returned_call():
    """Nothing can check values after a ``return`` statement."""
    coefficients = np.array([3.0])

    @dace.program
    def scale(x):
        return 2 * x

    @dace.program
    def program(A: dace.float64[3]):
        return apply_callback(lambda x: scale(x) + coefficients[0], A)

    assert not generated_callbacks(program.to_sdfg(simplify=False))
    assert np.array_equal(program(np.arange(3.0)), 2 * np.arange(3.0) + 3)


def test_hints_of_dace_types():
    """The analysis knows that the operators of numbers and arrays run no Python code."""
    holder = Holder()
    holder.count = 2

    @dace.program
    def add(x: dace.float64, array: dace.float64[4]):
        return x + array[0]

    def call(x):
        return add(x, holder.array)

    @dace.program
    def program(A: dace.float64[4]):
        for i in range(4):
            A[i] = call(A[i]) + holder.count

    assert not generated_callbacks(program.to_sdfg(simplify=False))
    A = np.arange(4.0)
    program(A)
    assert np.array_equal(A, np.arange(4.0) + 3)


def test_check_in_the_callback_of_an_inlined_function():
    """The function is compiled, but its first and last statements run in Python together with the check."""
    holder = Holder()
    FUNCTIONS["opaque"] = lambda: None

    def inlined(A):
        opaque()
        A += 1
        opaque()

    @dace.program
    def program(A: dace.float64[4]):
        inlined(A)
        A += holder.array

    assert len(generated_callbacks(program.to_sdfg(simplify=False))) == 2
    A = np.zeros(4)
    program(A)
    assert np.array_equal(A, np.full(4, 2.0))
    FUNCTIONS["opaque"] = holder.swap
    program(A)  # The second call restores the array
    assert np.array_equal(A, np.full(4, 4.0))
    calls = iter([holder.swap, lambda: None])
    FUNCTIONS["opaque"] = lambda: next(calls)()
    with pytest.raises(RuntimeError, match="assigned"):
        program(A)


# Checks and callbacks that are necessary


def test_compiled_callee_with_callback():
    """The same program as in the first test, but the compiled function runs Python code that replaces the array."""
    holder = Holder(1.0)
    FUNCTIONS["opaque"] = holder.swap

    @dace.program
    def nested(array):
        opaque()
        array[:] = array[:] * 2

    @dace.program
    def program(A: dace.float64[4]):
        nested(holder.current)
        A += holder.array

    with pytest.raises(RuntimeError, match="assigned"):
        program(np.zeros(4))


def test_callback_after_compiled_callee():
    """Only the check of the call without Python code is removed."""
    holder = Holder(1.0)
    FUNCTIONS["opaque"] = holder.swap

    @dace.program
    def nested(array):
        array[:] = array[:] * 2

    @dace.program
    def program(A: dace.float64[4]):
        nested(holder.current)
        A += holder.array
        opaque()
        A += holder.array

    with pytest.raises(RuntimeError, match="assigned"):
        program(np.zeros(4))


@pytest.mark.parametrize("replaces", (False, True))
def test_condition_of_loop(replaces):
    """The condition runs several times, and each time needs its own check."""
    holder = Holder()

    def advance():
        holder.count += 1
        if replaces and holder.count == 2:
            holder.swap()
        return holder.count < 6

    FUNCTIONS["opaque"] = advance

    @dace.program
    def program(A: dace.float64[4]):
        while opaque():
            if A[0] == 1:
                A += 1
                continue
            A += holder.array
            if A[0] > 4:
                break

    if replaces:
        with pytest.raises(RuntimeError, match="assigned"):
            program(np.zeros(4))
        return
    results = []
    for function in (program, program.f):
        holder.count = 0
        A = np.zeros(4)
        function(A)
        results.append((A, holder.count))
    assert np.array_equal(results[0][0], results[1][0])
    assert results[0][1] == results[1][1]


def test_iterable_of_loop():
    holder = Holder()
    FUNCTIONS["opaque"] = lambda: 3

    @dace.program
    def program(A: dace.float64[4]):
        for _ in range(opaque()):
            A += holder.array

    A = np.zeros(4)
    program(A)
    assert np.array_equal(A, np.full(4, 3.0))


def test_assigned_attribute_is_the_same_object():
    """Copying the elements instead of assigning the attribute would be visible after the program."""
    holder = Holder()
    previous = holder.array

    @dace.program
    def program(A: dace.float64[4], out: dace.float64[4]):
        holder.array = A
        out[:] = holder.array

    A, out = np.arange(4.0), np.zeros(4)
    program(A, out)
    assert np.array_equal(out, A)
    assert np.array_equal(previous, np.ones(4))
    A[0] = 10
    assert holder.array[0] == 10


def test_swapped_attributes_are_the_same_objects():
    holder = Holder()
    first, second = holder.array, holder.other

    @dace.program
    def program(out: dace.float64[4]):
        holder.swap()
        out[:] = holder.array * 2.0

    out = np.zeros(4)
    program(out)
    assert np.array_equal(out, np.full(4, 10.0))
    assert holder.array is second and holder.other is first


def test_unpacked_result_with_python_hints():
    """Python hints of local variables do not convert the values that a function returns."""

    @unknown_decorator
    def next_value(values):
        try:
            return next(values), False
        except StopIteration:
            return 0, True

    @dace.program
    def program(A: dace.float64[4]):
        values = iter([0.5, 1.5])
        for i in range(4):
            value: int = 0
            stop: bool = True
            value, stop = next_value(values)
            if stop:
                break
            A[i] = value

    A = np.zeros(4)
    program(A)
    assert np.array_equal(A, [0.5, 1.5, 0, 0])


def test_unused_result_can_raise():
    """If LAPACK is missing, the function runs in Python, also if nothing uses the result."""

    @dace.program
    def program(A: dace.float64[2, 2], b: dace.float64[2]):
        x = np.linalg.solve(A, b)
        return np.linalg.eigvalsh(A)

    if not generated_callbacks(program.to_sdfg(simplify=False))[0].count("numpy.linalg.solve"):
        pytest.skip("LAPACK is installed, so that the call is compiled")
    with pytest.raises(np.linalg.LinAlgError):
        program(np.zeros((2, 2)), np.ones(2))
