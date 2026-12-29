# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
An exception in a callback, or a ``raise`` statement, ends the program at this point: everything that the program wrote
before is visible, and nothing is written afterwards.
"""

import numpy as np
import pytest

import dace

LOG = []


def in_python(function):
    """A decorator that DaCe does not know, so that the function runs in Python."""
    return function


@in_python
def fails_at(value, limit: int) -> int:
    LOG.append(int(value))
    if value >= limit:
        raise ValueError(f"at {value}")
    return int(value) + 1


def compare(program, *args):
    """Runs a program twice and compares arguments, exceptions, and calls with CPython."""

    def run(function):
        LOG.clear()
        copies = [each.copy() if isinstance(each, np.ndarray) else each for each in args]
        with pytest.raises(ValueError) as error:
            function(*copies)
        return copies, str(error.value), list(LOG)

    expected = run(program.f)
    for _ in range(2):
        result = run(program)
        for a, b in zip(expected[0], result[0]):
            np.testing.assert_array_equal(b, a)
        assert result[1:] == expected[1:]


def test_condition_of_callback():
    @dace.program
    def program(A: dace.float64[10]):
        i = 0
        while i < 5:
            i = fails_at(i, 3)
            A[i] += 1.0
        A[0] = -1.0

    compare(program, np.arange(10.0))


def test_result_is_not_written():
    @dace.program
    def program(A: dace.int64[10]):
        for i in range(10):
            A[i] = fails_at(i, 4)
        A[9] = 100

    compare(program, np.full(10, 7))


def test_writes_before_and_after():
    @dace.program
    def program(A: dace.float64[10], B: dace.float64[10]):
        A[:] = 1.0
        B[2] = 3.0
        fails_at(5, 1)
        A[:] = 2.0
        B[:] = A + 1

    compare(program, np.arange(10.0), np.arange(10.0))


def test_local_arrays_in_loop():
    """The jump deallocates the arrays of the loops that it leaves."""

    @dace.program
    def program(A: dace.float64[20], n: dace.int64):
        for i in range(n):
            local = np.zeros(i + 2)
            local[:] = A[: i + 2] + i
            for j in range(3):
                other = local * j
                A[j] += np.sum(other)
                fails_at(i * 3 + j, 7)
                A[j] += 1
            A[i + 5] = local[1]

    compare(program, np.arange(20.0), 6)


def test_nested_program():
    @dace.program
    def inner(A: dace.float64[10], k: dace.int64):
        T = A * 2
        for j in range(3):
            fails_at(k + j, 3)
            T += 1
        A[k] = T[0]

    @dace.program
    def program(A: dace.float64[10]):
        for k in range(4):
            inner(A, k)
            A[5 + k] = 9
        A[0] = -1

    compare(program, np.arange(10.0))
    with dace.config.set_temporary("frontend", "function_call_regions", value=False):
        compare(program, np.arange(10.0))


def test_native_raise_in_inlined_function():
    def check(value):
        if value > 3:
            raise ValueError("%d is too large" % value)
        return value * 2

    @dace.program
    def program(A: dace.float64[10]):
        for i in range(10):
            A[i] = check(i)
        A[0] = 5

    compare(program, np.arange(10.0))


@pytest.mark.parametrize("native", [False, True])
def test_map(native):
    """The iteration that fails and the code after the map do not run any further."""

    @dace.program
    def callback(A: dace.float64[64], B: dace.float64[64]):
        for i in dace.map[0:64]:
            B[i] = 1
            local = np.full(3, i)
            fails_at(local[0], 63)
            A[i] = i + 1
        A[0] = -1

    @dace.program
    def raising(A: dace.float64[64], B: dace.float64[64]):
        for i in dace.map[0:64]:
            B[i] = 1
            if i == 63:
                raise ValueError("last")
            A[i] = i + 1
        A[0] = -1

    program = raising if native else callback
    A, B = np.zeros(64), np.zeros(64)
    with pytest.raises(ValueError):
        program(A, B)
    assert A[63] == 0 and B[63] in (0, 1) and A[0] in (0, 1)
    assert set((A - np.arange(1, 65))[A != 0]) <= {0}


def test_classic_frontend():
    with dace.config.set_temporary("frontend", "use_nextgen", value=False):

        @dace.program
        def program(A: dace.float64[10]):
            for i in range(6):
                A[i] = -1
                fails_at(i, 3)
            A[9] = 5

        compare(program, np.arange(10.0))


def test_no_check_without_callbacks():
    @dace.program
    def program(A: dace.float64[10]):
        for i in dace.map[0:10]:
            A[i] += 1

    assert "ProgramException" not in program.to_sdfg().generate_code()[0].clean_code


if __name__ == "__main__":
    test_condition_of_callback()
    test_result_is_not_written()
    test_writes_before_and_after()
    test_local_arrays_in_loop()
    test_nested_program()
    test_native_raise_in_inlined_function()
    test_map(False)
    test_map(True)
    test_classic_frontend()
    test_no_check_without_callbacks()
