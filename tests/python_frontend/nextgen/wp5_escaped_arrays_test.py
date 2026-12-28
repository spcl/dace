# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Python functions can keep arrays of the program: their memory stays valid after the program returns, and the function and
the program see each other's changes.
"""

import gc

import numpy as np
import pytest

import dace
from dace.dtypes import MemoryOwners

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
def total() -> float:
    return float(sum(each.sum() for each in KEPT))


@in_python
def fail():
    raise ValueError("fail")


def compare(program, *args):
    """Compares results, arguments, and kept arrays with CPython, after other arrays used the freed memory."""

    def run(function):
        KEPT.clear()
        copies = [each.copy() if isinstance(each, np.ndarray) else each for each in args]
        result = function(*copies)
        result = None if result is None else np.copy(result)
        after = [np.copy(each) for each in copies]
        del copies
        gc.collect()
        junk = [np.full(size, 7.0) for size in {each.size for each in KEPT} for _ in range(20)]
        kept = [np.copy(each) for each in KEPT]
        del junk
        return result, after, kept

    expected = run(program.f)
    for _ in range(2):
        result = run(program)
        if expected[0] is not None:
            np.testing.assert_allclose(np.ravel(result[0]), np.ravel(expected[0]))
        for some, others in zip(expected[1:], result[1:]):
            assert len(some) == len(others)
            for a, b in zip(some, others):
                np.testing.assert_allclose(b, a)


def test_local_array():
    @dace.program
    def program(n: dace.int64):
        B = np.ones(n)
        keep(B)
        return n

    compare(program, 100000)


def test_small_and_multidimensional():
    @dace.program
    def program(A: dace.float64[4, 5]):
        B = A * 2
        C = np.zeros((2, 3), dtype=np.float32)
        keep(B)
        keep(C)
        B[1, 2] = 4
        C[1, 1] = 3
        return total()

    compare(program, np.arange(20.0).reshape(4, 5))


def test_parts():
    @dace.program
    def program(A: dace.float64[1000], n: dace.int64):
        B = A * 2
        keep(B[n : n + 500])
        keep(B[::2])
        keep(A[5:])
        B[n + 1] = 50
        return total()

    compare(program, np.arange(1000.0), 4)


def test_returned_array():
    @dace.program
    def program(A: dace.float64[1000]):
        B = A * 2
        keep(B)
        keep(B[3:])
        return B

    compare(program, np.arange(1000.0))


def test_map():
    @dace.program
    def program(A: dace.float64[4]):
        for i in dace.map[0:4]:
            local = np.full(1000, i)
            keep(local)
            A[i] = local[3]

    KEPT.clear()
    A = np.zeros(4)
    program(A)
    junk = [np.full(1000, 7) for _ in range(20)]
    assert np.array_equal(A, np.arange(4))
    assert sorted(each.sum() for each in KEPT) == [0, 1000, 2000, 3000]
    del junk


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
        return B

    compare(program, np.arange(1000.0), 4)


def test_exception():
    @dace.program
    def program(A: dace.float64[1000]):
        B = A * 2
        keep(B)
        fail()
        B[0] = 5

    KEPT.clear()
    for _ in range(3):
        with pytest.raises(ValueError, match="fail"):
            program(np.arange(1000.0))
    junk = [np.full(1000, 7.0) for _ in range(20)]
    assert [each.sum() for each in KEPT] == [999000.0] * 3
    del junk


def test_persistent_lifetime():
    """Every call creates a new array, even if the program otherwise keeps its memory between calls."""

    @dace.program
    def program(A: dace.float64[1000]):
        B = A * 2
        keep(B)
        return B[1]

    sdfg = program.to_sdfg()
    for descriptor in sdfg.arrays.values():
        if descriptor.transient and descriptor.total_size == 1000:
            descriptor.lifetime = dace.AllocationLifetime.Persistent
    compiled = sdfg.compile()
    KEPT.clear()
    compiled(A=np.arange(1000.0))
    compiled(A=np.ones(1000))
    del compiled
    assert [each.sum() for each in KEPT] == [999000.0, 2000.0]


def test_other_arrays_belong_to_the_program():
    @dace.program
    def program(A: dace.float64[1000], n: dace.int64):
        B = np.zeros(n)
        C = np.zeros(n)
        for i in range(n):
            B[i] = A[n - i - 1] + B[i - 1]
            C[i] = B[i] + 1
        keep(C)
        return B[3]

    code = program.to_sdfg().generate_code()[0].clean_code
    assert code.count("python_arrays.allocate<") == code.count("python_arrays.release(") == 1


def test_memory_owners():
    owners = MemoryOwners()
    argument = np.zeros((10, 20))[::-1, ::2]
    owners[0] = (argument, None)
    address = owners.allocate(100)
    assert address % 64 == 0
    memory = owners.owner_of(address)
    assert owners.owner_of(address + 99) is memory and owners.owner_of(address + 100) is not memory
    assert owners.owner_of(argument.ctypes.data) is argument
    assert owners.owner_of(argument[-1, -1:].ctypes.data) is argument
    owners.release(address)
    assert owners.owner_of(address) is None
    owners.release(owners.allocate(0))


if __name__ == "__main__":
    pytest.main([__file__])
