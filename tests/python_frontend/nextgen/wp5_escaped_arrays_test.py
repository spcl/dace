# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Python functions can keep arrays of the program: their memory stays valid after the program returns, and the function and
the program see each other's changes. The program allocates and frees the memory, unless Python uses it for longer.
"""

import gc
import weakref

import numpy as np
import pytest

import dace
from dace.dtypes import ArrayHandle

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


@in_python
def fail():
    raise ValueError("fail")


HANDLES = []


@in_python
def look(array) -> dace.float64:
    HANDLES.append(weakref.ref(array.base.owner))
    return float(array[1])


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


@pytest.fixture
def freed(monkeypatch):
    """The addresses that handles free. The program frees all other arrays itself."""
    result = []
    original = ArrayHandle.__del__

    def free(handle):
        result.append(handle.address)
        original(handle)

    monkeypatch.setattr(ArrayHandle, "__del__", free)
    return result


def test_memory_is_released(freed):
    @dace.program
    def not_kept(A: dace.float64[1000]):
        B = A * 2
        return look(B) + look(B)

    @dace.program
    def is_kept(A: dace.float64[1000]):
        B = A * 2
        keep(B)
        return look(B)

    HANDLES.clear()
    KEPT.clear()
    gc.collect()
    freed.clear()  # Arrays of other tests
    A = np.arange(1000.0)
    for i in range(3):
        not_kept(A)
        # Both callbacks received the same handle, which the end of the program deleted
        assert len(HANDLES) == 2 * i + 2 and all(handle() is None for handle in HANDLES)
        assert len(freed) == i + 1

    HANDLES.clear()
    freed.clear()
    is_kept(A)
    assert HANDLES[0]() is not None and not freed
    part = KEPT[0][10:20]
    KEPT.clear()
    assert HANDLES[0]() is not None and not freed
    assert part[0] == 20
    del part
    assert HANDLES[0]() is None and len(freed) == 1


def test_memory_after_program_is_unloaded(freed):
    @dace.program
    def program(A: dace.float64[1000]):
        B = A * 2
        keep(B)

    KEPT.clear()
    gc.collect()
    freed.clear()
    compiled = program.compile()
    compiled(A=np.arange(1000.0))
    compiled.finalize()
    compiled._lib.unload()
    del compiled
    assert not freed and KEPT[0].sum() == 999000
    KEPT.clear()
    assert len(freed) == 1


def test_same_object():
    """All callbacks receive the same view of an array."""

    @dace.program
    def program(A: dace.float64[1000]):
        B = A * 2
        keep(B)
        B[0] = 3
        keep(B)
        keep(B[1:])

    KEPT.clear()
    program(np.arange(1000.0))
    assert KEPT[0] is KEPT[1] and KEPT[0] is not KEPT[2]
    assert KEPT[0][0] == 3


def test_changing_size_in_loop():
    """The program allocates an array in each iteration if its size changes, and every view keeps its own one."""

    @dace.program
    def program(A: dace.float64[1000], n: dace.int64):
        for i in range(n):
            B = A[: i + 100] * (i + 1)
            keep(B)

    compare(program, np.arange(1000.0), 3)


def test_same_size_in_loop():
    """The loop runs in Python, as the program would use the same memory in each iteration (see wp14_kept_arrays_test)."""

    @dace.program
    def program(A: dace.float64[1000]):
        for i in range(3):
            B = A * i
            keep(B)

    compare(program, np.arange(1000.0))


def test_programs_without_callbacks_do_not_change():
    @dace.program
    def program(A: dace.float64[1000], n: dace.int64):
        B = np.zeros(n)
        for i in range(n):
            B[i] = A[n - i - 1] + B[i - 1]
        return B[3]

    @dace.program
    def with_callback(A: dace.float64[1000], n: dace.int64):
        B = np.zeros(n)
        C = np.zeros(n)
        for i in range(n):
            B[i] = A[n - i - 1] + B[i - 1]
            C[i] = B[i] + 1
        keep(C)
        return B[3]

    assert "shared_arrays" not in program.to_sdfg().generate_code()[0].clean_code
    code = with_callback.to_sdfg().generate_code()[0].clean_code
    assert code.count("shared_arrays.add(") == code.count("shared_arrays.release(") == 1


if __name__ == "__main__":
    pytest.main([__file__])
