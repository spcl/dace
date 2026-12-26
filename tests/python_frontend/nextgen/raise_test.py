# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests of ``raise`` and ``assert`` statements, which do not need callbacks to the Python interpreter."""

import warnings

import numpy as np
import pytest

import dace
from dace.frontend.python.common import CallbackNotAllowedError
from dace.sdfg.analysis.schedule_tree import treenodes as tn

N = dace.symbol("N")
SEEN = []


class CustomError(Exception):
    def __init__(self, index, value):
        super().__init__(f"{value} at {index}")
        self.index = index


def _in_python(function):
    """A decorator that DaCe does not know, so that the function runs in Python."""
    return function


@_in_python
def _record(value):
    SEEN.append(value)


@_in_python
def _fail(value):
    raise KeyError("from a callback")


def _callback_arguments(sdfg: dace.SDFG) -> list[str]:
    return [name for name, each in sdfg.arglist().items() if isinstance(each.dtype, dace.callback)]


def _check(program, *args) -> BaseException:
    """Checks that a program raises the same exception as Python, without callbacks."""
    with pytest.raises(Exception) as expected:
        program.f(*(np.copy(each) if isinstance(each, np.ndarray) else each for each in args))
    assert not _callback_arguments(program.to_sdfg(*args))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*creating callback.*")
        with pytest.raises(type(expected.value)) as actual:
            program(*args)
    assert type(actual.value) is type(expected.value)
    assert str(actual.value) == str(expected.value)
    return actual.value


def test_message_with_values():
    @dace.program
    def program(A: dace.float32[N], indices: dace.int32[4], n: dace.int32):
        if n > 3:
            raise ValueError(f"{A[1]:.2f} {A[indices[1]]} {A[-1]}", n, A[0], len(A), A.shape)
        A[:] = 0

    A = np.arange(8, dtype=np.float32) + np.float32(0.1)
    error = _check(program, A, np.array([0, 3, 2, 1], np.int32), 5)
    assert error.args[1:] == (5, A[0], 8, (8,))
    assert isinstance(error.args[2], np.float32)
    assert A[0] != 0  # The program ends


@pytest.mark.parametrize("dtype", [np.bool_, np.int8, np.uint64, np.float16, np.float64, np.complex64, np.complex128])
def test_types_of_values(dtype):
    @dace.program
    def program(A):
        if A[1] == A[2]:
            raise ValueError(A[1])
        A[0] = A[1]

    error = _check(program, np.array([0, 1, 1], dtype))
    assert type(error.args[0]) is dtype


def test_message_in_variable():
    @dace.program
    def program(A: dace.float64[20]):
        if A[0] < 0:
            message = f"negative: {A[0]}"
            raise RuntimeError(message)
        A[:] = 1

    _check(program, -np.ones(20))
    A = np.zeros(20)
    program(A)
    assert np.all(A == 1)


def test_class_without_arguments():
    @dace.program
    def program(A: dace.float64[20]):
        if A[0] < 0:
            raise ValueError
        A[:] = 1

    _check(program, -np.ones(20))


def test_custom_class_and_cause():
    @dace.program
    def program(A: dace.float64[20], n: dace.int32):
        if A[n] < 0:
            raise CustomError(n, A[n] * 2) from ValueError("negative")
        A[:] = 1

    error = _check(program, -np.ones(20), 4)
    assert error.index == 4
    assert isinstance(error.__cause__, ValueError)


def test_temporary_array():
    @dace.program
    def program(A: dace.float64[20]):
        B = A * 2
        if B[3] > 1:
            raise ValueError(B[3])
        A[:] = B

    _check(program, np.ones(20))


def test_assert():
    @dace.program
    def program(A: dace.float64[20]):
        assert A[0] > 0, f"not positive: {A[0]}"
        A[:] = 1

    with pytest.raises(AssertionError, match="not positive: -1.0"):
        program(-np.ones(20))
    assert not _callback_arguments(program.to_sdfg())


def test_loop():
    @dace.program
    def program(A: dace.float64[20]):
        for i in range(20):
            if A[i] > 5:
                raise IndexError(i)
            A[i] = 0

    A = np.arange(20.0)
    _check(program, A)
    assert np.all(A[:6] == 0) and A[7] == 7


def test_map():
    """Maps cannot be left early. The message contains the value from before the map continues."""

    @dace.program
    def program(A: dace.float64[1000]):
        for i in dace.map[0:1000]:
            if A[i] > 998:
                raise ValueError(f"{A[i]} at {i}")
            A[i] = 0

    A = np.arange(1000.0)
    assert str(_check(program, A)) == "999.0 at 999"


def test_many_threads_raise():
    @dace.program
    def program(A: dace.float64[1000]):
        for i in dace.map[0:1000]:
            if A[i] >= 0:
                raise ValueError(i, A[i])
            A[i] = 0

    for _ in range(20):
        with pytest.raises(ValueError) as error:
            program(np.arange(1000.0))
        assert error.value.args[0] == error.value.args[1]


@pytest.mark.parametrize("inline", [True, False])
def test_called_program(inline):
    @dace.program(inline=inline)
    def nested(B: dace.float64[20], n: dace.int32):
        if B[n] < 0:
            raise ValueError(f"nested {n} {B[n]}")
        B[n] = 1

    @dace.program
    def program(A: dace.float64[20], n: dace.int32):
        nested(A, n)

    _check(program, -np.ones(20), 3)


def test_same_name_in_two_programs():
    def create(message, value):
        @dace.program(inline=False)
        def nested(B: dace.float64[20]):
            if B[0] == value:
                raise ValueError(message)
            B[1] = 1

        return nested

    first, second = create("first", 1), create("second", 2)

    @dace.program
    def program(A: dace.float64[20]):
        first(A)
        second(A)

    for value in (1, 2):
        _check(program, np.full(20, float(value)))


def test_method():
    class Model:
        def __init__(self):
            self.limit = 0.5
            self.name = "model"

        @dace.method
        def step(self, A: dace.float64[20]):
            if A[0] > self.limit:
                raise ValueError(f"{self.name}: {A[0]} > {self.limit}")
            A[:] = 0

    with pytest.raises(ValueError, match="model: 1.0 > 0.5"):
        Model().step(np.ones(20))
    assert not _callback_arguments(Model().step.to_sdfg())


def test_no_callbacks_after_exception():
    @dace.program
    def program(A: dace.float64[20]):
        for i in dace.map[0:1]:
            _record(A[0])
            if A[0] > 0:
                raise ValueError("first")
            _record(A[1])
        _record(A[2])

    SEEN.clear()
    with pytest.raises(ValueError, match="first"):
        program(np.arange(1.0, 21.0))
    assert SEEN == [1.0]


def test_exception_of_callback_first():
    @dace.program
    def program(A: dace.float64[20]):
        for i in dace.map[0:1]:
            _fail(A[0])
            if A[0] > 0:
                raise ValueError("second")

    with pytest.raises(KeyError, match="from a callback"):
        program(np.ones(20))


def test_program_remains_usable():
    @dace.program
    def program(A: dace.float64[20]):
        if A[0] > 0:
            raise ValueError(A[0])
        A[:] = 1

    compiled = program.to_sdfg().compile()
    for value in (1.0, 2.0):
        with pytest.raises(ValueError, match=str(value)):
            compiled(A=np.full(20, value))
    A = np.zeros(20)
    compiled(A=A)
    assert np.all(A == 1)


def test_array_needs_callback():
    @dace.program
    def program(A: dace.float64[20]):
        if A[0] > 0:
            raise ValueError("array", A)
        A[:] = 1

    assert _callback_arguments(program.to_sdfg())
    with pytest.raises(ValueError) as error:
        program(np.ones(20))
    assert np.all(error.value.args[1] == 1)


def test_schedule_tree():
    @dace.program
    def program(A: dace.float64[20]):
        if A[0] > 0:
            raise ValueError("positive")
        A[:] = 1

    nodes = list(program.to_schedule_tree().preorder_traversal())
    assert [type(node) for node in nodes if isinstance(node, tn.PythonCodeNode)] == [tn.RaiseNode]


@pytest.mark.parametrize("builtin", [True, False])
def test_saved_program(tmp_path, builtin):
    """A file does not contain classes of the user. The error message contains the statement in this case."""

    @dace.program
    def raise_builtin(A: dace.float32[20]):
        if A[0] > 0:
            raise ValueError("saved " + str(abs(A[0])))
        A[:] = 1

    @dace.program
    def raise_custom(A: dace.float32[20]):
        if A[0] > 0:
            raise CustomError(1, A[0])
        A[:] = 1

    path = str(tmp_path / "program.sdfg")
    (raise_builtin if builtin else raise_custom).to_sdfg().save(path)
    sdfg = dace.SDFG.from_file(path)
    expected = (ValueError, "saved 1.0") if builtin else (RuntimeError, r"raise_test.py.*line \d+: raise CustomError")
    with pytest.raises(expected[0], match=expected[1]):
        sdfg(A=np.ones(20, np.float32))


def test_exception_without_python():
    """Other languages can read the exception from the program."""

    @dace.program
    def program(A: dace.float64[20]):
        if A[0] > 0:
            raise ValueError('a "quoted" ünicode message?')
        A[:] = 1

    code = program.to_sdfg().generate_code()[0].clean_code
    assert "__dace_get_exception" in code
    assert "line" in code and "\\042quoted\\042 \\303\\274nicode" in code

    @dace.program
    def without(A: dace.float64[20]):
        A[:] = 1

    assert "exception" not in without.to_sdfg().generate_code()[0].clean_code


def test_no_callbacks():
    @dace.program(no_callbacks=True)
    def program(A: dace.float64[20]):
        if A[0] > 0:
            raise ValueError(A[0])
        A[:] = 1

    _check(program, np.ones(20))

    @dace.program(no_callbacks=True)
    def with_array(A: dace.float64[20]):
        if A[0] > 0:
            raise ValueError(A)
        A[:] = 1

    with pytest.raises(CallbackNotAllowedError, match="only use numbers"):
        with_array.to_sdfg()


def test_serialize_type():
    deferred = dace.callback(None, dace.float64, deferred=True)
    assert dace.callback.from_json(deferred.to_json()) == deferred
    assert deferred != dace.callback(None, dace.float64)


if __name__ == "__main__":
    pytest.main([__file__])
