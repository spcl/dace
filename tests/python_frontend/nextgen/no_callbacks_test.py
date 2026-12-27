# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests of programs that do not allow callbacks to the Python interpreter (``no_callbacks=True``)."""

import warnings
from unittest import mock

import numpy as np
import pytest

import dace
from dace.frontend.python.common import CallbackNotAllowedError
from dace.frontend.python.nextgen.lowering import parallel_calls


def _in_python(function):
    """A decorator that DaCe does not know, so that the function runs in Python."""
    return function


@_in_python
def _opaque(array):
    array[0] = 5


@_in_python
def _other(array):
    array[1] = 6


def _calls_opaque(array):
    _opaque(array)


@pytest.fixture(params=[True, False], ids=["nextgen", "classic"])
def either_frontend(request):
    with dace.config.set_temporary("frontend", "use_nextgen", value=request.param):
        yield


def test_compiled_program(either_frontend):
    def helper(x):
        return x + 1

    @dace.program(no_callbacks=True)
    def program(A: dace.float64[20]):
        A[:] = helper(A)
        for i in range(10):
            A[i] += np.sum(A)

    A, expected = np.ones(20), np.ones(20)
    program(A)
    program.f(expected)
    assert np.allclose(A, expected)


def test_callback_is_an_error(either_frontend):
    @dace.program(no_callbacks=True)
    def program(A: dace.float64[20]):
        A[:] = A + 1
        _opaque(A)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*Automatically creating callback.*")
        with pytest.raises(CallbackNotAllowedError, match=r"no_callbacks=True(.|\n)*_opaque(.|\n)*line \d+"):
            program.to_sdfg()


def test_callbacks_are_allowed_by_default(either_frontend):
    @dace.program
    def program(A: dace.float64[20]):
        _opaque(A)

    A = np.zeros(20)
    with pytest.warns(UserWarning, match="Automatically creating callback"):
        program(A)
    assert A[0] == 5


def test_callback_in_called_function(either_frontend):
    @dace.program(no_callbacks=True)
    def program(A: dace.float64[20]):
        _calls_opaque(A)

    with pytest.raises(CallbackNotAllowedError, match="_opaque"):
        program.to_sdfg()


@pytest.mark.parametrize("inline", [True, False])
def test_callback_in_called_program(either_frontend, inline):
    @dace.program(inline=inline)
    def nested(A: dace.float64[20]):
        _opaque(A)

    @dace.program(no_callbacks=True)
    def program(A: dace.float64[20]):
        nested(A)

    with pytest.raises(CallbackNotAllowedError, match=r'program" was created(.|\n)*_opaque'):
        program.to_sdfg()


@pytest.mark.parametrize("inline", [True, False])
def test_caller_that_allows_callbacks(either_frontend, inline):
    @dace.program(no_callbacks=True, inline=inline)
    def nested(A: dace.float64[20]):
        _opaque(A)

    @dace.program
    def program(A: dace.float64[20]):
        nested(A)

    with pytest.raises(CallbackNotAllowedError, match=r'nested" was created(.|\n)*_opaque'):
        program.to_sdfg()


def test_other_functions_of_the_caller_can_be_callbacks(either_frontend):
    @dace.program(no_callbacks=True)
    def nested(A: dace.float64[20]):
        A[:] = A + 1

    @dace.program
    def program(A: dace.float64[20]):
        nested(A)
        _opaque(A)

    A = np.zeros(20)
    program(A)
    assert A[0] == 5 and np.all(A[1:] == 1)


def test_method(either_frontend):
    class Model:
        def __init__(self):
            self.factor = 2

        @dace.method(no_callbacks=True)
        def compiled(self, A: dace.float64[20]):
            A[:] = A * self.factor

        @dace.method(no_callbacks=True)
        def interpreted(self, A: dace.float64[20]):
            _opaque(A)

    A = np.ones(20)
    Model().compiled(A)
    assert np.all(A == 2)
    with pytest.raises(CallbackNotAllowedError):
        Model().interpreted.to_sdfg()


def test_all_callbacks_are_listed():
    @dace.program(no_callbacks=True)
    def program(A: dace.float64[20]):
        _opaque(A)
        A[:] = A + 1
        _other(A)

    with pytest.raises(CallbackNotAllowedError) as error:
        program.to_sdfg()
    assert "_opaque(A)" in str(error.value) and "_other(A)" in str(error.value)


def test_error_that_follows_from_a_callback():
    """Reports the callback instead of the use of its result, which has no type."""

    @_in_python
    def create():
        return np.ones(20)

    @dace.program(no_callbacks=True)
    def program(A: dace.float64[20]):
        b = create()
        A[2:5] = b[2:5]

    with pytest.raises(CallbackNotAllowedError, match="create"):
        program.to_sdfg()


def test_unsupported_statement():
    @dace.program(no_callbacks=True)
    def program(A: dace.float64[20]):
        names = {"a": 1}
        names["b"] = 2
        A[0] = len(names)

    with pytest.raises(CallbackNotAllowedError):
        program.to_sdfg()


def test_raise_statement():
    """The caller of the program raises the exception, which does not need a callback."""

    @dace.program(no_callbacks=True)
    def program(A: dace.float64[20]):
        if A[0] < 0:
            raise ValueError("negative")
        A[:] = A + 1

    with pytest.raises(ValueError, match="negative"):
        program(-np.ones(20))


def test_callback_in_tasklet():
    def add_one(a):
        return a + 1

    @dace.program(no_callbacks=True)
    def program(A: dace.float64[20]):
        with dace.tasklet:
            a << A[0]
            b >> A[1]
            b = add_one(a)

    with pytest.raises(CallbackNotAllowedError, match="add_one"):
        program.to_sdfg()


def test_program_that_cannot_be_inlined():
    """A recursive program would run in Python as a whole."""

    @dace.program(no_callbacks=True)
    def recursive(A: dace.float64[20], n: dace.compiletime):
        A[n] = 1
        if n > 0:
            recursive(A, n - 1)

    @dace.program
    def program(A: dace.float64[20]):
        recursive(A, 3)

    with pytest.raises(CallbackNotAllowedError, match="recursive"):
        program.to_sdfg()


def test_program_in_a_statement_of_the_interpreter():
    @dace.program(no_callbacks=True)
    def nested(A: dace.float64[20]):
        A[:] = A + 1

    @dace.program
    def program(A: dace.float64[20]):
        try:
            nested(A)
        except ValueError:
            pass

    with pytest.raises(CallbackNotAllowedError, match=r'nested" was created'):
        program.to_sdfg()


def test_program_as_an_argument_of_a_callback():
    """Python functions that receive the program call the compiled program."""
    in_python = []

    @dace.program(no_callbacks=True)
    def nested(A: dace.float64[20]):
        A[:] = A + 1

    @_in_python
    def call(function, array):
        in_python.append(function)
        function(array)

    @dace.program
    def program(A: dace.float64[20]):
        call(nested, A)

    A = np.zeros(20)
    program(A)
    assert in_python == [nested]
    assert np.all(A == 1)


def test_explicit_callback_argument():
    """Callbacks that the user declares are not created automatically."""
    function = dace.symbol("function", dace.callback(dace.float64, dace.float64))

    @dace.program(no_callbacks=True)
    def program(A: dace.float64[20]):
        with dace.tasklet:
            a << A[0]
            b >> A[1]
            b = function(a)

    A = np.ones(20)
    program(A, function=lambda value: value + 1)
    assert A[1] == 2


def test_parallel_parsing():
    @dace.program(inline=False)
    def first(A: dace.float64[20]):
        _opaque(A)

    @dace.program(inline=False, no_callbacks=True)
    def second(A: dace.float64[20]):
        _other(A)

    @dace.program(no_callbacks=True)
    def strict(A: dace.float64[20]):
        first(A)
        first(A)

    @dace.program
    def program(A: dace.float64[20]):
        first(A)
        second(A)

    with (
        dace.config.set_temporary("frontend", "parse_jobs", value=2),
        dace.config.set_temporary("frontend", "parse_workers", value="fork"),
        mock.patch.object(parallel_calls, "MINIMUM_CODE_SIZE", 0),
    ):
        with pytest.raises(CallbackNotAllowedError, match=r'strict" was created(.|\n)*_opaque'):
            strict.to_sdfg()
        with pytest.raises(CallbackNotAllowedError, match=r'second" was created(.|\n)*_other'):
            program.to_sdfg()


if __name__ == "__main__":
    pytest.main([__file__])
