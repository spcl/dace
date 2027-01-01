# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Return type hints of programs: a value that does not fit is an error, when the program is parsed if possible, and
otherwise when it runs. Programs without a hint return Python objects if their results disagree.
"""

import warnings

import numpy as np
import pytest

import dace
from dace.codegen.exceptions import CompilationError
from dace.frontend.python.common import DaceUsageError

N = dace.symbol("N")


def in_python(function):
    """A decorator that DaCe does not know, so that the function runs in Python."""
    return function


@in_python
def opaque(value):
    return value


def called(function, regions):
    """A program that returns the result of another one."""
    callee = dace.program(function)

    def caller(A: dace.float64[4], n: dace.int64):
        result = callee(A, n)
        return result

    caller.__name__ = f"call_{function.__name__}_{regions}"
    return dace.program(caller)


@pytest.fixture(params=["program", "inlined", "nested_sdfg"])
def convert(request):
    """The program itself, or a program that calls it, with both settings of ``function_call_regions``."""
    regions = request.param != "nested_sdfg"
    with dace.config.set_temporary("frontend", "function_call_regions", value=regions), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield dace.program if request.param == "program" else lambda function: called(function, regions)


def number_type(A: dace.float64[4], n: dace.int64) -> dace.int64:
    return A[0] * 1.5  # error


def element_type(A: dace.float64[4], n: dace.int64) -> dace.int64[4]:
    return A  # error


def rank(A: dace.float64[4], n: dace.int64) -> dace.float64[2, 2]:
    return A  # error


def size(A: dace.float64[4], n: dace.int64) -> dace.float64[5]:
    return A + 1  # error


def array_for_number(A: dace.float64[4], n: dace.int64) -> dace.float64:
    return A  # error


def number_for_array(A: dace.float64[4], n: dace.int64) -> dace.float64[4]:
    if n > 3:
        return A
    return A[0]  # error


def dictionary(A: dace.float64[4], n: dace.int64) -> dace.float64:
    return {"a": A[0]}  # error


def none(A: dace.float64[4], n: dace.int64) -> dace.float64:
    if n > 3:
        return A[0]
    return None  # error


def tuple_for_number(A: dace.float64[4], n: dace.int64) -> dace.float64:
    return A[0], A[1]  # error


def tuple_element(A: dace.float64[4], n: dace.int64) -> (dace.float64[4], dace.int64):
    return A, A[0]  # error


def tuple_length(A: dace.float64[4], n: dace.int64) -> (dace.float64[4], dace.int64):
    return A, n, n  # error


def python_hint(A: dace.float64[4], n: dace.int64) -> int:
    return A[0]  # error


def none_hint(A: dace.float64[4], n: dace.int64) -> None:
    return A  # error


def in_loop(A: dace.float64[4], n: dace.int64) -> dace.int64:
    for i in range(4):
        if A[i] > 3:
            return A[i]  # error
    return 0


def symbolic_size(A: dace.float64[N], n: dace.int64) -> dace.float64[N]:
    return A[1:]  # error


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    "function",
    [
        number_type,
        element_type,
        rank,
        size,
        array_for_number,
        number_for_array,
        dictionary,
        none,
        tuple_for_number,
        tuple_element,
        tuple_length,
        python_hint,
        none_hint,
        in_loop,
        symbolic_size,
    ],
)
def test_known_when_parsing(function, strict, convert):
    """No fallback level hides the error, which names the hint, the statement and its line."""
    with open(__file__) as file:
        lines = file.read().splitlines()
    start = function.__code__.co_firstlineno
    line = next(i for i in range(start, len(lines)) if lines[i].endswith("# error")) + 1
    with dace.config.set_temporary("frontend", "strict_fallback", value=strict):
        with pytest.raises(DaceUsageError) as error:
            convert(function)(np.arange(4.0) + 2.5, 2)
    message = str(error.value)
    assert "does not fit the return type hint" in message and f"line {line})" in message
    assert '"return' in message and function.__name__ in message


def runtime_size(A: dace.float64[4], n: dace.int64) -> dace.float64[2]:
    return A[:n]


def runtime_mask(A: dace.float64[4], n: dace.int64) -> dace.float64[2]:
    return A[A < n]


def runtime_type(A: dace.float64[4], n: dace.int64) -> dace.int64:
    if n == 2:
        return opaque(n)
    return opaque(A[0])


def runtime_array(A: dace.float64[4], n: dace.int64) -> dace.float64[2]:
    return opaque(A[:n])


def runtime_symbol(A: dace.float64[N], n: dace.int64) -> dace.float64[N]:
    return A[: n + 2]


def narrow_integer(A: dace.float64[4], n: dace.int64) -> dace.int8:
    return n


def missing_return(A: dace.float64[4], n: dace.int64) -> dace.float64:
    if n == 2:
        return A[0]


def return_only_in_try(A: dace.float64[4], n: dace.int64) -> dace.float64:
    try:
        if n == 2:
            return A[0] * 2.0
    finally:
        pass


def runtime_tuple(A: dace.float64[4], n: dace.int64) -> (dace.float64[2], dace.float64):
    return opaque((A[:n], n))


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    "function, wrong",
    [
        (runtime_size, 3),
        (runtime_mask, 1),
        (runtime_type, 3),
        (runtime_array, 3),
        (runtime_symbol, 1),
        (narrow_integer, 1000),
        (missing_return, 3),
        (return_only_in_try, 3),
        (runtime_tuple, 3),
    ],
)
def test_known_when_running(function, wrong, strict, convert, request):
    """The same compiled program accepts values that fit, and raises an error for others."""
    if function is runtime_symbol and "nested_sdfg" in request.node.callspec.id:
        pytest.skip("Nested SDFGs cannot return arrays whose size is a symbol of their own, also without a hint")
    A = np.arange(4.0)
    with dace.config.set_temporary("frontend", "strict_fallback", value=strict):
        program = convert(function)
        for _ in range(2):
            expected, result = function(A, 2), program(A.copy(), 2)
            if not isinstance(expected, tuple):
                expected, result = (expected,), (result,)
            for some, other in zip(expected, result):
                np.testing.assert_array_equal(np.ravel(some), np.ravel(other))
            with pytest.raises(TypeError, match="return type hint") as error:
                program(A.copy(), wrong)
            assert not isinstance(error.value, DaceUsageError)


def integer_as_number(A: dace.float64[4], n: dace.int64) -> dace.float64:
    return n


def integers_as_array(A: dace.float64[4], n: dace.int64) -> dace.float64[4]:
    B = np.arange(4)
    if n > 1:
        return B + 1
    return B


def constant(A: dace.float64[4], n: dace.int64) -> dace.int32:
    return 5


def lower_precision(A: dace.float64[4], n: dace.int64) -> dace.float32:
    return A[1]


def in_tuple(A: dace.float64[4], n: dace.int64) -> tuple[float, int]:
    return n, n + 1


@pytest.mark.parametrize(
    "function, dtypes",
    [
        (integer_as_number, [np.float64]),
        (integers_as_array, [np.float64]),
        (constant, [np.int32]),
        (lower_precision, [np.float32]),
        (in_tuple, [np.float64, np.int64]),
    ],
)
def test_conversion(function, dtypes, convert):
    """Numbers are converted if they keep their value. As for callbacks, only floating-point precision may be lost."""
    A = np.arange(4.0)
    with dace.config.set_temporary("frontend", "strict_fallback", value=True):
        result, expected = convert(function)(A.copy(), 2), function(A, 2)
    if len(dtypes) == 1:
        result, expected = (result,), (expected,)
    for each, other, dtype in zip(result, expected, dtypes):
        assert np.asarray(each).dtype == dtype
        np.testing.assert_array_equal(np.ravel(each), np.ravel(other))


def test_without_hint():
    """Without a hint, results of different types and shapes are Python objects."""

    @dace.program
    def program(A: dace.float64[4], n: dace.int64):
        if n > 3:
            return A
        if n > 2:
            return A[0], n
        return None

    with pytest.warns(UserWarning, match="returned as a Python object"):
        assert np.array_equal(program(np.arange(4.0), 4), np.arange(4.0))
    assert program(np.arange(4.0), 3) == (0.0, 3)
    assert program(np.arange(4.0), 2) is None


@pytest.mark.parametrize("n", [2, 3])
def test_entire_program_in_python(n, monkeypatch):
    """The result is also checked if the program cannot be compiled."""

    @dace.program
    def program(A: dace.float64[4], n: dace.int64) -> dace.float64[2]:
        A[0] = A[1] * 2
        return A[:n]

    def fail(*args, **kwargs):
        raise CompilationError("Compiler failure")

    monkeypatch.setattr(dace.SDFG, "compile", fail)

    with (
        dace.config.set_temporary("frontend", "strict_fallback", value=False),
        pytest.warns(UserWarning, match="entire program"),
    ):
        if n == 2:
            assert np.array_equal(program(np.arange(4.0), n), [2, 1])
        else:
            with pytest.raises(TypeError, match="return type hint"):
                program(np.arange(4.0), n)


if __name__ == "__main__":
    pytest.main([__file__])
