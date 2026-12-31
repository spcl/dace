# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
A DaCe type in an annotation, or any return type hint of a function, defines the type of a callback result. Python checks
the value: if it does not fit, this is an error instead of an undefined value in the program.
"""

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.sdfg.analysis.schedule_tree import treenodes as tn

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


# Python hints


@in_python
def int_hint() -> int:
    return VALUE[0]


@in_python
def float_hint() -> float:
    return VALUE[0]


@in_python
def bool_hint() -> bool:
    return VALUE[0]


@in_python
def numpy_hint() -> np.float64:
    return VALUE[0]


@in_python
def complex_hint() -> complex:
    return VALUE[0]


@in_python
def pair_hint() -> float:
    return VALUE[1]


@dace.program
def hinted_int():
    x = int_hint()
    return x + 1


@dace.program
def hinted_float():
    x = float_hint()
    return x + 1


@dace.program
def hinted_bool():
    x = bool_hint()
    return x


@dace.program
def hinted_numpy():
    x = numpy_hint()
    return x + 1


@dace.program
def hinted_complex():
    x = complex_hint()
    return x + 1


@dace.program
def two_results():
    """One callback runs both functions."""
    x = int_hint()
    y = pair_hint()
    return x + y


def _callbacks(program) -> list[tn.PythonCallbackNode]:
    tree = program.to_schedule_tree()
    return [node for node in tree.preorder_traversal() if isinstance(node, tn.PythonCallbackNode)]


@pytest.mark.parametrize("program", [hinted_int, hinted_float, hinted_numpy, hinted_complex, two_results])
def test_hinted_result_is_used_natively(program):
    """Only the call runs in Python, not the arithmetic that follows."""
    (callback,) = _callbacks(program)
    assert all("+" not in line for line in callback.code.as_string.splitlines())


@pytest.mark.parametrize(
    "program, result",
    [
        (hinted_int, 3),
        (hinted_int, np.int32(-4)),
        (hinted_int, np.uint8(4)),
        (hinted_float, 2.5),
        (hinted_float, np.float64(2.5)),
        (hinted_float, np.float32(1.5)),
        (hinted_float, 3),  # Integers are converted without a loss
        (hinted_float, np.int64(-7)),
        (hinted_float, 2**60),
        (hinted_numpy, 2.5),
        (hinted_numpy, 3),
        (hinted_bool, True),
        (hinted_bool, np.bool_(False)),
        (hinted_complex, 1j),
        (hinted_complex, 2.5),
    ],
)
def test_result_fits_hint(program, result):
    VALUE[:] = [result]
    assert program() == program.f()


@pytest.mark.parametrize(
    "program, hint, result",
    [
        (hinted_int, "int", 2.5),
        (hinted_int, "int", 2.0),
        (hinted_int, "int", "3"),
        (hinted_int, "int", None),
        (hinted_int, "int", np.array([3])),
        (hinted_int, "int", 2**70),
        (hinted_float, "float", "2.5"),
        (hinted_float, "float", None),
        (hinted_float, "float", np.array([1.5])),
        (hinted_float, "float", np.ones(3)),
        (hinted_float, "float", 1j),
        (hinted_float, "float", 2**60 + 1),
        (hinted_float, "float", 10**400),
        (hinted_numpy, "float64", None),
        (hinted_bool, "bool", None),
        (hinted_bool, "bool", 2),
        (hinted_complex, "complex", "1j"),
        (hinted_complex, "complex", np.ones(3)),
    ],
)
def test_result_does_not_fit_hint(program, hint, result):
    VALUE[:] = [result]
    name = f"{'numpy' if program is hinted_numpy else hint}_hint"
    message = rf'{name}" has the return type hint "{hint}", but returned a value of type {type(result).__name__}:'
    with pytest.raises(TypeError, match=message):
        program()


def test_several_results():
    VALUE[:] = [2, 1.5]
    assert two_results() == 3.5
    VALUE[:] = [2.0, 1.5]
    with pytest.raises(TypeError, match='int_hint" has the return type hint "int", but returned a value of type float'):
        two_results()
    VALUE[:] = [2, None]
    with pytest.raises(TypeError, match='pair_hint" has the return type hint "float"'):
        two_results()


@in_python
def tuple_hint() -> tuple[int, float]:
    return VALUE[0], VALUE[1]


@dace.program
def unpacked_results():
    x, y = tuple_hint()
    return x + y


def test_unpacked_results_of_tuple_hint():
    """The return type hint of a tuple types each name that the result is unpacked into."""
    (callback,) = _callbacks(unpacked_results)
    assert all("+" not in line for line in callback.code.as_string.splitlines())
    VALUE[:] = [2, 1.5]
    assert unpacked_results() == 3.5
    VALUE[:] = [2.5, 1.5]
    with pytest.raises(
        TypeError, match='tuple_hint" has the return type hint "int", but returned a value of type float'
    ):
        unpacked_results()


class HintedMethods:
    """An object whose methods run in Python and have return type hints."""

    def __init__(self) -> None:
        self.factor = 0.5
        self.enabled = True

    @in_python
    def get_factor(self) -> np.float64:
        return np.float64(self.factor)

    @in_python
    def get_text(self) -> np.float64:
        return "text"

    @dace.method
    def scale(self, A: dace.float64[4]):
        if self.enabled:
            factor: np.float64 = self.get_factor()
            A[:] = A * factor
        A[:] = A + np.power(factor * 2, 3)

    @dace.method
    def wrong_type(self, A: dace.float64[4]):
        A[:] = A * self.get_text()


def test_hint_of_method():
    """The return type hint of a method types its result as the hint of a function does."""
    methods = HintedMethods()
    tree = methods.scale.to_schedule_tree()
    (callback,) = [node for node in tree.preorder_traversal() if isinstance(node, tn.PythonCallbackNode)]
    assert callback.code.as_string.strip().endswith("get_factor()")
    sdfg = methods.scale.to_sdfg()
    assert all(not isinstance(desc.dtype, dtypes.pyobject) for _, _, desc in sdfg.arrays_recursive())

    A = np.arange(4.0)
    methods.scale(A)
    assert np.allclose(A, np.arange(4.0) * 0.5 + 1.0)

    message = 'get_text" has the return type hint "float64", but returned a value of type str'
    with pytest.raises(TypeError, match=message):
        methods.wrong_type(np.ones(4))


def test_hint_of_local_variable_is_ignored():
    @dace.program
    def annotation():
        y: int = value()
        return y + 0.0

    @dace.program
    def declaration():
        y: int
        y = value()
        return y + 0.0

    VALUE[:] = [2.5]
    assert annotation() == 2.5
    assert declaration() == 2.5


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
