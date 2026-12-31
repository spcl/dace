# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Lists and tuples as arguments. DaCe does not support mixed types: numbers with different types become an array with one
type, type hints of the elements are not checked, and only unions and other elements are Python objects.
"""

import warnings
from typing import List, Optional, Tuple, Union  # noqa: UP035

import numpy as np
import pytest

import dace
from dace import data
from tests.callback_report import generated_callbacks


def described(value):
    return type(value).__name__ + repr(value)


def describe(value):
    return described(value)


def with_hint(function, hint):
    """The program with a type hint for its argument."""
    function.__annotations__ = {"value": hint}
    return dace.program(function)


def descriptor_of(program, value):
    sdfg = program.to_sdfg(value, simplify=False)
    return sdfg.arrays["value"], sdfg


@pytest.mark.parametrize(
    "value, dtype",
    [
        ([1, 2.5], dace.float64),
        ((1, 2.0, True), dace.float64),
        ([True, 2], dace.int64),
        ([1, 2.5j], dace.complex128),
        ([[1, 2], [3.5, 4]], dace.float64),
        ([np.float32(1), np.int8(2)], dace.float32),
    ],
)
def test_mixed_numbers(value, dtype):
    @dace.program
    def scaled(value):
        return value * 2

    descriptor, sdfg = descriptor_of(scaled, value)
    assert type(descriptor) is data.Array and descriptor.dtype == dtype
    assert not sdfg.callback_sources
    result = scaled(value)
    assert result.dtype == dtype.as_numpy_dtype()
    np.testing.assert_array_equal(result, np.array(value) * 2)


def test_callback_receives_mixed_list():
    for value in ([1, 2.5], (1, 2.5)):
        assert dace.program(describe)(value) == describe(value)


def test_converted_lists_have_separate_memory():
    @dace.program
    def program(a, b, c):
        return np.array([a[0], a[1], b[0], b[1], c[0], c[1]])

    assert program([1, 2.5], (3, 4.5), [5, 6.5]).tolist() == [1, 2.5, 3, 4.5, 5, 6.5]


@pytest.mark.parametrize(
    "hint, value, expected",
    [
        (List[float], [1, 2], [2.0, 4.0]),  # noqa: UP006
        (list[int], [1, 2.5], [2, 4]),
        (Tuple[float, ...], (1, 2), [2.0, 4.0]),  # noqa: UP006
        (tuple[int, int], (1, 2.5), [2, 4]),
        (list[dace.float32], [1, 2.5], [2.0, 5.0]),
        (list[list[float]], [[1, 2], [3, 4]], [[2.0, 4.0], [6.0, 8.0]]),
        (dace.float64[2], (1, 2), [2.0, 4.0]),
        (Optional[list[float]], [1, 2], [2.0, 4.0]),  # noqa: UP045
    ],
)
def test_hint_defines_type(hint, value, expected):
    def double(value):
        return value * 2

    program = with_hint(double, hint)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        descriptor, sdfg = descriptor_of(program, value)
    assert type(descriptor) is data.Array and not sdfg.callback_sources
    assert not any("Performance warning" in str(each.message) for each in caught)
    result = program(value)
    assert result.dtype == descriptor.dtype.as_numpy_dtype()
    assert result.tolist() == expected and type(result.flat[0].item()) is type(np.ravel(expected)[0].item())


def test_modified_list_with_hint():
    def extend(value):
        value.append(3)

    values = [1, 2]
    with_hint(extend, list[int])(values)
    assert values == [1, 2, 3]


@pytest.mark.parametrize(
    "hint, values",
    [
        (Union[int, str], (3, "a")),  # noqa: UP007
        (int | str, (3, "a")),
        (List[Union[int, float]], ([1, 2.5], [1, 2])),  # noqa: UP006, UP007
        (list[int | str], ([1, "a"],)),
        (list[int] | str, ([1, 2], "a")),
        (Optional[str], ("a", None)),  # noqa: UP045
        (Optional[list[float]], (None,)),  # noqa: UP045
    ],
)
def test_union_is_object(hint, values):
    def function(value):
        return describe(value)

    program = with_hint(function, hint)
    for value in values:
        descriptor, _ = descriptor_of(program, value)
        assert isinstance(descriptor, data.Scalar) and isinstance(descriptor.dtype, dace.pyobject)
        assert program(value) == describe(value)


def none_test(A, value):
    if value is None:
        return A + 1
    return A + value


def none_test_with_name(A, value):
    is_given = value is not None
    if is_given:
        return A * value
    return A


def replaced_none(A, value=None):
    if value is None:
        value = 3
    return A * value


@pytest.mark.parametrize("function", [none_test, none_test_with_name, replaced_none])
@pytest.mark.parametrize(
    "hint",
    [
        Optional[float],  # noqa: UP045
        Optional[int],  # noqa: UP045
        Optional[dace.float64],  # noqa: UP045
        float | None,
        Union[float, None],  # noqa: UP007
        dace.float32 | None,
    ],
)
def test_optional_number(function, hint):
    function.__annotations__ = {"value": hint}
    program = dace.program(function)
    given = [(2,), (None,), (3,), (None,)]
    for arguments in given + [()] * (function is replaced_none):
        A = np.arange(3.0)
        np.testing.assert_array_equal(program(A, *arguments), function(A, *arguments))
        # The operation with None, which does not run, raises an exception. This is not a callback
        assert not generated_callbacks(program.to_sdfg(A, *arguments, simplify=False))


def local_hint(A):
    y: Optional[float] = A[0] * 2  # noqa: UP045
    return A + y


def local_none(A):
    y: float | None = None
    if y is None:
        return A + 1
    return A


def local_none_replaced(A):
    y: Optional[dace.float64] = None  # noqa: UP045
    y = A[1]
    return A + y


def local_array(A):
    y: dace.float64[3] | None = A * 2
    return A + y


def local_union(A):
    y: int | str = 3
    return A + y


def local_declaration(A):
    y: dace.float64 | None = 1
    return A + y / 4


@pytest.mark.parametrize(
    "function", [local_hint, local_none, local_none_replaced, local_array, local_union, local_declaration]
)
def test_optional_local(function):
    A = np.arange(3.0) + 1
    program = dace.program(function)
    np.testing.assert_array_equal(program(A), function(A))
    assert not program.to_sdfg(A, simplify=False).callback_sources


@pytest.mark.parametrize(
    "value", [["a", 1], (1, None), [None], ["a", "b"], [[1], [2, 3]], [(1,), (2,)], [{}, 1], (1, 2)]
)
def test_other_sequences_are_objects(value):
    program = dace.program(describe)
    descriptor, _ = descriptor_of(program, value)
    assert isinstance(descriptor, data.Scalar) and isinstance(descriptor.dtype, dace.pyobject)
    assert program(value) == describe(value)


if __name__ == "__main__":
    pytest.main([__file__])
