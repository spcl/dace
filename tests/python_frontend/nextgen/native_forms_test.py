# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests forms of Python code that need no interpreter: lists as arguments of NumPy functions, simple nested functions,
assignments to views, and stream operators.
"""

import inspect
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import dace
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def comprehension(a: dace.float64[8]):
    return np.array([a[i] * 2 for i in range(4)])


def comprehension_in_reduction(a: dace.float64[8]):
    a[0] = np.sum([v * v for v in a[2:]]) + np.max([w + i for i, w in enumerate(a)])


def comprehension_of_rows(m: dace.float64[4, 8]):
    return np.array([row * 2 for row in m])


def list_of_scalars(a: dace.float64[8], n: int):
    return np.array([a[0], n, 3]), np.max([a[2], a[3]])


def list_of_arrays(a: dace.float64[8], b: dace.float64[8]):
    return np.array([a, b])


def nested_function(a: dace.float64[8]):
    def double(x):
        """A nested function."""
        return x * 2

    a[0] = double(a[1])


def length_of_row(m: dace.float64[4, 8]):
    return len(m[0])


def assignment_to_transpose(m: dace.float64[4, 8]):
    m.T[1] = 5
    m.T[2:4, 1] = 6
    m.T[3, 3] += 6


def assignment_to_components(c: dace.complex128[4]):
    c.real[0] = 7
    c.imag[1:3] = 9
    c.imag[:] += 1


def index_from_views(k: dace.int64[4, 4], a: dace.float64[8]):
    """Positions of the elements of views, which generated code reads outside of SDFG states."""
    part, column = k[1:3, 1:], k[::2, 1]
    a[: part[0, 1]] = 5
    a[column[0] : column[1] - 1] += 1
    a[k.T[1, 1]] += 2


def index_from_reshaped_array(k: dace.int64[4, 4], a: dace.float64[8]):
    reshaped = k.reshape(2, 8)
    a[: reshaped[0, 3]] = 5
    a[reshaped[0, 1] : reshaped[1, 0]] += 1


_ARGUMENTS = {
    "a": lambda: np.arange(1.0, 9.0),
    "b": lambda: np.arange(1.0, 9.0) * 3,
    "c": lambda: np.arange(4) + 1j,
    "k": lambda: np.arange(16).reshape(4, 4).copy(),
    "m": lambda: np.arange(32.0).reshape(4, 8).copy(),
    "n": lambda: 5,
}

PROGRAMS = [
    comprehension,
    comprehension_in_reduction,
    comprehension_of_rows,
    list_of_scalars,
    list_of_arrays,
    nested_function,
    length_of_row,
    assignment_to_transpose,
    assignment_to_components,
    index_from_views,
    index_from_reshaped_array,
]


def _count_callbacks(tree: tn.ScheduleTreeRoot) -> int:
    return sum(isinstance(node, tn.PythonCallbackNode) for node in tree.preorder_traversal())


@pytest.mark.parametrize("function", PROGRAMS, ids=lambda function: function.__name__)
def test_native(function: Callable[..., Any]) -> None:
    names = list(inspect.signature(function).parameters)
    expected_arguments, arguments = [[_ARGUMENTS[name]() for name in names] for _ in range(2)]
    program = dace.program(function)
    assert _count_callbacks(program.to_schedule_tree(*arguments)) == 0

    expected = function(*expected_arguments)
    result = program(*arguments)
    expected = expected if isinstance(expected, tuple) else (() if expected is None else (expected,))
    result = result if isinstance(result, tuple) else (() if result is None else (result,))
    assert len(expected) == len(result)
    for expected_value, value in zip([*expected, *expected_arguments], [*result, *arguments]):
        assert np.allclose(np.squeeze(expected_value), np.squeeze(value))


def test_stream_methods() -> None:
    @dace.program
    def through_stream(a: dace.float64[8]):
        stream = dace.define_stream(dace.float64, 8)
        result = np.zeros(8)
        for i in dace.map[0:8]:
            stream.push(a[i])
        result[:] = stream.pop()
        return result

    assert _count_callbacks(through_stream.to_schedule_tree()) == 0
    a = np.random.rand(8)
    assert np.allclose(np.sort(through_stream(a.copy())), np.sort(a))


def test_filtered_comprehension_is_a_callback() -> None:
    """The size of the list depends on the data."""

    @dace.program
    def filtered(a: dace.float64[8]):
        a[0] = np.sum(np.array([v for v in a if v > 3]))

    assert _count_callbacks(filtered.to_schedule_tree()) == 1
    a = np.arange(1.0, 9.0)
    filtered(a)
    assert a[0] == 30


if __name__ == "__main__":
    for program in PROGRAMS:
        test_native(program)
    test_stream_operators()
    test_filtered_comprehension_is_a_callback()
