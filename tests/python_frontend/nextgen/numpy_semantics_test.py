# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Results of NumPy statements where generated code could easily differ from NumPy: statements that read elements they also
write, boolean inversion, and the types of expressions over symbols.
"""

from collections.abc import Callable

import numpy as np
import pytest

import dace
from dace.sdfg.analysis.schedule_tree import treenodes as tn

N = dace.symbol("N")


def _vector() -> np.ndarray:
    return np.array([3.0, -1.0, 4.0, 1.0, -5.0, 9.0, 2.0, 6.0])


def _matrix() -> np.ndarray:
    return (np.arange(32.0) ** 2 % 23).reshape(4, 8).copy()


def _tree(function: Callable, *arguments: np.ndarray) -> tn.ScheduleTreeRoot:
    program = dace.program(function)
    program.use_nextgen = True
    return program.to_schedule_tree(*arguments)


def _check(function: Callable, *arguments: np.ndarray) -> None:
    """Checks that a program returns and writes the same values as Python, without callbacks."""
    expected_arguments = [np.copy(argument) for argument in arguments]
    expected = function(*expected_arguments)
    tree = _tree(function, *arguments)
    assert not any(isinstance(node, tn.PythonCallbackNode) for node in tree.preorder_traversal())
    result = tree.as_sdfg()(*arguments)
    for actual, reference in zip(arguments, expected_arguments):
        assert np.allclose(actual, reference)
    if expected is not None:
        if not isinstance(expected, tuple):
            expected, result = (expected,), (result,)
        assert len(expected) == len(result)
        for actual, reference in zip(result, expected):
            assert np.allclose(np.squeeze(actual), reference)


def _copies(tree: tn.ScheduleTreeRoot) -> int:
    return sum(isinstance(node, tn.CopyNode) for node in tree.preorder_traversal())


# Overlapping reads and writes


def _shifted(a: dace.float64[8]):
    a[1:] = a[:-1] * 2


def _shifted_copy(a: dace.float64[8]):
    a[1:] = a[:-1]


def _shifted_accumulation(a: dace.float64[8]):
    a[1:] += a[:-1]


def _reversed_copy(a: dace.float64[8]):
    a[:] = a[::-1]


def _reversed(a: dace.float64[8]):
    a[:] = a[::-1] + 1


def _reversed_accumulation(a: dace.float64[8]):
    a += a[::-1]


def _reversed_name(a: dace.float64[8]):
    b = a + 1
    b = b[::-1] * 2
    return b


def _element(a: dace.float64[8]):
    a /= a[0]


def _universal_function(a: dace.float64[8]):
    a[1:] = np.sin(a[:-1])


def _output_argument(a: dace.float64[8]):
    np.add(a[:-1], 1, out=a[1:])


def _through_view(a: dace.float64[8]):
    b = a[1:]
    b[:] = a[:-1] + 1


def _loop_dependent(a: dace.float64[8]):
    for i in range(1, 4):
        a[i : i + 4] = a[i - 1 : i + 3] * 2


def _scatter(a: dace.float64[8]):
    indices = np.array([2, 1, 0, 5])
    a[indices] = a[:4]


def _scatter_element(a: dace.float64[8]):
    a[[0, 2, 4]] = a[0] + 1


def _mask(a: dace.float64[8]):
    a[a > 2] = a[0] * 2


@pytest.mark.parametrize(
    "function",
    [
        _shifted,
        _shifted_copy,
        _shifted_accumulation,
        _reversed_copy,
        _reversed,
        _reversed_accumulation,
        _reversed_name,
        _element,
        _universal_function,
        _output_argument,
        _through_view,
        _loop_dependent,
        _scatter,
        _scatter_element,
        _mask,
    ],
)
def test_overlap(function: Callable) -> None:
    _check(function, _vector())


def _subtract_row(a: dace.float64[4, 8]):
    a[:] = a - a[1]


def _reversed_rows(a: dace.float64[4, 8]):
    a[:, :] = a[::-1, ::-1] + a


def _inside_map(a: dace.float64[4, 8]):
    for i in dace.map[0:4]:
        a[i, 1:] = a[i, :-1] * 2


@pytest.mark.parametrize("function", [_subtract_row, _reversed_rows, _inside_map])
def test_overlap_matrix(function: Callable) -> None:
    _check(function, _matrix())


def test_no_unnecessary_copies() -> None:
    def same_elements(a: dace.float64[8]):
        a[:] = a * 2 + 1

    def disjoint(a: dace.float64[8]):
        a[4:] = a[:4] + 1

    def disjoint_views(a: dace.float64[8]):
        b = a[:4]
        c = a[4:]
        b[:] = c * 2

    for function in (same_elements, disjoint, disjoint_views):
        assert _copies(_tree(function, _vector())) == 0
        _check(function, _vector())


# Boolean inversion


def test_boolean_inversion() -> None:
    def program(a: dace.float64[8], b: dace.float64[8]):
        mask = a > 2
        b[~mask] = 0
        return ~mask, ~(a > 2) & (b < 0), np.invert(mask), np.where(~mask, a, b)

    _check(program, _vector(), _vector())


def test_integer_inversion() -> None:
    def program(a: dace.int64[3]):
        return ~a, np.invert(a)

    _check(program, np.array([0, 1, -7]))


def test_boolean_inversion_in_condition() -> None:
    def program(a: dace.float64[8]):
        mask = a > 2
        if ~mask[0]:
            a[0] = 100

    _check(program, _vector())


# Types of expressions over symbols


def test_symbolic_expression_types() -> None:
    @dace.program(use_nextgen=True)
    def program(a: dace.float64[N]):
        inverse = 1.0 / N
        half = N / 2
        scaled = N * 0.25
        root = N**0.5
        third = N // 3
        return inverse, half, scaled, root, third, 1 / N

    result = program(np.zeros(7))
    for actual, expected in zip(result, (1.0 / 7, 3.5, 1.75, 7**0.5, 2, 1.0 / 7)):
        assert np.allclose(actual, expected)
    assert np.issubdtype(result[4].dtype, np.integer)


def test_loop_variable_division() -> None:
    def program(a: dace.float64[8]):
        for i in range(8):
            fraction = i / 4
            if fraction > 0.6:
                a[i] = fraction

    _check(program, _vector())


if __name__ == "__main__":
    for vector_function in (
        _shifted,
        _shifted_copy,
        _shifted_accumulation,
        _reversed_copy,
        _reversed,
        _reversed_accumulation,
        _reversed_name,
        _element,
        _universal_function,
        _output_argument,
        _through_view,
        _loop_dependent,
        _scatter,
        _scatter_element,
        _mask,
    ):
        test_overlap(vector_function)
    for matrix_function in (_subtract_row, _reversed_rows, _inside_map):
        test_overlap_matrix(matrix_function)
    test_no_unnecessary_copies()
    test_boolean_inversion()
    test_integer_inversion()
    test_boolean_inversion_in_condition()
    test_symbolic_expression_types()
    test_loop_variable_division()
