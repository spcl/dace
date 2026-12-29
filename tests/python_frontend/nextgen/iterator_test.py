# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests loops over arrays, iterators, and generators: they have to compute the same values as in Python, and only ask the
interpreter for items that generated code cannot compute.
"""

import inspect
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest

import dace
from dace.sdfg.analysis.schedule_tree import treenodes as tn


class Countdown:
    def __init__(self, n):
        self.n = n

    def __iter__(self):
        return self

    def __next__(self):
        if self.n <= 0:
            raise StopIteration
        self.n -= 1
        return self.n


class TypedCountdown(Countdown):
    def __iter__(self) -> "TypedCountdown":
        return self

    def __next__(self) -> int:
        return super().__next__()


class TypedPairs:
    def __init__(self, n):
        self.n = n

    def __iter__(self) -> Iterator[tuple[int, float]]:
        return iter([(i, i + 1.5) for i in range(self.n)])


class Pairs:
    """Iterates with a generator."""

    def __init__(self, n):
        self.n = n

    def __iter__(self):
        for i in range(self.n):
            yield i, i + 1.5


class ByPosition:
    def __getitem__(self, index):
        if index >= 3:
            raise IndexError
        return index * 2


PAIRS = Pairs(3)


def squares(n):
    for i in range(n):
        yield i * i


def typed_squares(n) -> Iterator[int]:
    i = 0
    while i < n:
        yield i * i
        i += 1


def rows(n, scale=2.0):
    for i in range(n):
        yield np.full(8, float(i)) * scale


# Loops over positions


def named_range(a: dace.float64[8]):
    positions = range(8)
    for i in positions:
        a[i] += i


def range_of_argument(a: dace.float64[8], n: int):
    positions = range(n)
    for i in positions:
        for j in positions:
            a[i] += j


def reversed_range(a: dace.float64[8]):
    for i in reversed(range(1, 8)):
        a[i] = a[i - 1]


def iter_of_range(a: dace.float64[8]):
    for i in iter(range(8)):
        a[i] += i


def zipped_ranges(a: dace.float64[8]):
    for i, j in zip(range(2, 8, 2), range(7, 0, -3)):
        a[i] += j


def elements(a: dace.float64[8]):
    result = 0.0
    for value in a:
        result = result * 0.5 + value
    return result


def nested_functions(a: dace.float64[8], b: dace.float64[8]):
    for i, (v, w) in enumerate(zip(a, reversed(b)), start=1):
        a[i - 1] = v * w + i


def matrix_rows(m: dace.float64[4, 8]):
    for row in m:
        row += 1


def matrix_columns(m: dace.float64[4, 8]):
    result = 0.0
    for column in m.T:
        result = result * 0.5 + column[1]
    return result


def unpacked_rows(m: dace.float64[4, 8]):
    result = 0.0
    for v0, v1, v2, v3, v4, v5, v6, v7 in m:
        result += v0 * v7
    return result


def list_of_arrays(a: dace.float64[8], b: dace.float64[8]):
    arrays = [a, b]
    for array in arrays:
        array[0] = 5


def list_of_numbers(a: dace.float64[8]):
    positions = [1, 3, 5]
    for i in positions:
        if a[i] > 5:
            break
        a[i] = 0


def generator_expression(a: dace.float64[8]):
    i = 5
    for value in (a[i] * 2 for i in range(8) if a[i] > 3):
        a[0] += value
    a[i] = 0


def generator_expression_of_pairs(a: dace.float64[8], b: dace.float64[8]):
    for v, w in ((x, y) for x, y in zip(a, b) if x > 2):
        a[0] += v * w


def iterable_changes_name(a: dace.float64[8]):
    result = 0.0
    x = a + 1
    for value in x:
        x = np.zeros(8)
        result += value
    return result, x


# Variables of loops


def variable_after_loop(a: dace.float64[8]):
    for i, v in enumerate(a):
        a[i] = v + 1
    return i, v


def variable_after_break(a: dace.float64[8]):
    for i in range(8):
        if a[i] > 4:
            break
    a[i] = 100
    return i


def variable_after_empty_loop(a: dace.float64[8], n: int):
    i = 3
    for i in range(n, 2):
        a[i] = 0
    return i


def loop_changes_variable(a: dace.float64[8]):
    for i in range(4):
        i = i + 4
        a[i] = 1


def nested_loops_with_same_variable(a: dace.float64[8]):
    result = 0
    for i in range(3):
        for i in range(2):
            result += i
        result += 10 * i
    return result


def shared_array_in_loop(a: dace.float64[8]):
    x = a + 1
    y = x
    for _ in range(3):
        x = x * 2
    return x, y


# Generators


def generator_function(a: dace.float64[8]):
    for i in squares(3):
        a[i] += 1


def generator_with_break(a: dace.float64[8]):
    for i in squares(8):
        if i > 5:
            break
        a[i] = 0


def generator_with_while(a: dace.float64[8]):
    for i in typed_squares(3):
        a[i] += 1


def generator_of_arrays(a: dace.float64[8]):
    for row in rows(3):
        a += row


def object_with_generator(a: dace.float64[8]):
    for i, v in PAIRS:
        a[i] += v


# Iterators in Python


def typed_iterator(a: dace.float64[8]):
    countdown = TypedCountdown(6)
    for i in countdown:
        if i == 2:
            break
        if i == 4:
            continue
        a[i] += 1


def typed_iterator_of_pairs(a: dace.float64[8]):
    for i, v in TypedPairs(4):
        a[i] += v


def untyped_iterator(a: dace.float64[8]):
    for i in Countdown(4):
        a[i] += 1


def iteration_by_position(a: dace.float64[8]):
    for i in ByPosition():
        a[i] += 1


def next_of_generator(a: dace.float64[8]):
    generator = squares(4)
    a[0] = next(generator)
    a[1] = next(generator)


def next_of_typed_generator(a: dace.float64[8]):
    generator = typed_squares(4)
    x = next(generator)
    y = next(generator)
    for i in range(8):
        a[i] += x + y


PROGRAMS = [
    named_range,
    range_of_argument,
    reversed_range,
    iter_of_range,
    zipped_ranges,
    elements,
    nested_functions,
    matrix_rows,
    matrix_columns,
    unpacked_rows,
    list_of_arrays,
    list_of_numbers,
    generator_expression,
    generator_expression_of_pairs,
    iterable_changes_name,
    variable_after_loop,
    variable_after_break,
    variable_after_empty_loop,
    loop_changes_variable,
    nested_loops_with_same_variable,
    shared_array_in_loop,
    generator_function,
    generator_with_break,
    generator_with_while,
    generator_of_arrays,
    object_with_generator,
]

PROGRAMS_WITH_CALLBACKS = [
    (typed_iterator, 2),  # Creating the iterator, and each item
    (typed_iterator_of_pairs, 2),
    (untyped_iterator, 1),
    (iteration_by_position, 1),
    (next_of_generator, 1),
    (next_of_typed_generator, 2),
]

_ARGUMENTS = {
    "a": lambda: np.arange(1.0, 9.0),
    "b": lambda: np.arange(1.0, 9.0) * 3,
    "m": lambda: np.arange(32.0).reshape(4, 8).copy(),
    "n": lambda: 5,
}


def _check(function: Callable[..., Any], callbacks: int) -> None:
    """Compares a program to Python, and checks its number of callbacks."""
    names = list(inspect.signature(function).parameters)
    expected_arguments, arguments = [[_ARGUMENTS[name]() for name in names] for _ in range(2)]
    program = dace.program(function)
    tree = program.to_schedule_tree(*arguments)
    assert sum(isinstance(node, tn.PythonCallbackNode) for node in tree.preorder_traversal()) <= callbacks

    expected = function(*expected_arguments)
    result = program(*arguments)
    expected = expected if isinstance(expected, tuple) else (() if expected is None else (expected,))
    result = result if isinstance(result, tuple) else (() if result is None else (result,))
    assert len(expected) == len(result)
    for expected_value, value in zip([*expected, *expected_arguments], [*result, *arguments]):
        assert np.allclose(np.squeeze(expected_value), np.squeeze(value))


@pytest.mark.parametrize("function", PROGRAMS, ids=lambda function: function.__name__)
def test_native_iteration(function: Callable[..., Any]) -> None:
    _check(function, callbacks=0)


@pytest.mark.parametrize(
    "function, callbacks",
    PROGRAMS_WITH_CALLBACKS,
    ids=lambda value: value.__name__ if callable(value) else None,
)
def test_iteration_in_python(function: Callable[..., Any], callbacks: int) -> None:
    _check(function, callbacks)


def test_body_with_typed_iterator_is_compiled() -> None:
    """If a type hint declares the items with a DaCe type, only obtaining an item runs in the interpreter."""

    class DeclaredCountdown(Countdown):
        def __iter__(self) -> "DeclaredCountdown":
            return self

        def __next__(self) -> dace.int64:
            return super().__next__()

    DeclaredCountdown.__iter__.__annotations__["return"] = DeclaredCountdown  # The class is not a global name

    def program(a: dace.float64[8]):
        for i in DeclaredCountdown(6):
            a[i] += 1

    tree = dace.program(program).to_schedule_tree()
    loop = next(node for node in tree.preorder_traversal() if isinstance(node, tn.WhileScope))
    assert sum(isinstance(node, tn.PythonCallbackNode) for node in loop.preorder_traversal()) == 1
    assert any(isinstance(node, tn.TaskletNode) for node in loop.preorder_traversal())


def test_object_changes_between_calls() -> None:
    pairs = Pairs(2)

    @dace.program
    def accumulate(a: dace.float64[8]):
        for i, v in pairs:
            a[i] += v

    a = np.zeros(8)
    accumulate(a)
    pairs.n = 4
    accumulate(a)
    assert a.tolist() == [3.0, 5.0, 3.5, 4.5, 0.0, 0.0, 0.0, 0.0]


def test_next_of_exhausted_generator() -> None:
    @dace.program
    def exhausted(a: dace.float64[8]):
        generator = squares(0)
        a[0] = next(generator)

    with pytest.raises(StopIteration):
        exhausted(np.zeros(8))


class ListOfArrays:
    """Loops that modify the arrays in a list, together with other items."""

    def __init__(self) -> None:
        self.first, self.second = np.arange(6.0), np.arange(6.0) * 2
        self.arrays = [self.first, self.second]
        self.values = np.arange(5.0)

    @dace.method
    def with_values(self):
        for value, array in zip(self.values, self.arrays):
            array[0] = value + 1

    @dace.method
    def with_position(self):
        for i, array in enumerate(self.arrays, 3):
            array[i] = i

    @dace.method
    def backwards(self):
        for i, array in enumerate(reversed(self.arrays)):
            array[:] = array * 2 + i

    @dace.method
    def nested(self):
        for value, (i, array) in zip(self.values, enumerate(self.arrays)):
            array[i] = value + 7

    @dace.method
    def left_early(self):
        for i, array in enumerate(self.arrays):
            if array[1] > 1.5:
                break
            array[0] = 9


@pytest.mark.parametrize("name", ["with_values", "with_position", "backwards", "nested", "left_early"])
def test_modify_arrays_in_list(name: str) -> None:
    result, expected = ListOfArrays(), ListOfArrays()
    if name != "left_early":
        assert not getattr(result, name).to_sdfg().callback_objects
    getattr(result, name)()
    getattr(ListOfArrays, name).f(expected)
    assert np.allclose(result.first, expected.first)
    assert np.allclose(result.second, expected.second)


def test_items_with_strings() -> None:
    names = []

    @dace.program
    def program(a: dace.float64[4]):
        for name, factor in zip(["x", "y"], [2.0, 3.0]):
            names.append(name)
            a[:] = a * factor

    a = np.ones(4)
    program(a)
    assert np.allclose(a, 6) and names == ["x", "y"]


if __name__ == "__main__":
    for program in PROGRAMS:
        test_native_iteration(program)
    for program, number in PROGRAMS_WITH_CALLBACKS:
        test_iteration_in_python(program, number)
    test_body_with_typed_iterator_is_compiled()
    test_object_changes_between_calls()
    test_next_of_exhausted_generator()
    for method in ("with_values", "with_position", "backwards", "nested", "left_early"):
        test_modify_arrays_in_list(method)
    test_items_with_strings()
