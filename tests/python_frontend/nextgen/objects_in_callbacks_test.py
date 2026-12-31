# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Python objects in callbacks: Code that runs in the interpreter must see the same objects and types as in CPython. Every
program is compared with the same function in the Python interpreter.
"""

import dataclasses
import enum
import math
import warnings
from collections import namedtuple
from typing import Any

import numpy as np
import pytest

import dace

SCALE = 3
WINDOW = slice(1, 3)
WEIGHTS = np.arange(4.0)
COUNTER = 0
NUMPY_GLOBAL = np.float32(2.5)
Pair = namedtuple("Pair", ["first", "second"])  # noqa: PYI024


def types_of(*values):
    """The types of the given values. The interpreter runs it, as DaCe cannot compile it."""
    return " ".join(type(value).__name__ for value in values)


def describe(value):
    return type(value).__name__ + repr(value)


def untyped_array(n):
    return np.arange(float(n)) if n else None


def untyped_list(n):
    return list(range(n)) if n else None


class Vector:
    def __init__(self, x, y):
        self.x, self.y = x, y

    @classmethod
    def unit(cls):
        return cls(1, 0)

    @classmethod
    def of(cls, x, *, y=2):
        return cls(x, y)

    @staticmethod
    def zero():
        return Vector(0, 0)

    def __add__(self, other):
        return Vector(self.x + other.x, self.y + other.y)


class LongVector(Vector):
    @classmethod
    def unit(cls):
        return super().unit()


class WithDefault:
    """The class can be called with the arguments of the class method, so that a mistake does not raise an error."""

    def __init__(self, x=5):
        self.x = x

    @classmethod
    def seven(cls):
        return cls(7)


def class_methods(n):
    v = Vector(n, n) + Vector.unit() + Vector.zero() + Vector.of(n, y=4)
    return v.x, v.y, type(LongVector.unit()).__name__, WithDefault.seven().x


def class_with_protocols(n):
    class Box:
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            return self.items[i] * 10

        def __bool__(self):
            return bool(self.items)

    box = Box(list(range(n)))
    return len(box), box[1], bool(Box([])), bool(box)


def class_with_attributes(n):
    class Base:
        scale = 2
        twice = lambda self, x: 2 * x

        def __init__(self, value):
            self.value = value

        @property
        def scaled(self):
            return self.value * self.scale

        @staticmethod
        def next(x):
            return x + 1

        @classmethod
        def create(cls, x):
            return cls(x)

        def with_global(self):
            return SCALE * self.value

    class Derived(Base):
        def __init__(self, value):
            super().__init__(value + 1)

    base, derived = Base(n), Derived(n)
    names = sorted(each for each in vars(Base) if not each.startswith("__"))
    return base.scaled, Base.next(4), Base.create(3).value, derived.value, base.twice(4), base.with_global(), names


def lambda_in_class(n):
    square = lambda x: x * x

    class Squares:
        def of_three(self):
            return square(3)

        def square(self):
            return -1

    return Squares().of_three() + square(n), Squares().square()


def special_classes(n):
    @dataclasses.dataclass
    class Point:
        x: int
        y: float = 1.5

    class Color(enum.Enum):
        RED = 1
        BLUE = 2

    class Failure(ValueError):
        def __str__(self):
            return "failure"

    try:
        raise Failure()  # noqa: RSE102
    except ValueError as error:
        text = str(error)
    return Point(n) == Point(n, 1.5), Point(n).y, Color.BLUE.value, Color(1).name, text


def globals_in_class(n):
    class Reader:
        __factor = 4
        __product = __factor * 2

        def __init__(self):
            self.weights = WEIGHTS

        def read(self):
            return float(self.weights.sum()), len(WEIGHTS), float(max(WEIGHTS)) * self.__product

        def count(self):
            global COUNTER
            COUNTER += 1
            return COUNTER

    first = COUNTER
    return Reader().read(), Reader().count() - first


def variable_assigned_after_class(n):
    class Reader:
        copy = n

        def read(self):
            return n

        def default(self, n=n):
            return n

    def function():
        result = {}
        result["n"] = n
        return result

    n = 5
    return Reader().read(), Reader().default(), Reader.copy, function()


def loop_variable_assigned_after_class(n):
    k = -1

    class Reader:
        def read(self):
            return k

    reader, values = Reader(), []
    for k in range(3):
        values.append(reader.read())  # noqa: PERF401
    return values


@pytest.mark.parametrize(
    "function",
    [
        class_methods,
        class_with_protocols,
        class_with_attributes,
        lambda_in_class,
        special_classes,
        globals_in_class,
        variable_assigned_after_class,
        loop_variable_assigned_after_class,
    ],
)
def test_classes(function):
    assert dace.program(function)(3) == function(3)


# Nested functions


def call_with_zero(function):
    return {"result": function(0)}


def passed_to_python(A, n: dace.int64):
    def key(i):
        t = n + i
        return -t

    return sorted([3, 1, 2], key=key), max([1, 2], key=key)


def passed_to_inlined_function(A, n: dace.int64):
    def add(i):
        return n + i

    A += 1
    n = n + 4
    A += 1
    return call_with_zero(add)


@pytest.mark.parametrize("function", [passed_to_python, passed_to_inlined_function])
def test_nested_function_as_argument(function):
    first, second = np.ones(3), np.ones(3)
    assert dace.program(function)(first, 1) == function(second, 1)
    np.testing.assert_array_equal(first, second)


# Slices


def slice_of_array(A, n: dace.int64):
    s = slice(1, n)
    n = 7
    return A[s] + 1


def slice_of_list(A, n: dace.int64):
    s = slice(1, n + 1)
    n = 7
    values = untyped_list(10)
    return values[s], values[slice(None, None, 4)], describe(s), values[s.start : s.stop : 2]


def slice_in_tuple(A, n: dace.int64):
    t = (slice(1, n),)
    return A[t] * 2, describe(t)


def slice_of_constants(A, n: dace.int64):
    s = slice(1, 8, 3)
    return A[s], describe(s), describe(WINDOW), A[WINDOW]


def slice_in_loop(A, n: dace.int64):
    result = 0.0
    for i in range(3):
        s = slice(i, i + 2)
        result += A[s].sum()
    return A + result


def slices_of_result(A, n: dace.int64):
    B = untyped_array(6)
    C = B[1:5]
    B[0:2] = 9
    B[2:4] += 1
    A[:4] = B[2:6]
    return C, B, B[1:3].sum(), untyped_list(5)[-2:]


def assert_same(result, expected):
    if isinstance(expected, tuple):
        assert len(result) == len(expected)
        for each, other in zip(result, expected):
            assert_same(each, other)
    elif isinstance(expected, np.ndarray):
        assert result.dtype == expected.dtype
        np.testing.assert_array_equal(result, expected)
    else:
        assert result == expected


@pytest.mark.parametrize(
    "function",
    [slice_of_array, slice_of_list, slice_in_tuple, slice_of_constants, slice_in_loop, slices_of_result],
)
def test_slices(function):
    first, second = np.arange(10.0), np.arange(10.0)
    assert_same(dace.program(function)(first, 4), function(second, 4))
    np.testing.assert_array_equal(first, second)


# Arguments


def described_argument(value):
    return describe(value)


def elements_of_argument(value):
    return value[0] + value[1]


def length_of_argument(value):
    return len(value)


def shape_argument(value):
    return np.zeros(value) + 1


@pytest.mark.parametrize(
    "function, value",
    [
        (described_argument, (1,)),
        (described_argument, (1, 2.5)),
        (described_argument, ()),
        (described_argument, [1, 2]),
        (described_argument, [1, 2.5]),
        (described_argument, [[1], [2, 3]]),
        (described_argument, [2**70]),
        (described_argument, Pair(1, "a")),
        (described_argument, np.array(["a", "b"])),
        (elements_of_argument, (1, 2)),
        (elements_of_argument, ("a", "b")),
        (elements_of_argument, ["a", "b"]),
        (elements_of_argument, [(1,), (2,)]),
        (length_of_argument, (1, 2, 3)),
        (shape_argument, (2, 3)),
    ],
)
def test_sequence_argument(function, value):
    result, expected = dace.program(function)(value), function(value)
    assert_same(result, expected)
    assert type(result) is type(expected)


def test_list_elements_in_argument_are_modified():
    def fill(values):
        values[0][:] = 1

    arrays = [np.zeros(3), np.zeros(3)]
    dace.program(fill)(arrays)
    assert arrays[0].tolist() == [1, 1, 1] and arrays[1].tolist() == [0, 0, 0]


def test_array_as_object():
    def identity(A: dace.pyobject()):
        return A

    A = np.arange(4.0)[::2]
    assert dace.program(identity)(A) is A


def test_default_tuple_has_no_warning():
    @dace.program
    def scaled(A, shape=(2, 3)):
        return A * shape[0]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert scaled(np.ones(2)).tolist() == [2, 2]
    assert not any("is a Python object" in str(each.message) for each in caught)


# Types of scalars


def elements(A, n):
    x = A[0]
    row = A.reshape(2, 2)[0]
    first, second = A[0:2]
    return types_of(x, x * 2, -x, x > 2, not x, abs(x), row[1], first, second, A[A > 0].sum())


def python_numbers(A, n):
    x = A[0]
    k = [1, 2, 3][n]
    return types_of(n, n + 1, float(x), int(x), bool(x), len(A), A.shape[0], A.size, x.item(), k, k * 0.5)


def functions_of_numbers(A, n):
    x = A[0]
    first = types_of(math.sin(n), np.sin(n), np.sqrt(x), min(x, A[1]), max(n, 2))
    return first, types_of(round(x, 1), round(x), np.float32(n), np.allclose(A, A))


def reductions(A, n):
    return types_of(A.sum(), np.max(A), A.mean(), np.argmax(A), np.any(A > 0), np.dot(A, A))


def reassigned(A, n):
    x = n
    x = x + 1
    y = A[0]
    y = y * 2
    if n > 0:
        z = A[0]
    else:
        z = A[1]
    return types_of(x, y, z)


def in_loops(A, n):
    result = ""
    for i in range(2):
        result += types_of(i, A[i], i * 2)
    for value in A[0:2]:
        result += types_of(value)
    return result


def global_number(A, n):
    return types_of(NUMPY_GLOBAL, NUMPY_GLOBAL * A[0], SCALE)


def methods(A, n):
    x = A[3]
    return x.item(), x.dtype.name, x.is_integer(), f"{x!r}"


def shadowed_module(A, n):
    numpy = A[0]
    return types_of(numpy)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "function",
    [
        elements,
        python_numbers,
        functions_of_numbers,
        reductions,
        reassigned,
        in_loops,
        global_number,
        methods,
        shadowed_module,
    ],
)
def test_scalar_types(function, dtype):
    A = np.arange(1, 5).astype(dtype)
    assert dace.program(function)(A, 1) == function(A, 1)


def first_of(values):
    return types_of(values[0], values[1] + 1)


def test_elements_of_list_and_array():
    """The same program can receive a list and an array, whose elements have other types in Python."""
    program = dace.program(first_of)
    for _ in range(2):
        for values in ([1.0, 2.0], np.array([1.0, 2.0]), [1, 2], np.array([1, 2])):
            assert program(values) == first_of(values)


def test_scalar_in_inlined_function():
    @dace.program
    def inner(x, y):
        return types_of(x, y)

    @dace.program
    def outer(A, n):
        return inner(A[0], n)

    assert outer(np.ones(2), 1) == "float64 int"


def test_result_keeps_type_between_callbacks():
    """If two callbacks run as one, the second one receives the object of the first one."""

    def program(A):
        x = A[0]
        first = types_of(x)
        x = x.item()
        return first, types_of(x)

    assert dace.program(program)(np.ones(2)) == program(np.ones(2))


def test_consecutive_statements_with_scalar_are_one_callback():
    received: list[Any] = []

    @dace.program
    def program(A):
        x = A[0] * 2
        received.append(x)
        received.append(x)

    sdfg = program.to_sdfg(np.ones(2))
    assert len(sdfg.callback_sources) == 1
    program(np.ones(2))
    assert [type(each) for each in received] == [np.float64, np.float64]


if __name__ == "__main__":
    pytest.main([__file__])
