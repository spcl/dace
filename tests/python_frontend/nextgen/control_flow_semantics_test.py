# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Differential tests of conditions and loops: every program must have the same effects on its arguments, and return the
same value, as the same function in the Python interpreter, with a given number of callbacks.
"""

import copy
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import dace
from dace.frontend.python.common import DaceSyntaxError
from dace.sdfg.analysis.schedule_tree import treenodes as tn

Vector = dace.float64[8]


@pytest.fixture(autouse=True)
def use_nextgen(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DACE_frontend_use_nextgen", "1")


def _check(function: Callable[..., Any], callbacks: int = 0) -> None:
    """
    Compares a program with the function that it was created from.

    :param function: The function.
    :param callbacks: The number of callbacks that the program may contain.
    """
    args = [np.arange(1.0, 9.0) * (i + 1) for i in range(function.__code__.co_argcount)]
    expected_args = copy.deepcopy(args)
    expected = function(*expected_args)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        program = dace.program(function)
        tree = program.to_schedule_tree(*args)
        result = program(*args)
    for actual_arg, expected_arg in zip(args, expected_args):
        np.testing.assert_allclose(actual_arg, expected_arg)
    if expected is not None:
        results, expected = (value if isinstance(value, (tuple, list)) else (value,) for value in (result, expected))
        for value, expected_value in zip(results, expected, strict=True):
            np.testing.assert_allclose(np.squeeze(value), expected_value)
    assert sum(isinstance(node, tn.PythonCallbackNode) for node in tree.preorder_traversal()) == callbacks


class _Counter:
    """An object that only the interpreter can use."""

    def __init__(self):
        self.count = 0

    def increment(self):
        self.count += 1
        return self.count


def _reverse_and_double(x):
    return x[::-1] * 2


# Conditions


def condition_with_calls(a: Vector):
    if a[0] > 5 or (np.sin(a[1]) > 0 and not np.cos(a[2]) > 0.5) or a[3]:
        a[1] = 5


def condition_guards_index(a: Vector):
    for i in range(8):
        if i > 0 and a[i - 1] > 3:
            a[i] = 0


def condition_guards_index_in_value(a: Vector):
    previous_is_large = False
    for i in range(8):
        previous_is_large = i > 0 and a[i - 1] > 3
        a[i] = previous_is_large


def value_of_boolean_operators(a: Vector):
    a[1] = a[0] and a[2]
    a[2] = a[3] or a[4]
    a[3] = a[0] > 0 and a[5]


def conditional_expressions(a: Vector):
    a[0] = 1 + (a[1] if a[2] > 5 else (2 if a[3] < 0 else np.exp(a[1])))
    a[1] = np.sqrt(a[1] if a[2] > 5 else a[3])
    return a[1] if a[2] > 5 else a[3]


def conditional_expression_in_map(a: Vector):
    b = np.zeros(8)
    for i in dace.map[0:8]:
        b[i] = a[i - 1] if i > 0 else 0
    return b


def conditional_expression_with_arrays(a: Vector, b: Vector):
    x = a if a[2] > 5 else b
    x[1] = 7
    return x + 1


def conditional_expression_with_none(a: Vector):
    value = None
    a[1] = a[0] if value is None else value


def assignment_expressions(a: Vector):
    if (value := a[0] * 2) > 1:
        a[1] = value
    while (first := a[0]) < 4:
        a[0] = first + 1
    a[2] = first


def condition_known_at_compile_time(a: Vector):
    if a.shape[0] == 8:
        return a + 1
    return a[:4]


def branches_with_different_types(a: Vector):
    x = 0
    if a[0] > 0:
        x = 0.5
    if a[1] > 100:
        y = a[2]
    else:
        y = 0
    return x, y


def condition_reads_object(a: Vector):
    values = {"x": 3.0}
    if values["x"] > 2 and a[0] > 0:
        for i in range(8):
            a[i] += 1
    elif values["x"] > 1:
        a[0] = 9


def loop_condition_reads_object(a: Vector):
    counter = _Counter()
    while counter.increment() < 4:
        a[0] += 1


# Loops


def value_changes_type(a: Vector):
    x = 0
    x += 0.5
    y = 3
    y = 0.5 * y
    return x, y


def loop_changes_type(a: Vector):
    x = 0
    y = 1
    for i in range(8):
        for j in range(3):
            y = y + x
            if a[i] > 3:
                x = 0.5
            else:
                x = 2
        a[i] = x
    return x + y


def reduction_changes_type(a: Vector):
    x = 0
    for i in dace.map[0:8]:
        x += a[i] * 0.5
    return x


def loop_changes_type_before_exit(a: Vector):
    x = 0
    for i in range(8):
        if a[i] > 5:
            x = 0.25
            break
        if a[i] == 2:
            x = 0.75
            continue
        x = x + 1
    return x


def name_defined_in_loop_with_exit(a: Vector):
    for i in range(8):
        y = 1
        if a[i] > 5:
            break
        y = 2.5
    return y


def loop_passes_result_to_call(a: Vector):
    x = a
    for i in range(3):
        x = _reverse_and_double(x)
    return x


def loop_exchanges_arrays(a: Vector, b: Vector):
    for i in range(3):
        b[1:7] = a[:6] + a[2:]
        a, b = b, a


def loop_exchanges_copies(a: Vector):
    b = np.copy(a)
    for i in range(5):
        b[1:7] = a[:6] + a[2:]
        a, b = b, a
    return a


def loop_exchanges_scalars(a: Vector):
    x, y = 0, 1
    for i in range(10):
        x, y = y, x + y
    return x


def loop_selects_view(a: Vector):
    part = a[0:2]
    for i in range(1, 4):
        part = a[2 * i : 2 * i + 2]
    part[0] = 5
    return part + 1


def loop_starts_with_none(a: Vector):
    largest = None
    for i in range(8):
        if largest is None or a[i] > largest:
            largest = a[i]
    return largest


def break_in_else_of_nested_loop(a: Vector):
    for i in range(3):
        for j in range(2):
            a[j] += 1
        else:
            break
    else:
        a[3] = 100


# Bounds of loops


def bound_changes_in_loop(a: Vector):
    n = 3
    for i in range(n):
        n = n + 1
        a[i] = n
    return n


def bound_element_changes_in_loop(a: Vector):
    bounds = np.zeros(2, dtype=np.int64)
    bounds[0] = 4
    for i in range(bounds[0]):
        bounds[0] = 1
        a[i] = 0


# Return values


def return_from_loop(a: Vector):
    for i in range(3):
        for j in range(3):
            if i * j == 2:
                return i * 10 + j
        a[i] = 0
    return 0


def return_list(a: Vector):
    return [a[0], a[1]]


def return_sum(a: Vector):
    return sum(a[i] * i for i in range(8) if a[i] > 3)


def any_and_all(a: Vector):
    x = any(v > 7 for v in a)
    y = all(v > 7 for v in a)
    if any(v < 0 for v in a) or x:
        a[0] = 50
    return x, y


def return_from_interpreter(a: Vector):
    return float(str(a[0]))


def return_values_of_different_types(a: Vector):
    if a[0] < 0:
        return 1
    return 2.5


def return_tuples_of_different_types(a: Vector):
    n = np.int64(3)
    if a[0] > 3:
        return n, a[0]
    return a[1], n


def return_shape(a: Vector):
    part = a[1:]
    return part.shape


# New values for the names of arguments


def argument_name_gets_new_value(a: Vector):
    a[1] = 5
    a = a - 1
    a[2] = 9
    return a


def argument_name_gets_new_value_in_loop(a: Vector):
    for _ in range(3):
        a = a + 1
    a[0] = 5
    return a


def argument_name_gets_new_value_in_branch(a: Vector):
    if a[0] > 0:
        a = a * 2
    return a


def argument_name_gets_other_argument(a: Vector, b: Vector):
    a = b
    a[0] = 7


def argument_name_gets_new_value_in_callback(a: Vector):
    try:
        a = a * 2
    except ValueError:
        pass
    a[0] = 7
    return a


def argument_changes_in_place(a: Vector):
    a += 1
    a[:] = a * 2


PROGRAMS = [
    condition_with_calls,
    condition_guards_index,
    condition_guards_index_in_value,
    value_of_boolean_operators,
    conditional_expressions,
    conditional_expression_in_map,
    conditional_expression_with_arrays,
    conditional_expression_with_none,
    assignment_expressions,
    condition_known_at_compile_time,
    branches_with_different_types,
    value_changes_type,
    loop_changes_type,
    reduction_changes_type,
    loop_changes_type_before_exit,
    name_defined_in_loop_with_exit,
    loop_passes_result_to_call,
    loop_exchanges_arrays,
    loop_exchanges_copies,
    loop_exchanges_scalars,
    loop_selects_view,
    break_in_else_of_nested_loop,
    bound_changes_in_loop,
    bound_element_changes_in_loop,
    return_from_loop,
    return_list,
    return_sum,
    return_values_of_different_types,
    return_tuples_of_different_types,
    return_shape,
    any_and_all,
    argument_name_gets_new_value,
    argument_name_gets_new_value_in_loop,
    argument_name_gets_new_value_in_branch,
    argument_name_gets_other_argument,
    argument_changes_in_place,
]

#: Programs in which the interpreter evaluates a condition or a loop, with the number of callbacks
PROGRAMS_WITH_CALLBACKS = [
    (condition_reads_object, 2),
    (loop_condition_reads_object, 2),
    (loop_starts_with_none, 1),
    (return_from_interpreter, 1),
    (argument_name_gets_new_value_in_callback, 1),
]


@pytest.mark.parametrize("function", PROGRAMS, ids=lambda function: function.__name__)
def test_native(function: Callable[..., Any]):
    _check(function)


@pytest.mark.parametrize("function, callbacks", PROGRAMS_WITH_CALLBACKS)
def test_with_callbacks(function: Callable[..., Any], callbacks: int):
    _check(function, callbacks)


def test_return_string():
    @dace.program
    def name(a: Vector):
        a[0] = 2
        return "abc"

    a = np.ones(8)
    assert name(a) == "abc"
    assert a[0] == 2


def test_return_in_map():
    @dace.program
    def find(a: Vector):
        for i in dace.map[0:8]:
            if a[i] > 2:
                return i
        return -1

    with pytest.raises(DaceSyntaxError, match="return"):
        find.to_sdfg()


def test_return_arrays_of_different_types():
    @dace.program
    def choose(a: Vector, n: int):
        if n > 3:
            return np.arange(8)
        return a

    a = np.ones(8)
    assert np.array_equal(choose(a, 4), np.arange(8))
    assert np.array_equal(choose(a, 3), a)


def _return_on_one_path(a: Vector):
    if a[0] > 3:
        return a[0]


def _unused_value_of_argument(a: Vector, b: Vector):
    b[0] = 1
    a = b * 2


def _step_with_unknown_direction(a: Vector, n: int):
    for i in range(0, 8, n):
        a[i] = 0


def _type_hint_that_changes_value(a: Vector):
    x: int = a[0] / 2
    a[0] = x


@pytest.mark.parametrize(
    "function, message",
    [
        (_return_on_one_path, "does not return a value on every path"),
        (_unused_value_of_argument, 'The new value of "a" is not used'),
        (_step_with_unknown_direction, "depends on the sign of its step"),
        (_type_hint_that_changes_value, 'The type hint of "x" is ignored'),
    ],
)
def test_warnings(function: Callable[..., Any], message: str):
    """The behavior of compiled programs that differs from Python."""
    with pytest.warns(UserWarning, match=message):
        dace.program(function).to_schedule_tree()


def test_no_warnings():
    """Programs that are similar to those of :func:`test_warnings`, without a difference to Python."""

    @dace.program
    def no_difference(a: Vector, n: int):
        x: float = n
        for i in range(8, 0, -2):
            x += i
        a = a + x
        while True:
            if a[0] > 3:
                return a[1]
            a[0] += 1

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        no_difference.to_schedule_tree()


if __name__ == "__main__":
    for program in PROGRAMS:
        test_native(program)
    for program, number in PROGRAMS_WITH_CALLBACKS:
        test_with_callbacks(program, number)
    test_return_string()
    test_return_in_map()
    test_return_arrays_of_different_types()
    test_warnings(_return_on_one_path, "does not return a value on every path")
    test_warnings(_unused_value_of_argument, 'The new value of "a" is not used')
    test_warnings(_step_with_unknown_direction, "depends on the sign of its step")
    test_warnings(_type_hint_that_changes_value, 'The type hint of "x" is ignored')
    test_no_warnings()
