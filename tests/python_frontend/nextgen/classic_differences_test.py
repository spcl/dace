# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
A record of programs in which the classic frontend does not behave as Python and NumPy do. This frontend must run all of
them correctly, or reject them (see ``REJECTED``). ``doc/frontend/differences.rst`` describes them for users.

``python classic_differences_test.py`` prints the outcome of each program with both frontends.
"""

import copy
import math
import os
import subprocess
import sys
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import dace

F4 = dace.float64[4]
F8 = dace.float64[8]
F34 = dace.float64[3, 4]
I4 = dace.int64[4]

#: The programs by category
PROGRAMS: dict[str, list[Callable]] = {}
#: Prints the calls that Python functions receive
LOG: list[Any] = []


def program(category: str) -> Callable[[Callable], Callable]:
    """Adds a function to the record."""

    def add(function: Callable) -> Callable:
        PROGRAMS.setdefault(category, []).append(function)
        return function

    return add


def arguments(function: Callable) -> dict[str, Any]:
    values = {
        "a": np.array([1.0, 2.0, 3.0, 4.0]),
        "b": np.arange(8.0) - 2,
        "m": np.arange(12.0).reshape(3, 4) - 4,
        "n": np.array([3, 1, 2, 2]),
        "k": 3,
        "one": -1,
        "x": 1.5,
    }
    return {name: copy.deepcopy(values[name]) for name in function.__annotations__ if name != "return"}


# ---- Types of variables


@program("Types")
def accumulate_in_integer(a: F4):
    total = 0
    for i in range(4):
        total = total + a[i] / 4
    return total


@program("Types")
def type_changes_in_branch(a: F4):
    result = 0
    if a[0] > 0:
        result = 1.5
    return result


@program("Types")
def type_changes_between_returns(a: F4):
    if a[0] < 0:
        return 1
    return 2.5


@program("Types")
def maximum_from_integer(a: F4):
    largest = 0
    for i in range(4):
        if a[i] > largest:
            largest = a[i] / 8
    return largest


@program("Types")
def large_integers(a: F4):
    value = 3000000000
    return value * 2


@program("Types")
def integer_overflow_of_literals(a: F4):
    value = 2000000000
    return value + value


@program("Types")
def complex_literal(a: F4):
    value = 1 + 2j
    return value * a[1]


@program("Types")
def math_function_of_integer(a: F4):
    return math.sqrt(3)


@program("Types")
def math_function_of_symbolic_integer(k: dace.int64):
    return math.sin(k)


@program("Types")
def comparison_with_unsigned(k: dace.int64):
    value = np.uint32(1)
    return k - 5 < value


# ---- Loops


@program("Loops")
def loop_variable_after_loop(a: F4):
    for i in range(4):
        a[i] += 1
    return i


@program("Loops")
def loop_variable_after_loop_with_step(a: F4):
    for i in range(0, 4, 3):
        a[i] += 1
    return i


@program("Loops")
def loop_variable_after_empty_loop(a: F4):
    i = 7
    for i in range(4, 2):
        a[i] += 1
    return i


@program("Loops")
def bound_changes_in_loop(a: F4, k: dace.int64):
    for i in range(k):
        k = 1
        a[i] = 0


@program("Loops")
def step_of_unknown_sign(a: F4, one: dace.int64):
    for i in range(3, -1, one):
        a[i] = i * 2


@program("Loops")
def loop_variable_changes_in_loop(a: F4):
    for i in range(3):
        i = i + 2
        a[0] += i


@program("Loops")
def loop_variable_in_own_bounds(a: F4):
    for i in range(2):
        a[i] += 1
    for i in range(i, i + 3):
        a[i] += 2


@program("Loops")
def swap_in_loop(a: F4):
    previous, current = 0, 1
    for i in range(6):
        previous, current = current, previous + current
    return current


# ---- Indices and slices


@program("Indices")
def index_keeps_dimension(m: F34):
    return m[0:1, :]


@program("Indices")
def index_keeps_last_dimension(m: F34):
    return m[:, 3:4]


@program("Indices")
def reversed_slice(a: F4):
    return a[::-1] * 1


@program("Indices")
def reversed_slice_of_columns(m: F34):
    return m[:, 2:0:-1] + 1


@program("Indices")
def negative_index_in_loop(b: F8):
    for i in range(1, 4):
        b[-i] = i


@program("Indices")
def slice_to_scalar_bound(a: F4, k: dace.int64):
    result = a[:k] + 1
    return result.sum()


@program("Indices")
def index_array_with_new_axis(m: F34):
    rows = np.array([0, 2])
    return m[rows[:, None], rows]


@program("Indices")
def tuple_as_index(m: F34):
    position = (1, 2)
    return m[position]


@program("Indices")
def boolean_selection(b: F8):
    return b[b > 0]


@program("Indices")
def permutation_in_place(n: I4, a: F4):
    order = np.array([3, 0, 1, 2])
    a[:] = a[order]


@program("Indices")
def slice_object(a: F4):
    part = slice(1, 3)
    a[part] = 0


@program("Indices")
def negative_index_at_run_time(b: F8, one: dace.int64):
    b[one] = b[one - 1] * 2


@program("Indices")
def negative_index_in_tasklet(b: F8, one: dace.int64):
    with dace.tasklet:
        element << b[one]
        result >> b[0]
        result = element + 1


@program("Indices")
def reversed_index_in_loop(b: F8):
    for i in range(8):
        b[7 - i] += i


@program("Indices")
def loop_variable_and_map_parameter(m: F34):
    for i in range(3):
        row = m[i]
        factor = i + 1
        for i in dace.map[0:4]:
            row[i] = row[i] * factor


# ---- Overlapping reads and writes


@program("Overlap")
def shift(b: F8):
    b[1:] = b[:-1] * 2


@program("Overlap")
def shift_and_add(b: F8):
    b[1:] += b[:-1]


@program("Overlap")
def subtract_own_row(m: F34):
    m -= m[0]


@program("Overlap")
def swap_elements(a: F4):
    a[0], a[1] = a[1], a[0]


@program("Overlap")
def reverse_in_place(a: F4):
    a[:] = a[::-1]


@program("Overlap")
def transpose_is_a_view(m: F34):
    transposed = m.T
    transposed[0, 1] = 99


# ---- Functions and arguments


@dace.program
def _increment(value: dace.float64):
    value = value + 1
    return value


@program("Calls")
def scalar_argument_is_a_copy(a: F4):
    value = a[0]
    result = _increment(value)
    return value * 10 + result


@program("Calls")
def argument_order(a: F4):
    value = x = a[1] * 2
    return value + x


@program("Calls")
def argument_is_reassigned(a: F4):
    a = a + 1
    a[0] = 100
    return a


@program("Calls")
def view_of_previous_value(a: F4):
    x = a + 1
    y = x[0:2]
    x = a * 2
    return y


def _identity(value):
    return value


@program("Calls")
def function_returns_argument(a: F4):
    b = _identity(a)
    b[0] = 7


@program("Calls")
def formatted_string(a: F4):
    LOG.append(f"{a[0]:.2f}")


def _fill(row, value):
    row[:] = value


@program("Calls")
def python_function_writes_to_argument(m: F34):
    for i in range(3):
        _fill(m[i], i)
    m[0] = m[1] * 2


@program("Calls")
def python_function_in_map(m: F34):
    for i in dace.map[0:3]:
        _fill(m[i], i)


def _fail(value):
    raise ValueError(str(value))


@program("Calls")
def exception_in_python_function(a: F4):
    _fail(a[0])
    a[1] = 100


# ---- Expressions


@program("Expressions")
def value_of_or(n: I4):
    value = n[0] or 5
    return value


@program("Expressions")
def value_of_and(n: I4):
    value = n[0] and n[2]
    return value


@program("Expressions")
def comparison_chain(a: F4):
    return 0 < a[0] < a[1]


@program("Expressions")
def comparison_in_single_precision(x: dace.float64):
    return np.full((2,), 0.7, dtype=np.float32) == 0.7


@program("Expressions")
def maximum_with_nan(a: F4):
    return max(a[0], a[1] * np.nan)


@program("Expressions")
def round_half_to_even(x: dace.float64):
    return round(x + 1)


@program("Expressions")
def match_statement(k: dace.int64, a: F4):
    match k:
        case 1:
            a[0] = 10
        case 2 | 3:
            a[0] = 20
        case _:
            a[0] = 30


@program("Expressions")
def string_comparison(a: F4):
    mode = "add"
    if mode == "add":
        a[0] += 1


@program("Expressions")
def generator_expression(a: F4):
    return sum(a[i] for i in range(4))


@program("Expressions")
def not_of_constant(a: F4):
    flag = False
    if not flag:
        a[0] = 50


@program("Expressions")
def failing_assertion(k: dace.int64, a: F4):
    assert k > 7
    a[0] = 1


# ---- NumPy functions


@program("NumPy")
def sum_of_booleans(b: F8):
    return np.sum(b > 0)


@program("NumPy")
def mean_of_booleans(b: F8):
    return np.mean(b > 0)


@program("NumPy")
def mean_of_integers(n: I4):
    return n.mean()


@program("NumPy")
def mean_of_axis(m: F34):
    return m.mean(axis=0)


@program("NumPy")
def argmax_of_equal_values(n: I4):
    return np.argmax(n == 2)


@program("NumPy")
def rint_half_to_even(b: F8):
    return np.rint(b + 0.5)


@program("NumPy")
def trace_with_einsum(m: F34):
    return np.einsum("ii", m[:, :3])


@program("NumPy")
def column_stack(a: F4):
    return np.column_stack((a, a * 2))


@program("NumPy")
def reshape_of_columns(m: F34):
    return m[:, 1:3].reshape(6)


@program("NumPy")
def dot_of_matrix_and_vector(m: F34, a: F4):
    return np.dot(m, a)


@program("NumPy")
def floor_divide_negative(n: I4):
    return -n // 2


@program("NumPy")
def modulo_of_negative(n: I4):
    return -n % 3


@program("NumPy")
def invert_booleans(a: F4):
    return np.invert(a > 2)


@program("NumPy")
def integer_array_plus_float(n: I4):
    n += 0.5


@program("NumPy")
def trace_of_product_with_einsum(m: F34):
    return np.einsum("ij,ji->", m, m.T)


@program("NumPy")
def write_to_transposed_row(m: F34):
    column = np.transpose(m)[1]
    column[:] = 5


@program("NumPy")
def masked_update_from_array(b: F8):
    mask = b > 1
    b[mask] = b[mask] ** 2 + 1


@program("NumPy")
def array_shrinks_in_loop(b: F8, k: dace.int64):
    c = b * 2
    for i in range(k):
        c = c[1:]
    return np.sum(c)


@program("NumPy")
def assigned_shape(m: F34):
    c = m * 2
    c.shape = (4, 3)
    return c[1]


@program("NumPy")
def index_grid(m: F34):
    rows, columns = np.mgrid[0:2, 0:3]
    return m[rows, columns] + columns


@program("Calls")
def update_through_object(a: F4):
    values = dict(first=a)
    a += values["first"]
    a = a + values["first"]
    return a


class Settings:
    def __init__(self):
        self.factor: float = 1

    def set_factor(self, value):
        self.factor = value


SETTINGS = Settings()


@program("Calls")
def attribute_after_update(a: F4):
    SETTINGS.set_factor(5)
    a *= SETTINGS.factor
    SETTINGS.set_factor(1)
    return a + SETTINGS.factor


ALL = [function for functions in PROGRAMS.values() for function in functions]


def run(function: Callable, compiled: Callable | None = None) -> tuple:
    """Returns the results of a call, the arguments after it, the log, and the type of the exception, if any."""
    LOG.clear()
    values = arguments(function)
    try:
        result, error = (compiled or function)(**values), None
    except Exception as exception:
        result, error = None, exception
    return result, values, list(LOG), error


def same(first: Any, second: Any) -> bool:
    """Compares values, shapes (a number equals an array with one element) and kinds of types."""
    if first is None or second is None:
        return first is second
    first, second = np.asarray(first), np.asarray(second)
    first, second = first.reshape(first.shape or (1,)), second.reshape(second.shape or (1,))
    return first.shape == second.shape and first.dtype.kind == second.dtype.kind and np.allclose(first, second)


def outcome(function: Callable) -> str:
    """Compares a program to Python: Returns "correct", "wrong", or "rejected" with the error."""
    expected, expected_values, expected_log, expected_error = run(function)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result, values, log, error = run(function, dace.program(function))
    if error is not None:
        if type(error) is type(expected_error) and str(error) == str(expected_error):
            return "correct"
        return "rejected" if expected_error is None else "correct"
    is_same = expected_error is None and same(result, expected) and log == expected_log
    return "correct" if is_same and all(same(values[name], expected_values[name]) for name in values) else "wrong"


#: Programs that this frontend rejects with an error message, as they are not possible in a compiled program
REJECTED = [boolean_selection]


@pytest.mark.parametrize("function", ALL, ids=lambda function: function.__name__)
def test_behaves_as_python(function, monkeypatch):
    monkeypatch.setenv("DACE_frontend_use_nextgen", "1")
    assert outcome(function) == ("rejected" if function in REJECTED else "correct")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print("\noutcome:", outcome(globals()[sys.argv[1]]))
        sys.exit()
    for category, functions in PROGRAMS.items():
        for function in functions:
            outcomes = []
            for use_nextgen in ("0", "1"):  # In other processes, as wrong programs may crash
                environment = {**os.environ, "DACE_frontend_use_nextgen": use_nextgen}
                command = [sys.executable, __file__, function.__name__]
                output = subprocess.run(command, capture_output=True, text=True, env=environment).stdout
                outcomes.append(output.rsplit("outcome: ", 1)[-1].strip() if "outcome: " in output else "crashes")
            print(f"{category:12} {function.__name__:42} classic: {outcomes[0]:9} nextgen: {outcomes[1]}", flush=True)
