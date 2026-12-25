# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Differential tests of Python features: every program must have the same effects on its arguments, and return the same
value, as the same function in the Python interpreter.
"""

import copy
import re
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import dace
from dace.frontend.python import nextgen
from dace.frontend.python.nextgen.common import TreeVerificationError, UnsupportedFeatureError
from dace.frontend.python.nextgen.verify import verify_tree
from dace.properties import CodeBlock
from dace.sdfg.analysis.schedule_tree import treenodes as tn

Vector = dace.float64[4]


def _vector() -> np.ndarray:
    return np.array([1.0, 2.0, 3.0, 4.0])


def _check(function: Callable[..., Any], *args: Any) -> None:
    """
    Compares a program with the function that it was created from.

    :param function: The function.
    :param args: The arguments to call it with.
    """
    expected_args = copy.deepcopy(args)
    expected = function(*expected_args)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = dace.program(function)(*args)
    for actual_arg, expected_arg in zip(args, expected_args):
        np.testing.assert_allclose(actual_arg, expected_arg)
    if expected is not None:
        np.testing.assert_allclose(np.squeeze(result), expected)


def _callbacks(function: Callable[..., Any]) -> list[tn.PythonCallbackNode]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree = nextgen.parse_program(dace.program(function))
    return [node for node in tree.preorder_traversal() if isinstance(node, tn.PythonCallbackNode)]


# Functions that run in the Python interpreter


def _add_in_place(array, value):
    try:
        array[:] += value
    finally:
        pass


def _total(array) -> dace.float64:
    try:
        return float(sum(array))
    finally:
        pass


@dace.readonly
def _readonly_total(array):
    try:
        return sum(array)
    finally:
        pass


def _make_dictionary():
    return {"key": 3}


def _text_length(text) -> dace.int64:
    try:
        return len(text)
    finally:
        pass


def test_callback_modifies_array_between_uses():

    def program(a: Vector):
        b = a * 2
        _add_in_place(b, 1)
        a[0] = b[0] * 2
        _add_in_place(b, a[0])
        a[1] = b[1]

    _check(program, _vector())


def test_callback_modifies_view():

    def program(a: Vector):
        view = a[1:3]
        _add_in_place(view, 10)
        a[0] = a[1] + a[2]

    _check(program, _vector())


def test_readonly_function():

    def modifies(a: Vector):
        _add_in_place(a, 1)

    def reads(a: Vector):
        total: dace.float64 = _readonly_total(a)
        a[0] = total

    def prints(a: Vector):
        print(a)

    assert [node.modified_arrays for node in _callbacks(modifies)] == [["a"]]
    assert [node.modified_arrays for node in _callbacks(reads)] == [[]]
    assert [node.modified_arrays for node in _callbacks(prints)] == [[]]
    _check(modifies, _vector())
    _check(reads, _vector())


def test_map_with_only_callbacks():
    calls = []

    @dace.readonly
    def record(value):
        try:
            calls.append(value)
        finally:
            pass

    def program(a: Vector):
        for i in dace.map[0:4] @ dace.ScheduleType.Sequential:
            record(a[i])

    _check(program, _vector())
    assert calls == [1.0, 2.0, 3.0, 4.0] * 2


def test_generator_and_comprehension():

    def program(a: Vector):
        scale = 3
        total: dace.float64 = sum(a[k] * scale for k in range(4))
        doubled = [value * 2 for value in a]
        a[0] = total + len(doubled)

    _check(program, _vector())


def test_name_that_is_shadowed():

    def program(a: Vector):
        x = 5
        a[1] = x
        total: dace.float64 = max(a, key=lambda x: -x)
        a[0] = total + x

    _check(program, _vector())


def test_conditionally_assigned_name():

    def program(a: Vector):
        x = a[1]
        for character in str(a[0]):
            if character == ".":
                x = _total(a)
        a[2] = x

    _check(program, _vector())


def test_compile_time_sequence():

    def program(a: Vector):
        values = [2, 3]
        arrays = (a, a)
        first: dace.float64 = _total(values)
        second: dace.float64 = _total(arrays[0])
        a[0] = first + second

    _check(program, _vector())


def test_modified_sequence_is_an_error():

    def program(a: Vector):
        values = [a[0], a[1]]
        values[0] = str(a[2])

    with pytest.raises(UnsupportedFeatureError, match="contents are only known at compile time"):
        _callbacks(program)


def test_loop_over_literal_tuples():

    def program(a: Vector):
        for index, weight in [(0, 1.5), (2, 2.5)]:
            a[index] = weight * a[index + 1]

    _check(program, _vector())


def test_fstring():
    texts = []

    def program(a: Vector):
        weight = a[1] * 2
        texts.append(f"{a[0]:.3f}|{'x' + 'y'}|{weight!r}|{weight=}")
        text = f"{a[2]}"
        a[3] = _text_length(text)

    _check(program, _vector())
    # The interpreter passes NumPy scalars, whose representation includes their type
    assert re.sub(r"np\.float64\((.*?)\)", r"\1", texts[0]) == texts[1]


def test_object_from_inlined_function():

    def program(a: Vector):
        dictionary = _make_dictionary()
        a[1] = 9
        a[0] = dictionary["key"]

    _check(program, _vector())


def test_size_that_depends_on_a_loop():

    def program(a: Vector):
        for i in range(1, 4):
            part = np.zeros(i)
            _add_in_place(part, i)
            a[i] = np.sum(part)

    _check(program, _vector())


def test_compile_time_values():

    def program(a: Vector, b: dace.float64[3, 5]):
        length = len(a)
        rows, columns = b.shape
        shape = b.shape
        name = "abc"
        a[0] = a[1] / length + len(b) + round(2.6)
        a[1] = rows * columns + shape[1]
        if len(a) > 3 and b.shape == (3, 5):
            a[2] = 100
        if name == "abc":
            a[3] = 200
        return length

    _check(program, _vector(), np.ones((3, 5)))


def test_not_of_compile_time_value():
    is_disabled, five = False, 5

    def constants(a: Vector):
        a[0] = not is_disabled
        a[1] = not five
        if not is_disabled:
            a[2] = 10
        for i in range(2):
            a[i + 2] += not i

    _check(constants, _vector())

    N = dace.symbol("N")

    @dace.program
    def symbols(a: dace.float64[N], result: dace.int64[5]):
        result[0] = not N
        result[1] = not (N > 3)
        result[2] = not (N - 5)
        if not N:
            result[3] = 1
        result[4] = 1 if not (N < 3 or N > 9) else 0

    result = np.zeros(5, dtype=np.int64)
    symbols(np.zeros(5), result)
    assert result.tolist() == [0, 0, 1, 0, 1]


def test_value_of_boolean_operators():
    """``and`` and ``or`` return one of their operands."""

    def program(n: dace.int64[4], x: dace.float64, k: dace.int64, flag: dace.bool, result: dace.float64[7]):
        result[0] = n[0] or 5
        result[1] = n[1] or n[2] or 7
        result[2] = (x and k) or 9
        result[3] = flag and k
        result[4] = x > 1 and k
        value = n[3] or x
        result[5] = value
        if (x or k) and k:
            result[6] = 1

    _check(program, np.array([3, 0, 0, 2]), 0.0, 3, True, np.zeros(7))


def test_membership_in_condition():

    def program(a: Vector):
        for i in range(4):
            if a[i] in (1, 3):
                a[i] = 10
            elif a[i] not in (2, 5):
                a[i] = 20

    _check(program, _vector())


def test_undefined_name_in_tree():
    """A tree with a name that nothing defines is an error in the frontend, not in the C++ compiler."""

    def program(a: Vector):
        a[0] = 1

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree = nextgen.parse_program(dace.program(program))
    tasklet = next(node for node in tree.preorder_traversal() if isinstance(node, tn.TaskletNode))
    tasklet.node.code = CodeBlock(f"{next(iter(tasklet.out_memlets))} = missing")
    with pytest.raises(TreeVerificationError, match='"missing" is not defined'):
        verify_tree(tree)


def test_nodes_report_accesses_and_side_effects():
    """Passes on schedule trees must not move or remove calls to Python."""

    def program(a: Vector, b: Vector):
        _add_in_place(a, 1)
        b[0] = _total(a)

    callback = _callbacks(program)[0]
    assert callback.has_side_effects()
    assert "a" in {memlet.data for memlet in callback.own_input_memlets}
    assert "a" in {memlet.data for memlet in callback.own_output_memlets}


def test_division_in_condition():
    """A division by a constant cannot fail, so that a condition needs no additional branch."""

    def constant(a: Vector):
        for i in range(4):
            if a[i] > 1 and i % 2 == 0:
                a[i] = -1

    def variable(a: Vector, divisor: dace.int64):
        for i in range(4):
            if divisor != 0 and i % divisor == 0:
                a[i] = -1

    for function, args, branches in ((constant, (), 1), (variable, (2,), 2), (variable, (0,), 2)):
        _check(function, _vector(), *args)
        tree = nextgen.parse_program(dace.program(function))
        assert sum(isinstance(node, tn.IfScope) for node in tree.preorder_traversal()) == branches


if __name__ == "__main__":
    test_callback_modifies_array_between_uses()
    test_callback_modifies_view()
    test_readonly_function()
    test_map_with_only_callbacks()
    test_generator_and_comprehension()
    test_name_that_is_shadowed()
    test_conditionally_assigned_name()
    test_compile_time_sequence()
    test_modified_sequence_is_an_error()
    test_loop_over_literal_tuples()
    test_fstring()
    test_object_from_inlined_function()
    test_size_that_depends_on_a_loop()
    test_compile_time_values()
    test_membership_in_condition()
    test_undefined_name_in_tree()
    test_nodes_report_accesses_and_side_effects()
    test_division_in_condition()
    test_not_of_compile_time_value()
    test_value_of_boolean_operators()
