# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Python callbacks are the last resort of the frontend: a program that the classic frontend compiles must not produce more
callbacks, or callbacks that contain more work, than it does there. Programs that the classic frontend rejects have an
explicit budget instead.

Every known violation is a strict expected failure. The list may only become shorter.
"""

import ast
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import dace
from dace import dtypes, nodes
from dace.config import set_temporary
from dace.sdfg.analysis.schedule_tree import treenodes as tn

N = dace.symbol("N")

#: Syntax that does work. A callback that contains nothing but a call to an unknown function has a size of one.
WORK = (ast.Call, ast.BinOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.For, ast.While, ast.If, ast.comprehension)


def count_callbacks(sdfg: dace.SDFG) -> int:
    """Counts the tasklets that call into the Python interpreter."""
    result = 0
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.Tasklet):
            names = {syntax.id for syntax in ast.walk(ast.parse(node.code.as_string)) if isinstance(syntax, ast.Name)}
            result += any(isinstance(state.sdfg.symbols.get(name), dtypes.callback) for name in names)
    return result


def callback_work(tree: tn.ScheduleTreeRoot) -> int:
    """Counts the operations that callbacks of a schedule tree perform."""
    return sum(
        isinstance(syntax, WORK)
        for node in tree.preorder_traversal()
        if isinstance(node, tn.PythonCallbackNode)
        for syntax in ast.walk(ast.parse(node.code.as_string))
    )


def parse(function: Callable[..., Any], arguments: tuple[Any, ...], use_nextgen: bool) -> dace.SDFG:
    with set_temporary("frontend", "use_nextgen", value=use_nextgen):
        return dace.program(function).to_sdfg(*arguments, simplify=False)


@pytest.fixture(autouse=True)
def select_frontend_by_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    """The environment has precedence over the configuration, and would run the same frontend twice."""
    monkeypatch.delenv("DACE_frontend_use_nextgen", raising=False)


def unknown(value):
    return value


def report(value):
    print(value)


@dace.program
def add_one(x: dace.float64):
    return x + 1


@dace.program
def shift(x: dace.float64[8]):
    return x + 1


@dace.program
def first_above(x: dace.float64[8], limit: dace.float64):
    for i in range(8):
        if x[i] > limit:
            return x[i]
    return limit


# Programs that the classic frontend lowers


def branch_with_call(a: dace.float64[8]):
    if a[0] > 0 and np.sqrt(a[0]) < 3:
        for i in dace.map[0:8]:
            a[i] = a[i] * 2


def loop_with_nested_scalar_program(a: dace.float64[8]):
    x = a[0]
    for _ in range(3):
        x = add_one(x)
    a[1] = x


def loop_with_nested_array_program(a: dace.float64[8]):
    x = np.zeros(8)
    for _ in range(3):
        x = shift(x)
    a[:] = x


def early_return_in_nested_loop(a: dace.float64[8]):
    a[0] = first_above(a, 2.0)


def roll(a: dace.float64[8]):
    return np.roll(a, 2)


def fourier_transform_2d(c: dace.complex128[4, 4]):
    return np.fft.fft2(c)


def hyperbolic_tangent(a: dace.float64[8]):
    a[0] = math.tanh(a[1])


def broadcast_to(a: dace.float64[8]):
    return np.broadcast_to(a, (3, 8))


def atomic_update(a: dace.float64[8]):
    for i in dace.map[0:8]:
        dace.atomic.add(a, 0, 1.0)


def named_reduction(a: dace.float64[8]):
    return dace.reduce(max, a)


def stream_shorthand(a: dace.float64[8]):
    stream = dace.define_stream(dace.float64, 8)
    result = np.zeros(8)
    for i in dace.map[0:8]:
        stream << a[i]
    stream >> result
    return result


def method_of_transpose(m: dace.float64[4, 8]):
    return m.T.copy()


def assignment_to_transpose(m: dace.float64[4, 8]):
    m.T[1] = 5


def assignment_to_real_part(c: dace.complex128[4, 4]):
    c.real[0] = 7


def length_of_literal(a: dace.float64[8]):
    a[0] = len([1, 2, 3])


def length_in_return(m: dace.float64[4, 8]):
    return len(m[0])


def ellipsis_statement(a: dace.float64[8]):
    ...
    a[0] = 1


def symbolic_size(a: dace.float64[N]):
    return a[a.shape[0] - 2]


def return_nothing(a: dace.float64[8]):
    a[0] = 1
    return None


def unknown_call(a: dace.float64[8]):
    report(a[0])


def unknown_call_with_expression(a: dace.float64[8]):
    report(a[0] * 2 + 1)


def unknown_calls_around_computation(a: dace.float64[8]):
    report(a[0])
    a[1:] = a[:-1] + 1
    report(a[1])


def unknown_call_in_loop(a: dace.float64[8]):
    for i in range(8):
        a[i] = a[i] * 2
        report(a[i])


def typed_call_in_map(a: dace.float64[8]):
    for i in dace.map[0:8]:
        value: dace.float64 = unknown(a[i])
        a[i] = value + 1


def result_used_later(a: dace.float64[8]):
    value: dace.float64 = unknown(a[0])
    for i in range(8):
        a[i] = a[i] * value


# Programs that the classic frontend rejects


def conditional_expression(a: dace.float64[8]):
    a[0] = a[1] if a[2] > 0 else a[3] * 2


def assignment_expression(a: dace.float64[8]):
    if (value := a[0] * 2) > 1:
        a[1] = value


def loop_over_array(a: dace.float64[8]):
    total = 0.0
    for value in a:
        total += value
    return total


def loop_over_enumerated_array(a: dace.float64[8], b: dace.float64[8]):
    for i, value in enumerate(a):
        b[i] = value * 2


def loop_over_zipped_arrays(a: dace.float64[8], b: dace.float64[8]):
    total = 0.0
    for left, right in zip(a, b):
        total += left * right
    return total


def double_buffering(a: dace.float64[8]):
    current, following = np.copy(a), np.zeros(8)
    for _ in range(4):
        following[1:-1] = current[:-2] + current[2:]
        current, following = following, current
    return current


def array_comprehension(a: dace.float64[8]):
    return np.array([a[i] * 2 for i in range(4)])


def list_of_scalars(a: dace.float64[8]):
    return np.array([a[0], a[1]])


def nested_function(a: dace.float64[8]):
    def double(x):
        return x * 2

    a[0] = double(a[1])


def unknown_condition(a: dace.float64[8]):
    if unknown(a[0]) > 1:
        for i in dace.map[0:8]:
            a[i] = a[i] * 2


def _arguments(function: Callable[..., Any]) -> tuple[Any, ...]:
    shapes = {
        "a": lambda: np.arange(1.0, 9.0),
        "b": lambda: np.arange(1.0, 9.0),
        "c": lambda: np.ones((4, 4), dtype=np.complex128),
        "m": lambda: np.ones((4, 8)),
    }
    return tuple(shapes[name]() for name in function.__code__.co_varnames[: function.__code__.co_argcount])


def _excess(function: Callable[..., Any], *budget: int) -> Any:
    """Marks a program that needs too many or too large callbacks today."""
    return pytest.param(
        function, *budget, marks=pytest.mark.xfail(raises=AssertionError, strict=True, reason="excess callbacks")
    )


@pytest.mark.parametrize(
    "function",
    [
        _excess(branch_with_call),
        _excess(loop_with_nested_scalar_program),
        _excess(loop_with_nested_array_program),
        _excess(early_return_in_nested_loop),
        _excess(roll),
        _excess(fourier_transform_2d),
        _excess(hyperbolic_tangent),
        _excess(broadcast_to),
        _excess(atomic_update),
        _excess(named_reduction),
        _excess(stream_shorthand),
        _excess(method_of_transpose),
        _excess(assignment_to_transpose),
        _excess(assignment_to_real_part),
        _excess(length_of_literal),
        _excess(length_in_return),
        _excess(ellipsis_statement),
        _excess(return_nothing),
        symbolic_size,
        unknown_call,
        unknown_call_with_expression,
        unknown_calls_around_computation,
        unknown_call_in_loop,
        typed_call_in_map,
        result_used_later,
    ],
    ids=lambda function: function.__name__,
)
def test_no_more_callbacks_than_classic(function: Callable[..., Any]):
    classic = count_callbacks(parse(function, _arguments(function), use_nextgen=False))
    sdfg = parse(function, _arguments(function), use_nextgen=True)
    work = callback_work(dace.program(function).to_schedule_tree(*_arguments(function)))

    assert count_callbacks(sdfg) <= classic
    # Every classic callback is a single call
    assert work <= classic


@pytest.mark.parametrize(
    "function, budget",
    [
        _excess(conditional_expression, 0),
        _excess(assignment_expression, 0),
        _excess(loop_over_array, 0),
        _excess(loop_over_enumerated_array, 0),
        _excess(loop_over_zipped_arrays, 0),
        _excess(double_buffering, 0),
        _excess(array_comprehension, 0),
        _excess(nested_function, 0),
        _excess(list_of_scalars, 0),
        (unknown_condition, 2),
    ],
    ids=lambda value: value.__name__ if callable(value) else None,
)
def test_callbacks_beyond_classic(function: Callable[..., Any], budget: int):
    work = callback_work(dace.program(function).to_schedule_tree(*_arguments(function)))
    assert work <= budget


if __name__ == "__main__":
    pytest.main([__file__])
