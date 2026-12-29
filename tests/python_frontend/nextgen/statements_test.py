# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests statements that have no equivalent in an SDFG, or that need the Python interpreter: ``del``, ``import``,
``match``, comparison chains, exceptions, context managers, and classes.
"""

import ast
import copy
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import dace
from dace.frontend.python import astutils
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def _check(function: Callable[..., Any], *arguments: Any, callbacks: int = 0) -> None:
    """Checks that a program has the same results as the original function, and how many callbacks it uses."""
    program = dace.program(function)
    tree = program.to_schedule_tree(*copy.deepcopy(arguments))
    nodes = [node for node in tree.preorder_traversal() if isinstance(node, tn.PythonCallbackNode)]
    assert len(nodes) == callbacks, tree.as_string()

    expected_arguments, actual_arguments = (copy.deepcopy(arguments), copy.deepcopy(arguments))
    expected = function(*expected_arguments)
    actual = program(*actual_arguments)
    if expected is not None:
        assert np.allclose(actual, expected)
    for actual_argument, expected_argument in zip(actual_arguments, expected_arguments):
        assert np.allclose(actual_argument, expected_argument)


def _array() -> np.ndarray:
    return np.arange(1.0, 9.0)


def _fail(value: int) -> None:
    raise ValueError(value)


class _Value:
    """A context manager that provides a value."""

    def __init__(self, value: float):
        self.value = value

    def __enter__(self) -> float:
        return self.value

    def __exit__(self, *_: object) -> None:
        pass


# del and import


def test_delete_name() -> None:

    def delete(a: dace.float64[8]):
        t = a + 1
        a[:] = t
        del t
        t = 5
        a[0] = t

    _check(delete, _array())


def test_import() -> None:

    def imports(a: dace.float64[8]):
        import os.path as path
        import sys
        from math import sqrt as root

        if sys.maxsize > 5 and path.sep:
            a[0] = root(a[1])

    _check(imports, _array())


def _function_with_import(a, value):
    import math

    a[0] = math.exp(value)


def test_import_in_called_function() -> None:

    def call(a: dace.float64[8]):
        _function_with_import(a, a[1])

    _check(call, _array())


def test_import_of_missing_module() -> None:

    @dace.program
    def missing(a: dace.float64[8]):
        a[0] = 100
        import a_module_that_does_not_exist  # noqa: F401

        a[1] = 100

    a = _array()
    with pytest.raises(ImportError):
        missing(a)
    assert a[0] == 100


# Comparison chains


def test_comparison_chain() -> None:

    def chain(a: dace.float64[8]):
        for i in range(8):
            if 2 < i <= 5 != a[i]:
                a[i] = 0
        a[0] = 5 if 0 < np.sum(a) < 100 else 6
        return 1 <= a[2] <= 2

    _check(chain, _array())


def test_comparison_chain_in_map() -> None:

    def chain(a: dace.float64[8]):
        for i in dace.map[0:8]:
            if 2 <= i < 5:
                a[i] = 0

    _check(chain, _array())


# match


@pytest.mark.parametrize("n", (0, 1, 2, 3, 4, 5))
def test_match(n: int) -> None:

    def match(a: dace.float64[8], n: int):
        match n + 1:
            case 1:
                a[0] = 1
            case 2 | 3:
                a[0] = 2
            case 4 if a[1] > 100:
                a[0] = 3
            case x if x > 5:
                a[0] = x
            case y:
                return a + y
        return a + 1

    _check(match, _array(), n)


@pytest.mark.parametrize("n", (3, 5))
def test_match_tuple(n: int) -> None:

    def match(a: dace.float64[8], n: int):
        match (n, 3):
            case (5, y):
                a[0] = y
            case (_, _):
                a[0] = 100

    _check(match, _array(), n)


def test_match_class_uses_callback() -> None:

    def match(a: dace.float64[8], n: int):
        match n:
            case int():
                a[0] = 9
            case _:
                a[0] = 7

    _check(match, _array(), 5, callbacks=1)


# raise and assert


def test_raise() -> None:

    @dace.program
    def failing(a: dace.float64[8], limit: dace.float64):
        for i in range(8):
            if a[i] > limit:
                raise ValueError(f"value {i}")
            a[i] = 0

    a = _array()
    failing(a, 100.0)
    assert np.all(a == 0)
    a = _array()
    with pytest.raises(ValueError, match="value 3"):
        failing(a, 3.0)
    assert np.allclose(a, [0, 0, 0, 4, 5, 6, 7, 8])


def _function_that_raises(a, n):
    if n > 3:
        raise ValueError(n)
    a[0] = 100


def test_raise_in_called_function() -> None:

    @dace.program
    def call(a: dace.float64[8], n: dace.int64):
        _function_that_raises(a, n)

    a = _array()
    call(a, 1)
    assert a[0] == 100
    a = _array()
    with pytest.raises(ValueError):
        call(a, 5)
    assert a[0] == 1


def test_assert() -> None:

    @dace.program
    def check(a: dace.float64[8]):
        assert a[0] < 100, "too large"
        a[1] = 0

    a = _array()
    check(a)
    assert a[1] == 0
    a = _array() + 100
    with pytest.raises(AssertionError, match="too large"):
        check(a)
    assert a[1] == 102


def test_ignore_raise() -> None:

    def failing(a: dace.float64[8]):
        if a[0] > 0:
            raise ValueError
        a[0] = 5

    with dace.config.set_temporary("frontend", "raise_statements", value="ignore_all"):
        tree = dace.program(failing).to_schedule_tree()
    assert not any(isinstance(node, (tn.PythonCallbackNode, tn.ReturnNode)) for node in tree.preorder_traversal())


# try


def test_try() -> None:

    def handle(a: dace.float64[8]):
        try:
            a[0] = 1
            _fail(3)
            a[1] = 100
        except ValueError:
            a[2] = 50
        finally:
            a[3] = 60
        a[4] = 70

    _check(handle, _array(), callbacks=1)


def test_try_with_control_flow() -> None:

    def handle(a: dace.float64[8]) -> dace.float64:
        for i in range(8):
            try:
                if a[i] == 2:
                    continue
                for j in range(3):
                    if j == 1 and i == 5:
                        return a[i] * 100
                a[i] = 50
            finally:
                a[7] += 1
        return 5.0

    _check(handle, _array(), callbacks=1)


def test_try_with_break() -> None:

    def handle(a: dace.float64[8]):
        for i in range(8):
            try:
                _fail(i)
            except ValueError:
                if i == 3:
                    break
            a[i] = 0

    _check(handle, _array(), callbacks=1)


def test_try_with_continue_at_the_end() -> None:

    def handle(a: dace.float64[8]):
        for i in range(8):
            try:
                a[i] = a[i] + 1
            except ValueError:
                continue

    _check(handle, _array(), callbacks=1)


# Classes and context managers


def test_local_class() -> None:

    def local_class(a: dace.float64[8]):
        class Point:
            def __init__(self, x):
                self.x = x

        point = Point(3)
        a[0] = point.x

    _check(local_class, _array(), callbacks=1)


def test_context_manager() -> None:

    def manager(a: dace.float64[8]):
        with _Value(4) as value:
            a[0] = value
            a[1] = 3

    _check(manager, _array(), callbacks=2)  # Before and after the body, which is compiled


def test_context_manager_with_runtime_argument() -> None:

    def manager(a: dace.float64[8]):
        with _Value(a[3]) as value:
            a[0] = value

    _check(manager, _array(), callbacks=1)


def test_context_manager_class_with_call() -> None:

    def manager(a: dace.float64[8]):
        with np.errstate(divide="ignore"):
            a[0] = a[1] / 2

    _check(manager, _array(), callbacks=2)


# Calls


def _pair(value):
    values = [value, value + 1]
    return tuple(each for each in values)


def _nested_tuple(value):
    return tuple(each for each in [_pair(value), 3])


def test_unpack_unknown_type() -> None:

    def unpack(a: dace.float64[8]):
        x, y = _pair(a[1])
        a[0] = x + y

    def unpack_nested(a: dace.float64[8]):
        (x, y), z = _nested_tuple(a[1])
        a[0] = x + y * z

    _check(unpack, _array(), callbacks=1)
    _check(unpack_nested, _array(), callbacks=1)


# Unparsing


@pytest.mark.parametrize(
    "code",
    (
        "match x:\n    case [1, *rest] if rest:\n        y = 1\n    case {'a': b}:\n        y = 2",
        "if x:\n    match x:\n        case 1:\n            y = 1",
        pytest.param(
            "try:\n    x = 1\nexcept* ValueError:\n    y = 1",
            marks=pytest.mark.skipif(sys.version_info < (3, 11), reason="Syntax of Python 3.11"),
        ),
    ),
)
def test_unparse(code: str) -> None:
    tree = ast.parse(code)
    assert ast.dump(ast.parse(astutils.unparse(tree))) == ast.dump(tree)


if __name__ == "__main__":
    test_delete_name()
    test_import()
    test_import_in_called_function()
    test_import_of_missing_module()
    test_comparison_chain()
    test_comparison_chain_in_map()
    for value in range(6):
        test_match(value)
    test_match_tuple(3)
    test_match_tuple(5)
    test_match_class_uses_callback()
    test_raise()
    test_raise_in_called_function()
    test_assert()
    test_ignore_raise()
    test_try()
    test_try_with_control_flow()
    test_try_with_break()
    test_try_with_continue_at_the_end()
    test_local_class()
    test_context_manager()
    test_context_manager_with_runtime_argument()
    test_context_manager_class_with_call()
    test_unpack_unknown_type()
