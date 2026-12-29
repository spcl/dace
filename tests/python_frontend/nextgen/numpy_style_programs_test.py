# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests patterns of ordinary NumPy programs, which were not written for DaCe and have no type hints. The result must be the
same as in Python.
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


def _values(*shape: int) -> np.ndarray:
    return np.random.default_rng(0).random(shape)


def _check(function: Callable, *arguments: Any, callbacks: int = 0) -> None:
    """Compares the results of a function and its effects on the arguments with those of the DaCe program."""
    given, expected_given = copy.deepcopy(arguments), copy.deepcopy(arguments)
    program = dace.program(function)
    tree = program.to_schedule_tree(*given)
    assert sum(isinstance(node, tn.PythonCallbackNode) for node in tree.preorder_traversal()) == callbacks
    results, expected = program(*given), function(*expected_given)
    if not isinstance(expected, tuple):
        results, expected = (results,), (expected,)
    assert len(results) == len(expected)
    for result, value in zip([*results, *given], [*expected, *expected_given]):
        if value is not None:
            assert np.shape(result) == np.shape(np.atleast_1d(value) if np.ndim(result) else value)
            assert np.allclose(result, value)


def _windows(a, weights):
    size = weights.shape[0]
    result = np.empty((a.shape[0] - size + 1, weights.shape[1]))
    for i in range(a.shape[0] - size + 1):
        result[i, :] = np.sum(a[i : i + size, np.newaxis] * weights, axis=0)
    return result


def test_calls_with_different_sizes():
    """The local variable ``size`` has another value in the second call."""

    def two_calls(a, first, second):
        return _windows(_windows(a, first)[:, 0], second)

    _check(two_calls, _values(10), _values(1, 2), _values(3, 4))


def test_result_size_from_argument():

    def sized_result(a, n: int):
        result = np.zeros((n + 1, 2))
        for i in range(n):
            result[i + 1, :] = result[i, :] + a[i]
        return result

    _check(sized_result, _values(5), 5)


def test_sizes_from_tuple():

    def sizes(a):
        rows, columns = a.shape[0], a.shape[1]
        result = np.zeros((columns, rows))
        for i in range(columns):
            result[i, :] = a[:, i] * i
        return result

    _check(sizes, _values(3, 5))


def test_reshape_with_runtime_size():

    def reshape(a, n: int):
        b = np.reshape(a * 2, (n, 4))
        a[:] = b[1, 2]

    _check(reshape, _values(3, 4), 3)


@pytest.mark.parametrize("n", [0, 3])
def test_shape_changes_in_loop(n):
    """The interpreter runs the loop, as the size of the array is different in each iteration."""

    def shrink(a, n: int):
        b = a * 2
        for i in range(n):
            b = b[b > 0.5] * 0.9
        return np.sum(b)

    _check(shrink, _values(20), n, callbacks=1)


def test_argument_changes_before_new_value():

    def shrink_argument(a, n: int):
        for i in range(n):
            a[0] = 7
            a = a[1:]
        return a.sum()

    _check(shrink_argument, _values(8), 3, callbacks=1)


def _append(a: np.ndarray) -> np.ndarray:
    return np.concatenate((a, [1.0]))


def test_callback_result_with_another_size():

    @dace.program
    def grow(a: dace.float64[5]):
        b = a * 2
        b = _append(b)
        return b

    with dace.config.set_temporary("frontend", "force_callbacks", value="undecorated"):
        assert np.array_equal(grow(_values(5)), _append(_values(5) * 2))


def test_callback_result_with_wrong_size():

    @dace.program
    def grow(a: dace.float64[5]):
        b: dace.float64[5] = a * 2
        b = _append(b)
        return b

    with dace.config.set_temporary("frontend", "force_callbacks", value="undecorated"):
        with pytest.raises(ValueError, match="returned a value of shape"):
            grow(_values(5))


def test_update_in_callback():
    """The caller sees an in-place update that runs in the interpreter."""

    def update(a, b):
        value = dict(b=b)
        a += value["b"]
        a = a + value["b"]
        a[0] = 100
        return a

    given, expected = _values(4), _values(4)
    b = np.arange(4.0)
    expected_result = update(expected, b)
    assert np.allclose(dace.program(update)(given, b), expected_result)
    assert np.allclose(given, expected)


def test_result_with_other_type():

    @dace.program
    def single(a):
        return a.astype(np.float32)

    def converts(a):
        result = np.zeros(a.shape)
        result[:] = single(a)
        return result

    result = dace.program(converts)(_values(6))
    assert result.dtype == np.float64
    assert np.allclose(result, _values(6).astype(np.float32))


# Masks


def test_masked_write_of_array():

    def masked(a, b):
        mask = a > 0.5
        a[mask] = a[mask] ** 2 + b[mask]
        a[mask] += b[mask]
        a[1, mask[1]] *= b[2, mask[1]]

    _check(masked, _values(6, 7), _values(6, 7) + 1)


def test_masked_write_overlaps():

    def reverse(a):
        mask = a > 0.5
        a[mask] = a[mask][::-1]

    _check(reverse, _values(20))


def test_masked_write_of_nothing():

    def nothing(a, b):
        mask = a > 2
        a[mask] = b[mask]

    _check(nothing, _values(6), _values(6) + 1)


# Index grids


def test_index_grid():

    def grid(a):
        x, y = np.mgrid[0 : a.shape[0], 1:7:2]
        return x * 10 + y

    _check(grid, _values(3))


def test_index_grid_with_symbolic_size():

    def symbolic_grid(a):
        n = a.shape[0]
        return np.mgrid[-2:n, 0 : n**2, 0:2]

    _check(symbolic_grid, _values(3))


def test_constant_index_grids():
    """These grids have no variables, so they become constants. Their names must not clash."""

    def constant_grids(a):
        x, y = np.mgrid[0:3, 0:3]
        x[1, 2] = 0
        return a[x, y], np.mgrid[0:1:0.25, 0 : 1 + 1], np.mgrid[0:1:0.25, 0 : 2 - 1], np.mgrid[0:1:5j, 0:1:3j]

    _check(constant_grids, _values(3, 3))


# Assignments to the shape


def test_assign_shape():

    def assign_shape(a):
        b = a * 2
        c = a + 1
        b.shape = c.shape = a.shape[0] * a.shape[1]
        b[3] = 5
        d = a - 1
        d.shape = (2, -1)
        return b + c, d

    _check(assign_shape, _values(3, 4))


def _flatten(x):
    x.shape = 12
    return x + 1


def _shape_of_argument(a):
    a.shape = 12
    return a + 1


def _shape_of_alias(a):
    b = a * 2
    c = b
    b.shape = 12
    return c


def _shape_in_function(a):
    b = a * 2
    return _flatten(b)


@pytest.mark.parametrize("function", [_shape_of_argument, _shape_of_alias, _shape_in_function])
def test_assign_shape_of_shared_array(function):
    """Another name refers to the array, whose shape would have to change as well."""
    with pytest.raises(DaceSyntaxError, match="Cannot change the shape"):
        dace.program(function)(_values(3, 4))


# Names


offsets = np.arange(10.0)[1:]  #: Has the same name as a local variable below


@dace.program
def _store(x, y):
    y[:] = x + 1


def test_local_variable_with_name_of_global():

    def hides_global(a):
        offsets = a * 2
        _store(a[1:3], offsets[2:4])
        return offsets

    program = dace.program(hides_global)
    a = np.arange(6.0)
    sdfg = program.to_sdfg(a)
    assert {name for name, descriptor in sdfg.arrays.items() if not descriptor.transient} == {"a", "__return"}
    assert np.allclose(program(a), [0, 2, 2, 3, 8, 10])


def test_warnings_describe_the_result():
    """Attempts that the frontend discards do not cause warnings."""

    @dace.program
    def discarded(a, n: int):
        result = np.reshape(a * 2, n * 2)
        return result

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        discarded(_values(4, 2), 4)
    assert not any("callback" in str(warning.message) for warning in caught)


if __name__ == "__main__":
    test_calls_with_different_sizes()
    test_result_size_from_argument()
    test_sizes_from_tuple()
    test_reshape_with_runtime_size()
    test_shape_changes_in_loop(0)
    test_shape_changes_in_loop(3)
    test_argument_changes_before_new_value()
    test_callback_result_with_another_size()
    test_callback_result_with_wrong_size()
    test_update_in_callback()
    test_result_with_other_type()
    test_masked_write_of_array()
    test_masked_write_overlaps()
    test_masked_write_of_nothing()
    test_index_grid()
    test_index_grid_with_symbolic_size()
    test_constant_index_grids()
    test_assign_shape()
    test_assign_shape_of_shared_array(_shape_of_argument)
    test_assign_shape_of_shared_array(_shape_of_alias)
    test_assign_shape_of_shared_array(_shape_in_function)
    test_local_variable_with_name_of_global()
    test_warnings_describe_the_result()
