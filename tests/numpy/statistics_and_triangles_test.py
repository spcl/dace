# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests NumPy functions that have to run without calling the Python interpreter: reductions that keep their dimensions,
variances, triangles, outer products, and repetitions.
"""

from collections.abc import Callable

import numpy as np
import pytest

import dace


def _compare(function: Callable, *arguments: np.ndarray, exact_type: bool = True) -> None:
    """Checks that a program returns the same as NumPy, without callbacks."""
    program = dace.program(function)
    expected = function(*[np.copy(argument) for argument in arguments])
    assert not program.to_sdfg(*arguments).callback_mapping
    results = program(*arguments)
    if not isinstance(expected, tuple):
        expected, results = (expected,), (results,)
    assert len(expected) == len(results)
    for value, result in zip(expected, results):
        value = np.atleast_1d(value)
        assert result.shape == value.shape
        assert not exact_type or result.dtype == value.dtype
        assert np.allclose(result, value)


def _array(*shape: int) -> np.ndarray:
    return np.random.default_rng(0).random(shape) - 0.5


def test_keepdims():
    def keep_dimensions(a):
        largest = np.max(a, axis=-1, keepdims=True)
        smallest = np.min(a, axis=(0, 2), keepdims=True)
        positive = np.all(a > 0, axis=1, keepdims=True)
        negative = np.any(a < 0, axis=1, keepdims=True)
        return largest, smallest, np.sum(a, axis=1, keepdims=True), np.max(a, keepdims=True), positive, negative

    _compare(keep_dimensions, _array(3, 4, 5))


def test_softmax():
    def softmax(a):
        exponential = np.exp(a - np.max(a, axis=-1, keepdims=True))
        return exponential / np.sum(exponential, axis=-1, keepdims=True)

    _compare(softmax, _array(6, 7))


def test_zero_as_initial_value():
    def initial_value(a):
        return a.max(axis=1, initial=0), np.max(a, axis=1, initial=0, keepdims=True)

    _compare(initial_value, -np.abs(_array(3, 4)))


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int32, np.complex128])
def test_variance(dtype):
    def variance(a):
        return np.var(a, axis=0), np.std(a, axis=1), np.std(a), np.var(a, axis=1, ddof=1), np.std(a, 0, keepdims=True)

    variance.__name__ = f"variance_{dtype.__name__}"
    values = _array(5, 6) * 20
    if dtype is np.complex128:
        values = values + 1j * _array(6, 5).T
    _compare(variance, values.astype(dtype).copy())


def test_variance_method():
    def variance_method(a):
        return a.std(axis=1), a.var(), a[1:3, 2].std()

    _compare(variance_method, _array(5, 6))


def test_triangles():
    def triangles(a, b):
        return np.triu(a), np.triu(a, 1), np.tril(a, k=-1), np.tril(b), np.triu(b, -2)

    _compare(triangles, _array(5, 7), _array(2, 6, 3))


def test_outer():
    def outer(a, b, c):
        return np.outer(a, b), np.outer(b, a), np.outer(c, a)

    _compare(outer, _array(4), np.arange(5), _array(2, 3))


def test_repeat():
    def repeat(a):
        return np.repeat(a, 3), np.repeat(a, 2, axis=0), np.repeat(a, 4, axis=-1), a.repeat(2, axis=1)

    _compare(repeat, _array(3, 4))


def test_indices():
    def indices(a):
        return np.indices((3, 4)), np.indices((2, a.shape[0], 3), dtype=np.int32)

    _compare(indices, _array(5))


def test_magnitude_of_complex_values():
    def magnitude(a, b):
        return abs(a), abs(b), abs(a) < 0.5

    values = _array(8) + 1j * _array(8)
    _compare(magnitude, values, values.astype(np.complex64))


if __name__ == "__main__":
    test_keepdims()
    test_softmax()
    test_zero_as_initial_value()
    test_variance(np.float64)
    test_variance(np.float32)
    test_variance(np.int32)
    test_variance(np.complex128)
    test_variance_method()
    test_triangles()
    test_outer()
    test_repeat()
    test_indices()
    test_magnitude_of_complex_values()
