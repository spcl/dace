# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests Python objects as arguments of programs. DaCe cannot compile accesses to them, but callbacks can use them.
"""

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import dace


class Scaling:
    def __init__(self, factor: float):
        self.factor = factor

    def apply(self, x: np.ndarray) -> np.ndarray:
        return x * self.factor


def scale(scaling: Scaling, x: np.ndarray) -> np.ndarray:
    return x * scaling.factor


def argument_of_function(scaling, a):
    return scale(scaling, a) + 1


def method(scaling, a):
    return scaling.apply(a) + 1


def attribute(scaling, a):
    return a * scaling.factor + 1


def class_as_type_hint(scaling: Scaling, a):
    return a * scaling.factor + 1


def dictionary(scaling, a):
    return a * scaling["factor"] + 1


def lambda_expression(scaling, a):
    return (lambda s, x: x * s["factor"])(scaling, a) + 1


def _run(function: Callable, *arguments: Any) -> list[str]:
    """Compares the result of a program with Python, and returns the warnings about its arguments."""
    program = dace.program(function)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = program(*arguments)
        program(*arguments)
    assert np.allclose(
        np.asarray(result.item() if result.dtype == object else result, dtype=float), function(*arguments)
    )
    return [str(warning.message) for warning in caught if "is a Python object" in str(warning.message)]


@pytest.mark.parametrize("function", [argument_of_function, method, attribute, class_as_type_hint])
def test_object(function):
    messages = _run(function, Scaling(3.0), np.arange(4.0))
    assert len(messages) == 1  # Once for each program, not for each call
    assert '"scaling"' in messages[0] and '"Scaling"' in messages[0]


@pytest.mark.parametrize("function", [dictionary, lambda_expression])
def test_dictionary(function):
    assert len(_run(function, {"factor": 3.0}, np.arange(4.0))) == 1


def test_other_object_in_second_call():

    @dace.program
    def second_call(scaling, a: dace.float64[4]):
        b: dace.float64[4] = scale(scaling, a)
        return b

    assert np.allclose(second_call(Scaling(3.0), np.ones(4)), 3)
    assert np.allclose(second_call(Scaling(5.0), np.ones(4)), 5)


def test_declared_object():

    def declared(scaling: dace.pyobject(), a: dace.float64[4]):
        b: dace.float64[4] = scale(scaling, a)
        return b

    assert not _run(declared, Scaling(3.0), np.ones(4))


def test_compiletime_object():
    """Accesses to an object that does not change can be compiled."""

    def constant(scaling: dace.compiletime, a: dace.float64[4]):
        return a * scaling.factor

    assert not dace.program(constant).to_sdfg(Scaling(3.0), np.ones(4)).callback_mapping
    assert not _run(constant, Scaling(3.0), np.ones(4))


def test_object_in_variable_length_arguments():

    def variable_length(a, *others):
        b: dace.float64[4] = scale(others[0], a)
        return b

    assert len(_run(variable_length, np.ones(4), Scaling(2.0))) == 1


if __name__ == "__main__":
    test_object(argument_of_function)
    test_object(method)
    test_object(attribute)
    test_object(class_as_type_hint)
    test_dictionary(dictionary)
    test_dictionary(lambda_expression)
    test_other_object_in_second_call()
    test_declared_object()
    test_compiletime_object()
    test_object_in_variable_length_arguments()
