# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Which functions in callbacks may modify the arrays that they receive."""

import warnings

import numpy as np
import pytest

import dace
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def _modifies(function) -> list[bool]:
    names = "numpy.*, math.*, print, sorted, max"
    with warnings.catch_warnings(), dace.config.set_temporary("frontend", "force_callbacks", value=names):
        warnings.simplefilter("ignore")
        tree = dace.program(function).to_schedule_tree()
    return [node.modifies_arrays for node in tree.preorder_traversal() if isinstance(node, tn.PythonCallbackNode)]


def test_readonly_functions():
    def program(A: dace.float64[5]):
        x: dace.float64 = np.sum(A)
        y: dace.float64[5] = np.sin(A)
        z: dace.float64 = np.linalg.norm(A)
        print(A)
        return x + y + z

    assert _modifies(program) and not any(_modifies(program))


def _positional_output(A: dace.float64[5]):
    np.clip(A, 0, 1, A)


def _positional_output_of_ufunc(A: dace.float64[5]):
    np.negative(A, A)


def _copy_argument(A: dace.float64[5]):
    np.nan_to_num(A, copy=False)


def _unlisted(A: dace.float64[5]):
    np.random.shuffle(A)


def _calls_function(A: dace.float64[5]):
    np.apply_along_axis(np.random.shuffle, 0, A)


@pytest.mark.parametrize(
    "function", [_positional_output, _positional_output_of_ufunc, _copy_argument, _unlisted, _calls_function]
)
def test_modifying_functions(function):
    assert any(_modifies(function))


@pytest.mark.parametrize("function", [_positional_output, _positional_output_of_ufunc, _copy_argument])
def test_modifying_functions_run(function):
    A = np.array([-1.0, 0.5, np.nan, 3, 4])
    expected = A.copy()
    function(expected)
    program = dace.program(function)
    with dace.config.set_temporary("frontend", "force_callbacks", value="numpy.*"):
        program(A)
    assert np.allclose(A, expected, equal_nan=True)


if __name__ == "__main__":
    pytest.main([__file__])
