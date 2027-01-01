# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests of the settings for Python callbacks, and of the warnings that explain them."""

import math
import warnings

import numpy as np
import pytest

import dace
from dace.sdfg.analysis.schedule_tree import treenodes as tn

KEPT = []
SHARED = np.zeros(5)


def _undecorated(x) -> float:
    return x + 1


@dace.program
def _increment(x: dace.float64[20]):
    x[:] = x + 1


def _in_python(function):
    """A decorator that DaCe does not know, so that the function runs in Python."""
    return function


@_in_python
def _opaque(value):
    return value


@_in_python
def _keep(array):
    KEPT.append(array)


@_in_python
def _change_kept():
    KEPT[-1][0] += 100


@_in_python
def _write_shared():
    SHARED[1] = 7


def _callbacks(tree: tn.ScheduleTreeRoot) -> list[tn.PythonCallbackNode]:
    return [node for node in tree.preorder_traversal() if isinstance(node, tn.PythonCallbackNode)]


def _many_calls(A: dace.float64[20], B: dace.float64[4, 4]):
    C = np.linalg.inv(B)
    _increment(A)
    total = np.sum(A)
    method = A.sum()
    more = _undecorated(total)
    A[1] = max(total, method)
    A[2] = math.sin(more)
    D = np.sin(A)
    return C * 2 + total + method + D[0]


@pytest.mark.parametrize(
    "functions,forced",
    (
        ("", []),
        ("numpy.linalg.inv", ["linalg.inv"]),
        ("_increment", ["_increment"]),
        ("undecorated", ["_undecorated"]),
        ("_undecorated, numpy.sum", ["numpy.sum", "_undecorated"]),
        ("numpy.ndarray.sum", ["A.sum"]),
        ("max", ["max"]),
        ("math.*", ["math.sin"]),
        ("numpy.s*", ["numpy.sum", "numpy.sin"]),
    ),
)
def test_force_callbacks(functions, forced):
    """The selected functions run in Python, and everything else is still compiled."""
    rng = np.random.default_rng(0)
    A, B = rng.random(20), rng.random((4, 4))
    expected_A = A.copy()
    expected = _many_calls(expected_A, B.copy())

    program = dace.program(_many_calls)
    with dace.config.set_temporary("frontend", "force_callbacks", value=functions):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            code = [node.code.as_string for node in _callbacks(program.to_schedule_tree())]
            result = program(A, B)

    lines = [line for text in code for line in text.splitlines()]
    if "linalg.inv" not in forced:  # This is always a callback if LAPACK is not installed
        lines = [line for line in lines if "linalg.inv(" not in line]
    assert len(lines) == len(forced)
    for name in forced:
        assert any(f"{name}(" in line for line in lines)
    assert np.allclose(result, expected)
    assert np.allclose(A, expected_A)


def test_force_callbacks_in_map():
    @dace.program
    def program(A: dace.float64[20]):
        for i in dace.map[0:20]:
            A[i] = np.sin(A[i])

    A = np.random.rand(20)
    expected = np.sin(A)
    with dace.config.set_temporary("frontend", "force_callbacks", value="numpy.sin"):
        with pytest.warns(match='"frontend.force_callbacks" contains "numpy.sin"'):
            program(A)
    assert np.allclose(A, expected)


def test_conservative_callbacks():
    """A callback can write arrays that it received earlier, and global arrays."""

    def program(A: dace.float64[5]):
        B = A + 1
        SHARED[1] = 1
        _keep(B)
        B[0] = 1
        _change_kept()
        _write_shared()
        return B * 2 + SHARED[1]

    A = np.arange(5.0)
    KEPT.clear()
    expected = program(A.copy())

    KEPT.clear()
    dace_program = dace.program(program)
    with dace.config.set_temporary("frontend", "conservative_callbacks", value=True):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = dace_program.to_schedule_tree()
            result = dace_program(A)
    for node in _callbacks(tree):
        assert {"A", "B"} < set(node.read_containers)
        assert set(node.read_containers) == set(node.written_containers)
    assert np.allclose(result, expected)


def test_conservative_callbacks_local_arrays():
    """Arrays that do not exist yet, or that belong to one iteration of a map, are not passed to other callbacks."""

    @dace.program
    def program(A: dace.float64[5], n: dace.int64):
        print("Start")
        size = n + 2
        B = np.ones(size)
        _keep(B)
        for i in dace.map[0:5]:
            C = np.zeros(3)
            _keep(C)
            A[i] = C[0] + B[0]
        print("End")

    A = np.arange(5.0)
    KEPT.clear()
    with dace.config.set_temporary("frontend", "conservative_callbacks", value=True):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            first, second, inner, last = _callbacks(program.to_schedule_tree())
            program(A, 3)
    assert first.reachable_arrays == ["A"]
    assert set(second.reachable_arrays) == {"A", "B"}
    assert set(inner.reachable_arrays) == {"A", "B", "C"}
    assert set(last.reachable_arrays) == {"A", "B"}
    assert np.allclose(A, 1)


def test_exact_callbacks():
    """Without the setting, a callback only accesses the arrays that it uses."""

    @dace.program
    def program(A: dace.float64[5], B: dace.float64[5]):
        _keep(A)
        B[0] = 1
        _change_kept()

    with (
        warnings.catch_warnings(),
        dace.config.set_temporary("frontend", "conservative_callbacks", value=False),
    ):
        warnings.simplefilter("ignore")
        first, second = _callbacks(program.to_schedule_tree())
    assert first.read_containers == ["A"]
    assert second.read_containers == []


def _warnings_of(program) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        program.to_schedule_tree()
    return [str(warning.message) for warning in caught if "creating callback" in str(warning.message)]


def test_warning_names_the_expression():
    """The warning contains the code of the program instead of names that the frontend generates."""

    @dace.program
    def program(A: dace.float64[20]):
        value = _opaque(A[2] + 1) * 3
        print(f"{A[0] + 1}")
        return value

    call, use, text = _warnings_of(program)
    assert "code: _opaque(A[2] + 1)\n" in call
    assert "code: _opaque(A[2] + 1) * 3\n" in use
    assert 'the type of "_opaque(A[2] + 1)" is not known' in use
    assert "declare the type of the object" in use
    assert "code: print(f'{A[0] + 1}')\n" in text
    assert not any("__anf" in message for message in (call, use, text))


def test_warning_names_the_statement():
    @dace.program
    def program(A: dace.float64[20]):
        try:
            A[0] = 1 / A[1]
        except ZeroDivisionError:
            A[0] = 0

    (message,) = _warnings_of(program)
    assert "code: try:" in message
    assert "Unsupported statement: try:" in message


def test_warning_names_a_tasklet():
    @dace.program
    def program(A: dace.float64[20], indices: dace.int32[20]):
        for i in dace.map[0:20]:
            with dace.tasklet:
                value << A[indices[indices[i]]]
                result >> A[i]
                result = value

    (message,) = _warnings_of(program)
    assert "code: with dace.tasklet:" in message


if __name__ == "__main__":
    test_force_callbacks("", [])
    test_force_callbacks("numpy.linalg.inv", ["linalg.inv"])
    test_force_callbacks("_increment", ["_increment"])
    test_force_callbacks("undecorated", ["_undecorated"])
    test_force_callbacks("_undecorated, numpy.sum", ["numpy.sum", "_undecorated"])
    test_force_callbacks("numpy.ndarray.sum", ["A.sum"])
    test_force_callbacks("max", ["max"])
    test_force_callbacks("math.*", ["math.sin"])
    test_force_callbacks("numpy.s*", ["numpy.sum", "numpy.sin"])
    test_force_callbacks_in_map()
    test_conservative_callbacks()
    test_conservative_callbacks_local_arrays()
    test_exact_callbacks()
    test_warning_names_the_expression()
    test_warning_names_the_statement()
    test_warning_names_a_tasklet()
