# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The types of powers, and updates that count every occurrence of an index (``numpy.add.at``)."""

import copy
import linecache
import warnings

import numpy as np
import pytest

import dace

INDICES = np.array([1, 3, 3, 3, 5, -1])
VALUES = np.array([5.0, -2, 7, 1, 3, 2])
ARITHMETIC = ("add", "multiply", "minimum", "maximum", "logical_and", "logical_or")
BITWISE = ("bitwise_and", "bitwise_or", "bitwise_xor")


def _program(source: str, ufunc: str):
    """Creates a function from its source code, in which UFUNC stands for a universal function."""
    source, filename = source.replace("UFUNC", f"np.{ufunc}"), f"<{ufunc} {len(source)}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    scope = {"np": np, "dace": dace}
    exec(compile(source, filename, "exec"), scope)
    return scope["update"]


def _compare(function, *args, callbacks=0):
    expected, actual = copy.deepcopy(args), copy.deepcopy(args)
    function(*expected)
    with (
        dace.config.set_temporary("frontend", "strict_fallback", value=True),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always")
        dace.program(function)(*actual)
    for left, right in zip(actual, expected):
        np.testing.assert_allclose(left, right)
    assert sum("creating callback" in str(each.message) for each in caught) == callbacks


# Updates


@pytest.mark.parametrize("ufunc", ARITHMETIC + BITWISE)
def test_update_of_vector(ufunc):
    source = "def update(A, i, v):\n    UFUNC.at(A, i, v)\n    UFUNC.at(A, i, 2)\n"
    _compare(_program(source, ufunc), np.arange(6) + 8, INDICES, np.arange(6) + 3)
    if ufunc not in BITWISE:
        _compare(_program(source, ufunc), np.linspace(0, 4, 6).copy(), INDICES, VALUES)


@pytest.mark.parametrize("ufunc", ("add", "maximum"))
def test_update_of_matrix_in_loop(ufunc):
    source = """def update(A, i, j, v, w):
    UFUNC.at(A, (i, j), v)
    UFUNC.at(A, i, w)
    for k in range(3):
        UFUNC.at(A, (k, j), v)
        UFUNC.at(A[k], j, 1)
"""
    rng = np.random.default_rng(0)
    _compare(_program(source, ufunc), rng.random((6, 6)), INDICES, INDICES[::-1].copy(), VALUES, rng.random((6, 6)))


def test_update_of_element():
    def update(A, i, v):
        for k in range(6):
            np.add.at(A, i[k], v[k])
            np.multiply.at(A, 2, 1.5)

    _compare(update, np.ones(6), INDICES, VALUES)


@pytest.mark.parametrize("dtype", (np.float64, np.int8))
def test_update_is_parallel(dtype):
    def update(A, i, v):
        np.add.at(A, i, v)

    A, indices, values = np.zeros(6, dtype), np.tile(INDICES, 20000), np.ones(120000, dtype)
    sdfg = dace.program(update).to_sdfg(A, indices, values)
    assert any(edge.data.wcr for state in sdfg.states() for edge in state.edges())
    entries = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.MapEntry)]
    assert all(entry.map.schedule != dace.ScheduleType.Sequential for entry in entries)
    _compare(update, A, indices, values)


def test_update_in_map():
    @dace.program
    def update(A, i, v):
        for k in dace.map[0:4]:
            np.add.at(A, i, v)

    A = np.zeros(6)
    update(A, INDICES, VALUES)
    expected = np.zeros(6)
    np.add.at(expected, INDICES, VALUES * 4)
    assert np.allclose(A, expected)


def test_updates_in_python():
    """The order matters, NumPy converts the result after every update, or the operands change with every update."""

    def subtract(A, i, v):
        np.subtract.at(A, i, v)

    def add(A, i, v):
        np.add.at(A, i, v)

    def overlap(A, i, v):
        np.add.at(A, i, A)

    _compare(subtract, np.zeros(6), INDICES, VALUES, callbacks=1)
    _compare(overlap, np.arange(6.0), INDICES, VALUES, callbacks=1)
    _compare(add, np.zeros(6, np.int64), INDICES, VALUES + 0.5, callbacks=1)


# Powers


def _types(function, *args):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = dace.program(function)(*args)
    return [np.asarray(each).dtype for each in (results if isinstance(results, tuple) else (results,))], results


@pytest.mark.parametrize("use_nextgen", (True, False))
def test_power_is_fraction(use_nextgen):
    def program(a, b):
        return a**b

    with dace.config.set_temporary("frontend", "use_nextgen", value=use_nextgen):
        for base, exponent in ((2, -3), (2, 3), (np.arange(1, 4), -2), (np.arange(1, 4), np.arange(-1, 2))):
            types, result = _types(program, base, exponent)
            assert types == [np.float64]
            assert np.allclose(result, np.power(np.asarray(base, float), exponent))


@pytest.mark.parametrize("use_nextgen", (True, False))
def test_power_is_integer(use_nextgen):
    N = dace.symbol("N", nonnegative=True)

    def program(A: dace.int64[3], u: dace.uint8, B: dace.float64[N]):
        x = 0
        for i in range(3):
            x = x + 3**i
        return A**2, A**u, A**N, (-A) ** 3, x

    A = np.array([2, 3, 3037000499])
    with dace.config.set_temporary("frontend", "use_nextgen", value=use_nextgen):
        types, results = _types(program, A, np.uint8(2), np.ones(2))
        assert types == [np.int64] * 5
        for result, expected in zip(results, (A**2, A**2, A**2, (-A) ** 3, 13)):
            assert np.array_equal(result, np.atleast_1d(expected))


def test_assertion_about_exponent():
    def program(a, n):
        assert n >= 0
        return a**n, np.power(a, n)

    types, results = _types(program, 3, 39)
    assert types == [np.int64] * 2 and results[0][0] == results[1][0] == 3**39


def test_power_in_place():
    """The type of an array does not change."""

    def program(A, n):
        A **= n
        A[1:] **= 2

    _compare(program, np.arange(4), np.uint32(3))
    _compare(program, np.arange(4.0), 3)


if __name__ == "__main__":
    pytest.main([__file__])
