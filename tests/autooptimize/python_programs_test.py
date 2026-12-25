# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Programs whose results must be equal to Python after automatic optimization."""

import copy
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import dace
from dace.transformation.auto import auto_optimize
from dace.transformation.interstate import LoopToMap

N = dace.symbol("N")
RECORD = []


def _check(function: Callable, *arguments: Any, calls: int = 1) -> None:
    """Compares the effects of a function on its arguments with those of the optimized DaCe program."""
    program = dace.program(auto_optimize=True)(function)
    for _ in range(calls):
        given, expected = copy.deepcopy(arguments), copy.deepcopy(arguments)
        program(*given)
        function(*expected)
        for result, value in zip(given, expected):
            assert np.allclose(result, value)


def test_previous_element():
    """The first iteration reads the last element, so the index of the read is not an affine function."""

    def program(a: dace.float64[20]):
        for i in range(5):
            a[i] += a[i - 1]

    assert dace.program(program).to_sdfg().apply_transformations_repeated(LoopToMap) == 0
    _check(program, np.random.default_rng(0).random(20))


def test_order_of_callbacks():
    """Loops with Python callbacks are not parallel."""

    def program(a: dace.float64[20]):
        for i in range(20):
            RECORD.append(i)
            a[i] = i

    assert dace.program(program).to_sdfg().apply_transformations_repeated(LoopToMap) == 0
    RECORD.clear()
    dace.program(auto_optimize=True)(program)(np.zeros(20))
    assert RECORD == list(range(20))


def test_zero_initialized_array_in_several_calls():
    """Memory of persistent arrays is only allocated once, but the array must be zero at the start of every call."""
    sdfg = dace.SDFG("zero_initialized_array")
    sdfg.add_array("values", [1000], dace.float64)
    sdfg.add_array("result", [100], dace.float64)
    sdfg.add_transient("total", [100], dace.float64)
    state = sdfg.add_state()
    total = state.add_access("total")
    total.setzero = True
    state.add_mapped_tasklet(
        "accumulate",
        {"i": "0:1000"},
        {"inp": dace.Memlet("values[i]")},
        "out = inp",
        {"out": dace.Memlet("total[i % 100]", wcr="lambda a, b: a + b")},
        output_nodes={"total": total},
        external_edges=True,
    )
    state.add_nedge(total, state.add_write("result"), dace.Memlet("total[0:100]"))
    auto_optimize.make_transients_persistent(sdfg, dace.DeviceType.CPU)

    values = np.random.default_rng(0).random(1000)
    compiled = sdfg.compile()
    for _ in range(2):
        result = np.zeros(100)
        compiled(values=values, result=result)
        assert np.allclose(result, np.sum(values.reshape(10, 100), axis=0))


def test_write_with_index_array():
    """Each iteration of the first loop writes one element, which is not known, and the second reads another."""

    def program(a: dace.float64[6], b: dace.float64[6], indices: dace.int64[6]):
        a[indices] = b[::-1]
        b[::-1] = a[indices]
        a[indices[::-1]] += b * 2

    _check(program, np.arange(6) + 10.0, np.arange(6) + 20.0, np.array([3, 0, 5, 1, 4, 2]))


def test_update_with_small_and_symbolic_dimension():
    """The first dimension is smaller than one tile, which must not make the memlet exceed the array."""

    def program(a: dace.float64[20, 10], indices: dace.int64[N], b: dace.float64[N]):
        a[2:4, indices] += b

    rng = np.random.default_rng(0)
    _check(program, rng.random((20, 10)), rng.permutation(10)[:5], rng.random(5))


def test_map_without_inputs():

    def program(result: dace.float64[3]):
        values = np.arange(9)
        first, second, third = np.split(values, 3)
        result[:] = first + second + third

    _check(program, np.zeros(3))


def test_rows_from_reduction():
    """The rows are views in a loop that becomes a map."""

    def program(a: dace.float64[10], weights: dace.float64[1, 2], result: dace.float64[10, 2]):
        for i in range(10):
            result[i, :] = np.sum(a[i : i + 1, np.newaxis] * weights, axis=0)

    rng = np.random.default_rng(0)
    _check(program, rng.random(10), rng.random((1, 2)), np.zeros((10, 2)))


@pytest.mark.parametrize("auto_optimize", [False, True])
@pytest.mark.parametrize(
    "values",
    [
        np.zeros(1000, dtype=bool),
        np.array([False, True] * 500),
        np.full(1000, -np.inf),
        np.full(1000, np.iinfo(np.int32).min, dtype=np.int32),
        np.arange(1000) // 100 % 5,
    ],
    ids=["false", "alternating", "negative_infinity", "smallest_integer", "repeated"],
)
def test_first_of_equal_values(values, auto_optimize):

    def program(values):
        return np.argmax(values), np.argmin(values)

    first, last = dace.program(auto_optimize=auto_optimize)(program)(values)
    assert first == np.argmax(values)
    assert last == np.argmin(values)


if __name__ == "__main__":
    test_previous_element()
    test_order_of_callbacks()
    test_zero_initialized_array_in_several_calls()
    test_write_with_index_array()
    test_update_with_small_and_symbolic_dimension()
    test_map_without_inputs()
    test_rows_from_reduction()
    test_first_of_equal_values(np.zeros(1000, dtype=bool), True)
