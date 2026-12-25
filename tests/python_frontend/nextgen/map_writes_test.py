# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Several writes and updates of one container within a map: each of them must be visible after the map, unless a later one
overwrites it. The programs run in Python for the expected results.
"""

import copy
from collections.abc import Callable

import numpy as np
import pytest

import dace


def two_elements(A: dace.float64[5, 10], x: dace.float64[5, 2]):
    for i in dace.map[0:5]:
        for j in dace.map[0:10]:
            x[i, 0] += A[i, j]
            x[i, 1] += A[i, j] * 2


def same_element(A: dace.float64[5, 10], x: dace.float64[5, 2]):
    for i in dace.map[0:5]:
        for j in dace.map[0:10]:
            x[i, 0] += A[i, j]
            x[i, 0] += A[i, j] * 2


def sequential_reads(A: dace.float64[5, 10], x: dace.float64[5, 2]):
    for i in dace.map[0:5]:
        x[i, 0] = x[i, 0] + A[i, 0]
        x[i, 1] = x[i, 1] + A[i, 1]


def copy_and_read(A: dace.float64[5, 10], x: dace.float64[5, 2]):
    for i in dace.map[0:5]:
        x[i, 0] = A[i, 0]
        x[i, 1] = A[i, 1]
        A[i, 3] = x[i, 0]


def chain_in_transient(A: dace.float64[5, 10], x: dace.float64[5, 2]):
    t = np.zeros((5, 3))
    for i in dace.map[0:5]:
        t[i, 0] = A[i, 0]
        t[i, 1] = t[i, 0] + 1
        t[i, 2] = t[i, 1] + A[i, 1]
    x[:, 0] = t[:, 0] + t[:, 1]
    x[:, 1] = t[:, 2]


def sums_and_maximum(A: dace.float64[5, 10], x: dace.float64[5, 2]):
    s = np.zeros(3)
    for i in dace.map[0:5]:
        for j in dace.map[0:10]:
            a = A[i, j]
            s[0] += a
            s[1] += a * a
            s[2] = max(s[2], a)
    x[0, 0] = s[0]
    x[1, 0] = s[1]
    x[2, 0] = s[2]


def map_then_element(A: dace.float64[5, 10], x: dace.float64[5, 2]):
    s = np.zeros(10)
    for i in dace.map[0:5]:
        for j in dace.map[0:10]:
            s[j] += A[i, j]
        s[0] += 1.0
        x[i, 1] = 3
    x[0, 0] = s[0]
    x[1, 0] = s[4]


def condition_and_update(A: dace.float64[5, 10], x: dace.float64[5, 2]):
    s = np.zeros(2)
    for i in dace.map[0:5]:
        if A[i, 0] > 0.5:
            s[0] += A[i, 1]
        s[1] += A[i, 2]
    x[0, :] = s


def same_element_of_transient(A: dace.float64[5, 10], x: dace.float64[5, 2]):
    s = np.zeros(2)
    for i in dace.map[0:5]:
        for j in dace.map[0:10]:
            s[0] += A[i, j]
            s[0] += A[i, j] * 2
            s[1] += 1
    x[0, :] = s


def read_of_other_element(A: dace.float64[5, 10], x: dace.float64[5, 2]):
    s = np.zeros(3)
    for i in dace.map[0:5]:
        s[0] += A[i, 1]
        A[i, 0] = s[2]
        s[1] += A[i, 2]
    x[0, :] = s[:2]


def overwritten_after_read(A: dace.float64[5, 10], x: dace.float64[5, 2]):
    s = np.zeros((5, 3))
    for i in dace.map[0:5]:
        s[i, 0] = A[i, 0]
        s[i, 1] = A[i, 1]
        A[i, 2] = s[i, 0]
        s[i, 0] = 5
        s[i, 2] = s[i, 0] + s[i, 1]
    x[0, 0] = s[:, 0].sum() + 2 * s[:, 1].sum()
    x[0, 1] = s[:, 2].sum()


def several_maps(A: dace.float64[5, 10], x: dace.float64[5, 2]):
    s = np.zeros((5, 10))
    for i in dace.map[0:5]:
        for j in dace.map[0:5]:
            s[i, j] = A[i, j]
        s[i, 7] = s[i, 2] + 1
        for j in dace.map[5:7]:
            s[i, j] = s[i, 7] + s[i, 1]
    A[:] = s


def write_through_view(A: dace.float64[5, 10], x: dace.float64[5, 2]):
    s = np.zeros((5, 10))
    for i in dace.map[0:5]:
        v = s[i, 2:5]
        s[i, 0] = 3
        v[1] = 4
        s[i, 9] = v[1] + s[i, 0]
        s[i, 1:3] = A[i, 1:3]
    A[:] = s


def data_dependent_element(A: dace.float64[5, 10], x: dace.float64[5, 2]):
    s = np.zeros(2)
    c = np.zeros(2, np.int64)
    for i in dace.map[0:5]:
        k = i % 2
        s[k] += A[i, 0]
        c[k] += 1
        s[0] += 1
    x[0, :] = s
    x[1, :] = c


PROGRAMS = [
    two_elements,
    same_element,
    sequential_reads,
    copy_and_read,
    chain_in_transient,
    sums_and_maximum,
    map_then_element,
    condition_and_update,
    same_element_of_transient,
    read_of_other_element,
    overwritten_after_read,
    several_maps,
    write_through_view,
    data_dependent_element,
]


@pytest.mark.parametrize("simplify", [False, True])
@pytest.mark.parametrize("function", PROGRAMS, ids=lambda function: function.__name__)
def test_writes_in_map(function: Callable, simplify: bool) -> None:
    arguments = (np.random.default_rng(1).random((5, 10)), np.arange(10.0).reshape(5, 2).copy())
    expected = copy.deepcopy(arguments)
    function(*expected)
    dace.program(function).to_sdfg(simplify=simplify)(*arguments)
    for actual, reference in zip(arguments, expected):
        assert np.allclose(actual, reference)


def test_updates_are_atomic() -> None:
    """Updates are connected to the exit of the map, since the code of others is not atomic."""
    sdfg = dace.program(sums_and_maximum).to_sdfg(simplify=False)
    updates = [
        edge
        for state in sdfg.states()
        for edge in state.edges()
        if edge.data.wcr is not None and isinstance(edge.src, dace.nodes.Tasklet)
    ]
    assert len(updates) == 3
    assert all(isinstance(edge.dst, dace.nodes.MapExit) for edge in updates)


def test_updates_in_nested_scopes_are_atomic() -> None:
    """The array belongs to one iteration of the outer map, so only the scope within can update it concurrently."""

    @dace.program
    def sum_of_rows(values: dace.float64[50, 64], results: dace.float64[50]):
        for i in dace.map[0:50] @ dace.ScheduleType.Sequential:
            total = np.zeros(1)
            for start in dace.map[0:8] @ dace.ScheduleType.CPU_Multicore:
                part = 0.0
                for j in range(start, 64, 8):
                    part += values[i, j]
                total[0] += part
            results[i] = total[0]

    values, results = np.random.default_rng(0).random((50, 64)), np.zeros(50)
    sdfg = sum_of_rows.to_sdfg()
    assert "reduce_atomic" in sdfg.generate_code()[0].clean_code
    sdfg(values=values, results=results)
    assert np.allclose(results, values.sum(axis=1))


def test_call_with_index_from_array() -> None:
    @dace.program
    def scatter(target: dace.float64[8], indices: dace.int64[8], values: dace.float64[8]):
        for i in dace.map[0:8]:
            target[indices[i]] = np.sqrt(values[i])

    indices, values, target = np.random.default_rng(0).permutation(8), np.arange(8.0), np.zeros(8)
    sdfg = scatter.to_sdfg()
    assert not any(isinstance(descriptor.dtype, dace.dtypes.callback) for descriptor in sdfg.arrays.values())
    assert not sdfg.callback_mapping
    sdfg(target=target, indices=indices, values=values)
    assert np.allclose(target[indices], np.sqrt(values))


def test_storage_of_new_array() -> None:
    """Changing the storage of a new array does not create another array."""

    @dace.program
    def scratch(values: dace.float64[8]):
        for i in dace.map[0:8]:
            local = np.empty(4) @ dace.StorageType.Register
            local[:] = values[i]
            values[i] = local[1] + local[2]

    sdfg = scratch.to_sdfg(simplify=False)
    arrays = [d for nested in sdfg.all_sdfgs_recursive() for d in nested.arrays.values() if d.shape == (4,)]
    assert {descriptor.storage for descriptor in arrays} == {dace.StorageType.Register}
    assert any("local" in nested.arrays for nested in sdfg.all_sdfgs_recursive())
    values = np.arange(8.0)
    sdfg(values=values)
    assert np.allclose(values, 2 * np.arange(8.0))


if __name__ == "__main__":
    for program in PROGRAMS:
        test_writes_in_map(program, False)
        test_writes_in_map(program, True)
    test_updates_are_atomic()
    test_updates_in_nested_scopes_are_atomic()
    test_call_with_index_from_array()
    test_storage_of_new_array()
