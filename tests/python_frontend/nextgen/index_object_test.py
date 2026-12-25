# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests of tuples, ``slice`` objects, and index arrays with additional dimensions in indices."""

import numpy as np
import pytest

import dace
from dace.frontend.python import nextgen
from dace.sdfg.analysis.schedule_tree import treenodes as tn

Matrix = dace.float64[3, 4]
Vector = dace.float64[4]
Rows = dace.int64[2]
Columns = dace.int64[3]
POSITION = (1, 2)
EVEN_ROWS = slice(0, 3, 2)


def tuple_name(m: Matrix, a: Vector):
    position = (1, 2)
    a[0] = m[position]
    a[1] = m[POSITION] * 2
    m[position] += 5


def slice_name(m: Matrix, a: Vector):
    part = slice(1, 3)
    m[0, part] = a[part] + 1
    m[(2, part)] = 7
    m[EVEN_ROWS, 0] = 9
    reverse = slice(None, None, -1)
    a[reverse] = a * 2


def tuple_with_loop_variable(m: Matrix, a: Vector):
    for i in range(3):
        position = (i, 1)
        m[position] = i
        part = (i, slice(2, 4))
        m[part] = 5 * i
    everything = (slice(None), 1)
    a[:3] = m[everything]


def tuple_in_index_is_an_index_array(m: Matrix, a: Vector):
    columns = (0, 2)
    m[1, columns] = 8
    rows = [0, 2]
    m[rows] = 1


def tuple_in_condition_and_view(m: Matrix, a: Vector):
    if m[POSITION] > 2:
        a[0] = 100
    view = m[1:]
    position = (1, 2)
    view[position] = 77


def broadcast_write(m: Matrix, rows: Rows, columns: Columns):
    m[rows[:, None], columns] += 5


def broadcast_read(m: Matrix, rows: Rows, columns: Columns):
    return m[rows[:, None], columns] * 2


def broadcast_two_new_axes(m: Matrix, rows: Rows, columns: Columns):
    return m[rows[:, np.newaxis], columns[None, :]]


def one_index_array_with_new_axis(m: Matrix, rows: Rows, columns: Columns):
    return m[rows[:, None]]


def new_axis_after_slice(m: Matrix, rows: Rows, columns: Columns):
    return m[:, rows[None, :]]


PROGRAMS = (
    tuple_name,
    slice_name,
    tuple_with_loop_variable,
    tuple_in_index_is_an_index_array,
    tuple_in_condition_and_view,
    broadcast_write,
    broadcast_read,
    broadcast_two_new_axes,
    one_index_array_with_new_axis,
    new_axis_after_slice,
)


def _arguments(program) -> dict[str, np.ndarray]:
    values = dict(
        m=np.arange(12.0).reshape(3, 4).copy(), a=np.arange(4.0), rows=np.array([2, 0]), columns=np.array([3, 0, 1])
    )
    return {name: value for name, value in values.items() if name in program.__annotations__}


@pytest.mark.parametrize("program", PROGRAMS, ids=lambda program: program.__name__)
def test_index_objects(program):
    tree = nextgen.parse_program(dace.program(program))
    assert not [node.reason for node in tree.preorder_traversal() if isinstance(node, tn.PythonCallbackNode)]

    arguments, expected_arguments = _arguments(program), _arguments(program)
    result, expected = tree.as_sdfg()(**arguments), program(**expected_arguments)
    for name, value in arguments.items():
        assert np.array_equal(value, expected_arguments[name]), name
    if expected is not None:
        assert result.shape == expected.shape
        assert np.array_equal(result, expected)


if __name__ == "__main__":
    for each in PROGRAMS:
        test_index_objects(each)
