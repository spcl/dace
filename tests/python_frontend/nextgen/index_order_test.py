# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Programs that depend on the order in which elements are read and written: reversed slices, index arrays, and statements
that read the array they write.
"""

import numpy as np
import pytest

import dace
from dace.frontend.python.common import DaceSyntaxError
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def _arguments() -> dict[str, np.ndarray]:
    return {
        "a": np.arange(6) + 10.0,
        "b": np.arange(6) + 20.0,
        "matrix": np.arange(24).reshape(6, 4).copy() + 100.0,
        "indices": np.array([3, 0, 5, 1, 4, 2]),
        "mask": np.array([True, False, True, True, False, True]),
    }


def _check(function, allow_callbacks: bool = False) -> None:
    """Compares a program to Python."""
    types = {name: dace.data.create_datadescriptor(value) for name, value in _arguments().items()}
    function.__annotations__.update(types)
    program = dace.program(function)
    tree = program.to_schedule_tree()
    assert allow_callbacks or not any(isinstance(node, tn.PythonCallbackNode) for node in tree.preorder_traversal())
    expected, result = _arguments(), _arguments()
    function(**expected)
    program(**result)
    for name, value in expected.items():
        assert np.array_equal(result[name], value), name


def test_reversed_with_index_arrays():
    def function(a, b, matrix, indices, mask):
        a[indices] = b[::-1]
        b[::-1] = a[indices]
        a[indices[::-1]] += b * 2
        b[4:1:-1] = a[indices[1:4]]
        matrix[indices, ::-1] = matrix[indices, :] + 1
        matrix[indices, indices % 4] = b[::-1]

    _check(function)


def test_reversed_operands():
    def function(a, b, matrix, indices, mask):
        a[0] = np.argmax(b[::-1])
        a[:4] = b[::-1] @ matrix
        b[:] = np.concatenate((a[2::-1], a[3:]))
        matrix[::-1, 0] = b
        matrix[:] = matrix[::-1, ::-1]

    _check(function)


def test_part_of_operand_with_index_array():
    def function(a, b, matrix, indices, mask):
        a[indices] = matrix[:, 1]
        a[indices[:3]] = matrix[4::-2, 0]

    _check(function)


def test_reads_of_written_array():
    """All elements are read before the first one is written."""

    def function(a, b, matrix, indices, mask):
        a[:] = a[indices]
        matrix[:] = matrix[indices, ::-1]
        matrix[:, 0:1] = matrix[indices, 0:1]
        indices[:] = indices[indices]

    _check(function)


def test_mask_with_fixed_dimension():
    def function(a, b, matrix, indices, mask):
        matrix[mask, 1] = 2.0
        matrix[0, mask[:4]] = 3.0

    _check(function)


def test_index_array_into_reversed_view():
    """The view is a Python object, as DaCe has no reversed views."""

    def function(a, b, matrix, indices, mask):
        a[::-1][indices] = b

    _check(function, allow_callbacks=True)


def test_reversed_copies():
    def function(a, b, matrix, indices, mask):
        b[0] = 7
        c = b[::-1]
        a[:] = c
        c = a * 2  # Another array
        c[0] = 1
        b[:] = c

    _check(function)


@pytest.mark.parametrize("change", ("view", "in_place", "source"))
def test_modified_reversed_view(change):
    """Slices are views in NumPy. DaCe copies reversed slices, so that programs must not modify them."""

    @dace.program
    def view(a: dace.float64[6], b: dace.float64[6]):
        c = b[::-1]
        c[0] = 1

    @dace.program
    def in_place(a: dace.float64[6], b: dace.float64[6]):
        c = b[::-1]
        c += 1

    @dace.program
    def source(a: dace.float64[6], b: dace.float64[6]):
        c = b[::-1]
        b[0] = 1
        a[:] = c

    program = {"view": view, "in_place": in_place, "source": source}[change]
    with pytest.raises(DaceSyntaxError, match="reversed view"):
        program.to_schedule_tree()


def test_map_parameter_with_used_name():
    def function(a, b, matrix, indices, mask):
        i = 5
        for i in dace.map[0:6]:
            a[i] = i

    _check(function)


if __name__ == "__main__":
    test_reversed_with_index_arrays()
    test_reversed_operands()
    test_part_of_operand_with_index_array()
    test_reads_of_written_array()
    test_mask_with_fixed_dimension()
    test_index_array_into_reversed_view()
    test_reversed_copies()
    test_modified_reversed_view("view")
    test_modified_reversed_view("in_place")
    test_modified_reversed_view("source")
    test_map_parameter_with_used_name()
