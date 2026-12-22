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


def test_reversed_with_symbolic_bounds():
    N = dace.symbol("N")

    @dace.program
    def program(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], k: dace.int64):
        a[:] = b[::-1]
        b[k:0:-1] = a[1 : k + 1]
        b[-2:-4:-1] = a[:2]
        c[:k] = b[k - 1 :: -1]
        c[-3:] = a[k:0:-2][:1]

    def arguments():
        return np.arange(9.0), np.arange(9.0) + 10, np.arange(9.0) + 20, 3

    assert not any(isinstance(node, tn.PythonCallbackNode) for node in program.to_schedule_tree().preorder_traversal())
    expected, result = arguments(), arguments()
    program.f(*expected)
    program(*result)
    for expected_array, result_array in zip(expected, result):
        assert np.array_equal(expected_array, result_array)


def test_size_of_strided_slices():
    N = dace.symbol("N")

    @dace.program
    def program(a: dace.float64[N], c: dace.float64[N], k: dace.int64):
        backward = a[k:0:-2] + 1
        forward = a[1:k:2] * 2
        c[0] = np.sum(backward)
        c[1] = np.sum(forward)
        c[2] = backward.shape[0]
        c[3] = forward.shape[0]

    compiled = program.to_sdfg().compile()
    for k in range(2, 6):
        a, expected, result = np.arange(9.0), np.zeros(9), np.zeros(9)
        program.f(a, expected, k)
        compiled(a=a, c=result, k=k, N=9)
        assert np.array_equal(result, expected)


def test_empty_reversed_slice():
    def function(a, b, matrix, indices, mask):
        a[1:4:-1] = 5

    _check(function, allow_callbacks=True)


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
    test_reversed_with_symbolic_bounds()
    test_size_of_strided_slices()
    test_empty_reversed_slice()
    test_map_parameter_with_used_name()
