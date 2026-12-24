# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Redundant copy removal: a view that replaces a transient takes the strides of the elements the copy wrote."""

import numpy as np
import pytest

import dace
from dace import data
from dace.transformation.dataflow import RedundantArray, RedundantSecondArray


# Reproducer: alexnet's column buffers are copied as a reshape into the columns ``k:k+96`` of one matrix, and the view
# that replaced them kept its own packed strides: every output of the kernel was wrong
def test_a_reshape_into_scattered_elements_keeps_the_copy():
    sdfg = dace.SDFG("reshape_into_columns")
    sdfg.add_array("X", [2, 3], dace.float64)
    sdfg.add_array("B", [3, 4], dace.float64)
    sdfg.add_array("A", [6], dace.float64, transient=True)
    state = sdfg.add_state()
    a = state.add_access("A")
    state.add_mapped_tasklet(
        "fill",
        {"i": "0:2", "j": "0:3"},
        {"x": dace.Memlet("X[i, j]")},
        "o = x",
        {"o": dace.Memlet("A[3 * i + j]")},
        output_nodes={"A": a},
        external_edges=True,
    )
    state.add_edge(a, None, state.add_write("B"), None, dace.Memlet("A[0:6]", other_subset="0:3, 1:3"))
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(RedundantArray) == 0

    x = np.arange(6, dtype=np.float64).reshape(2, 3) + 1
    b = np.zeros((3, 4))
    sdfg(X=x, B=b)
    assert np.array_equal(b[:, 1:3], x.reshape(3, 2))
    assert not b[:, [0, 3]].any()


def strides_of(shape: list[int], order: str) -> list[int]:
    return [int(np.prod(shape[:d] if order == "F" else shape[d + 1 :])) for d in range(len(shape))]


# Code generation moves the elements of a Fortran array in Fortran order and all others in the C order of the target
@pytest.mark.parametrize(
    "a_shape, a_order, b_shape, b_order, subset, taken, folds",
    [
        ([6], "C", [2, 3], "F", "0:2, 0:3", "C", False),
        ([2, 3], "C", [4, 6], "C", "1, 0:6", "C", True),
        ([2, 3], "F", [6], "C", "0:6", "F", True),
        ([2, 3, 2], "F", [3, 4], "F", "0:3, 0:4", "F", True),
    ],
)
def test_a_reshape_lands_where_the_copy_puts_it(a_shape, a_order, b_shape, b_order, subset, taken, folds):
    sdfg = dace.SDFG(f"reshape_{len(a_shape)}{a_order}_into_{len(b_shape)}{b_order}")
    size = int(np.prod(a_shape))
    sdfg.add_array("X", [size], dace.float64)
    sdfg.add_array("A", a_shape, dace.float64, transient=True, strides=strides_of(a_shape, a_order))
    sdfg.add_array("B", b_shape, dace.float64, strides=strides_of(b_shape, b_order))
    state = sdfg.add_state()
    a = state.add_access("A")
    params = [f"i{d}" for d in range(len(a_shape))]
    linear = " + ".join(f"{stride} * {p}" for stride, p in zip(strides_of(a_shape, "C"), params))
    state.add_mapped_tasklet(
        "fill",
        {p: f"0:{n}" for p, n in zip(params, a_shape)},
        {"x": dace.Memlet(f"X[{linear}]")},
        "o = x",
        {"o": dace.Memlet(f"A[{', '.join(params)}]")},
        output_nodes={"A": a},
        external_edges=True,
    )
    whole = ", ".join(f"0:{n}" for n in a_shape)
    state.add_edge(a, None, state.add_write("B"), None, dace.Memlet(f"A[{whole}]", other_subset=subset))
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(RedundantArray) == int(folds)

    x = np.arange(1, size + 1, dtype=np.float64)
    b = np.zeros(b_shape, order=b_order)
    sdfg(X=x, B=b)
    region = tuple(slice(*map(int, r.split(":"))) if ":" in r else int(r) for r in subset.split(","))
    moved = x.reshape(a_shape).ravel(order=taken)
    assert np.array_equal(b[region], moved.reshape(b[region].shape, order=taken))


def test_a_view_of_every_other_element_steps_as_the_copy_did():
    sdfg = dace.SDFG("view_of_every_other_element")
    sdfg.add_array("X", [6], dace.float64)
    sdfg.add_array("Y", [3], dace.float64)
    sdfg.add_array("A", [3, 1], dace.float64, transient=True)
    state = sdfg.add_state()
    a = state.add_access("A")
    state.add_edge(state.add_read("X"), None, a, None, dace.Memlet("X[0:6:2]", other_subset="0:3, 0"))
    state.add_mapped_tasklet(
        "use",
        {"i": "0:3"},
        {"x": dace.Memlet("A[i, 0]")},
        "o = x",
        {"o": dace.Memlet("Y[i]")},
        input_nodes={"A": a},
        external_edges=True,
    )
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(RedundantSecondArray) == 1
    assert isinstance(sdfg.arrays["A"], data.View)

    x = np.arange(6, dtype=np.float64)
    y = np.zeros(3)
    sdfg(X=x, Y=y)
    assert np.array_equal(y, x[::2])


def test_a_view_of_a_reduction_result_steps_as_the_copy_did():
    sdfg = dace.SDFG("reduction_into_every_other_element")
    sdfg.add_array("X", [3, 4], dace.float64)
    sdfg.add_array("B", [6], dace.float64)
    sdfg.add_array("A", [3], dace.float64, transient=True)
    state = sdfg.add_state()
    total = state.add_reduce("lambda x, y: x + y", [1], 0)
    a = state.add_access("A")
    state.add_edge(state.add_read("X"), None, total, "_in", dace.Memlet("X[0:3, 0:4]"))
    state.add_edge(total, "_out", a, None, dace.Memlet("A[0:3]"))
    state.add_edge(a, None, state.add_write("B"), None, dace.Memlet("A[0:3]", other_subset="0:6:2"))
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(RedundantArray) == 1
    assert isinstance(sdfg.arrays["A"], data.View)

    x = np.arange(12, dtype=np.float64).reshape(3, 4)
    b = np.zeros(6)
    sdfg(X=x, B=b)
    assert np.array_equal(b[::2], x.sum(axis=1))
    assert not b[1::2].any()


if __name__ == "__main__":
    test_a_reshape_into_scattered_elements_keeps_the_copy()
    test_a_reshape_lands_where_the_copy_puts_it([6], "C", [2, 3], "F", "0:2, 0:3", "C", False)
    test_a_reshape_lands_where_the_copy_puts_it([2, 3], "C", [4, 6], "C", "1, 0:6", "C", True)
    test_a_reshape_lands_where_the_copy_puts_it([2, 3], "F", [6], "C", "0:6", "F", True)
    test_a_reshape_lands_where_the_copy_puts_it([2, 3, 2], "F", [3, 4], "F", "0:3, 0:4", "F", True)
    test_a_view_of_every_other_element_steps_as_the_copy_did()
    test_a_view_of_a_reduction_result_steps_as_the_copy_did()
