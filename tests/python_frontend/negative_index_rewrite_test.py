# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The frontend rewrites Python's negative subscripts into explicit ones; the SDFG has no wraparound."""

import numpy as np
import pytest

import dace
from dace.frontend.python.common import DaceSyntaxError
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.sdfg.validation import InvalidSDFGEdgeError
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N", dace.int64)
K = dace.symbol("K", dace.int64)
M = dace.symbol("M", dace.int64)


def subsets_of(sdfg: dace.SDFG, name: str) -> list[str]:
    return [
        str(edge.data.subset)
        for edge, parent in sdfg.all_edges_recursive()
        if isinstance(edge.data, dace.Memlet) and edge.data.data == name
    ]


@dace.program
def read_and_write_index(a: dace.float64[N], b: dace.float64[N]):
    b[-1] = a[-2]
    b[-2] = a[0]


def test_index_read_and_write_counts_from_the_end():
    sdfg = read_and_write_index.to_sdfg(simplify=False)
    assert "N - 2" in subsets_of(sdfg, "a")
    assert "N - 1" in subsets_of(sdfg, "b")
    a, b = np.random.rand(7), np.zeros(7)
    ref = b.copy()
    ref[-1], ref[-2] = a[-2], a[0]
    read_and_write_index(a, b)
    assert np.array_equal(b, ref)


@dace.program
def slices_at_both_ends(a: dace.float64[N], b: dace.float64[N]):
    b[1:] = a[:-1]
    b[:1] = a[-3:-2]


def test_slices_at_both_ends():
    a, b = np.random.rand(9), np.zeros(9)
    ref = b.copy()
    ref[1:] = a[:-1]
    ref[:1] = a[-3:-2]
    slices_at_both_ends(a, b)
    assert np.array_equal(b, ref)


@dace.program
def two_dims(a: dace.float64[N, K], b: dace.float64[N, K]):
    b[-1, :-2] = a[1:-1, -1][-2]
    b[:-1, -3:] = a[1:, -3:] * 2.0


def test_two_dims():
    a, b = np.random.rand(5, 6), np.zeros((5, 6))
    ref = b.copy()
    ref[-1, :-2] = a[1:-1, -1][-2]
    ref[:-1, -3:] = a[1:, -3:] * 2.0
    two_dims(a, b)
    assert np.array_equal(b, ref)


@dace.program
def augmented(a: dace.float64[N], b: dace.float64[N, N]):
    a[-1] += 3.0
    a[:-2] *= 2.0
    b[-2:, -1] -= a[-3:-1]


def test_augmented_assignment():
    a, b = np.random.rand(6), np.random.rand(6, 6)
    ra, rb = a.copy(), b.copy()
    ra[-1] += 3.0
    ra[:-2] *= 2.0
    rb[-2:, -1] -= ra[-3:-1]
    augmented(a, b)
    assert np.array_equal(a, ra)
    assert np.array_equal(b, rb)


@dace.program
def in_map_and_loop(a: dace.float64[N, N], b: dace.float64[N, N]):
    for i in dace.map[0:N]:
        b[i, -1] = a[i, -2] + a[-1, i]
    for j in range(1, N):
        b[j, 0] = a[-1, :-1][j - 1] + a[-j - 1 + N, -1]


def test_inside_map_and_loop():
    a, b = np.random.rand(6, 6), np.zeros((6, 6))
    ref = b.copy()
    for i in range(6):
        ref[i, -1] = a[i, -2] + a[-1, i]
    for j in range(1, 6):
        ref[j, 0] = a[-1, :-1][j - 1] + a[-j - 1, -1]
    in_map_and_loop(a, b)
    assert np.array_equal(b, ref)


@dace.program
def through_view(a: dace.float64[N], b: dace.float64[N]):
    tail = a[-4:]
    tail[-1] = 5.0
    b[:4] = tail


def test_view_of_a_negative_slice():
    a, b = np.random.rand(8), np.zeros(8)
    ra, rb = a.copy(), b.copy()
    rtail = ra[-4:]
    rtail[-1] = 5.0
    rb[:4] = rtail
    through_view(a, b)
    assert np.array_equal(a, ra)
    assert np.array_equal(b, rb)


@dace.program
def stop_zero(b: dace.float64[N]):
    b[:0] = 1.0


def test_a_stop_of_zero_is_empty():
    # Reproducer: ``b[:0]`` read its stop as ``-1`` and wrapped it to ``N - 1``, filling the whole array.
    b = np.zeros(5)
    stop_zero(b)
    assert np.array_equal(b, np.zeros(5))


@dace.program
def index_list(a: dace.float64[5], b: dace.float64[3]):
    b[:] = a[[-1, 0, -3]]


def test_negative_entries_of_an_index_list():
    # Reproducer: the constant index list reached the run time as ``-1``, an out-of-bounds read.
    a, b = np.random.rand(5), np.zeros(3)
    index_list(a, b)
    assert np.array_equal(b, a[[-1, 0, -3]])


@dace.program
def index_list_beyond_the_start(a: dace.float64[5], b: dace.float64[2]):
    b[:] = a[[-6, 0]]


def test_an_index_list_entry_beyond_the_start_is_rejected():
    # Reproducer: ``-6`` on 5 elements passed validation and read out of bounds at run time.
    with pytest.raises(DaceSyntaxError, match="out of bounds"):
        index_list_beyond_the_start.to_sdfg(simplify=False)


@dace.program
def symbol_in_index_list(a: dace.float64[10], b: dace.float64[10]):
    for i in dace.map[0:9]:
        b[i] = a[[i, 0]][0]


def test_a_symbol_in_an_index_list_is_reported_as_not_constant():
    # Reproducer: the list was rejected as having a negative entry, which it does not.
    with pytest.raises(DaceSyntaxError, match="not an integer known at parse time"):
        symbol_in_index_list.to_sdfg(simplify=False)


@dace.program
def slice_beyond_the_start(a: dace.float64[5], b: dace.float64[5]):
    b[:] = a[-100:]
    b[:0] = a[:-100]


def test_a_slice_bound_beyond_the_start_clamps():
    # Reproducer: ``a[-100:]`` became ``a[-95:5]`` and failed to broadcast; Python clamps the start to 0.
    a, b = np.random.rand(5), np.zeros(5)
    slice_beyond_the_start(a, b)
    assert np.array_equal(b, a[-100:])


@dace.program
def index_beyond_the_start(a: dace.float64[5], b: dace.float64[5]):
    b[0] = a[-6]


def test_an_index_beyond_the_start_is_rejected():
    # Reproducer: ``a[-6]`` became ``a[-1]``, an out-of-bounds read at run time instead of numpy's IndexError.
    with pytest.raises(DaceSyntaxError, match="out of bounds"):
        index_beyond_the_start.to_sdfg(simplify=False)


@dace.program
def unknown_sign(a: dace.float64[N], b: dace.float64[N], k: dace.int64):
    b[0] = a[-k]


def test_an_index_of_unknown_sign_never_wraps():
    sdfg = unknown_sign.to_sdfg(simplify=False)
    assert not [s for s in subsets_of(sdfg, "a") if "N" in s]


@dace.program
def chained(a: dace.float64[N, M], b: dace.float64[N]):
    for i in range(N):
        b[i] = a[i][-2]
        a[i][-1] = 1.0


def test_a_chained_subscript_counts_from_the_end_of_its_own_axis():
    a = np.arange(15.0).reshape(3, 5).copy()
    b, expected = np.zeros(3), a.copy()
    expected[:, -1] = 1.0
    chained(a=a, b=b, N=3, M=5)
    assert np.array_equal(b, expected[:, -2]) and np.array_equal(a, expected)


@dace.program
def shifted_back(c: dace.float64[N], k: dace.int64):
    for i in range(N):
        c[i] = c[i - k] + 1.0


# Reproducer: canonicalize runs the loop in parallel under ``k >= 1``, where the first read is ``c[-k]``, and validation
# rejected the program although a run with ``k == 0`` never enters that branch
def test_a_bound_negative_only_under_a_branch_condition_is_no_error():
    sdfg = shifted_back.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    c = np.arange(6.0)
    sdfg(c=c, k=0, N=6)
    assert np.array_equal(c, np.arange(6.0) + 1.0)


def constant_index_under(guard: str | None) -> dace.SDFG:
    """``if guard: a[-99] = 1``, or the bare store without a guard."""
    sdfg = dace.SDFG("constant_index_under_a_guard")
    sdfg.add_array("a", [5], dace.float64)
    sdfg.add_symbol("k", dace.int64)
    region = sdfg
    if guard is not None:
        block = ConditionalBlock("guard")
        sdfg.add_node(block, is_start_block=True)
        region = ControlFlowRegion("arm", sdfg=sdfg)
        block.add_branch(CodeBlock(guard), region)
    state = region.add_state("store", is_start_block=True)
    tasklet = state.add_tasklet("one", {}, {"o"}, "o = 1.0")
    state.add_edge(tasklet, "o", state.add_write("a"), None, dace.Memlet("a[-99]"))
    return sdfg


# Reproducer: CloudSC's ``imelt[4] = -99`` folds into the arm ``iphase[4] == 2``, which never runs (ault 943630)
def test_a_constant_negative_index_is_an_error_only_outside_a_branch():
    constant_index_under("k == 2").validate()
    with pytest.raises(InvalidSDFGEdgeError, match="negative out-of-bounds"):
        constant_index_under(None).validate()


if __name__ == "__main__":
    test_index_read_and_write_counts_from_the_end()
    test_slices_at_both_ends()
    test_two_dims()
    test_augmented_assignment()
    test_inside_map_and_loop()
    test_view_of_a_negative_slice()
    test_a_stop_of_zero_is_empty()
    test_negative_entries_of_an_index_list()
    test_an_index_list_entry_beyond_the_start_is_rejected()
    test_a_symbol_in_an_index_list_is_reported_as_not_constant()
    test_a_slice_bound_beyond_the_start_clamps()
    test_an_index_beyond_the_start_is_rejected()
    test_an_index_of_unknown_sign_never_wraps()
    test_a_chained_subscript_counts_from_the_end_of_its_own_axis()
    test_a_bound_negative_only_under_a_branch_condition_is_no_error()
    test_a_constant_negative_index_is_an_error_only_outside_a_branch()
