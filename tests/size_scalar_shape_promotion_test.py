# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A size computed in the program (``nt = Nt + 1; np.empty(nt)``) is read into a fresh symbol at every use as a shape;
the size descriptor stays."""

import numpy as np
import pytest

import dace
from dace.frontend.python.common import DaceSyntaxError

N = dace.symbol("N")


@dace.program
def size_from_empty(a: dace.float64[N], Nt: dace.int64, out: dace.float64[N]):
    b = np.empty(Nt + 1, dace.float64)
    for i in range(N):
        b[i] = a[i] * 2.0
    for i in range(N):
        out[i] = b[i]


@dace.program
def size_from_empty_into_a_branch(a: dace.float64[N], Nt: dace.int64, out: dace.float64[N]):
    b = np.empty(Nt + 1, dace.float64)
    if Nt > 2:
        for i in range(N):
            b[i] = a[i] * 2.0
        for i in range(N):
            out[i] = b[i]
    else:
        for i in range(N):
            out[i] = 0.0


@dace.program
def calls_size_from_empty(a: dace.float64[N], Nt: dace.int64, out: dace.float64[N]):
    size_from_empty(a, Nt, out)


def test_size_descriptor_survives_its_use_as_a_shape():

    @dace.program
    def read_after_use(a: dace.float64[N], Nt: dace.int64, out: dace.float64[N]):
        m = Nt + 1
        b = np.empty(m, dace.float64)
        b[0] = 1.0
        out[:] = a + m

    @dace.program
    def reassigned_after_use(a: dace.float64[N], Nt: dace.int64, out: dace.float64[N]):
        m = Nt + 1
        b = np.empty(m, dace.float64)
        b[0] = 1.0
        m = 99
        out[:] = a + m

    a = np.arange(5, dtype=np.float64)
    for program, added in ((read_after_use, 8), (reassigned_after_use, 99)):
        out = np.zeros(5)
        program(a, np.int64(7), out, N=5)
        assert np.allclose(out, a + added)


def test_two_arrays_from_a_reassigned_size_keep_their_own_extents():

    @dace.program
    def two_arrays(Nt: dace.int64, out: dace.float64[1]):
        m = Nt
        b = np.empty(m, dace.float64)
        for i in range(64):
            b[i] = 1.0
        m = 2
        c = np.empty(m, dace.float64)
        c[0] = 0.0
        out[0] = np.sum(b)

    out = np.zeros(1)
    two_arrays(np.int64(64), out)
    assert out[0] == 64.0


def test_a_size_reused_as_an_index_does_not_rebind_the_extent():

    @dace.program
    def reused_as_index(out: dace.float64[1]):
        m = 8
        a = np.empty(m, dace.float64)
        for i in range(8):
            a[i] = i * 1.0
        m = 2
        out[0] = a[m]

    out = np.zeros(1)
    reused_as_index(out)
    assert out[0] == 2.0


@pytest.mark.parametrize("simplify", [False, True])
def test_shape_stays_correct_through_simplify(simplify):
    a = np.arange(6, dtype=np.float64)
    out = np.zeros(6)
    size_from_empty.to_sdfg(simplify=simplify)(a=a, Nt=np.int64(9), out=out, N=6)
    assert np.allclose(out, a * 2.0)


def test_a_size_one_array_is_read_through_a_subscript():

    @dace.program
    def from_size_one_array(nt: dace.int64[1], out: dace.float64[4]):
        b = np.empty(nt, dace.float64)
        b[0] = 1.0
        out[0] = b[0]

    out = np.zeros(4)
    from_size_one_array(np.array([4], dtype=np.int64), out)
    assert np.allclose(out, [1.0, 0.0, 0.0, 0.0])


@pytest.mark.parametrize("program", [size_from_empty_into_a_branch, calls_size_from_empty])
def test_a_size_assigned_into_a_region_is_defined_before_the_allocation(program):
    a = np.arange(6, dtype=np.float64)
    out = np.zeros(6)
    program(a=a, Nt=np.int64(9), out=out)
    assert np.allclose(out, a * 2.0)


def test_a_size_promoted_in_one_branch_is_not_reused_in_a_sibling():
    """The promotion edge lives in the branch that allocated first; the sibling must read the scalar again."""

    @dace.program
    def sibling_branches(Nt: dace.int64, out: dace.float64[1]):
        m = Nt + 1
        if Nt > 2:
            b = np.empty(m, dace.float64)
            b[0] = 1.0
            out[0] = b[0]
        else:
            c = np.empty(m, dace.float64)
            c[0] = 2.0
            out[0] = c[0]

    for nt, expected in ((1, 2.0), (5, 1.0)):
        out = np.zeros(1)
        sibling_branches(np.int64(nt), out)
        assert out[0] == expected


def test_every_promotion_is_its_own_symbol():
    """
    Two reads of a size are unrelated extents, so combining them is refused at parse time, not aliased. The new
    frontend compiles programs that do not return the result, which is correct as the size does not change.
    """

    @dace.program
    def two_creations(n: dace.int64):
        return np.ones(n, dtype=np.int64) - np.ones(n, dtype=np.int64)

    @dace.program
    def creation_and_slice(n: dace.int64, psi: dace.float64[N, N]):
        tg = np.zeros((N, n), dtype=np.float64)
        tg[:, :] = psi[:, :n]

    if dace.Config.get_bool("frontend", "use_nextgen"):

        @dace.program
        def sum_of_two_creations(n: dace.int64, out: dace.float64[1]):
            out[0] = np.sum(np.ones(n, dtype=np.int64) + np.ones(n, dtype=np.int64))

        @dace.program
        def sum_of_slice(n: dace.int64, psi: dace.float64[N, N], out: dace.float64[1]):
            tg = np.zeros((N, n), dtype=np.float64)
            tg[:, :] = psi[:, :n]
            out[0] = np.sum(tg)

        out = np.zeros(1)
        sum_of_two_creations(np.int64(7), out)
        assert out[0] == 14.0
        psi = np.arange(25, dtype=np.float64).reshape(5, 5).copy()
        sum_of_slice(np.int64(3), psi, out)
        assert out[0] == np.sum(psi[:, :3])
        return

    for program in (two_creations, creation_and_slice):
        with pytest.raises(IndexError, match="broadcast"):
            program.to_sdfg(simplify=False)


def test_a_shape_in_a_loop_reads_the_size_the_previous_iteration_wrote():

    @dace.program
    def size_grows_in_a_loop(out: dace.float64[4]):
        n = 2
        out[3] = np.sum(np.ones(n))
        for k in range(3):
            buf = np.ones(n)
            out[k] = np.sum(buf[:n])
            n = n + 1

    out = np.zeros(4)
    size_grows_in_a_loop(out)
    assert np.allclose(out, [2.0, 3.0, 4.0, 2.0])


def test_a_size_read_through_views_reads_the_array_behind_them():

    @dace.program
    def size_through_views(sizes: dace.int64[2, 5], out: dace.float64[1]):
        column = sizes[:, 1:5:2]
        row = column[1, :]
        out[0] = np.sum(np.ones(row[1:2], dace.float64))

    sdfg = size_through_views.to_sdfg(simplify=False)
    reads = [v for e in sdfg.all_interstate_edges() for k, v in e.data.assignments.items() if k.startswith("__sym_")]
    assert reads == ["sizes[1, 3]"]

    out = np.zeros(1)
    sizes = np.zeros((2, 5), dtype=np.int64)
    sizes[1, 3] = 4
    sdfg(sizes=sizes, out=out)
    assert out[0] == 4.0


def test_a_returned_array_sized_by_a_promoted_size():

    @dace.program
    def returned_creation(n: dace.int64):
        return np.ones(n, dace.float64)

    @dace.program
    def returned_local(n: dace.int64):
        local = np.ones(n, dace.float64)
        return local + 1.0, 2.0

    @dace.program
    def returned_by_a_callee(n: dace.int64, out: dace.float64[1]):
        out[0] = np.sum(returned_creation(n))

    if dace.Config.get_bool("frontend", "use_nextgen"):  # The argument becomes a symbol
        out = np.zeros(1)
        returned_by_a_callee(np.int64(6), out)
        assert out[0] == 6.0
        assert np.array_equal(returned_creation(np.int64(6)), np.ones(6))
        local, number = returned_local(np.int64(6))
        assert np.array_equal(local, np.full(6, 2.0)) and number == 2.0
        return
    for program in (returned_creation, returned_local, returned_by_a_callee):
        with pytest.raises(DaceSyntaxError, match="Data-dependent shape"):
            program.to_sdfg(simplify=False)


if __name__ == "__main__":
    test_size_descriptor_survives_its_use_as_a_shape()
    test_two_arrays_from_a_reassigned_size_keep_their_own_extents()
    test_a_size_reused_as_an_index_does_not_rebind_the_extent()
    test_shape_stays_correct_through_simplify(False)
    test_shape_stays_correct_through_simplify(True)
    test_a_size_one_array_is_read_through_a_subscript()
    test_a_size_assigned_into_a_region_is_defined_before_the_allocation(size_from_empty_into_a_branch)
    test_a_size_assigned_into_a_region_is_defined_before_the_allocation(calls_size_from_empty)
    test_a_size_promoted_in_one_branch_is_not_reused_in_a_sibling()
    test_every_promotion_is_its_own_symbol()
    test_a_shape_in_a_loop_reads_the_size_the_previous_iteration_wrote()
    test_a_size_read_through_views_reads_the_array_behind_them()
    test_a_returned_array_sized_by_a_promoted_size()
