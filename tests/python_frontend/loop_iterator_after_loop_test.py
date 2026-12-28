# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import numpy as np
import pytest

import dace
from dace.frontend.python.common import DaceSyntaxError

N = dace.symbol("N")


def test_iterator_after_loop_holds_last_value():

    @dace.program
    def last():
        for i in range(2, 10, 3):
            pass
        return i

    @dace.program
    def broken():
        for i in range(10):
            if i == 4:
                break
        return i

    @dace.program
    def maybe_empty():
        for i in range(N):
            pass
        return i

    assert last()[0] == 8
    assert broken()[0] == 4
    assert maybe_empty(N=5)[0] == 4


def test_iterator_of_every_loop_that_bound_the_name_is_read():

    @dace.program
    def branches(A: dace.float64[5], c: dace.int64):
        if c > 0:
            for i in range(3):
                A[i] = 1
        else:
            for i in range(4):
                A[i] = 2
        return i

    @dace.program
    def in_sequence(A: dace.float64[5], n: dace.int64):
        for i in range(3):
            A[i] = 1
        for i in range(n):
            A[i] = 2
        return i

    @dace.program
    def last_never_runs(A: dace.float64[5]):
        for i in range(3):
            A[i] = 1
        for i in range(0):
            A[i] = 2
        return i

    assert branches(np.zeros(5), 1)[0] == 2
    assert branches(np.zeros(5), 0)[0] == 3
    assert in_sequence(np.zeros(5), 0)[0] == 2
    assert last_never_runs(np.zeros(5))[0] == 2


def test_variable_reused_as_iterator_reads_symbolically():

    @dace.program
    def indexed(A: dace.float64[5]):
        x = 0
        for x in range(1, 3):
            A[x - 1] = x

    A = np.zeros(5)
    indexed(A)
    assert np.array_equal(A, [1, 2, 0, 0, 0])


def test_variable_reused_as_iterator_keeps_what_the_body_bound():

    @dace.program
    def rebound(n: dace.int64):
        x = 5
        for x in range(n):
            x = 7
        return x

    assert rebound(2)[0] == 7
    assert rebound(0)[0] == 5


def test_variable_reused_as_iterator_leaves_its_bound_alone():

    @dace.program
    def own_bound(m: dace.int64, A: dace.float64[5]):
        x = m + 2
        for x in range(x):
            A[x] = 1
        return x

    A = np.zeros(5)
    assert own_bound(1, A)[0] == 2
    assert np.array_equal(A, [1, 1, 1, 0, 0])
    assert own_bound(-5, np.zeros(5))[0] == -3


def test_view_reused_as_iterator_is_not_written_through():

    @dace.program
    def viewed(A: dace.float64[5]):
        v = A[1:3]
        for v in range(3):
            pass
        return A

    assert np.array_equal(viewed(np.arange(5.0)), np.arange(5.0))


def test_iterator_type_comes_from_the_range_as_a_whole():
    """An iterator's type comes from all its bounds: a literal outside the default widens it to int64."""

    @dace.program
    def too_wide(A: dace.float64[1]):
        for k in range(-8589934592, 0):
            A[0] = 1

    @dace.program
    def power(A: dace.float64[8]):
        for k in range(2**3):
            A[k] = 1

    @dace.program
    def default_symbol(A: dace.float64[8]):
        for k in range(N):
            A[k] = 1

    assert "int64_t k;" in too_wide.to_sdfg(simplify=False).generate_code()[0].clean_code
    assert "int k;" in power.to_sdfg(simplify=False).generate_code()[0].clean_code
    assert "int k;" in default_symbol.to_sdfg(simplify=False).generate_code()[0].clean_code


# Reproducer: reads of an iterator outside its loop raised or silently gave another value (newast.py)
def test_iterator_outside_its_loop_behaves_like_python():

    def read_by_control_flow(A: dace.float64[8], B: dace.float64[8]):
        for i in range(3):
            A[i] = 1
        if i > 1:
            B[0] = 3
        while i < 6:
            B[i] = i
            i += 1

    def updated_by_a_later_loop(A: dace.float64[8], B: dace.float64[8]):
        for i in range(5):
            A[i] = 1
        for k in range(3):
            B[k] = i
            for i in range(2):
                A[i] += 1

    def assigned_in_branches(A: dace.float64[8], B: dace.float64[8]):
        for i in range(4):
            if i == 2:
                i = 6
            B[i] += 1
        if A[7] > 0:
            i = 7
        A[0] = i

    def nested_loops_share_the_name(A: dace.float64[8], B: dace.float64[8]):
        i = 4
        for i in range(i):
            for i in range(i):
                A[i] += 1
            B[i] += 1

    def map_parameter_shares_the_name(A: dace.float64[8], B: dace.float64[8]):
        for i in dace.map[0:4]:
            B[i] = i
            for i in range(2):
                A[i + 4] = 1

    def argument_and_copy_share_the_name(A: dace.float64[8], B: dace.float64[8], c: dace.int64 = 6):
        for c in range(0):
            A[c] = 1
        k = 5
        i = k
        for i in range(3):
            A[i] = 1
        B[0] = c
        B[1] = k
        B[2] = i

    def reused_for_an_array(A: dace.float64[8], B: dace.float64[8]):
        for i in range(3):
            A[i] = 1
        i = A + 1
        B[:] = i

    for function in (
        read_by_control_flow,
        updated_by_a_later_loop,
        assigned_in_branches,
        nested_loops_share_the_name,
        map_parameter_shares_the_name,
        argument_and_copy_share_the_name,
        reused_for_an_array,
    ):
        expected, actual = [np.zeros(8), np.zeros(8)], [np.zeros(8), np.zeros(8)]
        function(*expected)
        dace.program(function)(*actual)
        np.testing.assert_array_equal(actual, expected, err_msg=function.__name__)


# Reproducer: a tasklet after the loop read the value past the end of the loop (newast.py)
def test_tasklet_after_the_loop_reads_no_stale_iterator():

    @dace.program
    def reads(B: dace.float64[8]):
        for i in range(3):
            pass
        with dace.tasklet:
            out = i
            out >> B[0]

    @dace.program
    def writes_at(B: dace.float64[8]):
        for i in range(3):
            pass
        with dace.tasklet:
            out = 5
            out >> B[i]

    with pytest.raises(DaceSyntaxError, match='"i" cannot be accessed'):
        reads.to_sdfg()
    B = np.zeros(8)
    writes_at(B)
    np.testing.assert_array_equal(B, [0, 0, 5, 0, 0, 0, 0, 0])


if __name__ == "__main__":
    test_iterator_after_loop_holds_last_value()
    test_iterator_of_every_loop_that_bound_the_name_is_read()
    test_variable_reused_as_iterator_reads_symbolically()
    test_variable_reused_as_iterator_keeps_what_the_body_bound()
    test_variable_reused_as_iterator_leaves_its_bound_alone()
    test_view_reused_as_iterator_is_not_written_through()
    test_iterator_type_comes_from_the_range_as_a_whole()
    test_iterator_outside_its_loop_behaves_like_python()
    test_tasklet_after_the_loop_reads_no_stale_iterator()
