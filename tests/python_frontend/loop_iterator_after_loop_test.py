# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import re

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

    # The declaration may stand alone (``int64_t k;``) or open the loop header (``for (int64_t k = ...``)
    declared = re.compile(r"\b(int64_t|int) k\b\s*[;=]")
    assert declared.findall(too_wide.to_sdfg(simplify=False).generate_code()[0].clean_code) == ["int64_t"]
    assert declared.findall(power.to_sdfg(simplify=False).generate_code()[0].clean_code) == ["int"]
    assert declared.findall(default_symbol.to_sdfg(simplify=False).generate_code()[0].clean_code) == ["int"]


# Reproducer (never remove): a map after a loop did not know the iterator of the loop (newast.py) (#2673)
def test_a_map_reads_the_iterator_of_an_ended_loop():

    @dace.program
    def in_nested_maps(A: dace.float64[5, 5]):
        for i in range(4):
            A[i, i] = 1
        for j in dace.map[0:5]:
            for k in dace.map[0:5]:
                A[j, k] = i

    @dace.program
    def reassigned(A: dace.float64[5]):
        for i in range(4):
            A[i] = 1
        A[4] = i
        i = 11
        for j in dace.map[0:3]:
            A[j] = i

    A = np.zeros((5, 5))
    in_nested_maps(A)
    assert np.all(A == 3)
    B = np.zeros(5)
    reassigned(B)
    assert np.array_equal(B, [11, 11, 11, 1, 3])


# Reproducer (never remove): a later loop over the same name changed the size of an array (array_creation_dace.py) (#2673)
def test_a_size_does_not_use_the_iterator_of_an_ended_loop():

    @dace.program
    def direct(A: dace.float64[5]):
        for i in range(5):
            A[i] = 1
        B = np.zeros(i)
        for i in range(2):
            A[i] = 3
        B[:] = 1
        return np.sum(B)

    @dace.program
    def through_a_variable(A: dace.float64[5]):
        for i in range(5):
            A[i] = 1
        n = i
        B = np.zeros(n)
        for i in range(2):
            A[i] = 3
        B[:] = 1
        return np.sum(B)

    with pytest.raises(DaceSyntaxError, match="Assign it to a variable first"):
        direct.to_sdfg()
    assert through_a_variable(np.zeros(5))[0] == 4


# Reproducer (never remove): a loop read the unset iterator of a loop in a branch (newast.py) (#2673)
def test_a_loop_in_a_branch_sets_its_iterator_on_every_path():

    @dace.program
    def later_loop(A: dace.float64[5], c: dace.int64):
        if c > 0:
            for i in range(3):
                A[i] = 1
        for i in range(2, 5):
            A[i] = 2
        return i

    sdfg = later_loop.to_sdfg(simplify=False)
    assert any("i" in edge.data.assignments for edge in sdfg.out_edges(sdfg.start_block))
    assert later_loop(np.zeros(5), 0)[0] == 4
    assert later_loop(np.zeros(5), 1)[0] == 4


# Reproducer (never remove): the iterator was undefined in and after the else clause of its loop (newast.py) (#2673)
def test_the_else_clause_reads_the_last_iterate():

    @dace.program
    def with_else(A: dace.float64[5], n: dace.int64):
        for i in range(4):
            if i == n:
                break
        else:
            A[i] = 9
        return i

    A = np.zeros(5)
    assert with_else(A, 1)[0] == 1
    assert np.all(A == 0)
    assert with_else(A, 7)[0] == 3
    assert np.array_equal(A, [0, 0, 0, 9, 0])


# Reproducer (never remove): the last iterate was cut to the type of a reused variable (newast.py) (#2673)
def test_a_variable_too_narrow_for_the_iterator_is_an_error():

    @dace.program
    def flag():
        i = False
        for i in range(10):
            pass
        return i

    @dace.program
    def narrow():
        i = dace.int8(0)
        for i in range(1000):
            pass
        return i

    for program in (flag, narrow):
        with pytest.raises(DaceSyntaxError, match="Rename the iterator"):
            program.to_sdfg()


# Reproducer (never remove): a variable lost its value if the loop that reuses it did not run (newast.py) (#2673)
def test_an_iterator_in_a_branch_does_not_replace_a_variable():

    @dace.program
    def reused(m: dace.int64, c: dace.int64):
        x = m + 2
        if c > 0:
            for x in range(x):
                pass
        return x

    with pytest.raises(DaceSyntaxError, match="Rename the iterator"):
        reused.to_sdfg()


# Reproducer (never remove): an iterator with the name of a size symbol made the SDFG invalid (newast.py) (#2673)
def test_an_iterator_hides_a_symbol_of_the_same_name():

    @dace.program
    def hidden(A: dace.float64[N], B: dace.float64[5]):
        for N in range(4):
            B[N] = N
        B[4] = N
        A[:] = 1

    A, B = np.zeros(7), np.zeros(5)
    hidden(A, B)
    assert np.all(A == 1)
    assert np.array_equal(B, [0, 1, 2, 3, 3])


# Reproducer (never remove): the argument of a map function counted as a read, so loops kept their iterators and stayed
# sequential (polybench deriche)
def test_an_argument_with_the_name_of_the_iterator_is_no_read_after_the_loop():

    @dace.program
    def rows(A: dace.float64[N], B: dace.float64[N]):
        for i in range(N):
            A[i] = i

        @dace.map
        def double(i: _[0:N]):
            a << A[i]
            b >> B[i]
            b = 2 * a

    sdfg = rows.to_sdfg(simplify=False)
    assert not [state.label for state in sdfg.states() if state.label.startswith("keep_")]
    A, B = np.zeros(5), np.zeros(5)
    sdfg(A=A, B=B, N=5)
    assert np.array_equal(B, 2 * np.arange(5))


if __name__ == "__main__":
    test_iterator_after_loop_holds_last_value()
    test_iterator_of_every_loop_that_bound_the_name_is_read()
    test_variable_reused_as_iterator_reads_symbolically()
    test_variable_reused_as_iterator_keeps_what_the_body_bound()
    test_variable_reused_as_iterator_leaves_its_bound_alone()
    test_view_reused_as_iterator_is_not_written_through()
    test_iterator_type_comes_from_the_range_as_a_whole()
    test_a_map_reads_the_iterator_of_an_ended_loop()
    test_a_size_does_not_use_the_iterator_of_an_ended_loop()
    test_a_loop_in_a_branch_sets_its_iterator_on_every_path()
    test_the_else_clause_reads_the_last_iterate()
    test_a_variable_too_narrow_for_the_iterator_is_an_error()
    test_an_iterator_hides_a_symbol_of_the_same_name()
    test_an_iterator_in_a_branch_does_not_replace_a_variable()
    test_an_argument_with_the_name_of_the_iterator_is_no_read_after_the_loop()
