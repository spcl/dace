# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import numpy as np

import dace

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


if __name__ == "__main__":
    test_iterator_after_loop_holds_last_value()
    test_iterator_of_every_loop_that_bound_the_name_is_read()
    test_iterator_type_comes_from_the_range_as_a_whole()
