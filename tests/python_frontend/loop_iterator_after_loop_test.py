# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A ``for`` loop iterator keeps its last value after the loop, as in Python."""

import numpy as np

import dace


def test_iterator_after_loop_holds_its_last_value():

    def plain(A: dace.float64[8]):
        for i in range(7, 1, -2):
            A[i] = 1
        A[0] = i

    def broken(A: dace.float64[8]):
        for i in range(6):
            if i == 3:
                break
        A[0] = i

    def second_loop_never_runs(A: dace.float64[8]):
        for i in range(3):
            A[i] = 1
        for i in range(0):
            A[i] = 2
        A[0] = i

    for function in (plain, broken, second_loop_never_runs):
        expected, actual = np.zeros(8), np.zeros(8)
        function(expected)
        dace.program(function)(actual)
        assert np.array_equal(actual, expected), function.__name__


if __name__ == "__main__":
    test_iterator_after_loop_holds_its_last_value()
