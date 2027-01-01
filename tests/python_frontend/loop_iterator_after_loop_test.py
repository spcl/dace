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
        for j, k in dace.map[0:1, 0:1]:
            A[7 + j + k] = 3
        A[0] = i

    for function, last, tail in ((plain, 3, 1), (broken, 3, 0), (second_loop_never_runs, 2, 3)):
        A = np.zeros(8)
        dace.program(function)(A)
        assert (A[0], A[7]) == (last, tail), function.__name__


if __name__ == "__main__":
    test_iterator_after_loop_holds_its_last_value()
