# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests lambda functions."""

import numpy as np

import dace


def test_inline_lambda_tasklet():

    @dace.program
    def lamb(A: dace.float64[20], B: dace.float64[20], C: dace.float64[20]):
        for i in dace.map[0:20]:
            with dace.tasklet:
                a >> A[i]
                b << B[i]
                c << C[i]
                f = lambda a, b: a + b
                a = f(b, c)

    A = np.random.rand(20)
    B = np.random.rand(20)
    C = np.random.rand(20)
    lamb(A, B, C)
    assert np.allclose(A, B + C)


if __name__ == "__main__":
    test_inline_lambda_tasklet()
