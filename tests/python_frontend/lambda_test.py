# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests lambda functions."""

import numpy as np
import pytest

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


@pytest.mark.skip("Syntax is not yet supported")
def test_inline_lambda_scalar():

    @dace.program
    def lamb(A: dace.float64[20], B: dace.float64[20], C: dace.float64[20]):
        f = lambda a, b: a + b
        for i in dace.map[0:20]:
            A[i] = f(B[i], C[i])

    A = np.random.rand(20)
    B = np.random.rand(20)
    C = np.random.rand(20)
    lamb(A, B, C)
    assert np.allclose(A, B + C)


@pytest.mark.skip("Syntax is not yet supported")
def test_inline_lambda_array():

    @dace.program
    def lamb(A: dace.float64[20], B: dace.float64[20], C: dace.float64[20]):
        f = lambda a, b: a + b
        A[:] = f(B, C)

    A = np.random.rand(20)
    B = np.random.rand(20)
    C = np.random.rand(20)
    lamb(A, B, C)
    assert np.allclose(A, B + C)


@pytest.mark.skip("Syntax is not yet supported")
def test_lambda_global():
    f = lambda a, b: a + b

    @dace.program
    def lamb(A: dace.float64[20], B: dace.float64[20], C: dace.float64[20]):
        A[:] = f(B, C)

    A = np.random.rand(20)
    B = np.random.rand(20)
    C = np.random.rand(20)
    lamb(A, B, C)
    assert np.allclose(A, B + C)


@pytest.mark.skip("Syntax is not yet supported")
def test_lambda_call_jit():

    @dace.program
    def lamb(A, B, C, f):
        A[:] = f(B, C)

    A = np.random.rand(20)
    B = np.random.rand(20)
    C = np.random.rand(20)
    f = lambda a, b: a + b
    lamb(A, B, C, f)
    assert np.allclose(A, B + C)


@pytest.mark.skip("Syntax is not yet supported")
def test_lambda_nested_call():

    @dace.program
    def lamb2(A, B, C, f):
        A[:] = f(B, C)

    @dace.program
    def lamb1(A: dace.float64[20], B: dace.float64[20], C: dace.float64[20]):
        f = lambda a, b: a + b
        lamb2(A, B, C, f)

    A = np.random.rand(20)
    B = np.random.rand(20)
    C = np.random.rand(20)
    lamb1(A, B, C)
    assert np.allclose(A, B + C)


def test_statically_assigned_reduce_lambda():
    @dace.program
    def reduce_array(values: dace.float64[7]):
        add = lambda x, y: x + y
        return dace.reduce(add, values, identity=0)

    values = np.arange(1, 8, dtype=np.float64)
    np.testing.assert_allclose(reduce_array(values), values.sum())


if __name__ == "__main__":
    test_inline_lambda_tasklet()
    # test_inline_lambda_scalar()
    # test_inline_lambda_array()
    # test_lambda_global()
    # test_lambda_call_jit()
    # test_lambda_nested_call()
