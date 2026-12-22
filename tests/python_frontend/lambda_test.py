# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests lambda functions."""

import operator

import numpy as np
import pytest

import dace
from dace.frontend.python.common import DaceSyntaxError
from dace.frontend.python.replacements.ufunc import _binary_ufunc_reduction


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


@pytest.mark.skipif(not dace.Config.get_bool("frontend", "use_nextgen"), reason="Not supported by the classic frontend")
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


@pytest.mark.skipif(not dace.Config.get_bool("frontend", "use_nextgen"), reason="Not supported by the classic frontend")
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


@pytest.mark.skipif(not dace.Config.get_bool("frontend", "use_nextgen"), reason="Not supported by the classic frontend")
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


def test_reduce_operator_mul():
    @dace.program
    def product(values: dace.int64[5]):
        return dace.reduce(operator.mul, values, identity=1)

    values = np.array([-2, 3, 1, 4, 5], dtype=np.int64)
    np.testing.assert_array_equal(product(values), np.prod(values))


def test_named_reduction_function():
    modulus = 7

    def add_modulo(left, right):
        total = left + right
        return total % modulus

    @dace.program
    def reduce_array(values: dace.int64[5]):
        return dace.reduce(add_modulo, values, identity=0)

    values = np.array([2, 3, 1, 4, 5], dtype=np.int64)
    for modulus in (7, 5):
        np.testing.assert_array_equal(reduce_array(values), values.sum() % modulus)


def test_local_reduction_function():
    @dace.program
    def reduce_array(values: dace.int64[5]):
        def smaller(left, right):
            return left if left < right else right

        return dace.reduce(smaller, values, identity=100)

    values = np.array([3, 1, -2, 4, 5], dtype=np.int64)
    np.testing.assert_array_equal(reduce_array(values), values.min())


def test_reduce_operator_cache():
    @dace.program
    def reduce_array(values: dace.int64[5], op: dace.compiletime):
        return dace.reduce(op, values, identity=0)

    values = np.array([1, 1, 2, 2, 4], dtype=np.int64)
    for op, expected in [(operator.or_, 7), (np.bitwise_xor, 4), (operator.or_, 7)]:
        np.testing.assert_array_equal(reduce_array(values, op), expected)


def test_reduce_native_callable_without_scalar_expression():
    @dace.program
    def reduce_array(values: dace.int64[5]):
        return dace.reduce(operator.is_, values, identity=0)

    with pytest.raises(DaceSyntaxError, match="must implement a binary scalar operation"):
        reduce_array.to_sdfg()


@pytest.mark.parametrize(
    "operation",
    [lambda a, b: b - a, lambda a, b: (a + b, a * b)[1], lambda a, b: (a + b) or 1],
    ids=["reversed-operands", "two-operations", "branches-on-result"],
)
def test_binary_ufunc_lookup_requires_direct_dispatch(operation):
    assert _binary_ufunc_reduction(operation) is None


def test_reduction_rejects_loop_in_function():
    def add_repeatedly(left, right):
        for _ in range(right):
            left += 1
        return left

    @dace.program
    def reduce_array(values: dace.int64[5]):
        return dace.reduce(add_repeatedly, values, identity=0)

    with pytest.raises(DaceSyntaxError, match="Expected local assignments followed by a return"):
        reduce_array.to_sdfg()


@pytest.mark.parametrize("as_sdfg", [False, True], ids=["program", "sdfg"])
def test_reduction_rejects_nested_sdfg(as_sdfg):
    @dace.program
    def add(left: dace.int64, right: dace.int64):
        return left + right

    nested = add.to_sdfg() if as_sdfg else add

    @dace.program
    def reduce_array(values: dace.int64[5]):
        def combine(left, right):
            return nested(left, right)

        return dace.reduce(combine, values, identity=0)

    with pytest.raises(DaceSyntaxError, match="cannot call a nested SDFG"):
        reduce_array.to_sdfg()


if __name__ == "__main__":
    test_inline_lambda_tasklet()
    test_inline_lambda_scalar()
    test_inline_lambda_array()
    test_lambda_global()
    test_lambda_call_jit()
    test_lambda_nested_call()
