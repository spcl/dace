# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Compares the types and shapes that the Python frontend finds for the results of library functions with NumPy, and tests
the results of functions that only exist in DaCe.
"""

from collections.abc import Callable

import numpy as np
import pytest

import dace
from dace.frontend.python import nextgen
from dace.libraries.blas.environments.openblas import OpenBLAS
from dace.sdfg.analysis.schedule_tree import treenodes as tn

MATRIX = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
SQUARE = np.eye(4) * 3 + 1
VECTOR = np.arange(1, 5, dtype=np.float64)
INTEGERS = np.array([3, 1, 2, 5], dtype=np.int32)
COMPLEX = np.arange(6, dtype=np.complex64).reshape(2, 3) + 1j
MASK = np.array([[True], [False]])


@pytest.fixture(autouse=True)
def lapack(monkeypatch):
    """Functions that need LAPACK are callbacks if it is not installed. These tests do not compile them."""
    monkeypatch.setattr(OpenBLAS, "is_installed", staticmethod(lambda: True))


def _parse(function: Callable, *arguments: np.ndarray) -> tn.ScheduleTreeRoot:
    tree = nextgen.parse_program(dace.program(function), *arguments)
    assert not [node for node in tree.preorder_traversal() if isinstance(node, tn.PythonCallbackNode)]
    return tree


def _result(function: Callable, *arguments: np.ndarray) -> dace.data.Data:
    return _parse(function, *arguments).containers["__return"]


# Functions with one array argument


def add_scalar(a):
    return a + 1


def add_method(a):
    return np.add(a, a)


def exponential(a):
    return np.exp(a)


def clip(a):
    return np.clip(a, 1.0, 3.0)


def clip_above(a):
    return np.clip(a, None, 3.0)


def negative(a):
    return -a


def less(a):
    return a < 3


def reduce_ufunc(a):
    return np.add.reduce(a)


def accumulate_ufunc(a):
    return np.add.accumulate(a)


def outer_ufunc(a):
    return np.add.outer(a, a)


def total(a):
    return np.sum(a)


def total_of_axis(a):
    return np.sum(a, axis=0)


def maximum_method(a):
    return a.max(axis=0)


def mean(a):
    return np.mean(a)


def index_of_maximum(a):
    return np.argmax(a)


def index_of_maximum_of_axis(a):
    return np.argmax(a, axis=0)


def convert(a):
    return a.astype(np.int16)


def convert_function(a):
    return np.float64(a)


def transpose(a):
    return np.transpose(a)


def transpose_attribute(a):
    return a.T


def rotate(a):
    return np.rot90(a)


def flip(a):
    return np.flip(a, 0)


def roll(a):
    return np.roll(a, 1, axis=0)


def reshape(a):
    return np.reshape(a, (3, -1))


def flatten(a):
    return a.flatten()


def broadcast(a):
    return np.broadcast_to(a, (5, 2, 3))


def fourier_transform(a):
    return np.fft.fft(a)


def inverse_fourier_transform(a):
    return np.fft.ifft(a)


def real_fourier_transform(a):
    return np.fft.rfft(a)


def conjugate(a):
    return np.conj(a)


def real_part(a):
    return np.real(a)


def imaginary_attribute(a):
    return a.imag


def zeros_like(a):
    return np.zeros_like(a)


def full_like(a):
    return np.full_like(a, 2)


def ones(a):
    return np.ones(a.shape, a.dtype)


def identity(a):
    return np.identity(len(a))


def number_range(a):
    return np.arange(1, 7, 2, dtype=np.float32)


def equally_spaced(a):
    return np.linspace(0, 1, 5)


def matrix_product(a):
    return a @ a


def dot_product(a):
    return np.dot(a, a)


def tensor_product(a):
    return np.tensordot(a, a, axes=1)


def einstein_sum(a):
    return np.einsum("ik,kj->ij", a, a)


def inverse(a):
    return np.linalg.inv(a)


def cholesky(a):
    return np.linalg.cholesky(a)


@pytest.mark.parametrize(
    "function, argument",
    [
        *((function, MATRIX) for function in (add_scalar, add_method, exponential, clip, clip_above, negative, less)),
        *((function, MATRIX) for function in (reduce_ufunc, accumulate_ufunc, outer_ufunc, total, total_of_axis)),
        *((function, MATRIX) for function in (maximum_method, mean, convert)),
        *((function, MATRIX) for function in (convert_function, transpose, transpose_attribute, rotate, flip, roll)),
        *((function, MATRIX) for function in (reshape, flatten, broadcast, zeros_like, full_like, ones, identity)),
        *((function, MATRIX) for function in (number_range, equally_spaced, fourier_transform)),
        *((function, MATRIX) for function in (real_fourier_transform,)),
        *((function, COMPLEX) for function in (conjugate, real_part, imaginary_attribute, inverse_fourier_transform)),
        *((function, COMPLEX) for function in (add_scalar, transpose, total)),
        *((function, SQUARE) for function in (matrix_product, dot_product, tensor_product, einstein_sum)),
        *((function, SQUARE) for function in (inverse, cholesky)),
        *((function, VECTOR) for function in (dot_product, outer_ufunc, clip, flip)),
        *((function, INTEGERS) for function in (add_scalar, mean, exponential, roll, less)),
        *((function, INTEGERS) for function in (total, accumulate_ufunc)),
        (index_of_maximum, VECTOR),
        (index_of_maximum_of_axis, MATRIX),
    ],
)
def test_same_type_and_shape_as_numpy(function, argument):
    expected = np.asarray(function(argument.copy()))
    descriptor = _result(function, argument)
    assert descriptor.dtype.as_numpy_dtype() == expected.dtype
    assert tuple(descriptor.shape) == (expected.shape or (1,))


def test_two_arguments():

    def where(condition, a):
        return np.where(condition, a, 1.0)

    def select(condition, a):
        return np.select([condition], [a], default=1.0)

    def solve(a, b):
        return np.linalg.solve(a, b)

    for function, arguments in ((where, (MASK, MATRIX)), (select, (MASK, MATRIX)), (solve, (SQUARE, VECTOR))):
        expected = function(*arguments)
        descriptor = _result(function, *arguments)
        assert descriptor.dtype.as_numpy_dtype() == expected.dtype
        assert tuple(descriptor.shape) == expected.shape


def test_several_results():

    def divide(a):
        quotient, remainder = np.divmod(a, 3)
        return quotient, remainder

    containers = _parse(divide, MATRIX).containers
    for name, expected in zip(("__return_0", "__return_1"), divide(MATRIX)):
        assert containers[name].dtype.as_numpy_dtype() == expected.dtype
        assert tuple(containers[name].shape) == expected.shape


def test_symbolic_shapes():
    N, M = dace.symbol("N"), dace.symbol("M")

    def contract(a: dace.float64[N, M], b: dace.float64[M, 3]):
        return np.einsum("ij,jk->ki", a, b)

    def repeat(a: dace.float64[N]):
        return np.einsum("i,j->ij", a, a)

    assert tuple(_result(contract).shape) == (3, N)
    assert tuple(_result(repeat).shape) == (N, N)


def test_dace_functions():

    def program(a: dace.float32[2, 3]):
        doubled = dace.elementwise(lambda x: x * 2, a)
        reduced = dace.reduce(lambda x, y: x + y, a, axis=1)
        stream = dace.define_stream(dace.float32, 4)
        streams = dace.define_streamarray([2, 3], dace.float64, 8)
        stream.push(a[0, 0])
        a[:] = doubled
        a[:, 0] = reduced

    containers = _parse(program).containers
    assert containers["doubled"].dtype == dace.float32 and tuple(containers["doubled"].shape) == (2, 3)
    assert containers["reduced"].dtype == dace.float32 and tuple(containers["reduced"].shape) == (2,)
    assert isinstance(containers["stream"], dace.data.Stream)
    assert containers["stream"].buffer_size == 4
    assert isinstance(containers["streams"], dace.data.Stream)
    assert tuple(containers["streams"].shape) == (2, 3)
    assert containers["streams"].dtype == dace.float64


def test_process_grids():

    def program(a: dace.float64[4]):
        grid = dace.comm.Cart_create([2, 2])
        row = dace.comm.Cart_sub(grid, [True, False])
        request = dace.comm.Isend(a, 0, 0)
        row.Bcast(a)
        return request

    containers = _parse(program).containers
    assert isinstance(containers["grid"], dace.data.ProcessGrid)
    assert isinstance(containers["row"], dace.data.ProcessGrid)
    assert isinstance(containers["__return"].dtype, dace.dtypes.opaque)


if __name__ == "__main__":
    pytest.main([__file__])
