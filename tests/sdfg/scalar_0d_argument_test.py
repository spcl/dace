# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""0-D array arguments (e.g. CuPy 0-D ndarrays) unpack cleanly for host/value Scalar descriptors."""

import ctypes

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.data.core import Scalar
from dace.data.ctypes_interop import make_ctypes_argument


class FakeZeroDimCudaArray:
    """Minimal 0-D CUDA-array-interface object (mimics ``cupy.asarray(scalar)`` on CPU-only machines)."""

    ndim = 0

    def __init__(self, value: float, ptr: int = 0x1000):
        self.value = value
        self.__cuda_array_interface__ = {"shape": (), "typestr": "<f8", "data": (ptr, False), "version": 3}

    def item(self) -> float:
        return self.value


def test_make_ctypes_argument_accepts_zero_dim_cuda_array_for_scalar():
    """Reproducer (matmul_min_subtract on GPU): staging a scalar through cupy.asarray yields a 0-D CUDA array."""
    desc = Scalar(dtypes.float64)
    res = make_ctypes_argument(FakeZeroDimCudaArray(3.25), desc, name="constant_value")
    assert isinstance(res, ctypes.c_double)
    assert res.value == 3.25


def test_make_ctypes_argument_keeps_gpu_global_scalar_as_pointer():
    desc = Scalar(dtypes.float64, storage=dtypes.StorageType.GPU_Global)
    res = make_ctypes_argument(FakeZeroDimCudaArray(3.25, ptr=0x2000), desc, name="gpu_scalar")
    assert isinstance(res, ctypes.c_void_p)
    assert res.value == 0x2000


def test_make_ctypes_argument_rejects_one_dim_ndarray_for_scalar():
    desc = Scalar(dtypes.float64)
    with pytest.raises(TypeError, match="Passing an array to a scalar"):
        make_ctypes_argument(np.array([2.5], dtype=np.float64), desc, name="constant_value")


def test_compiled_sdfg_accepts_zero_dim_cuda_array_for_scalar():
    @dace.program
    def subtract_const(x: dace.float64[4], constant_value: dace.float64, out: dace.float64[4]):
        out[:] = x - constant_value

    sdfg = subtract_const.to_sdfg()
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    out = np.zeros(4, dtype=np.float64)
    sdfg(x=x, constant_value=FakeZeroDimCudaArray(1.5), out=out)
    assert np.allclose(out, x - 1.5)
