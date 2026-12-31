# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Scalar arguments whose ctypes type cannot be built from their value."""

import numpy as np
import pytest

import dace

CASES = [
    (dace.float16, 1.5),
    (dace.bfloat16, 1.5),
    (dace.float8_e4m3fn, 1.5),
    (dace.float8_e5m2, 1.5),
    (dace.complex64, 1 + 2j),
    (dace.complex128, 1 + 2j),
]


def copy_scalar(dtype: dace.typeclass) -> dace.SDFG:
    sdfg = dace.SDFG(f"copy_scalar_{dtype.to_string()}")
    sdfg.add_scalar("S", dtype)
    sdfg.add_array("B", [1], dtype)
    state = sdfg.add_state()
    state.add_nedge(state.add_read("S"), state.add_write("B"), dace.Memlet("S[0]", other_subset="0"))
    return sdfg


# Reproducer (never remove): a float16 or complex64 argument raised TypeError, and a complex128 one arrived as -0
@pytest.mark.parametrize("dtype, value", CASES)
def test_a_scalar_argument_arrives_with_its_value(dtype: dace.typeclass, value: complex) -> None:
    out = np.zeros(1, dtype.type)

    copy_scalar(dtype)(B=out, S=dtype.type(value))

    assert out[0] == dtype.type(value)


# Reproducer (never remove): a GPU program raised TypeError for a float16 or complex64 argument
@pytest.mark.gpu
@pytest.mark.parametrize("dtype, value", [(dace.float16, 1.5), (dace.complex64, 1 + 2j), (dace.complex128, 1 + 2j)])
def test_a_gpu_program_takes_a_scalar_argument_by_value(dtype: dace.typeclass, value: complex) -> None:
    import cupy  # Optional dependency of the GPU tests

    sdfg = dace.SDFG(f"gpu_scalar_{dtype.to_string()}")
    sdfg.add_scalar("S", dtype)
    sdfg.add_array("B", [8], dtype, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "fill",
        {"i": "0:8"},
        {"s": dace.Memlet("S[0]")},
        "b = s",
        {"b": dace.Memlet("B[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    out = cupy.zeros(8, dtype.type)

    sdfg(B=out, S=dtype.type(value))

    assert bool(cupy.all(out == dtype.type(value)))


if __name__ == "__main__":
    for dtype, value in CASES:
        test_a_scalar_argument_arrives_with_its_value(dtype, value)
    for dtype, value in [(dace.float16, 1.5), (dace.complex64, 1 + 2j), (dace.complex128, 1 + 2j)]:
        test_a_gpu_program_takes_a_scalar_argument_by_value(dtype, value)
