# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The GPU stream pipeline refuses to reuse a user array that squats on its reserved name."""

import pytest

import dace
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import allocate_stream_array
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import GPU_STREAM_ARRAY


def test_reserved_name_collision_rejected():
    sdfg = dace.SDFG("reserved_name_collision")
    sdfg.add_array(GPU_STREAM_ARRAY, [4], dace.float64)
    with pytest.raises(NameError):
        allocate_stream_array(sdfg, 4)


def test_stream_array_allocated_once():
    sdfg = dace.SDFG("stream_array_allocated_once")
    allocate_stream_array(sdfg, 4)
    allocate_stream_array(sdfg, 4)
    assert sdfg.arrays[GPU_STREAM_ARRAY].dtype is dace.dtypes.gpuStream_t


if __name__ == "__main__":
    test_reserved_name_collision_rejected()
    test_stream_array_allocated_once()
