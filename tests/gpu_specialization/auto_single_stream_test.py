# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""All GPU work runs on one stream, with few waits."""

import numpy as np
import pytest

import dace
from dace.transformation.auto.auto_optimize import auto_optimize
from tests.utils import stream_waits, wire_gpu_stream

N = dace.symbol("N")


@dace.program
def per_iter_host_then_parallel_then_host(A: dace.float64[N], B: dace.float64[N]):
    for k in range(4):
        scratch = np.empty((N,), dtype=np.float64)
        for i in range(N):
            scratch[i] = A[i] + np.float64(k)
        gscratch = np.empty((N,), dtype=np.float64)
        for i in dace.map[0:N]:
            gscratch[i] = scratch[i] * np.float64(k + 1)
        for i in range(N):
            B[i] = B[i] + gscratch[i]


@pytest.mark.gpu
@pytest.mark.new_gpu_codegen_only
def test_a_loop_of_host_and_gpu_work_waits_once_per_iteration():
    sdfg = auto_optimize(per_iter_host_then_parallel_then_host.to_sdfg(), dace.DeviceType.GPU)
    wire_gpu_stream(sdfg)
    assert len(stream_waits(sdfg)) == 1
    A, B = np.array(np.linspace(0.0, 2.0, 16)), np.zeros(16)  # DaCe takes no view
    sdfg(A=A, B=B, N=16)
    np.testing.assert_allclose(B, sum((A + k) * (k + 1) for k in range(4)), rtol=1e-10, atol=1e-12)


if __name__ == "__main__":
    test_a_loop_of_host_and_gpu_work_waits_once_per_iteration()
