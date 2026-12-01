# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A row map holding work that leaves it beside a column map becomes one kernel per part on GPU, not a host loop of
launches."""

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N, M = dace.symbol("N"), dace.symbol("M")


@dace.program
def row_work_beside_columns(y: dace.float64[N], s: dace.float64[N], a: dace.float64[N, M], c: dace.float64[N, M]):
    for i in range(N):
        s[i] = y[i] + 1.0
        if y[i] > 0.0:
            for j in range(M):
                c[i, j] = a[i, j] * 2.0


def gpu_sdfg() -> dace.SDFG:
    sdfg = row_work_beside_columns.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu", validate=True)
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu", validate=True)
    return sdfg


def test_row_work_beside_a_column_map_becomes_two_kernels():
    """The guard's prep ``y_index = y[i]`` sinks into the column kernel and the row work gets its own: the row map
    was a host loop launching two kernels per row."""
    sdfg = gpu_sdfg()
    assert not any(isinstance(r, LoopRegion) for r in sdfg.all_control_flow_regions(recursive=True))
    kernels = [
        n
        for n, state in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.GPU_Device
    ]
    assert sorted(len(k.map.params) for k in kernels) == [1, 2], [k.map.params for k in kernels]


@pytest.mark.gpu
def test_row_work_beside_a_column_map_computes_the_same_values():
    import cupy as cp

    sdfg = gpu_sdfg()
    n, m = 37, 300
    rng = np.random.default_rng(4)
    y, a = rng.uniform(-1.0, 1.0, n), rng.random((n, m))
    s, c = cp.zeros(n), cp.full((n, m), 5.0)
    sdfg(y=cp.asarray(y), s=s, a=cp.asarray(a), c=c, N=n, M=m)
    np.testing.assert_allclose(cp.asnumpy(s), y + 1.0)
    np.testing.assert_allclose(cp.asnumpy(c), np.where(y[:, None] > 0.0, 2.0 * a, 5.0))


if __name__ == "__main__":
    test_row_work_beside_a_column_map_becomes_two_kernels()
    test_row_work_beside_a_column_map_computes_the_same_values()
