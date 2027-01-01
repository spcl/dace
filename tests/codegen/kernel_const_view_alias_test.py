# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import numpy as np
import pytest

import dace

N, M, K = (dace.symbol(name) for name in ("N", "M", "K"))


@dace.program
def gather_through_a_view(grid: dace.int32[N, M], idx: dace.int32[K], out: dace.int32[K]):
    flat = grid.reshape((N * M,))
    out[:] = flat[idx]


# Reproducer (never remove): a pointer to a view that the kernel only reads was not const, but its parameter was, which
# does not compile (#2259)
@pytest.mark.gpu
def test_a_kernel_reads_through_a_view():
    sdfg = gather_through_a_view.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations()
    # An unset block size warns, and warnings are errors
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Device:
            node.map.schedule = dace.ScheduleType.GPU_Device(block_size=(128, 1, 1))

    grid = np.arange(20, dtype=np.int32).reshape(4, 5).copy()
    idx = np.array([7, 0, 19], dtype=np.int32)
    out = np.zeros(3, dtype=np.int32)
    sdfg(grid=grid, idx=idx, out=out, N=4, M=5, K=3)
    assert np.array_equal(out, idx)


if __name__ == "__main__":
    test_a_kernel_reads_through_a_view()
