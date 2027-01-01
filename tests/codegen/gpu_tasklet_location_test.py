# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import pytest

import dace
from dace import dtypes


# Reproducer (never remove): a tasklet of block 0 also ran in the first block of every other row of the grid (#2259)
@pytest.mark.gpu
def test_a_tasklet_of_one_block_runs_once_in_a_2d_grid():
    import cupy

    sdfg = dace.SDFG("one_block")
    sdfg.add_array("A", [1], dace.int32, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("blocks", {"y": "0:4", "x": "0:4"}, schedule=dtypes.ScheduleType.GPU_Device)
    entry.map.schedule = dace.ScheduleType.GPU_Device(block_size=(32, 1, 1))
    block, block_exit = state.add_map("threads", {"t": "0:32"}, schedule=dtypes.ScheduleType.GPU_ThreadBlock)
    tasklet = state.add_tasklet("count", {}, {"o"}, "o = 1", location={"gpu_block": 0, "gpu_thread": 0})
    state.add_nedge(entry, block, dace.Memlet())
    state.add_nedge(block, tasklet, dace.Memlet())
    state.add_memlet_path(
        tasklet,
        block_exit,
        exit_node,
        state.add_write("A"),
        src_conn="o",
        memlet=dace.Memlet("A[0]", wcr="lambda x, y: x + y"),
    )

    A = cupy.zeros(1, dtype=cupy.int32)
    sdfg(A=A)
    assert A.get()[0] == 1


if __name__ == "__main__":
    test_a_tasklet_of_one_block_runs_once_in_a_2d_grid()
