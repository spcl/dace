# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import dace
from dace import dtypes


# Reproducer (never remove): a tasklet of block 0 also ran in the first block of every other row of the grid (#2259)
def test_a_tasklet_of_one_block_counts_the_blocks_of_the_whole_grid():
    sdfg = dace.SDFG("one_block")
    sdfg.add_array("A", [1], dace.int32, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("blocks", {"y": "0:4", "x": "0:4"}, schedule=dtypes.ScheduleType.GPU_Device)
    block, block_exit = state.add_map("threads", {"t": "0:32"}, schedule=dtypes.ScheduleType.GPU_ThreadBlock)
    tasklet = state.add_tasklet("write", {}, {"o"}, "o = 1", location={"gpu_block": 0, "gpu_thread": 0})
    state.add_nedge(entry, block, dace.Memlet())
    state.add_nedge(block, tasklet, dace.Memlet())
    state.add_memlet_path(
        tasklet, block_exit, exit_node, state.add_write("A"), src_conn="o", memlet=dace.Memlet("A[0]")
    )
    code = "\n".join(part.clean_code for part in sdfg.generate_code())
    assert "if ((blockIdx.x + gridDim.x * blockIdx.y) == 0)" in code


if __name__ == "__main__":
    test_a_tasklet_of_one_block_counts_the_blocks_of_the_whole_grid()
