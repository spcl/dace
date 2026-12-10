# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The new GPU code generator refuses schedules it does not implement instead of handing them to the CPU one."""

import pytest

import dace


def build_persistent_kernel() -> dace.SDFG:
    sdfg = dace.SDFG("new_gpu_persistent_refused")
    sdfg.add_array("A", (16,), dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("persistent", dict(i="0:16"), schedule=dace.ScheduleType.GPU_Persistent)
    tasklet = state.add_tasklet("write", {}, {"out"}, "out = 1.0")
    state.add_memlet_path(entry, tasklet, memlet=dace.Memlet())
    state.add_memlet_path(tasklet, exit_node, state.add_write("A"), src_conn="out", memlet=dace.Memlet("A[i]"))
    sdfg.validate()
    return sdfg


@pytest.mark.new_gpu_codegen_only
def test_a_persistent_kernel_is_refused():
    with pytest.raises(NotImplementedError, match="does not implement GPU_Persistent maps"):
        build_persistent_kernel().generate_code()


if __name__ == "__main__":
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="new"):
        test_a_persistent_kernel_is_refused()
