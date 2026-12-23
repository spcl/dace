# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The experimental GPU code generator refuses the schedules it does not implement by name."""

import pytest

import dace


def test_a_persistent_kernel_is_refused_by_name():
    sdfg = dace.SDFG("experimental_persistent_refused")
    sdfg.add_array("A", [16], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("persistent", {"i": "0:16"}, schedule=dace.ScheduleType.GPU_Persistent)
    tasklet = state.add_tasklet("write", {}, {"out"}, "out = 1.0")
    state.add_memlet_path(entry, tasklet, memlet=dace.Memlet())
    state.add_memlet_path(tasklet, exit_, state.add_write("A"), src_conn="out", memlet=dace.Memlet("A[i]"))

    with dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"):
        with pytest.raises(NotImplementedError, match="does not implement ScheduleType.GPU_Persistent maps"):
            sdfg.generate_code()


if __name__ == "__main__":
    test_a_persistent_kernel_is_refused_by_name()
