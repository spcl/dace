# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The new GPU code generator refuses the options and schedules that it does not implement."""

import pytest

import dace
from dace import dtypes

UNSUPPORTED = (
    ("chiplet_number", 6),
    ("syncdebug", True),
    ("gpu_stream_scheduler", "per_component"),
    ("synchronize_on_exit", False),
)


@pytest.mark.parametrize("option, value", UNSUPPORTED)
def test_an_option_is_refused(option, value):
    sdfg = dace.SDFG(f"refuse_{option}")
    sdfg.add_array("A", [64], dace.int32, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_state().add_mapped_tasklet(
        "fill",
        {"i": "0:64"},
        {},
        "o = i",
        {"o": dace.Memlet("A[i]")},
        schedule=dtypes.ScheduleType.GPU_Device,
        external_edges=True,
    )
    with dace.config.temporary_config():
        dace.Config.set("compiler", "cuda", "implementation", value="new")
        dace.Config.set("compiler", "cuda", option, value=value)
        with pytest.raises(NotImplementedError, match=option):
            sdfg.generate_code()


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
    for unsupported in UNSUPPORTED:
        test_an_option_is_refused(*unsupported)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="new"):
        test_a_persistent_kernel_is_refused()
