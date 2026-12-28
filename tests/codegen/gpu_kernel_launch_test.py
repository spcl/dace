# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""What the launch of a GPU kernel needs to know before the kernel runs: the range, the thread block, the grid barrier."""

import re

import numpy as np
import pytest

import dace
from dace import dtypes

GLOBAL = dtypes.StorageType.GPU_Global
IMPLEMENTATIONS = ("old", "new")


def generated(sdfg: dace.SDFG, implementation: str) -> tuple[str, str]:
    """The host and the device code of ``sdfg``."""
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = sdfg.generate_code()
    return tuple("\n".join(obj.clean_code for obj in code if obj.title == title) for title in ("Frame", "CUDA"))


def count_up_to_element(name: str, bounds_storage: dtypes.StorageType, connector: str) -> dace.SDFG:
    """A kernel that adds 1 to ``A[j]`` for ``j`` below ``bounds[2]``, which it takes through ``connector``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [64], dace.int32, storage=GLOBAL)
    sdfg.add_array("bounds", [4], dace.int32, storage=bounds_storage)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("count", {"j": f"0:{connector}"}, schedule=dtypes.ScheduleType.GPU_Device)
    entry.add_in_connector(connector)
    state.add_edge(state.add_read("bounds"), None, entry, connector, dace.Memlet("bounds[2]"))
    tasklet = state.add_tasklet("add", {"i"}, {"o"}, "o = i + 1")
    state.add_memlet_path(state.add_read("A"), entry, tasklet, dst_conn="i", memlet=dace.Memlet("A[j]"))
    state.add_memlet_path(tasklet, exit_node, state.add_write("A"), src_conn="o", memlet=dace.Memlet("A[j]"))
    return sdfg


# Reproducer (never remove): a range connector named unlike its data was undeclared in the launcher and the kernel (#2259 review, F5)
def test_a_range_connector_is_defined_where_the_range_is_evaluated():
    sdfg = count_up_to_element("range_connector", dtypes.StorageType.CPU_Heap, "limit")
    _, device = generated(sdfg, "new")
    kernel = device[device.index("__global__") : device.index("DACE_EXPORTED void __dace_runkernel_count")]
    launcher = device[device.rindex("void __dace_runkernel_count") :]
    for function in (kernel, launcher):
        assert re.search(r"\bint limit = ", function), function
        assert "bounds[" not in function, "a kernel or its launcher reads the array instead of the value"


# Reproducer (never remove): the launch read a range element in device memory on the host (#2259 review, F6)
@pytest.mark.parametrize("connector", ("limit", "bounds"))
def test_a_range_element_in_device_memory_is_copied_to_the_host(connector):
    sdfg = count_up_to_element(f"device_range_{connector}", GLOBAL, connector)
    host, device = generated(sdfg, "new")
    copy, launch = host.index("DeviceToHost"), re.search(r"__dace_runkernel_count\w*\(__state", host).start()
    assert copy < host.index("StreamSynchronize", copy) < launch, host
    assert not re.search(r"\bbounds\b", device)


@pytest.mark.gpu
@pytest.mark.parametrize("storage", (GLOBAL, dtypes.StorageType.CPU_Heap))
def test_a_kernel_with_a_range_element_runs(storage):
    import cupy as cp  # Only GPU tests use CuPy

    sdfg = count_up_to_element(f"range_element_{storage.name}", storage, "limit")
    module = cp if storage == GLOBAL else np
    A = cp.zeros(64, dtype=cp.int32)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="new"):
        sdfg(A=A, bounds=module.array([1, 2, 40, 4], dtype=module.int32))
    assert np.array_equal(cp.asnumpy(A), np.arange(64) < 40)


if __name__ == "__main__":
    test_a_range_connector_is_defined_where_the_range_is_evaluated()
    for name in ("limit", "bounds"):
        test_a_range_element_in_device_memory_is_copied_to_the_host(name)
    for memory in (GLOBAL, dtypes.StorageType.CPU_Heap):
        test_a_kernel_with_a_range_element_runs(memory)
