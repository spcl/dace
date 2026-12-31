# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""No GPU kernel may read or write an array on the host's heap (CloudSC passed ``llfall_host`` to one)."""

import numpy as np
import pytest

import dace

HEAP, PINNED, GLOBAL = dace.StorageType.CPU_Heap, dace.StorageType.CPU_Pinned, dace.StorageType.GPU_Global


def kernel_copy(source: dace.StorageType, target: dace.StorageType, host_map: bool = False) -> dace.SDFG:
    """``t[i] = s[i]`` in a kernel, with ``host_map`` in a sequential map that launches it."""
    sdfg = dace.SDFG("kernel_copy")
    sdfg.add_array("s", ["N"], dace.float64, storage=source)
    sdfg.add_array("t", ["N"], dace.float64, storage=target)
    state = sdfg.add_state()
    scopes = [state.add_map("blocks", {"b": "0:2"}, schedule=dace.ScheduleType.Sequential)] if host_map else []
    scopes.append(state.add_map("kernel", {"i": "0:N"}, schedule=dace.ScheduleType.GPU_Device))
    tasklet = state.add_tasklet("copy", {"a"}, {"b"}, "b = a")
    entries, exits = zip(*scopes)
    state.add_memlet_path(state.add_read("s"), *entries, tasklet, dst_conn="a", memlet=dace.Memlet("s[i]"))
    state.add_memlet_path(tasklet, *reversed(exits), state.add_write("t"), src_conn="b", memlet=dace.Memlet("t[i]"))
    return sdfg


@pytest.mark.parametrize("host_map", [False, True])
@pytest.mark.parametrize("source, target, name", [(HEAP, GLOBAL, "s"), (GLOBAL, HEAP, "t")])
def test_a_kernel_on_a_host_heap_array_is_refused(source, target, name, host_map):
    with pytest.raises(dace.sdfg.InvalidSDFGEdgeError, match=f'"{name}" is stored as .* accessed by the GPU map'):
        kernel_copy(source, target, host_map).validate()


@pytest.mark.parametrize("storage", [PINNED, GLOBAL, dace.StorageType.Default])
def test_memory_the_device_addresses_or_undecided_storage_is_accepted(storage):
    kernel_copy(storage, GLOBAL).validate()


def test_a_constant_table_in_host_storage_is_accepted():
    sdfg = kernel_copy(HEAP, GLOBAL)
    sdfg.arrays["s"].transient = True
    sdfg.add_constant("s", np.arange(4.0), sdfg.arrays["s"])
    sdfg.validate()


@pytest.mark.parametrize("outer, refused", [(HEAP, True), (GLOBAL, False)])
def test_the_callers_array_decides_for_a_nested_argument(outer, refused):
    sdfg = dace.SDFG("caller")
    sdfg.add_array("x", ["N"], dace.float64, storage=outer)
    sdfg.add_array("y", ["N"], dace.float64, storage=GLOBAL)
    state = sdfg.add_state()
    node = state.add_nested_sdfg(kernel_copy(HEAP, GLOBAL), {"s"}, {"t"}, {"N": "N"})
    state.add_edge(state.add_read("x"), None, node, "s", dace.Memlet("x[0:N]"))
    state.add_edge(node, "t", state.add_write("y"), None, dace.Memlet("y[0:N]"))
    if not refused:
        sdfg.validate()
        return
    with pytest.raises(dace.sdfg.InvalidSDFGError, match="accessed by the GPU map"):
        sdfg.validate()


if __name__ == "__main__":
    for nested in (False, True):
        test_a_kernel_on_a_host_heap_array_is_refused(HEAP, GLOBAL, "s", nested)
        test_a_kernel_on_a_host_heap_array_is_refused(GLOBAL, HEAP, "t", nested)
    for kind in (PINNED, GLOBAL, dace.StorageType.Default):
        test_memory_the_device_addresses_or_undecided_storage_is_accepted(kind)
    test_a_constant_table_in_host_storage_is_accepted()
    test_the_callers_array_decides_for_a_nested_argument(HEAP, True)
    test_the_callers_array_decides_for_a_nested_argument(GLOBAL, False)
