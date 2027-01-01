# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A reduction from a register runs per thread. A reduction from a shared array runs per block."""

import numpy as np
import pytest

import dace
from dace import dtypes
from tests.utils import generated


def register_wcr_sdfg() -> dace.SDFG:
    sdfg = dace.SDFG("new_gpu_register_wcr")
    sdfg.add_array("A", [64], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("S", [1], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_scalar("t", dace.float64, storage=dtypes.StorageType.Register, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("sum", {"i": "0:64"}, schedule=dtypes.ScheduleType.GPU_Device)
    tasklet = state.add_tasklet("double", {"a"}, {"o"}, "o = 2 * a")
    t = state.add_access("t")
    state.add_memlet_path(state.add_read("A"), entry, tasklet, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_edge(tasklet, "o", t, None, dace.Memlet("t[0]"))
    state.add_memlet_path(
        t, exit_node, state.add_write("S"), memlet=dace.Memlet("S[0]", wcr="lambda x, y: x + y", other_subset="0")
    )
    sdfg.validate()
    return sdfg


def test_a_register_wcr_source_is_a_thread_level_write():
    sdfg = register_wcr_sdfg()
    _, device = generated(sdfg, "new")
    kernel = device[device.index("__global__") :]
    assert "SharedToGlobal1D" not in kernel
    assert "Accum" not in kernel
    assert "reduce_atomic(" in kernel


def thread_wcr_sdfg() -> dace.SDFG:
    sdfg = dace.SDFG("new_gpu_shared_wcr_in_threads")
    sdfg.add_array("A", [64, 32], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("S", [1], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_transient("buffer", [32], dace.float64, storage=dtypes.StorageType.GPU_Shared)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("sum", {"i": "0:64"}, schedule=dtypes.ScheduleType.GPU_Device)
    threads, threads_exit = state.add_map("threads", {"t": "0:32"}, schedule=dtypes.ScheduleType.GPU_ThreadBlock)
    tasklet = state.add_tasklet("double", {"a"}, {"o"}, "o = 2 * a")
    buffer = state.add_access("buffer")
    state.add_memlet_path(state.add_read("A"), entry, threads, tasklet, dst_conn="a", memlet=dace.Memlet("A[i, t]"))
    state.add_edge(tasklet, "o", buffer, None, dace.Memlet("buffer[t]"))
    state.add_memlet_path(
        buffer,
        threads_exit,
        exit_node,
        state.add_write("S"),
        memlet=dace.Memlet("S[0]", wcr="lambda x, y: x + y", other_subset="t"),
    )
    sdfg.validate()
    return sdfg


# Reproducer (never remove): a reduction out of a thread-block map lost the values of threads (#2259 review, F10)
def test_a_reduction_that_leaves_a_thread_block_map_is_a_thread_level_write():
    sdfg = thread_wcr_sdfg()
    _, device = generated(sdfg, "new")
    assert "SharedToGlobal1D" not in device, device
    assert "reduce_atomic(" in device, device


# Reproducer (never remove): a block-level reduction from shared memory into a register raised (#2259 review 9)
def test_a_block_level_reduction_into_a_register_runs_per_thread():
    sdfg = dace.SDFG("new_gpu_shared_wcr_into_register")
    sdfg.add_array("A", [64], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("B", [64, 32], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_transient("buffer", [1], dace.float64, storage=dtypes.StorageType.GPU_Shared)
    sdfg.add_scalar("r", dace.float64, storage=dtypes.StorageType.Register, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("blocks", {"i": "0:64"}, schedule=dtypes.ScheduleType.GPU_Device)
    first, first_exit = state.add_map("fill", {"t": "0:32"}, schedule=dtypes.ScheduleType.GPU_ThreadBlock)
    second, second_exit = state.add_map("use", {"u": "0:32"}, schedule=dtypes.ScheduleType.GPU_ThreadBlock)
    load = state.add_tasklet("load", {"a"}, {"o"}, "o = a")
    store = state.add_tasklet("store", {"a"}, {"o"}, "o = a")
    buffer, r = state.add_access("buffer"), state.add_access("r")
    state.add_memlet_path(state.add_read("A"), entry, first, load, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(load, first_exit, buffer, src_conn="o", memlet=dace.Memlet("buffer[0]"))
    state.add_edge(buffer, None, r, None, dace.Memlet("r[0]", wcr="lambda x, y: x + y", other_subset="0"))
    state.add_memlet_path(r, second, store, dst_conn="a", memlet=dace.Memlet("r[0]"))
    state.add_memlet_path(
        store, second_exit, exit_node, state.add_write("B"), src_conn="o", memlet=dace.Memlet("B[i, u]")
    )
    sdfg.validate()

    _, device = generated(sdfg, "new")
    assert "Accumulate(" in device, device


@pytest.mark.gpu
@pytest.mark.parametrize("build", (register_wcr_sdfg, thread_wcr_sdfg))
def test_a_thread_level_reduction_adds_every_element(build):
    import cupy as cp

    sdfg = build()
    shape = tuple(int(size) for size in sdfg.arrays["A"].shape)
    A, S = cp.arange(np.prod(shape), dtype=cp.float64).reshape(shape), cp.zeros(1)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="new"):
        sdfg(A=A, S=S)
    assert S.get()[0] == 2 * A.sum().get()


if __name__ == "__main__":
    test_a_register_wcr_source_is_a_thread_level_write()
    test_a_reduction_that_leaves_a_thread_block_map_is_a_thread_level_write()
    test_a_block_level_reduction_into_a_register_runs_per_thread()
    for builder in (register_wcr_sdfg, thread_wcr_sdfg):
        test_a_thread_level_reduction_adds_every_element(builder)
