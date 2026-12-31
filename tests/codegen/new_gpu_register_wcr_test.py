# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A WCR copy out of a per-thread register is a thread-level write; only a shared buffer is reduced block-wide."""

import numpy as np
import pytest

import dace
from dace import dtypes


def register_wcr_sdfg() -> dace.SDFG:
    """``S += 2 * A[i]`` in a GPU_Device map without a thread-block map, through the register scalar ``t``."""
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
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="new"):
        device = next(code for code in sdfg.generate_code() if code.title == "CUDA").clean_code
    kernel = device[device.index("__global__") :]
    assert "SharedToGlobal1D" not in kernel
    assert "Accum" not in kernel
    assert "reduce_atomic(" in kernel


def thread_wcr_sdfg() -> dace.SDFG:
    """``S += 2 * A[i, t]``, reduced out of a thread-block map through the shared array ``buffer``."""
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


# Reproducer (never remove): a thread-level reduction ran as a block-level one because its target lies outside the thread-block map (#2259 review, F10)
def test_a_reduction_that_leaves_a_thread_block_map_is_a_thread_level_write():
    sdfg = thread_wcr_sdfg()
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="new"):
        device = next(code for code in sdfg.generate_code() if code.title == "CUDA").clean_code
    assert "SharedToGlobal1D" not in device, device
    assert "reduce_atomic(" in device, device


@pytest.mark.gpu
@pytest.mark.parametrize("build", (register_wcr_sdfg, thread_wcr_sdfg))
def test_a_thread_level_reduction_adds_every_element(build):
    import cupy as cp  # Only GPU tests use CuPy

    sdfg = build()
    shape = tuple(int(size) for size in sdfg.arrays["A"].shape)
    A, S = cp.arange(np.prod(shape), dtype=cp.float64).reshape(shape), cp.zeros(1)
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="new"):
        sdfg(A=A, S=S)
    assert S.get()[0] == 2 * A.sum().get()


if __name__ == "__main__":
    test_a_register_wcr_source_is_a_thread_level_write()
    test_a_reduction_that_leaves_a_thread_block_map_is_a_thread_level_write()
    for builder in (register_wcr_sdfg, thread_wcr_sdfg):
        test_a_thread_level_reduction_adds_every_element(builder)
