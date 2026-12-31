# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Legacy CUDA static-codegen checks for stream sync past returns and in-scope map sinks."""

import numpy as np
import pytest

import dace
from dace.sdfg import nodes


def build_early_return_stream_sdfg():
    sdfg = dace.SDFG("legacy_early_return_stream")
    sdfg.add_array("A", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state("fill", is_start_block=True)
    state.add_mapped_tasklet(
        "double",
        {"i": "0:8"},
        {"inp": dace.Memlet("A[i]")},
        "out = inp * 2.0",
        {"out": dace.Memlet("A[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    ret = sdfg.add_return("early")
    sdfg.add_edge(state, ret, dace.InterstateEdge())
    sdfg.validate()
    return sdfg


def build_in_scope_sink_inplace_sdfg():
    sdfg = dace.SDFG("legacy_in_scope_sink_inplace")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", ["N"], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("tmp", ["N"], dace.float64, storage=dace.StorageType.GPU_Global, transient=False)
    state = sdfg.add_state(is_start_block=True)
    the_map = nodes.Map("m", ["i"], dace.subsets.Range.from_string("0:N"), schedule=dace.ScheduleType.GPU_Device)
    entry = nodes.MapEntry(the_map)
    state.add_node(entry)
    a_store = state.add_read("a")
    stash = state.add_tasklet("stash", {"x"}, {"y"}, "y = x")
    inner = state.add_access("tmp")
    exit_ = nodes.MapExit(the_map)
    state.add_node(exit_)
    inner_entry, inner_exit = state.add_map("stash_map", {"j": "0:1"}, schedule=dace.ScheduleType.Default)
    state.add_memlet_path(a_store, entry, inner_entry, stash, dst_conn="x", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(stash, inner_exit, inner, src_conn="y", memlet=dace.Memlet("tmp[i]"))

    a_bump = state.add_read("a")
    bump = state.add_tasklet("bump", {"x"}, {"y"}, "y = x + 1.0")
    write_a = state.add_write("a")
    state.add_memlet_path(a_bump, entry, bump, dst_conn="x", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(bump, exit_, write_a, src_conn="y", memlet=dace.Memlet("a[i]"))
    sdfg.validate()
    return sdfg


def test_legacy_cuda_early_return_keeps_stream_synchronization():
    sdfg = build_early_return_stream_sdfg()
    with (
        dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"),
        dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"),
        dace.config.set_temporary("compiler", "cuda", "chiplet_number", value=1),
        dace.config.set_temporary("compiler", "cuda", "default_block_size", value="32,1,1"),
        dace.config.set_temporary("compiler", "cuda", "max_concurrent_streams", value=2),
    ):
        objects = sdfg.generate_code()
    frame = next(obj.clean_code for obj in objects if obj.title == "Frame")
    assert "cudaStreamSynchronize(__state->gpu_context->streams[0])" in frame


def test_legacy_cuda_in_scope_sink_does_not_mark_written_array_const():
    sdfg = build_in_scope_sink_inplace_sdfg()
    with (
        dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"),
        dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"),
        dace.config.set_temporary("compiler", "cuda", "chiplet_number", value=1),
        dace.config.set_temporary("compiler", "cuda", "default_block_size", value="32,1,1"),
    ):
        objects = sdfg.generate_code()
    code = next(obj.clean_code for obj in objects if obj.title == "CUDA")
    kernel_line = next(line for line in code.splitlines() if "__global__ void" in line)
    # A thread-block map makes the threads synchronize, so written data is not ``__restrict__`` either
    assert "(double* a," in kernel_line


def build_host_read_of_pinned_sdfg(n: int = 8):
    """A kernel writes the pinned array ``Q`` and a host map in a branch of the next block reads it into ``H``."""
    sdfg = dace.SDFG("legacy_host_read_of_pinned")
    sdfg.add_symbol("t", dace.int64)
    sdfg.add_array("Q", [n], dace.float64, storage=dace.StorageType.CPU_Pinned)
    sdfg.add_array("H", [n], dace.float64)
    write = sdfg.add_state("write", is_start_block=True)
    write.add_mapped_tasklet(
        "one",
        {"i": f"0:{n}"},
        {},
        "out = 1.0",
        {"out": dace.Memlet("Q[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    branch = dace.sdfg.state.ConditionalBlock("branch")
    sdfg.add_node(branch)
    sdfg.add_edge(write, branch, dace.InterstateEdge())
    body = dace.sdfg.state.ControlFlowRegion("body", sdfg=sdfg)
    branch.add_branch(dace.properties.CodeBlock("t == 0"), body)
    body.add_state("read", is_start_block=True).add_mapped_tasklet(
        "read",
        {"i": f"0:{n}"},
        {"v": dace.Memlet("Q[i]")},
        "out = v",
        {"out": dace.Memlet("H[i]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


# Reproducer (never remove): with the default stream only (max_concurrent_streams -1), the legacy generator never
# waited, so the host read pinned memory while the kernel still wrote it (dace-extended 1.2.1)
@pytest.mark.parametrize("streams", (-1, 0))
def test_the_host_waits_for_the_kernel_before_it_reads_pinned_memory(streams):
    with (
        dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"),
        dace.config.set_temporary("compiler", "cuda", "max_concurrent_streams", value=streams),
    ):
        code = "".join(obj.clean_code for obj in build_host_read_of_pinned_sdfg().generate_code())
    program = code[code.index("_internal(") :]
    launch = program.index("__dace_runkernel_one")
    assert launch < program.index("StreamSynchronize(", launch) < program.index("H[H_idx(i)]")


@pytest.mark.gpu
def test_the_host_reads_what_the_kernel_wrote_to_pinned_memory():
    n = 1 << 24
    with (
        dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"),
        dace.config.set_temporary("compiler", "cuda", "max_concurrent_streams", value=-1),
        dace.config.set_temporary("compiler", "allow_view_arguments", value=True),
    ):
        compiled = build_host_read_of_pinned_sdfg(n).compile()
        Q = compiled.sdfg.arrays["Q"]
        pinned = cupy_pinned(n, Q.dtype.as_numpy_dtype())
        H = np.zeros(n)
        compiled(Q=pinned, H=H, t=0)
    assert (H == 1).all()


def cupy_pinned(n: int, dtype) -> np.ndarray:
    """A zeroed array of ``n`` elements in pinned host memory."""
    import cupy as cp  # Only GPU tests use CuPy

    array = np.frombuffer(cp.cuda.alloc_pinned_memory(n * np.dtype(dtype).itemsize), dtype, n)
    array[:] = 0
    return array


if __name__ == "__main__":
    test_legacy_cuda_early_return_keeps_stream_synchronization()
    test_legacy_cuda_in_scope_sink_does_not_mark_written_array_const()
    for count in (-1, 0):
        test_the_host_waits_for_the_kernel_before_it_reads_pinned_memory(count)
    test_the_host_reads_what_the_kernel_wrote_to_pinned_memory()
