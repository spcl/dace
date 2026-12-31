# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Copies to and from shared memory in persistent kernels: each thread of a block copies a part of the elements."""

from collections.abc import Callable

import pytest

import dace
from dace import dtypes

GLOBAL, SHARED = dtypes.StorageType.GPU_Global, dtypes.StorageType.GPU_Shared
THREADS = 32


def persistent_kernel(name: str, build: Callable[[dace.SDFG], None]) -> dace.SDFG:
    """A persistent kernel around a nested SDFG with the global arrays ``A`` and ``count``, which ``build`` fills."""
    sdfg, body = dace.SDFG(name), dace.SDFG("body")
    for owner in (sdfg, body):
        owner.add_array("A", [THREADS], dace.int32, storage=GLOBAL)
        owner.add_array("count", [1], dace.int32, storage=GLOBAL)
    build(body)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"block": "0:4"}, schedule=dtypes.ScheduleType.GPU_Persistent)
    call = state.add_nested_sdfg(body, {"A", "count"}, {"A", "count"})
    for array, size in (("A", THREADS), ("count", 1)):
        whole = f"{array}[0:{size}]"
        state.add_memlet_path(state.add_read(array), entry, call, dst_conn=array, memlet=dace.Memlet(whole))
        state.add_memlet_path(call, exit_node, state.add_write(array), src_conn=array, memlet=dace.Memlet(whole))
    return sdfg


def threads_map(state: dace.SDFGState, size: int, code: str, inputs: dict, output: str) -> None:
    state.add_mapped_tasklet(
        f"over_{size}",
        {"t": f"0:{size}"},
        {name: dace.Memlet(memlet) for name, memlet in inputs.items()},
        code,
        {"o": dace.Memlet(output)},
        schedule=dtypes.ScheduleType.GPU_ThreadBlock,
        external_edges=True,
        input_nodes={node.data: node for node in state.data_nodes()},
    )


def copy_state(body: dace.SDFG, before: dace.SDFGState | None, source: str, target: str) -> dace.SDFGState:
    state = body.add_state(is_start_block=True) if before is None else body.add_state_after(before)
    copied = dace.Memlet(f"{source}[0:{THREADS}] -> [0:{THREADS}]")
    state.add_nedge(state.add_read(source), state.add_write(target), copied)
    return state


def reverse_through_shared_memory(body: dace.SDFG) -> None:
    body.add_transient("S", [THREADS], dace.int32, storage=SHARED)
    load = copy_state(body, None, "A", "S")
    threads_map(body.add_state_after(load), THREADS, "o = i", {"i": f"S[{THREADS - 1} - t]"}, "A[t]")


def fill_through_shared_memory(body: dace.SDFG) -> None:
    body.add_transient("S", [THREADS], dace.int32, storage=SHARED)
    fill = body.add_state(is_start_block=True)
    threads_map(fill, THREADS, f"o = {THREADS - 1} - t", {}, "S[t]")
    copy_state(body, fill, "S", "A")


def device_code(sdfg: dace.SDFG) -> str:
    return next(obj.clean_code for obj in sdfg.generate_code() if obj.language == "cu")


# Reproducer (never remove): one thread ran the copy, so it moved one element, and the others missed its barrier (#2870)
@pytest.mark.parametrize(
    "build, guards_block", ((reverse_through_shared_memory, False), (fill_through_shared_memory, True))
)
def test_all_threads_of_a_block_run_a_copy_of_shared_memory(build, guards_block):
    code = device_code(persistent_kernel(build.__name__, build))
    assert "Shared1D<" in code or "SharedToGlobal1D<" in code
    assert "threadIdx.x == 0" not in code
    assert ("if (blockIdx.x == 0) {" in code) == guards_block


@pytest.mark.gpu
@pytest.mark.parametrize("build", (reverse_through_shared_memory, fill_through_shared_memory))
def test_a_copy_of_shared_memory_is_complete(build):
    import cupy as cp  # Only GPU tests use CuPy

    A = cp.arange(THREADS, dtype=cp.int32)
    persistent_kernel(f"run_{build.__name__}", build)(A=A, count=cp.zeros(1, dtype=cp.int32))
    assert A.get().tolist() == list(range(THREADS))[::-1]


def test_a_shared_copy_beside_code_that_runs_once_is_refused():
    def build(body):
        body.add_transient("S", [THREADS], dace.int32, storage=SHARED)
        state = copy_state(body, None, "A", "S")
        tasklet = state.add_tasklet("first", {"i"}, {"o"}, "o = i")
        (shared,) = (node for node in state.data_nodes() if node.data == "S")
        state.add_edge(shared, None, tasklet, "i", dace.Memlet("S[0]"))
        state.add_edge(tasklet, "o", state.add_write("count"), None, dace.Memlet("count[0]"))

    with pytest.raises(NotImplementedError, match="states of their own"):
        persistent_kernel("mixed", build).generate_code()


if __name__ == "__main__":
    test_all_threads_of_a_block_run_a_copy_of_shared_memory(reverse_through_shared_memory, False)
    test_all_threads_of_a_block_run_a_copy_of_shared_memory(fill_through_shared_memory, True)
    for builder in (reverse_through_shared_memory, fill_through_shared_memory):
        test_a_copy_of_shared_memory_is_complete(builder)
    test_a_shared_copy_beside_code_that_runs_once_is_refused()
