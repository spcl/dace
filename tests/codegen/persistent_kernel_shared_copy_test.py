# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Which threads of a persistent kernel run what no map spreads: all share a copy of shared memory, one runs the rest."""

from collections.abc import Callable

import numpy as np
import pytest

import dace
from dace import dtypes

GLOBAL, SHARED = dtypes.StorageType.GPU_Global, dtypes.StorageType.GPU_Shared
THREADS = 32


def persistent_kernel(name: str, build: Callable[[dace.SDFG], None]) -> dace.SDFG:
    """A persistent kernel around a nested SDFG with the global array ``A``, which ``build`` fills."""
    sdfg, body = dace.SDFG(name), dace.SDFG("body")
    for owner in (sdfg, body):
        owner.add_array("A", [THREADS], dace.int32, storage=GLOBAL)
    body.add_transient("S", [THREADS], dace.int32, storage=SHARED)
    build(body)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"block": "0:4"}, schedule=dtypes.ScheduleType.GPU_Persistent)
    call = state.add_nested_sdfg(body, {"A": None}, {"A": None})
    whole = f"A[0:{THREADS}]"
    state.add_memlet_path(state.add_read("A"), entry, call, dst_conn="A", memlet=dace.Memlet(whole))
    state.add_memlet_path(call, exit_node, state.add_write("A"), src_conn="A", memlet=dace.Memlet(whole))
    return sdfg


def over_threads(state: dace.SDFGState, code: str, inputs: dict[str, str], output: str) -> None:
    state.add_mapped_tasklet(
        "over_threads",
        {"t": f"0:{THREADS}"},
        {name: dace.Memlet(memlet) for name, memlet in inputs.items()},
        code,
        {"o": dace.Memlet(output)},
        schedule=dtypes.ScheduleType.GPU_ThreadBlock,
        external_edges=True,
    )


def reverse_through_shared(body: dace.SDFG) -> None:
    load = body.add_state("load", is_start_block=True)
    load.add_nedge(load.add_read("A"), load.add_write("S"), dace.Memlet(f"A[0:{THREADS}] -> [0:{THREADS}]"))
    over_threads(body.add_state_after(load), "o = i", {"i": f"S[{THREADS - 1} - t]"}, "A[t]")


def fill_through_shared(body: dace.SDFG) -> None:
    fill = body.add_state("fill", is_start_block=True)
    over_threads(fill, f"o = {THREADS - 1} - t", {}, "S[t]")
    store = body.add_state_after(fill)
    store.add_nedge(store.add_read("S"), store.add_write("A"), dace.Memlet(f"S[0:{THREADS}] -> [0:{THREADS}]"))


# Reproducer (never remove): one thread ran the copy: the barrier in a copy in never released, a copy out stored one element
@pytest.mark.gpu
@pytest.mark.old_gpu_codegen_only
@pytest.mark.parametrize("build", [reverse_through_shared, fill_through_shared])
def test_a_copy_of_shared_memory_in_a_persistent_kernel_is_complete(build: Callable[[dace.SDFG], None]) -> None:
    import cupy as cp  # Only GPU tests use CuPy

    with dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"):
        sdfg = persistent_kernel(build.__name__, build)
        # Checked first: a wrong guard makes the kernel run forever
        code = next(obj.clean_code for obj in sdfg.generate_code() if obj.language == "cu")
        assert "threadIdx.x == 0" not in code and "__dace_tid == 0" not in code
        values = cp.arange(THREADS, dtype=cp.int32)
        sdfg(A=values)
    np.testing.assert_array_equal(values.get(), np.arange(THREADS)[::-1])


# A copy that all threads share and an update that one thread makes cannot be guarded together
def test_a_copy_of_shared_memory_beside_serial_code_is_refused() -> None:
    def build(body: dace.SDFG) -> None:
        state = body.add_state("mixed", is_start_block=True)
        shared = state.add_access("S")
        state.add_nedge(state.add_read("A"), shared, dace.Memlet(f"A[0:{THREADS}] -> [0:{THREADS}]"))
        tasklet = state.add_tasklet("first", {"i": None}, {"o": None}, "o = i")
        state.add_edge(shared, None, tasklet, "i", dace.Memlet("S[0]"))
        state.add_edge(tasklet, "o", state.add_write("A"), None, dace.Memlet("A[0]"))

    with dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"):
        with pytest.raises(NotImplementedError, match="states of their own"):
            persistent_kernel("mixed", build).generate_code()


# Reproducer (never remove): the guard checked threadIdx.x alone, so eight threads ran the update
@pytest.mark.gpu
@pytest.mark.old_gpu_codegen_only
def test_serial_code_beside_a_two_dimensional_thread_block_runs_once() -> None:
    import cupy as cp  # Only GPU tests use CuPy

    def build(body: dace.SDFG) -> None:
        fill = body.add_state("fill", is_start_block=True)
        fill.add_mapped_tasklet(
            "fill",
            {"i": "0:8", "j": "0:4"},
            {},
            "o = 1",
            {"o": dace.Memlet("A[4*i + j]")},
            schedule=dtypes.ScheduleType.GPU_ThreadBlock,
            external_edges=True,
        )
        update = body.add_state_after(fill)
        tasklet = update.add_tasklet("update", {}, {"o": None}, "o = 1")
        added = dace.Memlet("A[0]", wcr="lambda a, b: a + b")
        update.add_edge(tasklet, "o", update.add_write("A"), None, added)

    with dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"):
        sdfg = persistent_kernel("serial_beside_two_dimensions", build)
        values = cp.zeros(THREADS, dtype=cp.int32)
        sdfg(A=values)
    assert values.get().tolist() == [2] + [1] * (THREADS - 1)


if __name__ == "__main__":
    for build in (reverse_through_shared, fill_through_shared):
        test_a_copy_of_shared_memory_in_a_persistent_kernel_is_complete(build)
    test_a_copy_of_shared_memory_beside_serial_code_is_refused()
    test_serial_code_beside_a_two_dimensional_thread_block_runs_once()
