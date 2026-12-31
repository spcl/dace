# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""After canonicalization on CPU, an array allocated per map iteration is a forced register (on the stack)."""

import numpy as np

import dace
from dace.codegen.cpf import cpf
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, force_map_scoped_registers

N = dace.symbol("N", dace.int64)
M = dace.symbol("M", dace.int64)


@dace.program
def row_scan_fixed(A: dace.float64[N, 16], out: dace.float64[N, 16]):
    for i in dace.map[0:N]:
        tmp = np.empty((16,), dtype=np.float64)
        for j in dace.map[0:16]:
            tmp[j] = A[i, j] * 2.0
        for j in range(1, 16):
            tmp[j] = tmp[j] * tmp[j - 1] + 1.0
        for j in dace.map[0:16]:
            out[i, j] = tmp[15 - j]


@dace.program
def row_scan_dynamic(A: dace.float64[N, M], out: dace.float64[N, M]):
    for i in dace.map[0:N]:
        tmp = np.empty((M,), dtype=np.float64)
        for j in dace.map[0:M]:
            tmp[j] = A[i, j] * 2.0
        for j in range(1, M):
            tmp[j] = tmp[j] * tmp[j - 1] + 1.0
        for j in dace.map[0:M]:
            out[i, j] = tmp[M - 1 - j]


def canonical(program) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, validate_all=False, target="cpu")
    finalize_for_target(sdfg, "cpu")
    return sdfg


def storage_of(sdfg: dace.SDFG, name: str) -> dace.StorageType:
    (desc,) = [desc for _, aname, desc in sdfg.arrays_recursive() if aname == name]
    return desc.storage


def reference(A: np.ndarray) -> np.ndarray:
    tmp = 2.0 * A
    for j in range(1, A.shape[1]):
        tmp[:, j] = tmp[:, j] * tmp[:, j - 1] + 1.0
    return tmp[:, ::-1]


def test_a_map_scoped_transient_is_a_forced_register():
    storage = storage_of(canonical(row_scan_fixed), "tmp")
    assert storage == dace.StorageType.Register and storage.force


def test_a_dynamically_sized_map_scoped_transient_is_a_stack_array_that_computes_the_reference():
    sdfg = canonical(row_scan_dynamic)
    storage = storage_of(sdfg, "tmp")
    assert storage == dace.StorageType.Register and storage.force
    code = cpf(sdfg)
    assert "double tmp[(size_t)(cpf_max(1, M))];" in code
    assert "new double" not in code
    A = np.random.default_rng(0).random((5, 7))
    out = np.zeros_like(A)
    sdfg(A=A, out=out, N=5, M=7)
    np.testing.assert_allclose(out, reference(A), rtol=1e-12)


def buffer_per_iteration(name: str, schedule: dace.ScheduleType, size: str = "M") -> dace.SDFG:
    """``out[i] = A[i] + 1`` under ``map[i]`` through the first element of ``buf[size]``, placed on the heap."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_transient("buf", [size], dace.float64, storage=dace.StorageType.CPU_Heap)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("bands", {"i": "0:N"}, schedule=schedule)
    fill = state.add_tasklet("fill", {"a"}, {"b"}, "b = a + 1")
    use = state.add_tasklet("use", {"b"}, {"o"}, "o = b")
    buf = state.add_access("buf")
    state.add_memlet_path(state.add_read("A"), entry, fill, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_edge(fill, "b", buf, None, dace.Memlet("buf[0]"))
    state.add_edge(buf, None, use, "b", dace.Memlet("buf[0]"))
    state.add_memlet_path(use, exit_node, state.add_write("out"), src_conn="o", memlet=dace.Memlet("out[i]"))
    return sdfg


# Reproducer: qe_vexx_gamma took four grids per band from the thread's stack, which made its FFTs 20 % slower
def test_a_heap_buffer_under_a_sequential_map_is_allocated_once_around_it():
    sdfg = buffer_per_iteration("heap_buffer_sequential", dace.ScheduleType.Sequential)
    force_map_scoped_registers(sdfg)
    desc = sdfg.arrays["buf"]
    assert (desc.storage, desc.lifetime) == (dace.StorageType.CPU_Heap, dace.AllocationLifetime.State)
    A, out = np.arange(5.0), np.zeros(5)
    sdfg(A=A, out=out, N=5, M=3)
    np.testing.assert_array_equal(out, A + 1)


def test_a_heap_buffer_each_iteration_needs_for_itself_is_a_forced_register():
    for name, schedule, size in (
        ("heap_buffer_parallel", dace.ScheduleType.CPU_Multicore, "M"),
        ("heap_buffer_resized", dace.ScheduleType.Sequential, "i + 1"),
    ):
        sdfg = buffer_per_iteration(name, schedule, size)
        force_map_scoped_registers(sdfg)
        assert sdfg.arrays["buf"].storage == dace.StorageType.Register


if __name__ == "__main__":
    test_a_heap_buffer_under_a_sequential_map_is_allocated_once_around_it()
    test_a_heap_buffer_each_iteration_needs_for_itself_is_a_forced_register()
    test_a_map_scoped_transient_is_a_forced_register()
    test_a_dynamically_sized_map_scoped_transient_is_a_stack_array_that_computes_the_reference()
