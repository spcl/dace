# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Communication between the threads of a block: thread-block reductions into shared memory across the states of a
kernel (one thread initializes the result, all threads add to it, then the threads read it), and global memory that
one thread writes and the others read after synchronizing."""

import re

import numpy as np
import pytest

import dace

N = dace.symbol("N", positive=True)
TB = dace.ScheduleType.GPU_ThreadBlock
THREADS = 64
WIDTH = 200  # Not a multiple of the threads: some threads add more elements than others


@dace.program
def row_sums(A: dace.float64[N, WIDTH], offsets: dace.float64[N], out: dace.float64[N, WIDTH]):
    # A kernel with a copy of one element at the device level (which code generation treats as a collaborative copy,
    # and which must not affect the next kernel)
    for i in dace.map[0:N]:
        o = offsets[i]
        for j in dace.map[0:WIDTH] @ TB:
            out[i, j] = o
    # A thread block per row
    for i in dace.map[0:N]:
        total = dace.ndarray([1], dtype=dace.float64, storage=dace.StorageType.GPU_Shared)
        for _ in dace.map[0:1] @ TB:
            with dace.tasklet:
                t >> total[0]
                t = 0
        for th in dace.map[0:THREADS] @ TB:
            with dace.tasklet:
                row << A[i, :]
                t >> total(1, lambda a, b: a + b)[0]
                part = dace.float64(0)
                for j in range(th, WIDTH, THREADS):
                    part = part + row[j]
                t = part
        for th in dace.map[0:THREADS] @ TB:
            with dace.tasklet:
                t << total[0]
                o >> out(-1)[i, :]
                for j in range(th, WIDTH, THREADS):
                    o[j] = o[j] + t


def _sdfg() -> dace.SDFG:
    sdfg = row_sums.to_sdfg(simplify=True)
    for desc in sdfg.arrays.values():
        if not desc.transient:
            desc.storage = dace.StorageType.GPU_Global
    for node, parent in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry) and node.map.params == ["i"]:
            node.map.schedule = dace.ScheduleType.GPU_Device
    return sdfg


@pytest.mark.gpu
def test_block_reduction_across_states():
    sdfg = _sdfg()
    code = next(c for c in sdfg.generate_code() if c.language == "cu").clean_code
    reduction = code[code.index("total[1]") :]
    # Between the initialization, the additions and the reads
    assert reduction.count("__syncthreads();") >= 2

    import cupy as cp  # Only GPU tests use CuPy

    rows = 37
    A = np.random.rand(rows, WIDTH)
    offsets = np.random.rand(rows)
    out = cp.zeros((rows, WIDTH))
    sdfg(A=cp.asarray(A), offsets=cp.asarray(offsets), out=out, N=rows)
    expected = offsets[:, None] + A.sum(axis=1, keepdims=True)
    assert np.allclose(cp.asnumpy(out), np.broadcast_to(expected, (rows, WIDTH)))


@dace.program
def warp_aggregation(A: dace.float64[N, 64], out: dace.float64[N, 5], grand_total: dace.float64[1]):
    for i in dace.map[0:N]:
        acc = dace.ndarray([5], dtype=dace.float64, storage=dace.StorageType.GPU_Shared)
        for _ in dace.map[0:1] @ TB:
            with dace.tasklet:
                a >> acc[:]
                a[0] = 0
                a[1] = 1e30
                a[2] = 0
                a[3] = 0
                a[4] = 0
        for th in dace.map[0:64] @ TB:
            with dace.tasklet:
                v << A[i, th]
                total >> acc(1, lambda a, b: a + b)[0]  # Every lane of every warp: combined per warp
                everything >> grand_total(1, lambda a, b: a + b)[0]  # Also in global memory
                least >> acc(1, lambda a, b: min(a, b))[1]
                parity >> acc(1, lambda a, b: a + b)[:]  # Two locations per warp: not combined
                total = v
                everything = v
                least = v
                parity[2 + th % 2] = v
        for th in dace.map[0:40] @ TB:  # The second warp is partial: not combined
            with dace.tasklet:
                v << A[i, th]
                some >> acc(1, lambda a, b: a + b)[4]
                some = v
        for th in dace.map[0:5] @ TB:
            with dace.tasklet:
                a << acc[th]
                o >> out[i, th]
                o = a


@pytest.mark.gpu
@pytest.mark.old_gpu_codegen_only  # Only the legacy generator combines the updates of a warp
def test_warp_aggregated_shared_atomics():
    sdfg = warp_aggregation.to_sdfg(simplify=True)
    for desc in sdfg.arrays.values():
        if not desc.transient:
            desc.storage = dace.StorageType.GPU_Global
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry) and node.map.params == ["i"]:
            node.map.schedule = dace.ScheduleType.GPU_Device
    code = next(c for c in sdfg.generate_code() if c.language == "cu").clean_code
    # The sum and the minimum over all threads; not the updates in tasklet code, nor those of the partial map
    # One combined branch for the three updates
    assert code.count("dace::warp_same_location(") == 3 and code.count("warp_combine(") == 3

    import cupy as cp  # Only GPU tests use CuPy

    rows = 32
    A = np.random.default_rng(0).random((rows, 64))
    out = cp.zeros((rows, 5))
    grand_total = cp.zeros(1)
    sdfg(A=cp.asarray(A), out=out, grand_total=grand_total, N=rows)
    assert np.allclose(cp.asnumpy(grand_total), A.sum())
    expected = np.stack(
        [A.sum(axis=1), A.min(axis=1), A[:, 0::2].sum(axis=1), A[:, 1::2].sum(axis=1), A[:, :40].sum(axis=1)], axis=1
    )
    assert np.allclose(cp.asnumpy(out), expected)


def on_gpu(program) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    for desc in sdfg.arrays.values():
        if not desc.transient:
            desc.storage = dace.StorageType.GPU_Global
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry) and node.map.params == ["i"]:
            node.map.schedule = dace.ScheduleType.GPU_Device
    return sdfg


@pytest.mark.new_gpu_codegen_only
def test_a_block_partial_spans_every_update_of_its_type():
    """The sums into ``acc[0]`` and ``acc[:]`` share a partial of five elements, the minimum stays an atomic."""
    code = next(c for c in on_gpu(warp_aggregation).generate_code() if c.language == "cu").clean_code
    (partial, size) = re.search(r"double (__bpart_\w+)\[(\d+)\];", code).groups()
    assert size == "5" and f"{partial}[0 + ((th % 2) + 2)]" in code
    assert "dace::ReductionType::Min, double>::reduce_atomic(acc + 1" in code


@pytest.mark.gpu
@pytest.mark.new_gpu_codegen_only
def test_block_reduced_shared_updates():
    """The experimental generator reduces over the block what the legacy one combines per warp."""
    sdfg = on_gpu(warp_aggregation)

    import cupy as cp  # Only GPU tests use CuPy

    rows = 32
    A = np.random.default_rng(0).random((rows, 64))
    out, grand_total = cp.zeros((rows, 5)), cp.zeros(1)
    sdfg(A=cp.asarray(A), out=out, grand_total=grand_total, N=rows)
    assert np.allclose(cp.asnumpy(grand_total), A.sum())
    expected = np.stack(
        [A.sum(axis=1), A.min(axis=1), A[:, 0::2].sum(axis=1), A[:, 1::2].sum(axis=1), A[:, :40].sum(axis=1)], axis=1
    )
    assert np.allclose(cp.asnumpy(out), expected)


@dace.program
def strided_sums(A: dace.float64[N, WIDTH], out: dace.float64[N]):
    for i in dace.map[0:N]:
        total = dace.ndarray([1], dtype=dace.float64, storage=dace.StorageType.GPU_Shared)
        total[0] = 0
        for th in dace.map[0:THREADS] @ TB:
            part = dace.float64(0)
            for j in range(th, WIDTH, THREADS):
                part += A[i, j]
            total[0] += part  # In a nested SDFG of the thread-block map
        out[i] = total[0]


@pytest.mark.gpu
@pytest.mark.old_gpu_codegen_only  # Only the legacy generator combines the updates of a warp
def test_warp_aggregated_atomics_of_statements():
    sdfg = strided_sums.to_sdfg(simplify=True)
    for desc in sdfg.arrays.values():
        if not desc.transient:
            desc.storage = dace.StorageType.GPU_Global
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry) and node.map.params == ["i"]:
            node.map.schedule = dace.ScheduleType.GPU_Device
    code = next(c for c in sdfg.generate_code() if c.language == "cu").clean_code
    assert code.count("warp_combine(") == 1

    import cupy as cp  # Only GPU tests use CuPy

    rows = 16
    A = np.random.default_rng(0).random((rows, WIDTH))
    out = cp.zeros(rows)
    sdfg(A=cp.asarray(A), out=out, N=rows)
    assert np.allclose(cp.asnumpy(out), A.sum(axis=1))


@pytest.mark.gpu
@pytest.mark.new_gpu_codegen_only
def test_updates_of_statements_stay_atomics():
    """Updates in a nested SDFG of the thread-block map: one atomic per thread in the experimental generator."""
    sdfg = on_gpu(strided_sums)

    import cupy as cp  # Only GPU tests use CuPy

    rows = 16
    A = np.random.default_rng(0).random((rows, WIDTH))
    out = cp.zeros(rows)
    sdfg(A=cp.asarray(A), out=out, N=rows)
    assert np.allclose(cp.asnumpy(out), A.sum(axis=1))


@dace.program
def publish_then_count(A: dace.int32[N, THREADS], counts: dace.int32[N]):
    for i in dace.map[0:N]:
        for th in dace.map[0:THREADS] @ TB:
            A[i, th] = th + 1
        # The next state: one thread reads what all threads wrote to global memory
        for _ in dace.map[0:1] @ TB:
            total = 0
            for j in range(THREADS):
                total += A[i, j]
            counts[i] = total


@pytest.mark.gpu
def test_states_order_global_memory():
    sdfg = publish_then_count.to_sdfg(simplify=False)  # Keeps the two maps in separate states
    for desc in sdfg.arrays.values():
        if not desc.transient:
            desc.storage = dace.StorageType.GPU_Global
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry) and node.map.params == ["i"]:
            node.map.schedule = dace.ScheduleType.GPU_Device
    code = next(c for c in sdfg.generate_code() if c.language == "cu").clean_code
    # The thread-block maps are in two states, with a barrier between them
    first, second = code.index("int th = threadIdx.x"), code.index("int _ = threadIdx.x")
    assert "__syncthreads();" in code[first:second]

    import cupy as cp  # Only GPU tests use CuPy

    rows = 32
    counts = cp.zeros(rows, dtype=cp.int32)
    sdfg(A=cp.zeros((rows, THREADS), dtype=cp.int32), counts=counts, N=rows)
    assert np.array_equal(cp.asnumpy(counts), np.full(rows, THREADS * (THREADS + 1) // 2))


@dace.program
def flag_then_branch(A: dace.int32[N, THREADS], flags: dace.int32[N]):
    for i in dace.map[0:N]:
        for _ in dace.map[0:1] @ TB:
            flags[i] = i % 2
        if flags[i] == 1:  # Every thread of the block reads the flag that one thread wrote
            for th in dace.map[0:THREADS] @ TB:
                A[i, th] = th


@pytest.mark.gpu
def test_transitions_read_after_thread_block_maps():
    """A condition (or assignment) of a transition that reads what a thread-block map wrote waits for the map."""
    sdfg = flag_then_branch.to_sdfg(simplify=True)
    for desc in sdfg.arrays.values():
        if not desc.transient:
            desc.storage = dace.StorageType.GPU_Global
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry) and node.map.params == ["i"]:
            node.map.schedule = dace.ScheduleType.GPU_Device
    code = next(c for c in sdfg.generate_code() if c.language == "cu").clean_code
    write, read = code.index("flags[flags_idx(i)] = "), code.index("= flags[i];")
    assert "__syncthreads();" in code[write:read]

    import cupy as cp  # Only GPU tests use CuPy

    rows = 32
    A = cp.full((rows, THREADS), -1, dtype=cp.int32)
    sdfg(A=A, flags=cp.zeros(rows, dtype=cp.int32), N=rows)
    expected = np.full((rows, THREADS), -1, dtype=np.int32)
    expected[1::2] = np.arange(THREADS)
    assert np.array_equal(cp.asnumpy(A), expected)


@dace.program
def broadcast_count(A: dace.int32[N, WIDTH], counts: dace.int32[N], out: dace.int32[N, THREADS]):
    for i in dace.map[0:N]:
        # One thread counts (long enough for the other threads to arrive at the synchronization first)
        for _ in dace.map[0:1] @ TB:
            with dace.tasklet:
                row << A[i, :]
                c >> counts[i]
                total = 0
                for j in range(WIDTH):
                    if row[j] > 0:
                        total = total + 1
                c = total
        # Every thread reads the count that thread wrote
        for th in dace.map[0:THREADS] @ TB:
            with dace.tasklet:
                c << counts[i]
                o >> out[i, th]
                o = c


def broadcast_count_on_the_gpu() -> dace.SDFG:
    sdfg = broadcast_count.to_sdfg(simplify=True)
    for desc in sdfg.arrays.values():
        if not desc.transient:
            desc.storage = dace.StorageType.GPU_Global
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry) and node.map.params == ["i"]:
            node.map.schedule = dace.ScheduleType.GPU_Device
    return sdfg


# Reproducer (never remove): the legacy generator copied counts[0] onto counts[i] in every block (the node "counts" of the
# map writes to the one behind its exit), a race that also changed "out" (review for spcl/dace main, 89bb344bcb)
@pytest.mark.parametrize("implementation", ("legacy", "experimental"))
def test_an_element_handed_on_through_a_map_exit_is_no_copy(implementation):
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = next(c for c in broadcast_count_on_the_gpu().generate_code() if c.language == "cu").clean_code
    assert "GlobalToGlobal" not in code, code


@pytest.mark.gpu
def test_global_memory_written_by_one_thread():
    sdfg = broadcast_count_on_the_gpu()
    code = next(c for c in sdfg.generate_code() if c.language == "cu").clean_code
    # The threads communicate through "counts", which the compiler must then not assume is modified by nobody else
    kernel = code[code.index("__global__") :]
    kernel = kernel[: kernel.index("{")].replace(" *", "*")
    assert "int* counts" in kernel and "__restrict__ counts" not in kernel
    assert "const int* __restrict__ A" in kernel  # Only read: keeps its qualifiers

    import cupy as cp  # Only GPU tests use CuPy

    rows = 64
    A = np.random.default_rng(0).integers(-5, 5, (rows, WIDTH)).astype(np.int32)
    out = cp.zeros((rows, THREADS), dtype=cp.int32)
    sdfg(A=cp.asarray(A), counts=cp.zeros(rows, dtype=cp.int32), out=out, N=rows)
    assert np.array_equal(cp.asnumpy(out), np.repeat((A > 0).sum(axis=1, keepdims=True), THREADS, axis=1))


if __name__ == "__main__":
    test_block_reduction_across_states()
    for generator in ("legacy", "experimental"):
        test_an_element_handed_on_through_a_map_exit_is_no_copy(generator)
    test_global_memory_written_by_one_thread()
    test_states_order_global_memory()
    test_transitions_read_after_thread_block_maps()
    test_warp_aggregated_shared_atomics()
    test_a_block_partial_spans_every_update_of_its_type()
    test_block_reduced_shared_updates()
    test_warp_aggregated_atomics_of_statements()
    test_updates_of_statements_stay_atomics()
