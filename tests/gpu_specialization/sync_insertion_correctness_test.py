# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Sync counts of :class:`AutoGPUStreamScheduler` on small host/GPU programs, checked against numpy."""

import numpy as np
import pytest

import dace
from tests.utils import gpu_stream_sdfg, stream_syncs

pytestmark = [pytest.mark.gpu, pytest.mark.new_gpu_codegen_only]

_N = dace.symbol("_N", dtype=dace.int64)


def count_stream_syncs(sdfg: dace.SDFG) -> int:
    return sum(len(stream_syncs(state)) for nsdfg in sdfg.all_sdfgs_recursive() for state in nsdfg.states())


def _run_gpu_and_check(
    program,
    *,
    args: dict,
    symbols: dict,
    expected: dict,
    expected_sync_count: int,
    rtol: float = 1e-10,
    atol: float = 1e-12,
):
    sdfg = gpu_stream_sdfg(program)
    got_sync_count = count_stream_syncs(sdfg)
    assert got_sync_count == expected_sync_count, (
        f"Expected {expected_sync_count} stream sync(s); got {got_sync_count}."
    )
    sdfg(**args, **symbols)
    for name, want in expected.items():
        np.testing.assert_allclose(args[name], want, rtol=rtol, atol=atol, err_msg=f'arg "{name}" mismatch')


# Case 1: three-state CPU -> GPU -> CPU
@dace.program
def _three_state_cpu_gpu_cpu(A: dace.float64[_N], B: dace.float64[_N], C: dace.float64[_N]):
    scale = np.float64(0.0)
    for i in range(_N):
        scale = scale + A[i] * 0.5
    for i in dace.map[0:_N]:
        B[i] = A[i] * scale
    for i in range(_N):
        C[i] = B[i] + 1.0


# Reproducer: AutoSingleStreamGPUScheduler: fix sync over-count + tuple-unpack + CFG boundaries (95b8a7419d)
def test_three_state_cpu_gpu_cpu_chain_has_one_sync_and_matches_numpy():
    """CPU prefix -> GPU kernel -> CPU suffix reading the kernel output. Expect one
    stream sync between the GPU state and the CPU suffix (the suffix reads B)."""
    N = 64
    A = np.array(np.linspace(0.0, 1.0, N, dtype=np.float64))
    B = np.zeros(N, dtype=np.float64)
    C = np.zeros(N, dtype=np.float64)

    expected_scale = (A * 0.5).sum()
    expected_B = A * expected_scale
    expected_C = expected_B + 1.0

    _run_gpu_and_check(
        _three_state_cpu_gpu_cpu,
        args=dict(A=A, B=B, C=C),
        symbols=dict(_N=N),
        expected=dict(B=expected_B, C=expected_C),
        expected_sync_count=1,
        rtol=1e-12,
    )


# Case 2: mixed-class single source state
@dace.program
def _mixed_class_single_state(A: dace.float64[_N], B: dace.float64[_N]):
    scratch = np.zeros((_N,), dtype=np.float64)
    for i in range(_N):
        scratch[i] = A[i] - 1.0
    for i in dace.map[0:_N]:
        B[i] = scratch[i] * 2.0


# Reproducer: AutoSingleStreamGPUScheduler: fix sync over-count + tuple-unpack + CFG boundaries (95b8a7419d)
def test_mixed_class_single_state_has_one_sync_and_matches_numpy():
    """Host-side scratch init feeds a parallel-map consumer. ``SplitStateByGPUClass``
    must lift the prefix out; expect one program-end sync (the residual sink is the
    GPU kernel state)."""
    N = 48
    A = np.array(np.linspace(2.0, 4.0, N, dtype=np.float64))
    B = np.zeros(N, dtype=np.float64)
    expected_B = (A - 1.0) * 2.0
    _run_gpu_and_check(
        _mixed_class_single_state,
        args=dict(A=A, B=B),
        symbols=dict(_N=N),
        expected=dict(B=expected_B),
        expected_sync_count=1,
    )


# Case 3: two independent parallel components feeding one host reader
@dace.program
def _two_parallel_writers_one_host_reader(A: dace.float64[_N], B: dace.float64[_N], C: dace.float64[_N]):
    X = np.empty((_N,), dtype=np.float64)
    for i in dace.map[0:_N]:
        X[i] = A[i] * 2.0
    Y = np.empty((_N,), dtype=np.float64)
    for i in dace.map[0:_N]:
        Y[i] = B[i] * 0.5
    for i in range(_N):
        C[i] = X[i] + Y[i]


# Reproducer: AutoSingleStreamGPUScheduler: fix sync over-count + tuple-unpack + CFG boundaries (95b8a7419d)
def test_two_independent_parallel_writers_one_host_reader_has_one_sync_and_matches_numpy():
    """Two parallel kernels feed a single host-side reader. Expect one stream sync
    before the host reader (the scheduler folds both kernels' flushes into one)."""
    N = 32
    A = np.array(np.linspace(0.1, 1.0, N, dtype=np.float64))
    B = np.array(np.linspace(0.5, 1.5, N, dtype=np.float64))
    C = np.zeros(N, dtype=np.float64)
    expected_C = A * 2.0 + B * 0.5
    _run_gpu_and_check(
        _two_parallel_writers_one_host_reader,
        args=dict(A=A, B=B, C=C),
        symbols=dict(_N=N),
        expected=dict(C=expected_C),
        expected_sync_count=1,
    )


# Case 4: parallel output consumed by host loop
@dace.program
def _parallel_output_consumed_by_host_loop(A: dace.float64[_N], B: dace.float64[_N], C: dace.float64[_N]):
    for i in dace.map[0:_N]:
        B[i] = A[i] + 10.0
    for i in range(_N):
        C[i] = B[i] * 0.25


# Reproducer: AutoSingleStreamGPUScheduler: fix sync over-count + tuple-unpack + CFG boundaries (95b8a7419d)
def test_parallel_output_consumed_by_host_loop_has_one_sync_and_matches_numpy():
    """A parallel kernel writes B; a subsequent host loop reads B. Expect one sync
    tasklet between the kernel state and the host loop."""
    N = 24
    A = np.array(np.linspace(0.0, 5.0, N, dtype=np.float64))
    B = np.zeros(N, dtype=np.float64)
    C = np.zeros(N, dtype=np.float64)
    expected_B = A + 10.0
    expected_C = expected_B * 0.25
    _run_gpu_and_check(
        _parallel_output_consumed_by_host_loop,
        args=dict(A=A, B=B, C=C),
        symbols=dict(_N=N),
        expected=dict(B=expected_B, C=expected_C),
        expected_sync_count=1,
    )


# Case 5: loop body alternating host init and parallel compute per iteration
@dace.program
def _per_iter_host_then_parallel_then_host(A: dace.float64[_N], B: dace.float64[_N]):
    for k in range(4):
        scratch = np.empty((_N,), dtype=np.float64)
        for i in range(_N):
            scratch[i] = A[i] + np.float64(k)
        gscratch = np.empty((_N,), dtype=np.float64)
        for i in dace.map[0:_N]:
            gscratch[i] = scratch[i] * np.float64(k + 1)
        for i in range(_N):
            B[i] = B[i] + gscratch[i]


# Reproducer: AutoSingleStreamGPUScheduler: fix sync over-count + tuple-unpack + CFG boundaries (95b8a7419d)
def test_loop_body_alternating_host_parallel_has_one_sync_and_matches_numpy():
    """Loop body does host init -> parallel kernel -> host accumulate. The sync lives
    statically *inside* the loop body (executed every iteration), so expect one sync
    tasklet -- not four."""
    N = 16
    A = np.array(np.linspace(0.0, 2.0, N, dtype=np.float64))
    B = np.zeros(N, dtype=np.float64)
    expected_B = sum((A + np.float64(k)) * np.float64(k + 1) for k in range(4))
    _run_gpu_and_check(
        _per_iter_host_then_parallel_then_host,
        args=dict(A=A, B=B),
        symbols=dict(_N=N),
        expected=dict(B=expected_B),
        expected_sync_count=1,
    )


if __name__ == "__main__":
    test_three_state_cpu_gpu_cpu_chain_has_one_sync_and_matches_numpy()
    test_mixed_class_single_state_has_one_sync_and_matches_numpy()
    test_two_independent_parallel_writers_one_host_reader_has_one_sync_and_matches_numpy()
    test_parallel_output_consumed_by_host_loop_has_one_sync_and_matches_numpy()
    test_loop_body_alternating_host_parallel_has_one_sync_and_matches_numpy()
