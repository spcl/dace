# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Sync counts of :class:`InsertHostWaits` on small host/GPU programs, checked against numpy."""

import numpy as np
import pytest

import dace
from tests.utils import gpu_stream_sdfg, stream_syncs

pytestmark = [pytest.mark.gpu, pytest.mark.new_gpu_codegen_only]

N_SYM = dace.symbol("N_SYM", dtype=dace.int64)


def count_stream_syncs(sdfg: dace.SDFG) -> int:
    return sum(len(stream_syncs(state)) for nsdfg in sdfg.all_sdfgs_recursive() for state in nsdfg.states())


def run_gpu_and_check(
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


# A loop body alternating host init and parallel compute per iteration
@dace.program
def per_iter_host_then_parallel_then_host(A: dace.float64[N_SYM], B: dace.float64[N_SYM]):
    for k in range(4):
        scratch = np.empty((N_SYM,), dtype=np.float64)
        for i in range(N_SYM):
            scratch[i] = A[i] + np.float64(k)
        gscratch = np.empty((N_SYM,), dtype=np.float64)
        for i in dace.map[0:N_SYM]:
            gscratch[i] = scratch[i] * np.float64(k + 1)
        for i in range(N_SYM):
            B[i] = B[i] + gscratch[i]


def test_loop_body_alternating_host_parallel_has_one_sync_and_matches_numpy():
    """Loop body does host init -> parallel kernel -> host accumulate. The sync lives
    statically *inside* the loop body (executed every iteration), so expect one sync
    tasklet -- not four."""
    N = 16
    A = np.array(np.linspace(0.0, 2.0, N, dtype=np.float64))
    B = np.zeros(N, dtype=np.float64)
    expected_B = sum((A + np.float64(k)) * np.float64(k + 1) for k in range(4))
    run_gpu_and_check(
        per_iter_host_then_parallel_then_host,
        args=dict(A=A, B=B),
        symbols=dict(N_SYM=N),
        expected=dict(B=expected_B),
        expected_sync_count=1,
    )


if __name__ == "__main__":
    test_loop_body_alternating_host_parallel_has_one_sync_and_matches_numpy()
