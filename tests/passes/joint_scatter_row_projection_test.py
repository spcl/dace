# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Guard-key projection of a parallel axis that also feeds the indirect index: one key row per value.

``A[k, idx[k, i]] = B[k, i]`` under a parallel ``k``: dimension 0 is injective along ``k``, so two
values of ``k`` never meet, but ``k`` also picks the row of ``idx``, so two ``i`` of one ``k`` may
(``idx[1, :] = [0, 0]``). The key drops dimension 0 and keeps ``k`` as its row axis: ``idx[k, i]``
is checked for duplicates within each ``k``, with one ``M``-slot marker per thread, not a ``K * M``
table. Rows that permute the same values pass, a repeat inside a row takes the fallback (``k``
parallel, ``i`` sequential), on the GPU too, where the check is one hash table keyed by row and value.
"""

import contextlib
import ctypes

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.libraries.sort.nodes.scatter_conflict_check import ScatterConflictCheck
from dace.transformation.passes.canonicalize.pipeline import canonicalize

K, M, N = (dace.symbol(s, dtype=dace.int64) for s in ("K", "M", "N"))

COLLIDING = np.array([[0, 1], [0, 0]], dtype=np.int64)
PERMUTED = np.array([[0, 1], [1, 0]], dtype=np.int64)
VALUES = np.array([[1.0, 2.0], [3.0, 4.0]])


@dace.program
def row_scatter(A: dace.float64[K, N], idx: dace.int64[K, N], B: dace.float64[K, N]):
    for k in range(K):
        for i in range(N):
            A[k, idx[k, i]] = B[k, i]


@dace.program
def wide_row_scatter(A: dace.float64[K, M], idx: dace.int64[K, N], B: dace.float64[K, N]):
    for k in range(K):
        for i in range(N):
            A[k, idx[k, i]] = B[k, i]


def sequential(idx: np.ndarray, b: np.ndarray, width: int) -> np.ndarray:
    ref = np.zeros((idx.shape[0], width))
    for k in range(idx.shape[0]):
        for i in range(idx.shape[1]):
            ref[k, idx[k, i]] = b[k, i]
    return ref


@contextlib.contextmanager
def openmp_threads(count: int):
    """Run with a team of ``count`` threads: with one thread a guard takes its sequential branch without a check."""
    runtime = ctypes.CDLL("libgomp.so.1")
    before = runtime.omp_get_max_threads()
    runtime.omp_set_num_threads(count)
    try:
        yield
    finally:
        runtime.omp_set_num_threads(before)


def one_array(sdfg: dace.SDFG, prefix: str) -> str:
    (name,) = [name for name in sdfg.arrays if name.startswith(prefix)]
    return name


def guarded(program, target: str) -> dace.SDFG:
    sdfg = program.to_sdfg()
    sdfg.name = f"{program.name}_{target}"
    canonicalize(sdfg, target=target, validate=True)
    return sdfg


def expose_guard_flag(sdfg: dace.SDFG) -> str:
    """Make the check's flag an output argument, so a test sees which branch the dispatch takes."""
    count = one_array(sdfg, "_scatter_guard_count_")
    sdfg.arrays[count] = dace.data.Array(dace.int64, [1])
    for edge in sdfg.all_interstate_edges(recursive=True):
        for sym, value in edge.data.assignments.items():
            if value == count:
                edge.data.assignments[sym] = f"{count}[0]"
    return count


def checks(sdfg: dace.SDFG) -> list[ScatterConflictCheck]:
    return [n for n, state in sdfg.all_nodes_recursive() if isinstance(n, ScatterConflictCheck)]


def test_the_row_axis_leaves_the_key_and_marks_its_rows():
    sdfg = guarded(row_scatter, "cpu")
    (key_extent,) = sdfg.arrays[one_array(sdfg, "_scatter_joint_key_A")].shape
    (owner_extent,) = sdfg.arrays[one_array(sdfg, "_scatter_guard_owner_")].shape
    (check,) = checks(sdfg)
    assert symbolic.simplify(key_extent - K * N) == 0
    assert symbolic.simplify(owner_extent - N) == 0, f"owner sized {owner_extent}, not one row's domain"
    assert symbolic.simplify(check.rows - K) == 0


@pytest.mark.parametrize("colliding", [True, False])
def test_row_scatter_on_cpu_dispatches_on_a_repeat_within_a_row(colliding: bool):
    sdfg = guarded(row_scatter, "cpu")
    count = expose_guard_flag(sdfg)
    idx = COLLIDING if colliding else PERMUTED
    a = np.zeros((2, 2))
    flag = np.full(1, -1, dtype=np.int64)
    with openmp_threads(2):
        sdfg(A=a, idx=idx, B=VALUES, K=2, N=2, **{count: flag})
    assert np.array_equal(a, sequential(idx, VALUES, 2))
    assert flag[0] == int(colliding)


def test_marker_memory_is_one_row_domain_not_the_whole_table():
    sdfg = guarded(wide_row_scatter, "cpu")
    (owner_extent,) = sdfg.arrays[one_array(sdfg, "_scatter_guard_owner_")].shape
    assert symbolic.simplify(owner_extent - M) == 0, f"owner sized {owner_extent}, not M"
    count = expose_guard_flag(sdfg)
    rng = np.random.default_rng(3)
    k, m, n = 6, 1000, 5
    picked = rng.choice(m, size=n, replace=False)
    idx = np.stack([rng.permutation(picked) for row in range(k)]).astype(np.int64)
    b = rng.random((k, n))
    a = np.zeros((k, m))
    flag = np.full(1, -1, dtype=np.int64)
    with openmp_threads(2):
        sdfg(A=a, idx=idx, B=b, K=k, M=m, N=n, **{count: flag})
    assert np.array_equal(a, sequential(idx, b, m))
    assert flag[0] == 0


def row_check_sdfg(implementation: str) -> dace.SDFG:
    sdfg = dace.SDFG(f"row_check_{implementation}")
    for size in (K, N):
        sdfg.add_symbol(size.name, dace.int64)
    sdfg.add_array("idx", [K * N], dace.int64)
    sdfg.add_array("count", [1], dace.int64)
    sdfg.add_array("owner", [M], dace.int64, transient=True)
    state = sdfg.add_state()
    node = ScatterConflictCheck("check", rows=K, exact=True)
    node.implementation = implementation
    node.add_out_connector(ScatterConflictCheck.SCRATCH_CONNECTOR_NAME)
    state.add_edge(
        state.add_read("idx"), None, node, ScatterConflictCheck.INPUT_CONNECTOR_NAME, dace.Memlet("idx[0:K*N]")
    )
    state.add_edge(
        node, ScatterConflictCheck.OUTPUT_CONNECTOR_NAME, state.add_write("count"), None, dace.Memlet("count[0]")
    )
    state.add_edge(
        node, ScatterConflictCheck.SCRATCH_CONNECTOR_NAME, state.add_write("owner"), None, dace.Memlet("owner[0:M]")
    )
    return sdfg


@pytest.mark.parametrize("implementation", ["pure", "CPU"])
def test_the_row_check_flags_only_a_repeat_within_a_row(implementation: str):
    sdfg = row_check_sdfg(implementation)
    for idx, expected in ((PERMUTED, 0), (COLLIDING, 1), (np.array([[0, 1], [2, 2]]), 1)):
        count = np.full(1, -1, dtype=np.int64)
        sdfg(idx=idx.ravel().astype(np.int64), count=count, K=2, N=2, M=3)
        assert count[0] == expected, f"{implementation} on {idx.tolist()}"


# Reproducer (never remove): on the GPU the per-row (projected) injectivity check was missing and the inner loop stayed
# sequential with no check (70bfb416ee), though the paper describes the check without a target limit (camera-ready
# item 7, notes/TODO.md sec. 3)
@pytest.mark.gpu
@pytest.mark.parametrize("colliding", [True, False])
def test_row_scatter_on_gpu_checks_each_row(colliding: bool):
    import cupy as cp  # Optional dependency: GPU tests only

    from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu

    sdfg = guarded(row_scatter, "gpu")
    (check,) = checks(sdfg)
    assert symbolic.simplify(check.rows - K) == 0, "the GPU checks the key row by row"
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    idx = COLLIDING if colliding else PERMUTED
    a = cp.zeros((2, 2))
    sdfg(A=a, idx=cp.asarray(idx), B=cp.asarray(VALUES), K=2, N=2)
    assert np.array_equal(cp.asnumpy(a), sequential(idx, VALUES, 2))


if __name__ == "__main__":
    test_the_row_axis_leaves_the_key_and_marks_its_rows()
    test_row_scatter_on_cpu_dispatches_on_a_repeat_within_a_row(True)
    test_row_scatter_on_cpu_dispatches_on_a_repeat_within_a_row(False)
    test_marker_memory_is_one_row_domain_not_the_whole_table()
    test_the_row_check_flags_only_a_repeat_within_a_row("pure")
    test_the_row_check_flags_only_a_repeat_within_a_row("CPU")
    test_row_scatter_on_gpu_checks_each_row(True)
    test_row_scatter_on_gpu_checks_each_row(False)
