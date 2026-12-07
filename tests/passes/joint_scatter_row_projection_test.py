# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Guard-key projection keeps a crossed axis that also feeds the indirect index.

``A[k, idx[k, i]] = B[k, i]``: dimension 0 is injective along ``k``, but ``k`` also selects the row
of ``idx``, so two ``i`` of one ``k`` may still hit one slot (``idx[1, :] = [0, 0]``). Projecting
``k`` out of the uniqueness key would accept that input. The key must stay ``k * N + idx[k, i]``,
i.e. per-row uniqueness, and a colliding row must run the sequential loop (last writer wins).
"""

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.transformation.passes.canonicalize import canonicalize

K, N = (dace.symbol(s, dtype=dace.int64) for s in ("K", "N"))

COLLIDING = np.array([[0, 1], [0, 0]], dtype=np.int64)
DISTINCT = np.array([[1, 0], [0, 1]], dtype=np.int64)


@dace.program
def row_scatter(A: dace.float64[K, N], idx: dace.int64[K, N], B: dace.float64[K, N]):
    for k in range(K):
        for i in range(N):
            A[k, idx[k, i]] = B[k, i]


def sequential(idx: np.ndarray, b: np.ndarray) -> np.ndarray:
    ref = np.zeros_like(b)
    for k in range(idx.shape[0]):
        for i in range(idx.shape[1]):
            ref[k, idx[k, i]] = b[k, i]
    return ref


def guarded(target: str) -> tuple[dace.SDFG, str]:
    sdfg = row_scatter.to_sdfg()
    sdfg.name = f"row_scatter_{target}"
    canonicalize(sdfg, target=target, validate=True)
    keys = [name for name in sdfg.arrays if name.startswith("_scatter_joint_key_A")]
    counts = [name for name in sdfg.arrays if name.startswith("_scatter_guard_count__scatter_joint_key_A")]
    assert len(keys) == 1 and len(counts) == 1
    return sdfg, keys[0]


def test_row_axis_stays_in_the_key():
    sdfg, key = guarded("cpu")
    (extent,) = sdfg.arrays[key].shape
    assert symbolic.simplify(extent - K * N) == 0, f"k was projected out: key extent {extent}"


@pytest.mark.parametrize("colliding", [True, False])
def test_row_scatter_matches_sequential_on_cpu(colliding: bool):
    sdfg, key = guarded("cpu")
    # Read the uniqueness key back: a collision must show as a repeated key, not as a lucky result.
    sdfg.arrays[key].transient = False
    idx = COLLIDING if colliding else DISTINCT
    b = np.array([[1.0, 2.0], [3.0, 4.0]])
    a = np.zeros((2, 2))
    keys = np.full(4, -1, dtype=np.int64)
    sdfg(A=a, idx=idx, B=b, K=2, N=2, **{key: keys})
    assert np.array_equal(a, sequential(idx, b))
    assert sorted(keys.tolist()) == sorted((np.arange(2)[:, None] * 2 + idx).ravel().tolist())
    assert (len(set(keys.tolist())) < keys.size) == colliding


@pytest.mark.gpu
@pytest.mark.parametrize("colliding", [True, False])
def test_row_scatter_matches_sequential_on_gpu(colliding: bool):
    import cupy as cp  # Optional dependency: GPU tests only

    from dace.transformation.passes.canonicalize.finalize import finalize_for_target, offload_to_gpu

    sdfg, key = guarded("gpu")
    (extent,) = sdfg.arrays[key].shape
    assert symbolic.simplify(extent - K * N) == 0
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    idx = COLLIDING if colliding else DISTINCT
    b = np.array([[1.0, 2.0], [3.0, 4.0]])
    a = cp.zeros((2, 2))
    sdfg(A=a, idx=cp.asarray(idx), B=cp.asarray(b), K=2, N=2)
    assert np.array_equal(cp.asnumpy(a), sequential(idx, b))


if __name__ == "__main__":
    test_row_axis_stays_in_the_key()
    test_row_scatter_matches_sequential_on_cpu(True)
    test_row_scatter_matches_sequential_on_cpu(False)
    test_row_scatter_matches_sequential_on_gpu(True)
    test_row_scatter_matches_sequential_on_gpu(False)
