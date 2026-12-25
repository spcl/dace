# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A loop one GPU thread runs over two independent scans becomes two loops; one whose parts share an array stays."""

import numpy as np
import pytest

import dace
from dace.dtypes import GPU_SCHEDULES
from dace.sdfg.nodes import MapEntry
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu

N, M, K = (dace.symbol(name, dtype=dace.int64, positive=True) for name in "NMK")


@dace.program
def two_scans(a: dace.float64[N, M, K], b: dace.float64[N, M, K], x: dace.float64[N, M, K], y: dace.float64[N, M, K]):
    for i in dace.map[0:N]:
        for j in dace.map[0:M]:
            for k in range(1, K):
                x[i, j, k] = max(x[i, j, k - 1], a[i, j, k])
                y[i, j, k] = max(y[i, j, k - 1], b[i, j, k])


@dace.program
def two_scans_of_one_array(a: dace.float64[N, M, K], x: dace.float64[N, M, K], y: dace.float64[N, M, K]):
    for i in dace.map[0:N]:
        for j in dace.map[0:M]:
            for k in range(1, K):
                x[i, j, k] = max(x[i, j, k - 1], a[i, j, k])
                y[i, j, k] = min(y[i, j, k - 1], a[i, j, k])


def on_gpu(program) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    return finalize_for_target(sdfg, "gpu")


@pytest.mark.parametrize("program, loops", [(two_scans, 2), (two_scans_of_one_array, 1)])
def test_independent_scans_of_a_thread_run_one_after_the_other(program, loops: int) -> None:
    """max_filter's joined block scans took 1.4 times as long as apart."""
    sdfg = on_gpu(program)
    assert sum(isinstance(r, LoopRegion) for r in sdfg.all_control_flow_regions(recursive=True)) == loops
    entries = [node for node, state in sdfg.all_nodes_recursive() if isinstance(node, MapEntry)]
    kernels = [entry.map for entry in entries if entry.map.schedule in GPU_SCHEDULES]
    assert [len(kernel.params) for kernel in kernels] == [2, 2], (
        "a kernel and its thread block, over both parallel axes"
    )


@pytest.mark.gpu
def test_the_split_scans_are_right() -> None:
    import cupy

    a, b, x, y = np.random.default_rng(0).random((4, 5, 6, 7))
    expected = [np.maximum.accumulate(np.concatenate([o[..., :1], s[..., 1:]], -1), -1) for o, s in ((x, a), (y, b))]
    on_device = [cupy.asarray(value) for value in (a, b, x, y)]
    on_gpu(two_scans)(**dict(zip("abxy", on_device)), N=5, M=6, K=7)
    for got, want in zip(on_device[2:], expected):
        np.testing.assert_array_equal(got.get(), want)


if __name__ == "__main__":
    test_independent_scans_of_a_thread_run_one_after_the_other(two_scans, 2)
    test_independent_scans_of_a_thread_run_one_after_the_other(two_scans_of_one_array, 1)
