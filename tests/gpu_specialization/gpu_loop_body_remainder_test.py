# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""AutoSpecializeKernels leaves a kernel with an inner loop scalar when its tiled extent is not divisible."""

import dace
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import offload_to_gpu
from dace.transformation.passes.gpu_specialization.auto_specialize_kernels import AutoSpecializeKernels

N = dace.symbol("N", dtype=dace.int64, positive=True)


def make_carried_loop_kernel(extent):
    """Outer parallel columns with an inner sequential carried loop over rows (like TSVC s235/s2233)."""

    @dace.program
    def carried_recurrence(aa: dace.float64[extent, extent], cc: dace.float64[extent, extent]):
        for i in dace.map[0:extent]:
            for j in range(1, extent):
                aa[j, i] = aa[j - 1, i] + cc[j, i]

    sdfg = carried_recurrence.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    return sdfg


def kernel_steps(sdfg: dace.SDFG) -> list[int]:
    return [
        int(node.map.range[-1][2])
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Device
    ]


def test_auto_specialize_leaves_inner_loop_with_symbolic_extent_scalar():
    """Symbolic (potentially odd) extent: branched remainder would duplicate the inner loop in the last warp."""
    sdfg = make_carried_loop_kernel(N)
    report = AutoSpecializeKernels().apply_pass(sdfg, {})
    sdfg.validate()
    assert kernel_steps(sdfg) == [1]
    assert report and all("loop" in reason and "divisible" in reason for reason in report.values()), report


def test_auto_specialize_leaves_inner_loop_with_odd_extent_scalar():
    """Explicit odd extent also needs a remainder branch around the inner loop and stays scalar."""
    sdfg = make_carried_loop_kernel(65)
    report = AutoSpecializeKernels().apply_pass(sdfg, {})
    sdfg.validate()
    assert kernel_steps(sdfg) == [1]
    assert report and all("loop" in reason and "divisible" in reason for reason in report.values()), report


def test_auto_specialize_still_vectorizes_inner_loop_when_extent_is_divisible():
    """Divisible constant extent needs no remainder branch, so vectorizing the inner loop stays allowed."""
    sdfg = make_carried_loop_kernel(64)
    report = AutoSpecializeKernels().apply_pass(sdfg, {})
    sdfg.validate()
    assert kernel_steps(sdfg) == [2]
    assert report and list(report.values()) == ["vectorized, 2 elements per thread"], report


if __name__ == "__main__":
    test_auto_specialize_leaves_inner_loop_with_symbolic_extent_scalar()
    test_auto_specialize_leaves_inner_loop_with_odd_extent_scalar()
    test_auto_specialize_still_vectorizes_inner_loop_when_extent_is_divisible()
