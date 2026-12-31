# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests the greedy subgraph and stencil fusion passes."""

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.transformation.auto.auto_optimize import greedy_fuse
from dace.transformation.auto.fusion import StencilFusion
from dace.transformation.auto.pipeline import AutoOptimizePass

N, M = (dace.symbol(s) for s in ("N", "M"))


@dace.program
def stencil_1d(A: dace.float64[N], B: dace.float64[N]):
    tmp = np.ndarray(shape=[N], dtype=dace.float64)

    @dace.map
    def first(i: _[1 : N - 1]):
        a << A[i - 1 : i + 2]
        o >> tmp[i]
        o = a[0] + 2 * a[1] + 3 * a[2]

    @dace.map
    def second(i: _[2 : N - 2]):
        a << tmp[i - 1 : i + 2]
        o >> B[i]
        o = a[0] - 2 * a[1] + a[2]


@dace.program
def stencil_2d(A: dace.float64[N, M], B: dace.float64[N, M]):
    tmp = np.ndarray(shape=[N, M], dtype=dace.float64)

    @dace.map
    def first(i: _[1 : N - 1], j: _[1 : M - 1]):
        a << A[i - 1 : i + 2, j - 1 : j + 2]
        o >> tmp[i, j]
        o = a[0, 1] + 2 * a[1, 0] + 3 * a[2, 1] - a[1, 2]

    @dace.map
    def second(i: _[2 : N - 2], j: _[2 : M - 2]):
        a << tmp[i - 1 : i + 2, j - 1 : j + 2]
        o >> B[i, j]
        o = a[0, 1] - 2 * a[2, 1] + a[1, 2] + a[1, 0]


@dace.program
def stencil_in_branch(A: dace.float64[N], B: dace.float64[N], flag: dace.int64):
    if flag > 0:
        tmp = np.ndarray(shape=[N], dtype=dace.float64)

        @dace.map
        def first(i: _[1 : N - 1]):
            a << A[i - 1 : i + 2]
            o >> tmp[i]
            o = a[0] + 2 * a[1] + 3 * a[2]

        @dace.map
        def second(i: _[2 : N - 2]):
            a << tmp[i - 1 : i + 2]
            o >> B[i]
            o = a[0] - 2 * a[1] + a[2]


def _tasklets(sdfg: dace.SDFG) -> int:
    return sum(isinstance(n, nodes.Tasklet) for n, _ in sdfg.all_nodes_recursive())


# In both stencils, a tile of the first map covers three iterations in each dimension
@pytest.mark.parametrize("program, shape, copies", [(stencil_1d, (30,), 3), (stencil_2d, (30, 40), 9)])
def test_stencil_unrolling(program, shape, copies):
    """Stencil tiles are unrolled when fusing for the GPU. The generated code runs on the CPU here."""
    A = np.random.rand(*shape)
    symbols = dict(zip(("N", "M"), shape))
    results = []
    for device, expected_tasklets in ((None, 2), (dace.DeviceType.CPU, 2), (dace.DeviceType.GPU, copies + 1)):
        sdfg = program.to_sdfg(simplify=True)
        sdfg.name = f"{program.name}_unrolling_{device.name if device else 'reference'}"
        if device is not None:
            greedy_fuse(sdfg, validate_all=True, device=device, recursive=False, stencil=True)
            # The intermediate data is reduced to the size of a tile
            assert not set(map(str, sdfg.arrays["tmp"].total_size.free_symbols)) & {"N", "M"}
        assert _tasklets(sdfg) == expected_tasklets
        B = np.zeros(shape)
        sdfg(A=A, B=B, **symbols)
        results.append(B)
    assert np.allclose(results[0], results[1])
    assert np.allclose(results[0], results[2])


def test_fusion_in_branch():
    """Maps in conditional branches are fused as well."""
    A = np.random.rand(30)
    results = []
    for fuse in (False, True):
        sdfg = stencil_in_branch.to_sdfg(simplify=True)
        sdfg.name = f"stencil_in_branch_{fuse}"
        if fuse:
            greedy_fuse(sdfg, validate_all=True, recursive=False, stencil=True)
        toplevel_maps = [
            n for s in sdfg.states() for n in s.nodes() if isinstance(n, nodes.MapEntry) and s.entry_node(n) is None
        ]
        assert len(toplevel_maps) == (1 if fuse else 2)
        B = np.zeros(30)
        sdfg(A=A, B=B, flag=0, N=30)
        assert np.all(B == 0)
        sdfg(A=A, B=B, flag=1, N=30)
        results.append(B)
    assert np.allclose(results[0], results[1])


def test_pipeline_unrolls_stencils_on_gpu():
    for device, unroll in ((dace.DeviceType.CPU, False), (dace.DeviceType.GPU, True)):
        fusion = next(p for p in AutoOptimizePass(device=device).passes if isinstance(p, StencilFusion))
        assert fusion.unroll_loops == unroll


if __name__ == "__main__":
    test_stencil_unrolling(stencil_1d, (30,), 3)
    test_stencil_unrolling(stencil_2d, (30, 40), 9)
    test_fusion_in_branch()
    test_pipeline_unrolls_stencils_on_gpu()
