# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests that transformations recognize the loops that the frontend creates."""

import numpy as np

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate import LoopToMap


def _parallelize(program) -> tuple[dace.SDFG, int]:
    """Converts all parallel loops of a program, and returns the SDFG and the number of remaining loops."""
    sdfg = program.to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(LoopToMap)
    return sdfg, sum(isinstance(region, LoopRegion) for region in sdfg.all_control_flow_regions(recursive=True))


def test_nested_loops_become_maps():

    @dace.program
    def scaled(a: dace.float64[20, 30], b: dace.float64[20]):
        for i in range(20):
            for j in range(1, 30):
                a[i, j] = b[i] * a[i, j]

    sdfg, loops = _parallelize(scaled)
    assert loops == 0
    a, b = np.random.rand(20, 30), np.random.rand(20)
    expected = a.copy()
    expected[:, 1:] *= b[:, None]
    sdfg(a=a, b=b)
    assert np.allclose(a, expected)


def test_symbolic_bounds_become_maps():
    N = dace.symbol("N", dtype=dace.int64)

    @dace.program
    def shifted(a: dace.float64[N], b: dace.float64[N]):
        for i in range(N - 1):
            a[i] = b[i + 1]

    assert _parallelize(shifted)[1] == 0


def test_dependent_loop_stays():

    @dace.program
    def dependent(a: dace.float64[20]):
        for i in range(1, 20):
            a[i] = a[i - 1] * 2

    sdfg, loops = _parallelize(dependent)
    assert loops == 1
    a = np.ones(20)
    sdfg(a=a)
    assert np.allclose(a, 2.0 ** np.arange(20))


if __name__ == "__main__":
    test_nested_loops_become_maps()
    test_symbolic_bounds_become_maps()
    test_dependent_loop_stays()
