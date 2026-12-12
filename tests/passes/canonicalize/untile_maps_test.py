# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Unit tests for :class:`UntileMaps`: a Map nest tiled by hand is one Map over the points of the whole tiles."""

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.untile_loops import UntileMaps

N = dace.symbol("N")


def map_entries(sdfg: dace.SDFG) -> list[nodes.MapEntry]:
    return [n for n, owner in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]


@dace.program
def tiled_by_counter(a: dace.float64[N], b: dace.float64[N]):
    for t in dace.map[0 : N // 4]:
        for p in dace.map[0:4]:
            b[4 * t + p] = 2 * a[4 * t + p]


@pytest.mark.parametrize("collapse", [False, True], ids=["nested", "collapsed"])
def test_untile_scaled_tile_counter(collapse: bool) -> None:
    """A tile counter ``t`` with unit step over ``[0, N // 4)`` and a point ``p`` in ``[0, 4)`` read as ``4 * t + p``,
    in two nested Maps or collapsed into one: one Map over the points of the whole tiles."""
    sdfg = tiled_by_counter.to_sdfg(simplify=True)
    if collapse:
        from dace.transformation.dataflow import MapCollapse

        assert sdfg.apply_transformations(MapCollapse) == 1
    assert UntileMaps().apply_pass(sdfg, {}) == 1
    (entry,) = map_entries(sdfg)
    assert str(entry.map.range.ranges[0][1]) == "4*int_floor(N, 4) - 1"
    a = np.random.default_rng(1).random(11)
    b = np.zeros(11)
    sdfg(a=a, b=b, N=11)
    np.testing.assert_allclose(b[:8], 2 * a[:8])
    assert not b[8:].any()


@dace.program
def records_of_three(a: dace.float64[3 * N], b: dace.float64[3 * N]):
    for atom in dace.map[0:N]:
        for c in dace.map[0:3]:
            b[3 * atom + c] = 2 * a[3 * atom + c]


@pytest.mark.parametrize("collapse", [False, True], ids=["nested", "collapsed"])
def test_records_are_no_tiles(collapse: bool) -> None:
    """A Map over records of three fields read as ``3 * atom + c`` counts no whole tiles (``N``, not ``M // 3``),
    so it keeps both dimensions, nested or collapsed into one Map."""
    sdfg = records_of_three.to_sdfg(simplify=True)
    if collapse:
        from dace.transformation.dataflow import MapCollapse

        assert sdfg.apply_transformations(MapCollapse) == 1
    assert UntileMaps().apply_pass(sdfg, {}) is None


if __name__ == "__main__":
    test_untile_scaled_tile_counter(False)
    test_untile_scaled_tile_counter(True)
    test_records_are_no_tiles(False)
    test_records_are_no_tiles(True)
