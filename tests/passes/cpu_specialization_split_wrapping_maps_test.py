# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``SplitWrappingMaps``: the few iterations whose index wraps around leave the map, the rest runs without a modulo."""

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization.split_wrapping_maps import SplitWrappingMaps
from dace.transformation.passes.finalize.finalize import finalize_for_target

N = dace.symbol("N", dtype=dace.int64, positive=True)
K = dace.symbol("K", dtype=dace.int64, positive=True)


@dace.program
def write_ahead(a: dace.float64[N], b: dace.float64[N]):
    for i in range(N):
        a[(i + 1) % N] = b[i]


@dace.program
def write_behind(a: dace.float64[N], b: dace.float64[N]):
    for i in range(N):
        a[(i - 3) % N] = b[i] * 2.0


@dace.program
def write_behind_plus_size(a: dace.float64[N], b: dace.float64[N]):
    for i in range(N):
        a[(i + N - 1) % N] = b[i]


@dace.program
def read_both_neighbours(a: dace.float64[N], b: dace.float64[N]):
    for i in range(N):
        a[i] = b[(i - 1) % N] + 2.0 * b[(i + 1) % N]


@dace.program
def write_symbolic_shift(a: dace.float64[N], b: dace.float64[N]):
    for i in range(N):
        a[(i + K) % N] = b[i]


@dace.program
def read_every_third(a: dace.float64[N], b: dace.float64[N]):
    for i in range(N):
        a[i] = b[i % 3]


REFERENCE = {
    write_ahead: lambda b: np.roll(b, 1),
    write_behind: lambda b: np.roll(b * 2.0, -3),
    write_behind_plus_size: lambda b: np.roll(b, -1),
    read_both_neighbours: lambda b: np.roll(b, 1) + 2.0 * np.roll(b, -1),
    write_symbolic_shift: lambda b: np.roll(b, 2),
    read_every_third: lambda b: b[np.arange(b.size) % 3],
}


# Reproducer: 390f8698a6 left the modulo in the one map, 1.22x of the time of two loops on one thread
@pytest.mark.parametrize(
    "program, parts",
    [(write_ahead, 2), (write_behind, 2), (write_behind_plus_size, 2), (read_both_neighbours, 3)],
)
def test_the_long_map_has_no_modulo(program, parts):
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu")
    (state,) = {parent for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)}
    maps = [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]
    assert len(maps) == parts
    (long,) = [n for n in maps if n.map.schedule == dace.ScheduleType.CPU_Multicore]
    subsets = [str(e.data.subset) for e in state.scope_subgraph(long).edges()]
    assert not any("mod" in subset.lower() or "%" in subset for subset in subsets), subsets
    for size in (1, 2, 3, 5, 300):
        b = np.arange(size, dtype=np.float64) + 0.5
        a = np.full(size, -1.0)
        sdfg(a=a, b=b.copy(), N=size)
        np.testing.assert_array_equal(a, REFERENCE[program](b))


@pytest.mark.parametrize("program", [write_symbolic_shift, read_every_third])
def test_a_map_that_wraps_anywhere_stays_whole(program):
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    before = sum(isinstance(n, nodes.MapEntry) for n, parent in sdfg.all_nodes_recursive())
    assert before and SplitWrappingMaps().apply_pass(sdfg, {}) is None
    finalize_for_target(sdfg, "cpu")
    b = np.arange(300, dtype=np.float64) + 0.5
    a = np.full(300, -1.0)
    symbols = {"K": 2} if program is write_symbolic_shift else {}
    sdfg(a=a, b=b.copy(), N=300, **symbols)
    np.testing.assert_array_equal(a, REFERENCE[program](b))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
