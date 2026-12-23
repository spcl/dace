# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What ``canonicalize`` + ``finalize_for_target`` leaves behind on ``ext_war_unit``.

``ext_war_unit`` (``a[i] = a[i+1] + b[i]``) carries a genuine distance-1 write-after-read
anti-dependence. ``chunk_anti_dependence.py`` (cpu_specialization) resolves it by running
chunks in parallel and each chunk's interior in order; the two Sequential MAPS left over are
its single-iteration seam/prologue points -- there is no loop to extract from a domain of one.
A chunk's seam point runs behind its interior in the same parallel map: it touches that chunk and the seam buffer only.
"""

import ctypes

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.dtypes import ScheduleType
from dace.sdfg import nodes as nd
from dace.transformation.helpers import get_parent_map_and_loop_scopes
from dace.transformation.passes.canonicalize import pipeline as cp
from dace.transformation.passes.finalize import finalize


def canonicalized_for_cpu(sdfg: dace.SDFG) -> dace.SDFG:
    """The production CPU recipe: ``canonicalize`` then ``finalize_for_target``, in place."""
    cp.canonicalize(sdfg, target="cpu")
    finalize.finalize_for_target(sdfg, "cpu")
    return sdfg


def maps_with_schedule(sdfg: dace.SDFG, schedule: dace.ScheduleType) -> list[tuple[nd.MapEntry, object]]:
    """``[(MapEntry, owning SDFGState)]`` for every map of ``schedule`` anywhere in ``sdfg``."""
    return [
        (n, state)
        for n, state in sdfg.all_nodes_recursive()
        if isinstance(n, nd.MapEntry) and n.map.schedule == schedule
    ]


# #
# ext_war_unit: a[i] = a[i+1] + b[i] -- a real distance-1 WAR, resolved by chunking.             #
# #

WAR_LEN_1D = dace.symbol("LEN_1D", dtype=dace.int64, positive=True)


@dace.program
def ext_war_unit(a: dace.float64[WAR_LEN_1D], b: dace.float64[WAR_LEN_1D]):
    for i in range(WAR_LEN_1D - 1):
        a[i] = a[i + 1] + b[i]


def reference_ext_war_unit(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = a.copy()
    for i in range(a.shape[0] - 1):
        out[i] = out[i + 1] + b[i]
    return out


def test_ext_war_unit_sequential_seams_and_multi_chunk_values():
    """The two Sequential maps left by ``chunk_anti_dependence`` are provably single-iteration
    seams (one nested in the chunk-parallel map, one prologue), and multi-chunk execution
    reproduces in-order semantics across chunk boundaries."""
    sdfg = canonicalized_for_cpu(ext_war_unit.to_sdfg(simplify=False))
    seq_maps = maps_with_schedule(sdfg, ScheduleType.Sequential)
    par_maps = maps_with_schedule(sdfg, ScheduleType.CPU_Multicore)
    assert len(seq_maps) == 2, f"expected exactly 2 boundary seam maps, got {len(seq_maps)}"
    assert len(par_maps) == 1, f"interior and seam point of a chunk share one parallel map, got {len(par_maps)}"

    for map_entry, _state in seq_maps:
        size = map_entry.map.range.num_elements()
        for n in (2, 3, 4096, 4097, 8192, 4096 * 3 + 137):
            assert symbolic.evaluate(size, {"LEN_1D": n}) == 1, (
                f"seam map {map_entry.map.label} must be exactly one iteration at LEN_1D={n}, got {size}"
            )

    nested = [get_parent_map_and_loop_scopes(sdfg, n, s) for n, s in seq_maps]
    assert sum(1 for scopes in nested if scopes) == 1, (
        "exactly one seam map must be nested inside the chunk-parallel map"
    )

    rng = np.random.default_rng(10)
    program = sdfg.compile()
    runtime = ctypes.CDLL("libgomp.so.1")
    before = runtime.omp_get_max_threads()
    try:
        # The team size is the number of chunks
        for threads in (1, 2, 4, 7):
            runtime.omp_set_num_threads(threads)
            for n in (2, 5, 4096 * 3 + 137):
                a, b = rng.random(n), rng.random(n)
                expected = reference_ext_war_unit(a, b)
                got = a.copy()
                program(a=got, b=b.copy(), LEN_1D=n)
                assert np.array_equal(got, expected), (
                    f"the WAR chunk/seam rewrite must reproduce in-order semantics ({threads} chunks, LEN_1D={n})"
                )
    finally:
        runtime.omp_set_num_threads(before)


if __name__ == "__main__":
    pytest.main([__file__])
