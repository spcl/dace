# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A rewrite of a loop header keeps the ``/`` between integers that the generated code computes: a truncation."""

import numpy as np
import pytest

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.offset_loop_and_maps import OffsetLoopsAndMaps

# ceil(n / 256) as dace-fortran writes it
BOUND = "i < (n + 255) / 256 + 1"


def counted_loop(name: str, condition: str) -> tuple[dace.SDFG, LoopRegion]:
    """``A[i] = i`` for ``i`` from 1 while ``condition`` holds."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_array("A", [8], dace.int64)
    loop = LoopRegion("blocks", condition, "i", "i = 1", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("mark", {}, {"out"}, "out = i")
    body.add_edge(tasklet, "out", body.add_write("A"), None, dace.Memlet("A[i]"))
    return sdfg, loop


def assert_ceiling_many_trips(sdfg: dace.SDFG) -> None:
    for n in (1, 256, 1000):
        a = np.zeros(8, dtype=np.int64)
        sdfg(A=a, n=n)
        assert np.count_nonzero(a) == (n + 255) // 256, (n, a)


# Reproducer (never remove): the shifted condition divided exactly and ran one trip more
@pytest.mark.parametrize("normalize_loops", [False, True])
def test_offsetting_a_loop_keeps_its_trip_count(normalize_loops: bool) -> None:
    sdfg, _ = counted_loop(f"offset_division_{int(normalize_loops)}", BOUND)
    OffsetLoopsAndMaps(offset_expr="-1", begin_expr="1", normalize_loops=normalize_loops).apply_pass(sdfg, {})
    assert_ceiling_many_trips(sdfg)


# Reproducer (never remove): ``<=`` turned into ``<`` divided exactly and ran one trip more
def test_turning_leq_into_lt_keeps_the_trip_count() -> None:
    sdfg, _ = counted_loop("leq_division", "i <= (n + 255) / 256")
    OffsetLoopsAndMaps(offset_expr="0", begin_expr="7").apply_pass(sdfg, {})
    assert_ceiling_many_trips(sdfg)


# Reproducer (never remove): the normalized condition divided exactly
def test_normalizing_a_loop_keeps_its_trip_count() -> None:
    sdfg, loop = counted_loop("normalize_division", BOUND)
    assert loop.normalize()
    assert_ceiling_many_trips(sdfg)
