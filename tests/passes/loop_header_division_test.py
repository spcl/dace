# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A rewrite of a loop header keeps the ``/`` between integers that the generated code computes: a truncation."""

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.passes.canonicalize.while_to_for import WhileToFor
from dace.transformation.passes.cpu_specialization.carry_stored_element import CarryStoredElement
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


# Reproducer (never remove): the counter loop got the condition with an exact division and ran one trip more
@pytest.mark.parametrize("through_symbol", [False, True])
def test_a_while_loop_turned_into_a_counter_loop_keeps_its_trip_count(through_symbol: bool) -> None:
    sdfg = dace.SDFG(f"while_division_{int(through_symbol)}")
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_symbol("i", dace.int64)
    sdfg.add_array("A", [8], dace.int64)
    enter = {"i": "1"}
    if through_symbol:
        sdfg.add_symbol("more", dace.bool_)
        enter = {"i": "1", "more": "1 < (n + 255) / 256 + 1"}
    start = sdfg.add_state("start", is_start_block=True)
    loop = LoopRegion("blocks", "more" if through_symbol else BOUND)
    sdfg.add_node(loop)
    sdfg.add_edge(start, loop, dace.InterstateEdge(assignments=enter))
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("mark", {}, {"out"}, "out = i")
    body.add_edge(tasklet, "out", body.add_write("A"), None, dace.Memlet("A[i]"))
    bumped = loop.add_state_after(body, "bumped", assignments={"i": "i + 1"})
    if through_symbol:
        loop.add_state_after(bumped, "tested", assignments={"more": BOUND})

    assert WhileToFor().apply_pass(sdfg, {}) == 1
    assert_ceiling_many_trips(sdfg)


# Reproducer (never remove): the guard of the load ahead of the loop let an empty loop read past the array
def test_the_load_ahead_of_a_carried_element_runs_only_with_the_loop() -> None:
    sdfg = dace.SDFG("carry_division")
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_array("B", [2], dace.float64)
    loop = LoopRegion("sweep", "i < n / 4", "i", "i = 3", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("add", {"a"}, {"o"}, "o = a + 1")
    body.add_edge(body.add_read("B"), None, tasklet, "a", dace.Memlet("B[i - 1]"))
    body.add_edge(tasklet, "o", body.add_write("B"), None, dace.Memlet("B[i]"))

    assert CarryStoredElement().apply_pass(sdfg, {}) == 1
    (guard,) = [block for block in sdfg.nodes() if isinstance(block, ConditionalBlock)]
    condition = symbolic.pystr_to_symbolic(guard.branches[0][0].as_string)
    # ``n / 4`` is 3 up to n = 15, so the loop from 3 is empty there
    for n, runs in ((13, False), (15, False), (16, True)):
        assert bool(condition.subs(symbolic.pystr_to_symbolic("n"), n)) is runs, (n, condition)
