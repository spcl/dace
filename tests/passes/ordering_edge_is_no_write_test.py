# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An empty memlet into an access node orders it and writes nothing: the read behind it stays exposed."""

import pytest

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.annotate_loop_kinds import carriers
from dace.transformation.passes.canonicalize.idiom_recognition.masked import readers_follow_writer


def read_then_write(ordered: bool) -> tuple[dace.SDFG, LoopRegion]:
    """A loop whose first state reads the scalar ``x`` its second state writes; ``ordered`` runs a write of ``z`` before the read."""
    sdfg = dace.SDFG("read_then_write")
    sdfg.add_scalar("x", dace.float64, transient=True)
    for name in ("y", "z"):
        sdfg.add_array(name, [8], dace.float64)
    loop = LoopRegion("loop", initialize_expr="i = 0", condition_expr="i < 8", update_expr="i = i + 1", loop_var="i")
    sdfg.add_node(loop, is_start_block=True)
    first = loop.add_state("first", is_start_block=True)
    second = loop.add_state_after(first, "second")
    read = first.add_read("x")
    first.add_nedge(read, first.add_write("y"), dace.Memlet("y[i]"))
    if ordered:
        first.add_nedge(first.add_access("z"), read, dace.Memlet())
    second.add_nedge(second.add_read("z"), second.add_write("x"), dace.Memlet("z[i]"))
    return sdfg, loop


@pytest.mark.parametrize("ordered", [False, True])
def test_a_carried_scalar_is_found_behind_an_ordering_edge(ordered):
    assert carriers(read_then_write(ordered)[1]) == {"x": "z"}


@pytest.mark.parametrize("ordered", [False, True])
def test_a_read_before_the_writer_is_seen_behind_an_ordering_edge(ordered):
    first, second = read_then_write(ordered)[1].nodes()
    dominators = {first: {first}, second: {first, second}}
    assert not readers_follow_writer([first, second], "x", second, dominators)


def test_a_read_ordered_behind_a_write_of_its_state_carries_nothing():
    sdfg, loop = read_then_write(ordered=True)
    first = loop.start_block
    [read] = [node for node in first.data_nodes() if node.data == "x"]
    staged = first.add_write("x")
    first.add_nedge(first.add_read("y"), staged, dace.Memlet("y[i]"))
    first.add_nedge(staged, read, dace.Memlet())
    assert carriers(loop) == {}


if __name__ == "__main__":
    test_a_read_ordered_behind_a_write_of_its_state_carries_nothing()
    for ordered in (False, True):
        test_a_carried_scalar_is_found_behind_an_ordering_edge(ordered)
        test_a_read_before_the_writer_is_seen_behind_an_ordering_edge(ordered)
