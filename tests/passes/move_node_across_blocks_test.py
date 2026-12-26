# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""MoveNodeAcrossBlocks: a node leaves its state for a state of its own, or joins one, only where nothing it crosses
touches what it reads and writes."""

import pytest

import dace
from dace.sdfg import nodes
from dace.sdfg import state as sdstate
from dace.transformation.passes.move_node_across_blocks import MoveNodeAcrossBlocks


def add_copy(state: dace.SDFGState, src: str, dst: str, label: str) -> nodes.Tasklet:
    tasklet = state.add_tasklet(label, {"inp"}, {"out"}, "out = inp + 1")
    state.add_edge(state.add_read(src), None, tasklet, "inp", dace.Memlet(f"{src}[0]"))
    state.add_edge(tasklet, "out", state.add_write(dst), None, dace.Memlet(f"{dst}[0]"))
    return tasklet


def chain(name: str, middle_src: str, middle_dst: str):
    """first: a -> b and c -> d side by side; middle: ``middle_src`` -> ``middle_dst``; last: untouched."""
    sdfg = dace.SDFG(name)
    for array in "abcdef":
        sdfg.add_array(array, [4], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    moved = add_copy(first, "a", "b", "moved")
    add_copy(first, "c", "d", "stays")
    middle = sdfg.add_state_after(first, "middle")
    add_copy(middle, middle_src, middle_dst, "between")
    last = sdfg.add_state_after(middle, "last")
    add_copy(last, "e", "f", "after")
    return sdfg, first, middle, last, moved


def test_a_node_moves_to_a_state_after_an_unrelated_block():
    sdfg, first, middle, last, moved = chain("move_after_unrelated", "e", "f")
    state = MoveNodeAcrossBlocks(first, moved, middle, "after").apply_pass(sdfg, {})
    sdfg.validate()
    assert moved in state.nodes() and moved not in first.nodes()
    assert sdfg.out_edges(middle)[0].dst is state
    assert state.label == "moved_moved"


def test_a_node_moves_to_a_state_before_a_later_block():
    sdfg, first, middle, last, moved = chain("move_before_later", "e", "f")
    state = MoveNodeAcrossBlocks(first, moved, last, "before").apply_pass(sdfg, {})
    sdfg.validate()
    assert sdfg.in_edges(last)[0].src is state


def test_a_node_does_not_cross_a_block_that_writes_what_it_writes():
    sdfg, first, middle, last, moved = chain("move_blocked_by_write", "e", "b")
    move = MoveNodeAcrossBlocks(first, moved, last, "before")
    assert "middle writes b" in move.refusal()
    before = sdfg.hash_sdfg()
    with pytest.raises(ValueError, match="middle writes b"):
        move.apply_pass(sdfg, {})
    assert sdfg.hash_sdfg() == before


def test_a_node_does_not_cross_a_block_that_reads_what_it_writes():
    sdfg, first, middle, last, moved = chain("move_blocked_by_read", "b", "f")
    with pytest.raises(ValueError, match="middle reads b"):
        MoveNodeAcrossBlocks(first, moved, last, "before").apply_pass(sdfg, {})


def test_a_node_joins_a_state_after_what_it_conflicts_with():
    sdfg, first, middle, last, moved = chain("move_into_state", "e", "f")
    state = MoveNodeAcrossBlocks(first, moved, last, "into").apply_pass(sdfg, {})
    sdfg.validate()
    assert state is last and moved in last.nodes() and moved not in first.nodes()


def test_a_node_does_not_join_a_state_that_accumulates_into_its_data():
    sdfg, first, middle, last, moved = chain("move_into_accumulation", "e", "f")
    tasklet = last.add_tasklet("acc", {"inp"}, {"out"}, "out = inp")
    last.add_edge(last.add_read("c"), None, tasklet, "inp", dace.Memlet("c[0]"))
    last.add_edge(tasklet, "out", last.add_write("b"), None, dace.Memlet("b[0]", wcr="lambda x, y: x + y"))
    with pytest.raises(ValueError, match="accumulates into b"):
        MoveNodeAcrossBlocks(first, moved, last, "into").apply_pass(sdfg, {})


def test_a_node_leaves_a_loop_that_runs_it_every_iteration():
    sdfg = dace.SDFG("move_out_of_loop")
    for array in "abcd":
        sdfg.add_array(array, [4], dace.float64)
    loop = sdstate.LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    moved = add_copy(body, "a", "b", "invariant")
    add_copy(body, "c", "d", "stays")
    sdfg.add_state_after(loop, "after_loop")
    state = MoveNodeAcrossBlocks(body, moved, loop, "after").apply_pass(sdfg, {})
    sdfg.validate()
    assert moved in state.nodes() and state.parent_graph is sdfg


def test_a_node_does_not_leave_a_loop_whose_body_writes_what_it_reads():
    sdfg = dace.SDFG("move_out_of_loop_blocked")
    for array in "abcd":
        sdfg.add_array(array, [4], dace.float64)
    loop = sdstate.LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    moved = add_copy(body, "a", "b", "invariant")
    rewrite = loop.add_state_after(body, "rewrite")
    add_copy(rewrite, "c", "a", "rewrites_a")
    with pytest.raises(ValueError, match="rewrite in loop writes a"):
        MoveNodeAcrossBlocks(body, moved, loop, "after").apply_pass(sdfg, {})


def test_a_node_in_a_map_does_not_move():
    sdfg = dace.SDFG("move_inside_map")
    sdfg.add_array("a", [4], dace.float64)
    sdfg.add_array("b", [4], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("m", dict(i="0:4"))
    tasklet = state.add_tasklet("inner", {"x"}, {"y"}, "y = x")
    state.add_memlet_path(state.add_read("a"), entry, tasklet, dst_conn="x", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(tasklet, exit_node, state.add_write("b"), src_conn="y", memlet=dace.Memlet("b[i]"))
    last = sdfg.add_state_after(state, "last")
    with pytest.raises(ValueError, match="inside a map"):
        MoveNodeAcrossBlocks(state, tasklet, last, "after").apply_pass(sdfg, {})


if __name__ == "__main__":
    test_a_node_moves_to_a_state_after_an_unrelated_block()
    test_a_node_moves_to_a_state_before_a_later_block()
    test_a_node_does_not_cross_a_block_that_writes_what_it_writes()
    test_a_node_does_not_cross_a_block_that_reads_what_it_writes()
    test_a_node_joins_a_state_after_what_it_conflicts_with()
    test_a_node_does_not_join_a_state_that_accumulates_into_its_data()
    test_a_node_leaves_a_loop_that_runs_it_every_iteration()
    test_a_node_does_not_leave_a_loop_whose_body_writes_what_it_reads()
    test_a_node_in_a_map_does_not_move()
