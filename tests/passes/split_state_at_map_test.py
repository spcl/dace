# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""SplitStateAtMap: a state splits in two at a top-level map, keeping each half's reads and writes."""

import pytest

import dace
from dace.sdfg import nodes
from dace.transformation.passes.split_state_at_map import SplitStateAtMap


def add_map(state: dace.SDFGState, label: str, src: str, dst: str) -> nodes.MapEntry:
    entry, exit_node = state.add_map(label, dict(i="0:4"))
    tasklet = state.add_tasklet(f"{label}_t", {"inp"}, {"out"}, "out = inp + 1")
    state.add_memlet_path(state.add_read(src), entry, tasklet, dst_conn="inp", memlet=dace.Memlet(f"{src}[i]"))
    state.add_memlet_path(tasklet, exit_node, state.add_write(dst), src_conn="out", memlet=dace.Memlet(f"{dst}[i]"))
    return entry


def two_maps(name: str):
    sdfg = dace.SDFG(name)
    for array in "abcd":
        sdfg.add_array(array, [4], dace.float64)
    state = sdfg.add_state("both", is_start_block=True)
    first = add_map(state, "first_map", "a", "b")
    second = add_map(state, "second_map", "c", "d")
    return sdfg, state, first, second


def entries(state: dace.SDFGState) -> list[str]:
    return [n.map.label for n in state.nodes() if isinstance(n, nodes.MapEntry)]


def test_splitting_after_a_map_puts_it_and_what_it_needs_first():
    sdfg, state, first, second = two_maps("split_after")
    head = SplitStateAtMap(state, second, after=True).apply_pass(sdfg, {})
    sdfg.validate()
    assert entries(head) == ["second_map"] and entries(state) == ["first_map"]
    assert sdfg.out_edges(head)[0].dst is state


def test_splitting_before_a_map_puts_what_neither_is_nor_needs_it_first():
    sdfg, state, first, second = two_maps("split_before")
    kept = SplitStateAtMap(state, second, after=False).apply_pass(sdfg, {})
    sdfg.validate()
    assert kept is state and entries(state) == ["second_map"]
    assert entries(sdfg.in_edges(state)[0].src) == ["first_map"]


def test_a_split_through_an_edge_with_no_container_is_refused():
    sdfg, state, first, second = two_maps("split_refused")
    producer = state.add_tasklet("producer", {}, {"out"}, "out = 1.0")
    sink = state.add_tasklet("sink", {}, {}, "pass")
    state.add_nedge(producer, second, dace.Memlet())
    state.add_nedge(producer, sink, dace.Memlet())
    split = SplitStateAtMap(state, second, after=True)
    assert "no container between them" in split.refusal()
    with pytest.raises(ValueError, match="no container between them"):
        split.apply_pass(sdfg, {})


def test_a_map_inside_another_map_does_not_split():
    sdfg, state, first, second = two_maps("split_nested")
    outer = state.add_map("outer", dict(j="0:2"))[0]
    nested = state.add_map("nested", dict(k="0:2"))[0]
    state.add_nedge(outer, nested, dace.Memlet())
    with pytest.raises(ValueError, match="no top-level map"):
        SplitStateAtMap(state, nested, after=True).apply_pass(sdfg, {})


if __name__ == "__main__":
    test_splitting_after_a_map_puts_it_and_what_it_needs_first()
    test_splitting_before_a_map_puts_what_neither_is_nor_needs_it_first()
    test_a_split_through_an_edge_with_no_container_is_refused()
    test_a_map_inside_another_map_does_not_split()
