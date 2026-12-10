# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for the communication ordering analysis: sequence, paths, token pairs."""

import dace
from dace.libraries.comm.nodes import Alltoall, Bcast
from dace.memlet import Memlet
from dace.sdfg.analysis.comm_ordering import communication_sequence, has_path, is_communication, token_chain


def build(*, ordered: bool) -> tuple[dace.SDFG, dace.SDFGState, Alltoall, Bcast]:
    sdfg = dace.SDFG("comm_order")
    state = sdfg.add_state("s")
    first = Alltoall("first")
    second = Bcast("second")
    state.add_node(first)
    state.add_node(second)
    if ordered:
        state.add_edge(first, None, second, None, Memlet())
    return sdfg, state, first, second


def test_sequence_follows_graph_order():
    _, state, first, second = build(ordered=False)
    assert communication_sequence(state) == [first, second]


def test_untokenized_pair_needs_an_edge():
    _, state, first, second = build(ordered=False)
    assert not has_path(state, first, second)
    assert token_chain(state) == [(first, second)]


def test_existing_path_needs_no_token():
    _, state, first, second = build(ordered=True)
    assert has_path(state, first, second)
    assert token_chain(state) == []


def test_non_communication_nodes_are_ignored():
    sdfg, state, first, second = build(ordered=False)
    scalar = sdfg.add_scalar("x", dace.int32, transient=True)
    access = state.add_access("x")
    state.add_edge(first, None, access, None, Memlet())
    state.add_edge(access, None, second, None, Memlet())
    assert communication_sequence(state) == [first, second]
    assert has_path(state, first, second)
    assert token_chain(state) == []


def test_is_communication_covers_waits():
    assert is_communication(Alltoall("a"))
    assert is_communication(Bcast("b"))
    assert not is_communication(dace.sdfg.nodes.Tasklet("t"))
