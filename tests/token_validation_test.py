# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import warnings

import pytest

import dace
from dace import data as dt
from dace import subsets as sbs
from dace.memlet import Memlet
from dace.sdfg.state import LoopRegion
from dace.sdfg.validation import InvalidSDFGError


def make_token_graph(name, reader_code="pass", writer_code="pass"):
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [1], dace.int32)
    sdfg.add_datadesc("token", dt.Token(of="A", reason=dt.TokenReason.WAR))
    state = sdfg.add_state("state")
    writer = state.add_tasklet("writer", {}, {"__token": dace.int32}, writer_code)
    reader = state.add_tasklet("reader", {"__token": dace.int32}, {}, reader_code)
    token = state.add_access("token")
    state.add_edge(writer, "__token", token, None, Memlet("token[0]"))
    state.add_edge(token, None, reader, "__token", Memlet("token[0]"))
    return sdfg, state, token


def test_unused_token_descriptor_targets_are_validated():
    missing = dace.SDFG("token_missing_target")
    missing.add_datadesc("token", dt.Token(of="missing", reason=dt.TokenReason.WAR))
    missing.add_state("state")
    with pytest.raises(InvalidSDFGError, match="unknown data container"):
        missing.validate()

    nonmaterial = dace.SDFG("token_nonmaterial_target")
    nonmaterial.add_datadesc("target", dt.Token())
    nonmaterial.add_datadesc("token", dt.Token(of="target"))
    nonmaterial.add_state("state")
    with pytest.raises(InvalidSDFGError, match="cannot order non-materialized"):
        nonmaterial.validate()


def test_token_memlets_require_whole_zero_index():
    sdfg, state, token = make_token_graph("token_bad_index")
    next(edge for edge in state.in_edges(token)).data = Memlet("token[1]")
    with pytest.raises(InvalidSDFGError, match=r"whole token at \[0\]"):
        sdfg.validate()

    sliced, sliced_state, sliced_token = make_token_graph("token_bad_slice")
    edge = next(edge for edge in sliced_state.in_edges(sliced_token))
    edge.data = Memlet("token[0:2]")
    with pytest.raises(InvalidSDFGError, match=r"whole token at \[0\]"):
        sliced.validate()


def test_token_reindexing_and_wcr_are_rejected():
    reindexed, reindexed_state, reindexed_token = make_token_graph("token_reindexed")
    write_edge = next(edge for edge in reindexed_state.in_edges(reindexed_token))
    write_edge.data.other_subset = sbs.Range([(0, 0, 1)])
    with pytest.raises(InvalidSDFGError, match="cannot reindex"):
        reindexed.validate()

    reduced, reduced_state, reduced_token = make_token_graph("token_wcr")
    write_edge = next(edge for edge in reduced_state.in_edges(reduced_token))
    write_edge.data.wcr = "lambda a, b: a"
    with pytest.raises(InvalidSDFGError, match="write-conflict resolution"):
        reduced.validate()


def test_token_connector_names_are_checked_lexically():
    sdfg, _, _ = make_token_graph("token_bad_body", reader_code="print(__token)")
    with pytest.raises(InvalidSDFGError, match='Token connector "__token" is referenced'):
        sdfg.validate()

    valid, _, _ = make_token_graph("token_similar_body", reader_code="__token_value = 1")
    valid.validate()


def test_token_reads_require_dominating_writes_regardless_of_node_order():
    for reverse_order in (False, True):
        sdfg = dace.SDFG(f"token_dominance_{reverse_order}")
        sdfg.add_datadesc("token", dt.Token())
        state = sdfg.add_state("state")
        writer = state.add_tasklet("writer", {}, {"__write": dace.int32}, "pass")
        written_token = state.add_access("token")
        state.add_edge(writer, "__write", written_token, None, Memlet("token[0]"))
        reader = state.add_tasklet("reader", {"__read": dace.int32}, {}, "pass")
        read_token = state.add_access("token")
        state.add_edge(read_token, None, reader, "__read", Memlet("token[0]"))
        if reverse_order:
            state._nodes.move_to_end(written_token, last=False)
            state._nodes.move_to_end(writer, last=False)

        with pytest.raises(InvalidSDFGError, match="without a dominating write"):
            sdfg.validate()


def test_token_write_in_preceding_state_initializes_read():
    sdfg = dace.SDFG("token_across_states")
    sdfg.add_datadesc("token", dt.Token())
    write_state = sdfg.add_state("write", is_start_block=True)
    writer = write_state.add_tasklet("writer", {}, {"__token": dace.int32}, "pass")
    written_token = write_state.add_access("token")
    write_state.add_edge(writer, "__token", written_token, None, Memlet("token[0]"))
    read_state = sdfg.add_state("read")
    read_token = read_state.add_access("token")
    reader = read_state.add_tasklet("reader", {"__token": dace.int32}, {}, "pass")
    read_state.add_edge(read_token, None, reader, "__token", Memlet("token[0]"))
    sdfg.add_edge(write_state, read_state, dace.InterstateEdge())
    sdfg.validate()


def test_token_write_on_sibling_branch_does_not_initialize_read():
    sdfg = dace.SDFG("token_sibling_branch")
    sdfg.add_datadesc("token", dt.Token())
    start = sdfg.add_state("start")
    write_state = sdfg.add_state("write")
    read_state = sdfg.add_state("read")
    writer = write_state.add_tasklet("writer", {}, {"__token": dace.int32}, "pass")
    written_token = write_state.add_access("token")
    write_state.add_edge(writer, "__token", written_token, None, Memlet("token[0]"))
    read_token = read_state.add_access("token")
    reader = read_state.add_tasklet("reader", {"__token": dace.int32}, {}, "pass")
    read_state.add_edge(read_token, None, reader, "__token", Memlet("token[0]"))
    sdfg.add_edge(start, write_state, dace.InterstateEdge())
    sdfg.add_edge(start, read_state, dace.InterstateEdge())

    with pytest.raises(InvalidSDFGError, match="without a dominating write"):
        sdfg.validate()


def test_token_write_before_region_initializes_nested_read():
    sdfg = dace.SDFG("token_write_before_region")
    sdfg.add_datadesc("token", dt.Token())
    write_state = sdfg.add_state("write", is_start_block=True)
    writer = write_state.add_tasklet("writer", {}, {"__token": dace.int32}, "pass")
    written_token = write_state.add_access("token")
    write_state.add_edge(writer, "__token", written_token, None, Memlet("token[0]"))

    loop = LoopRegion("loop", "i < 1", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    read_state = loop.add_state("read", is_start_block=True)
    read_token = read_state.add_access("token")
    reader = read_state.add_tasklet("reader", {"__token": dace.int32}, {}, "pass")
    read_state.add_edge(read_token, None, reader, "__token", Memlet("token[0]"))
    sdfg.add_edge(write_state, loop, dace.InterstateEdge())
    sdfg.validate()


def test_token_write_inside_zero_trip_loop_does_not_initialize_later_read():
    sdfg = dace.SDFG("token_write_inside_zero_trip_loop")
    sdfg.add_datadesc("token", dt.Token())
    loop = LoopRegion("loop", "i < 0", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    write_state = loop.add_state("write", is_start_block=True)
    writer = write_state.add_tasklet("writer", {}, {"__token": dace.int32}, "pass")
    written_token = write_state.add_access("token")
    write_state.add_edge(writer, "__token", written_token, None, Memlet("token[0]"))

    read_state = sdfg.add_state("read")
    read_token = read_state.add_access("token")
    reader = read_state.add_tasklet("reader", {"__token": dace.int32}, {}, "pass")
    read_state.add_edge(read_token, None, reader, "__token", Memlet("token[0]"))
    sdfg.add_edge(loop, read_state, dace.InterstateEdge())
    with pytest.raises(InvalidSDFGError, match="without a dominating write"):
        sdfg.validate()


def test_empty_code_ordering_memlet_warns():
    sdfg = dace.SDFG("empty_ordering_warning")
    state = sdfg.add_state("state")
    writer = state.add_tasklet("writer", {}, {}, "pass")
    reader = state.add_tasklet("reader", {}, {}, "pass")
    state.add_nedge(writer, reader, Memlet())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sdfg.validate()
    assert any(issubclass(item.category, FutureWarning) and "use a Token" in str(item.message) for item in caught)


if __name__ == "__main__":
    test_unused_token_descriptor_targets_are_validated()
    test_token_memlets_require_whole_zero_index()
    test_token_reindexing_and_wcr_are_rejected()
    test_token_connector_names_are_checked_lexically()
    test_token_reads_require_dominating_writes_regardless_of_node_order()
    test_token_write_in_preceding_state_initializes_read()
    test_token_write_on_sibling_branch_does_not_initialize_read()
    test_token_write_before_region_initializes_nested_read()
    test_token_write_inside_zero_trip_loop_does_not_initialize_later_read()
    test_empty_code_ordering_memlet_warns()
