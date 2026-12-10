# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import json

import pytest

import dace
from dace import data as dt
from dace import subsets as sbs
from dace.memlet import Memlet
from dace.sdfg.validation import InvalidSDFGError


def make_token_graph(name, reader_code="pass", writer_code="pass"):
    sdfg = dace.SDFG(name)
    sdfg.add_datadesc("token", dt.Token())
    state = sdfg.add_state("state")
    writer = state.add_tasklet("writer", {}, {"__token": dace.int32}, writer_code)
    reader = state.add_tasklet("reader", {"__token": dace.int32}, {}, reader_code)
    token = state.add_access("token")
    state.add_edge(writer, "__token", token, None, Memlet("token[0]"))
    state.add_edge(token, None, reader, "__token", Memlet("token[0]"))
    return sdfg, state, token


def assert_dependency_pair(state, producer, consumer):
    incoming = [edge for edge in state.in_edges(consumer) if edge.data.data and edge.data.data.startswith("__dep_")]
    assert len(incoming) == 1
    token = incoming[0].src
    assert token in state.data_nodes()
    assert isinstance(token.desc(state.sdfg), dt.NonMaterial)
    assert state.in_edges(token)[0].src is producer
    assert state.out_edges(token)[0] is incoming[0]
    assert len(state.in_edges(token)) == len(state.out_edges(token)) == 1
    assert all(edge.src_conn is None and edge.dst_conn is None for edge in state.all_edges(token))
    return token


def test_unused_token_descriptor_is_valid():
    unused = dace.SDFG("unused_token")
    unused.add_datadesc("token", dt.Token())
    unused.add_state("state")
    unused.validate()


def test_add_dependency_creates_fresh_unnamed_pairs():
    sdfg = dace.SDFG("fresh_token_pairs")
    sdfg.add_datadesc("__dep_0", dt.Token())
    state = sdfg.add_state("state")
    first = state.add_tasklet("first", {}, {}, "pass")
    middle = state.add_tasklet("middle", {}, {}, "pass")
    last = state.add_tasklet("last", {}, {}, "pass")

    token = state.add_dependency(first, middle)
    second_token = state.add_dependency(middle, last)

    assert token.data == "__dep_1"
    assert second_token.data == "__dep_2"
    assert assert_dependency_pair(state, first, middle) is token
    assert assert_dependency_pair(state, middle, last) is second_token
    assert token is not second_token
    assert state.in_edges(token)[0].data is not state.out_edges(token)[0].data
    assert state.in_edges(token)[0].data.subset is not state.out_edges(token)[0].data.subset
    assert token.data not in sdfg.arglist()
    sdfg.validate()


def test_dependency_pairs_survive_json_roundtrip():
    serialized = dace.SDFG("token_pair_roundtrip")
    state = serialized.add_state("state")
    producer = state.add_tasklet("producer", {}, {}, "pass")
    consumer = state.add_tasklet("consumer", {}, {}, "pass")
    state.add_dependency(producer, consumer)

    restored = dace.SDFG.from_json(json.loads(json.dumps(serialized.to_json())))

    restored_state = restored.nodes()[0]
    restored_producer = next(node for node in restored_state.nodes() if node.label == "producer")
    restored_consumer = next(node for node in restored_state.nodes() if node.label == "consumer")
    restored_token = assert_dependency_pair(restored_state, restored_producer, restored_consumer)
    assert restored_token.data == "__dep_0"
    restored.validate()


def test_legacy_dependency_deserialization_creates_pair_and_keeps_scope_wiring():
    legacy = dace.SDFG("legacy_token_migration")
    state = legacy.add_state("state")
    entry, exit_node = state.add_map("map", {"i": "0:1"})
    producer = state.add_tasklet("producer", {}, {}, "pass")
    consumer = state.add_tasklet("consumer", {}, {}, "pass")
    state.add_nedge(entry, producer, Memlet())
    state.add_nedge(entry, consumer, Memlet())
    legacy_edge = state.add_nedge(producer, consumer, Memlet())
    state.add_nedge(producer, exit_node, Memlet())
    state.add_nedge(consumer, exit_node, Memlet())

    restored = dace.SDFG.from_json(legacy.to_json())

    restored_state = restored.nodes()[0]
    restored_producer = next(node for node in restored_state.nodes() if node.label == "producer")
    restored_consumer = next(node for node in restored_state.nodes() if node.label == "consumer")
    assert_dependency_pair(restored_state, restored_producer, restored_consumer)
    assert legacy_edge not in restored_state.edges()
    remaining_empty = [edge for edge in restored_state.edges() if edge.data.is_empty()]
    assert len(remaining_empty) == 4
    assert all(
        isinstance(edge.src, dace.nodes.EntryNode) or isinstance(edge.dst, dace.nodes.ExitNode)
        for edge in remaining_empty
    )
    restored.validate()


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
    sdfg = make_token_graph("token_bad_body", reader_code="print(__token)")[0]
    with pytest.raises(InvalidSDFGError, match='Token connector "__token" is referenced'):
        sdfg.validate()

    valid = make_token_graph("token_similar_body", reader_code="__token_value = 1")[0]
    valid.validate()


def test_each_token_access_requires_exactly_one_write_and_read():
    extra_read, state, token = make_token_graph("token_extra_read")
    extra = state.add_tasklet("extra", {}, {}, "pass")
    state.add_nedge(token, extra, Memlet("token[0]"))
    with pytest.raises(InvalidSDFGError, match="exactly one incoming write and one outgoing read"):
        extra_read.validate()

    missing_write = dace.SDFG("token_missing_write")
    missing_write.add_datadesc("token", dt.Token())
    missing_state = missing_write.add_state("state")
    reader = missing_state.add_tasklet("reader", {}, {}, "pass")
    missing_token = missing_state.add_access("token")
    missing_state.add_nedge(missing_token, reader, Memlet("token[0]"))
    with pytest.raises(InvalidSDFGError, match="exactly one incoming write and one outgoing read"):
        missing_write.validate()


def test_token_descriptor_cannot_be_reused_across_access_nodes_or_states():
    same_state = dace.SDFG("token_reused_in_state")
    same_state.add_datadesc("token", dt.Token())
    state = same_state.add_state("state")
    for index in range(2):
        writer = state.add_tasklet(f"writer_{index}", {}, {}, "pass")
        reader = state.add_tasklet(f"reader_{index}", {}, {}, "pass")
        token = state.add_access("token")
        state.add_nedge(writer, token, Memlet("token[0]"))
        state.add_nedge(token, reader, Memlet("token[0]"))
    with pytest.raises(InvalidSDFGError, match="is reused"):
        same_state.validate()

    across_states = dace.SDFG("token_reused_across_states")
    across_states.add_datadesc("token", dt.Token())
    for index in range(2):
        state = across_states.add_state(f"state_{index}")
        writer = state.add_tasklet(f"writer_{index}", {}, {}, "pass")
        reader = state.add_tasklet(f"reader_{index}", {}, {}, "pass")
        token = state.add_access("token")
        state.add_nedge(writer, token, Memlet("token[0]"))
        state.add_nedge(token, reader, Memlet("token[0]"))
    with pytest.raises(InvalidSDFGError, match="is reused"):
        across_states.validate()


def test_dependency_pairs_stay_inside_their_scope():
    valid = dace.SDFG("token_inside_map")
    state = valid.add_state("state")
    entry, exit_node = state.add_map("map", {"i": "0:1"})
    producer = state.add_tasklet("producer", {}, {}, "pass")
    consumer = state.add_tasklet("consumer", {}, {}, "pass")
    state.add_nedge(entry, producer, Memlet())
    state.add_nedge(entry, consumer, Memlet())
    state.add_dependency(producer, consumer)
    state.add_nedge(producer, exit_node, Memlet())
    state.add_nedge(consumer, exit_node, Memlet())
    valid.validate()

    invalid = dace.SDFG("token_crossing_map")
    state = invalid.add_state("state")
    entry, exit_node = state.add_map("map", {"i": "0:1"})
    inside = state.add_tasklet("inside", {}, {}, "pass")
    outside = state.add_tasklet("outside", {}, {}, "pass")
    state.add_nedge(entry, inside, Memlet())
    state.add_nedge(inside, exit_node, Memlet())
    with pytest.raises(ValueError, match="cannot cross scope boundaries"):
        state.add_dependency(inside, outside)


@pytest.mark.parametrize("outside_first", [True, False])
def test_a_token_cannot_cross_a_map_boundary(outside_first: bool):
    sdfg = dace.SDFG("token_crossing_map")
    sdfg.add_datadesc("token", dt.Token())
    state = sdfg.add_state("state")
    entry, exit_node = state.add_map("map", {"i": "0:1"})
    inside = state.add_tasklet("inside", {}, {}, "pass")
    outside = state.add_tasklet("outside", {}, {}, "pass")
    token = state.add_access("token")
    state.add_nedge(entry, inside, Memlet())
    state.add_nedge(inside, exit_node, Memlet())
    producer, consumer = (outside, inside) if outside_first else (inside, outside)
    state.add_nedge(producer, token, Memlet("token[0]"))
    state.add_nedge(token, consumer, Memlet("token[0]"))
    with pytest.raises(InvalidSDFGError, match="cannot cross a scope boundary"):
        sdfg.validate()


def test_a_token_may_join_structural_components_inside_a_map():
    sdfg = dace.SDFG("token_joins_map_components")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_datadesc("token", dt.Token())
    state = sdfg.add_state("state")
    entry, exit_node = state.add_map("map", {"i": "0:4"})
    producer = state.add_tasklet("producer", {}, {}, "pass")
    consumer = state.add_tasklet("consumer", {}, {"out": dace.float64}, "out = 1.0")
    token = state.add_access("token")
    state.add_nedge(entry, producer, Memlet())
    state.add_nedge(producer, token, Memlet("token[0]"))
    state.add_nedge(token, consumer, Memlet("token[0]"))
    state.add_memlet_path(consumer, exit_node, state.add_write("A"), src_conn="out", memlet=dace.Memlet("A[i]"))
    sdfg.validate()


def test_a_tasklet_fed_only_by_a_token_inside_a_map_validates():
    sdfg = dace.SDFG("token_only_reader_in_map")
    sdfg.add_array("A", [4], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:4"})
    first = state.add_tasklet("first", {}, {}, "pass")
    second = state.add_tasklet("second", {}, {"o": None}, "o = 1.0")
    state.add_nedge(entry, first, Memlet())
    state.add_nedge(first, exit_node, Memlet())
    sdfg.add_datadesc("__dep_0", dt.Token())
    token = state.add_access("__dep_0")
    state.add_nedge(first, token, Memlet("__dep_0[0]"))
    state.add_nedge(token, second, Memlet("__dep_0[0]"))
    state.add_memlet_path(second, exit_node, state.add_write("A"), src_conn="o", memlet=Memlet("A[i]"))
    sdfg.validate()


if __name__ == "__main__":
    test_unused_token_descriptor_is_valid()
    test_add_dependency_creates_fresh_unnamed_pairs()
    test_dependency_pairs_survive_json_roundtrip()
    test_legacy_dependency_deserialization_creates_pair_and_keeps_scope_wiring()
    test_token_memlets_require_whole_zero_index()
    test_token_reindexing_and_wcr_are_rejected()
    test_token_connector_names_are_checked_lexically()
    test_each_token_access_requires_exactly_one_write_and_read()
    test_token_descriptor_cannot_be_reused_across_access_nodes_or_states()
    test_dependency_pairs_stay_inside_their_scope()
    for outside_first in (True, False):
        test_a_token_cannot_cross_a_map_boundary(outside_first)
    test_a_token_may_join_structural_components_inside_a_map()
    test_a_tasklet_fed_only_by_a_token_inside_a_map_validates()
