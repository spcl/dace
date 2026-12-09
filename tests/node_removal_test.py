# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import copy

import pytest

import dace
from dace import data as dt
from dace.memlet import Memlet
from dace.sdfg import graph as gr
from dace.sdfg import nodes as nd


def chain_state(name="node_removal_chain"):
    sdfg = dace.SDFG(name)
    state = sdfg.add_state("state")
    predecessor = state.add_tasklet("predecessor", {}, {}, "pass")
    node = state.add_tasklet("node", {}, {}, "pass")
    successor = state.add_tasklet("successor", {}, {}, "pass")
    state.add_dependency(predecessor, node)
    state.add_dependency(node, successor)
    return state, predecessor, node, successor


def assert_dependency_pair(state, producer, consumer):
    pairs = [
        node
        for node in state.data_nodes()
        if isinstance(node.desc(state.sdfg), dt.NonMaterial)
        and state.in_edges(node)[0].src is producer
        and state.out_edges(node)[0].dst is consumer
    ]
    assert len(pairs) == 1
    token = pairs[0]
    assert len(state.in_edges(token)) == len(state.out_edges(token)) == 1
    return token


def state_snapshot(state):
    return state.nodes(), state.edges(), list(state.sdfg.arrays.items())


def scope_cache_snapshot(state):
    return (
        state._scope_dict_toparent_cached,
        state._scope_dict_tochildren_cached,
        state._scope_tree_cached,
        state._scope_leaves_cached,
    )


def prime_scope_caches(state):
    state.scope_dict()
    state.scope_children()
    state.scope_tree()
    state.scope_leaves()


def assert_snapshot(state, snapshot):
    nodes, edges, arrays = snapshot
    assert state.nodes() == nodes
    assert state.edges() == edges
    assert all(current is original for current, original in zip(state.edges(), edges, strict=True))
    assert list(state.sdfg.arrays.items()) == arrays
    assert all(
        current is original
        for current, original in zip(state.sdfg.arrays.values(), (desc for name, desc in arrays), strict=True)
    )


def assert_scope_caches(state, snapshot):
    current = scope_cache_snapshot(state)
    assert all(cached is expected for cached, expected in zip(current, snapshot, strict=True))


def test_splice_preserves_chain():
    state, predecessor, node, successor = chain_state()
    old_tokens = [token.data for token in state.data_nodes()]

    state.splice_node(node)

    token = assert_dependency_pair(state, predecessor, successor)
    assert len(state.nodes()) == 3
    assert set(state.sdfg.arrays) == {token.data}
    assert token.data not in old_tokens
    state.sdfg.validate()


def test_destructive_removal_discards_dependencies_and_cleans_tokens():
    for bulk in (False, True):
        state, predecessor, node, successor = chain_state(f"destructive_removal_{bulk}")
        # ``detach_node`` is the destructive removal; ``remove_node`` keeps the order the node carried
        if bulk:
            for removed in [node, node]:
                state.detach_node(removed)
        else:
            state.detach_node(node)
            state.detach_node(node)
        assert state.nodes() == [predecessor, successor]
        assert state.number_of_edges() == 0
        assert not state.sdfg.arrays


def test_control_flow_explicit_removal_keeps_valid_start_state():
    sdfg = dace.SDFG("start_state_removal")
    start = sdfg.add_state("start", is_start_block=True)
    successor = sdfg.add_state("successor")
    sdfg.add_edge(start, successor, dace.InterstateEdge())

    sdfg.remove_node(start)

    assert sdfg.start_block is successor


def test_inline_sinkless_region_discards_unconnectable_exit():
    sdfg = dace.SDFG("sinkless_region_inline")
    before = sdfg.add_state("before", is_start_block=True)
    after = sdfg.add_state("after")
    region = dace.sdfg.state.ControlFlowRegion("sinkless")
    body = region.add_state("body", is_start_block=True)
    region.add_edge(body, body, dace.InterstateEdge())
    sdfg.add_node(region)
    sdfg.add_edge(before, region, dace.InterstateEdge())
    sdfg.add_edge(region, after, dace.InterstateEdge())

    assert region.inline() == (True, None)
    assert region not in sdfg.nodes()
    assert body in sdfg.nodes() and after in sdfg.nodes()
    assert len(sdfg.out_edges(before)) == 1
    assert sdfg.out_edges(before)[0].dst is body
    assert not sdfg.in_edges(after) and not sdfg.out_edges(after)


def test_splice_deduplicates_and_uses_fresh_memlets():
    state, predecessor, node, successor = chain_state()
    second_successor = state.add_tasklet("second_successor", {}, {}, "pass")
    state.add_dependency(predecessor, node)
    state.add_dependency(node, second_successor)

    state.splice_node(node)

    assert node not in state.nodes()
    first_token = assert_dependency_pair(state, predecessor, successor)
    second_token = assert_dependency_pair(state, predecessor, second_successor)
    assert first_token is not second_token
    first = state.in_edges(first_token)[0]
    second = state.in_edges(second_token)[0]
    assert first.data is not second.data
    assert first.data.subset is not second.data.subset
    assert len(state.sdfg.arrays) == 2
    state.sdfg.validate()


def test_splice_reuses_an_existing_path():
    state, predecessor, node, successor = chain_state()
    existing = state.add_dependency(predecessor, successor)

    state.splice_node(node)

    assert assert_dependency_pair(state, predecessor, successor) is existing
    assert len(state.data_nodes()) == 1
    assert list(state.sdfg.arrays) == [existing.data]
    state.sdfg.validate()


def test_splice_add_failure_rolls_back():
    state, predecessor, node, successor = chain_state()
    entry = state.add_map("scope", {"i": "0:1"})[0]
    entry_edge = state.add_nedge(entry, node, Memlet())
    entry_edge.src_conn = "invalid"
    snapshot = state_snapshot(state)
    cache_snapshot = scope_cache_snapshot(state)

    with pytest.raises(AssertionError):
        state.splice_node(node)

    assert_snapshot(state, snapshot)
    assert_scope_caches(state, cache_snapshot)


def test_splice_rejects_real_data_atomically():
    sdfg = dace.SDFG("real_data_splice")
    sdfg.add_array("A", [1], dace.int32)
    state = sdfg.add_state("state")
    predecessor = state.add_tasklet("predecessor", {}, {"output": dace.int32}, "output = 1")
    node = state.add_access("A")
    successor = state.add_tasklet("successor", {"input": dace.int32}, {}, "pass")
    state.add_edge(predecessor, "output", node, None, Memlet("A[0]"))
    state.add_edge(node, None, successor, "input", Memlet("A[0]"))
    prime_scope_caches(state)
    snapshot = state_snapshot(state)
    cache_snapshot = scope_cache_snapshot(state)

    with pytest.raises(NotImplementedError):
        state.splice_node(node)

    assert_snapshot(state, snapshot)
    assert_scope_caches(state, cache_snapshot)


def test_splice_rejects_missing_self_loop_and_scope_nodes():
    state, predecessor, node, successor = chain_state()
    snapshot = state_snapshot(state)
    with pytest.raises(gr.NodeNotFoundError):
        state.splice_node(nd.Tasklet("missing"))
    assert_snapshot(state, snapshot)

    loop_state, loop_predecessor, loop_node, loop_successor = chain_state("self_loop_splice")
    loop_state.add_nedge(loop_node, loop_node, Memlet())
    loop_snapshot = state_snapshot(loop_state)
    with pytest.raises(ValueError):
        loop_state.splice_node(loop_node)
    assert_snapshot(loop_state, loop_snapshot)

    scope_sdfg = dace.SDFG("scope_splice")
    scope_state = scope_sdfg.add_state("state")
    entry, exit_node = scope_state.add_map("map", {"i": "0:1"})
    scope_snapshot = state_snapshot(scope_state)
    with pytest.raises(ValueError):
        scope_state.splice_node(entry)
    with pytest.raises(ValueError):
        scope_state.splice_node(exit_node)
    assert_snapshot(scope_state, scope_snapshot)


def test_token_pair_splice_and_malformed_token_refusal():
    sdfg = dace.SDFG("token_splice")
    state = sdfg.add_state("state")
    predecessor = state.add_tasklet("predecessor", {}, {}, "pass")
    successor = state.add_tasklet("successor", {}, {}, "pass")
    old_token = state.add_dependency(predecessor, successor)

    state.splice_node(old_token)

    new_token = assert_dependency_pair(state, predecessor, successor)
    assert new_token is not old_token
    assert new_token.data != old_token.data
    assert list(state.sdfg.arrays) == [new_token.data]
    sdfg.validate()

    malformed_sdfg = dace.SDFG("malformed_token_splice")
    malformed_sdfg.add_datadesc("token", dt.Token())
    malformed_state = malformed_sdfg.add_state("state")
    malformed_node = malformed_state.add_tasklet("node", {}, {}, "pass")
    malformed_token = malformed_state.add_access("token")
    malformed_state.add_nedge(malformed_token, malformed_node, Memlet("token[0]"))
    malformed_snapshot = state_snapshot(malformed_state)
    with pytest.raises(NotImplementedError):
        malformed_state.splice_node(malformed_node)
    assert_snapshot(malformed_state, malformed_snapshot)


# Reproducer (never remove): LoopToScan prunes a deepcopied loop body, whose state has no SDFG to resolve tokens by
def test_a_tasklet_leaves_a_detached_state_copy():
    sdfg = dace.SDFG("detached_removal")
    sdfg.add_array("A", [4], dace.float64)
    state = sdfg.add_state("state")
    first = state.add_tasklet("first", {}, {}, "pass")
    second = state.add_tasklet("second", {}, {}, "pass")
    state.add_dependency(first, second)
    copy_state = copy.deepcopy(state)
    assert copy_state.sdfg is None
    copy_first = next(n for n in copy_state.nodes() if isinstance(n, nd.Tasklet) and n.label == "first")
    copy_state.remove_nodes_from([copy_first])
    assert copy_first not in copy_state.nodes()
    assert first in state.nodes()
    # The access nodes go too (thomas_solve's split carriers): a detached state keeps every descriptor
    copy_state.add_access("A")
    copy_state.remove_nodes_from([n for n in copy_state.nodes() if isinstance(n, nd.AccessNode)])
    assert not any(isinstance(n, nd.AccessNode) for n in copy_state.nodes())


if __name__ == "__main__":
    test_splice_preserves_chain()
    test_destructive_removal_discards_dependencies_and_cleans_tokens()
    test_control_flow_explicit_removal_keeps_valid_start_state()
    test_inline_sinkless_region_discards_unconnectable_exit()
    test_splice_deduplicates_and_uses_fresh_memlets()
    test_splice_reuses_an_existing_path()
    test_splice_add_failure_rolls_back()
    test_splice_rejects_real_data_atomically()
    test_splice_rejects_missing_self_loop_and_scope_nodes()
    test_token_pair_splice_and_malformed_token_refusal()
    test_a_tasklet_leaves_a_detached_state_copy()
