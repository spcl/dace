# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import pytest

import dace
from dace import data as dt
from dace import subsets as sbs
from dace.memlet import Memlet
from dace.sdfg import graph as gr
from dace.sdfg import nodes as nd


def chain_state(name="node_removal_chain"):
    sdfg = dace.SDFG(name)
    state = sdfg.add_state("state")
    predecessor = state.add_tasklet("predecessor", {}, {}, "pass")
    node = state.add_tasklet("node", {}, {}, "pass")
    successor = state.add_tasklet("successor", {}, {}, "pass")
    state.add_nedge(predecessor, node, Memlet())
    state.add_nedge(node, successor, Memlet())
    return state, predecessor, node, successor


def state_snapshot(state):
    return state.nodes(), state.edges()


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
    nodes, edges = snapshot
    assert state.nodes() == nodes
    assert state.edges() == edges
    assert all(current is original for current, original in zip(state.edges(), edges, strict=True))


def assert_scope_caches(state, snapshot):
    current = scope_cache_snapshot(state)
    assert all(cached is expected for cached, expected in zip(current, snapshot, strict=True))


def populate_graph(graph):
    for node in ("predecessor", "node", "successor"):
        graph.add_node(node)
    graph.add_edge("predecessor", "node", "incoming")
    graph.add_edge("node", "node", "self_loop")
    graph.add_edge("node", "successor", "outgoing")
    if graph.is_multigraph():
        graph.add_edge("predecessor", "node", "parallel")


def test_dependency_preserving_default_and_missing_refusal():
    state, predecessor, node, successor = chain_state()
    state.remove_node(node)
    assert state.nodes() == [predecessor, successor]
    assert [(edge.src, edge.dst) for edge in state.edges()] == [(predecessor, successor)]

    prime_scope_caches(state)
    snapshot = state_snapshot(state)
    cache_snapshot = scope_cache_snapshot(state)
    missing = nd.Tasklet("missing")
    with pytest.raises(gr.NodeNotFoundError):
        state.remove_node(missing)
    assert_snapshot(state, snapshot)
    assert_scope_caches(state, cache_snapshot)


def test_isolated_node_removal():
    state, predecessor, node, successor = chain_state()
    state.isolate_node(node)
    assert node in state.nodes()
    assert state.number_of_edges() == 0
    state.remove_node(node)
    assert state.nodes() == [predecessor, successor]

    entry, exit_node = state.add_map("map", {"i": "0:1"})
    state.remove_node(entry)
    state.remove_node(exit_node)
    assert entry not in state.nodes() and exit_node not in state.nodes()


def test_bulk_internal_edges_self_loops_and_duplicates():
    state, predecessor, node, successor = chain_state()
    state.add_nedge(node, node, Memlet())
    state.remove_nodes_from([node, predecessor, node, successor, predecessor])
    assert state.number_of_nodes() == 0
    assert state.number_of_edges() == 0


def test_bulk_dependency_preservation_is_order_independent():
    for request_order in (0, 1):
        state, predecessor, node, successor = chain_state(f"preserved_bulk_{request_order}")
        tail = state.add_tasklet("tail", {}, {}, "pass")
        state.add_nedge(successor, tail, Memlet())
        request = [node, successor] if request_order == 0 else [successor, node, successor, node]

        state.remove_nodes_from(request)

        assert state.nodes() == [predecessor, tail]
        assert [(edge.src, edge.dst) for edge in state.edges()] == [(predecessor, tail)]


def test_bulk_discards_internal_real_data_and_preserves_boundary_order():
    sdfg = dace.SDFG("bulk_internal_real_data")
    sdfg.add_array("A", [1], dace.int32)
    state = sdfg.add_state("state")
    predecessor = state.add_tasklet("predecessor", {}, {}, "pass")
    first = state.add_tasklet("first", {}, {}, "pass")
    second = state.add_tasklet("second", {}, {}, "pass")
    successor = state.add_tasklet("successor", {}, {}, "pass")
    state.add_nedge(predecessor, first, Memlet())
    state.add_nedge(first, second, Memlet("A[0]"))
    state.add_nedge(second, successor, Memlet())

    state.remove_nodes_from([first, second])

    assert state.nodes() == [predecessor, successor]
    assert [(edge.src, edge.dst) for edge in state.edges()] == [(predecessor, successor)]
    assert state.edges()[0].data.is_empty()


def test_bulk_late_splice_failure_restores_complete_graph():
    state, predecessor, node, successor = chain_state("bulk_late_splice_failure")
    second = state.add_tasklet("second", {}, {}, "pass")
    second_successor = state.add_tasklet("second_successor", {}, {}, "pass")
    state.sdfg.add_array("A", [1], dace.int32)
    internal_edge = state.add_nedge(node, second, Memlet("A[0]"))
    internal_memlet = internal_edge.data
    entry, exit_node = state.add_map("scope", {"i": "0:1"})
    entry_edge = state.add_nedge(entry, second, Memlet())
    entry_edge.src_conn = "invalid"
    state.add_nedge(second, second_successor, Memlet())
    state.add_nedge(second_successor, exit_node, Memlet())
    prime_scope_caches(state)
    snapshot = state_snapshot(state)
    cache_snapshot = scope_cache_snapshot(state)

    with pytest.raises(AssertionError):
        state.remove_nodes_from([node, second])

    assert_snapshot(state, snapshot)
    assert internal_edge.data is internal_memlet
    assert_scope_caches(state, cache_snapshot)
    assert predecessor in state.nodes() and successor in state.nodes()
    state.remove_edge(snapshot[1][0])
    assert predecessor in state.nodes() and node in state.nodes()


def test_bulk_missing_preflight_precedes_dangling_refusal():
    state, predecessor, node, successor = chain_state()
    missing = nd.Tasklet("missing")
    snapshot = state_snapshot(state)
    with pytest.raises(gr.NodeNotFoundError) as missing_info:
        state.remove_nodes_from([node, missing])
    assert missing_info.value.args[0] is missing
    assert_snapshot(state, snapshot)
    assert predecessor in state.nodes() and successor in state.nodes()


def test_self_loop_refusal_reports_unique_edges():
    for graph in (gr.DiGraph(), gr.MultiDiGraph(), gr.OrderedDiGraph(), gr.OrderedMultiDiGraph()):
        graph.add_edge("node", "node", "self_loop")
        with pytest.raises(gr.NodeRemovalError) as removal_info:
            graph.remove_node("node")
        assert len(removal_info.value.edges) == 1
        assert "1 connected edge" in str(removal_info.value)
        assert graph.number_of_nodes() == 1
        assert graph.number_of_edges() == 1
        graph.isolate_node("node")
        assert graph.number_of_edges() == 0


def test_graph_families_isolate_and_legacy_removal():
    factories = (gr.DiGraph, gr.MultiDiGraph, gr.OrderedDiGraph, gr.OrderedMultiDiGraph)
    for factory in factories:
        graph = factory()
        populate_graph(graph)
        graph.isolate_node("node")
        assert graph.number_of_edges() == 0
        graph.remove_node("node")
        assert graph.number_of_nodes() == 2

        legacy_graph = factory()
        populate_graph(legacy_graph)
        legacy_graph.remove_node_and_edges("node")
        assert legacy_graph.number_of_nodes() == 2
        assert legacy_graph.number_of_edges() == 0

        bulk_graph = factory()
        populate_graph(bulk_graph)
        bulk_graph.remove_nodes_and_edges_from(["predecessor", "node", "successor"])
        assert bulk_graph.number_of_nodes() == 0
        assert bulk_graph.number_of_edges() == 0

        strict_bulk_graph = factory()
        populate_graph(strict_bulk_graph)
        strict_bulk_graph.remove_nodes_from(["node", "node", "predecessor", "successor"])
        assert strict_bulk_graph.number_of_nodes() == 0
        assert strict_bulk_graph.number_of_edges() == 0

        destructive_bulk_graph = factory()
        populate_graph(destructive_bulk_graph)
        destructive_bulk_graph.remove_nodes_from(
            ["predecessor", "predecessor", "node", "successor"], preserve_dependencies=False
        )
        assert destructive_bulk_graph.number_of_nodes() == 0

        dangling_graph = factory()
        populate_graph(dangling_graph)
        edge_count = dangling_graph.number_of_edges()
        with pytest.raises(gr.NodeRemovalError) as dangling_info:
            dangling_graph.remove_nodes_from(["node"])
        assert len(dangling_info.value.edges) == edge_count - 1
        assert dangling_graph.number_of_nodes() == 3
        assert dangling_graph.number_of_edges() == edge_count


def test_destructive_removal_opt_out_discards_dependencies():
    state, predecessor, node, successor = chain_state()
    state.remove_node(node, preserve_dependencies=False)
    state.remove_node(node, preserve_dependencies=False)
    assert state.nodes() == [predecessor, successor]
    assert state.number_of_edges() == 0


def test_start_state_refusal_is_atomic():
    sdfg = dace.SDFG("start_state_atomic")
    start = sdfg.add_state("start", is_start_block=True)
    successor = sdfg.add_state("successor")
    sdfg.add_edge(start, successor, dace.InterstateEdge())
    assert sdfg.start_block is start
    nodes = sdfg.nodes()
    edges = sdfg.edges()
    start_index = sdfg._start_block

    with pytest.raises(gr.NodeRemovalError) as removal_info:
        sdfg.remove_node(start)
    assert len(removal_info.value.edges) == 1
    assert sdfg.nodes() == nodes
    assert sdfg.edges() == edges
    assert sdfg._start_block == start_index
    assert sdfg._cached_start_block is start
    assert sdfg.start_block is start

    sdfg.remove_node_and_edges(start)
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


def test_empty_splice_deduplicates_and_uses_fresh_memlets():
    state, predecessor, node, successor = chain_state()
    second_successor = state.add_tasklet("second_successor", {}, {}, "pass")
    state.add_nedge(predecessor, node, Memlet())
    state.add_nedge(node, second_successor, Memlet())

    state.splice_node(node)
    assert node not in state.nodes()
    assert state.number_of_edges() == 2
    assert [(edge.src, edge.dst) for edge in state.edges()] == [
        (predecessor, successor),
        (predecessor, second_successor),
    ]
    first, second = state.edges()
    assert first.data is not second.data
    assert first.data.is_empty() and second.data.is_empty()


def test_empty_splice_existing_path_guard():
    state, predecessor, node, successor = chain_state()
    existing = state.add_nedge(predecessor, successor, Memlet())
    state.splice_node(node)
    assert state.edges() == [existing]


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
    assert node in state.nodes() and predecessor in state.nodes() and entry in state.nodes()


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
    assert loop_predecessor in loop_state.nodes() and loop_successor in loop_state.nodes()

    scope_sdfg = dace.SDFG("scope_splice")
    scope_state = scope_sdfg.add_state("state")
    entry, exit_node = scope_state.add_map("map", {"i": "0:1"})
    scope_snapshot = state_snapshot(scope_state)
    with pytest.raises(ValueError):
        scope_state.splice_node(entry)
    with pytest.raises(ValueError):
        scope_state.splice_node(exit_node)
    assert_snapshot(scope_state, scope_snapshot)


def test_token_splice_and_mixed_token_refusals():
    sdfg = dace.SDFG("token_splice")
    sdfg.add_datadesc("token", dt.Token())
    state = sdfg.add_state("state")
    predecessor = state.add_tasklet("predecessor", {}, {}, "pass")
    node = state.add_tasklet("node", {}, {}, "pass")
    successor = state.add_tasklet("successor", {}, {}, "pass")
    second_successor = state.add_tasklet("second_successor", {}, {}, "pass")
    state.add_nedge(predecessor, node, Memlet(data="token", subset=sbs.Range([(0, 0, 1)]), volume=1))
    state.add_nedge(node, successor, Memlet(data="token", subset=sbs.Range([(0, 0, 1)]), volume=1))
    state.add_nedge(node, second_successor, Memlet(data="token", subset=sbs.Range([(0, 0, 1)]), volume=1))
    state.remove_node(node)

    assert state.number_of_edges() == 2
    first, second = state.edges()
    assert first.data is not second.data
    assert first.data.subset is not second.data.subset
    assert first.data.data == second.data.data == "token"

    mixed_sdfg = dace.SDFG("mixed_token_splice")
    mixed_sdfg.add_datadesc("token", dt.Token())
    mixed_state = mixed_sdfg.add_state("mixed")
    mixed_predecessor = mixed_state.add_tasklet("predecessor", {}, {}, "pass")
    mixed_node = mixed_state.add_tasklet("node", {}, {}, "pass")
    mixed_successor = mixed_state.add_tasklet("successor", {}, {}, "pass")
    mixed_state.add_nedge(mixed_predecessor, mixed_node, Memlet(data="token", subset=sbs.Range([(0, 0, 1)]), volume=1))
    mixed_state.add_nedge(mixed_node, mixed_successor, Memlet())
    mixed_snapshot = state_snapshot(mixed_state)
    with pytest.raises(NotImplementedError):
        mixed_state.splice_node(mixed_node)
    assert_snapshot(mixed_state, mixed_snapshot)

    different_sdfg = dace.SDFG("different_token_splice")
    different_sdfg.add_datadesc("first_token", dt.Token())
    different_sdfg.add_datadesc("second_token", dt.Token())
    different_state = different_sdfg.add_state("different")
    different_predecessor = different_state.add_tasklet("predecessor", {}, {}, "pass")
    different_node = different_state.add_tasklet("node", {}, {}, "pass")
    different_successor = different_state.add_tasklet("successor", {}, {}, "pass")
    different_state.add_nedge(
        different_predecessor, different_node, Memlet(data="first_token", subset=sbs.Range([(0, 0, 1)]), volume=1)
    )
    different_state.add_nedge(
        different_node, different_successor, Memlet(data="second_token", subset=sbs.Range([(0, 0, 1)]), volume=1)
    )
    different_snapshot = state_snapshot(different_state)
    with pytest.raises(NotImplementedError):
        different_state.splice_node(different_node)
    assert_snapshot(different_state, different_snapshot)


if __name__ == "__main__":
    test_dependency_preserving_default_and_missing_refusal()
    test_isolated_node_removal()
    test_bulk_internal_edges_self_loops_and_duplicates()
    test_bulk_dependency_preservation_is_order_independent()
    test_bulk_discards_internal_real_data_and_preserves_boundary_order()
    test_bulk_late_splice_failure_restores_complete_graph()
    test_bulk_missing_preflight_precedes_dangling_refusal()
    test_self_loop_refusal_reports_unique_edges()
    test_graph_families_isolate_and_legacy_removal()
    test_destructive_removal_opt_out_discards_dependencies()
    test_start_state_refusal_is_atomic()
    test_inline_sinkless_region_discards_unconnectable_exit()
    test_empty_splice_deduplicates_and_uses_fresh_memlets()
    test_empty_splice_existing_path_guard()
    test_splice_add_failure_rolls_back()
    test_splice_rejects_real_data_atomically()
    test_splice_rejects_missing_self_loop_and_scope_nodes()
    test_token_splice_and_mixed_token_refusals()
