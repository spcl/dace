# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests the list of control flow regions of an SDFG, dominators, and searching for loops in regions."""

import random

import networkx as nx
import pytest

import dace
from dace.sdfg import utils as sdutil
from dace.sdfg.analysis import cfg as cfg_analysis
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate.loop_lifting import LoopLifting
from dace.transformation.passes.pattern_matching import match_patterns


def _regions(sdfg: dace.SDFG) -> list[int]:
    return [id(region) for region in sdfg.all_control_flow_regions(recursive=True)]


def _loop(name: str) -> LoopRegion:
    return LoopRegion(name, "i < 10", "i", "i = 0", "i = i + 1")


def test_list_is_updated_when_it_is_used():
    sdfg = dace.SDFG("outer")
    loop = _loop("loop")
    sdfg.add_node(loop, is_start_block=True)
    nested = dace.SDFG("inner")
    nested_loop = _loop("nested_loop")
    nested.add_node(nested_loop, is_start_block=True)
    nested_loop.add_state(is_start_block=True)
    state = loop.add_state(is_start_block=True)
    state.add_nested_sdfg(nested, {}, {})

    for region in (sdfg, loop, nested, nested_loop):
        assert [id(each) for each in region.cfg_list] == _regions(sdfg)
        assert region.cfg_list[region.cfg_id] is region
        assert region.root_sdfg is sdfg

    # A change deep in the tree is visible from every region
    another = _loop("another")
    nested_loop.add_node(another)
    assert [id(each) for each in sdfg.cfg_list] == _regions(sdfg)
    assert sdfg.cfg_list[another.cfg_id] is another


def test_invalidated_list_after_removal():
    sdfg = dace.SDFG("removal")
    first, second = _loop("first"), _loop("second")
    sdfg.add_node(first, is_start_block=True)
    sdfg.add_node(second)
    sdfg.add_edge(first, second, dace.InterstateEdge())
    assert second.cfg_id == 2

    sdfg.remove_node(first)
    second.invalidate_cfg_list()
    assert [id(each) for each in sdfg.cfg_list] == [id(sdfg), id(second)]
    assert second.cfg_id == 1
    assert [id(each) for each in sdfg.reset_cfg_list()] == [id(sdfg), id(second)]


@pytest.mark.parametrize("seed", range(5))
def test_dominators_of_random_graphs(seed: int):
    generator = random.Random(seed)
    sdfg = dace.SDFG("random_graph")
    states = [sdfg.add_state(f"s{i}", is_start_block=(i == 0)) for i in range(20)]
    for i in range(1, 20):
        sdfg.add_edge(states[generator.randrange(i)], states[i], dace.InterstateEdge())
    for _ in range(12):
        source, destination = generator.sample(range(20), 2)
        if destination != 0 and not sdfg.edges_between(states[source], states[destination]):
            sdfg.add_edge(states[source], states[destination], dace.InterstateEdge())

    dominators = cfg_analysis.all_dominators(sdfg)
    for block in states:
        # A block dominates another if the latter cannot be reached without it
        expected = set()
        for other in states:
            if other is not block:
                graph = nx.DiGraph(sdfg.nx)
                graph.remove_node(other)
                if other is states[0] or not nx.has_path(graph, states[0], block):
                    expected.add(other)
        assert dominators[block] == expected


def _add_loop(sdfg: dace.SDFG, rotated: bool):
    before = sdfg.add_state("before", is_start_block=True)
    if rotated:
        body, latch, after = sdfg.add_state("body"), sdfg.add_state("latch"), sdfg.add_state("after")
        sdfg.add_edge(before, body, dace.InterstateEdge(assignments={"i": 0}))
        sdfg.add_edge(body, latch, dace.InterstateEdge(assignments={"i": "i + 1"}))
        sdfg.add_edge(latch, body, dace.InterstateEdge("i < 10"))
        sdfg.add_edge(latch, after, dace.InterstateEdge("not (i < 10)"))
    else:
        guard, body, after = sdfg.add_state("guard"), sdfg.add_state("body"), sdfg.add_state("after")
        sdfg.add_edge(before, guard, dace.InterstateEdge(assignments={"i": 0}))
        sdfg.add_edge(guard, body, dace.InterstateEdge("i < 10"))
        sdfg.add_edge(guard, after, dace.InterstateEdge("not (i < 10)"))
        sdfg.add_edge(body, guard, dace.InterstateEdge(assignments={"i": "i + 1"}))
    sdfg.add_symbol("i", dace.int64)
    return after


@pytest.mark.parametrize("rotated", (False, True))
def test_loops_are_found_next_to_acyclic_regions(rotated: bool):
    sdfg = dace.SDFG("acyclic")
    first, second = sdfg.add_state(is_start_block=True), sdfg.add_state()
    sdfg.add_edge(first, second, dace.InterstateEdge())
    nested = dace.SDFG("cyclic")
    _add_loop(nested, rotated)
    second.add_nested_sdfg(nested, {}, {})

    assert len(list(match_patterns(sdfg, LoopLifting, regions=[sdfg]))) == 0
    matches = list(match_patterns(sdfg, LoopLifting))
    assert len(matches) > 0 and all(match.cfg_id == nested.cfg_id for match in matches)
    assert sdfg.apply_transformations_repeated(LoopLifting) == 1
    assert len([block for block in nested.nodes() if isinstance(block, LoopRegion)]) == 1


def test_loop_with_a_second_exit_is_not_a_loop():
    sdfg = dace.SDFG("second_exit")
    _add_loop(sdfg, False)
    body = next(state for state in sdfg.states() if state.label == "body")
    sdfg.add_edge(body, sdfg.add_state("elsewhere"), dace.InterstateEdge("i == 5"))
    assert not list(match_patterns(sdfg, LoopLifting))


@pytest.mark.parametrize("rotated", (False, True))
def test_immediate_postdominators_of_loop(rotated: bool):
    sdfg = dace.SDFG("postdominators")
    after = _add_loop(sdfg, rotated)
    immediate, every = sdutil.postdominators(sdfg, return_alldoms=True)
    for block in sdfg.nodes():
        if block is not after:
            assert after in every[block] and immediate[block] in every[block]


if __name__ == "__main__":
    test_list_is_updated_when_it_is_used()
    test_invalidated_list_after_removal()
    for i in range(5):
        test_dominators_of_random_graphs(i)
    for rotated_loop in (False, True):
        test_loops_are_found_next_to_acyclic_regions(rotated_loop)
        test_immediate_postdominators_of_loop(rotated_loop)
    test_loop_with_a_second_exit_is_not_a_loop()
