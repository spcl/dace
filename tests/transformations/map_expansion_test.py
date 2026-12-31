# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy
from unittest import mock

import numpy as np
import pytest

import dace
from dace.transformation.dataflow import MapExpansion
from dace.transformation.passes.canonicalize.pipeline import ExpandLoweredMaps


def test_expand_with_inputs():

    @dace.program
    def toexpand(A: dace.float64[4, 2], B: dace.float64[2, 2]):
        for i, j in dace.map[1:3, 0:2]:
            with dace.tasklet:
                a1 << A[i, j]
                a2 << A[i + 1, j]
                a3 << A[i - 1, j]
                b >> B[i - 1, j]
                b = a1 + a2 + a3

    sdfg = toexpand.to_sdfg()
    sdfg.simplify()

    # Init conditions
    sdfg.validate()
    assert len([node for node in sdfg.start_state.nodes() if isinstance(node, dace.nodes.MapEntry)]) == 1
    assert len([node for node in sdfg.start_state.nodes() if isinstance(node, dace.nodes.MapExit)]) == 1

    # Expansion
    assert sdfg.apply_transformations_repeated(MapExpansion) == 1
    sdfg.validate()

    map_entries = set()
    state = sdfg.start_state
    for node in state.nodes():
        if not isinstance(node, dace.nodes.MapEntry):
            continue

        # (Fast) MapExpansion should not add memlet paths for each memlet to a tasklet
        if sdfg.start_state.entry_node(node) is None:
            assert state.in_degree(node) == 1
            assert state.out_degree(node) == 1
            assert len(node.out_connectors) == 1
        else:
            assert state.in_degree(node) == 1
            assert state.out_degree(node) == 3
            assert len(node.out_connectors) == 1

        map_entries.add(node)

    assert len(map_entries) == 2


def test_expand_without_inputs():

    @dace.program
    def toexpand(B: dace.float64[4, 4]):
        for i, j in dace.map[0:4, 0:4]:
            with dace.tasklet:
                b >> B[i, j]
                b = 0

    sdfg = toexpand.to_sdfg()
    sdfg.simplify()

    # Init conditions
    sdfg.validate()
    assert len([node for node in sdfg.start_state.nodes() if isinstance(node, dace.nodes.MapEntry)]) == 1
    assert len([node for node in sdfg.start_state.nodes() if isinstance(node, dace.nodes.MapExit)]) == 1

    # Expansion
    assert sdfg.apply_transformations_repeated(MapExpansion) == 1
    sdfg.validate()

    map_entries = set()
    state = sdfg.start_state
    for node in state.nodes():
        if not isinstance(node, dace.nodes.MapEntry):
            continue

        # (Fast) MapExpansion should not add memlet paths for each memlet to a tasklet
        if state.entry_node(node) is None:
            assert state.in_degree(node) == 0
            assert state.out_degree(node) == 1
            assert len(node.out_connectors) == 0
        else:
            assert state.in_degree(node) == 1
            assert state.out_degree(node) == 1
            assert len(node.out_connectors) == 0

        map_entries.add(node)

    assert len(map_entries) == 2


def test_expand_without_dynamic_inputs():

    @dace.program
    def expansion(A: dace.float32[20, 30, 5], rng: dace.int32[2]):

        @dace.map
        def mymap(i: _[0:20], j: _[rng[0] : rng[1]], k: _[0:5]):
            a << A[i, j, k]
            b >> A[i, j, k]
            b = a * 2

    A = np.random.rand(20, 30, 5).astype(np.float32)
    b = np.array([5, 10], dtype=np.int32)
    expected = A.copy()
    expected[:, 5:10, :] *= 2

    sdfg = expansion.to_sdfg()
    sdfg(A=A, rng=b)
    diff = np.linalg.norm(A - expected)
    print("Difference (before transformation):", diff)

    sdfg.apply_transformations(MapExpansion)

    sdfg(A=A, rng=b)
    expected[:, 5:10, :] *= 2
    diff2 = np.linalg.norm(A - expected)
    print("Difference:", diff2)
    assert (diff <= 1e-5) and (diff2 <= 1e-5)


def test_expand_with_limits():

    @dace.program
    def expansion(A: dace.float32[20, 30, 5]):

        @dace.map
        def mymap(i: _[0:20], j: _[0:30], k: _[0:5]):
            a << A[i, j, k]
            b >> A[i, j, k]
            b = a * 2

    A = np.random.rand(20, 30, 5).astype(np.float32)
    expected = A.copy()
    expected *= 2

    sdfg = expansion.to_sdfg()
    sdfg.simplify()
    sdfg(A=A)
    diff = np.linalg.norm(A - expected)
    print("Difference (before transformation):", diff)

    sdfg.apply_transformations(MapExpansion, options=dict(expansion_limit=1))

    map_entries = set()
    state = sdfg.start_state
    for node in state.nodes():
        if not isinstance(node, dace.nodes.MapEntry):
            continue

        if state.entry_node(node) is None:
            assert state.in_degree(node) == 1
            assert state.out_degree(node) == 1
            assert len(node.out_connectors) == 1
            assert len(node.map.range.ranges) == 1
            assert node.map.range.ranges[0][1] - node.map.range.ranges[0][0] + 1 == 20
        else:
            assert state.in_degree(node) == 1
            assert state.out_degree(node) == 1
            assert len(node.out_connectors) == 1
            assert len(node.map.range.ranges) == 2
            assert [x[1] - x[0] + 1 for x in node.map.range.ranges] == [30, 5]

        map_entries.add(node)

    sdfg(A=A)
    expected *= 2
    diff2 = np.linalg.norm(A - expected)
    print("Difference:", diff2)
    assert (diff <= 1e-5) and (diff2 <= 1e-5)
    assert len(map_entries) == 2


def test_expand_with_dependency_edges():

    @dace.program
    def expansion(A: dace.float32[2], B: dace.float32[2, 2, 2]):
        for i in dace.map[0:2]:
            A[i] = i

            for j, k in dace.map[0:2, 0:2]:
                B[i, j, k] = i * j + k

    sdfg = expansion.to_sdfg()
    sdfg.simplify()
    sdfg.validate()

    # If dependency edges are handled correctly, this should not raise an exception
    try:
        num_app = sdfg.apply_transformations_repeated(MapExpansion)
    except Exception as e:
        assert False, f"MapExpansion failed: {str(e)}"
    assert num_app == 1
    sdfg.validate()

    A = np.random.rand(2).astype(np.float32)
    B = np.random.rand(2, 2, 2).astype(np.float32)
    sdfg(A=A, B=B)

    A_expected = np.array([0, 1], dtype=np.float32)
    B_expected = np.array([[[0, 1], [0, 1]], [[0, 1], [1, 2]]], dtype=np.float32)
    assert np.all(A == A_expected)
    assert np.all(B == B_expected)


def test_collapse_is_clamped_to_the_remaining_dimensions():
    """``collapse(n)`` fuses the next n loops. The first map is reused with fewer parameters, so a
    stale count would emit ``collapse(2)`` on a one-dimensional loop, which no compiler accepts."""
    sdfg = dace.SDFG("expansion_collapse")
    sdfg.add_array("a", (16, 16), dace.float64)
    sdfg.add_array("b", (16, 16), dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    state.add_mapped_tasklet(
        "m",
        {"i": "0:16", "j": "0:16"},
        {"inp": dace.Memlet("a[i, j]")},
        "o = inp * 2.0",
        {"o": dace.Memlet("b[i, j]")},
        schedule=dace.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    entry = next(n for n in state.nodes() if isinstance(n, dace.nodes.MapEntry))
    entry.map.schedule = dace.ScheduleType.CPU_Multicore(collapse=2)

    assert sdfg.apply_transformations(MapExpansion) == 1
    for node in state.nodes():
        if isinstance(node, dace.nodes.MapEntry):
            assert node.map.schedule.attributes().get("collapse", 1) <= len(node.map.params)
    assert "collapse(2)" not in sdfg.generate_code()[0].clean_code

    a = np.random.rand(16, 16)
    b = np.zeros((16, 16))
    sdfg(a=a, b=b)
    assert np.allclose(b, a * 2.0)


def test_split_at_keeps_the_leading_dimensions_in_one_outer_map():
    """``split_at=2`` on ``(i, j, k)``: one outer map over ``(i, j)`` keeping the schedule, one inner over ``k``."""
    sdfg = dace.SDFG("expansion_split_at")
    sdfg.add_array("a", (8, 6, 4), dace.float64)
    sdfg.add_array("b", (8, 6, 4), dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    state.add_mapped_tasklet(
        "m",
        {"i": "0:8", "j": "0:6", "k": "0:4"},
        {"inp": dace.Memlet("a[i, j, k]")},
        "o = inp * 2.0",
        {"o": dace.Memlet("b[i, j, k]")},
        schedule=dace.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    options = dict(split_at=2, inner_schedule=dace.ScheduleType.Sequential)
    assert sdfg.apply_transformations(MapExpansion, options=options) == 1
    maps = sorted(
        (n.map.params, n.map.schedule, state.entry_node(n) is None)
        for n in state.nodes()
        if isinstance(n, dace.nodes.MapEntry)
    )
    assert maps == [
        (["i", "j"], dace.ScheduleType.CPU_Multicore, True),
        (["k"], dace.ScheduleType.Sequential, False),
    ], maps

    a = np.random.rand(8, 6, 4)
    b = np.zeros((8, 6, 4))
    sdfg(a=a, b=b)
    assert np.allclose(b, a * 2.0)


@pytest.mark.parametrize("split_at", [0, 3])
def test_a_split_leaving_no_dimension_on_one_side_is_refused(split_at):
    """``split_at`` outside ``(0, 3)`` on ``(i, j, k)`` splits nothing: refused, not a full expansion instead."""
    sdfg = dace.SDFG(f"expansion_split_at_{split_at}")
    sdfg.add_array("a", (8, 6, 4), dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    state.add_mapped_tasklet(
        "m", {"i": "0:8", "j": "0:6", "k": "0:4"}, {}, "o = 1.0", {"o": dace.Memlet("a[i, j, k]")}, external_edges=True
    )
    assert sdfg.apply_transformations(MapExpansion, options=dict(split_at=split_at)) == 0
    assert [n.map.params for n in state.nodes() if isinstance(n, dace.nodes.MapEntry)] == [["i", "j", "k"]]


def test_the_maps_the_lowering_expands_share_one_record_of_the_facts():
    sdfg = dace.SDFG("many_maps")
    size = dace.symbol("N", dace.int64)
    state = sdfg.add_state()
    for k in range(6):
        sdfg.add_array(f"a{k}", (size, size), dace.float64)
        state.add_mapped_tasklet(
            f"m{k}", {"i": "0:N", "j": "0:N"}, {}, "o = 1.0", {"o": dace.Memlet(f"a{k}[i, j]")}, external_edges=True
        )
    reference = copy.deepcopy(sdfg)
    for entry in [node for node in reference.start_block.nodes() if isinstance(node, dace.nodes.MapEntry)]:
        MapExpansion.apply_to(reference, map_entry=entry)
    with mock.patch.object(dace.SDFG, "facts", autospec=True, side_effect=dace.SDFG.facts) as derived:
        assert ExpandLoweredMaps().apply_pass(sdfg, {}) == 6
    assert derived.call_count == 1
    sdfg.validate()
    edges = [[(str(e.src), str(e.dst), str(e.data)) for e in g.start_block.edges()] for g in (sdfg, reference)]
    assert edges[0] == edges[1]


if __name__ == "__main__":
    test_the_maps_the_lowering_expands_share_one_record_of_the_facts()
    test_expand_with_inputs()
    test_expand_without_inputs()
    test_expand_without_dynamic_inputs()
    test_expand_with_limits()
    test_expand_with_dependency_edges()
    test_collapse_is_clamped_to_the_remaining_dimensions()
    test_split_at_keeps_the_leading_dimensions_in_one_outer_map()
