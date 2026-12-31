# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests the safe changes to the iteration spaces of maps: what they do, why they refuse, that a refusal leaves the SDFG
as it was, and that the program computes the same result before and after.
"""

import numpy
import pytest

import dace
from dace import SDFG, Memlet, SDFGState, serialize, subsets
from dace.sdfg import nodes
from dace.transformation.refusal import Refusal
from dace.transformation.safe.composition import checking_intermediate_validity, transactional, would_apply
from dace.transformation.safe.maps import (
    expand_map_dimensions,
    interchange_maps,
    merge_nested_maps,
    permute_map_dimensions,
    split_map,
)

N = dace.symbol("N")
M = dace.symbol("M")


def make_program(name: str) -> tuple[SDFG, SDFGState, nodes.MapEntry]:
    """Builds an SDFG with one map over three dimensions, whose result depends on each of the three indices."""
    sdfg = SDFG(name)
    sdfg.add_array("A", [N, M, 4], dace.float64)
    sdfg.add_array("B", [N, M, 4], dace.float64)
    state = sdfg.add_state("compute", is_start_block=True)
    _, map_entry, _ = state.add_mapped_tasklet(
        "weigh",
        {"i": "0:N", "j": "0:M", "k": "0:4"},
        {"value": Memlet("A[i, j, k]")},
        "result = value * (i + 1) + 10 * j - 100 * k",
        {"result": Memlet("B[i, j, k]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg, state, map_entry


def expected_result(A: numpy.ndarray) -> numpy.ndarray:
    i, j, k = numpy.meshgrid(*(numpy.arange(size) for size in A.shape), indexing="ij")
    return A * (i + 1) + 10 * j - 100 * k


def check_result(sdfg: SDFG) -> None:
    """Validates the SDFG, runs it on random input and compares the output with the reference."""
    sdfg.validate()
    rng = numpy.random.default_rng(42)
    A = rng.random((5, 3, 4))
    B = numpy.zeros_like(A)
    sdfg(A=A, B=B, N=5, M=3)
    assert numpy.allclose(B, expected_result(A))


def map_entries(state: SDFGState) -> list[nodes.MapEntry]:
    """Returns the entry nodes of the maps of a state, outermost first."""
    scopes = state.scope_dict()
    entries = [node for node in state.nodes() if isinstance(node, nodes.MapEntry)]

    def depth(node: nodes.Node) -> int:
        return 0 if scopes[node] is None else 1 + depth(scopes[node])

    return sorted(entries, key=depth)


def test_permute_map_dimensions():
    sdfg, state, map_entry = make_program("permute_map_dimensions")
    assert permute_map_dimensions(state, map_entry, ["k", "i", "j"]) is True
    assert map_entry.map.params == ["k", "i", "j"]
    assert str(map_entry.map.range) == "0:4, 0:N, 0:M"
    check_result(sdfg)


def test_permute_map_dimensions_refuses_other_parameters():
    sdfg, state, map_entry = make_program("permute_refuses")
    before = serialize.dumps(sdfg.to_json())
    refusal = permute_map_dimensions(state, map_entry, ["i", "j", "l"])
    assert isinstance(refusal, Refusal)
    assert refusal.reason == "The new order does not consist of the parameters of the map"
    assert not permute_map_dimensions(state, map_entry, ["i", "j", "j"])
    assert not permute_map_dimensions(state, map_entry, ["i", "j"])
    assert serialize.dumps(sdfg.to_json()) == before


@pytest.mark.parametrize("outer_dimensions", [1, 2])
def test_split_and_merge(outer_dimensions: int):
    sdfg, state, map_entry = make_program(f"split_and_merge_{outer_dimensions}")
    outer_entry, inner_entry = split_map(state, map_entry, outer_dimensions)
    assert outer_entry.map.params == ["i", "j", "k"][:outer_dimensions]
    assert inner_entry.map.params == ["i", "j", "k"][outer_dimensions:]
    assert map_entries(state) == [outer_entry, inner_entry]
    check_result(sdfg)

    merged_entry = merge_nested_maps(state, outer_entry, inner_entry)
    assert merged_entry.map.params == ["i", "j", "k"]
    assert map_entries(state) == [merged_entry]
    check_result(sdfg)


@pytest.mark.parametrize("dimensions_per_map", [[1, 1, 1], [1, 2], [2, 1], [3]])
def test_expand_map_dimensions(dimensions_per_map: list[int]):
    name = "_".join(str(count) for count in dimensions_per_map)
    sdfg, state, map_entry = make_program(f"expand_map_dimensions_{name}")
    entries = expand_map_dimensions(state, map_entry, dimensions_per_map)
    assert entries[0] is map_entry
    assert map_entries(state) == entries
    assert [len(entry.map.params) for entry in entries] == dimensions_per_map
    assert [parameter for entry in entries for parameter in entry.map.params] == ["i", "j", "k"]
    sdfg.validate()
    check_result(sdfg)


@pytest.mark.parametrize("dimensions_per_map", [[], [1, 1], [2, 2], [3, 0], [4, -1]])
def test_expand_map_dimensions_refuses_other_dimension_counts(dimensions_per_map: list[int]):
    sdfg, state, map_entry = make_program("expand_map_dimensions_refuses")
    before = serialize.dumps(sdfg.to_json())
    refusal = expand_map_dimensions(state, map_entry, dimensions_per_map)
    assert not refusal
    assert "exactly one map" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before


def test_expand_map_dimensions_connects_inputs_of_ranges():
    """An input that the range of a dimension depends on is connected to the map that gets this dimension."""
    sdfg = SDFG("expand_map_dimensions_range_input")
    sdfg.add_array("A", [8, 8], dace.float64)
    sdfg.add_array("B", [8, 8], dace.float64)
    sdfg.add_array("bound", [1], dace.int32)
    state = sdfg.add_state("compute", is_start_block=True)
    _, map_entry, _ = state.add_mapped_tasklet(
        "double",
        {"i": "0:8", "j": "0:limit"},
        {"value": Memlet("A[i, j]")},
        "result = 2 * value",
        {"result": Memlet("B[i, j]")},
        external_edges=True,
    )
    map_entry.add_in_connector("limit")
    state.add_edge(state.add_read("bound"), None, map_entry, "limit", Memlet("bound[0]"))
    sdfg.validate()

    outer_entry, inner_entry = expand_map_dimensions(state, map_entry, [1, 1])
    assert "limit" not in outer_entry.in_connectors
    assert "limit" in inner_entry.in_connectors
    sdfg.validate()

    A = numpy.random.rand(8, 8)
    B = numpy.zeros((8, 8))
    sdfg(A=A, B=B, bound=numpy.array([5], dtype=numpy.int32))
    assert numpy.allclose(B[:, :5], 2 * A[:, :5])
    assert numpy.all(B[:, 5:] == 0)


def test_split_refuses_empty_map():
    sdfg, state, map_entry = make_program("split_refuses")
    before = serialize.dumps(sdfg.to_json())
    for outer_dimensions in (0, 3, 5):
        refusal = split_map(state, map_entry, outer_dimensions)
        assert isinstance(refusal, Refusal)
        assert refusal.reason == "Both maps need at least one of the dimensions of the map"
    assert serialize.dumps(sdfg.to_json()) == before


@pytest.mark.parametrize("outer_dimensions", [1, 2])
def test_interchange_maps(outer_dimensions: int):
    sdfg, state, map_entry = make_program(f"interchange_maps_{outer_dimensions}")
    outer_entry, inner_entry = split_map(state, map_entry, outer_dimensions)
    new_outer_entry, new_inner_entry = interchange_maps(state, outer_entry, inner_entry)
    assert new_outer_entry.map.params == ["i", "j", "k"][outer_dimensions:]
    assert new_inner_entry.map.params == ["i", "j", "k"][:outer_dimensions]
    assert map_entries(state) == [new_outer_entry, new_inner_entry]
    check_result(sdfg)


def test_merge_refuses_dependent_range():
    sdfg, state, map_entry = make_program("merge_refuses")
    outer_entry, inner_entry = split_map(state, map_entry, 1)
    # A triangular iteration space: the inner map now reads the parameter of the outer one
    inner_entry.map.range = subsets.Range([(0, dace.symbol("i"), 1), (0, 3, 1)])
    before = serialize.dumps(sdfg.to_json())

    refusal = merge_nested_maps(state, outer_entry, inner_entry)
    assert isinstance(refusal, Refusal)
    assert refusal.reason == "The range of the inner map depends on a parameter of the outer map"

    refusal = interchange_maps(state, outer_entry, inner_entry)
    assert refusal.reason == "The two maps cannot be merged into one"
    assert refusal.cause.reason == "The range of the inner map depends on a parameter of the outer map"
    assert would_apply(interchange_maps, state, outer_entry, inner_entry) == refusal
    assert serialize.dumps(sdfg.to_json()) == before


def test_merge_refuses_other_content():
    sdfg, state, map_entry = make_program("merge_refuses_content")
    outer_entry, inner_entry = split_map(state, map_entry, 1)
    # A second tasklet next to the inner map, inside the outer one
    tasklet = state.add_tasklet("beside", {}, {"result"}, "result = 1.0")
    sdfg.add_array("C", [N], dace.float64)
    state.add_nedge(outer_entry, tasklet, Memlet())
    state.add_memlet_path(
        tasklet, state.exit_node(outer_entry), state.add_write("C"), src_conn="result", memlet=Memlet("C[i]")
    )
    sdfg.validate()
    before = serialize.dumps(sdfg.to_json())
    refusal = merge_nested_maps(state, outer_entry, inner_entry)
    assert isinstance(refusal, Refusal)
    assert refusal.reason == "The outer map contains a node other than the inner map"
    assert tasklet in refusal.elements
    assert serialize.dumps(sdfg.to_json()) == before


def test_refusal_after_changes_undoes_them():
    """A composition that refuses after some of its steps were applied leaves no trace of those steps."""

    @transactional
    def split_then_refuse(state: SDFGState, map_entry: nodes.MapEntry) -> Refusal:
        outer_entry, inner_entry = split_map(state, map_entry, 2)
        interchange_maps(state, outer_entry, inner_entry)
        state.sdfg.add_transient("left_over", [2], dace.int32)
        return Refusal("The composition gives up", map_entry)

    sdfg, state, map_entry = make_program("refusal_after_changes")
    before = serialize.dumps(sdfg.to_json())
    nodes_before = state.nodes()
    refusal = split_then_refuse(state, map_entry)
    assert refusal.reason == "The composition gives up"
    assert serialize.dumps(sdfg.to_json()) == before
    assert state.nodes() == nodes_before
    assert "left_over" not in sdfg.arrays
    check_result(sdfg)


def test_intermediate_validity_of_interchange():
    """The interchange passes through valid SDFGs only: after the merge, the reordering and the split."""
    sdfg, state, map_entry = make_program("intermediate_validity")
    with checking_intermediate_validity() as failures:
        outer_entry, inner_entry = split_map(state, map_entry, 1)
        interchange_maps(state, outer_entry, inner_entry)
    assert failures == []


def test_invalid_intermediate_is_recorded():
    @transactional
    def disconnect_tasklet(state: SDFGState) -> bool:
        tasklet = next(node for node in state.nodes() if isinstance(node, nodes.Tasklet))
        for edge in state.in_edges(tasklet):
            state.remove_edge(edge)
        return True

    sdfg, state, _ = make_program("invalid_intermediate")
    with checking_intermediate_validity() as failures:
        assert would_apply(disconnect_tasklet, state) is True
    assert [name for name, _ in failures] == ["disconnect_tasklet"]
    sdfg.validate()


def test_would_apply_changes_nothing():
    sdfg, state, map_entry = make_program("would_apply")
    before = serialize.dumps(sdfg.to_json())
    assert would_apply(split_map, state, map_entry, 1) is True
    assert would_apply(permute_map_dimensions, state, map_entry, ["j", "k", "i"]) is True
    assert not would_apply(split_map, state, map_entry, 3)
    assert serialize.dumps(sdfg.to_json()) == before
    assert map_entries(state) == [map_entry]


if __name__ == "__main__":
    test_permute_map_dimensions()
    test_permute_map_dimensions_refuses_other_parameters()
    test_split_and_merge(1)
    test_split_and_merge(2)
    for dimension_counts in ([1, 1, 1], [1, 2], [2, 1], [3]):
        test_expand_map_dimensions(dimension_counts)
    for dimension_counts in ([], [1, 1], [2, 2], [3, 0], [4, -1]):
        test_expand_map_dimensions_refuses_other_dimension_counts(dimension_counts)
    test_expand_map_dimensions_connects_inputs_of_ranges()
    test_split_refuses_empty_map()
    test_interchange_maps(1)
    test_interchange_maps(2)
    test_merge_refuses_dependent_range()
    test_merge_refuses_other_content()
    test_refusal_after_changes_undoes_them()
    test_intermediate_validity_of_interchange()
    test_invalid_intermediate_is_recorded()
    test_would_apply_changes_nothing()
