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
from dace.transformation.safe.composition import can_be_applied, checking_intermediate_validity, transactional
from dace.transformation.safe.maps import (
    expand_map_dimensions,
    interchange_maps,
    merge_nested_maps,
    permute_map_dimensions,
    remove_single_iteration_map,
    remove_singleton_map_dimensions,
    split_map,
    strip_mine_dimension,
    tile_map,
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


def make_program_with_singleton_dimensions(name: str, row: str = "2", column: str = "offset") -> tuple:
    """
    Builds an SDFG with a map over ``i``, ``j`` and ``k``, of which ``j`` and ``k`` have a single point each. The
    result depends on each of the three parameters.

    :param name: The name of the SDFG.
    :param row: The only value of ``j``.
    :param column: The only value of ``k``.
    :return: The SDFG, its state and the entry node of the map.
    """
    sdfg = SDFG(name)
    sdfg.add_array("A", [N, 4, 6], dace.float64)
    sdfg.add_array("B", [N, 4, 6], dace.float64)
    sdfg.add_symbol("offset", dace.int32)
    state = sdfg.add_state("compute", is_start_block=True)
    _, map_entry, _ = state.add_mapped_tasklet(
        "weigh",
        {"i": "0:N", "j": row, "k": column},
        {"value": Memlet("A[i, j, k]")},
        "result = value * (i + 1) + 10 * j - 100 * k",
        {"result": Memlet("B[i, j, k]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg, state, map_entry


def check_singleton_result(sdfg: SDFG, row: int = 2, column: int = 3) -> None:
    """Validates the SDFG, runs it and compares the output with the reference: one row and column are written."""
    sdfg.validate()
    rng = numpy.random.default_rng(7)
    A = rng.random((5, 4, 6))
    B = numpy.zeros_like(A)
    sdfg(A=A, B=B, N=5, offset=column)
    expected = numpy.zeros_like(A)
    expected[:, row, column] = A[:, row, column] * (numpy.arange(5) + 1) + 10 * row - 100 * column
    assert numpy.allclose(B, expected)


@pytest.mark.parametrize("parameters", [["j"], ["k"], ["k", "j"]])
def test_remove_singleton_map_dimensions(parameters: list[str]):
    sdfg, state, map_entry = make_program_with_singleton_dimensions("remove_singleton_" + "_".join(parameters))
    check_singleton_result(sdfg)
    assert remove_singleton_map_dimensions(state, map_entry, parameters) is True
    assert map_entry.map.params == [parameter for parameter in ["i", "j", "k"] if parameter not in parameters]
    assert len(map_entry.map.range.ranges) == len(map_entry.map.params)
    check_singleton_result(sdfg)


def test_remove_singleton_map_dimensions_refuses():
    sdfg, state, map_entry = make_program_with_singleton_dimensions("remove_singleton_refuses")
    before = serialize.dumps(sdfg.to_json())
    for parameters, reason in (
        (["i"], "exactly one point"),
        (["j", "i"], "exactly one point"),
        (["j", "j"], "different parameter"),
        (["missing"], "different parameter"),
    ):
        refusal = remove_singleton_map_dimensions(state, map_entry, parameters)
        assert not refusal
        assert reason in str(refusal), str(refusal)
        assert serialize.dumps(sdfg.to_json()) == before

    sdfg, state, map_entry = make_program_with_singleton_dimensions("remove_singleton_refuses_all", "2")
    map_entry.map.range = subsets.Range([(0, 0, 1), (2, 2, 1), (3, 3, 1)])
    refusal = remove_singleton_map_dimensions(state, map_entry, ["i", "j", "k"])
    assert "at least one dimension" in str(refusal)


def test_singleton_value_is_not_captured_by_the_body():
    """
    The value of the parameter is ``offset``. A tasklet with a variable of this spelling, or a map inside that has a
    parameter of this spelling, would read its own ``offset`` in place of the symbol.
    """
    sdfg, state, map_entry = make_program_with_singleton_dimensions("singleton_capture_by_variable")
    tasklet = next(node for node in state.nodes() if isinstance(node, nodes.Tasklet))
    tasklet.code.as_string = "offset = 1\nresult = value * (i + 1) + 10 * j - 100 * k + offset - 1"
    before = serialize.dumps(sdfg.to_json())
    refusal = remove_singleton_map_dimensions(state, map_entry, ["k"])
    assert "variable of the same spelling" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before
    # The dimension whose value is a number can still be removed
    assert remove_singleton_map_dimensions(state, map_entry, ["j"]) is True
    assert map_entry.map.params == ["i", "k"]

    sdfg = SDFG("singleton_capture_by_map")
    sdfg.add_array("A", [4, 6], dace.float64)
    sdfg.add_array("B", [4, 6], dace.float64)
    sdfg.add_symbol("offset", dace.int32)
    state = sdfg.add_state("compute", is_start_block=True)
    outer_entry, outer_exit = state.add_map("outer", {"k": "offset"})
    inner_entry, inner_exit = state.add_map("inner", {"offset": "0:4"})
    tasklet = state.add_tasklet("copy", {"value"}, {"result"}, "result = value + k")
    state.add_memlet_path(
        state.add_read("A"), outer_entry, inner_entry, tasklet, dst_conn="value", memlet=Memlet("A[offset, k]")
    )
    state.add_memlet_path(
        tasklet, inner_exit, outer_exit, state.add_write("B"), src_conn="result", memlet=Memlet("B[offset, k]")
    )
    sdfg.validate()
    refusal = remove_single_iteration_map(state, outer_entry)
    assert "defines a name of the same spelling" in str(refusal)
    sdfg.validate()


def test_singleton_refuses_descriptor_that_depends_on_the_parameter():
    sdfg = SDFG("singleton_descriptor")
    sdfg.add_array("A", [8, 8], dace.float64)
    sdfg.add_array("B", [8, 8], dace.float64)
    sdfg.add_transient("row", [dace.symbol("k") + 1], dace.float64)
    state = sdfg.add_state("compute", is_start_block=True)
    outer_entry, outer_exit = state.add_map("outer", {"i": "0:8", "k": "5"})
    fill = state.add_tasklet("fill", {"value"}, {"result"}, "result = value")
    use = state.add_tasklet("use", {"value"}, {"result"}, "result = 2 * value")
    row = state.add_access("row")
    state.add_memlet_path(state.add_read("A"), outer_entry, fill, dst_conn="value", memlet=Memlet("A[i, k]"))
    state.add_edge(fill, "result", row, None, Memlet("row[k]"))
    state.add_edge(row, None, use, "value", Memlet("row[k]"))
    state.add_memlet_path(use, outer_exit, state.add_write("B"), src_conn="result", memlet=Memlet("B[i, k]"))
    sdfg.validate()
    refusal = remove_singleton_map_dimensions(state, outer_entry, ["k"])
    assert "descriptor of a container used in the map depends on the parameter" in str(refusal)
    sdfg.validate()


def test_remove_single_iteration_map():
    sdfg, state, map_entry = make_program_with_singleton_dimensions("remove_single_iteration_map")
    outer_entry, inner_entry = split_map(state, map_entry, 1)
    assert remove_singleton_map_dimensions(state, inner_entry, ["j"]) is True
    assert inner_entry.map.params == ["k"]
    assert remove_single_iteration_map(state, inner_entry) is True
    assert map_entries(state) == [outer_entry]
    check_singleton_result(sdfg)

    refusal = remove_single_iteration_map(state, outer_entry)
    assert "exactly one point" in str(refusal)
    check_singleton_result(sdfg)


def test_remove_single_iteration_map_without_inputs():
    """A map that only writes stays inside the map that contains it, and before what follows it."""
    sdfg = SDFG("remove_single_iteration_map_without_inputs")
    sdfg.add_array("B", [6, 3], dace.float64)
    state = sdfg.add_state("compute", is_start_block=True)
    outer_entry, outer_exit = state.add_map("outer", {"i": "0:6"})
    inner_entry, inner_exit = state.add_map("inner", {"k": "2"})
    tasklet = state.add_tasklet("fill", {}, {"result"}, "result = i + 10 * k")
    state.add_edge(outer_entry, None, inner_entry, None, Memlet())
    state.add_edge(inner_entry, None, tasklet, None, Memlet())
    state.add_memlet_path(
        tasklet, inner_exit, outer_exit, state.add_write("B"), src_conn="result", memlet=Memlet("B[i, k]")
    )
    sdfg.validate()
    assert remove_single_iteration_map(state, inner_entry) is True
    assert map_entries(state) == [outer_entry]
    sdfg.validate()
    B = numpy.zeros((6, 3))
    sdfg(B=B)
    expected = numpy.zeros((6, 3))
    expected[:, 2] = numpy.arange(6) + 20
    assert numpy.allclose(B, expected)


def test_remove_single_iteration_map_refuses_dynamic_range_input():
    sdfg = SDFG("remove_single_iteration_map_dynamic_input")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    sdfg.add_array("position", [1], dace.int32)
    state = sdfg.add_state("compute", is_start_block=True)
    _, map_entry, _ = state.add_mapped_tasklet(
        "copy",
        {"i": "start"},
        {"value": Memlet("A[i]")},
        "result = value",
        {"result": Memlet("B[i]")},
        external_edges=True,
    )
    map_entry.add_in_connector("start")
    state.add_edge(state.add_read("position"), None, map_entry, "start", Memlet("position[0]"))
    sdfg.validate()
    before = serialize.dumps(sdfg.to_json())
    refusal = remove_single_iteration_map(state, map_entry)
    assert "from data that enters it" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before


def make_strided_program(name: str) -> tuple[SDFG, SDFGState, nodes.MapEntry]:
    """Builds an SDFG with a map over a strided and an ordinary dimension that sums up neighbours into its output."""
    sdfg = SDFG(name)
    sdfg.add_array("A", [N + 1, M], dace.float64)
    sdfg.add_array("B", [N, M], dace.float64)
    sdfg.add_array("total", [1], dace.float64)
    state = sdfg.add_state("compute", is_start_block=True)
    _, map_entry, _ = state.add_mapped_tasklet(
        "combine",
        {"i": "1:N:2", "j": "0:M"},
        {"here": Memlet("A[i, j]"), "below": Memlet("A[i + 1, j]")},
        "result = here + 2 * below + i - 3 * j\ncontribution = here",
        {"result": Memlet("B[i, j]"), "contribution": Memlet("total[0]", wcr="lambda old, new: old + new")},
        external_edges=True,
        schedule=dace.ScheduleType.Sequential,
    )
    sdfg.validate()
    return sdfg, state, map_entry


def check_strided_result(sdfg: SDFG, rows: int = 11, columns: int = 5) -> None:
    """Validates the SDFG, runs it on random input and compares the output with the reference."""
    sdfg.validate()
    rng = numpy.random.default_rng(3)
    A = rng.random((rows + 1, columns))
    B = numpy.zeros((rows, columns))
    total = numpy.zeros(1)
    sdfg(A=A, B=B, total=total, N=rows, M=columns)
    expected = numpy.zeros_like(B)
    i, j = numpy.meshgrid(numpy.arange(1, rows, 2), numpy.arange(columns), indexing="ij")
    expected[1:rows:2, :] = A[1:rows:2, :] + 2 * A[2 : rows + 1 : 2, :] + i - 3 * j
    assert numpy.allclose(B, expected)
    assert numpy.allclose(total[0], A[1:rows:2, :].sum())


@pytest.mark.parametrize(("parameter", "tile_size"), [("i", 1), ("i", 2), ("i", 3), ("i", 64), ("j", 2)])
def test_strip_mine_dimension(parameter: str, tile_size: int):
    sdfg, state, map_entry = make_strided_program(f"strip_mine_{parameter}_{tile_size}")
    outer_entry = strip_mine_dimension(state, map_entry, parameter, tile_size)
    assert outer_entry.map.params == [f"tile_{parameter}"]
    assert map_entry.map.params == ["i", "j"]
    assert map_entries(state) == [outer_entry, map_entry]
    check_strided_result(sdfg)
    # A size of the dimension that the tile size divides, and one that is smaller than a tile
    check_strided_result(sdfg, rows=13, columns=4)
    check_strided_result(sdfg, rows=2, columns=1)


def test_strip_mine_dimension_refuses():
    sdfg, state, map_entry = make_strided_program("strip_mine_refuses")
    sdfg.add_symbol("unknown_sign", dace.int32)
    before = serialize.dumps(sdfg.to_json())
    for arguments, reason in (
        (("k", 4), "not a parameter of the map"),
        (("i", 0), "positive integer"),
        (("i", -2), "positive integer"),
        (("i", "unknown_sign"), "positive integer"),
        (("j", "M"), "positive integer"),
        (("i", "j + 1"), "positive integer"),
        (("i", 4, "j"), "is in use"),
        (("i", 4, "M"), "is in use"),
        (("i", 4, "A"), "is in use"),
    ):
        refusal = strip_mine_dimension(state, map_entry, *arguments)
        assert not refusal
        assert reason in str(refusal), str(refusal)
        assert serialize.dumps(sdfg.to_json()) == before


def test_strip_mine_dimension_refuses_tile_size_defined_in_the_map_only():
    sdfg, state, map_entry = make_strided_program("strip_mine_refuses_inner_name")
    outer_entry, inner_entry = split_map(state, map_entry, 1)
    positive_parameter = dace.symbol("i", positive=True)
    refusal = strip_mine_dimension(state, outer_entry, "i", positive_parameter)
    assert "not defined around the map" in str(refusal)
    # The parameter of the outer map is defined around the inner map
    tiles_entry = strip_mine_dimension(state, inner_entry, "j", positive_parameter)
    assert map_entries(state) == [outer_entry, tiles_entry, inner_entry]
    check_strided_result(sdfg)


def test_tile_map():
    sdfg, state, map_entry = make_strided_program("tile_map")
    tiles_entry = tile_map(state, map_entry, {"j": 2, "i": 3})
    assert tiles_entry.map.params == ["tile_j", "tile_i"]
    assert map_entries(state) == [tiles_entry, map_entry]
    check_strided_result(sdfg)
    check_strided_result(sdfg, rows=14, columns=7)


def test_tile_map_undoes_the_first_dimension_if_the_second_is_refused():
    sdfg, state, map_entry = make_strided_program("tile_map_refuses")
    before = serialize.dumps(sdfg.to_json())
    refusal = tile_map(state, map_entry, {"j": 2, "i": 0})
    assert "A dimension cannot be split into tiles" in str(refusal)
    assert "positive integer" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before
    assert not tile_map(state, map_entry, {})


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
    assert can_be_applied(interchange_maps, state, outer_entry, inner_entry) == refusal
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
        assert can_be_applied(disconnect_tasklet, state) is True
    assert [name for name, _ in failures] == ["disconnect_tasklet"]
    sdfg.validate()


def test_can_be_applied_changes_nothing():
    sdfg, state, map_entry = make_program("can_be_applied")
    before = serialize.dumps(sdfg.to_json())
    assert can_be_applied(split_map, state, map_entry, 1) is True
    assert can_be_applied(permute_map_dimensions, state, map_entry, ["j", "k", "i"]) is True
    assert not can_be_applied(split_map, state, map_entry, 3)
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
    for singleton_parameters in (["j"], ["k"], ["k", "j"]):
        test_remove_singleton_map_dimensions(singleton_parameters)
    test_remove_singleton_map_dimensions_refuses()
    test_singleton_value_is_not_captured_by_the_body()
    test_singleton_refuses_descriptor_that_depends_on_the_parameter()
    test_remove_single_iteration_map()
    test_remove_single_iteration_map_without_inputs()
    test_remove_single_iteration_map_refuses_dynamic_range_input()
    for strip_mined_parameter, size in (("i", 1), ("i", 2), ("i", 3), ("i", 64), ("j", 2)):
        test_strip_mine_dimension(strip_mined_parameter, size)
    test_strip_mine_dimension_refuses()
    test_strip_mine_dimension_refuses_tile_size_defined_in_the_map_only()
    test_tile_map()
    test_tile_map_undoes_the_first_dimension_if_the_second_is_refused()
    test_split_refuses_empty_map()
    test_interchange_maps(1)
    test_interchange_maps(2)
    test_merge_refuses_dependent_range()
    test_merge_refuses_other_content()
    test_refusal_after_changes_undoes_them()
    test_intermediate_validity_of_interchange()
    test_invalid_intermediate_is_recorded()
    test_can_be_applied_changes_nothing()
