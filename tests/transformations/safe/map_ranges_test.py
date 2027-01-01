# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests of the safe changes to the ranges of maps. Every change is checked by running the program before and after.
"""

import numpy
import pytest

import dace
from dace import SDFG, Memlet, SDFGState, serialize, symbolic
from dace.sdfg import nodes
from dace.transformation.safe.composition import can_be_applied
from dace.transformation.safe.map_ranges import (
    merge_map_ranges,
    remove_empty_map,
    reparametrize_map_dimension,
    split_map_range,
)

N = dace.symbol("N")


def make_program(name: str, two_access_nodes: bool = False) -> tuple[SDFG, SDFGState, nodes.MapEntry]:
    """
    Builds an SDFG that computes ``B[i, j] = 2 * (A[i, j] + i + j)`` with a map over ``i`` around a map over ``j``,
    whose body keeps the sum in a transient of its own. ``position`` is a symbol that the program does not use.

    :param two_access_nodes: If True, the body first writes ``A[i, j] + i`` to the transient and then adds ``j``
                             to it, which takes a second access node of the transient.
    """
    sdfg = SDFG(name)
    sdfg.add_array("A", [N, 4], dace.float64)
    sdfg.add_array("B", [N, 4], dace.float64)
    sdfg.add_transient("partial", [1], dace.float64)
    sdfg.add_symbol("position", sdfg.symbols["N"])
    state = sdfg.add_state("compute", is_start_block=True)
    outer_entry, outer_exit = state.add_map("rows", {"i": "0:N"})
    inner_entry, inner_exit = state.add_map("columns", {"j": "0:4"})
    add = state.add_tasklet(
        "add", {"value"}, {"result"}, "result = value + i" if two_access_nodes else "result = value + i + j"
    )
    partial = state.add_access("partial")
    if two_access_nodes:
        first_partial, partial = partial, state.add_access("partial")
        add_column = state.add_tasklet("add_column", {"value"}, {"result"}, "result = value + j")
        state.add_edge(first_partial, None, add_column, "value", Memlet("partial[0]"))
        state.add_edge(add_column, "result", partial, None, Memlet("partial[0]"))
    double = state.add_tasklet("double", {"value"}, {"result"}, "result = 2 * value")
    state.add_memlet_path(
        state.add_read("A"), outer_entry, inner_entry, add, dst_conn="value", memlet=Memlet("A[i, j]")
    )
    state.add_edge(add, "result", first_partial if two_access_nodes else partial, None, Memlet("partial[0]"))
    state.add_edge(partial, None, double, "value", Memlet("partial[0]"))
    state.add_memlet_path(
        double, inner_exit, outer_exit, state.add_write("B"), src_conn="result", memlet=Memlet("B[i, j]")
    )
    sdfg.validate()
    return sdfg, state, outer_entry


def check_result(sdfg: SDFG, positions: tuple[int, ...] = (0,)) -> None:
    """Validates the SDFG, compiles it once and runs it for every given value of ``position``."""
    sdfg.validate()
    compiled = sdfg.compile()
    rows, columns = numpy.meshgrid(numpy.arange(6), numpy.arange(4), indexing="ij")
    for position in positions:
        A = numpy.random.default_rng(3).random((6, 4))
        B = numpy.full((6, 4), -1.0)
        compiled(A=A, B=B, N=6, position=position)
        assert numpy.allclose(B, 2 * (A + rows + columns)), position


def outer_maps(state: SDFGState) -> list[nodes.MapEntry]:
    return [node for node in state.nodes() if isinstance(node, nodes.MapEntry) and state.entry_node(node) is None]


def test_split_and_merge_map_range():
    """
    A map is split at a position that is known when the program runs only. For a position inside of the range,
    below it and above it, the two maps together compute what the map did. Merging them gives one map again.
    """
    sdfg, state, map_entry = make_program("split_map_range")
    check_result(sdfg)
    split = split_map_range(state, map_entry, "i", "position")
    assert isinstance(split, tuple)
    first_entry, second_entry = split
    assert first_entry is map_entry and len(outer_maps(state)) == 2
    # Every run of a body has the transient for itself: the second map has another one
    transients = sorted(name for name, descriptor in sdfg.arrays.items() if descriptor.transient)
    assert len(transients) == 2
    check_result(sdfg, (2, 0, -3, 6, 100))

    assert merge_map_ranges(state, first_entry, second_entry, "i") is True
    assert outer_maps(state) == [map_entry]
    assert sorted(name for name, descriptor in sdfg.arrays.items() if descriptor.transient) == ["partial"]
    check_result(sdfg, (2, 0, -3, 6, 100))


def test_split_at_a_known_position_and_merge_in_either_order():
    sdfg, state, map_entry = make_program("split_map_range_known")
    split = split_map_range(state, map_entry, "i", 2)
    assert isinstance(split, tuple)
    first_entry, second_entry = split
    check_result(sdfg)
    assert merge_map_ranges(state, second_entry, first_entry, "i") is True
    assert outer_maps(state) == [second_entry]
    check_result(sdfg)


def test_split_copies_nested_scopes_and_their_transients():
    """
    The copy of a body with a nested map and a transient with two access nodes has one transient of its own, and
    its inner exit node stands for the map of its inner entry node. The two bodies still count as the same.
    """
    sdfg, state, map_entry = make_program("split_map_range_two_access_nodes", two_access_nodes=True)
    check_result(sdfg)
    first_entry, second_entry = split_map_range(state, map_entry, "i", "position")
    assert sorted(name for name, descriptor in sdfg.arrays.items() if descriptor.transient) == ["partial", "partial_0"]
    for entry in (first_entry, second_entry):
        body = state.scope_subgraph(entry)
        assert len({node.data for node in body.nodes() if isinstance(node, nodes.AccessNode)}) == 1
        for inner_entry in (node for node in body.nodes() if isinstance(node, nodes.MapEntry)):
            assert state.exit_node(inner_entry).map is inner_entry.map
    check_result(sdfg, (2, -3, 100))
    assert merge_map_ranges(state, first_entry, second_entry, "i") is True
    assert sorted(name for name, descriptor in sdfg.arrays.items() if descriptor.transient) == ["partial"]
    check_result(sdfg, (2,))


def test_split_keeps_the_name_of_a_transient_that_is_used_elsewhere():
    """A transient that another state reads is the same data in both maps: it is not replaced in the copy."""
    sdfg, state, map_entry = make_program("split_map_range_shared_transient")
    sdfg.add_array("C", [1], dace.float64)
    after = sdfg.add_state_after(state, "read_afterwards")
    after.add_edge(after.add_read("partial"), None, after.add_write("C"), None, Memlet("partial[0]"))
    sdfg.validate()
    first_entry, second_entry = split_map_range(state, map_entry, "i", "position")
    assert [name for name, descriptor in sdfg.arrays.items() if descriptor.transient] == ["partial"]
    assert sum(1 for node in state.data_nodes() if node.data == "partial") == 2
    sdfg.validate()
    assert merge_map_ranges(state, first_entry, second_entry, "i") is True
    sdfg.validate()


def test_split_map_range_refuses():
    sdfg, state, map_entry = make_program("split_map_range_refusals")
    before = serialize.dumps(sdfg.to_json())
    assert "not a parameter of the map" in str(split_map_range(state, map_entry, "j", 2))
    assert "not known to be a whole number" in str(split_map_range(state, map_entry, "i", "N / 2"))
    assert "not defined around the map" in str(split_map_range(state, map_entry, "i", "undefined_name"))
    map_entry.map.range[0] = (0, N - 1, 2)
    before = serialize.dumps(sdfg.to_json())
    assert "step other than one" in str(split_map_range(state, map_entry, "i", 2))
    assert serialize.dumps(sdfg.to_json()) == before


def test_merge_map_ranges_refuses():
    sdfg, state, map_entry = make_program("merge_map_ranges_refusals")
    first_entry, second_entry = split_map_range(state, map_entry, "i", 2)
    inner_entry = next(
        node for node in state.nodes() if isinstance(node, nodes.MapEntry) and node.map.label == "columns"
    )
    assert "not different maps of the same scope" in str(merge_map_ranges(state, first_entry, inner_entry, "i"))

    # A gap between the two ranges
    adjacent = second_entry.map.range.ranges[0]
    second_entry.map.range[0] = (4, N - 1, 1)
    assert "begin right after the other ends" in str(merge_map_ranges(state, first_entry, second_entry, "i"))
    second_entry.map.range[0] = adjacent

    # Another body
    tasklet = next(
        node
        for node in state.scope_subgraph(second_entry).nodes()
        if isinstance(node, nodes.Tasklet) and node.label == "double"
    )
    code = tasklet.code.as_string
    tasklet.code.as_string = "result = 3 * value"
    before = serialize.dumps(sdfg.to_json())
    assert "do not have the same body" in str(merge_map_ranges(state, first_entry, second_entry, "i"))
    assert serialize.dumps(sdfg.to_json()) == before
    tasklet.code.as_string = code
    assert merge_map_ranges(state, first_entry, second_entry, "i") is True
    check_result(sdfg)


def make_strided_program(name: str) -> tuple[SDFG, SDFGState, nodes.MapEntry]:
    """Builds an SDFG that computes ``B[i] = A[i] + i`` for every second ``i`` from 3 on."""
    sdfg = SDFG(name)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_symbol("position", sdfg.symbols["N"])
    state = sdfg.add_state("compute", is_start_block=True)
    _, map_entry, _ = state.add_mapped_tasklet(
        "add_index",
        {"i": "3:N:2"},
        {"value": Memlet("A[i]")},
        "result = value + i",
        {"result": Memlet("B[i]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg, state, map_entry


def check_strided_result(sdfg: SDFG, sizes: tuple[int, ...] = (10, 11, 3, 2)) -> None:
    sdfg.validate()
    compiled = sdfg.compile()
    for size in sizes:
        A = numpy.random.default_rng(5).random(size)
        B = numpy.full(size, -1.0)
        compiled(A=A, B=B, N=size, position=7)
        expected = numpy.full(size, -1.0)
        expected[3::2] = A[3::2] + numpy.arange(size)[3::2]
        assert numpy.allclose(B, expected), size


def count_points(map_entry: nodes.MapEntry, size: int) -> int:
    """Counts the points of the first dimension of a map for a given value of ``N`` and 7 for ``position``."""
    values = {symbolic.pystr_to_symbolic("N"): size, symbolic.pystr_to_symbolic("position"): 7}
    begin, end, step = (int(symbolic.pystr_to_symbolic(bound).subs(values)) for bound in map_entry.map.range.ranges[0])
    return len(range(begin, end + 1, step))


def test_reparametrize_to_count_from_zero():
    sdfg, state, map_entry = make_strided_program("count_from_zero")
    check_strided_result(sdfg)
    new_parameter = reparametrize_map_dimension(state, map_entry, "i", scale=2, offset=3)
    assert isinstance(new_parameter, str)
    assert map_entry.map.params == [new_parameter]
    begin, _, step = map_entry.map.range.ranges[0]
    assert (begin, step) == (0, 1)
    # Also a range without points keeps its number of points: none
    assert [count_points(map_entry, size) for size in range(12)] == [len(range(3, size, 2)) for size in range(12)]
    check_strided_result(sdfg)


def test_reparametrize_shifts_a_range():
    sdfg, state, map_entry = make_strided_program("shift_range")
    new_parameter = reparametrize_map_dimension(state, map_entry, "i", offset="position - 1", new_parameter="shifted")
    assert new_parameter == "shifted"
    assert str(map_entry.map.range) == "4 - position:N - position + 1:2"
    assert [count_points(map_entry, size) for size in range(12)] == [len(range(3, size, 2)) for size in range(12)]
    check_strided_result(sdfg)


def test_reparametrize_refuses():
    sdfg, state, map_entry = make_strided_program("reparametrize_refusals")
    before = serialize.dumps(sdfg.to_json())
    assert "not known to divide the step" in str(reparametrize_map_dimension(state, map_entry, "i", scale=3))
    assert "offset plus a multiple of the scale" in str(reparametrize_map_dimension(state, map_entry, "i", scale=2))
    refusal = reparametrize_map_dimension(state, map_entry, "i", offset="i")
    assert "not defined around the map" in str(refusal)
    refusal = reparametrize_map_dimension(state, map_entry, "i", offset=1, new_parameter="N")
    assert "name for the new parameter is in use" in str(refusal)
    refusal = reparametrize_map_dimension(state, map_entry, "i", offset=1, new_parameter="value")
    assert "A tasklet has a connector or a variable of the same spelling" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before


def make_program_with_empty_map(name: str, rows: str = "5:3") -> tuple[SDFG, SDFGState, nodes.MapEntry]:
    """Builds an SDFG with a map that computes ``C = 2 * A`` and a map over the given rows that overwrites ``B``."""
    sdfg = SDFG(name)
    for container in ("A", "B", "C"):
        sdfg.add_array(container, [N], dace.float64)
    state = sdfg.add_state("compute", is_start_block=True)
    source = state.add_read("A")
    state.add_mapped_tasklet(
        "double",
        {"i": "0:N"},
        {"value": Memlet("A[i]")},
        "result = 2 * value",
        {"result": Memlet("C[i]")},
        input_nodes={"A": source},
        external_edges=True,
    )
    _, map_entry, _ = state.add_mapped_tasklet(
        "overwrite",
        {"i": rows},
        {"value": Memlet("A[i]")},
        "result = value - 1",
        {"result": Memlet("B[i]")},
        input_nodes={"A": source},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg, state, map_entry


def check_result_with_empty_map(sdfg: SDFG) -> None:
    sdfg.validate()
    A = numpy.random.default_rng(9).random(8)
    B = numpy.full(8, -1.0)
    C = numpy.zeros(8)
    sdfg(A=A, B=B, C=C, N=8)
    assert numpy.allclose(B, -1.0)
    assert numpy.allclose(C, 2 * A)


@pytest.mark.parametrize("rows", ["5:3", "N:N - 2"])
def test_remove_empty_map(rows: str):
    sdfg, state, map_entry = make_program_with_empty_map("remove_empty_map_" + str(len(rows)), rows)
    check_result_with_empty_map(sdfg)
    assert remove_empty_map(state, map_entry) is True
    assert [node.map.label for node in outer_maps(state)] == ["double_map"]
    assert not any(node.data == "B" for node in state.data_nodes())
    check_result_with_empty_map(sdfg)


def test_remove_empty_map_refuses():
    sdfg, state, map_entry = make_program_with_empty_map("remove_map_that_may_run", "0:N")
    assert "No dimension of the map is known to be without points" in str(remove_empty_map(state, map_entry))

    # The map is all that orders a write of A before a read of B
    sdfg, state, map_entry = make_program_with_empty_map("remove_map_that_orders", "5:3")
    written = next(edge.dst for edge in state.out_edges(state.exit_node(map_entry)))
    source = next(edge.src for edge in state.in_edges(map_entry))
    producer = state.add_tasklet("produce", {}, {"result"}, "result = 1")
    state.add_edge(producer, "result", source, None, Memlet("A[0]"))
    consumer = state.add_tasklet("consume", {"value"}, {"result"}, "result = value")
    state.add_edge(written, None, consumer, "value", Memlet("B[0]"))
    state.add_edge(consumer, "result", state.add_write("C"), None, Memlet("C[0]"))
    before = serialize.dumps(sdfg.to_json())
    assert "Only the map kept two nodes of the state in order" in str(remove_empty_map(state, map_entry))
    assert serialize.dumps(sdfg.to_json()) == before


def test_asking_changes_nothing():
    """Asking whether a change can be made makes it and undoes it: the program is as it was."""
    sdfg, state, map_entry = make_program("ask_about_ranges")
    before = serialize.dumps(sdfg.to_json())
    assert can_be_applied(split_map_range, state, map_entry, "i", "position")
    assert can_be_applied(reparametrize_map_dimension, state, map_entry, "i", 1, "position")
    assert serialize.dumps(sdfg.to_json()) == before

    first_entry, second_entry = split_map_range(state, map_entry, "i", "position")
    before = serialize.dumps(sdfg.to_json())
    assert can_be_applied(merge_map_ranges, state, first_entry, second_entry, "i")
    assert serialize.dumps(sdfg.to_json()) == before
    check_result(sdfg, (3,))

    sdfg, state, map_entry = make_program_with_empty_map("ask_about_empty_map")
    before = serialize.dumps(sdfg.to_json())
    assert can_be_applied(remove_empty_map, state, map_entry)
    assert serialize.dumps(sdfg.to_json()) == before


if __name__ == "__main__":
    test_split_and_merge_map_range()
    test_split_at_a_known_position_and_merge_in_either_order()
    test_split_copies_nested_scopes_and_their_transients()
    test_split_keeps_the_name_of_a_transient_that_is_used_elsewhere()
    test_split_map_range_refuses()
    test_merge_map_ranges_refuses()
    test_reparametrize_to_count_from_zero()
    test_reparametrize_shifts_a_range()
    test_reparametrize_refuses()
    test_remove_empty_map("5:3")
    test_remove_empty_map("N:N - 2")
    test_remove_empty_map_refuses()
    test_asking_changes_nothing()
