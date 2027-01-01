# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests of the changes that are compositions of safe changes. Every change is checked by running the program before
and after.
"""

import numpy

import dace
from dace import SDFG, InterstateEdge, Memlet, SDFGState
from dace.sdfg import nodes
from dace.transformation.safe.composites import (
    eliminate_copies,
    merge_states_and_eliminate_copies,
    minimize_all_states,
    normalize_map_ranges,
    peel_map_iterations,
    substitute_definitions,
)

N = dace.symbol("N")


@dace.program
def sample_program(A: dace.float64[N], B: dace.float64[N], C: dace.float64[N]):
    scaled = A * 2.0
    shifted = scaled + B
    C[:] = shifted - A
    B[:] = scaled


def run_sample(sdfg: SDFG) -> tuple[numpy.ndarray, numpy.ndarray]:
    sdfg.validate()
    generator = numpy.random.default_rng(21)
    A, B = generator.random(12), generator.random(12)
    C = numpy.zeros(12)
    expected_C = A * 2.0 + B - A
    sdfg(A=A, B=B, C=C, N=12)
    assert numpy.allclose(C, expected_C)
    assert numpy.allclose(B, A * 2.0)
    return B, C


def count_states(sdfg: SDFG) -> int:
    return sum(1 for _ in sdfg.states())


def count_transients(sdfg: SDFG) -> int:
    return sum(1 for descriptor in sdfg.arrays.values() if descriptor.transient)


def test_minimize_all_states():
    sdfg = sample_program.to_sdfg(simplify=False)
    sdfg.name = "composite_minimize_all_states"
    run_sample(sdfg)
    states_before = count_states(sdfg)
    removed = minimize_all_states(sdfg)
    assert removed > 0 and count_states(sdfg) == states_before - removed
    run_sample(sdfg)


def test_eliminate_copies():
    sdfg = sample_program.to_sdfg(simplify=False)
    sdfg.name = "composite_eliminate_copies"
    transients_before = count_transients(sdfg)
    minimize_all_states(sdfg)
    eliminated = eliminate_copies(sdfg)
    assert eliminated > 0 and count_transients(sdfg) == transients_before - eliminated
    run_sample(sdfg)


def test_merge_states_and_eliminate_copies():
    sdfg = sample_program.to_sdfg(simplify=False)
    sdfg.name = "composite_merge_and_eliminate"
    states_before, transients_before = count_states(sdfg), count_transients(sdfg)
    removed_states, eliminated_transients = merge_states_and_eliminate_copies(sdfg)
    # The last statement overwrites B, which an earlier one reads: the two keep their order in two states
    assert count_states(sdfg) == states_before - removed_states == 2
    assert count_transients(sdfg) == transients_before - eliminated_transients < transients_before
    # Nothing is left to do
    assert merge_states_and_eliminate_copies(sdfg) == (0, 0)
    run_sample(sdfg)


def make_program_with_definitions(name: str) -> SDFG:
    """
    Builds an SDFG with three states in a row. The edges assign ``first = N - 2`` and ``second = first + 1``; the
    states after them compute ``B[first] = A[first]`` and ``B[second] = A[second] + first``.
    """
    sdfg = SDFG(name)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    for symbol in ("first", "second"):
        sdfg.add_symbol(symbol, sdfg.symbols["N"])
    states = [sdfg.add_state(label) for label in ("begin", "one", "two")]
    sdfg.add_edge(states[0], states[1], InterstateEdge(assignments={"first": "N - 2"}))
    sdfg.add_edge(states[1], states[2], InterstateEdge(assignments={"second": "first + 1"}))
    copy = states[1].add_tasklet("copy", {"value"}, {"result"}, "result = value")
    states[1].add_edge(states[1].add_read("A"), None, copy, "value", Memlet("A[first]"))
    states[1].add_edge(copy, "result", states[1].add_write("B"), None, Memlet("B[first]"))
    add = states[2].add_tasklet("add", {"value"}, {"result"}, "result = value + first")
    states[2].add_edge(states[2].add_read("A"), None, add, "value", Memlet("A[second]"))
    states[2].add_edge(add, "result", states[2].add_write("B"), None, Memlet("B[second]"))
    sdfg.validate()
    return sdfg


def check_definitions_result(sdfg: SDFG) -> None:
    sdfg.validate()
    A = numpy.random.default_rng(4).random(9)
    B = numpy.zeros(9)
    sdfg(A=A, B=B, N=9)
    expected = numpy.zeros(9)
    expected[7] = A[7]
    expected[8] = A[8] + 7
    assert numpy.allclose(B, expected)


def test_substitute_definitions():
    sdfg = make_program_with_definitions("composite_substitute_definitions")
    check_definitions_result(sdfg)
    assert substitute_definitions(sdfg) == 2
    one, two = (state for state in sdfg.states() if state.label in ("one", "two"))
    assert {str(symbol) for symbol in one.free_symbols} == {"N"}
    # The second state used `first` as well, which the edge into it does not assign
    assert {str(symbol) for symbol in two.free_symbols} == {"N", "first"}
    check_definitions_result(sdfg)


def make_strided_program(name: str) -> tuple[SDFG, SDFGState, nodes.MapEntry]:
    """Builds an SDFG that computes ``B[i, j] = A[i, j] + 10 * i + j`` for every second row from 1 on, and all
    columns from 2 on."""
    sdfg = SDFG(name)
    sdfg.add_array("A", [N, 6], dace.float64)
    sdfg.add_array("B", [N, 6], dace.float64)
    state = sdfg.add_state("compute", is_start_block=True)
    _, map_entry, _ = state.add_mapped_tasklet(
        "weigh",
        {"i": "1:N:2", "j": "2:6"},
        {"value": Memlet("A[i, j]")},
        "result = value + 10 * i + j",
        {"result": Memlet("B[i, j]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg, state, map_entry


def check_strided_result(sdfg: SDFG) -> None:
    sdfg.validate()
    compiled = sdfg.compile()
    for size in (7, 8, 1):
        A = numpy.random.default_rng(6).random((size, 6))
        B = numpy.full((size, 6), -1.0)
        compiled(A=A, B=B, N=size)
        rows, columns = numpy.meshgrid(numpy.arange(size), numpy.arange(6), indexing="ij")
        expected = numpy.full((size, 6), -1.0)
        expected[1::2, 2:] = (A + 10 * rows + columns)[1::2, 2:]
        assert numpy.allclose(B, expected), size


def test_normalize_map_ranges():
    sdfg, state, map_entry = make_strided_program("composite_normalize_map_ranges")
    check_strided_result(sdfg)
    parameters = normalize_map_ranges(state, map_entry)
    assert isinstance(parameters, list) and not set(parameters) & {"i", "j"}
    assert all(begin == 0 and step == 1 for begin, _, step in map_entry.map.range.ranges)
    check_strided_result(sdfg)
    # A map that counts from zero stays as it is
    assert normalize_map_ranges(state, map_entry) == parameters


def test_peel_map_iterations():
    sdfg, state, map_entry = make_strided_program("composite_peel_map_iterations")
    peeled = peel_map_iterations(state, map_entry, "j", 1)
    assert isinstance(peeled, tuple)
    first_column, other_columns = peeled
    assert str(first_column.map.range) == "1:N:2, 2" and str(other_columns.map.range) == "1:N:2, 3:6"
    check_strided_result(sdfg)
    peeled = peel_map_iterations(state, other_columns, "j", 2, from_end=True)
    assert isinstance(peeled, tuple)
    last_columns, middle_columns = peeled
    assert str(last_columns.map.range) == "1:N:2, 4:6" and str(middle_columns.map.range) == "1:N:2, 3"
    check_strided_result(sdfg)
    assert "step other than one" in str(peel_map_iterations(state, map_entry, "i"))


if __name__ == "__main__":
    test_minimize_all_states()
    test_eliminate_copies()
    test_merge_states_and_eliminate_copies()
    test_substitute_definitions()
    test_normalize_map_ranges()
    test_peel_map_iterations()
