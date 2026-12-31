# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests the enumeration of the places at which names occur in an SDFG, on its own and against the functions that
replace names: a name that the enumeration does not find must be one whose replacement changes nothing.
"""

import numpy
import pytest

import dace
from dace import SDFG, InterstateEdge, Memlet, serialize
from dace.sdfg.state import LoopRegion
from dace.transformation.safe import Transaction
from dace.transformation.safe.occurrences import Occurrence, occurrences, uses

N = dace.symbol("N")
M = dace.symbol("M")


def make_program() -> SDFG:
    """Builds an SDFG in which names occur in each kind of place."""
    sdfg = SDFG("occurrences_program")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("fixed", [4], dace.float64)
    sdfg.add_array("unused", [4], dace.float64)
    sdfg.add_symbol("k", dace.int64)
    record = dace.data.Structure(
        {"values": dace.data.Array(dace.float64, [N]), "count": dace.data.Scalar(dace.int32)}, name="Record"
    )
    sdfg.add_datadesc("record", record)

    first = sdfg.add_state("first", is_start_block=True)
    first.add_mapped_tasklet(
        "scale",
        {"i": "0:N"},
        {"value": Memlet("A[i]")},
        "result = value + N",
        {"result": Memlet("record.values[i]")},
        external_edges=True,
    )

    nested = SDFG("nested_program")
    nested.add_array("x", [4], dace.float64)
    nested.add_symbol("inner_size", dace.int64)
    nested_state = nested.add_state("nested_state", is_start_block=True)
    consumer = nested_state.add_tasklet("consume", {"element"}, {}, "pass")
    nested_state.add_edge(nested_state.add_read("x"), None, consumer, "element", Memlet("x[inner_size - 1]"))
    second = sdfg.add_state("second")
    nested_node = second.add_nested_sdfg(nested, {"x"}, {}, symbol_mapping={"inner_size": N + 1})
    second.add_edge(second.add_read("fixed"), None, nested_node, "x", Memlet("fixed[0:4]"))
    sdfg.add_edge(first, second, InterstateEdge(condition="N > 2", assignments={"k": "N + 1"}))

    loop = LoopRegion("loop", "j < k", "j", "j = 0", "j = j + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(second, loop, InterstateEdge())
    loop.add_state("body", is_start_block=True)
    sdfg.validate()
    return sdfg


def places(found: list[Occurrence]) -> set[tuple[str, str]]:
    """Reduces occurrences to the type of their owner and the slot."""
    return {(type(occurrence.owner).__name__, occurrence.slot) for occurrence in found}


def test_uses_of_a_symbol():
    sdfg = make_program()
    assert places(uses(sdfg, "N")) == {
        ("Array", "shape"),
        ("Array", "total_size"),
        ("Map", "range"),
        ("Tasklet", "code"),
        ("Memlet", "subset"),
        ("Memlet", "volume"),
        ("NestedSDFG", "symbol_mapping"),
        ("InterstateEdge", "condition"),
        ("InterstateEdge", "assignments"),
    }
    assert places(uses(sdfg, "k")) == {("LoopRegion", "loop_condition")}
    assert places(uses(sdfg, "k", include_definitions=True)) == {
        ("LoopRegion", "loop_condition"),
        ("SDFG", "symbols"),
        ("InterstateEdge", "assignments"),
    }


def test_uses_of_a_container():
    sdfg = make_program()
    found = uses(sdfg, "A")
    assert places(found) == {("AccessNode", "data"), ("Memlet", "data")}
    # One access node and the two memlets on the way into the map
    assert len(found) == 3
    assert {occurrence.block.label for occurrence in found} == {"first"}
    assert {occurrence.block.label for occurrence in uses(sdfg, "fixed")} == {"second"}
    assert uses(sdfg, "unused") == []
    assert places(uses(sdfg, "unused", include_definitions=True)) == {("Array", "name")}


def test_uses_of_structure_members():
    sdfg = make_program()
    assert places(uses(sdfg, "record.values")) == {("AccessNode", "data"), ("Memlet", "data")}
    # A member cannot be used without its structure
    assert places(uses(sdfg, "record")) == {("AccessNode", "data"), ("Memlet", "data")}
    assert uses(sdfg, "record.count") == []


def test_names_that_are_bound_locally():
    sdfg = make_program()
    assert places(uses(sdfg, "i")) == {("Memlet", "subset")}
    assert places(uses(sdfg, "i", include_definitions=True)) == {("Memlet", "subset"), ("Map", "params")}
    assert places(uses(sdfg, "j", include_definitions=True)) == {
        ("LoopRegion", "loop_variable"),
        ("LoopRegion", "loop_condition"),
        ("LoopRegion", "init_statement"),
        ("LoopRegion", "update_statement"),
    }
    # Connectors belong to their node, and the names of a nested SDFG to the nested SDFG
    for name in ("value", "result", "x", "element", "inner_size"):
        assert uses(sdfg, name, include_definitions=True) == [], name
    nested = next(node.sdfg for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.NestedSDFG))
    assert places(uses(nested, "x", include_definitions=True)) == {
        ("Array", "name"),
        ("AccessNode", "data"),
        ("Memlet", "data"),
    }
    assert places(uses(nested, "inner_size")) == {("Memlet", "subset")}


@dace.program
def loops_and_branches(A: dace.float64[N, M], B: dace.float64[N], threshold: dace.float64):
    total = 0.0
    for i in range(1, N):
        if A[i, 0] > threshold:
            B[i] = A[i, 0] + B[i - 1]
        else:
            B[i] = numpy.sum(A[i, :])
        total += B[i]
    k = 0
    while k < M and total > 0:
        total -= A[0, k]
        k += 1
    return total


@dace.program
def scale_row(x: dace.float64[M], y: dace.float64[M], factor: dace.float64):
    for j in dace.map[0:M]:
        y[j] = factor * x[j] + j


@dace.program
def nested_calls(A: dace.float64[N, M], C: dace.float64[N, M]):
    for i in range(N):
        scale_row(A[i], C[i], 2.0 * i)
    C[:] += numpy.transpose(numpy.transpose(A))


@dace.program
def reductions(A: dace.float64[N, M], out: dace.float64[1], index: dace.int64[N]):
    row_sums = numpy.zeros((N,), dtype=numpy.float64)
    for i, j in dace.map[0:N, 0:M]:
        row_sums[i] += A[i, j]
    out[0] = row_sums[index[0]] + row_sums[N - 1]


PROGRAMS = {
    "handwritten": lambda simplify: make_program(),
    "loops_and_branches": lambda simplify: loops_and_branches.to_sdfg(simplify=simplify),
    "nested_calls": lambda simplify: nested_calls.to_sdfg(simplify=simplify),
    "reductions": lambda simplify: reductions.to_sdfg(simplify=simplify),
}

#: Places in which a name occurs and that ``SDFG.replace`` leaves as they are. The number of executions of a state
#: is an annotation; the replacement of a symbol does not update it.
NOT_REPLACED = {("SDFGState", "executions")}


@pytest.mark.parametrize("program", sorted(PROGRAMS))
@pytest.mark.parametrize("simplify", [False, True])
def test_enumeration_agrees_with_replace(program: str, simplify: bool):
    """
    For every name: the enumeration finds an occurrence exactly if replacing the name changes the SDFG. Checked on
    each SDFG of the program, nested ones included.
    """
    checked = 0
    for sdfg in PROGRAMS[program](simplify).all_sdfgs_recursive():
        found: dict[str, list[Occurrence]] = {}
        for occurrence in occurrences(sdfg):
            if (type(occurrence.owner).__name__, occurrence.slot) not in NOT_REPLACED:
                found.setdefault(occurrence.name, []).append(occurrence)
        candidates = set(found) | sdfg.arrays.keys() | sdfg.symbols.keys() | sdfg.free_symbols
        candidates |= {"a_name_that_occurs_nowhere"}
        before = serialize.dumps(sdfg.to_json())
        for name in sorted(candidates):
            if not name.isidentifier():
                # Members of structures are not names that ``SDFG.replace`` accepts
                continue
            with Transaction(sdfg) as transaction:
                sdfg.replace(name, "a_fresh_name")
                changed = serialize.dumps(sdfg.to_json()) != before
                transaction.rollback()
            assert serialize.dumps(sdfg.to_json()) == before, name
            assert changed == (name in found), (name, found.get(name))
            checked += 1
    assert checked > 5


if __name__ == "__main__":
    test_uses_of_a_symbol()
    test_uses_of_a_container()
    test_uses_of_structure_members()
    test_names_that_are_bound_locally()
    for program_name in sorted(PROGRAMS):
        for simplify_first in (False, True):
            test_enumeration_agrees_with_replace(program_name, simplify_first)
