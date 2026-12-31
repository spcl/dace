# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests of the safe changes to containers, access nodes and names."""

import numpy

import dace
from dace import SDFG, InterstateEdge, Memlet, SDFGState, serialize, symbolic
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.safe.containers import (
    merge_read_access_nodes,
    remove_unused_container,
    split_read_access_node,
)
from dace.transformation.safe.names import rename_container, rename_symbol

N = dace.symbol("N")


def make_program(name: str) -> SDFG:
    """
    Builds an SDFG that doubles ``A`` into the transient ``tmp``, adds 0, 1 and 2 to ``tmp`` in a loop over ``k``,
    and copies ``tmp`` to ``B`` if the transient ``flag`` is set. ``flag`` is read by an interstate edge only, and
    the transient ``unused`` not at all.
    """
    sdfg = SDFG(name)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_transient("tmp", [N], dace.float64)
    sdfg.add_transient("flag", [1], dace.int32)
    sdfg.add_transient("unused", [N], dace.float64)

    first = sdfg.add_state("first", is_start_block=True)
    first.add_mapped_tasklet(
        "double",
        {"i": "0:N"},
        {"value": Memlet("A[i]")},
        "result = 2 * value",
        {"result": Memlet("tmp[i]")},
        external_edges=True,
    )
    set_flag = first.add_tasklet("set_flag", {}, {"result"}, "result = 1")
    first.add_edge(set_flag, "result", first.add_write("flag"), None, Memlet("flag[0]"))

    loop = LoopRegion("loop", "k < 3", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(first, loop, InterstateEdge())
    body = loop.add_state("body", is_start_block=True)
    body.add_mapped_tasklet(
        "add",
        {"i": "0:N"},
        {"value": Memlet("tmp[i]")},
        "result = value + k",
        {"result": Memlet("tmp[i]")},
        external_edges=True,
    )

    last = sdfg.add_state("last")
    sdfg.add_edge(loop, last, InterstateEdge(condition="flag[0] > 0"))
    last.add_mapped_tasklet(
        "copy",
        {"i": "0:N"},
        {"value": Memlet("tmp[i]")},
        "result = value",
        {"result": Memlet("B[i]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def check_result(sdfg: SDFG) -> None:
    """Validates the SDFG, runs it on random input and compares the output with the reference."""
    sdfg.validate()
    A = numpy.random.default_rng(11).random(9)
    B = numpy.zeros(9)
    sdfg(A=A, B=B, N=9)
    assert numpy.allclose(B, 2 * A + 3)


def test_remove_unused_container():
    sdfg = make_program("remove_unused_container")
    assert remove_unused_container(sdfg, "unused") is True
    assert "unused" not in sdfg.arrays
    check_result(sdfg)


def test_remove_unused_container_refuses_used_containers():
    sdfg = make_program("remove_unused_container_refuses")
    before = serialize.dumps(sdfg.to_json())
    for name, reason in (
        ("tmp", "The container is used"),
        # Read by an interstate edge and by no access node
        ("flag", "The container is used"),
        ("A", "part of the interface"),
        ("missing", "no container of this name"),
    ):
        refusal = remove_unused_container(sdfg, name)
        assert not refusal
        assert reason in str(refusal), str(refusal)
        assert serialize.dumps(sdfg.to_json()) == before

    # Without its writer, the flag is still read by the interstate edge
    first = next(state for state in sdfg.states() if state.label == "first")
    for node in list(first.nodes()):
        if (isinstance(node, nodes.Tasklet) and node.label == "set_flag") or (
            isinstance(node, nodes.AccessNode) and node.data == "flag"
        ):
            first.remove_node(node)
    refusal = remove_unused_container(sdfg, "flag")
    assert "The container is used" in str(refusal)
    assert "condition" in str(refusal)


def make_program_with_two_reads(name: str) -> tuple[SDFG, SDFGState, list[nodes.AccessNode]]:
    """Builds an SDFG whose state reads ``A`` through two access nodes, one for each of its two outputs."""
    sdfg = SDFG(name)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_array("first_element", [1], dace.float64)
    state = sdfg.add_state("compute", is_start_block=True)
    state.add_mapped_tasklet(
        "triple",
        {"i": "0:N"},
        {"value": Memlet("A[i]")},
        "result = 3 * value",
        {"result": Memlet("B[i]")},
        external_edges=True,
    )
    take = state.add_tasklet("take", {"value"}, {"result"}, "result = value")
    state.add_edge(state.add_read("A"), None, take, "value", Memlet("A[0]"))
    state.add_edge(take, "result", state.add_write("first_element"), None, Memlet("first_element[0]"))
    sdfg.validate()
    reads = [node for node in state.nodes() if isinstance(node, nodes.AccessNode) and node.data == "A"]
    return sdfg, state, reads


def check_two_reads_result(sdfg: SDFG) -> None:
    sdfg.validate()
    A = numpy.random.default_rng(5).random(7)
    B = numpy.zeros(7)
    first_element = numpy.zeros(1)
    sdfg(A=A, B=B, first_element=first_element, N=7)
    assert numpy.allclose(B, 3 * A)
    assert first_element[0] == A[0]


def test_merge_and_split_read_access_nodes():
    sdfg, state, (kept, merged) = make_program_with_two_reads("merge_and_split_reads")
    check_two_reads_result(sdfg)
    assert merge_read_access_nodes(state, kept, merged) is True
    assert merged not in state.nodes()
    assert state.out_degree(kept) == 2
    check_two_reads_result(sdfg)

    moved = [edge for edge in state.out_edges(kept) if isinstance(edge.dst, nodes.Tasklet)]
    new_node = split_read_access_node(state, kept, moved)
    assert new_node.data == "A"
    assert state.out_degree(kept) == 1 and state.out_degree(new_node) == 1
    check_two_reads_result(sdfg)


def test_merge_and_split_read_access_nodes_refuse():
    sdfg, state, (kept, merged) = make_program_with_two_reads("merge_and_split_reads_refuse")
    written = next(node for node in state.nodes() if isinstance(node, nodes.AccessNode) and node.data == "B")
    other = next(node for node in state.nodes() if isinstance(node, nodes.AccessNode) and node.data == "first_element")
    before = serialize.dumps(sdfg.to_json())
    assert "the same node" in str(merge_read_access_nodes(state, kept, kept))
    assert "only reads from" in str(merge_read_access_nodes(state, written, other))
    assert "only reads from" in str(split_read_access_node(state, written, []))
    foreign_edge = state.in_edges(written)[0]
    assert "does not leave the access node" in str(split_read_access_node(state, kept, [foreign_edge]))
    assert serialize.dumps(sdfg.to_json()) == before

    # Two read nodes of different containers
    sdfg.add_array("C", [N], dace.float64)
    read_of_other_container = state.add_read("C")
    take = next(node for node in state.nodes() if isinstance(node, nodes.Tasklet) and node.label == "take")
    take.add_in_connector("unused_value")
    state.add_edge(read_of_other_container, None, take, "unused_value", Memlet("C[0]"))
    assert "different containers" in str(merge_read_access_nodes(state, kept, read_of_other_container))


def test_rename_container():
    sdfg = make_program("rename_container")
    check_result(sdfg)
    assert rename_container(sdfg, "tmp", "doubled") is True
    assert "tmp" not in sdfg.arrays and "doubled" in sdfg.arrays
    check_result(sdfg)
    # The container that only an interstate edge reads
    assert rename_container(sdfg, "flag", "copy_back") is True
    assert any("copy_back[0] > 0" in edge.data.condition.as_string for edge in sdfg.edges())
    check_result(sdfg)


def test_rename_container_refuses():
    sdfg = make_program("rename_container_refuses")
    before = serialize.dumps(sdfg.to_json())
    for name, new_name, reason in (
        ("tmp", "flag", "The new name is in use"),
        ("tmp", "N", "The new name is in use"),
        ("tmp", "k", "The new name is in use"),
        ("tmp", "i", "The new name is in use"),
        ("tmp", "value", "The new name is in use as a connector"),
        ("tmp", "not a name", "not a valid name"),
        ("tmp", "record.member", "not a valid name"),
        ("A", "input", "part of the interface"),
        ("missing", "found", "no container of this name"),
    ):
        refusal = rename_container(sdfg, name, new_name)
        assert not refusal
        assert reason in str(refusal), str(refusal)
        assert serialize.dumps(sdfg.to_json()) == before


def test_rename_refuses_name_in_code_of_another_language():
    sdfg = make_program("rename_refuses_other_language")
    first = next(state for state in sdfg.states() if state.label == "first")
    tasklet = next(node for node in first.nodes() if isinstance(node, nodes.Tasklet) and node.label == "set_flag")
    tasklet.code = dace.properties.CodeBlock("result = 1; /* tmp is filled next */", dace.Language.CPP)
    before = serialize.dumps(sdfg.to_json())
    refusal = rename_container(sdfg, "tmp", "doubled")
    assert "not written in Python mentions the name" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before


def test_rename_symbol():
    sdfg = make_program("rename_symbol")
    assert rename_symbol(sdfg, "k", "step") is True
    loop = next(block for block in sdfg.nodes() if isinstance(block, LoopRegion))
    assert loop.loop_variable == "step"
    assert "step < 3" in loop.loop_condition.as_string
    check_result(sdfg)
    # Every map of the program has the parameter ``i``
    assert rename_symbol(sdfg, "i", "position") is True
    check_result(sdfg)


def test_rename_symbol_refuses():
    sdfg = make_program("rename_symbol_refuses")
    before = serialize.dumps(sdfg.to_json())
    for name, new_name, reason in (
        ("N", "size", "from outside of the SDFG"),
        ("tmp", "doubled", "not the name of a symbol"),
        ("missing", "found", "does not occur"),
        ("k", "i", "The new name is in use"),
        ("k", "tmp", "The new name is in use"),
    ):
        refusal = rename_symbol(sdfg, name, new_name)
        assert not refusal
        assert reason in str(refusal), str(refusal)
        assert serialize.dumps(sdfg.to_json()) == before


def test_rename_is_undone_if_a_place_is_missed():
    """
    ``SDFG.replace`` does not rename a symbol in the number of executions that is noted on a state. The rename finds
    the place that still has the old name, and leaves the SDFG as it was.
    """
    sdfg = make_program("rename_undone")
    loop = next(block for block in sdfg.nodes() if isinstance(block, LoopRegion))
    body = next(iter(loop.nodes()))
    body.executions = symbolic.pystr_to_symbolic("k + 1")
    before = serialize.dumps(sdfg.to_json())
    refusal = rename_symbol(sdfg, "k", "step")
    assert "not changed in every place" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before


if __name__ == "__main__":
    test_remove_unused_container()
    test_remove_unused_container_refuses_used_containers()
    test_merge_and_split_read_access_nodes()
    test_merge_and_split_read_access_nodes_refuse()
    test_rename_container()
    test_rename_container_refuses()
    test_rename_refuses_name_in_code_of_another_language()
    test_rename_symbol()
    test_rename_symbol_refuses()
    test_rename_is_undone_if_a_place_is_missed()
