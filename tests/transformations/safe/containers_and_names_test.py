# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests of the safe changes to containers, access nodes and names."""

import numpy

import dace
from dace import SDFG, InterstateEdge, Memlet, SDFGState, serialize, symbolic
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.dataflow import InMergeArrays, MergeSourceSinkArrays, OutMergeArrays
from dace.transformation.safe.composition import checking_direct_changes
from dace.transformation.safe.containers import (
    consolidate_scope_edges,
    merge_read_access_nodes,
    merge_write_access_nodes,
    remove_unused_container,
    split_read_access_node,
    split_write_access_node,
)
from dace.transformation.safe.names import rename_container, rename_symbol, substitute_definition
from dace.transformation.safe.transaction import Transaction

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


def make_program_with_two_writes(name: str) -> tuple[SDFG, SDFGState, list[nodes.AccessNode]]:
    """Builds an SDFG whose state writes ``B[1:N]`` in a map and ``B[0]`` in a tasklet, through two access nodes."""
    sdfg = SDFG(name)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    state = sdfg.add_state("compute", is_start_block=True)
    source = state.add_read("A")
    state.add_mapped_tasklet(
        "triple",
        {"i": "1:N"},
        {"value": Memlet("A[i]")},
        "result = 3 * value",
        {"result": Memlet("B[i]")},
        input_nodes={"A": source},
        external_edges=True,
    )
    negate = state.add_tasklet("negate", {"value"}, {"result"}, "result = -value")
    state.add_edge(source, None, negate, "value", Memlet("A[0]"))
    state.add_edge(negate, "result", state.add_write("B"), None, Memlet("B[0]"))
    sdfg.validate()
    writes = [node for node in state.nodes() if isinstance(node, nodes.AccessNode) and node.data == "B"]
    return sdfg, state, writes


def check_two_writes_result(sdfg: SDFG) -> None:
    sdfg.validate()
    A = numpy.random.default_rng(6).random(7)
    B = numpy.zeros(7)
    sdfg(A=A, B=B, N=7)
    assert numpy.allclose(B[1:], 3 * A[1:])
    assert B[0] == -A[0]


def test_merge_and_split_write_access_nodes():
    sdfg, state, (kept, merged) = make_program_with_two_writes("merge_and_split_writes")
    check_two_writes_result(sdfg)
    assert merge_write_access_nodes(state, kept, merged) is True
    assert merged not in state.nodes()
    assert state.in_degree(kept) == 2
    check_two_writes_result(sdfg)

    moved = [edge for edge in state.in_edges(kept) if isinstance(edge.src, nodes.Tasklet)]
    new_node = split_write_access_node(state, kept, moved)
    assert new_node.data == "B"
    assert state.in_degree(kept) == 1 and state.in_degree(new_node) == 1
    check_two_writes_result(sdfg)


def test_merge_and_split_write_access_nodes_refuse():
    sdfg, state, (kept, merged) = make_program_with_two_writes("merge_and_split_writes_refuse")
    read = next(node for node in state.nodes() if isinstance(node, nodes.AccessNode) and node.data == "A")
    before = serialize.dumps(sdfg.to_json())
    assert "the same node" in str(merge_write_access_nodes(state, kept, kept))
    assert "only writes to" in str(merge_write_access_nodes(state, kept, read))
    assert "only writes to" in str(split_write_access_node(state, read, []))
    assert "does not enter the access node" in str(split_write_access_node(state, kept, state.in_edges(merged)))
    merged.setzero = True
    assert "sets the container to zero" in str(merge_write_access_nodes(state, kept, merged))
    merged.setzero = False
    assert serialize.dumps(sdfg.to_json()) == before


def test_merge_source_sink_arrays_is_certified():
    """The transformation merges all read nodes and all write nodes of a container, through safe changes only."""
    sdfg, state, _ = make_program_with_two_writes("merge_source_sink_writes")
    assert MergeSourceSinkArrays.certified
    with checking_direct_changes() as direct_changes:
        assert sdfg.apply_transformations_repeated(MergeSourceSinkArrays) == 1
    assert direct_changes == []
    assert sum(1 for node in state.data_nodes() if node.data == "B") == 1
    check_two_writes_result(sdfg)

    sdfg, state, _ = make_program_with_two_reads("merge_source_sink_reads")
    assert sdfg.apply_transformations_repeated(MergeSourceSinkArrays) == 1
    assert sum(1 for node in state.data_nodes() if node.data == "A") == 1
    check_two_reads_result(sdfg)
    assert sdfg.apply_transformations_repeated(MergeSourceSinkArrays) == 0


def make_program_with_duplicates_at_a_map(name: str) -> tuple[SDFG, SDFGState, nodes.MapEntry]:
    """
    Builds an SDFG with one map that reads ``A`` through two access nodes and writes ``C`` through two access nodes:
    ``C[i] = A[i] + A[N - 1 - i]`` and ``C[i + N] = A[i] - A[N - 1 - i]``.
    """
    sdfg = SDFG(name)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("C", [2 * N], dace.float64)
    state = sdfg.add_state("compute", is_start_block=True)
    map_entry, map_exit = state.add_map("combine", {"i": "0:N"})
    tasklet = state.add_tasklet(
        "combine", {"front", "back"}, {"total", "difference"}, "total = front + back\ndifference = front - back"
    )
    state.add_memlet_path(state.add_read("A"), map_entry, tasklet, dst_conn="front", memlet=Memlet("A[i]"))
    state.add_memlet_path(state.add_read("A"), map_entry, tasklet, dst_conn="back", memlet=Memlet("A[N - 1 - i]"))
    state.add_memlet_path(tasklet, map_exit, state.add_write("C"), src_conn="total", memlet=Memlet("C[i]"))
    state.add_memlet_path(tasklet, map_exit, state.add_write("C"), src_conn="difference", memlet=Memlet("C[i + N]"))
    sdfg.validate()
    return sdfg, state, map_entry


def check_duplicates_result(sdfg: SDFG) -> None:
    sdfg.validate()
    A = numpy.random.default_rng(11).random(6)
    C = numpy.zeros(12)
    sdfg(A=A, C=C, N=6)
    assert numpy.allclose(C[:6], A + A[::-1])
    assert numpy.allclose(C[6:], A - A[::-1])


def test_consolidate_scope_edges():
    sdfg, state, map_entry = make_program_with_duplicates_at_a_map("consolidate_scope_edges")
    map_exit = state.exit_node(map_entry)
    check_duplicates_result(sdfg)
    # The two edges into the map come from different access nodes: either may be what orders the map after a write
    before = serialize.dumps(sdfg.to_json())
    refusal = consolidate_scope_edges(state, map_entry)
    assert "reads a container through more than one access node" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before

    first, second = (node for node in state.data_nodes() if node.data == "A")
    assert merge_read_access_nodes(state, first, second) is True
    with Transaction(sdfg, check_rollback=True) as transaction:
        assert consolidate_scope_edges(state, map_entry) == 1
        assert consolidate_scope_edges(state, map_exit) == 1
        transaction.rollback()
    assert consolidate_scope_edges(state, map_entry) == 1
    assert consolidate_scope_edges(state, map_exit) == 1
    assert len(map_entry.in_connectors) == 1 and len(map_exit.out_connectors) == 1
    assert [node.data for node in state.data_nodes()].count("C") == 1
    check_duplicates_result(sdfg)
    assert consolidate_scope_edges(state, map_entry) == 0


def test_merge_arrays_at_a_map_are_certified():
    """``InMergeArrays`` and ``OutMergeArrays`` leave one access node and one connector, through safe changes only."""
    sdfg, state, map_entry = make_program_with_duplicates_at_a_map("merge_arrays_at_a_map")
    map_exit = state.exit_node(map_entry)
    assert InMergeArrays.certified and OutMergeArrays.certified
    with checking_direct_changes() as direct_changes:
        assert sdfg.apply_transformations_repeated([InMergeArrays, OutMergeArrays]) == 2
    assert direct_changes == []
    assert sorted(node.data for node in state.data_nodes()) == ["A", "C"]
    assert len(map_entry.in_connectors) == 1 and len(map_exit.out_connectors) == 1
    check_duplicates_result(sdfg)


def test_merge_read_access_node_into_one_that_is_written():
    """
    A read of a container through a second access node joins the node that the state writes to only if what reads
    from it already runs after that node.
    """
    sdfg = SDFG("merge_read_into_written")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_array("C", [1], dace.float64)
    state = sdfg.add_state("compute", is_start_block=True)
    fill = state.add_tasklet("fill", {}, {"result"}, "result = 7")
    written = state.add_access("A")
    state.add_edge(fill, "result", written, None, Memlet("A[0]"))
    add = state.add_tasklet("add", {"first", "second"}, {"result"}, "result = first + second")
    state.add_edge(written, None, add, "first", Memlet("A[0]"))
    other_read = state.add_read("A")
    state.add_edge(other_read, None, add, "second", Memlet("A[1]"))
    state.add_edge(add, "result", state.add_write("B"), None, Memlet("B[0]"))
    unordered_read = state.add_read("A")
    copy = state.add_tasklet("copy", {"value"}, {"result"}, "result = value")
    state.add_edge(unordered_read, None, copy, "value", Memlet("A[2]"))
    state.add_edge(copy, "result", state.add_write("C"), None, Memlet("C[0]"))
    sdfg.validate()

    refusal = merge_read_access_nodes(state, written, unordered_read)
    assert "reads the container without running after the node that is written" in str(refusal)
    assert merge_read_access_nodes(state, written, other_read) is True
    sdfg.validate()
    A = numpy.arange(4, dtype=numpy.float64)
    B = numpy.zeros(4)
    C = numpy.zeros(1)
    sdfg(A=A, B=B, C=C, N=4)
    assert B[0] == 8.0 and C[0] == 2.0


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


def make_program_with_definition(name: str, value: str = "2 * N + shift") -> tuple[SDFG, list[SDFGState]]:
    """
    Builds an SDFG whose only edge assigns the symbol ``offset``; the state after it computes
    ``B[i] = A[i + offset] + offset`` and hands ``offset`` to a nested SDFG that writes it to ``C``.
    """
    sdfg = SDFG(name)
    sdfg.add_array("A", [4 * N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_array("C", [1], dace.int64)
    for symbol in ("offset", "shift", "i"):
        sdfg.add_symbol(symbol, sdfg.symbols["N"])
    first = sdfg.add_state("first", is_start_block=True)
    second = sdfg.add_state("second")
    sdfg.add_edge(first, second, InterstateEdge(assignments={"offset": value}))
    second.add_mapped_tasklet(
        "shifted",
        {"i": "0:N"},
        {"value": Memlet("A[i + offset]")},
        "result = value + offset",
        {"result": Memlet("B[i]")},
        external_edges=True,
    )
    inner = SDFG("inner")
    inner.add_array("output", [1], dace.int64)
    inner.add_symbol("given", dace.int64)
    inner_state = inner.add_state("write", is_start_block=True)
    tasklet = inner_state.add_tasklet("write", {}, {"result"}, "result = given")
    inner_state.add_edge(tasklet, "result", inner_state.add_write("output"), None, Memlet("output[0]"))
    nested = second.add_nested_sdfg(inner, {}, {"output"}, symbol_mapping={"given": "offset"})
    second.add_edge(nested, "output", second.add_write("C"), None, Memlet("C[0]"))
    sdfg.validate()
    return sdfg, [first, second]


def check_definition_result(sdfg: SDFG) -> None:
    sdfg.validate()
    A = numpy.random.default_rng(7).random(20)
    B = numpy.zeros(5)
    C = numpy.zeros(1, dtype=numpy.int64)
    sdfg(A=A, B=B, C=C, N=5, shift=1)
    assert numpy.allclose(B, A[11:16] + 11)
    assert C[0] == 11


def test_substitute_definition():
    sdfg, (first, second) = make_program_with_definition("substitute_definition")
    check_definition_result(sdfg)
    (edge,) = sdfg.edges()
    assert substitute_definition(edge, "offset") is True
    # The state no longer mentions the symbol, and the edge still assigns it
    assert "offset" not in {str(symbol) for symbol in second.free_symbols}
    assert edge.data.assignments == {"offset": "2 * N + shift"}
    nested = next(node for node in second.nodes() if isinstance(node, nodes.NestedSDFG))
    assert symbolic.pystr_to_symbolic(nested.symbol_mapping["given"]) == symbolic.pystr_to_symbolic("2 * N + shift")
    check_definition_result(sdfg)


def test_substitute_definition_refuses():
    sdfg, (first, second) = make_program_with_definition("substitute_definition_refusals")
    (edge,) = sdfg.edges()
    before = serialize.dumps(sdfg.to_json())
    assert "does not assign the symbol" in str(substitute_definition(edge, "shift"))

    # Another way into the state: the symbol may hold another value there
    other = sdfg.add_state("other")
    sdfg.add_edge(other, second, InterstateEdge(assignments={"offset": "1"}))
    assert "not the only way into the state" in str(substitute_definition(edge, "offset"))

    # A value that an integer symbol does not hold as it is written
    sdfg, _ = make_program_with_definition("substitute_definition_of_a_quotient", "N / 2")
    (edge,) = sdfg.edges()
    assert "not an integer polynomial" in str(substitute_definition(edge, "offset"))

    # A value that is computed from what the same edge changes
    sdfg, _ = make_program_with_definition("substitute_definition_of_itself", "offset + 1")
    (edge,) = sdfg.edges()
    assert "depends on a symbol that the same edge assigns" in str(substitute_definition(edge, "offset"))

    # A map of the state that uses the name of the symbol for its own parameter
    sdfg, (first, second) = make_program_with_definition("substitute_definition_shadowed")
    (edge,) = sdfg.edges()
    shadowing_entry, shadowing_exit = second.add_map("shadowing", {"offset": "0:2"})
    tasklet = second.add_tasklet("write_parameter", {}, {"result"}, "result = offset")
    second.add_edge(shadowing_entry, None, tasklet, None, Memlet())
    second.add_memlet_path(tasklet, shadowing_exit, second.add_write("C"), src_conn="result", memlet=Memlet("C[0]"))
    before = serialize.dumps(sdfg.to_json())
    assert "A scope defines a name of the same spelling" in str(substitute_definition(edge, "offset"))
    assert serialize.dumps(sdfg.to_json()) == before

    # A name of the value that means something else where the symbol is used
    sdfg, (first, second) = make_program_with_definition("substitute_definition_captured", "2 * i")
    (edge,) = sdfg.edges()
    before = serialize.dumps(sdfg.to_json())
    assert "A scope defines a name of the same spelling" in str(substitute_definition(edge, "offset"))
    assert serialize.dumps(sdfg.to_json()) == before


if __name__ == "__main__":
    test_remove_unused_container()
    test_remove_unused_container_refuses_used_containers()
    test_merge_and_split_read_access_nodes()
    test_merge_and_split_read_access_nodes_refuse()
    test_merge_and_split_write_access_nodes()
    test_merge_and_split_write_access_nodes_refuse()
    test_merge_source_sink_arrays_is_certified()
    test_consolidate_scope_edges()
    test_merge_arrays_at_a_map_are_certified()
    test_merge_read_access_node_into_one_that_is_written()
    test_rename_container()
    test_rename_container_refuses()
    test_rename_refuses_name_in_code_of_another_language()
    test_rename_symbol()
    test_rename_symbol_refuses()
    test_substitute_definition()
    test_substitute_definition_refuses()
    test_rename_is_undone_if_a_place_is_missed()
