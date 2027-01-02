# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests of the safe changes to states."""

import numpy

import dace
from dace import SDFG, InterstateEdge, Memlet, SDFGState, serialize
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, NamedRegion
from dace.transformation import safe
from dace.transformation.safe.states import (
    computations,
    dissolve_region,
    merge_states,
    minimize_states,
    move_to_earliest_state,
    move_to_prior_state,
    remove_empty_state,
    split_state,
)

N = dace.symbol("N")


def add_elementwise(state: SDFGState, label: str, source: str, target: str, expression: str) -> None:
    """Adds a map to a state that computes every element of ``target`` from the same element of ``source``."""
    state.add_mapped_tasklet(
        label,
        {"i": "0:N"},
        {"value": Memlet(f"{source}[i]")},
        f"result = {expression}",
        {"result": Memlet(f"{target}[i]")},
        external_edges=True,
    )


def make_program(name: str) -> tuple[SDFG, list[SDFGState]]:
    """
    Builds an SDFG with four states in a row: ``tmp = 2 * A``, ``B = tmp + 1``, ``C = 3 * A`` and ``tmp = tmp + C``
    followed by ``D = tmp`` in a fifth state.
    """
    sdfg = SDFG(name)
    for container in ("A", "B", "C", "D"):
        sdfg.add_array(container, [N], dace.float64)
    sdfg.add_transient("tmp", [N], dace.float64)
    states = [sdfg.add_state(label) for label in ("double", "increment", "triple", "accumulate", "copy")]
    add_elementwise(states[0], "double", "A", "tmp", "2 * value")
    add_elementwise(states[1], "increment", "tmp", "B", "value + 1")
    add_elementwise(states[2], "triple", "A", "C", "3 * value")
    states[3].add_mapped_tasklet(
        "accumulate",
        {"i": "0:N"},
        {"value": Memlet("tmp[i]"), "other": Memlet("C[i]")},
        "result = value + other",
        {"result": Memlet("tmp[i]")},
        external_edges=True,
    )
    add_elementwise(states[4], "copy", "tmp", "D", "value")
    for source, destination in zip(states, states[1:]):
        sdfg.add_edge(source, destination, InterstateEdge())
    sdfg.validate()
    return sdfg, states


def check_result(sdfg: SDFG) -> None:
    """Validates the SDFG, runs it on random input and compares the outputs with the reference."""
    sdfg.validate()
    A = numpy.random.default_rng(23).random(8)
    B, C, D = numpy.zeros(8), numpy.zeros(8), numpy.zeros(8)
    sdfg(A=A, B=B, C=C, D=D, N=8)
    assert numpy.allclose(B, 2 * A + 1)
    assert numpy.allclose(C, 3 * A)
    assert numpy.allclose(D, 5 * A)


def test_merge_states_joins_writer_and_reader():
    sdfg, states = make_program("merge_states_writer_reader")
    check_result(sdfg)
    assert merge_states(states[0], states[1]) is True
    assert states[1] not in sdfg.nodes()
    assert sdfg.out_edges(states[0])[0].dst is states[2]
    # The reader of the second state reads from the access node that the first state writes
    tmp_nodes = [node for node in states[0].data_nodes() if node.data == "tmp"]
    assert len(tmp_nodes) == 1
    assert states[0].in_degree(tmp_nodes[0]) == 1 and states[0].out_degree(tmp_nodes[0]) == 1
    check_result(sdfg)


def test_merge_states_with_a_container_that_both_only_read():
    sdfg, states = make_program("merge_states_read_only")
    assert merge_states(states[0], states[1]) is True
    # ``A`` is read by the merged state and by the next one, ``tmp`` is not used by the next one
    assert merge_states(states[0], states[2]) is True
    assert len([node for node in states[0].data_nodes() if node.data == "A"]) == 2
    check_result(sdfg)


def test_merge_states_keeps_a_read_before_a_later_write():
    sdfg, states = make_program("merge_states_second_writer")
    # ``increment`` reads ``tmp``; with ``triple`` merged into it, the state after it is ``accumulate``
    assert merge_states(states[1], states[2]) is True
    before = serialize.dumps(sdfg.to_json())
    # ``accumulate`` updates ``tmp`` in place. Nothing in one state would make this write wait for the read of
    # ``increment``, whose result goes elsewhere.
    refusal = merge_states(states[1], states[3])
    assert "A use of a container in the prior state is not ordered before a write of it" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before
    # ``accumulate`` has a read and a write access node of ``tmp``; ``copy`` reads from the one that comes last
    assert merge_states(states[3], states[4]) is True
    assert len([node for node in states[3].data_nodes() if node.data == "tmp"]) == 2
    check_result(sdfg)


def make_update_program(name: str) -> tuple[SDFG, list[SDFGState]]:
    """
    Builds an SDFG with three states in a row: ``tmp = A + B`` (reads ``A``), ``A = 2 * tmp`` (writes ``A`` from the
    value that the first state computed), and ``B = A + B`` (reads what the second state wrote, updates ``B``).
    """
    sdfg = SDFG(name)
    for container in ("A", "B"):
        sdfg.add_array(container, [N], dace.float64)
    sdfg.add_transient("tmp", [N], dace.float64)
    states = [sdfg.add_state(label) for label in ("add", "store", "update")]
    for state, target in ((states[0], "tmp"), (states[2], "B")):
        state.add_mapped_tasklet(
            f"add_into_{target}",
            {"i": "0:N"},
            {"left": Memlet("A[i]"), "right": Memlet("B[i]")},
            "result = left + right",
            {"result": Memlet(f"{target}[i]")},
            external_edges=True,
        )
    add_elementwise(states[1], "store", "tmp", "A", "2 * value")
    for source, destination in zip(states, states[1:]):
        sdfg.add_edge(source, destination, InterstateEdge())
    sdfg.validate()
    return sdfg, states


def check_update_result(sdfg: SDFG) -> None:
    """Validates the SDFG of :func:`make_update_program`, runs it and compares the outputs with the reference."""
    sdfg.validate()
    generator = numpy.random.default_rng(29)
    A, B = generator.random(8), generator.random(8)
    expected_A = 2 * (A + B)
    expected_B = expected_A + B
    sdfg(A=A, B=B, N=8)
    assert numpy.allclose(A, expected_A)
    assert numpy.allclose(B, expected_B)


def test_merge_states_orders_a_write_after_the_read_it_depends_on():
    """
    The second state overwrites what the first state read. The value it writes is computed from that read, so the
    path through ``tmp`` keeps the order. The third state then reads from the access node that was written, and
    updates ``B``, which the merged state read before.
    """
    sdfg, states = make_update_program("merge_states_update")
    check_update_result(sdfg)
    assert merge_states(states[0], states[1]) is True
    check_update_result(sdfg)
    assert merge_states(states[0], states[2]) is True
    assert sdfg.number_of_nodes() == 1
    check_update_result(sdfg)


def test_merge_states_refuses_a_write_that_nothing_orders():
    """
    The first state copies ``B`` into ``C``; the second overwrites ``B`` with something that does not depend on the
    copy. In one state, the two could run in either order.
    """
    sdfg = SDFG("merge_states_unordered_write")
    for container in ("A", "B", "C"):
        sdfg.add_array(container, [N], dace.float64)
    states = [sdfg.add_state(label) for label in ("keep", "overwrite")]
    add_elementwise(states[0], "keep", "B", "C", "value")
    add_elementwise(states[1], "overwrite", "A", "B", "value + 1")
    sdfg.add_edge(states[0], states[1], InterstateEdge())
    sdfg.validate()
    before = serialize.dumps(sdfg.to_json())
    refusal = merge_states(states[0], states[1])
    assert "A use of a container in the prior state is not ordered before a write of it" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before

    sdfg.arrays["B"].may_alias = True
    add_elementwise(states[1], "unrelated", "A", "A", "value")
    assert "may share its memory" in str(merge_states(states[0], states[1]))


def make_view_program(name: str, overwrite_from: str) -> tuple[SDFG, list[SDFGState]]:
    """
    Builds an SDFG with three states in a row: ``A = A + 1``; ``B = 2 * window`` where ``window`` is a view of
    ``A[1:N + 1]``; and ``A = 3 * <overwrite_from>``.
    """
    sdfg = SDFG(name)
    sdfg.add_array("A", [N + 2], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_array("C", [N + 2], dace.float64)
    sdfg.add_view("window", [N], dace.float64)
    states = [sdfg.add_state(label) for label in ("increment", "scale", "overwrite")]
    states[0].add_mapped_tasklet(
        "increment",
        {"i": "0:N + 2"},
        {"value": Memlet("A[i]")},
        "result = value + 1",
        {"result": Memlet("A[i]")},
        external_edges=True,
    )
    window = states[1].add_access("window")
    window.add_in_connector("views")
    states[1].add_edge(states[1].add_read("A"), None, window, "views", Memlet("A[1:N + 1]"))
    states[1].add_mapped_tasklet(
        "scale",
        {"i": "0:N"},
        {"value": Memlet("window[i]")},
        "result = 2 * value",
        {"result": Memlet("B[i]")},
        input_nodes={"window": window},
        external_edges=True,
    )
    states[2].add_mapped_tasklet(
        "overwrite",
        {"i": "0:N"},
        {"value": Memlet(f"{overwrite_from}[i]")},
        "result = 3 * value",
        {"result": Memlet("A[i]")},
        external_edges=True,
    )
    for source, destination in zip(states, states[1:]):
        sdfg.add_edge(source, destination, InterstateEdge())
    sdfg.validate()
    return sdfg, states


def check_view_result(sdfg: SDFG, overwrite_from: str) -> None:
    """Validates the SDFG of :func:`make_view_program`, runs it and compares the outputs with the reference."""
    sdfg.validate()
    generator = numpy.random.default_rng(31)
    A, B, C = generator.random(8), numpy.zeros(6), generator.random(8)
    incremented = A + 1
    expected_B = 2 * incremented[1:7]
    expected_A = incremented.copy()
    expected_A[:6] = 3 * (expected_B if overwrite_from == "B" else C[:6])
    sdfg(A=A, B=B, C=C, N=6)
    assert numpy.allclose(B, expected_B)
    assert numpy.allclose(A, expected_A)


def test_merge_states_with_a_view():
    """
    A read through a view is a read of the viewed container: it comes after the write of the first state, because
    the access node that the view is connected to becomes one with the written node, and it is over before the
    third state overwrites the container with what was computed from it.
    """
    sdfg, states = make_view_program("merge_states_view", "B")
    check_view_result(sdfg, "B")
    assert merge_states(states[0], states[1]) is True
    assert len([node for node in states[0].data_nodes() if node.data == "A"]) == 2
    check_view_result(sdfg, "B")
    assert merge_states(states[0], states[2]) is True
    assert sdfg.number_of_nodes() == 1
    check_view_result(sdfg, "B")


def test_merge_states_orders_a_read_through_a_view():
    """The third state overwrites the viewed container with unrelated data: nothing orders it after the read."""
    sdfg, states = make_view_program("merge_states_view_unordered", "C")
    before = serialize.dumps(sdfg.to_json())
    refusal = merge_states(states[1], states[2])
    assert "A use of a container in the prior state is not ordered before a write of it" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before
    check_view_result(sdfg, "C")


def test_merge_states_refuses_one_view_name_for_different_data():
    sdfg, states = make_view_program("merge_states_view_twice", "B")
    window = states[2].add_access("window")
    window.add_in_connector("views")
    states[2].add_edge(states[2].add_read("C"), None, window, "views", Memlet("C[0:N]"))
    sdfg.add_array("D", [N], dace.float64)
    states[2].add_edge(window, None, states[2].add_write("D"), None, Memlet("window[0:N]"))
    sdfg.validate()
    refusal = merge_states(states[1], states[2])
    assert "A view of one name stands for different data in the two states" in str(refusal)


def make_mixed_program(name: str) -> tuple[SDFG, list[SDFGState]]:
    """
    Builds an SDFG with two states. The first computes ``B = A + 1``. The second has three computations: ``C = 2 * B``
    (depends on the first state), a copy of ``C`` into ``D`` (depends on the computation before it), and ``A = 5``
    (overwrites what the first state read, from nothing that the first state computed).
    """
    sdfg = SDFG(name)
    for container in ("A", "B", "C", "D"):
        sdfg.add_array(container, [N], dace.float64)
    states = [sdfg.add_state(label) for label in ("increment", "mixed")]
    add_elementwise(states[0], "increment", "A", "B", "value + 1")
    doubled = states[1].add_access("C")
    states[1].add_mapped_tasklet(
        "double",
        {"i": "0:N"},
        {"value": Memlet("B[i]")},
        "result = 2 * value",
        {"result": Memlet("C[i]")},
        output_nodes={"C": doubled},
        external_edges=True,
    )
    states[1].add_edge(doubled, None, states[1].add_write("D"), None, Memlet("C[0:N]"))
    states[1].add_mapped_tasklet(
        "reset", {"i": "0:N"}, {}, "result = 5", {"result": Memlet("A[i]")}, external_edges=True
    )
    sdfg.add_edge(states[0], states[1], InterstateEdge())
    sdfg.validate()
    return sdfg, states


def check_mixed_result(sdfg: SDFG) -> None:
    """Validates the SDFG of :func:`make_mixed_program`, runs it and compares the outputs with the reference."""
    sdfg.validate()
    A = numpy.random.default_rng(37).random(8)
    B, C, D = numpy.zeros(8), numpy.zeros(8), numpy.zeros(8)
    original = A.copy()
    sdfg(A=A, B=B, C=C, D=D, N=8)
    assert numpy.allclose(B, original + 1)
    assert numpy.allclose(C, 2 * (original + 1))
    assert numpy.allclose(D, C)
    assert numpy.allclose(A, 5)


def test_move_to_prior_state_moves_what_can_move():
    """
    Two of the three computations of the second state move, one after the other; the third would overwrite what
    the first state reads, with nothing to keep it after that read, and stays. The states cannot be merged.
    """
    sdfg, states = make_mixed_program("move_to_prior_state_partial")
    before = serialize.dumps(sdfg.to_json())
    assert not merge_states(states[0], states[1])
    assert serialize.dumps(sdfg.to_json()) == before

    found = computations(states[1])
    assert sorted(str(computation) for computation in found) == ["C -> D", "double_map[i=0:N]", "reset_map[i=0:N]"]
    by_name = {str(computation): computation for computation in found}
    refusal = move_to_prior_state(states[1], by_name["C -> D"])
    assert "reads what another computation of its state writes" in str(refusal)
    refusal = move_to_prior_state(states[1], by_name["reset_map[i=0:N]"])
    assert "A use of a container in the prior state is not ordered before a write of it" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before

    assert move_to_prior_state(states[1], by_name["double_map[i=0:N]"]) is True
    check_mixed_result(sdfg)
    # The copy reads ``C`` from a node of its own state; after the move of the map, nothing there writes it
    assert move_to_prior_state(states[1], by_name["C -> D"]) is True
    assert [str(computation) for computation in computations(states[1])] == ["reset_map[i=0:N]"]
    assert len([node for node in states[0].data_nodes() if node.data == "C"]) == 1
    assert sdfg.number_of_nodes() == 2
    check_mixed_result(sdfg)


def make_chain_program(name: str) -> tuple[SDFG, list[SDFGState]]:
    """
    Builds an SDFG with three states in a row: ``B = A + 1`` and ``C = 2 * A``; then ``A = 3 * B``, which overwrites
    what the first state read; then ``D = C + 10``, which only needs what the first state computed.
    """
    sdfg = SDFG(name)
    for container in ("A", "B", "C", "D"):
        sdfg.add_array(container, [N], dace.float64)
    states = [sdfg.add_state(label) for label in ("produce", "overwrite", "consume")]
    add_elementwise(states[0], "increment", "A", "B", "value + 1")
    add_elementwise(states[0], "double", "A", "C", "2 * value")
    add_elementwise(states[1], "overwrite", "B", "A", "3 * value")
    add_elementwise(states[2], "consume", "C", "D", "value + 10")
    for source, destination in zip(states, states[1:]):
        sdfg.add_edge(source, destination, InterstateEdge())
    sdfg.validate()
    return sdfg, states


def check_chain_result(sdfg: SDFG) -> None:
    """Validates the SDFG of :func:`make_chain_program`, runs it and compares the outputs with the reference."""
    sdfg.validate()
    A = numpy.random.default_rng(41).random(8)
    B, C, D = numpy.zeros(8), numpy.zeros(8), numpy.zeros(8)
    original = A.copy()
    sdfg(A=A, B=B, C=C, D=D, N=8)
    assert numpy.allclose(B, original + 1)
    assert numpy.allclose(C, 2 * original)
    assert numpy.allclose(A, 3 * (original + 1))
    assert numpy.allclose(D, 2 * original + 10)


def test_move_to_earliest_state_passes_a_state():
    """
    The computation of the third state has nothing to do with the second state, and moves past it into the first.
    The second state cannot follow: it overwrites ``A``, which the first state also reads to compute ``C``.
    """
    sdfg, states = make_chain_program("move_to_earliest_state_chain")
    check_chain_result(sdfg)
    (consume,) = computations(states[2])
    assert move_to_earliest_state(states[2], consume) is states[0]
    assert states[2].number_of_nodes() == 0
    assert len([node for node in states[0].data_nodes() if node.data == "C"]) == 1
    assert remove_empty_state(states[2]) is True
    check_chain_result(sdfg)

    (overwrite,) = computations(states[1])
    before = serialize.dumps(sdfg.to_json())
    refusal = move_to_earliest_state(states[1], overwrite)
    assert "A use of a container in the prior state is not ordered before a write of it" in str(refusal)
    assert not merge_states(states[0], states[1])
    assert serialize.dumps(sdfg.to_json()) == before
    assert sdfg.number_of_nodes() == 2


def test_move_to_earliest_state_stops_after_a_conflict():
    """The overwritten container is read in the last state: the computation stops behind the state that writes it."""
    sdfg, states = make_chain_program("move_to_earliest_state_conflict")
    final = sdfg.add_state_after(states[2], "final")
    sdfg.add_array("E", [N], dace.float64)
    add_elementwise(final, "copy_new", "A", "E", "value")
    sdfg.validate()
    (copy_new,) = computations(final)
    # Reads what the second state writes: it joins that state, after the write
    assert move_to_earliest_state(final, copy_new) is states[1]
    assert len([node for node in states[1].data_nodes() if node.data == "A"]) == 1
    sdfg.validate()


def test_computation_crosses_an_edge_that_assigns_symbols():
    """
    An edge may assign a symbol that the computation does not use. A computation that uses the symbol, or that writes
    what the assignment reads, stays behind the edge.
    """
    sdfg, states = make_chain_program("move_across_assignment")
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_scalar("flag", dace.int64, transient=True)
    sdfg.edges_between(states[1], states[2])[0].data.assignments["k"] = "flag + 1"
    states[2].add_mapped_tasklet(
        "shift",
        {"i": "0:N"},
        {"value": Memlet("C[i]")},
        "result = value + k",
        {"result": Memlet("B[i]")},
        external_edges=True,
    )
    set_flag = states[2].add_tasklet("set_flag", {}, {"result"}, "result = 7")
    states[2].add_edge(set_flag, "result", states[2].add_write("flag"), None, Memlet("flag[0]"))
    by_name = {str(computation): computation for computation in computations(states[2])}
    assert "uses a symbol that the edge before its state assigns" in str(
        move_to_earliest_state(states[2], by_name["shift_map[i=0:N]"])
    )
    assert "writes a container that the edge before its state reads" in str(
        move_to_earliest_state(states[2], by_name["set_flag"])
    )
    assert move_to_earliest_state(states[2], by_name["consume_map[i=0:N]"]) is states[0]
    assert sdfg.number_of_nodes() == 3


def test_minimize_states():
    """
    Both test programs need two states: in each, one computation overwrites a container that an earlier computation
    reads, and nothing that it depends on comes from that read.
    """
    sdfg, states = make_chain_program("minimize_states_chain")
    assert minimize_states(sdfg) == 1
    assert sdfg.number_of_nodes() == 2
    assert [str(computation) for computation in computations(states[1])] == ["overwrite_map[i=0:N]"]
    check_chain_result(sdfg)
    assert minimize_states(sdfg) == 0

    sdfg, states = make_program("minimize_states_five")
    assert minimize_states(sdfg) == 3
    assert sdfg.number_of_nodes() == 2
    assert sorted(str(computation) for computation in computations(states[0])) == [
        "double_map[i=0:N]",
        "increment_map[i=0:N]",
        "triple_map[i=0:N]",
    ]
    check_result(sdfg)

    sdfg, states = make_update_program("minimize_states_update")
    assert minimize_states(sdfg) == 2
    assert sdfg.number_of_nodes() == 1
    check_update_result(sdfg)


def make_reference_program(name: str) -> tuple[SDFG, list[SDFGState]]:
    """
    Builds an SDFG with four states in a row: a reference is set to ``A``; ``C = reference + 1``; ``D = 2 * B``; and
    ``A = B``, which overwrites what the reference points to.
    """
    sdfg = SDFG(name)
    for container in ("A", "B", "C", "D"):
        sdfg.add_array(container, [N], dace.float64)
    sdfg.add_reference("pointer", [N], dace.float64)
    states = [sdfg.add_state(label) for label in ("point", "read", "unrelated", "overwrite")]
    states[0].add_edge(states[0].add_read("A"), None, states[0].add_write("pointer"), "set", Memlet("A[0:N]"))
    add_elementwise(states[1], "read", "pointer", "C", "value + 1")
    add_elementwise(states[2], "unrelated", "B", "D", "2 * value")
    add_elementwise(states[3], "overwrite", "B", "A", "value")
    for source, destination in zip(states, states[1:]):
        sdfg.add_edge(source, destination, InterstateEdge())
    sdfg.validate()
    return sdfg, states


def check_reference_result(sdfg: SDFG) -> None:
    """Validates the SDFG of :func:`make_reference_program`, runs it and compares the outputs with the reference."""
    sdfg.validate()
    generator = numpy.random.default_rng(43)
    A, B = generator.random(8), generator.random(8)
    C, D = numpy.zeros(8), numpy.zeros(8)
    original = A.copy()
    sdfg(A=A, B=B, C=C, D=D, N=8)
    assert numpy.allclose(C, original + 1)
    assert numpy.allclose(D, 2 * B)
    assert numpy.allclose(A, B)


def test_a_use_through_a_reference_is_a_use_of_its_targets():
    """
    A computation that has nothing to do with a reference or with what it points to passes the states that use the
    reference. A computation that overwrites what the reference points to stays behind the state that reads through
    the reference.
    """
    sdfg, states = make_reference_program("moves_with_reference")
    check_reference_result(sdfg)
    (unrelated,) = computations(states[2])
    assert move_to_earliest_state(states[2], unrelated) is states[0]
    (overwrite,) = computations(states[3])
    assert move_to_earliest_state(states[3], overwrite) is states[2]
    assert "cannot move to an earlier state" in str(move_to_earliest_state(states[2], overwrite))
    check_reference_result(sdfg)

    sdfg, states = make_reference_program("merge_with_reference")
    refusal = merge_states(states[1], states[2])
    assert refusal is True
    refusal = merge_states(states[1], states[3])
    assert "A use of a container in the prior state is not ordered before a write of it" in str(refusal)
    check_reference_result(sdfg)


def test_a_reference_that_may_point_anywhere_keeps_states_apart():
    sdfg, states = make_reference_program("reference_from_outside")
    sdfg.arrays["pointer"].transient = False
    refusal = merge_states(states[1], states[2])
    assert "A reference may point to any container" in str(refusal)
    # States that do not use the reference are not affected
    assert merge_states(states[2], states[3]) is True


def test_split_state_and_merge_again():
    """A state is split along its dataflow, and the two states merge into one state with the same computations."""
    sdfg, states = make_mixed_program("split_state")
    assert merge_states(states[0], states[1]) is not True
    by_name = {str(computation): computation for computation in computations(states[1])}
    before = serialize.dumps(sdfg.to_json())
    # The copy reads what the map writes: it cannot run before the map
    refusal = split_state(states[1], [by_name["C -> D"]])
    assert "cannot run before the rest of its state" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before

    first_part = split_state(states[1], [by_name["double_map[i=0:N]"], by_name["C -> D"]])
    assert isinstance(first_part, SDFGState)
    assert sdfg.number_of_nodes() == 3
    assert sorted(str(computation) for computation in computations(first_part)) == ["C -> D", "double_map[i=0:N]"]
    assert [str(computation) for computation in computations(states[1])] == ["reset_map[i=0:N]"]
    check_mixed_result(sdfg)

    assert merge_states(states[0], first_part) is True
    assert sdfg.number_of_nodes() == 2
    check_mixed_result(sdfg)


def test_split_the_first_state():
    sdfg, states = make_chain_program("split_first_state")
    found = {str(computation): computation for computation in computations(states[0])}
    first_part = split_state(states[0], [found["double_map[i=0:N]"]])
    assert isinstance(first_part, SDFGState)
    assert sdfg.start_block is first_part
    check_chain_result(sdfg)


def test_remove_empty_state():
    sdfg, states = make_program("remove_empty_state")
    assert "The state is not empty" in str(remove_empty_state(states[1]))
    empty = sdfg.add_state_after(states[1], "empty")
    start = sdfg.add_state_before(states[0], "start", is_start_block=True)
    assert "not reached by exactly one edge" in str(remove_empty_state(start))
    assert remove_empty_state(empty) is True
    assert sdfg.number_of_nodes() == 6
    assert [edge.dst for edge in sdfg.out_edges(states[1])] == [states[2]]
    check_result(sdfg)


def test_merge_states_refuses_other_control_flow():
    sdfg, states = make_program("merge_states_control_flow")
    assert "different states" in str(merge_states(states[0], states[0]))
    assert "not the only state after the first" in str(merge_states(states[0], states[2]))
    assert "not the only state after the first" in str(merge_states(states[1], states[0]))

    edge = sdfg.edges_between(states[0], states[1])[0]
    edge.data.assignments["step"] = "1"
    assert "assigns symbols" in str(merge_states(states[0], states[1]))
    del edge.data.assignments["step"]
    edge.data.condition = dace.properties.CodeBlock("N > 4")
    assert "has a condition" in str(merge_states(states[0], states[1]))
    edge.data.condition = dace.properties.CodeBlock("1")

    other = sdfg.add_state("other")
    sdfg.add_edge(states[0], other, InterstateEdge())
    assert "not the only state after the first" in str(merge_states(states[0], states[1]))


def test_merge_states_refuses_the_head_of_a_cycle():
    """
    The state with which a region begins may have one incoming edge, from the end of a cycle. It is not only
    entered over that edge, so it does not become part of the state before it.
    """
    sdfg, states = make_program("merge_states_cycle_head")
    # Run the five states in a cycle that begins with the first one
    sdfg.add_edge(states[-1], states[0], InterstateEdge(condition="N > 100"))
    before = serialize.dumps(sdfg.to_json())
    refusal = merge_states(states[-1], states[0])
    assert "the block with which its control flow region begins" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before


def test_merge_states_keeps_the_order_of_side_effects():
    """
    What a side effect sees or changes is not in the dataflow: it comes before or after everything that the other
    state does. Two states become one only if the dataflow of the one state keeps that order.
    """
    # ``tmp = 2 * A`` with a side effect, then ``B = tmp + 1``: the second state reads what the side effect wrote
    sdfg, states = make_program("merge_states_side_effects_ordered")
    tasklet = next(node for node in states[0].nodes() if isinstance(node, nodes.Tasklet))
    tasklet.side_effects = True
    assert merge_states(states[0], states[1]) is True
    check_result(sdfg)

    # ``B = tmp + 1``, then ``C = 3 * A`` with a side effect: nothing orders the two in one state
    for with_side_effects in (1, 2):
        sdfg, states = make_program(f"merge_states_side_effects_unordered_{with_side_effects}")
        tasklet = next(node for node in states[with_side_effects].nodes() if isinstance(node, nodes.Tasklet))
        tasklet.side_effects = True
        before = serialize.dumps(sdfg.to_json())
        refusal = merge_states(states[1], states[2])
        assert "A side effect of the" in str(refusal)
        assert serialize.dumps(sdfg.to_json()) == before
        # Without the side effect, the two states become one
        tasklet.side_effects = False
        assert merge_states(states[1], states[2]) is True
        check_result(sdfg)


def make_two_writes(name: str, first_range: str, second_range: str) -> tuple[SDFG, list[SDFGState]]:
    """
    Makes a program of two states, each of which writes the elements of ``out`` in a range from the same elements
    of ``inp``: the first state adds one, the second state adds two.
    """
    sdfg = SDFG(name)
    sdfg.add_array("inp", [20], dace.float64)
    sdfg.add_array("out", [20], dace.float64)
    states = []
    for index, map_range in enumerate((first_range, second_range)):
        state = sdfg.add_state(f"write_{index}", is_start_block=index == 0)
        state.add_mapped_tasklet(
            f"write_{index}",
            {"i": map_range},
            {"value": Memlet("inp[i]")},
            f"result = value + {index + 1}",
            {"result": Memlet("out[i]")},
            external_edges=True,
        )
        states.append(state)
    sdfg.add_edge(states[0], states[1], InterstateEdge())
    sdfg.validate()
    return sdfg, states


def test_merge_states_knows_disjoint_regions():
    """
    Two writes to one container have no order if they are known to touch no common element: their ranges do not
    overlap, or have one step and begin at elements that are not a multiple of the step apart.
    """
    for case, (first_range, second_range) in enumerate((("0:5", "5:10"), ("0:10:2", "1:10:2"), ("3:12:3", "1:10:3"))):
        sdfg, states = make_two_writes(f"merge_states_disjoint_{case}", first_range, second_range)
        assert merge_states(states[0], states[1]) is True
        assert sdfg.number_of_nodes() == 1
        sdfg.validate()
        inp = numpy.random.default_rng(29).random(20)
        out = numpy.zeros(20)
        expected = numpy.zeros(20)
        for offset, subset in enumerate((first_range, second_range)):
            elements = slice(*(int(bound) for bound in subset.split(":")))
            expected[elements] = inp[elements] + offset + 1
        sdfg(inp=inp, out=out)
        assert numpy.allclose(out, expected)


def test_merge_states_refuses_regions_that_may_overlap():
    """
    Two writes that may touch a common element keep their order, which one state does not give them: ranges that
    overlap, ranges of one step whose first elements are a multiple of the step apart, and ranges of different
    steps, of which nothing is known.
    """
    for case, (first_range, second_range) in enumerate((("0:6", "5:10"), ("0:10:2", "2:10:2"), ("0:10:2", "1:10:3"))):
        sdfg, states = make_two_writes(f"merge_states_overlap_{case}", first_range, second_range)
        before = serialize.dumps(sdfg.to_json())
        assert not merge_states(states[0], states[1])
        assert serialize.dumps(sdfg.to_json()) == before


def test_merge_states_moves_nested_sdfgs():
    sdfg, states = make_program("merge_states_nested")
    inner = SDFG("inner")
    inner.add_array("source", [N], dace.float64)
    inner.add_array("target", [N], dace.float64)
    inner_state = inner.add_state("copy", is_start_block=True)
    add_elementwise(inner_state, "inner_copy", "source", "target", "value")
    sdfg.add_array("E", [N], dace.float64)
    nested = states[1].add_nested_sdfg(inner, {"source"}, {"target"}, {"N": "N"})
    states[1].add_edge(states[1].add_read("A"), None, nested, "source", Memlet("A[0:N]"))
    states[1].add_edge(nested, "target", states[1].add_write("E"), None, Memlet("E[0:N]"))
    sdfg.validate()

    before = serialize.dumps(sdfg.to_json())
    assert safe.can_be_applied(merge_states, states[0], states[1]) is True
    assert serialize.dumps(sdfg.to_json()) == before
    assert inner.parent is states[1]

    assert merge_states(states[0], states[1]) is True
    assert inner.parent is states[0]
    sdfg.validate()
    A = numpy.random.default_rng(1).random(6)
    outputs = {name: numpy.zeros(6) for name in ("B", "C", "D", "E")}
    sdfg(A=A, N=6, **outputs)
    assert numpy.allclose(outputs["E"], A)
    assert numpy.allclose(outputs["D"], 5 * A)


def make_program_with_a_region(name: str, region_first: bool = False) -> tuple[SDFG, NamedRegion]:
    """
    Builds ``B = 2 * A`` in a state, then ``C = B + 1`` and ``D = 3 * C`` in the two states of a named region, then
    ``B = D - 1`` in a last state.

    :param name: The name of the SDFG.
    :param region_first: If True, the first state is left out and the region is the start block (it reads ``B``).
    :return: The SDFG and the region.
    """
    sdfg = SDFG(name)
    for container in ("A", "B", "C", "D"):
        sdfg.add_array(container, [N], dace.float64)
    region = NamedRegion("group")
    sdfg.add_node(region, is_start_block=region_first)
    if not region_first:
        first = sdfg.add_state("double", is_start_block=True)
        add_elementwise(first, "double", "A", "B", "2 * value")
        sdfg.add_edge(first, region, InterstateEdge())
    increment = region.add_state("increment", is_start_block=True)
    add_elementwise(increment, "increment", "B", "C", "value + 1")
    triple = region.add_state("triple")
    add_elementwise(triple, "triple", "C", "D", "3 * value")
    region.add_edge(increment, triple, InterstateEdge(assignments={"passed": "1"}))
    last = sdfg.add_state("decrement")
    add_elementwise(last, "decrement", "D", "B", "value - 1")
    sdfg.add_edge(region, last, InterstateEdge())
    sdfg.validate()
    return sdfg, region


def run_program_with_a_region(sdfg: SDFG, region_first: bool = False) -> None:
    sdfg.validate()
    A = numpy.random.default_rng(9).random(6)
    B = numpy.full(6, 4.0)
    outputs = {name: numpy.zeros(6) for name in ("C", "D")}
    sdfg(A=A, B=B, N=6, **outputs)
    start = numpy.full(6, 4.0) if region_first else 2 * A
    assert numpy.allclose(outputs["C"], start + 1)
    assert numpy.allclose(outputs["D"], 3 * (start + 1))
    assert numpy.allclose(B, 3 * (start + 1) - 1)


def test_dissolve_region():
    for region_first in (False, True):
        sdfg, region = make_program_with_a_region(f"dissolve_region_{int(region_first)}", region_first)
        run_program_with_a_region(sdfg, region_first)
        before = serialize.dumps(sdfg.to_json())
        with safe.Transaction(sdfg, check_rollback=True) as transaction:
            assert isinstance(dissolve_region(region), list)
            transaction.rollback()
        assert serialize.dumps(sdfg.to_json()) == before
        assert region.parent_graph is sdfg and all(block.parent_graph is region for block in region.nodes())

        blocks = dissolve_region(region)
        assert [block.label for block in blocks] == ["increment", "triple"]
        assert all(isinstance(block, SDFGState) and block.parent_graph is sdfg for block in sdfg.nodes())
        assert sdfg.start_block.label == ("increment" if region_first else "double")
        assert sdfg.edges_between(blocks[0], blocks[1])[0].data.assignments == {"passed": "1"}
        run_program_with_a_region(sdfg, region_first)

        # Without the region between them, the states become one
        minimize_states(sdfg)
        assert sdfg.number_of_nodes() < (3 if region_first else 4)
        run_program_with_a_region(sdfg, region_first)


def test_dissolve_region_refuses():
    # A loop runs its blocks several times
    sdfg = SDFG("dissolve_region_refusals")
    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True)
    assert "does more than group its blocks" in str(dissolve_region(loop))
    assert "does more than group its blocks" in str(dissolve_region(sdfg))

    # The branch of a conditional block is not entered through edges
    conditional = ConditionalBlock("choice")
    sdfg.add_node(conditional)
    sdfg.add_edge(loop, conditional, InterstateEdge())
    branch = ControlFlowRegion("branch", sdfg=sdfg)
    conditional.add_branch(dace.properties.CodeBlock("i > 2"), branch)
    branch.add_state("taken", is_start_block=True)
    assert "not a block of a control flow region" in str(dissolve_region(branch))

    # Blocks that do not always follow each other
    sdfg, region = make_program_with_a_region("dissolve_region_with_a_condition")
    region.edges()[0].data.condition = dace.properties.CodeBlock("N > 2")
    before = serialize.dumps(sdfg.to_json())
    assert "do not follow each other unconditionally" in str(dissolve_region(region))
    assert serialize.dumps(sdfg.to_json()) == before

    # A block that ends the program
    sdfg, region = make_program_with_a_region("dissolve_region_with_a_return")
    returning = region.add_return("leave")
    region.add_edge(region.nodes()[1], returning, InterstateEdge())
    before = serialize.dumps(sdfg.to_json())
    assert "ends a loop iteration or the program" in str(dissolve_region(region))
    assert serialize.dumps(sdfg.to_json()) == before


if __name__ == "__main__":
    test_merge_states_joins_writer_and_reader()
    test_merge_states_with_a_container_that_both_only_read()
    test_merge_states_keeps_a_read_before_a_later_write()
    test_merge_states_orders_a_write_after_the_read_it_depends_on()
    test_merge_states_refuses_a_write_that_nothing_orders()
    test_merge_states_with_a_view()
    test_merge_states_orders_a_read_through_a_view()
    test_merge_states_refuses_one_view_name_for_different_data()
    test_move_to_prior_state_moves_what_can_move()
    test_move_to_earliest_state_passes_a_state()
    test_move_to_earliest_state_stops_after_a_conflict()
    test_computation_crosses_an_edge_that_assigns_symbols()
    test_minimize_states()
    test_a_use_through_a_reference_is_a_use_of_its_targets()
    test_a_reference_that_may_point_anywhere_keeps_states_apart()
    test_split_state_and_merge_again()
    test_split_the_first_state()
    test_remove_empty_state()
    test_merge_states_refuses_other_control_flow()
    test_merge_states_refuses_the_head_of_a_cycle()
    test_merge_states_keeps_the_order_of_side_effects()
    test_merge_states_knows_disjoint_regions()
    test_merge_states_refuses_regions_that_may_overlap()
    test_merge_states_moves_nested_sdfgs()
    test_dissolve_region()
    test_dissolve_region_refuses()
