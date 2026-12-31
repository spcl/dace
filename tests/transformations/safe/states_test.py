# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests of the safe changes to states."""

import numpy

import dace
from dace import SDFG, InterstateEdge, Memlet, SDFGState, serialize
from dace.sdfg import nodes
from dace.transformation import safe
from dace.transformation.safe.states import merge_states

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


def test_merge_states_refuses_second_writer():
    sdfg, states = make_program("merge_states_second_writer")
    # ``increment`` reads ``tmp``; with ``triple`` merged into it, the state after it is ``accumulate``
    assert merge_states(states[1], states[2]) is True
    before = serialize.dumps(sdfg.to_json())
    # ``accumulate`` updates ``tmp`` in place: its write has to come after the read of ``increment``
    refusal = merge_states(states[1], states[3])
    assert "The second state writes a container that the first state uses" in str(refusal)
    # ``accumulate`` has a read and a write access node of ``tmp``
    refusal = merge_states(states[3], states[4])
    assert "several access nodes" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before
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


def test_merge_states_refuses_side_effects_in_both_states():
    sdfg, states = make_program("merge_states_side_effects")
    for state in states[:2]:
        tasklet = next(node for node in state.nodes() if isinstance(node, nodes.Tasklet))
        tasklet.side_effects = True
    before = serialize.dumps(sdfg.to_json())
    refusal = merge_states(states[0], states[1])
    assert "side effects" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before
    # One state with side effects has nothing to be ordered against
    next(node for node in states[1].nodes() if isinstance(node, nodes.Tasklet)).side_effects = False
    assert merge_states(states[0], states[1]) is True
    check_result(sdfg)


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


if __name__ == "__main__":
    test_merge_states_joins_writer_and_reader()
    test_merge_states_with_a_container_that_both_only_read()
    test_merge_states_refuses_second_writer()
    test_merge_states_refuses_other_control_flow()
    test_merge_states_refuses_side_effects_in_both_states()
    test_merge_states_moves_nested_sdfgs()
