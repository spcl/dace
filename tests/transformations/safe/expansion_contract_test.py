# Copyright 2019-2027 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests of the check that a library node expansion leaves the program around its node as it was."""

import numpy
import pytest

import dace
from dace import SDFG, Memlet, SDFGState, library
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.safe.expansion import ExpansionContractError, checking_expansions
from dace.transformation.transformation import ExpandTransformation


@library.expansion
class KeepsTheContract(ExpandTransformation):
    """Doubles its input in a nested SDFG with a transient of its own, and adds a container to the outer SDFG."""

    environments = []

    @staticmethod
    def expansion(node: nodes.LibraryNode, parent_state: SDFGState, parent_sdfg: SDFG) -> SDFG:
        parent_sdfg.add_transient("workspace", [4], dace.float64, find_new_name=True)
        sdfg = SDFG("doubling")
        sdfg.add_array("_in", [4], dace.float64)
        sdfg.add_array("_out", [4], dace.float64)
        state = sdfg.add_state("double", is_start_block=True)
        state.add_mapped_tasklet(
            "double",
            {"i": "0:4"},
            {"value": Memlet("_in[i]")},
            "result = 2 * value",
            {"result": Memlet("_out[i]")},
            external_edges=True,
        )
        return sdfg


@library.expansion
class ChangesAContainer(ExpandTransformation):
    """Like :class:`KeepsTheContract`, but also changes a container of the outer SDFG."""

    environments = []

    @staticmethod
    def expansion(node: nodes.LibraryNode, parent_state: SDFGState, parent_sdfg: SDFG) -> SDFG:
        parent_sdfg.arrays["C"].lifetime = dace.AllocationLifetime.Persistent
        return KeepsTheContract.expansion(node, parent_state, parent_sdfg)


@library.expansion
class ReadsSomethingElse(ExpandTransformation):
    """Like :class:`KeepsTheContract`, but connects the access node of another container of the state to its node."""

    environments = []

    @staticmethod
    def expansion(node: nodes.LibraryNode, parent_state: SDFGState, parent_sdfg: SDFG) -> nodes.Tasklet:
        tasklet = parent_state.add_tasklet("double", {"_in", "other"}, {"_out"}, "_out = 2 * _in + other")
        other = next(n for n in parent_state.data_nodes() if n.data == "C")
        parent_state.add_edge(other, None, tasklet, "other", Memlet("C[0]"))
        return tasklet


@library.expansion
class DropsTheOrder(ExpandTransformation):
    """Takes the input away from its node: the write behind the node is no longer ordered after the read."""

    environments = []

    @staticmethod
    def expansion(node: nodes.LibraryNode, parent_state: SDFGState, parent_sdfg: SDFG) -> nodes.Tasklet:
        for edge in parent_state.in_edges(node):
            source = edge.src
            parent_state.remove_edge(edge)
            reader = parent_state.add_tasklet("reader", {"value"}, {}, "pass")
            parent_state.add_edge(source, None, reader, "value", Memlet.from_memlet(edge.data))
        node.remove_in_connector("_in")
        return parent_state.add_tasklet("fill", {}, {"_out"}, "_out = 1")


@library.expansion
class ChangesAnotherState(ExpandTransformation):
    """Like :class:`KeepsTheContract`, but also adds a node to another state of the SDFG."""

    environments = []

    @staticmethod
    def expansion(node: nodes.LibraryNode, parent_state: SDFGState, parent_sdfg: SDFG) -> SDFG:
        other = next(state for state in parent_sdfg.states() if state is not parent_state)
        other.add_tasklet("added", {}, {}, "pass")
        return KeepsTheContract.expansion(node, parent_state, parent_sdfg)


@library.node
class Doubling(nodes.LibraryNode):
    """Writes twice its input to its output."""

    implementations = {
        "kept": KeepsTheContract,
        "container": ChangesAContainer,
        "other": ReadsSomethingElse,
        "order": DropsTheOrder,
        "other_state": ChangesAnotherState,
    }
    default_implementation = "kept"

    def __init__(self, name: str) -> None:
        super().__init__(name, inputs={"_in"}, outputs={"_out"})


def make_program(name: str, in_place: bool = False) -> tuple[SDFG, Doubling]:
    """
    Builds ``B = doubling(A)`` next to ``D = C``, in one state.

    :param name: The name of the SDFG.
    :param in_place: If True, the library node writes to ``A``, which it also reads.
    :return: The SDFG and the library node.
    """
    sdfg = SDFG(name)
    for container in ("A", "B", "C", "D"):
        sdfg.add_array(container, [4], dace.float64)
    state = sdfg.add_state("compute", is_start_block=True)
    node = Doubling("doubling")
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_in", Memlet("A[0:4]"))
    target = "A" if in_place else "B"
    state.add_edge(node, "_out", state.add_write(target), None, Memlet(f"{target}[0:4]"))
    state.add_edge(state.add_read("C"), None, state.add_write("D"), None, Memlet("C[0:4]"))
    return sdfg, node


def test_expansion_that_keeps_the_contract():
    sdfg, node = make_program("expansion_contract_kept")
    with checking_expansions(strict=True) as found:
        sdfg.expand_library_nodes()
    assert found == []
    assert any(name.startswith("workspace") for name in sdfg.arrays)
    A = numpy.arange(4, dtype=numpy.float64)
    outputs = {name: numpy.zeros(4) for name in ("B", "D")}
    sdfg(A=A, C=A + 1, **outputs)
    assert numpy.allclose(outputs["B"], 2 * A) and numpy.allclose(outputs["D"], A + 1)


def test_expansion_inside_of_a_loop():
    """The loop around the state of the library node is not another block that the expansion changed."""
    sdfg, node = make_program("expansion_contract_in_a_loop")
    state = sdfg.nodes()[0]
    loop = LoopRegion("loop", "step < 2", "step", "step = 0", "step = step + 1")
    sdfg.remove_node(state)
    sdfg.add_node(loop, is_start_block=True)
    loop.add_node(state, is_start_block=True)
    sdfg.validate()
    with checking_expansions(strict=True) as found:
        sdfg.expand_library_nodes()
    assert found == []

    # A change to a state next to the state of the library node is still found
    sdfg, node = make_program("expansion_contract_other_state")
    node.implementation = "other_state"
    sdfg.add_state_after(sdfg.nodes()[0], "after")
    with checking_expansions() as found:
        sdfg.expand_library_nodes()
    assert "Another block of the SDFG, or an edge between its blocks, was changed" in str(found[0][1])


def test_expansion_that_changes_a_container():
    sdfg, node = make_program("expansion_contract_container")
    node.implementation = "container"
    with checking_expansions() as found:
        sdfg.expand_library_nodes()
    assert [name for name, _ in found] == ["ChangesAContainer"]
    assert "The descriptor of a container of the SDFG was changed" in str(found[0][1])

    sdfg, node = make_program("expansion_contract_container_strict")
    node.implementation = "container"
    with pytest.raises(ExpansionContractError, match="ChangesAContainer"):
        with checking_expansions(strict=True):
            sdfg.expand_library_nodes()


def test_expansion_that_reads_something_else():
    sdfg, node = make_program("expansion_contract_other")
    node.implementation = "other"
    with checking_expansions() as found:
        sdfg.expand_library_nodes()
    assert [name for name, _ in found] == ["ReadsSomethingElse"]
    assert "uses a node in a way in which the library node did not" in str(found[0][1])


def test_expansion_that_drops_an_order():
    sdfg, node = make_program("expansion_contract_order", in_place=True)
    node.implementation = "order"
    with checking_expansions() as found:
        sdfg.expand_library_nodes()
    assert [name for name, _ in found] == ["DropsTheOrder"]
    assert "were ordered through the library node and no longer are" in str(found[0][1])


def test_nothing_is_checked_without_the_request():
    sdfg, node = make_program("expansion_contract_unchecked")
    node.implementation = "container"
    sdfg.expand_library_nodes()
    assert sdfg.arrays["C"].lifetime == dace.AllocationLifetime.Persistent


if __name__ == "__main__":
    test_expansion_that_keeps_the_contract()
    test_expansion_inside_of_a_loop()
    test_expansion_that_changes_a_container()
    test_expansion_that_reads_something_else()
    test_expansion_that_drops_an_order()
    test_nothing_is_checked_without_the_request()
