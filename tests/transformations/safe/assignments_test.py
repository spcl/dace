# Copyright 2019-2027 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests of the safe changes to the assignments on the edges between states, and of the transformations made of them."""

import numpy

import dace
from dace import SDFG, InterstateEdge, Memlet, SDFGState, serialize
from dace.transformation.interstate import StateAssignElimination, SymbolAliasPromotion
from dace.transformation.safe.composition import checking_direct_changes
from dace.transformation.safe.names import (
    assign_to_new_symbol,
    move_assignment_before_state,
    remove_assignment,
    substitute_definition,
)
from dace.transformation.safe.transaction import Transaction


def make_sdfg(name: str, declared: tuple[str, ...] = ()) -> SDFG:
    """
    Creates an SDFG with an input ``A`` of eight elements and three outputs of one element each.

    :param name: The name of the SDFG.
    :param declared: The symbols to declare as 64-bit integers.
    :return: The SDFG, without states.
    """
    sdfg = SDFG(name)
    sdfg.add_array("A", [8], dace.float64)
    for output in ("B", "C", "D"):
        sdfg.add_array(output, [1], dace.float64)
    for symbol in declared:
        sdfg.add_symbol(symbol, dace.int64)
    return sdfg


def add_state(sdfg: SDFG, label: str, output: str | None = None, index: str | None = None) -> SDFGState:
    """
    Adds a state that copies one element of ``A`` to an output.

    :param sdfg: The SDFG.
    :param label: The label of the state.
    :param output: The output to write, or None for an empty state.
    :param index: The index of the element of ``A``.
    :return: The state.
    """
    state = sdfg.add_state(label)
    if output is not None:
        tasklet = state.add_tasklet("read", {"value"}, {"result"}, "result = value")
        state.add_edge(state.add_read("A"), None, tasklet, "value", Memlet(f"A[{index}]"))
        state.add_edge(tasklet, "result", state.add_write(output), None, Memlet(f"{output}[0]"))
    return state


def run(sdfg: SDFG) -> dict[str, float]:
    """
    Runs an SDFG of :func:`make_sdfg` on ``A[i] = 1.5 * i``.

    :param sdfg: The SDFG.
    :return: The values of the three outputs.
    """
    sdfg.validate()
    arguments = {output: numpy.zeros(1) for output in ("B", "C", "D")}
    sdfg(A=numpy.arange(8, dtype=numpy.float64) * 1.5, **arguments)
    return {output: float(value[0]) for output, value in arguments.items()}


def make_counting_program(name: str, declared: tuple[str, ...] = ()) -> tuple[SDFG, list[SDFGState]]:
    """Builds ``k = 1``, then ``k = k + 1``, then ``C[0] = A[k]``, in three states."""
    sdfg = make_sdfg(name, declared)
    start = add_state(sdfg, "start")
    middle = add_state(sdfg, "middle")
    last = add_state(sdfg, "last", "C", "k")
    sdfg.add_edge(start, middle, InterstateEdge(assignments={"k": "1"}))
    sdfg.add_edge(middle, last, InterstateEdge(assignments={"k": "k + 1"}))
    return sdfg, [start, middle, last]


def make_alias_program(name: str, index_in_third_state: str = "n + 1") -> tuple[SDFG, list[SDFGState]]:
    """
    Builds ``n = 2; k = 0``, then ``B[0] = A[n]``, then a state that writes ``D[0]``, then ``k = n`` and
    ``C[0] = A[k]``.
    """
    sdfg = make_sdfg(name, ("n", "k"))
    start = add_state(sdfg, "start")
    second = add_state(sdfg, "second", "B", "n")
    third = add_state(sdfg, "third", "D", index_in_third_state)
    last = add_state(sdfg, "last", "C", "k")
    sdfg.add_edge(start, second, InterstateEdge(assignments={"n": "2", "k": "0"}))
    sdfg.add_edge(second, third, InterstateEdge())
    sdfg.add_edge(third, last, InterstateEdge(assignments={"k": "n"}))
    return sdfg, [start, second, third, last]


def test_remove_assignment():
    sdfg = make_sdfg("remove_assignment", ("k", "unused"))
    start = add_state(sdfg, "start")
    last = add_state(sdfg, "last", "C", "k")
    edge = sdfg.add_edge(start, last, InterstateEdge(assignments={"k": "3", "unused": "5"}))
    assert run(sdfg)["C"] == 4.5

    before = serialize.dumps(sdfg.to_json())
    assert "The symbol is read" in str(remove_assignment(edge, "k"))
    assert "does not assign the symbol" in str(remove_assignment(edge, "n"))
    assert serialize.dumps(sdfg.to_json()) == before

    with Transaction(sdfg, check_rollback=True) as transaction:
        assert remove_assignment(edge, "unused") is True
        transaction.rollback()
    assert serialize.dumps(sdfg.to_json()) == before
    assert remove_assignment(edge, "unused") is True
    # The last mention of the symbol is gone, and its declaration with it
    assert edge.data.assignments == {"k": "3"}
    assert "unused" not in sdfg.symbols and "k" in sdfg.symbols
    assert run(sdfg)["C"] == 4.5


def test_remove_assignment_keeps_symbol_that_is_assigned_elsewhere():
    sdfg = make_sdfg("remove_assignment_assigned_twice", ("unused",))
    start = add_state(sdfg, "start")
    middle = add_state(sdfg, "middle")
    last = add_state(sdfg, "last", "C", "1")
    first_edge = sdfg.add_edge(start, middle, InterstateEdge(assignments={"unused": "5"}))
    sdfg.add_edge(middle, last, InterstateEdge(assignments={"unused": "6"}))
    assert remove_assignment(first_edge, "unused") is True
    assert "unused" in sdfg.symbols
    assert run(sdfg)["C"] == 1.5


def test_assign_to_new_symbol():
    for declared in ((), ("k",)):
        sdfg, (start, middle, last) = make_counting_program(f"assign_to_new_symbol_{len(declared)}", declared)
        edge = sdfg.edges_between(middle, last)[0]
        assert run(sdfg)["C"] == 3.0

        before = serialize.dumps(sdfg.to_json())
        assert "The new name is in use" in str(assign_to_new_symbol(edge, "k", "A"))
        first_edge = sdfg.edges_between(start, middle)[0]
        assert "read outside of the state" in str(assign_to_new_symbol(first_edge, "k", "k_new"))
        assert serialize.dumps(sdfg.to_json()) == before
        with Transaction(sdfg, check_rollback=True) as transaction:
            assert assign_to_new_symbol(edge, "k", "k_new") is True
            transaction.rollback()
        assert serialize.dumps(sdfg.to_json()) == before

        assert assign_to_new_symbol(edge, "k", "k_new") is True
        assert edge.data.assignments == {"k_new": "k + 1"}
        assert ("k_new" in sdfg.symbols) == bool(declared)
        assert "k_new" in {str(symbol) for symbol in last.free_symbols}
        assert "k" not in {str(symbol) for symbol in last.free_symbols}
        assert run(sdfg)["C"] == 3.0

        # What is left are the two changes that the new symbol makes possible
        assert substitute_definition(edge, "k_new") is True
        assert remove_assignment(edge, "k_new") is True
        assert edge.data.assignments == {} and "k_new" not in sdfg.symbols
        assert run(sdfg)["C"] == 3.0


def test_assign_to_new_symbol_refuses():
    # An edge that counts and is passed several times: the count would be lost
    sdfg, (start, middle, last) = make_counting_program("assign_to_new_symbol_in_a_cycle")
    sdfg.edges_between(start, middle)[0].data.assignments["t"] = "0"
    sdfg.add_edge(last, middle, InterstateEdge(condition="t < 3", assignments={"t": "t + 1"}))
    sdfg.validate()
    edge = sdfg.edges_between(middle, last)[0]
    before = serialize.dumps(sdfg.to_json())
    assert "may be passed more than once" in str(assign_to_new_symbol(edge, "k", "k_new"))
    assert serialize.dumps(sdfg.to_json()) == before

    # A later reader of the symbol, which would have to read the new symbol as well
    sdfg, (start, middle, last) = make_counting_program("assign_to_new_symbol_read_later")
    end = add_state(sdfg, "end")
    sdfg.add_edge(last, end, InterstateEdge(condition="k > 0"))
    edge = sdfg.edges_between(middle, last)[0]
    before = serialize.dumps(sdfg.to_json())
    assert "read outside of the state" in str(assign_to_new_symbol(edge, "k", "k_new"))
    assert serialize.dumps(sdfg.to_json()) == before


def test_move_assignment_before_state():
    sdfg, (start, second, third, last) = make_alias_program("move_assignment_before_state")
    expected = run(sdfg)
    assert expected == {"B": 3.0, "C": 3.0, "D": 4.5}
    edge = sdfg.edges_between(third, last)[0]
    before = serialize.dumps(sdfg.to_json())
    with Transaction(sdfg, check_rollback=True) as transaction:
        assert move_assignment_before_state(edge, "k") is True
        transaction.rollback()
    assert serialize.dumps(sdfg.to_json()) == before

    assert move_assignment_before_state(edge, "k") is True
    earlier_edge = sdfg.edges_between(second, third)[0]
    assert edge.data.assignments == {} and earlier_edge.data.assignments == {"k": "n"}
    assert run(sdfg) == expected

    # One edge further, the symbol is assigned already
    before = serialize.dumps(sdfg.to_json())
    assert "assigns the symbol as well" in str(move_assignment_before_state(earlier_edge, "k"))
    assert serialize.dumps(sdfg.to_json()) == before
    # Without that, the value would be read before it is assigned: an edge assigns all of its symbols at once
    del sdfg.edges_between(start, second)[0].data.assignments["k"]
    before = serialize.dumps(sdfg.to_json())
    assert "assigns a symbol that the value mentions" in str(move_assignment_before_state(earlier_edge, "k"))
    assert serialize.dumps(sdfg.to_json()) == before


def test_move_assignment_before_state_refuses():
    # The state in between reads the symbol, with the value from before
    sdfg, (start, second, third, last) = make_alias_program("move_assignment_over_a_reader", "k")
    assert run(sdfg) == {"B": 3.0, "C": 3.0, "D": 0.0}
    edge = sdfg.edges_between(third, last)[0]
    before = serialize.dumps(sdfg.to_json())
    assert "The state reads the symbol" in str(move_assignment_before_state(edge, "k"))

    # The edge before the state reads the symbol: its assignments are made one after the other, in no stated order
    sdfg, (start, second, third, last) = make_alias_program("move_assignment_to_an_edge_that_reads_it")
    sdfg.edges_between(second, third)[0].data.assignments["seen"] = "k"
    edge = sdfg.edges_between(third, last)[0]
    before = serialize.dumps(sdfg.to_json())
    assert "An assignment on the edge before the state reads the symbol" in str(move_assignment_before_state(edge, "k"))
    assert serialize.dumps(sdfg.to_json()) == before

    sdfg, (start, second, third, last) = make_alias_program("move_assignment_off_a_conditional_edge", "k")
    edge = sdfg.edges_between(third, last)[0]
    before = serialize.dumps(sdfg.to_json())
    # An edge that is not always taken
    edge.data.assignments["taken"] = "1"
    end = add_state(sdfg, "end")
    sdfg.add_edge(third, end, InterstateEdge(condition="n > 5"))
    assert "not the only way out of the state" in str(move_assignment_before_state(edge, "taken"))
    del edge.data.assignments["taken"]
    sdfg.remove_node(end)
    assert serialize.dumps(sdfg.to_json()) == before


def test_state_assign_elimination_is_certified():
    sdfg, (start, middle, last) = make_counting_program("state_assign_elimination_certified")
    assert StateAssignElimination.certified
    with checking_direct_changes() as direct_changes:
        assert sdfg.apply_transformations_repeated(StateAssignElimination) == 1
    assert direct_changes == []
    # The state reads the counted value, and the edge into it assigns nothing
    assert sdfg.edges_between(middle, last)[0].data.assignments == {}
    assert str(next(edge for edge in last.edges() if edge.data.data == "A").data.subset) == "k + 1"
    assert run(sdfg)["C"] == 3.0


def test_symbol_alias_promotion_is_certified():
    sdfg, (start, second, third, last) = make_alias_program("symbol_alias_promotion_certified")
    expected = run(sdfg)
    assert SymbolAliasPromotion.certified
    with checking_direct_changes() as direct_changes:
        assert sdfg.apply_transformations_repeated(SymbolAliasPromotion) == 1
    assert direct_changes == []
    assert sdfg.edges_between(second, third)[0].data.assignments == {"k": "n"}
    assert run(sdfg) == expected


if __name__ == "__main__":
    test_remove_assignment()
    test_remove_assignment_keeps_symbol_that_is_assigned_elsewhere()
    test_assign_to_new_symbol()
    test_assign_to_new_symbol_refuses()
    test_move_assignment_before_state()
    test_move_assignment_before_state_refuses()
    test_state_assign_elimination_is_certified()
    test_symbol_alias_promotion_is_certified()
