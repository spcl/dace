# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
from typing import cast

import numpy as np
import pytest
import sympy

import dace
from dace import symbolic
from dace.sdfg.state import LoopRegion, SymbolResolver, exact_value

ZERO = symbolic.pystr_to_symbolic("0")


def le(lhs: str, rhs: str) -> symbolic.Relation:
    return symbolic.Relation(
        symbolic.RelationKind.LE,
        cast(sympy.Expr, symbolic.pystr_to_symbolic(lhs)),
        cast(sympy.Expr, symbolic.pystr_to_symbolic(rhs)),
    )


def loop_sdfg() -> tuple[dace.SDFG, LoopRegion]:
    sdfg = dace.SDFG("facts_at_loop")
    sdfg.add_symbol("N", dace.int64)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True)
    return sdfg, loop


def map_state(step: str) -> tuple[dace.SDFG, dace.SDFGState, dace.nodes.MapEntry, dace.nodes.Tasklet]:
    sdfg = dace.SDFG(f"facts_at_map_{step}")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("S", dace.int64)
    sdfg.add_array("A", ["N"], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    tasklet, entry, _ = state.add_mapped_tasklet(
        "m", {"j": f"0:N:{step}"}, {}, "a = 1.0", {"a": dace.Memlet("A[j]")}, external_edges=True
    )
    return sdfg, state, entry, tasklet


def test_loop_body_knows_the_iterator_range():
    _, loop = loop_sdfg()
    assert symbolic.ask(le("i", "N - 1"), SymbolResolver().facts_at(loop)) is symbolic.Truth.TRUE


def test_loop_header_does_not_know_the_iterator_range():
    sdfg, _ = loop_sdfg()
    assert symbolic.ask(le("i", "N - 1"), SymbolResolver().facts_at(sdfg)) is symbolic.Truth.UNKNOWN


def test_map_body_knows_the_parameter_range():
    _, state, _, tasklet = map_state("1")
    assert symbolic.ask(le("0", "j"), SymbolResolver().facts_at(state, tasklet)) is symbolic.Truth.TRUE


def test_map_entry_does_not_know_its_own_parameter_range():
    _, state, entry, _ = map_state("1")
    assert symbolic.ask(le("0", "j"), SymbolResolver().facts_at(state, entry)) is symbolic.Truth.UNKNOWN


def test_a_map_is_ascending_whatever_its_step():
    _, state, _, tasklet = map_state("S")
    assert symbolic.ask(le("0", "j"), SymbolResolver().facts_at(state, tasklet)) is symbolic.Truth.TRUE


def test_a_range_empty_by_the_facts_is_not_reachable():
    """No execution enters ``j in K:N`` under ``N + 1 <= K``. The facts around the map stay provable."""
    sdfg = dace.SDFG("facts_at_empty_range")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_symbol_relation(le("N + 1", "K"))
    sdfg.add_array("A", ["N + K + 8"], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    tasklet, _, _ = state.add_mapped_tasklet(
        "m", {"j": "K:N"}, {}, "a = 1.0", {"a": dace.Memlet("A[j]")}, external_edges=True
    )
    facts = SymbolResolver().facts_at(state, tasklet)
    assert not facts.reachable
    assert symbolic.ask(le("K", "j"), facts) is symbolic.Truth.UNKNOWN
    assert symbolic.ask(le("N + 1", "K"), SymbolResolver().facts_at(state)) is symbolic.Truth.TRUE


def test_nested_sdfg_inherits_outer_ranges_through_its_symbol_mapping():
    outer = dace.SDFG("facts_at_outer")
    outer.add_symbol("N", dace.int64)
    state = outer.add_state(is_start_block=True)
    inner = dace.SDFG("facts_at_inner")
    inner.add_symbol("k", dace.int64)
    inner_state = inner.add_state(is_start_block=True)
    entry, exit_node = state.add_map("m", {"j": "0:N"})
    nsdfg = state.add_nested_sdfg(inner, {}, {}, symbol_mapping={"k": "j"})
    state.add_nedge(entry, nsdfg, dace.Memlet())
    state.add_nedge(nsdfg, exit_node, dace.Memlet())
    assert symbolic.ask(le("0", "k"), SymbolResolver().facts_at(inner_state)) is symbolic.Truth.TRUE


def nested_with_positive_k(mapped: str) -> dace.SDFG:
    outer = dace.SDFG("assumed_outer")
    outer.add_symbol("N", dace.int64)
    state = outer.add_state(is_start_block=True)
    inner = dace.SDFG("assumed_inner")
    inner.add_symbol("k", dace.int64, predicates=frozenset({symbolic.Predicate.POSITIVE}))
    inner.add_state(is_start_block=True)
    entry, exit_node = state.add_map("m", {"j": "0:N"})
    nsdfg = state.add_nested_sdfg(inner, {}, {}, symbol_mapping={"k": mapped})
    state.add_nedge(entry, nsdfg, dace.Memlet())
    state.add_nedge(nsdfg, exit_node, dace.Memlet())
    return outer


def test_nested_sdfg_premise_provable_from_the_mapping_is_valid():
    with pytest.warns(UserWarning, match="assumed_inner maps to unused symbol"):
        nested_with_positive_k("j + 1").validate()


def test_nested_sdfg_premise_unprovable_from_the_mapping_is_invalid():
    with pytest.raises(dace.sdfg.InvalidSDFGError, match="assumed_inner needs 0 < j. Declare it on the caller"):
        nested_with_positive_k("j").validate()


def test_nested_premise_from_assignment():
    outer = dace.SDFG("assigned_mapping_outer")
    outer.add_symbol("N", dace.int64)
    first = outer.add_state("first", is_start_block=True)
    state = outer.add_state("state")
    outer.add_edge(first, state, dace.InterstateEdge(assignments={"N": "1"}))
    inner = dace.SDFG("assigned_mapping_inner")
    inner.add_symbol("k", dace.int64, predicates=frozenset({symbolic.Predicate.POSITIVE}))
    inner.add_transient("T", ["k"], dace.float64)
    inner.add_state(is_start_block=True)
    state.add_nested_sdfg(inner, {}, {}, symbol_mapping={"k": "N"})

    with pytest.warns(UserWarning, match="assigned_mapping_inner maps to unused symbol"):
        outer.validate()


def test_unsigned_symbol_is_nonnegative():
    sdfg = dace.SDFG("facts_at_unsigned")
    sdfg.add_symbol("U", dace.uint32)
    assert symbolic.ask(le("0", "U"), SymbolResolver().facts_at(sdfg)) is symbolic.Truth.TRUE


def test_inverted_loop_body_does_not_know_the_iterator_range():
    """The body of an inverted loop does not know the iterator range."""
    sdfg = dace.SDFG("facts_at_inverted_loop")
    sdfg.add_symbol("N", dace.int64)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1", inverted=True, update_before_condition=False)
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True)
    assert symbolic.ask(le("i", "N - 1"), SymbolResolver().facts_at(loop)) is symbolic.Truth.UNKNOWN


def test_nothing_is_assumed_of_a_symbol_an_edge_reassigns():
    """``N`` is positive on entry, but ``N = N - 5`` may make it negative after."""
    sdfg = dace.SDFG("facts_at_reassigned")
    sdfg.add_symbol("N", dace.int64, predicates=frozenset({symbolic.Predicate.POSITIVE}))
    first = sdfg.add_state(is_start_block=True)
    second = sdfg.add_state_after(first, assignments={"N": "N - 5"})
    assert symbolic.ask(le("1", "N"), SymbolResolver().facts_at(second)) is symbolic.Truth.UNKNOWN


def loop_assigning(assignments: dict[str, str]) -> tuple[dace.SDFG, dace.SDFGState]:
    """A loop over ``i < N`` whose body assigns ``assignments`` on an interstate edge; returns the state after it."""
    sdfg, loop = loop_sdfg()
    after = loop.add_state("after")
    loop.add_edge(loop.start_block, after, dace.InterstateEdge(assignments=assignments))
    return sdfg, after


@pytest.mark.parametrize("assignments", [{"i": "i + 100"}, {"N": "0"}])
def test_loop_body_reassigning_the_iterator_or_a_bound_knows_no_range(assignments):
    """After the body reassigns the iterator or a symbol of its bounds, the range no longer bounds the iterator."""
    _, after = loop_assigning(assignments)
    facts = SymbolResolver().facts_at(after)
    assert symbolic.ask(le("i + 1", "N"), facts) is symbolic.Truth.UNKNOWN


def test_loop_body_assigning_another_symbol_keeps_the_range():
    _, after = loop_assigning({"k": "i"})
    facts = SymbolResolver().facts_at(after)
    assert symbolic.ask(le("i + 1", "N"), facts) is symbolic.Truth.TRUE


def test_nested_assignment_overrides_mapping():
    """An interstate assignment in a nested SDFG overrides the mapped value."""
    outer = dace.SDFG("facts_at_reassigned_mapping")
    outer.add_symbol("M", dace.int64, predicates=frozenset({symbolic.Predicate.NEGATIVE}))
    inner = dace.SDFG("facts_at_reassigned_mapping_inner")
    inner.add_symbol("N", dace.int64)
    first = inner.add_state("first", is_start_block=True)
    second = inner.add_state("second")
    inner.add_edge(first, second, dace.InterstateEdge(assignments={"N": "10"}))
    outer.add_state(is_start_block=True).add_nested_sdfg(inner, {}, {}, symbol_mapping={"N": "M"})

    facts = SymbolResolver().facts_at(second)
    assigned = symbolic.Relation(symbolic.RelationKind.EQ, symbolic.symbol("N"), sympy.Integer(10))
    assert symbolic.ask(assigned, facts) is symbolic.Truth.TRUE
    assert symbolic.ask(le("N + 1", "0"), facts) is symbolic.Truth.FALSE


def test_renamed_extent_moves_its_fact():
    """A renamed extent symbol carries its fact to the new name only."""
    sdfg = dace.SDFG("shape_fact_renamed")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_state(is_start_block=True)
    sdfg.replace_dict({"N": "K"})
    facts = SymbolResolver().facts_at(sdfg)
    assert symbolic.ask(le("0", "K"), facts) is symbolic.Truth.TRUE
    assert symbolic.ask(le("0", "N"), facts) is symbolic.Truth.UNKNOWN


@pytest.mark.parametrize("dimension, nonnegative", [("2 * N", True), ("N + 1", False), ("M * N", False)])
def test_a_dimension_scaling_one_symbol_makes_it_nonnegative(dimension: str, nonnegative: bool):
    """``2 * N >= 0`` means ``N >= 0``; ``N + 1`` and ``M * N`` say nothing about ``N`` alone."""
    sdfg = dace.SDFG(f"scaled_dimension_{nonnegative}_{len(dimension)}")
    for name in ("M", "N"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("A", [dimension], dace.float64)
    sdfg.add_state(is_start_block=True)
    truth = symbolic.ask(le("0", "N"), SymbolResolver().facts_at(sdfg))
    assert truth is (symbolic.Truth.TRUE if nonnegative else symbolic.Truth.UNKNOWN)


def loop_over(condition: str, init: str | None, update: str, **symbols) -> tuple[dace.SDFG, LoopRegion]:
    sdfg = dace.SDFG("facts_loop")
    for name, dtype in symbols.items():
        sdfg.add_symbol(name, dtype)
    loop = LoopRegion("loop", condition, "i", init, update)
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True)
    return sdfg, loop


def test_a_range_needs_a_bound_the_body_cannot_write():
    sdfg, loop = loop_over("i < s", "i = 0", "i = i + 1")
    sdfg.add_scalar("s", dace.int64, transient=True)
    assert symbolic.ask(le("i", "s - 1"), SymbolResolver().facts_at(loop)) is symbolic.Truth.UNKNOWN


@pytest.mark.parametrize(
    "condition, init, update, symbols, query",
    [
        ("i < N", "i = 2 * i", "i = i + 1", {"N": dace.int64}, ("i", "0")),  # The init reads the iterator
        ("i < N", "i = N - 1", "i = i - 1", {"N": dace.int64}, ("N - 1", "i")),  # The condition opposes the step
        ("i < x", "i = 0", "i = i + 1", {"x": dace.float64}, ("i + 1", "x")),  # A float limit
        ("i < 1.0", "i = 0.0", "i = i + 0.25", {}, ("i", "0")),  # A float iterator
    ],
)
def test_a_loop_without_an_integer_range_gives_no_range(condition, init, update, symbols, query):
    _, loop = loop_over(condition, init, update, **symbols)
    assert symbolic.ask(le(*query), SymbolResolver().facts_at(loop)) is symbolic.Truth.UNKNOWN


def test_a_loop_header_ends_a_fact_on_entry():
    sdfg, loop = loop_over("i > -3", None, "i = i - 1")
    sdfg.add_symbol("i", dace.int64, predicates=frozenset({symbolic.Predicate.POSITIVE}))
    assert symbolic.ask(le("1", "i"), SymbolResolver().facts_at(loop)) is symbolic.Truth.UNKNOWN


def test_two_undefined_mappings_are_not_one_value():
    outer = dace.SDFG("outer")
    inner = dace.SDFG("inner")
    inner.add_symbol("a", dace.int64)
    inner.add_symbol("b", dace.int64)
    body = inner.add_state(is_start_block=True)
    outer.add_state(is_start_block=True).add_nested_sdfg(inner, {}, {}, {"a": "?", "b": "?"})
    same = symbolic.Relation(symbolic.RelationKind.EQ, symbolic.symbol("a"), symbolic.symbol("b"))
    assert symbolic.ask(same, SymbolResolver().facts_at(body)) is symbolic.Truth.UNKNOWN


def test_an_edge_assigning_an_array_read_does_not_create_a_stable_fact():
    """``N == A[0]`` is false at a reader downstream of a tasklet that writes ``A[0]``."""
    sdfg = dace.SDFG("array_read_assignment")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [1], dace.int64)
    first = sdfg.add_state(is_start_block=True)
    state = sdfg.add_state()
    sdfg.add_edge(first, state, dace.InterstateEdge(assignments={"N": "A[0]"}))
    writer = state.add_tasklet("write", {}, {"out"}, "out = 7")
    access = state.add_write("A")
    state.add_edge(writer, "out", access, None, dace.Memlet("A[0]"))
    reader = state.add_tasklet("read", {"inp"}, {"out"}, "out = inp")
    state.add_edge(access, None, reader, "inp", dace.Memlet("A[0]"))

    array_read = symbolic.pystr_to_symbolic("A[0]")
    query = symbolic.Relation(symbolic.RelationKind.EQ, symbolic.symbol("N"), array_read)
    assert symbolic.ask(query, SymbolResolver().facts_at(state, reader)) is symbolic.Truth.UNKNOWN


def test_an_edge_assigning_a_comparison_or_a_call_adds_no_fact():
    """Assignments of comparisons or calls add no fact."""
    sdfg = dace.SDFG("non_numeric_assignment")
    sdfg.add_symbol("N", dace.int64, predicates=frozenset({symbolic.Predicate.POSITIVE}))
    first = sdfg.add_state(is_start_block=True)
    second = sdfg.add_state()
    sdfg.add_edge(first, second, dace.InterstateEdge(assignments={"c": "N < 5", "d": "math.sqrt(N)"}))
    zero, n = sympy.Integer(0), symbolic.pystr_to_symbolic("N")
    assert symbolic.holds(symbolic.Relation(symbolic.RelationKind.LT, zero, n), SymbolResolver().facts_at(second))


@pytest.mark.parametrize(
    "text", ["la[k - 1] != 0 or k == 2", "k == 2 and la[0] > 0", "la is None", "la is not None", "N / 2", "N / 2 * 2"]
)
def test_a_condition_is_no_provable_expression(text: str):
    """A boolean condition or a truncating division is no provable expression."""
    assert symbolic.provable_expression(text) is None


def test_noninteger_enclosing_loop_bound_adds_no_inner_range_fact():
    sdfg = dace.SDFG("facts_at_float_enclosing")
    outer = LoopRegion("outer", "x < 10.0", "x", "x = 0.0", "x = x + 0.25")
    sdfg.add_node(outer, is_start_block=True)
    outer_body = outer.add_state("outer_body", is_start_block=True)
    inner = LoopRegion("inner", "j < x", "j", "j = 0", "j = j + 1")
    outer.add_node(inner)
    outer.add_edge(outer_body, inner, dace.InterstateEdge())
    inner_body = inner.add_state("inner_body", is_start_block=True)
    tasklet = inner_body.add_tasklet("t", {}, {}, "pass")
    facts = SymbolResolver().facts_at(inner_body, tasklet)
    assert symbolic.ask(le("j", "x - 1"), facts) is symbolic.Truth.UNKNOWN


def test_the_start_block_trusts_no_assignment_of_a_back_edge():
    """Reproducer: the start block takes no fact from an incoming edge."""
    sdfg = dace.SDFG("start_block_back_edge")
    sdfg.add_symbol("i", dace.int64)
    sdfg.add_array("A", [16], dace.int64)
    first = sdfg.add_state("first", is_start_block=True)
    check, last = sdfg.add_state("check"), sdfg.add_state("last")
    tasklet = first.add_tasklet("one", {}, {"out"}, "out = 1")
    first.add_edge(tasklet, "out", first.add_write("A"), None, dace.Memlet("A[i // 2 + 4]"))
    sdfg.add_edge(first, check, dace.InterstateEdge())
    sdfg.add_edge(check, first, dace.InterstateEdge("i < 0", {"i": "6"}))
    sdfg.add_edge(check, last, dace.InterstateEdge("i >= 0"))
    A = np.zeros(16, dtype=np.int64)
    sdfg(A=A, i=-3)
    assert list(np.nonzero(A)[0]) == [2, 7]


def test_an_assigned_division_is_no_exact_fact():
    """Reproducer: ``i = N / 2`` gives no equality."""
    sdfg = dace.SDFG("truncated_assignment")
    for name in ("i", "N"):
        sdfg.add_symbol(name, dace.int64)
    first, second = sdfg.add_state(is_start_block=True), sdfg.add_state()
    sdfg.add_edge(first, second, dace.InterstateEdge(assignments={"i": "N / 2"}))
    facts = SymbolResolver().facts_at(second)
    assert symbolic.ask(symbolic.as_relation("2 * i == N"), facts) is symbolic.Truth.UNKNOWN


# Reproducer: assignments that read the iterator gave no fact, those that read a float or a scalar gave a wrong one
def test_an_assignment_is_a_fact_if_its_value_is_a_constant_integer():
    _, after = loop_assigning({"q": "i + 1"})
    assert symbolic.ask(le("1", "q"), SymbolResolver().facts_at(after)) is symbolic.Truth.TRUE

    sdfg = dace.SDFG("inexact_assignments")
    sdfg.add_symbol("x", dace.float64)
    sdfg.add_scalar("s", dace.int32, transient=True)
    second = sdfg.add_state_after(sdfg.add_state(is_start_block=True), assignments={"k": "s"})
    assert SymbolResolver().facts_at(second).relations == ()
    loop = LoopRegion("loop", "i < M", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(second, loop, dace.InterstateEdge(assignments={"M": "x"}))
    body = loop.add_state(is_start_block=True)
    assert symbolic.ask(le("i", "M - 1"), SymbolResolver().facts_at(body)) is symbolic.Truth.UNKNOWN


# Reproducer: ``i = N / 2`` gave a loop and a map the exact lower bound ``N / 2``, which the program truncates
# Reproducer: SymPy folded ``N / 2 * 2`` to ``N`` before the division was seen
@pytest.mark.parametrize("scope, start", [("loop", "N / 2"), ("loop", "N / 2 * 2"), ("map", "N / 2")])
def test_a_truncated_start_bounds_no_iterator(scope: str, start: str):
    sdfg = dace.SDFG("truncated_start")
    sdfg.add_symbol("N", dace.int64)
    if scope == "loop":
        loop = LoopRegion("loop", "i < 4", "i", f"i = {start}", "i = i + 1")
        sdfg.add_node(loop, is_start_block=True)
        facts = SymbolResolver().facts_at(loop.add_state("body", is_start_block=True))
    else:
        state = sdfg.add_state(is_start_block=True)
        tasklet, _, _ = state.add_mapped_tasklet("m", {"i": f"{start}:4"}, {}, "pass", {}, external_edges=True)
        facts = SymbolResolver().facts_at(state, tasklet)
    assert (
        symbolic.ask(symbolic.as_relation("i >= N" if "* 2" in start else "2 * i >= N"), facts)
        is symbolic.Truth.UNKNOWN
    )


# Reproducer: a mapped or assigned value was a fact although the type of its name changes it
@pytest.mark.parametrize(
    "target, source, value, is_exact",
    [
        (dace.int64, dace.int32, "S + 1", True),
        (dace.uint64, dace.uint32, "S", True),
        (dace.uint32, dace.uint32, "S - 1", False),
        (dace.uint32, dace.int32, "S", False),
        (dace.int32, dace.int64, "S", False),
        (dace.int64, dace.float64, "S", False),
        (dace.bool_, dace.int32, "S", False),
        (dace.uint32, dace.int32, "-1", False),
    ],
)
def test_a_value_is_a_fact_only_if_its_name_can_hold_it(target, source, value, is_exact):
    assert (exact_value(value, target, {"S": source}) is not None) == is_exact


# Reproducer: the premise of the callee was lost if simplification inlined it, so only one mode reported it
@pytest.mark.parametrize("simplify", [False, True])
def test_a_caller_declares_the_premises_of_its_callee(simplify: bool):
    N, M = dace.symbol("N", positive=True), dace.symbol("M")

    @dace.program
    def callee(A: dace.float64[N]):
        A[:] = 1

    @dace.program
    def caller(A: dace.float64[M]):
        callee(A)

    with pytest.raises(ValueError, match=r'callee needs 0 < M.*dace.symbol\("M", positive=True\)'):
        caller.to_sdfg(simplify=simplify)
    M = dace.symbol("M", positive=True)

    @dace.program
    def declared_caller(A: dace.float64[M]):
        callee(A)

    declared_caller.to_sdfg(simplify=simplify).validate()


# Reproducer: a name with a float value counted as an integer loop bound
# Reproducer: ``k == s`` held in a state that writes the scalar ``s``
if __name__ == "__main__":
    test_a_truncated_start_bounds_no_iterator("loop", "N / 2 * 2")
    test_a_truncated_start_bounds_no_iterator("map", "N / 2")
    test_a_value_is_a_fact_only_if_its_name_can_hold_it(dace.int32, dace.int64, "S", False)
    test_a_caller_declares_the_premises_of_its_callee(False)
    test_a_caller_declares_the_premises_of_its_callee(True)
    test_an_assignment_is_a_fact_if_its_value_is_a_constant_integer()
    test_loop_body_knows_the_iterator_range()
    test_loop_header_does_not_know_the_iterator_range()
    test_map_body_knows_the_parameter_range()
    test_map_entry_does_not_know_its_own_parameter_range()
    test_a_map_is_ascending_whatever_its_step()
    test_a_range_empty_by_the_facts_is_not_reachable()
    test_nested_sdfg_inherits_outer_ranges_through_its_symbol_mapping()
    test_nested_sdfg_premise_provable_from_the_mapping_is_valid()
    test_nested_sdfg_premise_unprovable_from_the_mapping_is_invalid()
    test_nested_premise_from_assignment()
    test_unsigned_symbol_is_nonnegative()
    test_inverted_loop_body_does_not_know_the_iterator_range()
    test_nothing_is_assumed_of_a_symbol_an_edge_reassigns()
    test_loop_body_reassigning_the_iterator_or_a_bound_knows_no_range({"i": "i + 100"})
    test_loop_body_reassigning_the_iterator_or_a_bound_knows_no_range({"N": "0"})
    test_loop_body_assigning_another_symbol_keeps_the_range()
    test_nested_assignment_overrides_mapping()
    test_renamed_extent_moves_its_fact()
    test_a_dimension_scaling_one_symbol_makes_it_nonnegative("2 * N", True)
    test_a_dimension_scaling_one_symbol_makes_it_nonnegative("N + 1", False)
    test_a_dimension_scaling_one_symbol_makes_it_nonnegative("M * N", False)
    test_a_range_needs_a_bound_the_body_cannot_write()
    test_a_loop_without_an_integer_range_gives_no_range(
        "i < N", "i = 2 * i", "i = i + 1", {"N": dace.int64}, ("i", "0")
    )
    test_a_loop_without_an_integer_range_gives_no_range(
        "i < N", "i = N - 1", "i = i - 1", {"N": dace.int64}, ("N - 1", "i")
    )
    test_a_loop_without_an_integer_range_gives_no_range(
        "i < x", "i = 0", "i = i + 1", {"x": dace.float64}, ("i + 1", "x")
    )
    test_a_loop_without_an_integer_range_gives_no_range("i < 1.0", "i = 0.0", "i = i + 0.25", {}, ("i", "0"))
    test_a_loop_header_ends_a_fact_on_entry()
    test_two_undefined_mappings_are_not_one_value()
    test_an_edge_assigning_an_array_read_does_not_create_a_stable_fact()
    test_an_edge_assigning_a_comparison_or_a_call_adds_no_fact()
    test_a_condition_is_no_provable_expression("la[k - 1] != 0 or k == 2")
    test_a_condition_is_no_provable_expression("k == 2 and la[0] > 0")
    test_a_condition_is_no_provable_expression("la is None")
    test_a_condition_is_no_provable_expression("la is not None")
    test_noninteger_enclosing_loop_bound_adds_no_inner_range_fact()
    test_the_start_block_trusts_no_assignment_of_a_back_edge()
    test_an_assigned_division_is_no_exact_fact()
