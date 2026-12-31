# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
from typing import cast
from unittest import mock

import numpy as np
import pytest
import sympy

import dace
from dace import symbolic
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SymbolResolver, exact_value
from dace.sdfg.symbol_scopes import standalone_copy
from dace.transformation.interstate.multistate_inline import InlineMultistateSDFG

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


def test_a_standalone_copy_keeps_the_facts_of_every_scope_around():
    """``k`` is ``M`` of the SDFG in between, which is ``N`` of the program, and ``i`` is the parameter of a map."""
    outer, middle, inner = (dace.SDFG(f"standalone_{name}") for name in ("outer", "middle", "inner"))
    outer.add_symbol("N", dace.int64, predicates=frozenset({symbolic.Predicate.POSITIVE}))
    middle.add_symbol("M", dace.int64)
    for name in ("k", "i"):
        inner.add_symbol(name, dace.int64)
    inner.add_state(is_start_block=True)
    state = middle.add_state(is_start_block=True)
    entry, exit_node = state.add_map("m", {"i": "0:M"})
    node = state.add_nested_sdfg(inner, {}, {}, symbol_mapping={"k": "M", "i": "i"})
    state.add_nedge(entry, node, dace.Memlet())
    state.add_nedge(node, exit_node, dace.Memlet())
    outer.add_state(is_start_block=True).add_nested_sdfg(middle, {}, {}, symbol_mapping={"M": "N"})
    copied = standalone_copy(inner)
    assert copied.parent_sdfg is None and copied.parent_nsdfg_node is None and copied.cfg_list[0] is copied
    assert symbolic.ask(le("1", "k"), copied.facts()) is symbolic.Truth.TRUE
    assert symbolic.ask(le("i + 1", "k"), copied.facts()) is symbolic.Truth.TRUE
    assert not inner.symbol_repo.relations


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


@pytest.mark.parametrize(
    "text", ["la[k - 1] != 0 or k == 2", "k == 2 and la[0] > 0", "la is None", "la is not None", "N / 2", "N / 2 * 2"]
)
def test_a_condition_is_no_provable_expression(text: str):
    """A boolean condition or a truncating division is no provable expression."""
    assert symbolic.provable_expression(text) is None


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


# Reproducer: a name with a float value counted as an integer loop bound
# Reproducer: ``k == s`` held in a state that writes the scalar ``s``
# Reproducer: assignments that read the iterator gave no fact, those that read a float or a scalar gave a wrong one
def test_an_assignment_is_a_fact_if_its_value_is_a_constant_integer():
    _, after = loop_assigning({"q": "i + 1"})
    assert symbolic.ask(le("1", "q"), SymbolResolver().facts_at(after)) is symbolic.Truth.TRUE

    sdfg = dace.SDFG("inexact_assignments")
    sdfg.add_symbol("x", dace.float64)
    sdfg.add_scalar("s", dace.int32, transient=True)
    second = sdfg.add_state_after(sdfg.add_state(is_start_block=True), assignments={"k": "s"})
    second.add_edge(second.add_tasklet("t", {}, {"o"}, "o = 1"), "o", second.add_write("s"), None, dace.Memlet("s[0]"))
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


# Reproducer: the premise of the callee was lost if simplification inlined it, so only one mode kept it
@pytest.mark.parametrize("simplify", [False, True])
def test_a_premise_of_the_callee_becomes_the_callers(simplify: bool):
    N, M = dace.symbol("N", positive=True), dace.symbol("M")

    @dace.program
    def callee(A: dace.float64[N]):
        A[:] = 1

    @dace.program
    def caller(A: dace.float64[M]):
        callee(A)

    # The call of the program checks it
    positive = symbolic.predicate_relation(symbolic.Predicate.POSITIVE, symbolic.symbol("M"))
    assert symbolic.holds(positive, caller.to_sdfg(simplify=simplify).facts())
    M = dace.symbol("M", positive=True)

    @dace.program
    def declared_caller(A: dace.float64[M]):
        callee(A)

    declared_caller.to_sdfg(simplify=simplify).validate()


# Reproducer (never remove): an augmented assignment in a loop update did not count as an assignment (#2673)
def test_a_premise_ends_at_a_loop_that_updates_the_symbol_in_place():
    sdfg = dace.SDFG("augmented_update")
    sdfg.add_symbol(dace.symbol("i", dace.int64, positive=True))
    loop = LoopRegion("loop", "i > -5", "i", None, "i -= 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True)
    positive = symbolic.predicate_relation(symbolic.Predicate.POSITIVE, symbolic.symbol("i"))
    assert symbolic.ask(positive, sdfg.facts()) is symbolic.Truth.UNKNOWN


# Reproducer (never remove): a truncated division proved a premise of a nested SDFG (NestedSDFG.validate_premises) (#2673)
def test_a_division_proves_no_nested_premise():
    outer = nested_with_positive_k("N / 2")
    outer.add_symbol_relation("N > 0")
    with pytest.raises(dace.sdfg.InvalidSDFGError, match='the value "N/2" of "k" proves nothing'):
        outer.validate()


# Reproducer (never remove): an unsigned symbol accepted ``-1`` (NestedSDFG.validate_mapped_types) (#2673)
def test_an_unsigned_nested_symbol_rejects_a_negative_value():
    outer = nested_with_positive_k("-1")
    [inner] = [sdfg for sdfg in outer.all_sdfgs_recursive() if sdfg is not outer]
    inner.remove_symbol("k")
    inner.add_symbol("k", dace.uint64)
    inner.parent_nsdfg_node.symbol_mapping["k"] = "-1"
    with pytest.raises(dace.sdfg.InvalidSDFGError, match='has the type uint64_t, but its value "-1" needs int'):
        outer.validate()


# Reproducer (never remove): C++ divided a floating-point symbol without truncating it (NestedSDFG.validate_mapped_types) (#2673)
def test_a_nested_symbol_rejects_an_integer_division_of_a_floating_point_symbol():
    outer = nested_with_positive_k("int_floor(x, 2)")
    outer.add_symbol("x", dace.float64)
    with pytest.raises(dace.sdfg.InvalidSDFGError, match="divides the floating-point symbols"):
        outer.validate()


# Reproducer (never remove): a map whose bound reads a hidden outer name looked unreachable (SymbolResolver) (#2673)
def test_a_map_bound_reads_the_outer_name_it_hides():
    sdfg = dace.SDFG("facts_at_hidden_name")
    sdfg.add_symbol("N", dace.int64)
    state = sdfg.add_state(is_start_block=True)
    outer, _ = state.add_map("outer", {"i": "0:N", "j": "0:N"})
    entry, _ = state.add_map("inner", {"i": "j + 1:N", "j": "0:i", "k": "k:N"})
    state.add_nedge(outer, entry, dace.Memlet())
    node = state.add_tasklet("t", {}, {}, "pass")
    state.add_nedge(entry, node, dace.Memlet())
    facts = SymbolResolver().facts_at(state, node)
    # The bound of the second parameter reads the first parameter of the same map
    assert facts.reachable and set(facts.relations) == {le("0", "j"), le("j", "i - 1")}


# Reproducer (never remove): an unsigned symbol that an edge assigns lost its sign (SDFG.facts) (#2673)
def test_an_assigned_unsigned_symbol_stays_nonnegative():
    sdfg = dace.SDFG("facts_at_assigned_unsigned")
    sdfg.add_symbol("U", dace.uint32)
    second = sdfg.add_state_after(sdfg.add_state(is_start_block=True), assignments={"U": "U + 1"})
    assert symbolic.ask(le("0", "U"), SymbolResolver().facts_at(second)) is symbolic.Truth.TRUE


def csr_loops(write_ptr: bool) -> LoopRegion:
    """``for r < N: for k in range(ptr[r], ptr[r + 1])``, the inner body writing ``ptr`` when asked."""
    sdfg = dace.SDFG(f"facts_csr_{write_ptr}")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("ptr", ["N + 1"], dace.int64)
    rows = LoopRegion("rows", "r < N", "r", "r = 0", "r = r + 1")
    sdfg.add_node(rows, is_start_block=True)
    inner = LoopRegion("inner", "k < ptr[r + 1]", "k", "k = ptr[r]", "k = k + 1")
    rows.add_node(inner, is_start_block=True)
    body = inner.add_state("body", is_start_block=True)
    if write_ptr:
        body.add_edge(
            body.add_tasklet("t", {}, {"o"}, "o = 0"), "o", body.add_write("ptr"), None, dace.Memlet("ptr[r]")
        )
    return inner


def test_a_range_may_read_a_container_the_loop_does_not_write():
    """A CSR row loop ``range(ptr[r], ptr[r + 1])`` bounds its iterator by the row pointers."""
    facts = SymbolResolver().facts_at(csr_loops(write_ptr=False))
    assert symbolic.ask(le("ptr[r]", "k"), facts) is symbolic.Truth.TRUE
    assert symbolic.ask(le("k + 1", "ptr[r + 1]"), facts) is symbolic.Truth.TRUE


def test_a_range_reading_a_container_the_loop_writes_knows_nothing():
    facts = SymbolResolver().facts_at(csr_loops(write_ptr=True))
    assert symbolic.ask(le("ptr[r]", "k"), facts) is symbolic.Truth.UNKNOWN


@pytest.mark.parametrize("predicates, known", [(frozenset({symbolic.Predicate.POSITIVE}), True), (frozenset(), False)])
def test_a_symbolic_loop_step_gives_a_range_when_the_facts_orient_it(predicates, known):
    """``i += S`` under ``i < N`` stays in ``[0, N - 1]`` when ``S`` is positive; of an unknown ``S`` nothing."""
    sdfg, loop = loop_over("i < N", "i = 0", "i = i + S", N=dace.int64)
    sdfg.add_symbol("S", dace.int64, predicates=predicates)
    truth = symbolic.ask(le("i", "N - 1"), SymbolResolver().facts_at(loop))
    assert truth is (symbolic.Truth.TRUE if known else symbolic.Truth.UNKNOWN)


def test_inlining_keeps_the_assumptions_proofs_took():
    inner = dace.SDFG("assumption_inner")
    inner.add_symbol("k", dace.int64)
    inner.add_symbol("N", dace.int64)
    inner.add_state(is_start_block=True)
    relation = symbolic.Relation(symbolic.RelationKind.LT, symbolic.symbol("k"), symbolic.symbol("N"))
    inner.symbol_repo.runtime_premises.add(relation)
    outer = dace.SDFG("assumption_outer")
    outer.add_symbol("k", dace.int64)
    outer.add_symbol("N", dace.int64)
    state = outer.add_state(is_start_block=True)
    state.add_nested_sdfg(inner, {}, {}, symbol_mapping={"k": "k", "N": "N"})

    InlineMultistateSDFG.apply_to(outer, nested_sdfg=state.nodes()[0], verify=False, save=False)

    assert relation in outer.symbol_repo.runtime_premises


def halving_loop() -> tuple[dace.SDFG, LoopRegion, dace.SDFGState, dace.SDFGState]:
    """``while s > 0: (first) ; s = s // 2 ; (second)``; returns the loop and its two body states."""
    sdfg = dace.SDFG("facts_at_while")
    sdfg.add_symbol("s", dace.int64)
    loop = LoopRegion("halve", "s > 0")
    sdfg.add_node(loop, is_start_block=True)
    first = loop.add_state("first", is_start_block=True)
    second = loop.add_state("second")
    loop.add_edge(first, second, dace.InterstateEdge(assignments={"s": "s // 2"}))
    return sdfg, loop, first, second


def test_while_body_start_knows_the_condition():
    """The condition holds where the body starts: ``0 < s`` in ``first``."""
    _, _, first, _ = halving_loop()
    facts = SymbolResolver().facts_at(first)
    assert symbolic.ask(le("1", "s"), facts) is symbolic.Truth.TRUE


def test_a_block_after_the_condition_symbol_is_reassigned_does_not_know_it():
    """``s // 2`` may be 0: after the assignment nothing says ``0 < s``."""
    _, _, _, second = halving_loop()
    facts = SymbolResolver().facts_at(second)
    assert symbolic.ask(le("1", "s"), facts) is symbolic.Truth.UNKNOWN


def test_an_inner_loop_reassigning_the_condition_symbol_does_not_know_it():
    """A loop at the body's start that halves ``s`` itself: its later iterations see ``s`` changed."""
    sdfg, loop, first, _ = halving_loop()
    inner = LoopRegion("inner", "j < 4", "j", "j = 0", "j = j + 1")
    loop.add_node(inner, is_start_block=True)
    loop.add_edge(inner, first, dace.InterstateEdge())
    body = inner.add_state("body", is_start_block=True)
    after = inner.add_state("after")
    inner.add_edge(body, after, dace.InterstateEdge(assignments={"s": "s - 1"}))
    facts = SymbolResolver().facts_at(body)
    assert symbolic.ask(le("1", "s"), facts) is symbolic.Truth.UNKNOWN


def assigned_before_loop(assignments: dict[str, str], body_assignments: dict[str, str] | None = None):
    """``first --assignments--> loop(i < N) { body [--body_assignments--> after] }``, ``N`` positive; returns the
    SDFG, the loop and its body's start state."""
    sdfg = dace.SDFG(f"facts_assigned_{abs(hash((tuple(assignments.items()), str(body_assignments))))}")
    sdfg.add_symbol("N", dace.int64, predicates=frozenset({symbolic.Predicate.POSITIVE}))
    for name in assignments:
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("la", [4], dace.int64)
    first = sdfg.add_state("first", is_start_block=True)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(first, loop, dace.InterstateEdge(assignments=assignments))
    body = loop.add_state("body", is_start_block=True)
    if body_assignments is not None:
        loop.add_edge(body, loop.add_state("after"), dace.InterstateEdge(assignments=body_assignments))
    return sdfg, loop, body


def test_a_symbol_an_edge_assigns_equals_its_value_after_the_edge():
    """``span = N + 2`` on the edge into a loop: in the body ``span >= 3``, the bound the frontend's ``ceil`` spans and
    ``la_max + lb_max + 1`` extents need."""
    _, loop, body = assigned_before_loop({"span": "N + 2"})
    for block in (loop, body):
        assert symbolic.ask(le("3", "span"), SymbolResolver().facts_at(block)) is symbolic.Truth.TRUE


def test_an_assigned_value_may_read_a_container_nothing_writes_since():
    _, _, body = assigned_before_loop({"m": "la[0] + 1"})
    assert symbolic.ask(le("la[0] + 1", "m"), SymbolResolver().facts_at(body)) is symbolic.Truth.TRUE


def test_an_assigned_value_reading_a_container_written_since_says_nothing():
    _, loop, body = assigned_before_loop({"m": "la[0] + 1"})
    body.add_edge(body.add_tasklet("t", {}, {"o"}, "o = 7"), "o", body.add_write("la"), None, dace.Memlet("la[0]"))
    for block in (loop, body):
        assert symbolic.ask(le("la[0] + 1", "m"), SymbolResolver().facts_at(block)) is symbolic.Truth.UNKNOWN


def test_a_loop_body_reassigning_the_symbol_does_not_know_its_value():
    """Every iteration but the first starts after ``span = span + 1``."""
    _, _, body = assigned_before_loop({"span": "N + 2"}, {"span": "span + 1"})
    assert symbolic.ask(le("3", "span"), SymbolResolver().facts_at(body)) is symbolic.Truth.UNKNOWN


def test_an_increment_is_not_an_equation():
    """``k = k + 1`` reads the old ``k``: as ``k == k + 1`` it would contradict and prove anything."""
    _, _, body = assigned_before_loop({"k": "k + 1"})
    assert symbolic.ask(le("k", "0"), SymbolResolver().facts_at(body)) is symbolic.Truth.UNKNOWN


def test_a_merge_knows_no_assignment_of_either_branch():
    sdfg = dace.SDFG("facts_assigned_merge")
    sdfg.add_symbol("N", dace.int64, predicates=frozenset({symbolic.Predicate.POSITIVE}))
    sdfg.add_symbol("s", dace.int64)
    first = sdfg.add_state("first", is_start_block=True)
    left, right, merge = sdfg.add_state("left"), sdfg.add_state("right"), sdfg.add_state("merge")
    sdfg.add_edge(first, left, dace.InterstateEdge("N > 3", assignments={"s": "N + 2"}))
    sdfg.add_edge(first, right, dace.InterstateEdge("N <= 3", assignments={"s": "0"}))
    sdfg.add_edge(left, merge, dace.InterstateEdge())
    sdfg.add_edge(right, merge, dace.InterstateEdge())
    assert symbolic.ask(le("3", "s"), SymbolResolver().facts_at(left)) is symbolic.Truth.TRUE
    assert symbolic.ask(le("3", "s"), SymbolResolver().facts_at(merge)) is symbolic.Truth.UNKNOWN


def test_a_start_block_entered_again_by_a_back_edge_knows_none_of_its_assignments():
    """Unstructured ``A -> B -> A``: ``A`` also runs first, before ``B -> A`` assigned ``t``; the walk ends."""
    sdfg = dace.SDFG("facts_assigned_back_edge")
    sdfg.add_symbol("N", dace.int64, predicates=frozenset({symbolic.Predicate.POSITIVE}))
    for name in ("s", "t"):
        sdfg.add_symbol(name, dace.int64)
    a = sdfg.add_state("a", is_start_block=True)
    b, c = sdfg.add_state("b"), sdfg.add_state("c")
    sdfg.add_edge(a, b, dace.InterstateEdge(assignments={"s": "N + 2"}))
    sdfg.add_edge(b, a, dace.InterstateEdge("s < 0", assignments={"t": "5"}))
    sdfg.add_edge(b, c, dace.InterstateEdge("s >= 0"))
    assert symbolic.ask(le("5", "t"), SymbolResolver().facts_at(a)) is symbolic.Truth.UNKNOWN
    assert symbolic.ask(le("3", "s"), SymbolResolver().facts_at(c)) is symbolic.Truth.TRUE


def branches(*conditions: str | None, **symbols) -> list[ControlFlowRegion]:
    """``if conditions[0]: ... elif conditions[1]: ... else: ...`` over ``k`` and ``N`` (integers), ``M`` (positive)
    and ``symbols``; returns the branches, each holding one start state."""
    sdfg = dace.SDFG(f"facts_branches_{abs(hash((conditions, tuple(symbols))))}")
    sdfg.add_symbol("M", dace.int64, predicates=frozenset({symbolic.Predicate.POSITIVE}))
    for name, dtype in {"k": dace.int64, "N": dace.int64, **symbols}.items():
        sdfg.add_symbol(name, dtype)
    sdfg.add_array("la", [4], dace.int64)
    conditional = ConditionalBlock("cond")
    sdfg.add_node(conditional, is_start_block=True)
    regions = []
    for index, condition in enumerate(conditions):
        region = ControlFlowRegion(f"branch_{index}", sdfg=sdfg)
        region.add_state(f"start_{index}", is_start_block=True)
        conditional.add_branch(condition, region)
        regions.append(region)
    return regions


def test_a_branch_knows_its_condition_and_the_failed_earlier_ones():
    """``if k < N`` / ``elif k < 2 * N`` / ``else``: each branch starts knowing its condition and the negation of each
    earlier one."""
    first, second, last = branches("k < N", "k < 2 * N", None)
    facts = [SymbolResolver().facts_at(region.start_block) for region in (first, second, last)]
    assert symbolic.ask(le("k + 1", "N"), facts[0]) is symbolic.Truth.TRUE
    assert symbolic.ask(le("N", "k"), facts[1]) is symbolic.Truth.TRUE
    assert symbolic.ask(le("k + 1", "2 * N"), facts[1]) is symbolic.Truth.TRUE
    assert symbolic.ask(le("2 * N", "k"), facts[2]) is symbolic.Truth.TRUE


def test_the_else_of_a_disjunction_knows_each_negated_part():
    """``if k < 0 or k >= N``: the branch knows neither part, the else both negations, ``0 <= k < N``."""
    then, orelse = branches("k < 0 or k >= N", None)
    assert symbolic.ask(le("0", "k"), SymbolResolver().facts_at(then.start_block)) is symbolic.Truth.UNKNOWN
    facts = SymbolResolver().facts_at(orelse.start_block)
    assert symbolic.ask(le("0", "k"), facts) is symbolic.Truth.TRUE
    assert symbolic.ask(le("k + 1", "N"), facts) is symbolic.Truth.TRUE


def test_a_branch_condition_ends_where_the_branch_reassigns_its_symbol():
    (then,) = branches("k < N")
    later = then.add_state("later")
    then.add_edge(then.start_block, later, dace.InterstateEdge(assignments={"k": "N + 5"}))
    assert symbolic.ask(le("k + 1", "N"), SymbolResolver().facts_at(later)) is symbolic.Truth.FALSE
    assert symbolic.ask(le("k + 1", "N"), SymbolResolver().facts_at(then.start_block)) is symbolic.Truth.TRUE


def test_a_branch_condition_ends_where_the_branch_writes_the_container_it_reads():
    (then,) = branches("la[0] < N")
    start = then.start_block
    later = then.add_state_after(start, "later")
    assert symbolic.ask(le("la[0]", "N"), SymbolResolver().facts_at(later)) is symbolic.Truth.TRUE
    start.add_edge(start.add_tasklet("t", {}, {"o"}, "o = 7"), "o", start.add_write("la"), None, dace.Memlet("la[0]"))
    assert symbolic.ask(le("la[0]", "N"), SymbolResolver().facts_at(later)) is symbolic.Truth.UNKNOWN


def test_a_failed_comparison_of_a_float_is_no_fact():
    """``x < N`` fails for a NaN ``x`` too, so the else knows nothing; the branch itself knows ``x < N``."""
    then, orelse = branches("x < N", None, x=dace.float64)
    assert symbolic.ask(le("x", "N"), SymbolResolver().facts_at(then.start_block)) is symbolic.Truth.TRUE
    assert symbolic.ask(le("N", "x"), SymbolResolver().facts_at(orelse.start_block)) is symbolic.Truth.UNKNOWN


@pytest.mark.parametrize("value, known", [("N + 1", True), ("0.5 * N", False)])
def test_an_undeclared_symbol_negates_only_when_its_assignment_types_it_integer(value, known):
    """``z = value`` on the edge into ``if z < N`` declares ``z`` nowhere else: the else knows ``N <= z`` only when the
    assignment infers an integer, as a float ``z`` may be a NaN."""
    then, orelse = branches("z < N", None)
    sdfg, conditional = then.sdfg, then.parent_graph
    first = sdfg.add_state("first", is_start_block=True)
    sdfg.add_edge(first, conditional, dace.InterstateEdge(assignments={"z": value}))
    truth = symbolic.ask(le("N", "z"), SymbolResolver().facts_at(orelse.start_block))
    assert truth is (symbolic.Truth.TRUE if known else symbolic.Truth.UNKNOWN)


def test_a_failed_comparison_of_a_function_value_is_no_fact():
    """``f(k)`` has no type to resolve: the else of ``f(k) < N`` knows nothing."""
    _, orelse = branches("f(k) < N", None)
    assert symbolic.ask(le("N", "f(k)"), SymbolResolver().facts_at(orelse.start_block)) is symbolic.Truth.UNKNOWN


def test_a_branch_the_facts_prove_dead_is_not_reachable():
    """``M`` is positive, so no execution reaches the else of ``M > 0``, and a question there does not raise."""
    _, orelse = branches("M > 0", None)
    facts = SymbolResolver().facts_at(orelse.start_block)
    assert not facts.reachable and symbolic.ask(le("1", "M"), facts) is symbolic.Truth.UNKNOWN


def test_floor_of_a_quotient_is_exact_as_its_code_is():
    """``floor(N / 2)`` prints as ``py_floor``, an exact floor for any sign of ``N``."""
    facts = symbolic.Facts.none()
    assert symbolic.symstr(symbolic.pystr_to_symbolic("floor(N / 2)"), cpp_mode=True) == "(py_floor(N, 2))"
    assert symbolic.ask(le("2 * floor(N / 2)", "N"), facts) is symbolic.Truth.TRUE


@pytest.mark.parametrize("scope", ["loop", "map"])
@pytest.mark.parametrize("low, high, claim", [("N / 2", "N", ("N", "2 * i")), ("-4", "N / 2", ("2 * i + 2", "N"))])
def test_a_truncated_range_bound_is_no_fact(scope: str, low: str, high: str, claim: tuple[str, str]):
    sdfg = dace.SDFG("truncated_bound")
    sdfg.add_symbol("N", dace.int64)
    if scope == "loop":
        loop = LoopRegion("loop", f"i < {high}", "i", f"i = {low}", "i = i + 1")
        sdfg.add_node(loop, is_start_block=True)
        facts = SymbolResolver().facts_at(loop.add_state("body", is_start_block=True))
    else:
        state = sdfg.add_state(is_start_block=True)
        entry, _ = state.add_map("map", {"i": f"{low}:{high}"})
        facts = SymbolResolver().facts_in_scope(state, entry)
    assert symbolic.ask(le(*claim), facts) is symbolic.Truth.UNKNOWN


def test_the_facts_at_a_node_do_not_copy_the_scopes_of_its_state():
    state, tasklet = map_state("1")[1::2]
    state.scope_dict()
    with mock.patch.object(
        dace.SDFGState, "scope_dict", autospec=True, side_effect=dace.SDFGState.scope_dict
    ) as copied:
        assert SymbolResolver().facts_at(state, tasklet).relations
    assert not copied.called


if __name__ == "__main__":
    test_a_premise_ends_at_a_loop_that_updates_the_symbol_in_place()
    test_a_truncated_start_bounds_no_iterator("loop", "N / 2 * 2")
    test_a_truncated_start_bounds_no_iterator("map", "N / 2")
    test_a_value_is_a_fact_only_if_its_name_can_hold_it(dace.int32, dace.int64, "S", False)
    test_a_premise_of_the_callee_becomes_the_callers(False)
    test_a_premise_of_the_callee_becomes_the_callers(True)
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
    test_unsigned_symbol_is_nonnegative()
    test_inverted_loop_body_does_not_know_the_iterator_range()
    test_nothing_is_assumed_of_a_symbol_an_edge_reassigns()
    test_loop_body_reassigning_the_iterator_or_a_bound_knows_no_range({"i": "i + 100"})
    test_loop_body_reassigning_the_iterator_or_a_bound_knows_no_range({"N": "0"})
    test_loop_body_assigning_another_symbol_keeps_the_range()
    test_nested_assignment_overrides_mapping()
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
    test_an_edge_assigning_an_array_read_does_not_create_a_stable_fact()
    test_a_condition_is_no_provable_expression("la[k - 1] != 0 or k == 2")
    test_a_condition_is_no_provable_expression("k == 2 and la[0] > 0")
    test_a_condition_is_no_provable_expression("la is None")
    test_a_condition_is_no_provable_expression("la is not None")
    test_the_start_block_trusts_no_assignment_of_a_back_edge()
    test_an_assigned_division_is_no_exact_fact()
    test_a_division_proves_no_nested_premise()
    test_an_unsigned_nested_symbol_rejects_a_negative_value()
    test_a_nested_symbol_rejects_an_integer_division_of_a_floating_point_symbol()
    test_a_map_bound_reads_the_outer_name_it_hides()
    test_an_assigned_unsigned_symbol_stays_nonnegative()
    test_a_range_may_read_a_container_the_loop_does_not_write()
    test_a_range_reading_a_container_the_loop_writes_knows_nothing()
    test_a_symbolic_loop_step_gives_a_range_when_the_facts_orient_it(frozenset({symbolic.Predicate.POSITIVE}), True)
    test_a_symbolic_loop_step_gives_a_range_when_the_facts_orient_it(frozenset(), False)
    test_inlining_keeps_the_assumptions_proofs_took()
    test_while_body_start_knows_the_condition()
    test_a_block_after_the_condition_symbol_is_reassigned_does_not_know_it()
    test_an_inner_loop_reassigning_the_condition_symbol_does_not_know_it()
    test_a_symbol_an_edge_assigns_equals_its_value_after_the_edge()
    test_an_assigned_value_may_read_a_container_nothing_writes_since()
    test_an_assigned_value_reading_a_container_written_since_says_nothing()
    test_a_loop_body_reassigning_the_symbol_does_not_know_its_value()
    test_an_increment_is_not_an_equation()
    test_a_merge_knows_no_assignment_of_either_branch()
    test_a_start_block_entered_again_by_a_back_edge_knows_none_of_its_assignments()
    test_a_branch_knows_its_condition_and_the_failed_earlier_ones()
    test_the_else_of_a_disjunction_knows_each_negated_part()
    test_a_branch_condition_ends_where_the_branch_reassigns_its_symbol()
    test_a_branch_condition_ends_where_the_branch_writes_the_container_it_reads()
    test_a_failed_comparison_of_a_float_is_no_fact()
    test_an_undeclared_symbol_negates_only_when_its_assignment_types_it_integer("N + 1", True)
    test_an_undeclared_symbol_negates_only_when_its_assignment_types_it_integer("0.5 * N", False)
    test_a_failed_comparison_of_a_function_value_is_no_fact()
    test_a_branch_the_facts_prove_dead_is_not_reachable()
    test_floor_of_a_quotient_is_exact_as_its_code_is()
    for scope_kind in ("loop", "map"):
        test_a_truncated_range_bound_is_no_fact(scope_kind, "N / 2", "N", ("N", "2 * i"))
        test_a_truncated_range_bound_is_no_fact(scope_kind, "-4", "N / 2", ("2 * i + 2", "N"))
    test_the_facts_at_a_node_do_not_copy_the_scopes_of_its_state()
    test_a_standalone_copy_keeps_the_facts_of_every_scope_around()
