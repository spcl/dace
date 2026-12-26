# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Questions to the prover that differ only in the names of their symbols are proved once and answered in their own
names: the loops a map lowers to differ in nothing but their iteration variables."""

from unittest import mock

import pytest
import sympy
from ordered_set import OrderedSet

from dace import symbolic, symbolic_facts
from dace.symbolic import Facts, Relation, RelationKind


def loop_facts(iterator: str, size: str = "N") -> Facts:
    """``0 <= iterator <= size - 3``."""
    i, n = symbolic.symbol(iterator), symbolic.symbol(size)
    return Facts(
        [Relation(RelationKind.LE, sympy.Integer(0), i), Relation(RelationKind.LE, i, n - 3)],
        frozenset({iterator, size}),
        check=False,
    )


def largest(name: str, size: str) -> sympy.Expr:
    return sympy.Max(symbolic.symbol(name), symbolic.symbol(size) - 1, evaluate=False)


def test_relations_with_other_names_are_solved_once() -> None:
    symbolic_facts.solve.cache_clear()
    symbolic_facts.solve_question.cache_clear()
    with mock.patch.object(
        symbolic_facts, "eliminate", autospec=True, side_effect=symbolic_facts.eliminate
    ) as eliminate:
        solutions = {name: loop_facts(name).solved() for name in ("i", "j", "k")}
    assert eliminate.call_count == 1
    for name, solution in solutions.items():
        substitution, slacks = solution[:2]
        targets = {str(target) for target in substitution}
        assert targets <= {name, "N"} and targets
        assert {str(free) for value in slacks.values() for free in value.free_symbols} == {name, "N"}


def test_a_simplification_is_shared_and_answered_in_its_own_names() -> None:
    symbolic.simplify_under.cache_clear()
    with mock.patch.object(symbolic, "provably_le", autospec=True, side_effect=symbolic.provably_le) as provably_le:
        first = symbolic.simplify(largest("row", "N"), loop_facts("row"))
        asked = provably_le.call_count
        second = symbolic.simplify(largest("column", "M"), loop_facts("column", "M"))
    assert asked > 0 and provably_le.call_count == asked
    assert first == symbolic.symbol("N") - 1
    assert second == symbolic.symbol("M") - 1


# Reproducer: SimplifyInductionVariables folded ``4 * j + offs[lv]`` as ``4 * j + values[lv]`` after another program had
# asked for ``values[...]``
def test_an_answer_reads_the_container_of_its_own_question() -> None:
    symbolic.simplify_under.cache_clear()
    for container, index, name in (("values", "k", "b"), ("offs", "lv", "j")):
        expr = symbolic.pystr_to_symbolic(f"2 * ({container}[{index}] + {name}) - {name}")
        answer = symbolic.simplify(expr)
        assert symbolic.arrays(answer) == {container}
        assert str(answer) == f"{name} + 2*{container}[{index}]"


def test_names_sympy_orders_differently_are_not_shared() -> None:
    """``sympy.simplify`` picks the sign of a denominator by the order of its generators, which is not that of the
    names (``i8`` precedes ``K``): names in different generator orders keep their own answers."""
    symbolic.simplify_under.cache_clear()
    for names in (("K", "L", "M", "N"), ("K", "M5", "M9", "i8")):
        k, m, n, i = map(sympy.Symbol, names)
        expr = -1 / (-2 * m + 2 * n + i - 2 * k + 4)
        assert symbolic.simplify(expr) == sympy.simplify(expr)


def test_facts_of_another_order_are_not_shared() -> None:
    """``i <= N - 3`` says nothing of ``j`` when it is ``j`` that is bounded below by ``N``."""
    n, j = symbolic.symbol("N"), symbolic.symbol("j")
    above = Facts([Relation(RelationKind.LE, n, j)], frozenset({"N", "j"}))
    assert symbolic.simplify(sympy.Max(symbolic.symbol("i"), n), loop_facts("i")) == n
    assert symbolic.simplify(sympy.Max(j, n), above) == j


def test_assumed_orders_are_recorded_in_the_names_asked() -> None:
    """An order that holds by scale alone is a run-time assumption about the symbols of the question."""
    symbolic.simplify_under.cache_clear()
    recorded = {}
    for small, large in (("s", "t"), ("u", "v")):
        assumed: OrderedSet[Relation] = OrderedSet()
        facts = Facts([], frozenset({small, large}), frozenset({small}), frozenset({small, large}), assumed)
        a, b = symbolic.symbol(small), symbolic.symbol(large)
        assert symbolic.simplify(sympy.Max(a, b), facts) == b
        recorded[small] = {str(free) for relation in assumed for side in relation[1:] for free in side.free_symbols}
    assert recorded == {"s": {"s", "t"}, "u": {"u", "v"}}


def test_a_contradiction_is_reported_in_the_names_given() -> None:
    for name in ("length", "width"):
        size = symbolic.symbol(name)
        contradiction = (
            Relation(RelationKind.LE, size, sympy.Integer(3)),
            Relation(RelationKind.LT, sympy.Integer(5), size),
        )
        with pytest.raises(symbolic.InconsistentPremisesError, match=name):
            Facts(contradiction, frozenset({name}))


def reads_under(kind: RelationKind, container: str, index: str, name: str) -> Facts:
    """``container[index]`` against ``name``, alone."""
    relation = Relation(kind, symbolic.pystr_to_symbolic(f"{container}[{index}]"), symbolic.symbol(name))
    return Facts([relation], frozenset({index, name}), check=False)


@pytest.mark.parametrize("kind", [RelationKind.EQ, RelationKind.LE, RelationKind.LT, RelationKind.NE])
def test_solved_relations_read_the_container_of_their_own_facts(kind: RelationKind) -> None:
    symbolic_facts.solve.cache_clear()
    symbolic_facts.solve_question.cache_clear()
    for container, index, name in (("values", "a", "m"), ("offs", "i", "n")):
        substitution, slacks, residuals, nonzero = reads_under(kind, container, index, name).solved()
        parts = (*substitution, *substitution.values(), *slacks.values(), *residuals, *nonzero)
        assert set().union(*map(symbolic.arrays, parts)) == {container}
    assert symbolic_facts.solve_question.cache_info().hits == 1, "the second is answered by the first"


def test_a_proof_uses_the_container_of_its_own_facts() -> None:
    """``n == offs[i]`` proves ``n <= offs[i]`` and says nothing of ``values[i]``, which an equal question read."""
    symbolic_facts.solve.cache_clear()
    symbolic_facts.solve_question.cache_clear()
    for container, index, name in (("values", "a", "m"), ("offs", "i", "n")):
        facts = reads_under(RelationKind.EQ, container, index, name)
        for read in ("values", "offs"):
            bound = symbolic.pystr_to_symbolic(f"{read}[{index}]")
            assert symbolic.provably_le(symbolic.symbol(name), bound, facts) is (read == container)


if __name__ == "__main__":
    test_relations_with_other_names_are_solved_once()
    test_a_simplification_is_shared_and_answered_in_its_own_names()
    test_names_sympy_orders_differently_are_not_shared()
    test_facts_of_another_order_are_not_shared()
    test_assumed_orders_are_recorded_in_the_names_asked()
    test_a_contradiction_is_reported_in_the_names_given()
