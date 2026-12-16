# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
from typing import cast

import pytest
import sympy
from ordered_set import OrderedSet

import dace
from dace import dtypes, subsets, symbolic
from dace.symbolic_facts import (
    Facts,
    InconsistentAssumptionsError,
    Predicate,
    Relation,
    RelationKind,
    Truth,
    ask,
    comparison_relation,
    predicate_relation,
)

N = symbolic.symbol("N", dtypes.int64)
K = symbolic.symbol("K", dtypes.int32)
M = symbolic.symbol("M", dtypes.int64)
S = symbolic.symbol("s", dtypes.int64)
ITERATOR = symbolic.symbol("i", dtypes.int32)
ZERO = sympy.Integer(0)
ONE = sympy.Integer(1)
INTEGERS = frozenset({"N", "K", "M", "i"})


def facts_of(*relations: Relation) -> Facts:
    return Facts(relations, INTEGERS)


ITERATOR_IN_2_TO_9 = (
    Relation(RelationKind.LE, sympy.Integer(2), ITERATOR),
    Relation(RelationKind.LE, ITERATOR, sympy.Integer(9)),
)

ORDER_CASES = [
    ((predicate_relation(Predicate.POSITIVE, N),), Relation(RelationKind.LE, ZERO, N - 1), Truth.TRUE),
    ((Relation(RelationKind.LT, K, N),), Relation(RelationKind.LE, K, N), Truth.TRUE),
    (
        (Relation(RelationKind.LT, K, N), Relation(RelationKind.LE, N, M)),
        Relation(RelationKind.LT, K, M),
        Truth.TRUE,
    ),
    (
        (Relation(RelationKind.LE, ZERO, ITERATOR), Relation(RelationKind.LT, ITERATOR, N)),
        Relation(RelationKind.LE, ITERATOR, N - 1),
        Truth.TRUE,
    ),
    ((Relation(RelationKind.LT, K, N),), Relation(RelationKind.LE, N, K), Truth.FALSE),
    (ITERATOR_IN_2_TO_9, Relation(RelationKind.EQ, ITERATOR, ZERO), Truth.FALSE),
    (ITERATOR_IN_2_TO_9, Relation(RelationKind.EQ, N + 9, ITERATOR), Truth.UNKNOWN),
    (
        (*ITERATOR_IN_2_TO_9, predicate_relation(Predicate.POSITIVE, N)),
        Relation(RelationKind.EQ, N + 9, ITERATOR),
        Truth.FALSE,
    ),
    (ITERATOR_IN_2_TO_9, Relation(RelationKind.NE, ITERATOR, ZERO), Truth.TRUE),
    (ITERATOR_IN_2_TO_9, Relation(RelationKind.EQ, ITERATOR, sympy.Integer(5)), Truth.UNKNOWN),
    (
        (Relation(RelationKind.LE, N, ITERATOR), Relation(RelationKind.LE, ITERATOR, N)),
        Relation(RelationKind.EQ, ITERATOR, N),
        Truth.TRUE,
    ),
    (
        (Relation(RelationKind.LE, N, ITERATOR), Relation(RelationKind.LE, ITERATOR, N)),
        Relation(RelationKind.NE, ITERATOR, N),
        Truth.FALSE,
    ),
]


@pytest.mark.parametrize("relations, query, truth", ORDER_CASES)
def test_order_facts_decide_order_queries(relations, query, truth):
    assert ask(query, facts_of(*relations)) is truth


def test_ipow_of_integers_is_an_integer_and_positive_for_a_positive_base():
    power = symbolic.ipow(N, M)
    assert power.is_integer is None
    assert symbolic.with_integers(power, INTEGERS).is_integer is True
    facts = facts_of(predicate_relation(Predicate.POSITIVE, N), predicate_relation(Predicate.NONNEGATIVE, M))
    assert ask(Relation(RelationKind.LE, ONE, power), facts) is Truth.TRUE


def test_equality_is_proven():
    facts = facts_of(Relation(RelationKind.EQ, N, M))
    assert ask(Relation(RelationKind.EQ, N, M), facts) is Truth.TRUE


def test_nonzero_facts_answer_inequality():
    assert ask(Relation(RelationKind.NE, N, ZERO), facts_of(predicate_relation(Predicate.NONZERO, N))) is Truth.TRUE
    assert ask(Relation(RelationKind.NE, N, K), facts_of(Relation(RelationKind.NE, K, N))) is Truth.TRUE
    assert ask(Relation(RelationKind.NE, K, N), facts_of(Relation(RelationKind.LT, K, N))) is Truth.TRUE


def test_no_facts_prove_nothing():
    assert ask(Relation(RelationKind.LE, ZERO, N), Facts.none()) is Truth.UNKNOWN
    assert ask(Relation(RelationKind.NE, N, ZERO), Facts.none()) is Truth.UNKNOWN


def test_strictness_needs_declared_integers():
    facts = Facts((Relation(RelationKind.LT, K, N),), frozenset())
    assert ask(Relation(RelationKind.LE, K, N - 1), facts) is Truth.UNKNOWN


def test_predicates_survive_elimination():
    facts = facts_of(
        predicate_relation(Predicate.POSITIVE, N),
        predicate_relation(Predicate.POSITIVE, K),
        Relation(RelationKind.LT, K, N),
    )
    assert ask(Relation(RelationKind.LT, ZERO, N), facts) is Truth.TRUE


def test_int_floor_of_nonnegative_is_bounded():
    floor = cast(sympy.Expr, symbolic.int_floor(N, 2))
    facts = facts_of(predicate_relation(Predicate.NONNEGATIVE, N))
    assert ask(Relation(RelationKind.LE, ZERO, floor), facts) is Truth.TRUE
    assert ask(Relation(RelationKind.LE, floor, N), facts) is Truth.TRUE
    assert ask(Relation(RelationKind.LE, N - 1, 2 * floor), facts) is Truth.TRUE
    assert (
        ask(Relation(RelationKind.LE, ONE, floor), facts_of(Relation(RelationKind.LE, sympy.Integer(2), N)))
        is Truth.TRUE
    )


def test_division_of_unknown_sign_is_not_bounded():
    """A division of a numerator of unknown sign is not bounded."""
    assert (
        ask(Relation(RelationKind.LE, ZERO, cast(sympy.Expr, symbolic.int_floor(N, 2))), Facts.none()) is Truth.UNKNOWN
    )
    shifted = sympy.Mod(ITERATOR - 2, 2, evaluate=False)
    assert (
        ask(Relation(RelationKind.LE, ZERO, shifted), facts_of(Relation(RelationKind.LE, ZERO, ITERATOR)))
        is Truth.UNKNOWN
    )
    assert (
        ask(
            Relation(RelationKind.LE, ZERO, cast(sympy.Expr, symbolic.int_floor(N, K))),
            facts_of(predicate_relation(Predicate.NONNEGATIVE, N)),
        )
        is Truth.UNKNOWN
    )


def test_int_ceil_bounds():
    ceil = cast(sympy.Expr, symbolic.int_ceil(N, 32))
    facts = facts_of(predicate_relation(Predicate.NONNEGATIVE, N))
    assert ask(Relation(RelationKind.LE, N, 32 * ceil), facts) is Truth.TRUE
    assert ask(Relation(RelationKind.LE, ceil, N), facts) is Truth.TRUE
    assert ask(Relation(RelationKind.LE, ONE, ceil), facts_of(Relation(RelationKind.LE, ONE, N))) is Truth.TRUE


def test_mod_of_iterator_is_bounded():
    remainder = sympy.Mod(ITERATOR, N)
    facts = facts_of(Relation(RelationKind.LE, ZERO, ITERATOR), Relation(RelationKind.LT, ITERATOR, N))
    assert ask(Relation(RelationKind.LE, ZERO, remainder), facts) is Truth.TRUE
    assert ask(Relation(RelationKind.LT, remainder, N), facts) is Truth.TRUE
    assert ask(Relation(RelationKind.LE, remainder, ITERATOR), facts) is Truth.TRUE
    nested = cast(sympy.Expr, symbolic.int_floor(remainder, 2))
    assert ask(Relation(RelationKind.LT, nested, N), facts) is Truth.TRUE


def test_min_and_max_are_split_into_cases():
    assert ask(Relation(RelationKind.LE, sympy.Min(N, K), N), Facts.none()) is Truth.TRUE
    assert ask(Relation(RelationKind.LE, K, sympy.Max(N, K)), Facts.none()) is Truth.TRUE
    assert ask(Relation(RelationKind.LT, N, sympy.Min(N, K)), Facts.none()) is Truth.FALSE
    only_n = facts_of(predicate_relation(Predicate.NONNEGATIVE, N))
    assert ask(Relation(RelationKind.LE, ZERO, sympy.Min(N, K)), only_n) is Truth.UNKNOWN


def test_an_extremum_only_inside_a_division_is_asked_without_cases():
    """``ceil(N / max(ceil(N / M), 2))``, a chunk count: generalizing the outer division takes the ``Max`` with it."""
    chunks = cast(sympy.Expr, symbolic.int_ceil(N, sympy.Max(symbolic.int_ceil(N, M), 2)))
    facts = facts_of(predicate_relation(Predicate.POSITIVE, N), predicate_relation(Predicate.POSITIVE, M))
    assert ask(Relation(RelationKind.LT, chunks, sympy.Integer(768)), facts) is Truth.UNKNOWN


def test_tiled_range_bounds_the_index():
    tile = symbolic.symbol("T", dtypes.int64)
    facts = Facts(
        (Relation(RelationKind.LE, ZERO, ITERATOR), Relation(RelationKind.LE, ITERATOR, sympy.Min(N, tile + 32) - 1)),
        INTEGERS | {"T"},
    )
    assert ask(Relation(RelationKind.LT, ITERATOR, N), facts) is Truth.TRUE


def test_contradicting_predicates_raise():
    with pytest.raises(InconsistentAssumptionsError, match="Inconsistent facts about relations"):
        facts_of(predicate_relation(Predicate.POSITIVE, N), predicate_relation(Predicate.NEGATIVE, N))


def test_contradicting_relations_raise():
    with pytest.raises(InconsistentAssumptionsError, match="Inconsistent facts about relations"):
        facts_of(Relation(RelationKind.LT, N, K), Relation(RelationKind.LT, K, N))


def test_comparisons_become_relations_with_the_smaller_side_first():
    assert comparison_relation(sympy.Gt(N, K)) == Relation(RelationKind.LT, K, N)
    assert comparison_relation(sympy.Le(N, K)) == Relation(RelationKind.LE, N, K)
    assert comparison_relation(sympy.Eq(N, K)) == Relation(RelationKind.EQ, N, K)
    assert comparison_relation(sympy.Ne(N, K)) == Relation(RelationKind.NE, N, K)
    assert comparison_relation(sympy.And(sympy.Lt(N, K), sympy.Lt(K, M))) is None


def test_divisibility_fact_proves_divisibility_by_a_factor():
    facts = facts_of(Relation(RelationKind.DIVIDES, sympy.Integer(4), N))
    assert ask(Relation(RelationKind.DIVIDES, sympy.Integer(2), N + 6), facts) is Truth.TRUE
    assert ask(Relation(RelationKind.DIVIDES, sympy.Integer(8), N), facts) is Truth.UNKNOWN
    assert ask(Relation(RelationKind.DIVIDES, sympy.Integer(4), N), Facts.none()) is Truth.UNKNOWN


def test_exact_division_folds():
    facts = facts_of(Relation(RelationKind.DIVIDES, K, N))
    assert ask(Relation(RelationKind.EQ, symbolic.int_floor(N, K) * K, N), facts) is Truth.TRUE
    assert ask(Relation(RelationKind.EQ, sympy.Mod(N, K), ZERO), facts) is Truth.TRUE


def test_numeric_divisibility_is_decided():
    assert ask(Relation(RelationKind.DIVIDES, sympy.Integer(3), sympy.Integer(7)), Facts.none()) is Truth.FALSE
    with pytest.raises(InconsistentAssumptionsError):
        facts_of(Relation(RelationKind.DIVIDES, sympy.Integer(3), sympy.Integer(7)))


def test_simplify_keeps_names_of_its_scope():
    """Simplification does not rewrite into renamed outer symbols."""
    N = symbolic.symbol("N")
    outer = sympy.Symbol("outer:N")
    facts = Facts(
        (
            Relation(RelationKind.EQ, N, outer),
            Relation(RelationKind.LE, sympy.Integer(1), outer),
        ),
        frozenset({"N", "outer:N"}),
    )
    assert symbolic.simplify(2 * N + 1 - N, facts) == N + 1


def test_divisibility_keeps_the_order_facts_of_its_multiple():
    facts = facts_of(Relation(RelationKind.DIVIDES, sympy.Integer(4), N), Relation(RelationKind.LT, ZERO, N))
    assert ask(Relation(RelationKind.LE, ZERO, N), facts) is Truth.TRUE
    assert ask(Relation(RelationKind.DIVIDES, sympy.Integer(4), N), facts) is Truth.TRUE


def test_simplify_writes_a_divisibility_quotient_back():
    facts = facts_of(Relation(RelationKind.DIVIDES, sympy.Integer(4), N))
    assert {str(free) for free in sympy.sympify(symbolic.simplify(N / 4, facts)).free_symbols} == {"N"}


def test_inequality_of_identical_expressions_is_false():
    assert ask(Relation(RelationKind.NE, N, N), Facts.none()) is Truth.FALSE


@pytest.mark.parametrize(
    "relations",
    [
        (Relation(RelationKind.NE, N, N),),
        (Relation(RelationKind.EQ, N, ZERO), Relation(RelationKind.NE, N, ZERO)),
        (Relation(RelationKind.EQ, N, K), Relation(RelationKind.NE, N, K)),
    ],
)
def test_contradicting_nonzero_facts(relations):
    with pytest.raises(InconsistentAssumptionsError):
        Facts(relations, INTEGERS)


def test_division_placeholder_ignores_program_facts():
    """A program symbol named like a placeholder does not affect a division proof."""
    placeholder = symbolic.symbol("__dace_division0", dtypes.int64)
    facts = facts_of(
        predicate_relation(Predicate.NONNEGATIVE, K),
        predicate_relation(Predicate.NONNEGATIVE, placeholder),
    )
    query = Relation(RelationKind.LE, ZERO, sympy.Min(symbolic.int_floor(N, 2), K))
    assert ask(query, facts) is Truth.UNKNOWN


def test_a_redundant_fact_keeps_a_proof():
    """``0 <= N`` follows from ``0 <= i <= N - 1``; stating it too leaves ``2 * N - 2 >= 0`` provable."""
    query = Relation(RelationKind.LE, ZERO, 2 * N - 2)
    iterator_range = [Relation(RelationKind.LE, ZERO, ITERATOR), Relation(RelationKind.LE, ITERATOR, N - 1)]
    assert ask(query, facts_of(*iterator_range)) is Truth.TRUE
    assert ask(query, facts_of(predicate_relation(Predicate.NONNEGATIVE, N), *iterator_range)) is Truth.TRUE


def test_unrelated_facts_simplify_equally():
    iterator_range = [Relation(RelationKind.LE, ONE, ITERATOR), Relation(RelationKind.LE, ITERATOR, N - 2)]
    first = facts_of(*iterator_range, Relation(RelationKind.LE, ZERO, K))
    second = facts_of(*iterator_range, Relation(RelationKind.LE, ZERO, M))
    assert first.about({"i"}) == second.about({"i"}) == facts_of(*iterator_range).about({"i"})
    assert symbolic.simplify(sympy.Max(ITERATOR - 1, 0), first) == ITERATOR - 1
    assert symbolic.simplify(sympy.Max(ITERATOR - 1, 0), second) == ITERATOR - 1


def test_a_nonzero_fact_reaches_the_sympy_assumptions():
    """A nonzero fact makes SymPy fold a division."""
    facts = Facts((predicate_relation(Predicate.NONZERO, symbolic.symbol("P")),), frozenset({"P"}))
    assert facts.assumptions("P").get("nonzero") is True


def test_a_real_ceiling_is_bounded_for_any_sign_of_its_argument():
    """``ceiling(N/3) >= N/3`` holds without facts."""
    n = symbolic.symbol("N")
    assert symbolic.provably_nonnegative(sympy.ceiling(n / 3) - n / 3, Facts.none())


def test_a_case_split_over_a_clamp_of_a_division_is_decided():
    """``min(x, N - 1) <= max(x, 0)`` for ``x = N // 2`` is decided by case split over a division."""
    n = symbolic.symbol("N")
    x = symbolic.int_floor(n, 2)
    assert symbolic.provably_le(sympy.Min(x, n - 1), sympy.Max(x, 0), Facts.none())


def test_a_strided_range_counts_whole_elements_on_both_sides_of_a_copy():
    """``src[0:N:2] -> [0:N/2]`` counts ``ceiling(N/2)`` elements on both sides."""
    memlet = dace.Memlet("src[0:N:2] -> [0:N/2]")
    assert memlet.subset.num_elements() == memlet.other_subset.num_elements()


def test_a_sum_of_quotients_divides_once():
    """``floor(x/2 + y/2)`` divides once."""
    x, y = symbolic.symbol("x"), symbolic.symbol("y")
    assert symbolic.symstr(sympy.floor(x / 2 + y / 2), cpp_mode=True) == "(((x + y) / (2)))"
    assert symbolic.symstr(sympy.ceiling(x / 2 + y / 2), cpp_mode=True) == "(int_ceil(x + y, 2))"


def test_a_ceiling_of_a_quotient_truncates_like_int_ceil():
    """``ceiling(x/4)`` is bounded like ``int_ceil``: by ``x/4 + 1`` only for ``x >= 0``."""
    x = symbolic.symbol("x", dace.int64)
    upper = symbolic.Relation(symbolic.RelationKind.LE, sympy.ceiling(x / 4), x / 4 + 1)
    assert symbolic.ask(upper, Facts.none()) is symbolic.Truth.UNKNOWN
    assert symbolic.holds(upper, Facts((predicate_relation(Predicate.NONNEGATIVE, x),), frozenset({"x"})))
    # ``int_ceil`` is ``(x + y - 1) / y``, which holds for ``y > 0`` only
    assert symbolic.symstr(sympy.ceiling(-x / 4), cpp_mode=True) == "(int_ceil(-x, 4))"


def test_ceiling_div_takes_the_plain_integers_of_a_squeezed_range():
    squeezed = subsets.Range.from_string("i")
    squeezed.squeeze()
    assert squeezed.size_exact() == [1]


def test_the_tail_of_a_strip_mined_loop_is_consistent_over_nonnegative_bounds():
    """Facts with two nonnegative slacks of one name are consistent."""
    t, p, k = (symbolic.symbol(name) for name in "tpk")
    facts = Facts(
        (
            Relation(RelationKind.LE, ZERO, t),
            Relation(RelationKind.LE, ZERO, p),
            Relation(RelationKind.LE, 8 * symbolic.int_floor(t - p, 8), k),
            Relation(RelationKind.LE, k, t - p - 1),
        ),
        frozenset("tpk"),
    )
    assert facts.relations


def test_an_iterator_range_proves_the_remaining_extent_nonnegative():
    """``K - i - 1`` bottoms out at 0 when ``i = K - 1``: the iterator's range proves it nonnegative."""
    K, i = symbolic.symbol("K"), symbolic.symbol("i")
    positive = symbolic.predicate_relation(symbolic.Predicate.POSITIVE, K)
    in_range = (
        symbolic.Relation(symbolic.RelationKind.LE, sympy.Integer(0), i),
        symbolic.Relation(symbolic.RelationKind.LE, i, K - 1),
    )

    def proves(expr: sympy.Expr, relations: tuple) -> bool:
        return symbolic.provably_nonnegative(expr, Facts(relations, frozenset({"K", "i"})))

    assert proves(K - i - 1, (positive, *in_range)) is True
    assert proves(i, (positive, *in_range)) is True
    assert proves(K, (positive,)) is True


def test_an_unbounded_iterator_proves_nothing():
    """Without a range for ``i``, ``K - i - 1`` can be negative."""
    K, i = symbolic.symbol("K"), symbolic.symbol("i")
    facts = Facts((symbolic.predicate_relation(symbolic.Predicate.POSITIVE, K),), frozenset({"K", "i"}))
    assert symbolic.provably_nonnegative(K - i - 1, facts) is False


# Reproducer: a nested SDFG assuming ``0 < R`` in a map ``0:N + 2*R:512`` was refused as not provable
def test_a_given_fact_stays_provable_beside_a_bound_that_mixes_its_symbols():
    r = symbolic.symbol("R", dtypes.int64)
    given = Relation(RelationKind.LT, ZERO, r)
    facts = Facts(
        (
            given,
            Relation(RelationKind.LT, ZERO, N),
            Relation(RelationKind.LE, ZERO, ITERATOR),
            Relation(RelationKind.LE, ITERATOR, N + 2 * r - 1),
        ),
        frozenset({"N", "R", "i"}),
    )

    assert ask(given, facts) is Truth.TRUE


def small_facts(assumed=None) -> Facts:
    integers = frozenset({"s", "N", "M"})
    return Facts((), integers, small=frozenset({"s"}), parameters=integers, assumed=assumed)


def test_much_lt_implies_only_order_without_a_ratio():
    facts = facts_of(Relation(RelationKind.MUCH_LT, K, N))
    assert ask(Relation(RelationKind.MUCH_LT, K, N), facts) is Truth.TRUE
    assert ask(Relation(RelationKind.LT, K, N), facts) is Truth.TRUE
    assert ask(Relation(RelationKind.LE, K, N), facts) is Truth.TRUE
    assert ask(Relation(RelationKind.LT, 2 * K, N), facts) is Truth.UNKNOWN
    assert ask(Relation(RelationKind.MUCH_LT, K, N), facts_of(Relation(RelationKind.LT, K, N))) is Truth.UNKNOWN


def test_scales_require_a_runtime_recorder():
    assert ask(Relation(RelationKind.LT, S, N), small_facts()) is Truth.UNKNOWN


SCALE_RULE_CASES = (
    (
        Relation(RelationKind.LT, 2 * S, N),
        (Relation(RelationKind.LT, 2 * S, N),),
    ),
    (
        Relation(RelationKind.LT, N * S, M),
        (Relation(RelationKind.LT, ZERO, N), Relation(RelationKind.LT, N * S, M)),
    ),
    (
        Relation(RelationKind.LT, S, N + S),
        (Relation(RelationKind.LT, S, N + S),),
    ),
    (
        Relation(RelationKind.MUCH_LT, S, N),
        (Relation(RelationKind.LT, S, N),),
    ),
    (
        Relation(RelationKind.LT, S + 1, N),
        (Relation(RelationKind.LT, S + 1, N),),
    ),
)
UNSUPPORTED_SCALE_QUERIES = (
    Relation(RelationKind.LT, 2 * S, S),
    Relation(RelationKind.LT, ONE, N),
    Relation(RelationKind.LT, S**2, N),
    Relation(RelationKind.LT, sympy.sin(S), N),
    Relation(RelationKind.LT, S, sympy.sin(N)),
)


@pytest.mark.parametrize("query, guards", SCALE_RULE_CASES)
def test_scale_class_rules_record_their_exact_guards(query, guards):
    assumed = OrderedSet()
    assert ask(query, small_facts(assumed)) is Truth.TRUE
    assert tuple(assumed) == guards


@pytest.mark.parametrize("query", UNSUPPORTED_SCALE_QUERIES)
def test_unsupported_scale_algebra_records_nothing(query):
    assumed = OrderedSet()
    assert ask(query, small_facts(assumed)) is Truth.UNKNOWN
    assert not assumed


def test_cached_scale_simplification_replays_assumptions():
    symbolic.simplify.cache_clear()
    first, second = OrderedSet(), OrderedSet()
    expected = (Relation(RelationKind.LT, S, N),)
    assert symbolic.simplify(sympy.Min(S, N), small_facts(first)) == S
    assert tuple(first) == expected
    hits_before = symbolic.simplify.cache_info().hits
    assert symbolic.simplify(sympy.Min(S, N), small_facts(second)) == S
    assert symbolic.simplify.cache_info().hits == hits_before + 1
    assert tuple(second) == expected


def test_a_failed_trial_discards_scale_assumptions():
    assumed = OrderedSet()
    assert symbolic.holds(Relation(RelationKind.LE, N, S), small_facts(assumed)) is False
    assert not assumed


if __name__ == "__main__":
    for case in ORDER_CASES:
        test_order_facts_decide_order_queries(*case)
    test_ipow_of_integers_is_an_integer_and_positive_for_a_positive_base()
    test_equality_is_proven()
    test_nonzero_facts_answer_inequality()
    test_no_facts_prove_nothing()
    test_strictness_needs_declared_integers()
    test_predicates_survive_elimination()
    test_int_floor_of_nonnegative_is_bounded()
    test_division_of_unknown_sign_is_not_bounded()
    test_int_ceil_bounds()
    test_mod_of_iterator_is_bounded()
    test_min_and_max_are_split_into_cases()
    test_an_extremum_only_inside_a_division_is_asked_without_cases()
    test_tiled_range_bounds_the_index()
    test_contradicting_predicates_raise()
    test_contradicting_relations_raise()
    test_comparisons_become_relations_with_the_smaller_side_first()
    test_divisibility_fact_proves_divisibility_by_a_factor()
    test_exact_division_folds()
    test_numeric_divisibility_is_decided()
    test_simplify_keeps_names_of_its_scope()
    test_divisibility_keeps_the_order_facts_of_its_multiple()
    test_simplify_writes_a_divisibility_quotient_back()
    test_inequality_of_identical_expressions_is_false()
    test_contradicting_nonzero_facts((Relation(RelationKind.NE, N, N),))
    test_contradicting_nonzero_facts((Relation(RelationKind.EQ, N, ZERO), Relation(RelationKind.NE, N, ZERO)))
    test_contradicting_nonzero_facts((Relation(RelationKind.EQ, N, K), Relation(RelationKind.NE, N, K)))
    test_division_placeholder_ignores_program_facts()
    test_a_redundant_fact_keeps_a_proof()
    test_unrelated_facts_simplify_equally()
    test_a_nonzero_fact_reaches_the_sympy_assumptions()
    test_a_real_ceiling_is_bounded_for_any_sign_of_its_argument()
    test_a_case_split_over_a_clamp_of_a_division_is_decided()
    test_a_strided_range_counts_whole_elements_on_both_sides_of_a_copy()
    test_a_sum_of_quotients_divides_once()
    test_a_ceiling_of_a_quotient_truncates_like_int_ceil()
    test_ceiling_div_takes_the_plain_integers_of_a_squeezed_range()
    test_the_tail_of_a_strip_mined_loop_is_consistent_over_nonnegative_bounds()
    test_an_iterator_range_proves_the_remaining_extent_nonnegative()
    test_an_unbounded_iterator_proves_nothing()
    test_a_given_fact_stays_provable_beside_a_bound_that_mixes_its_symbols()
    test_much_lt_implies_only_order_without_a_ratio()
    test_scales_require_a_runtime_recorder()
    for case in SCALE_RULE_CASES:
        test_scale_class_rules_record_their_exact_guards(*case)
    for query in UNSUPPORTED_SCALE_QUERIES:
        test_unsupported_scale_algebra_records_nothing(query)
    test_cached_scale_simplification_replays_assumptions()
    test_a_failed_trial_discards_scale_assumptions()
