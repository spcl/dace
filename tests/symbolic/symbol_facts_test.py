# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
from typing import cast

import pytest
import sympy

import dace
from dace import dtypes, subsets, symbolic, symbolic_facts
from dace.symbolic_facts import (
    Facts,
    InconsistentAssumptionsError,
    Predicate,
    Relation,
    RelationKind,
    Truth,
    as_relation,
    ask,
    comparison_relation,
    predicate_relation,
)

N = symbolic.symbol("N", dtypes.int64)
K = symbolic.symbol("K", dtypes.int32)
M = symbolic.symbol("M", dtypes.int64)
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
    floor = cast(sympy.Expr, symbolic.py_floor(N, 2))
    facts = facts_of(predicate_relation(Predicate.NONNEGATIVE, N))
    assert ask(Relation(RelationKind.LE, ZERO, floor), facts) is Truth.TRUE
    assert ask(Relation(RelationKind.LE, floor, N), facts) is Truth.TRUE
    assert ask(Relation(RelationKind.LE, N - 1, 2 * floor), facts) is Truth.TRUE
    assert (
        ask(Relation(RelationKind.LE, ONE, floor), facts_of(Relation(RelationKind.LE, sympy.Integer(2), N)))
        is Truth.TRUE
    )


def test_a_real_floor_of_an_integer_over_a_constant_is_bounded_like_its_integer_division():
    """``floor((N - 1) / 4) + 1`` is a stride-4 stage's extent: positive for every positive ``N``, which the real
    floor's bound ``(N - 1) / 4 - 1`` alone cannot show."""
    floor = cast(sympy.Expr, sympy.floor(N / 4 - sympy.Rational(1, 4)))
    facts = facts_of(predicate_relation(Predicate.POSITIVE, N))
    assert ask(Relation(RelationKind.LT, ZERO, floor + 1), facts) is Truth.TRUE
    assert ask(Relation(RelationKind.LE, ZERO, floor), facts) is Truth.TRUE
    assert ask(Relation(RelationKind.LT, ZERO, floor), facts) is not Truth.TRUE, "N = 1 floors to zero"


def test_division_of_unknown_sign_is_not_bounded():
    """A division of a numerator of unknown sign is not bounded."""
    assert (
        ask(Relation(RelationKind.LE, ZERO, cast(sympy.Expr, symbolic.py_floor(N, 2))), Facts.none()) is Truth.UNKNOWN
    )
    shifted = sympy.Mod(ITERATOR - 2, 2, evaluate=False)
    assert (
        ask(Relation(RelationKind.LE, ZERO, shifted), facts_of(Relation(RelationKind.LE, ZERO, ITERATOR)))
        is Truth.UNKNOWN
    )
    assert (
        ask(
            Relation(RelationKind.LE, ZERO, cast(sympy.Expr, symbolic.py_floor(N, K))),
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
    nested = cast(sympy.Expr, symbolic.py_floor(remainder, 2))
    assert ask(Relation(RelationKind.LT, nested, N), facts) is Truth.TRUE


def test_min_and_max_are_split_into_cases():
    assert ask(Relation(RelationKind.LE, sympy.Min(N, K), N), Facts.none()) is Truth.TRUE
    assert ask(Relation(RelationKind.LE, K, sympy.Max(N, K)), Facts.none()) is Truth.TRUE
    assert ask(Relation(RelationKind.LT, N, sympy.Min(N, K)), Facts.none()) is Truth.FALSE
    only_n = facts_of(predicate_relation(Predicate.NONNEGATIVE, N))
    assert ask(Relation(RelationKind.LE, ZERO, sympy.Min(N, K)), only_n) is Truth.UNKNOWN


def test_an_unknown_case_ends_the_case_split():
    """Once one case of a ``Min`` is unknown the answer is unknown: ten independent extrema are not split into all
    1024 combinations of their arguments."""
    terms = [sympy.Min(symbolic.symbol(f"a{k}"), symbolic.symbol(f"b{k}")) for k in range(10)]
    original = symbolic_facts.prove
    calls = 0

    def counted(query: Relation, facts: Facts) -> Truth:
        nonlocal calls
        calls += 1
        return original(query, facts)

    symbolic_facts.prove = counted
    try:
        answer = ask(Relation(RelationKind.LE, ZERO, sympy.Add(*terms)), Facts.none())
    finally:
        symbolic_facts.prove = original
    assert answer is Truth.UNKNOWN
    assert calls <= 2 * len(terms) + 1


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


def test_facts_contradicting_in_one_group_of_symbols_know_their_fallback():
    contradiction = [Relation(RelationKind.LT, N, K), Relation(RelationKind.LT, K, N)]
    unrelated = Relation(RelationKind.LE, ZERO, M)
    fallback = (unrelated,)
    contradicting = Facts([*contradiction, unrelated], INTEGERS, check=False, fallback=fallback)
    assert contradicting.known() == fallback
    consistent = Facts([contradiction[0], unrelated], INTEGERS, check=False, fallback=fallback)
    assert consistent.known() == consistent.relations
    assert ask(Relation(RelationKind.LT, N, K), consistent) is Truth.TRUE


def test_comparisons_become_relations_with_the_smaller_side_first():
    assert comparison_relation(sympy.Gt(N, K)) == Relation(RelationKind.LT, K, N)
    assert comparison_relation(sympy.Le(N, K)) == Relation(RelationKind.LE, N, K)
    assert comparison_relation(sympy.Eq(N, K)) == Relation(RelationKind.EQ, N, K)
    assert comparison_relation(sympy.Ne(N, K)) == Relation(RelationKind.NE, N, K)
    assert comparison_relation(sympy.And(sympy.Lt(N, K), sympy.Lt(K, M))) is None


# Reproducer (never remove): distribution_search's guard compares a truth value, which ask() subtracted and raised on
def test_a_comparison_of_truth_values_is_no_relation():
    condition = symbolic.pystr_to_symbolic("(N == K) == M")
    assert comparison_relation(condition) is None


@pytest.mark.parametrize("fact", [N > K, "N > K", Relation(RelationKind.LT, K, N)])
def test_a_fact_is_a_comparison_its_text_or_a_relation(fact):
    assert as_relation(fact) == Relation(RelationKind.LT, K, N)


@pytest.mark.parametrize("fact", [N == K, N > N, N + K, "N"])
def test_a_fact_without_a_comparison_of_symbols_is_refused(fact):
    """``N == K`` compares the two objects in Python, so it must not pass as an equality."""
    with pytest.raises(ValueError, match="not a comparison"):
        as_relation(fact)


def test_facts_between_symbols_and_constants_chain():
    facts = facts_of(as_relation(N > K), as_relation(K > 2), as_relation(N < M))
    assert ask(as_relation(N > 3), facts) is Truth.TRUE
    assert ask(as_relation(M >= K + 2), facts) is Truth.TRUE
    assert ask(as_relation(M <= 4), facts) is Truth.FALSE
    assert ask(as_relation(M > 5), facts) is Truth.UNKNOWN


def test_divisibility_fact_proves_divisibility_by_a_factor():
    facts = facts_of(Relation(RelationKind.DIVIDES, sympy.Integer(4), N))
    assert ask(Relation(RelationKind.DIVIDES, sympy.Integer(2), N + 6), facts) is Truth.TRUE
    assert ask(Relation(RelationKind.DIVIDES, sympy.Integer(8), N), facts) is Truth.UNKNOWN
    assert ask(Relation(RelationKind.DIVIDES, sympy.Integer(4), N), Facts.none()) is Truth.UNKNOWN


def test_exact_division_folds():
    facts = facts_of(Relation(RelationKind.DIVIDES, K, N))
    assert ask(Relation(RelationKind.EQ, symbolic.py_floor(N, K) * K, N), facts) is Truth.TRUE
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


# Reproducer: Fix ten symbol-registry review findings (648819b75d)
def test_divisibility_keeps_the_order_facts_of_its_multiple():
    facts = facts_of(Relation(RelationKind.DIVIDES, sympy.Integer(4), N), Relation(RelationKind.LT, ZERO, N))
    assert ask(Relation(RelationKind.LE, ZERO, N), facts) is Truth.TRUE
    assert ask(Relation(RelationKind.DIVIDES, sympy.Integer(4), N), facts) is Truth.TRUE


# Reproducer: Fix the second round of symbol-registry review findings (88205a5616)
def test_simplify_writes_a_divisibility_quotient_back():
    facts = facts_of(Relation(RelationKind.DIVIDES, sympy.Integer(4), N))
    assert {str(free) for free in sympy.sympify(symbolic.simplify(N / 4, facts)).free_symbols} == {"N"}


# Reproducer: Fix the second round of symbol-registry review findings (88205a5616)
def test_inequality_of_identical_expressions_is_false():
    assert ask(Relation(RelationKind.NE, N, N), Facts.none()) is Truth.FALSE


# Reproducer: Facts: ask a division-generalized query whole, not split on an extremum it lost (786bb63ba8)
def test_extremum_only_inside_a_division_is_generalized_away_without_error():
    """A Min that occurs only inside a division leaves no extremum once the division is generalized to a fresh
    symbol; the generalized query must still be asked rather than split on an extremum it no longer has. The trip
    count of a tile loop ``range(i, min(i + 13, N), 7)`` (``jacobi_2d_tile_4lvl_silly``) raised an IndexError."""
    trips = cast(sympy.Expr, symbolic.py_floor(sympy.Min(N, ITERATOR + 13) - ITERATOR - 1, 7) + 1)
    assert ask(predicate_relation(Predicate.NEGATIVE, trips), Facts.none()) is Truth.UNKNOWN
    inside = facts_of(Relation(RelationKind.LT, ITERATOR, N))
    assert ask(predicate_relation(Predicate.NEGATIVE, trips), inside) is Truth.FALSE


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
    query = Relation(RelationKind.LE, ZERO, sympy.Min(symbolic.py_floor(N, 2), K))
    assert ask(query, facts) is Truth.UNKNOWN


def test_a_redundant_fact_keeps_a_proof():
    """``0 <= N`` follows from ``0 <= i <= N - 1``; stating it too leaves ``2 * N - 2 >= 0`` provable."""
    query = Relation(RelationKind.LE, ZERO, 2 * N - 2)
    iterator_range = [Relation(RelationKind.LE, ZERO, ITERATOR), Relation(RelationKind.LE, ITERATOR, N - 1)]
    assert ask(query, facts_of(*iterator_range)) is Truth.TRUE
    assert ask(query, facts_of(predicate_relation(Predicate.NONNEGATIVE, N), *iterator_range)) is Truth.TRUE


def test_an_order_on_a_symbol_bound_to_an_array_element_is_kept():
    """``x = a[i]`` solves ``x`` away, so ``0 <= x`` is an order over ``a[i]`` alone, kept as a bound."""
    # Reproducer: spgemm_hash's ``2**Max(0, row_bin[row])`` table size stayed a libm ``pow`` in its hash probe loop.
    element = symbolic.pystr_to_symbolic("a[i]")
    bound = facts_of(Relation(RelationKind.EQ, M, element))
    assert ask(Relation(RelationKind.LE, ZERO, sympy.Max(0, M)), bound) is Truth.TRUE
    case = bound.with_relations([Relation(RelationKind.LE, ZERO, M)])
    assert ask(Relation(RelationKind.LE, ZERO, M), case) is Truth.TRUE
    assert ask(Relation(RelationKind.LE, ONE, sympy.Max(0, M)), bound) is Truth.UNKNOWN


def test_a_scaled_order_on_an_array_element_bounds_the_element():
    """``x = a[i]`` and ``0 <= 2 * x - 1`` leave the residual ``2 * a[i] - 1``, half of which bounds ``a[i]``."""
    # Reproducer: mg_vcycle's prolongation hull kept ``Min(nc*a, nc*b)`` for ``nc = ns[up + 1]`` over a nonempty
    # ``range(2 * nc)``, an unreadable separation check lift_trivial_if spent seconds on.
    element = symbolic.pystr_to_symbolic("a[i]")
    facts = facts_of(Relation(RelationKind.EQ, M, element), Relation(RelationKind.LE, ZERO, 2 * M - 1))
    assert ask(Relation(RelationKind.LE, ZERO, M), facts) is Truth.TRUE


def test_facts_about_unrelated_symbols_share_one_simplification():
    """Facts differing only in symbols an expression does not reach simplify it through one cached entry."""
    iterator_range = [Relation(RelationKind.LE, ONE, ITERATOR), Relation(RelationKind.LE, ITERATOR, N - 2)]
    first = facts_of(*iterator_range, Relation(RelationKind.LE, ZERO, K))
    second = facts_of(*iterator_range, Relation(RelationKind.LE, ZERO, M))
    assert first.about({"i"}) == second.about({"i"}) == facts_of(*iterator_range).about({"i"})
    symbolic.simplify_under.cache_clear()
    assert symbolic.simplify_under(sympy.Max(ITERATOR - 1, 0), first) == ITERATOR - 1
    assert symbolic.simplify_under(sympy.Max(ITERATOR - 1, 0), second) == ITERATOR - 1
    assert symbolic.simplify_under.cache_info().hits == 1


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
    x = symbolic.py_floor(n, 2)
    assert symbolic.provably_le(sympy.Min(x, n - 1), sympy.Max(x, 0), Facts.none())


def test_a_strided_range_counts_whole_elements_on_both_sides_of_a_copy():
    """``src[0:N:2] -> [0:N/2]`` counts ``ceiling(N/2)`` elements on both sides."""
    memlet = dace.Memlet("src[0:N:2] -> [0:N/2]")
    assert memlet.subset.num_elements() == memlet.other_subset.num_elements()


def test_a_sum_of_quotients_divides_once():
    """``floor(x/2 + y/2)`` divides once, as an exact floor (``py_floor``) for operands of unknown sign."""
    x, y = symbolic.symbol("x"), symbolic.symbol("y")
    # The scope types the names: another test's float ``x`` may be the object SymPy hands back
    with symbolic.serialization_symbol_dtypes({"x": dace.int64, "y": dace.int64}):
        assert symbolic.symstr(sympy.floor(x / 2 + y / 2), cpp_mode=True) == "(py_floor(x + y, 2))"
        assert symbolic.symstr(sympy.ceiling(x / 2 + y / 2), cpp_mode=True) == "(int_ceil(x + y, 2))"


def test_a_ceiling_of_a_quotient_is_exact_like_int_ceil():
    """``ceiling(x/4)`` prints as ``int_ceil``, an exact ceiling for any sign: ``x/4 + 1`` bounds it for every ``x``."""
    x = symbolic.symbol("x", dace.int64)
    assert symbolic.symstr(sympy.ceiling(x / 4), cpp_mode=True) == "(int_ceil(x, 4))"
    upper = symbolic.Relation(symbolic.RelationKind.LE, sympy.ceiling(x / 4), x / 4 + 1)
    assert symbolic.holds(upper, Facts.none())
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
            Relation(RelationKind.LE, 8 * symbolic.py_floor(t - p, 8), k),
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


def test_positive_integer_is_at_least_one():
    facts = facts_of(predicate_relation(Predicate.POSITIVE, N))
    assert ask(Relation(RelationKind.LE, ZERO, N - 1), facts) is Truth.TRUE


def test_strict_relation_implies_weak():
    facts = facts_of(Relation(RelationKind.LT, K, N))
    assert ask(Relation(RelationKind.LE, K, N), facts) is Truth.TRUE


def test_relations_chain_transitively():
    facts = facts_of(Relation(RelationKind.LT, K, N), Relation(RelationKind.LE, N, M))
    assert ask(Relation(RelationKind.LT, K, M), facts) is Truth.TRUE


def test_iterator_range_bounds_the_last_index():
    facts = facts_of(Relation(RelationKind.LE, ZERO, ITERATOR), Relation(RelationKind.LT, ITERATOR, N))
    assert ask(Relation(RelationKind.LE, ITERATOR, N - 1), facts) is Truth.TRUE


def test_contrary_relation_is_false():
    facts = facts_of(Relation(RelationKind.LT, K, N))
    assert ask(Relation(RelationKind.LE, N, K), facts) is Truth.FALSE


# Reproducer: a nested SDFG assuming ``0 < R`` was refused in a map ``0:N + 2*R:512`` ("assumes 0 < R, which is not provable")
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


if __name__ == "__main__":
    test_a_real_floor_of_an_integer_over_a_constant_is_bounded_like_its_integer_division()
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
    test_an_unknown_case_ends_the_case_split()
    test_an_extremum_only_inside_a_division_is_asked_without_cases()
    test_tiled_range_bounds_the_index()
    test_contradicting_predicates_raise()
    test_contradicting_relations_raise()
    test_facts_contradicting_in_one_group_of_symbols_know_their_fallback()
    test_comparisons_become_relations_with_the_smaller_side_first()
    test_a_comparison_of_truth_values_is_no_relation()
    for fact in (N > K, "N > K", Relation(RelationKind.LT, K, N)):
        test_a_fact_is_a_comparison_its_text_or_a_relation(fact)
    for fact in (N == K, N > N, N + K, "N"):
        test_a_fact_without_a_comparison_of_symbols_is_refused(fact)
    test_facts_between_symbols_and_constants_chain()
    test_divisibility_fact_proves_divisibility_by_a_factor()
    test_exact_division_folds()
    test_numeric_divisibility_is_decided()
    test_simplify_keeps_names_of_its_scope()
    test_divisibility_keeps_the_order_facts_of_its_multiple()
    test_simplify_writes_a_divisibility_quotient_back()
    test_inequality_of_identical_expressions_is_false()
    test_extremum_only_inside_a_division_is_generalized_away_without_error()
    test_contradicting_nonzero_facts((Relation(RelationKind.NE, N, N),))
    test_contradicting_nonzero_facts((Relation(RelationKind.EQ, N, ZERO), Relation(RelationKind.NE, N, ZERO)))
    test_contradicting_nonzero_facts((Relation(RelationKind.EQ, N, K), Relation(RelationKind.NE, N, K)))
    test_division_placeholder_ignores_program_facts()
    test_a_redundant_fact_keeps_a_proof()
    test_an_order_on_a_symbol_bound_to_an_array_element_is_kept()
    test_facts_about_unrelated_symbols_share_one_simplification()
    test_a_nonzero_fact_reaches_the_sympy_assumptions()
    test_a_real_ceiling_is_bounded_for_any_sign_of_its_argument()
    test_a_case_split_over_a_clamp_of_a_division_is_decided()
    test_a_strided_range_counts_whole_elements_on_both_sides_of_a_copy()
    test_a_sum_of_quotients_divides_once()
    test_a_ceiling_of_a_quotient_is_exact_like_int_ceil()
    test_ceiling_div_takes_the_plain_integers_of_a_squeezed_range()
    test_the_tail_of_a_strip_mined_loop_is_consistent_over_nonnegative_bounds()
    test_an_iterator_range_proves_the_remaining_extent_nonnegative()
    test_an_unbounded_iterator_proves_nothing()
    test_a_given_fact_stays_provable_beside_a_bound_that_mixes_its_symbols()
    test_contradicting_nonzero_facts((Relation(RelationKind.NE, N, N),))
    test_contradicting_nonzero_facts((Relation(RelationKind.EQ, N, ZERO), Relation(RelationKind.NE, N, ZERO)))
    test_contradicting_nonzero_facts((Relation(RelationKind.EQ, N, K), Relation(RelationKind.NE, N, K)))
