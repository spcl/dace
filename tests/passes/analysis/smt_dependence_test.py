# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Verdicts of the SMT dependence oracle.

The oracle answers three questions for ``LoopToMap``: is a write injective over the iteration
domain, and does a read/write pair carry a RAW, a WAR, or nothing. Every case below is one the
affine classifier cannot decide, and each asserts the exact verdict rather than "not None" --
a wrong verdict here is a miscompile (``RAW`` reported as ``none`` parallelizes a recurrence),
not a missed optimization.
"""

import math

import pytest
import sympy as sp
import z3

from dace import symbolic
from dace.transformation.passes.analysis import array_facts, smt_dependence

#: ``z3-solver`` is a hard dependency of this branch (``pyproject.toml`` marks it "Not optional":
#: LoopToMap and the canonicalize parallelization band query the oracle), so an absent solver is a
#: broken install, not a reason to report green.
assert smt_dependence.has_z3(), "z3-solver is a required dependency but the SMT oracle is unavailable"

I = symbolic.pystr_to_symbolic("i")
N = symbolic.pystr_to_symbolic("N")


def test_injective_writes_are_proven():
    """``2*i`` and ``i*i`` touch a distinct element per iteration on ``[0, N]``."""
    assert smt_dependence.prove_injective_write(2 * I, "i", 0, N, 1) is True
    assert smt_dependence.prove_injective_write(I * I, "i", 0, N, 1) is True


def test_colliding_write_is_refused():
    """``i % 2`` maps every iteration onto two slots, so the oracle must NOT certify it."""
    assert smt_dependence.prove_injective_write(sp.Mod(I, 2), "i", 0, N, 1) is not True


def test_read_behind_the_write_is_a_raw():
    """``A[i-1]`` read against ``A[i]`` written: iteration ``k`` reads what ``k-1`` wrote."""
    assert smt_dependence.classify_read_write_pair(I - 1, I, "i", 0, N) == "RAW"


def test_read_ahead_of_the_write_is_a_war():
    """``A[i+1]`` read against ``A[i]`` written: the alias only ever runs read-before-write."""
    assert smt_dependence.classify_read_write_pair(I + 1, I, "i", 0, N) == "WAR"


def test_disjoint_accesses_carry_nothing():
    """The read sits past the end of the write's range for every in-domain iteration."""
    assert smt_dependence.classify_read_write_pair(I + N + 1, I, "i", 0, N) == "none"


def test_a_guard_can_break_the_raw_chain():
    """Guarding the read with ``i > N`` empties it of in-domain iterations, so no RAW remains
    -- the shape the oracle exists for, where the guard and not the subscript decides."""
    guard = sp.StrictGreaterThan(I, N)
    assert smt_dependence.classify_read_write_pair(I - 1, I, "i", 0, N, read_guard=guard) == "none"


def test_an_opaque_function_proves_no_independence():
    """An opaque function is uninterpreted: no verdict that admits a lift (``none``, ``WAR``) can rest on it."""
    opaque = sp.Function("f")(I)
    assert smt_dependence.classify_read_write_pair(opaque, I, "i", 0, N) not in ("none", "WAR")
    assert smt_dependence.prove_injective_write(opaque, "i", 0, N, 1) is not True


def test_read_ahead_excludes_the_readers_own_iteration():
    """``prove_read_ahead`` is what a snapshot rewrite needs, and no verdict from
    :func:`classify_read_write_pair` implies it -- not even the strongest one.

    ``A[i]`` read against ``A[i]`` written classifies ``'none'``: two DIFFERENT iterations never
    touch a common element. The read still aliases the write of its OWN iteration, so redirecting
    it to a pre-loop snapshot would hand it the stale original instead of the value that iteration
    just produced. Only the read-ahead question excludes that, and it does."""
    assert smt_dependence.classify_read_write_pair(I, I, "i", 0, N) == "none"
    assert smt_dependence.prove_read_ahead(I, I, "i", 0, N) is not True
    assert smt_dependence.prove_read_ahead(I + 1, I, "i", 0, N) is True


def test_read_ahead_reads_the_guard():
    """A non-affine subscript with no guard could land anywhere, including on an element an
    earlier iteration wrote; the same subscript under ``P > i`` cannot. The guard, not the
    subscript, is what makes the second one provable -- the ``A[IDX[i]*IDX[i-1]]`` shape."""
    p = symbolic.pystr_to_symbolic("P")
    assert smt_dependence.prove_read_ahead(p, I, "i", 0, N) is not True
    assert smt_dependence.prove_read_ahead(p, I, "i", 0, N, read_guard=sp.StrictGreaterThan(p, I)) is True


def test_dace_connectives_reach_the_solver():
    """``pystr_to_symbolic`` keeps ``and`` / ``or`` / ``not`` as DaCe function nodes rather than
    folding them to sympy's, so a guard collected off a ``ConditionalBlock`` arrives in that form.
    It used to fall through the translator to ``None``, which silently disarmed every
    guard-dependent proof -- the failure mode is a REFUSAL, so nothing ever flagged it."""
    guard = symbolic.pystr_to_symbolic("(P > i) and (P < N)")
    assert str(guard.func) == "AND", guard
    p = symbolic.pystr_to_symbolic("P")
    assert smt_dependence.prove_read_ahead(p, I, "i", 0, N, read_guard=guard) is True


def test_chunked_ranges_are_proven_disjoint():
    """The anti-dependence chunk shape: iteration ``i`` owns ``[i, Min(N - 2, i + 4095)]`` and the
    loop steps by 4096, so the intervals tile the array without overlapping. The tail clamp is the
    whole point -- it is what defeats the affine ``a*i+b`` matcher, so the oracle has to carry the
    ``Min`` through to the solver rather than give up on it."""
    hi = sp.Min(N - 2, I + 4095)
    assert smt_dependence.prove_disjoint_write_ranges(I, hi, "i", 1, N - 2, 4096) is True


def test_the_same_chunk_shape_at_unit_step_is_refused():
    """Identical intervals, ``step = 1``: every chunk now overlaps its neighbour, so the verdict
    has to flip. This is what pins the step onto the solver's domain -- without that constraint
    the oracle sees the same formula for both loops and cannot answer them differently."""
    hi = sp.Min(N - 2, I + 4095)
    assert smt_dependence.prove_disjoint_write_ranges(I, hi, "i", 1, N - 2, 1) is False


def test_overlapping_chunks_are_refused():
    """Same shape, one element too wide: chunk ``i`` reaches ``i + 4096`` while chunk ``i + 4096``
    starts there, so consecutive chunks share an element and the loop is NOT parallel. The oracle
    must refuse -- certifying this would parallelize a genuine write-write conflict."""
    assert smt_dependence.prove_disjoint_write_ranges(I, I + 4096, "i", 1, N - 2, 4096) is False


def test_a_range_wider_than_the_step_is_refused():
    """A unit-step loop writing ``[i, i + 1]`` overlaps every neighbour. Refusing is the whole
    guard against reading interval disjointness off the lower bound alone."""
    assert smt_dependence.prove_disjoint_write_ranges(I, I + 1, "i", 0, N, 1) is False


def test_an_empty_interval_never_collides():
    """``[i + 1, i]`` is empty, so no iteration writes anything and disjointness is vacuous. The
    intersection test has to yield that on its own rather than needing an emptiness special case."""
    assert smt_dependence.prove_disjoint_write_ranges(I + 1, I, "i", 0, N, 1) is True


M = symbolic.pystr_to_symbolic("M")


def test_mirrored_triangular_boxes_meet_only_inside_one_iteration():
    """Polybench covariance: iteration ``i`` writes row tail ``cov[i, i:M]`` and column tail
    ``cov[i:M, i]``. An element in both needs ``i' >= i`` from the column and ``i >= i'`` from the
    row, so the two boxes can only meet when the iterations coincide. Neither box is a point and
    neither dimension is disjoint on its own, so this is the case no other test in the file covers
    and the one that decides whether covariance parallelizes at all."""
    row = [(I, I), (I, M - 1)]
    col = [(I, M - 1), (I, I)]
    assert smt_dependence.prove_disjoint_access_boxes(row, col, "i", 0, M - 1, 1) is True


def test_full_row_against_full_column_is_refused():
    """Drop the triangular clamp and the same shape becomes a genuine conflict: ``cov[i, 0:M]``
    and ``cov[0:M, i]`` share element ``(i, i')`` for EVERY pair. Refusing this is what stops the
    certificate from being read off the transpose alone."""
    row = [(I, I), (sp.Integer(0), M - 1)]
    col = [(sp.Integer(0), M - 1), (I, I)]
    assert smt_dependence.prove_disjoint_access_boxes(row, col, "i", 0, M - 1, 1) is False


def test_one_dimension_disjoint_settles_the_whole_box():
    """A box needs only ONE dimension to separate. ``a[2*i, 0:M]`` against ``a[2*i + 1, 0:M]``
    splits the rows even/odd, so the boxes never alias however total the second dimension is."""
    even = [(2 * I, 2 * I), (sp.Integer(0), M - 1)]
    odd = [(2 * I + 1, 2 * I + 1), (sp.Integer(0), M - 1)]
    assert smt_dependence.prove_disjoint_access_boxes(even, odd, "i", 0, M - 1, 1) is True


def test_a_shifted_row_pair_is_refused():
    """The near miss of the case above: ``a[i, :]`` and ``a[i + 1, :]`` DO collide, because
    iteration ``i`` and iteration ``i + 1`` both land on row ``i + 1``. Parallelizing that is a
    write-write race, so the split must come from the indices, not from the pair being distinct."""
    here = [(I, I), (sp.Integer(0), M - 1)]
    next_ = [(I + 1, I + 1), (sp.Integer(0), M - 1)]
    assert smt_dependence.prove_disjoint_access_boxes(here, next_, "i", 0, M - 1, 1) is False


def test_neighbouring_row_bands_are_refused():
    """``a[i:i+2, :]`` against itself: consecutive iterations share a row, so the boxes overlap
    and the oracle must refuse. Guards the intersection test against being read off the lower
    bounds alone, the box analogue of the interval case above."""
    band = [(I, I + 1), (sp.Integer(0), M - 1)]
    assert smt_dependence.prove_disjoint_access_boxes(band, band, "i", 0, M - 1, 1) is False


def test_a_backward_loop_is_reasoned_about_in_its_own_direction():
    """A negative step counts DOWN, so the iteration domain is ``end .. start``.

    Emitting ``start <= i <= end`` for it makes the domain EMPTY, and an implication with an
    unsatisfiable antecedent is vacuously valid -- so every query on a backward loop came back
    "provably disjoint". adi's backward sweep is the shape: iteration ``j`` writes column ``j``
    and reads column ``j+1``, which iteration ``j+1`` wrote, and it was certified disjoint and
    parallelized. Both directions of the same access pair are asserted here because a fix that
    merely swaps the bounds unconditionally would break the forward one instead.
    """
    j = symbolic.pystr_to_symbolic("j")
    here = [(sp.Integer(1), M - 2), (j, j)]
    ahead = [(sp.Integer(1), M - 2), (j + 1, j + 1)]
    assert smt_dependence.prove_disjoint_access_boxes(here, ahead, "j", M - 2, 1, -1) is False
    assert smt_dependence.prove_disjoint_access_boxes(here, ahead, "j", 1, M - 2, 1) is False


def test_a_backward_loop_orders_its_iterations_downward():
    """Under a negative step the EARLIER iteration has the LARGER iterator. Iteration ``i`` reads
    ``A[i + 1]``, which iteration ``i + 1`` wrote before it: a RAW, and never a read-ahead a
    snapshot may break. ``A[i - 1]`` is the read-ahead there, written only by a later iteration."""
    assert smt_dependence.classify_read_write_pair(I + 1, I, "i", N - 2, 0, -1) == "RAW"
    assert smt_dependence.prove_read_ahead(I + 1, I, "i", N - 2, 0, -1) is not True
    assert smt_dependence.classify_read_write_pair(I - 1, I, "i", N - 1, 1, -1) == "WAR"
    assert smt_dependence.prove_read_ahead(I - 1, I, "i", N - 1, 1, -1) is True


def test_an_unknown_step_direction_is_inconclusive():
    """A symbolic step could travel either way, and the wrong guess is the vacuity above -- so
    the oracle abstains instead of picking one."""
    row = [(I, I), (sp.Integer(0), M - 1)]
    col = [(I, M - 1), (I, I)]
    assert smt_dependence.prove_disjoint_access_boxes(row, col, "i", 0, M - 1, symbolic.pystr_to_symbolic("s")) is None


def test_boxes_of_different_rank_are_inconclusive():
    """Nothing to align dimension-wise, so the oracle abstains rather than guessing."""
    assert smt_dependence.prove_disjoint_access_boxes([(I, I)], [(I, I), (I, I)], "i", 0, M - 1, 1) is None


def test_an_indirect_read_reaches_the_solver():
    """``A[IDX[i]]`` read against ``A[i]`` written: the subscript becomes a Select, not an exception.

    The rank of a cached z3 array is measured off its SORT. Classifying that sort with the
    expression-level ``z3.is_array_sort`` raises ``ast is not an expression`` and takes every
    subscripted read down with it, so this asserts the verdict, not merely that nothing raised.
    """
    assert smt_dependence.classify_read_write_pair(symbolic.pystr_to_symbolic("IDX[i]"), I, "i", 0, N) == "RAW"


def test_one_name_read_at_two_ranks_is_refused():
    """``A[IDX[i]]`` against ``A[IDX[i, i]]``: the array cache is keyed by NAME, so one rank's Select
    chain would be applied to the other's sort. z3 does not reject the ill-sorted term -- it
    segfaults inside the solver -- so the oracle has to abstain here."""
    assert (
        smt_dependence.classify_read_write_pair(
            symbolic.pystr_to_symbolic("IDX[i]"), symbolic.pystr_to_symbolic("IDX[i, i]"), "i", 0, N
        )
        is None
    )


def test_a_starved_solver_budget_abstains_on_every_call():
    """A budget no query fits abstains identically each time; the default budget proves the same query."""
    starved = [smt_dependence.prove_injective_write(I * I, "i", 0, N, 1, rlimit=1) for attempt in range(20)]
    assert starved == [None] * 20
    assert smt_dependence.prove_injective_write(I * I, "i", 0, N, 1) is True


def test_the_solver_budget_is_resource_units_not_wall_clock(monkeypatch: pytest.MonkeyPatch):
    """A wall-clock limit lets machine load flip a verdict; a resource budget cannot."""
    option_names = []
    original_set = z3.Solver.set

    def recording_set(solver: z3.Solver, *args: object, **keys: object) -> None:
        option_names.extend(str(name) for name in args[::2])
        option_names.extend(keys)
        original_set(solver, *args, **keys)

    monkeypatch.setattr(z3.Solver, "set", recording_set)
    assert smt_dependence.prove_injective_write(I * I, "i", 0, N, 1) is True
    assert "rlimit" in option_names
    assert "timeout" not in option_names


def test_a_verdict_does_not_depend_on_the_queries_asked_before():
    """z3 orders its search by the numbers of a context's terms: in one shared context the terms of earlier queries
    changed the work of a later one, and near the budget its verdict (``CMod(i + K, N)`` was proven or not)."""
    write = symbolic.pystr_to_symbolic("CMod(i + K, N)")
    seen, others = [], []
    for count in (0, 1, 5, 37):
        others += [z3.Int(f"other_{count}_{k}") * z3.Int(f"term_{count}_{k}") > k for k in range(count)]
        before = smt_dependence.spent_units()
        verdict = smt_dependence.prove_injective_write(write, "i", 0, N - 1, 1, rlimit=300_000)
        seen.append((verdict, smt_dependence.spent_units() - before))
    assert len(set(seen)) == 1, seen


def test_the_encoding_of_a_sum_does_not_depend_on_the_queries_asked_before():
    """z3 sorts the terms of a summand by their numbers, which follow the order in which they were first made."""
    k = sp.Symbol("k", integer=True)
    reads = [symbolic.Subscript(sp.Symbol(name), k) for name in ("a", "b", "c")]
    encoded = []
    for order in (reads, reads[::-1]):
        earlier = [smt_dependence._sympy_to_z3(read, {}, {}) for read in order]
        encoded.append(smt_dependence.sum_term(sp.Sum(sum(reads), (k, 0, N)), {}, {}).sexpr())
        del earlier
    assert encoded[0] == encoded[1]


SIGNS = [(7, 2), (-7, 2), (7, -2), (-7, -2), (6, 3), (-6, 3)]
A, B = sp.Symbol("a", integer=True), sp.Symbol("b", integer=True)
EXACT = {
    "py_floor": (symbolic.py_floor(A, B), lambda a, b: a // b),
    "int_ceil": (symbolic.int_ceil(A, B), lambda a, b: -(-a // b)),
    "Mod": (sp.Mod(A, B), lambda a, b: a % b),
    "py_mod": (sp.Function("py_mod")(A, B), lambda a, b: a % b),
    "CMod": (symbolic.CMod(A, B), lambda a, b: int(math.fmod(a, b))),
    "Abs": (sp.Abs(A - B), lambda a, b: abs(a - b)),
    "floor": (sp.floor(A / 3), lambda a, b: a // 3),
    "ceiling": (sp.ceiling((A + B) / 4), lambda a, b: -(-(a + b) // 4)),
    "IfExpr": (symbolic.IfExpr(A < B, A, B), lambda a, b: min(a, b)),
}


@pytest.mark.parametrize("name", sorted(EXACT))
@pytest.mark.parametrize("a, b", SIGNS)
def test_integer_functions_reach_the_solver_exactly(name, a, b):
    """Each integer function means in z3 what it means in the program, for every sign of its operands."""
    expr, value = EXACT[name]
    term = smt_dependence._sympy_to_z3(expr, {}, {})
    solver = z3.Solver()
    solver.add(z3.Int("a") == a, z3.Int("b") == b, term != value(a, b))
    assert solver.check() == z3.unsat


def test_a_symbolic_power_is_at_least_one_and_a_negative_one_untranslatable():
    """``2 ** b`` for ``b >= 0`` is at least 1; ``a ** -1`` is a fraction, no integer term."""
    for power in (2**B, symbolic.ipow(2, B)):
        term = smt_dependence._sympy_to_z3(power, {}, {})
        solver = z3.Solver()
        solver.add(z3.Int("b") >= 0, term < 1)
        assert solver.check() == z3.unsat
    assert smt_dependence._sympy_to_z3(A**-1, {}, {}) is None


def test_an_unknown_function_is_the_same_value_for_the_same_arguments():
    """An uninterpreted function decides nothing about its value, only that equal arguments agree."""
    f = sp.Function("opaque")
    assert smt_dependence.prove_injective_write(f(I) + 2 * I, "i", 0, N, 1) is not True
    assert smt_dependence.prove_injective_write(f(N) + I, "i", 0, N, 1) is True


def test_uninterpreted_function_in_guard_never_emits_witness():
    """An uninterpreted function inside a branch guard must abstain instead of fabricating a witness."""
    opaque = sp.Function("opaque")
    guard = ((sp.Gt(opaque(I), 0), True),)
    witness = smt_dependence.find_conflict_witness(
        first=(sp.Integer(0),),
        second=(sp.Integer(0),),
        outer=(),
        first_iters=(("i", 0, N - 1, 1),),
        second_iters=(("i", 0, N - 1, 1),),
        sizes={"N"},
        guards=(guard, guard),
    )
    assert witness is None


def test_a_loop_over_blocks_has_a_witness_and_one_over_an_unknown_divisor_has_none():
    """``acc += count[b]`` for ``b < ceil(N / 16)`` hands ``acc`` on. A divisor that may be zero is no arithmetic."""
    for divisor, found in (("16", True), ("K", False)):
        blocks = symbolic.pystr_to_symbolic(f"int_ceil(N, {divisor})")
        witness = smt_dependence.find_conflict_witness(
            first=(sp.Integer(0),),
            second=(sp.Integer(0),),
            first_iters=(("i", 0, blocks - 1, 1),),
            second_iters=(("i", 0, blocks - 1, 1),),
            sizes={"N", "K"},
        )
        assert (witness is not None) is found
        assert witness is None or (witness["i__a"], witness["i__b"], witness["N"] > 16) == (0, 1, True)


def conflict_witness(guard_text, declared):
    """Two iterations of ``a[0]`` writes under ``guard_text`` over the free input ``p``: a witness dict, or ``None``."""
    guard = ((symbolic.pystr_to_symbolic(guard_text), True),)
    return smt_dependence.find_conflict_witness(
        first=(sp.Integer(0),),
        second=(sp.Integer(0),),
        outer=(),
        first_iters=(("i", 0, N - 1, 1),),
        second_iters=(("i", 0, N - 1, 1),),
        sizes={"N"},
        guards=(guard, guard),
        declared_arrays=declared,
    )


def test_a_declared_unbounded_nondecreasing_input_admits_no_decreasing_witness():
    """``p[0] > p[1]`` fires only on a decreasing ``p``: with ``p`` declared nondecreasing (no bounds stated) the
    guard can never hold, so no witness may name it -- the bounded declaration already refused it."""
    assert isinstance(conflict_witness("p[0] > p[1]", None), dict), "undeclared, the guard input can decrease"
    unbounded = {"p": (symbolic.Premise(symbolic.FactKind.ORDER),)}
    assert conflict_witness("p[0] > p[1]", unbounded) is None
    bounded = {"p": (symbolic.Premise(symbolic.FactKind.ORDER, sp.Integer(0), N - 1),)}
    assert conflict_witness("p[0] > p[1]", bounded) is None


def test_a_declared_strict_bound_excludes_its_lower_end_from_the_witness_search():
    """``p[0] < 1`` fires on a nonnegative ``p`` (``p[0] == 0``) but never on a positive one: the strict lower bound
    ``p > 0`` of an integer entry is ``p >= 1``."""
    nonnegative = {"p": (symbolic.Premise(symbolic.FactKind.BOUND, sp.Integer(0)),)}
    positive = {"p": (symbolic.Premise(symbolic.FactKind.BOUND, sp.Integer(0), strict=True),)}
    assert isinstance(conflict_witness("p[0] < 1", nonnegative), dict)
    assert conflict_witness("p[0] < 1", positive) is None


def test_a_declared_order_with_a_width_admits_no_closer_witness():
    """``p[1] < p[0] + 2`` never holds when ``p[0] + 2 <= p[1]``, and does when only ``p[0] <= p[1]``."""
    wide = {"p": (symbolic.disjoint_segments(0, N - 1, 2),)}
    plain = {"p": (symbolic.Premise(symbolic.FactKind.ORDER, sp.Integer(0), N - 1),)}
    assert isinstance(conflict_witness("p[1] < p[0] + 2", plain), dict)
    assert conflict_witness("p[1] < p[0] + 2", wide) is None


# Reproducer: a counter scan's segments [p[x], p[x] + 2x + 1) were not known disjoint (canonicalize_lift_counter_scan)
def test_a_declared_order_with_a_width_per_segment_admits_no_closer_witness():
    """Segment ``x`` is ``2x + 1`` wide: ``p[2] < p[1] + 3`` never holds, ``p[2] < p[1] + 4`` can."""
    width = symbolic.pystr_to_symbolic("2 * x + 1")
    ragged = {"p": (symbolic.Premise(symbolic.FactKind.ORDER, sp.Integer(0), None, width=width, element="x"),)}
    assert conflict_witness("p[2] < p[1] + 3", ragged) is None
    assert conflict_witness("p[1] < p[0] + 1", ragged) is None
    assert isinstance(conflict_witness("p[2] < p[1] + 4", ragged), dict)


def test_a_declared_fact_of_an_unencoded_kind_refuses_the_witness_search():
    """A ``SEGMENT`` ``DISTINCT`` premise is not stated over the read elements, so the search refuses instead of
    naming a model (``p[i] == 0`` at two iterations) it never checked against the premise."""
    assert isinstance(conflict_witness("p[i] == 0", None), dict), "undeclared, both iterations can read 0"
    segment = {
        "p": (symbolic.Premise(symbolic.FactKind.DISTINCT, group=symbolic.DistinctGroup.SEGMENT, segments="rows"),)
    }
    assert conflict_witness("p[i] == 0", segment) is None


def test_a_declared_fact_on_a_two_dimensional_guard_input_refuses_the_witness_search():
    """``p[i, i] < 0`` never fires on a nonnegative ``p``, but the read indices of a two-dimensional input do not
    name its elements to the one-dimensional encoding, so the search refuses rather than choosing ``p[i, i] < 0``."""
    assert isinstance(conflict_witness("p[i, i] < 0", None), dict), "undeclared, the guard input can be negative"
    nonnegative = {"p": (symbolic.Premise(symbolic.FactKind.BOUND, sp.Integer(0)),)}
    assert conflict_witness("p[i, i] < 0", nonnegative) is None


@pytest.mark.parametrize("name", ["M", "i_1", "i_2", "i_w", "i_r"])
def test_a_symbol_named_like_an_iteration_copy_is_its_own_value(name: str):
    """``A[i]`` meets ``A[s + 1]`` once ``i`` gets there, whatever ``s`` is called. An outer ``i_1`` was the solver's own
    name for the first ``i``, which made the two accesses disjoint."""
    fixed = symbolic.pystr_to_symbolic(name) + 1
    assert smt_dependence.prove_disjoint_access_boxes([(I, I)], [(fixed, fixed)], "i", 0, N, 1) is False
    assert smt_dependence.prove_read_ahead(fixed, I, "i", 0, N) is not True
    assert smt_dependence.prove_no_write_after_read(fixed, I, "i", 0, N) is not True
    stores = ([(I, I)], None), ([(fixed, fixed)], None)
    assert array_facts.prove_disjoint_under_facts(*stores, "i", 0, N, 1, []) is False


if __name__ == "__main__":
    test_injective_writes_are_proven()
    test_colliding_write_is_refused()
    test_read_behind_the_write_is_a_raw()
    test_read_ahead_of_the_write_is_a_war()
    test_disjoint_accesses_carry_nothing()
    test_a_guard_can_break_the_raw_chain()
    test_an_opaque_function_proves_no_independence()
    test_chunked_ranges_are_proven_disjoint()
    test_the_same_chunk_shape_at_unit_step_is_refused()
    test_overlapping_chunks_are_refused()
    test_a_range_wider_than_the_step_is_refused()
    test_an_empty_interval_never_collides()
    test_mirrored_triangular_boxes_meet_only_inside_one_iteration()
    test_full_row_against_full_column_is_refused()
    test_one_dimension_disjoint_settles_the_whole_box()
    test_a_shifted_row_pair_is_refused()
    test_neighbouring_row_bands_are_refused()
    test_a_backward_loop_is_reasoned_about_in_its_own_direction()
    test_a_backward_loop_orders_its_iterations_downward()
    test_an_unknown_step_direction_is_inconclusive()
    test_boxes_of_different_rank_are_inconclusive()
    test_an_indirect_read_reaches_the_solver()
    test_one_name_read_at_two_ranks_is_refused()
    test_a_starved_solver_budget_abstains_on_every_call()
    test_a_verdict_does_not_depend_on_the_queries_asked_before()
    test_the_encoding_of_a_sum_does_not_depend_on_the_queries_asked_before()
    with pytest.MonkeyPatch.context() as monkeypatch:
        test_the_solver_budget_is_resource_units_not_wall_clock(monkeypatch)
    for name in sorted(EXACT):
        for a, b in SIGNS:
            test_integer_functions_reach_the_solver_exactly(name, a, b)
    test_a_symbolic_power_is_at_least_one_and_a_negative_one_untranslatable()
    test_an_unknown_function_is_the_same_value_for_the_same_arguments()
    test_a_loop_over_blocks_has_a_witness_and_one_over_an_unknown_divisor_has_none()
    test_a_declared_unbounded_nondecreasing_input_admits_no_decreasing_witness()
    test_a_declared_strict_bound_excludes_its_lower_end_from_the_witness_search()
    test_a_declared_order_with_a_width_admits_no_closer_witness()
    test_a_declared_order_with_a_width_per_segment_admits_no_closer_witness()
    test_a_declared_fact_of_an_unencoded_kind_refuses_the_witness_search()
    test_a_declared_fact_on_a_two_dimensional_guard_input_refuses_the_witness_search()
