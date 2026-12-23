# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Premise kinds: each one's check agrees with its Lean definition (``golden.json``), malformed premises are refused
where they are written, and ``add_premise`` records the facts the proofs read, in the repository of the subject."""

import json
import pathlib
import warnings

import numpy as np
import pytest

import dace
from dace import PremiseKind as P
from dace import premises, symbolic
from dace.premises.kinds import LEAN, SPECS
from dace.symbolic import DistinctGroup, FactKind, Premise, Relation, RelationKind

GOLDEN = json.loads((pathlib.Path(__file__).with_name("golden.json")).read_text())

#: Every kind, with arguments that name the containers of :func:`stated_sdfg`.
EVERY_KIND = {
    P.SMALL: P.SMALL(below=16),
    P.POSITIVE: P.POSITIVE(),
    P.NONNEGATIVE: P.NONNEGATIVE(),
    P.BOUNDED: P.BOUNDED(low=0, high="N - 1"),
    P.LESS_THAN: P.LESS_THAN("N"),
    P.MUCH_LESS_THAN: P.MUCH_LESS_THAN("N"),
    P.EQUAL_TO: P.EQUAL_TO("M"),
    P.NOT_EQUAL_TO: P.NOT_EQUAL_TO(0),
    P.DIVISIBLE_BY: P.DIVISIBLE_BY(64),
    P.NONDECREASING: P.NONDECREASING(),
    P.NONDECREASING_LAST_AXIS: P.NONDECREASING_LAST_AXIS(),
    P.INJECTIVE: P.INJECTIVE(low=0, high="N - 1", sentinel=-1),
    P.INJECTIVE_FIRST_AXIS: P.INJECTIVE_FIRST_AXIS(),
    P.INJECTIVE_LAST_AXIS: P.INJECTIVE_LAST_AXIS(),
    P.PERMUTATION: P.PERMUTATION(),
    P.SEGMENT_INJECTIVE: P.SEGMENT_INJECTIVE(segments="ptr"),
    P.COLOR_INJECTIVE: P.COLOR_INJECTIVE(color="other"),
    P.UNIQUE_PAIRS: P.UNIQUE_PAIRS(second="other"),
    P.DISJOINT_SEGMENTS: P.DISJOINT_SEGMENTS(width="M"),
    P.LEVEL_SCHEDULE: P.LEVEL_SCHEDULE(levels="ptr", indptr="ptr", indices="other"),
    P.SYMMETRIC_ADJACENCY: P.SYMMETRIC_ADJACENCY(block="table"),
    P.SYMMETRIC_LAST_TWO_AXES: P.SYMMETRIC_LAST_TWO_AXES(),
    P.HERMITIAN: P.HERMITIAN(plus="idx", minus="other", grid=("N", 4)),
    P.ZERO_TAIL: P.ZERO_TAIL(),
}

N, M = symbolic.symbol("N"), symbolic.symbol("M")


def stated_sdfg() -> dace.SDFG:
    sdfg = dace.SDFG("stated")
    for name in ("N", "M", "K"):
        sdfg.add_symbol(name, dace.int64)
    for name, shape in {"idx": ["N"], "other": ["N"], "ptr": ["M + 1"], "table": ["N", "N"]}.items():
        sdfg.add_array(name, shape, dace.int64)
    sdfg.add_scalar("n", dace.int64)
    return sdfg


@pytest.mark.parametrize("case", GOLDEN, ids=lambda case: f"{case['kind']}:{case['lean'][8:60]}")
def test_the_check_agrees_with_the_lean_definition(case):
    inputs = {name: np.asarray(value) for name, value in case["inputs"].items()}
    # Lean takes the imaginary parts of the values a HERMITIAN premise is about
    if case["kind"] == "hermitian":
        inputs["a"] = 1.0 + 1j * inputs["a"]
    assert P(case["kind"])(**case["args"]).holds(case["subject"], inputs) == case["holds"]


def test_every_kind_has_a_definition_a_sentence_and_facts():
    lean = LEAN.read_text()
    assert list(SPECS) == list(P) == list(EVERY_KIND)
    for kind, premise in EVERY_KIND.items():
        assert f"def {kind.spec.lean} " in lean, kind
        assert "{" not in premise.prompt("idx") and "idx" in premise.prompt("idx"), kind
        assert kind.spec.symbol is not None or kind.spec.container is not None, kind


# Reproducer: the check raised AxisError where ``NONDECREASING`` answers False for a wrong rank.
def test_a_one_dimensional_input_is_not_symmetric_in_its_last_two_axes():
    assert not P.SYMMETRIC_LAST_TWO_AXES().holds("a", {"a": np.array([1, 1])})


def test_a_negative_color_is_a_color_like_any_other():
    colored = P.COLOR_INJECTIVE(color="color")
    assert colored.holds("a", {"a": np.array([3, 3, 4]), "color": np.array([-1, 0, -1])})
    assert not colored.holds("a", {"a": np.array([3, 3, 4]), "color": np.array([-1, -1, 0])})


def test_a_check_names_the_broken_premise():
    stated = {"a": [P.INJECTIVE, P.BOUNDED(high="N-1")], "K": [P.LESS_THAN("N")]}
    premises.check(stated, {"a": np.array([0, 3]), "N": 4, "K": 3})
    with pytest.raises(premises.PremiseViolation, match="BOUNDED of a .*at most N-1"):
        premises.check(stated, {"a": np.array([0, 3]), "N": 3, "K": 2})
    with pytest.raises(premises.PremiseViolation, match="BOUNDED of x"):
        premises.check({"x": [P.BOUNDED(low=0.5)]}, {"x": np.array([0.25])})
    with pytest.raises(premises.PremiseViolation, match="LESS_THAN of K"):
        premises.check(stated, {"a": np.array([0, 3]), "N": 4, "K": 4})


@pytest.mark.parametrize(
    "stated, message",
    [
        ({"idx": ["injective"]}, "'injective' of 'idx' is a str: state a member of dace.PremiseKind"),
        ({"idx": [{"bounded": {"low": 0}}]}, "is a dict"),
        ({"idx": P.INJECTIVE}, "must be a list"),
        ({"relations": "K < N"}, "must be a list"),
        ({"col": [P.SEGMENT_INJECTIVE]}, "SEGMENT_INJECTIVE: missing a required argument: 'segments'"),
    ],
)
def test_a_malformed_premise_is_refused_where_it_is_written(stated, message):
    with pytest.raises(TypeError, match=message):

        @dace.program(premises=stated)
        def unused(idx: dace.int64[4]):
            idx[:] = 0


def test_arguments_are_validated():
    with pytest.raises(TypeError, match="unexpected keyword argument 'hi'"):
        P.BOUNDED(low=0, hi=3)
    with pytest.raises(ValueError, match="needs low, high or both"):
        P.BOUNDED()
    with pytest.raises(ValueError, match="needs both low and high"):
        P.INJECTIVE(low=0)
    with pytest.raises(ValueError, match="extents as a tuple"):
        P.HERMITIAN(plus="p", minus="m", grid="N")


def test_a_premise_of_a_symbol_is_a_fact_of_the_symbol_repository():
    sdfg = stated_sdfg()
    for name, premise in (
        ("K", P.SMALL),
        ("K", P.LESS_THAN("N")),
        ("N", P.POSITIVE),
        ("N", P.DIVISIBLE_BY(64)),
        ("M", P.BOUNDED(low=1, high="2 * N")),
        ("M", P.NOT_EQUAL_TO("K")),
    ):
        sdfg.add_premise(name, premise)
    facts = sdfg.facts()
    assert "K" in facts.small and not sdfg.premise_repo.data
    K = symbolic.symbol("K")
    for relation in (
        Relation(RelationKind.LT, K, 64),
        Relation(RelationKind.LT, K, N),
        Relation(RelationKind.LT, 0, N),
        Relation(RelationKind.DIVIDES, 32, N),
        Relation(RelationKind.LE, 1, M),
        Relation(RelationKind.LE, M, 2 * N),
        Relation(RelationKind.NE, M, K),
    ):
        assert symbolic.ask(relation, facts) is symbolic.Truth.TRUE, relation
    with pytest.raises(symbolic.InconsistentAssumptionsError):
        sdfg.add_premise("N", P.EQUAL_TO(0))


@pytest.mark.parametrize(
    "name, premise, facts",
    [
        ("n", P.BOUNDED(low=2), [Premise(FactKind.BOUND, 2)]),
        ("ptr", P.NONDECREASING, [Premise(FactKind.ORDER, 0, M)]),
        ("ptr", P.DISJOINT_SEGMENTS("x + 1", element="x"), [symbolic.disjoint_segments(0, M, "x + 1", "x")]),
        ("idx", P.INJECTIVE(low=0, high="N - 1", sentinel=-1), [Premise(FactKind.DISTINCT, 0, N - 1, -1)]),
        ("idx", P.INJECTIVE_LAST_AXIS, [Premise(FactKind.DISTINCT)]),
        ("table", P.INJECTIVE_FIRST_AXIS, [Premise(FactKind.DISTINCT, group=DistinctGroup.COLUMN)]),
        ("idx", P.COLOR_INJECTIVE("other"), [Premise(FactKind.DISTINCT, group=DistinctGroup.COLOR, segments="other")]),
        ("table", P.ZERO_TAIL, [Premise(FactKind.ZERO_TAIL, 0, N - 1)]),
        ("table", P.NONDECREASING_LAST_AXIS, []),
    ],
    ids=str,
)
def test_a_premise_of_a_container_is_a_declared_fact_of_the_premise_repository(name, premise, facts):
    sdfg = stated_sdfg()
    sdfg.add_premise(name, premise)
    assert [str(fact) for fact in sdfg.premises(name)] == [str(fact) for fact in facts]
    assert not sdfg.symbol_repo.params.relations and not sdfg.symbol_repo.params.predicates


def test_a_premise_the_subject_cannot_have_is_refused():
    sdfg = stated_sdfg()
    with pytest.raises(KeyError, match="no symbol or data container"):
        sdfg.add_premise("missing", P.POSITIVE)
    with pytest.raises(ValueError, match="declare it as a dace.symbol"):
        sdfg.add_premise("n", P.LESS_THAN(4))
    with pytest.raises(ValueError, match="is a symbol"):
        sdfg.add_premise("N", P.INJECTIVE)
    with pytest.raises(TypeError, match="is a Premise"):
        sdfg.add_premise("idx", Premise(FactKind.DISTINCT))


def test_shaping_makes_or_breaks_a_premise():
    rng = np.random.default_rng(0)
    shaped = [kind for kind in P if kind.spec.shape is not None]
    assert P.INJECTIVE in shaped
    for kind in shaped:
        for violate in (False, True):
            inputs = {"a": rng.integers(-5, 5, size=8)}
            kind.spec.shape("a", inputs, rng, violate)
            assert kind().holds("a", inputs) is not violate, (kind, violate)


def test_a_premise_no_analysis_records_says_so():
    """Rows in order are recorded for one-dimensional containers only. The premise of a table is safe to ignore, but
    the author must hear of it."""
    sdfg = dace.SDFG("rows_in_order")
    sdfg.add_array("table", [4, 8], dace.float64)
    sdfg.add_array("row", [8], dace.float64)
    with pytest.warns(UserWarning, match='"table" .* has no effect'):
        sdfg.add_premise("table", P.NONDECREASING_LAST_AXIS)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sdfg.add_premise("row", P.NONDECREASING_LAST_AXIS)


if __name__ == "__main__":
    pytest.main([__file__])
    test_a_premise_no_analysis_records_says_so()
