# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Premise kinds: Python ``holds`` agrees with the Lean definitions (``golden.json``), the registry resolves and
rejects names, and ``assume`` records the facts canonicalization reads."""

import json
import pathlib
from unittest import mock

import numpy as np
import pytest

import dace
from dace import premises, symbolic
from dace.premises import spec as premise_spec

GOLDEN = json.loads((pathlib.Path(__file__).with_name("golden.json")).read_text())


@pytest.mark.parametrize("case", GOLDEN, ids=lambda case: f"{case['kind']}:{case['lean'][8:60]}")
def test_python_check_agrees_with_lean(case):
    names = list(case["inputs"])
    premise = premises.use(case["kind"], *names, **case["args"])
    inputs = {name: np.asarray(value, dtype=np.int64) for name, value in case["inputs"].items()}
    assert premise.holds(inputs) is case["holds"] or bool(premise.holds(inputs)) == case["holds"]


def test_every_builtin_is_registered_with_a_lean_definition():
    lean = pathlib.Path(premises.lookup("small").lean.source).read_text()
    for name in premises.Builtin:
        spec = premises.lookup(name.value)
        assert f"def {spec.lean.definition.split('.')[-1]} " in lean


def test_an_unknown_kind_names_the_known_ones():
    with pytest.raises(KeyError, match="known: .*injective"):
        premises.lookup("sorted_columns")


def test_a_user_kind_registers_and_checks():
    spec = premises.PremiseSpec(
        "even",
        premises.Subject.ARRAY,
        premises.LeanRef("User.Even", pathlib.Path("u.lean")),
        "every entry of `{0}` is even",
        lambda premise, inputs: bool((np.asarray(inputs[premise.subjects[0]]) % 2 == 0).all()),
    )
    premises.register(spec)
    assert premises.use("even", "a").holds({"a": np.array([2, 4])})
    with pytest.raises(premises.PremiseViolation, match="premise even of a"):
        premises.check([premises.use("even", "a")], {"a": np.array([1])})
    with pytest.raises(ValueError, match="already registered"):
        premises.register(dataclasses_replace(spec))


def dataclasses_replace(spec: premises.PremiseSpec) -> premises.PremiseSpec:
    import dataclasses

    return dataclasses.replace(spec, prompt="other")


@pytest.mark.parametrize(
    "text, values, holds",
    [
        ("N % 64 == 0", {"N": 128}, True),
        ("N % 64 == 0", {"N": 100}, False),
        ("N % K == 0", {"K": 0, "N": 0}, True),
        ("M / 2 <= N", {"M": 5, "N": 2}, False),
        ("K < N", {"K": 3, "N": 4}, True),
        ("N >= 1", {"N": 0}, False),
        ("K << N", {"K": 3, "N": 64}, True),
        ("K << N", {"K": 3, "N": 63}, False),
    ],
)
def test_relations_parse_and_check(text, values, holds):
    premise = premises.use("relation", *values, expr=text)
    assert premise.holds(values) is holds


def test_arguments_and_subjects_are_validated():
    with pytest.raises(ValueError, match="missing"):
        premises.use("bounded", "a", low=0)
    with pytest.raises(ValueError, match="takes 2 arrays"):
        premises.use("segment_injective", "p")


def test_shaping_makes_or_breaks_a_premise():
    rng = np.random.default_rng(0)
    for name in ("injective", "permutation", "nonnegative", "nondecreasing"):
        premise = premises.use(name, "a")
        for violate in (False, True):
            inputs = {"a": rng.integers(-5, 5, size=8)}
            premise.spec.shape(premise, inputs, rng, violate)
            assert premise.holds(inputs) is not violate, (name, violate)


def test_assume_records_the_facts_canonicalization_reads():
    sdfg = dace.SDFG("premises")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_array("idx", ["N"], dace.int64)
    sdfg.add_array("ptr", ["N"], dace.int64)
    sdfg.add_array("col", ["N"], dace.int64)
    for premise in (
        premises.use("small", "k"),
        premises.use("injective", "idx"),
        premises.use("nondecreasing", "ptr"),
        premises.use("segment_injective", "col", "ptr"),
        premises.use("relation", "N", expr="N % 4 == 0"),
    ):
        premise.spec.assume(premise, sdfg)
    facts = sdfg.facts()
    assert "k" in facts.small
    assert (
        symbolic.ask(symbolic.Relation(symbolic.RelationKind.LT, symbolic.symbol("k"), 64), facts)
        is symbolic.Truth.TRUE
    )


def test_bounded_checks_bounds_that_name_an_input():
    premise = premises.use("bounded", "a", low=0, high="N-1")
    assert premise.holds({"a": np.array([0, 3]), "N": 4})
    assert not premise.holds({"a": np.array([0, 3]), "N": 3})


def test_every_builtin_states_its_sentence():
    required = {"low": 0, "high": "N - 1", "expr": "K < N"}
    for name in premises.Builtin:
        spec = premises.lookup(name.value)
        count = len(spec.roles) if spec.subject is premises.Subject.ARRAYS else 1
        args = {key: required[key] for key, default in spec.params.items() if default is None}
        premise = premises.use(name.value, *("abc"[:count]), **args)
        assert "{" not in premise.prompt(), name
        with pytest.raises(premises.PremiseViolation, match=f"premise {name.value} of"):
            with mock.patch.object(premises.PremiseUse, "holds", autospec=True, return_value=False):
                premises.check([premise], {})


@pytest.mark.parametrize("entry", [{"injective": {}, "nonnegative": {}}, {}])
def test_an_entry_names_exactly_one_kind(entry):
    with pytest.raises(ValueError, match="exactly one kind"):
        premises.parse({"a": [entry]})


@pytest.mark.parametrize("kind, args", [("small", {}), ("relation", {"expr": "n < 4"})])
def test_a_symbol_premise_on_a_scalar_argument_asks_for_a_symbol(kind, args):
    sdfg = dace.SDFG("scalar_premise")
    sdfg.add_scalar("n", dace.int32)
    with pytest.raises(ValueError, match="dace.symbol"):
        premises.assume([premises.use(kind, "n", **args)], sdfg)


def test_a_failing_plugin_is_reported_every_time():
    point = mock.Mock()
    point.load.side_effect = ImportError("broken plugin")
    with mock.patch.object(premise_spec, "PLUGINS_LOADED", False):
        with mock.patch.object(premise_spec, "entry_points", autospec=True, return_value=[point]):
            for attempt in range(2):
                with pytest.raises(ImportError, match="broken plugin"):
                    premises.registered()


N = dace.symbol("N")
K = dace.symbol("K")


@dace.program(premises={"K": ["small"], "idx": ["injective"], "relations": ["K < N"]})
def scatter_by_distinct_index(a: dace.float64[N], idx: dace.int64[K], b: dace.float64[K]):
    for i in dace.map[0:K]:
        a[idx[i]] += b[i]


def test_a_program_assumes_its_premises():
    sdfg = scatter_by_distinct_index.to_sdfg()
    facts = sdfg.facts()
    assert "K" in facts.small
    assert symbolic.ask(symbolic.Relation(symbolic.RelationKind.LT, K, N), facts) is symbolic.Truth.TRUE
    assert [p.spec.name for p in scatter_by_distinct_index.premises] == ["small", "injective", "relation"]


if __name__ == "__main__":
    for case in GOLDEN:
        test_python_check_agrees_with_lean(case)
    test_every_builtin_is_registered_with_a_lean_definition()
    test_an_unknown_kind_names_the_known_ones()
    test_a_user_kind_registers_and_checks()
    test_relations_parse_and_check("N % 64 == 0", {"N": 128}, True)
    test_relations_parse_and_check("N % 64 == 0", {"N": 100}, False)
    test_relations_parse_and_check("N % K == 0", {"K": 0, "N": 0}, True)
    test_relations_parse_and_check("M / 2 <= N", {"M": 5, "N": 2}, False)
    test_relations_parse_and_check("K < N", {"K": 3, "N": 4}, True)
    test_relations_parse_and_check("N >= 1", {"N": 0}, False)
    test_relations_parse_and_check("K << N", {"K": 3, "N": 64}, True)
    test_relations_parse_and_check("K << N", {"K": 3, "N": 63}, False)
    test_arguments_and_subjects_are_validated()
    test_bounded_checks_bounds_that_name_an_input()
    test_every_builtin_states_its_sentence()
    test_an_entry_names_exactly_one_kind({"injective": {}, "nonnegative": {}})
    test_an_entry_names_exactly_one_kind({})
    test_a_symbol_premise_on_a_scalar_argument_asks_for_a_symbol("small", {})
    test_a_symbol_premise_on_a_scalar_argument_asks_for_a_symbol("relation", {"expr": "n < 4"})
    test_a_failing_plugin_is_reported_every_time()
    test_shaping_makes_or_breaks_a_premise()
    test_assume_records_the_facts_canonicalization_reads()
    test_a_program_assumes_its_premises()
