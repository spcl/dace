# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later

import json
import pathlib
import re

import numpy as np
import pytest
import sympy

import dace
from dace import symbolic
from dace.sdfg.sdfg import NameCollisionError
from dace.sdfg.state import LoopRegion
from dace.sdfg.symbol_repo import assumption_check, program_assumptions, relation_holds, scope_bound_names
from dace.sdfg.type_inference import infer_types
from dace.sdfg.validation import InvalidSDFGError

POSITIVE = frozenset({symbolic.Predicate.POSITIVE})
NONNEGATIVE = frozenset({symbolic.Predicate.NONNEGATIVE})
N = dace.symbol("N")


@dace.program
def loops_program(A: dace.float64[N]):
    for i in range(N):
        A[i] = A[i] + 1
    for k in range(1, N):
        A[k] += A[k - 1]


def symbols_sdfg(name: str) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    sdfg.add_state(is_start_block=True)
    sdfg.add_symbol("N", dace.int64, predicates=POSITIVE)
    sdfg.add_symbol("K", dace.int64)
    return sdfg


def less_than(lhs: str, rhs: str) -> symbolic.Relation:
    return symbolic.Relation(symbolic.RelationKind.LT, symbolic.pystr_to_symbolic(lhs), symbolic.pystr_to_symbolic(rhs))


def test_identical_readd_is_a_no_op():
    sdfg = symbols_sdfg("identical_readd")
    assert sdfg.add_symbol("N", dace.int64, predicates=POSITIVE) == "N"
    assert sdfg.symbol_repo.params.predicates == {"N": POSITIVE}


@pytest.mark.parametrize("name, dtype, predicates", [("N", dace.int64, NONNEGATIVE), ("K", dace.int32, frozenset())])
def test_readd_with_other_type_or_predicates_raises(name, dtype, predicates):
    sdfg = symbols_sdfg("readd")
    with pytest.raises(symbolic.InconsistentPremisesError, match=f"Inconsistent facts about {name}"):
        sdfg.add_symbol(name, dtype, predicates=predicates)


def test_add_symbol_takes_dtype_and_declared_assumptions_of_a_symbol():
    by_symbol = dace.SDFG("add_by_symbol")
    by_symbol.add_symbol(dace.symbol("Px", dtype=dace.int32, positive=True))
    by_name = dace.SDFG("add_by_name")
    by_name.add_symbol("Px", dace.int32, predicates=POSITIVE)
    assert by_symbol.symbols == by_name.symbols == {"Px": dace.int32}
    assert by_symbol.symbol_repo.params.predicates == by_name.symbol_repo.params.predicates == {"Px": POSITIVE}
    assert by_name.add_symbol(dace.symbol("Px", dtype=dace.int32, positive=True)) == "Px"


def test_symbol_and_descriptor_names_collide():
    sdfg = symbols_sdfg("name_collision")
    sdfg.add_array("A", [10], dace.float64)
    with pytest.raises(NameCollisionError, match="used by a data descriptor"):
        sdfg.add_symbol("A", dace.int64)
    with pytest.raises(NameCollisionError, match="used by a symbol"):
        sdfg.add_array("K", [10], dace.float64)


def test_contradicting_add_leaves_sdfg_unchanged():
    sdfg = symbols_sdfg("contradicting_add")
    with pytest.raises(symbolic.InconsistentPremisesError):
        sdfg.add_symbol(
            "M", dace.int64, predicates=frozenset({symbolic.Predicate.POSITIVE, symbolic.Predicate.NEGATIVE})
        )
    assert "M" not in sdfg.symbols
    assert "M" not in sdfg.symbol_repo.params.predicates


def test_symbol_predicates_check_existing_scope_relations():
    sdfg = dace.SDFG("related_predicates")
    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state(is_start_block=True)
    repo = sdfg.symbol_repo
    repo.add_relation(less_than("0", "i"), at=loop)
    negative = frozenset({symbolic.Predicate.NEGATIVE})
    with pytest.raises(symbolic.InconsistentPremisesError):
        repo.add("i", dace.int32, predicates=negative, at=loop)
    assert "i" not in repo.scopes[loop].types

    repo.add("i", dace.int32, at=loop)
    with pytest.raises(symbolic.InconsistentPremisesError):
        repo.set_predicates("i", negative, at=loop)
    assert "i" not in repo.scopes[loop].predicates


def test_set_symbol_predicates():
    sdfg = symbols_sdfg("set_assumptions")
    with pytest.raises(KeyError, match="not declared"):
        sdfg.set_symbol_predicates("M", POSITIVE)
    sdfg.set_symbol_predicates("K", NONNEGATIVE)
    sdfg.set_symbol_predicates("N", frozenset())
    assert sdfg.symbol_repo.params.predicates == {"K": NONNEGATIVE}


def test_add_symbol_relation():
    sdfg = symbols_sdfg("add_relation")
    with pytest.raises(KeyError, match='"M" is not declared'):
        sdfg.add_symbol_relation(less_than("K", "M"))
    sdfg.add_symbol_relation(less_than("K", "N"))
    sdfg.add_symbol_relation(less_than("K", "N"))
    assert sdfg.symbol_repo.params.relations == [less_than("K", "N")]
    with pytest.raises(symbolic.InconsistentPremisesError):
        sdfg.add_symbol_relation(less_than("N", "K"))
    assert sdfg.symbol_repo.params.relations == [less_than("K", "N")]


def test_remove_symbol_drops_predicates_and_refuses_named_ones():
    sdfg = symbols_sdfg("remove_symbol")
    sdfg.add_symbol("M", dace.int64, predicates=POSITIVE)
    sdfg.remove_symbol("M")
    assert "M" not in sdfg.symbol_repo.params.predicates
    sdfg.add_symbol_relation(less_than("K", "N"))
    with pytest.raises(ValueError, match="still name it"):
        sdfg.remove_symbol("K")


def test_rename_moves_predicates_and_rewrites_relations():
    sdfg = symbols_sdfg("rename_symbols")
    sdfg.add_symbol_relation(less_than("K", "N"))
    sdfg.replace_dict({"N": "M"})
    assert sdfg.symbol_repo.params.predicates == {"M": POSITIVE}
    assert [str(relation) for relation in sdfg.symbol_repo.params.relations] == [str(less_than("K", "M"))]


def test_replacing_by_expression_turns_predicates_into_relations():
    sdfg = symbols_sdfg("replace_by_expression")
    sdfg.replace_dict({"N": "K + 1"})
    assert "N" not in sdfg.symbol_repo.params.predicates
    assert sdfg.symbol_repo.params.relations == [
        symbolic.Relation(symbolic.RelationKind.LT, sympy.Integer(0), symbolic.pystr_to_symbolic("K + 1"))
    ]


def test_facts_take_integers_from_dtypes():
    sdfg = symbols_sdfg("facts_integers")
    sdfg.add_symbol("alpha", dace.float64)
    sdfg.add_symbol_relation(less_than("K", "N"))
    facts = sdfg.facts()
    assert facts.integers == frozenset({"N", "K"})
    query = symbolic.Relation(
        symbolic.RelationKind.LE, symbolic.pystr_to_symbolic("K"), symbolic.pystr_to_symbolic("N - 1")
    )
    assert symbolic.ask(query, facts) is symbolic.Truth.TRUE


def test_sdfg_without_facts_serializes_no_fact_keys():
    sdfg = dace.SDFG("no_facts")
    sdfg.add_state(is_start_block=True)
    sdfg.add_symbol("N", dace.int64)
    attributes = sdfg.to_json()["attributes"]
    assert attributes["symbols"] == {"N": "int64"} and attributes["symbol_repo"] == {"params": {}}


def test_validation_rejects_facts_on_undeclared_symbols():
    sdfg = symbols_sdfg("undeclared_facts")
    sdfg.symbol_repo.params.predicates["M"] = POSITIVE
    with pytest.raises(InvalidSDFGError, match="undeclared symbols"):
        sdfg.validate()


def test_loop_variable_cannot_be_a_symbol():
    sdfg = dace.SDFG("loop_variable_symbol")
    loop = LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1")
    sdfg.add_symbol("i", dace.int64)
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True)
    with pytest.raises(InvalidSDFGError, match="bound by a loop or map scope"):
        sdfg.validate()


@pytest.mark.parametrize("name", ["i", "j"])
def test_a_scope_bound_name_cannot_be_added_as_symbol(name):
    sdfg = dace.SDFG("scope_bound_name")
    loop = LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True).add_map("m", {"j": "0:i"})
    with pytest.raises(NameCollisionError, match="loop or map scope binds it"):
        sdfg.add_symbol(name, dace.int64)
    assert name not in sdfg.symbols
    assert sdfg.add_symbol(name, dace.int64, find_new_name=True) != name


@pytest.mark.parametrize(
    "stype, predicates, match",
    [(dace.int64, frozenset(), "int64"), (None, NONNEGATIVE, "NONNEGATIVE")],
)
def test_add_symbol_refuses_a_symbol_whose_declaration_the_arguments_contradict(stype, predicates, match):
    sdfg = dace.SDFG("contradicting_object")
    with pytest.raises(ValueError, match=match):
        sdfg.add_symbol(dace.symbol("Px", dtype=dace.int32, positive=True), stype, predicates=predicates)
    assert "Px" not in sdfg.symbols


def test_scope_takes_over_a_symbol_a_shape_declared():
    sdfg = dace.SDFG("shape_declared_iterators")
    with pytest.warns(UserWarning) as warnings:
        sdfg.add_transient("t", [symbolic.pystr_to_symbolic("i + j")], dace.float64)
    assert {warning.message.args[0].split('"')[1] for warning in warnings} == {"i", "j"}
    assert {"i", "j"} <= set(sdfg.symbols)
    loop = LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True).add_map("m", {"j": "0:i"})
    assert "i" not in sdfg.symbols and "j" not in sdfg.symbols


def test_scope_keeps_an_explicitly_declared_symbol():
    sdfg = dace.SDFG("explicit_iterator_symbol")
    sdfg.add_symbol("i", dace.int64)
    sdfg.add_transient("t", [symbolic.pystr_to_symbolic("i")], dace.float64)
    sdfg.add_node(LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1"), is_start_block=True)
    assert "i" in sdfg.symbols


def test_frontend_loop_iterators_are_not_symbols():
    sdfg = loops_program.to_sdfg(simplify=False)
    sdfg.validate()
    assert set(sdfg.symbols) == {"N"}


@dace.program
def iterator_after_loop_program(A: dace.float64[N]):
    for i in range(10):
        A[i] = A[i] + 1
    A[0] = i


def test_frontend_edge_assigned_names_are_not_symbols():
    sdfg = iterator_after_loop_program.to_sdfg(simplify=False)
    sdfg.validate()
    assert set(sdfg.symbols) == {"N"}
    assert any("i_last" in edge.data.assignments for edge in sdfg.all_interstate_edges())


def test_validation_rejects_symbol_bound_by_a_map():
    sdfg = dace.SDFG("map_parameter_symbol")
    sdfg.add_array("A", [10], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    state.add_mapped_tasklet("m", {"j": "0:10"}, {}, "a = 1.0", {"a": dace.Memlet("A[j]")}, external_edges=True)
    sdfg.symbol_repo.add("j", dace.int64)
    with pytest.raises(InvalidSDFGError, match="bound by a loop or map scope"):
        sdfg.validate()


def test_descriptor_sized_by_a_map_parameter_does_not_register_it():
    sdfg = dace.SDFG("scoped_shape")
    sdfg.add_array("A", [10], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    state.add_mapped_tasklet("m", {"j": "0:10"}, {}, "a = 1.0", {"a": dace.Memlet("A[j]")}, external_edges=True)
    sdfg.add_transient("T", [dace.symbol("j") + 1], dace.float64)
    assert "j" not in sdfg.symbols


def test_unused_mapping_of_an_undeclared_symbol_is_only_warned_about():
    """An unused mapping of an undeclared symbol only warns."""
    inner = dace.SDFG("unused_mapping_inner")
    inner.add_array("A", [10], dace.float64)
    inner.add_symbol("M", dace.int64)
    inner.add_state(is_start_block=True).add_mapped_tasklet(
        "m", {"j": "0:10"}, {}, "a = 1.0", {"a": dace.Memlet("A[j]")}, external_edges=True
    )
    outer = dace.SDFG("unused_mapping_outer")
    outer.add_array("A", [10], dace.float64)
    state = outer.add_state(is_start_block=True)
    node = state.add_nested_sdfg(inner, {}, {"A"}, symbol_mapping={"M": "M"})
    state.add_edge(node, "A", state.add_write("A"), None, dace.Memlet("A[0:10]"))
    with pytest.warns(UserWarning, match="maps to unused symbol"):
        outer.validate()


def test_only_the_frontend_boundary_reads_symbol_declarations():
    """A symbol object's declaration is read where a user's symbol enters; everything else asks the SDFG."""
    root = pathlib.Path(dace.__file__).parent
    boundary = {
        "symbolic.py",
        "dtypes.py",
        "sdfg/sdfg.py",
        "sdfg/type_inference.py",
        "data/core.py",
        "data/creation.py",
    }
    readers = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*.py")
        if re.search(r"\.declaration\b", path.read_text(encoding="utf-8"))
    }
    assert {r for r in readers if not r.startswith("frontend/python/")} <= boundary


# Reproducer: Fix ten symbol-registry review findings (648819b75d)
def test_symbol_removed_through_the_repository_is_no_longer_shape_declared():
    sdfg = dace.SDFG("repo_removed_shape_symbol")
    with pytest.warns(UserWarning, match='Symbol "i" of data descriptor "t" is not declared'):
        sdfg.add_transient("t", [symbolic.pystr_to_symbolic("i")], dace.float64)
    sdfg.remove_symbol("i")
    sdfg.add_node(LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1"), is_start_block=True)
    assert "i" not in sdfg.symbols


def test_an_undeclared_shape_symbol_gets_the_default_type_and_a_warning():
    """Only a declaration gives a dtype: the object in a shape may be any symbol of its name."""
    sdfg = dace.SDFG("shape_symbol_dtype")
    with pytest.warns(UserWarning, match='"L" of data descriptor "A" is not declared.*add_symbol'):
        sdfg.add_array("A", [dace.symbol("L", dace.int64)], dace.float64)
    assert sdfg.symbols["L"] == symbolic.DEFAULT_SYMBOL_TYPE


def test_an_earlier_expression_does_not_type_a_shape_symbol():
    """A shape symbol's type comes from its declaration, not from an earlier expression."""
    first = dace.symbol("Nhist", dace.int32)
    assert 2 * first == 2 * first
    declared = dace.SDFG("declared_extent")
    declared.add_symbol("Nhist", dace.int64)
    declared.add_array("A", [2 * dace.symbol("Nhist", dace.int64)], dace.float64)
    assert declared.symbols["Nhist"] == dace.int64
    undeclared = dace.SDFG("undeclared_extent")
    with pytest.warns(UserWarning, match="add_symbol"):
        undeclared.add_array("A", [2 * dace.symbol("Nhist", dace.int64)], dace.float64)
    assert undeclared.symbols["Nhist"] == symbolic.DEFAULT_SYMBOL_TYPE


# Reproducer: Fix ten symbol-registry review findings (648819b75d)
def test_replacing_by_expression_keeps_declared_types_and_declares_no_scope_names():
    sdfg = dace.SDFG("replace_keeps_types")
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("A", ["N"], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    state.add_map("m", {"j": "0:N"})
    sdfg.replace_dict({"N": "M + j"})
    assert sdfg.symbols == {"M": dace.int64}


# Reproducer: Fix the second round of symbol-registry review findings (88205a5616)
def test_type_inference_takes_the_declared_type_of_a_symbol():
    assert infer_types(dace.symbol("L", dace.int64), {"L": dace.int32}) == {"L": dace.int32}
    assert infer_types(dace.symbol("L", dace.int64), {}) == {}
    assert dace.dtypes.result_type_of(dace.symbol("L", dace.int64), dace.int64) == dace.int64


def test_swapping_two_names_keeps_both():
    sdfg = dace.SDFG("registry_swap")
    sdfg.add_symbol("a", dace.int64, predicates=POSITIVE)
    sdfg.add_symbol("b", dace.int32)
    sdfg.add_array("x", [2], dace.float64)
    sdfg.add_array("y", [3], dace.float32)
    sdfg.replace_dict({"a": "b", "b": "a", "x": "y", "y": "x"})
    assert dict(sdfg.symbols) == {"a": dace.int32, "b": dace.int64}
    assert sdfg.symbol_repo.params.predicates == {"b": POSITIVE}
    assert (sdfg.arrays["x"].dtype, sdfg.arrays["y"].dtype) == (dace.float32, dace.float64)


def test_renaming_into_a_declared_name_keeps_its_declaration():
    """Renaming into a declared name keeps that name's declaration and drops the renamed name's facts."""
    sdfg = dace.SDFG("registry_merge")
    sdfg.add_symbol("a", dace.int64, predicates=POSITIVE)
    sdfg.add_symbol("b", dace.int32)
    sdfg.replace_dict({"a": "b"})
    assert dict(sdfg.symbols) == {"b": dace.int32}
    assert sdfg.symbol_repo.params.predicates == {}


def test_bound_names_stay_fresh():
    sdfg = dace.SDFG("registry_bound_names")
    sdfg.add_array("A", [4], dace.float64)
    state = sdfg.add_state()
    assert sdfg.add_transient("x", [1], dace.float64, find_new_name=True)[0] == "x"
    tasklet, entry, exit_node = state.add_mapped_tasklet(
        "m", {"y": "0:4"}, {}, "a = 1.0", {"a": dace.Memlet("A[y]")}, external_edges=True
    )
    assert "y" in scope_bound_names(sdfg)
    assert sdfg.add_transient("y", [1], dace.float64, find_new_name=True)[0] != "y"
    entry.map.params = ["z"]
    # Names are cached: an in-place edit is seen after the graph drops the cache
    state.forget_bound_names()
    assert sdfg.find_new_symbol("z") != "z"


def test_attached_state_releases_scope_symbols():
    sdfg = dace.SDFG("registry_detached_state")
    with pytest.warns(UserWarning, match='Symbol "i" of data descriptor "T" is not declared'):
        sdfg.add_transient("T", [dace.symbol("i")], dace.float64)
    state = dace.SDFGState("s")
    state.add_map("m", {"i": "0:10"})

    sdfg.add_node(state, is_start_block=True)

    assert "i" not in sdfg.symbols


def test_replacement_reserves_result_scope_names():
    sdfg = dace.SDFG("registry_replacement_names")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", ["N"], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet("m", {"i": "0:N"}, {}, "a = 1.0", {"a": dace.Memlet("A[i]")}, external_edges=True)

    sdfg.replace_dict({"N": "j + 1", "i": "j"})

    assert "j" not in sdfg.symbols
    sdfg.validate()


def test_simplify_keeps_a_symbol_a_relation_names():
    """Simplification keeps a symbol that a declared relation names."""
    sdfg = dace.SDFG("related")
    sdfg.add_symbol("a", dace.int64)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol_relation(symbolic.Relation(symbolic.RelationKind.LT, symbolic.symbol("a"), symbolic.symbol("N")))
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    tasklet = state.add_tasklet("fill", {}, {"o"}, "o = 1")
    state.add_edge(tasklet, "o", state.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg.simplify()
    assert "a" in sdfg.symbols


def test_an_sdfg_saved_without_a_repository_loads_its_symbols():
    sdfg = dace.SDFG("saved_before")
    sdfg.add_symbol("N", dace.int64)
    saved = sdfg.to_json()
    del saved["attributes"]["symbol_repo"]
    saved["attributes"]["symbols"] = {"N": "int64"}
    assert dict(dace.SDFG.from_json(saved).symbols) == {"N": dace.int64}


@pytest.mark.parametrize(
    "kind, lhs, rhs, values, holds",
    [
        (symbolic.RelationKind.DIVIDES, "K", "N", {"K": 0, "N": 0}, True),
        (symbolic.RelationKind.LE, "M / 2", "N", {"M": 5, "N": 2}, False),
    ],
)
def test_a_relation_is_compared_exactly_in_python(kind, lhs, rhs, values, holds):
    relation = symbolic.Relation(kind, *(symbolic.pystr_to_symbolic(side) for side in (lhs, rhs)))
    assert relation_holds(relation, values) is holds


def test_an_explicit_declaration_after_a_shape_is_kept():
    """Reproducer: a map over ``N`` removed the ``N`` declared after a shape had named it."""
    sdfg = dace.SDFG("declared_after_shape")
    with pytest.warns(UserWarning, match="is not declared"):
        sdfg.add_array("A", [dace.symbol("N")], dace.float64)
    sdfg.add_symbol(dace.symbol("N", dace.int64, positive=True))
    assert sdfg.symbols["N"] == dace.int64 and sdfg.symbol_repo.params.predicates["N"] == POSITIVE
    sdfg.release_scope_bound_symbols(["N"])
    assert "N" in sdfg.symbols


def test_a_saved_sdfg_lists_its_symbols_and_loads_either_form():
    sdfg = symbols_sdfg("viewer_symbols")
    saved = sdfg.to_json()
    assert saved["attributes"]["symbols"] == {"N": "int64", "K": "int64"}
    assert dace.SDFG.from_json(saved).symbols == sdfg.symbols
    saved["attributes"]["symbol_repo"]["params"]["types"] = saved["attributes"].pop("symbols")
    assert dace.SDFG.from_json(saved).symbols == sdfg.symbols


def test_arglist_passes_a_scalar_argument_a_shape_names():
    sdfg = dace.SDFG("scalar_extent")
    sdfg.add_scalar("n", dace.int32)
    sdfg.arg_names = ["n"]
    sdfg.add_array("A", [4, symbolic.symbol("n")], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    tasklet = state.add_tasklet("use", {"a"}, {}, "pass")
    state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[0, 0]"))
    assert isinstance(state.arglist()["n"], dace.data.Scalar)


def strided_copy(tmp_size) -> dace.SDFG:
    n, s = symbolic.symbol("N", dace.int64), symbolic.symbol("s", dace.int64)
    sdfg = dace.SDFG("strided_copy")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("s", dace.int64)
    sdfg.add_symbol("R", dace.float64)
    sdfg.add_array("A", [n], dace.float64)
    sdfg.add_transient("tmp", [tmp_size(n, s)], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    memlet = dace.Memlet(data="A", subset="0:N:s", other_subset="0:ceiling(N/s)")
    state.add_edge(state.add_read("A"), None, state.add_write("tmp"), None, memlet)
    return sdfg


def test_a_rounding_folds_once_substitution_leaves_an_integer():
    """``ceiling_div`` and a parsed ``ceiling(N/s)`` fold to ``N`` at ``s = 1`` for an integer ``N``."""
    n = symbolic.symbol("N", dace.int64)
    for tmp_size in (symbolic.ceiling_div, lambda n, s: symbolic.pystr_to_symbolic("ceiling(N/s)")):
        sdfg = strided_copy(tmp_size)
        sdfg.replace("s", "1")
        assert sdfg.arrays["tmp"].shape == (n,)
        sdfg.validate()

        by_expression = strided_copy(tmp_size)
        by_expression.replace_dict({"s": "1", "N": "2*K"})
        assert not by_expression.arrays["tmp"].shape[0].has(sympy.ceiling)


def test_a_rounding_of_a_float_or_a_fraction_stays():
    x, n = symbolic.pystr_to_symbolic("ceiling(R/s)"), symbolic.pystr_to_symbolic("ceiling(N/s)")
    sdfg = strided_copy(lambda *args: x)
    sdfg.replace("s", "1")
    assert sdfg.arrays["tmp"].shape[0].has(sympy.ceiling)
    sdfg = strided_copy(lambda *args: n)
    sdfg.replace("s", "2")
    assert sdfg.arrays["tmp"].shape[0].has(sympy.ceiling)


def test_readd_with_other_predicates_raises():
    sdfg = symbols_sdfg("readd_other_predicates")
    with pytest.raises(symbolic.InconsistentPremisesError, match="Inconsistent facts about N"):
        sdfg.add_symbol("N", dace.int64, predicates=NONNEGATIVE)


def test_readd_with_other_type_raises():
    sdfg = symbols_sdfg("readd_other_type")
    with pytest.raises(symbolic.InconsistentPremisesError, match="re-added as int"):
        sdfg.add_symbol("K", dace.int32)


def test_json_round_trip_keeps_facts():
    sdfg = symbols_sdfg("json_round_trip")
    sdfg.add_symbol_relation(less_than("K", "N"))
    loaded = dace.SDFG.from_json(json.loads(json.dumps(sdfg.to_json())))
    assert loaded.symbol_repo.params.predicates == {"N": POSITIVE}
    # Compared by name: a symbol's dtype is still part of its identity until symbols become names only
    assert [str(relation) for relation in loaded.symbol_repo.params.relations] == [str(less_than("K", "N"))]


def test_new_names_avoid_names_bound_after_the_last_lookup():
    """The bound names are cached for naming, and a map added after a lookup is seen by the next one."""
    sdfg = dace.SDFG("registry_bound_names")
    sdfg.add_array("A", [4], dace.float64)
    state = sdfg.add_state()
    assert sdfg.add_transient("x", [1], dace.float64, find_new_name=True)[0] == "x"
    assert sdfg.bound_names() is sdfg.bound_names()
    state.add_mapped_tasklet("m", {"y": "0:4"}, {}, "a = 1.0", {"a": dace.Memlet("A[y]")}, external_edges=True)
    assert "y" in sdfg.bound_names()[0]
    assert sdfg.add_transient("y", [1], dace.float64, find_new_name=True)[0] != "y"


@pytest.mark.parametrize(
    "kind, lhs, rhs, accepted, refused",
    [
        (symbolic.RelationKind.LT, "M", "N", {"M": -1, "N": 5}, {"M": 5, "N": 5}),
        (symbolic.RelationKind.LE, "M", "N - 1", {"M": 0, "N": 1}, {"M": 0, "N": 0}),
        (symbolic.RelationKind.LE, "M / 2", "N", {"M": 4, "N": 2}, {"M": 5, "N": 2}),
    ],
)
def test_entry_checks_compare_signed_and_unsigned_symbols_by_value(kind, lhs, rhs, accepted, refused):
    """Reproducer: C++ converted ``-1`` to unsigned in ``M < N``, and ``N - 1`` wrapped for an unsigned ``N = 0``."""
    sdfg = dace.SDFG("mixed_sign_fact")
    sdfg.add_symbol("M", dace.int32)
    sdfg.add_symbol("N", dace.uint32)
    sdfg.add_symbol_relation(symbolic.Relation(kind, *(symbolic.pystr_to_symbolic(side) for side in (lhs, rhs))))
    sdfg.add_array("A", [1], dace.int64)
    state = sdfg.add_state(is_start_block=True)
    tasklet = state.add_tasklet("write", {}, {"out"}, "out = N + M")
    state.add_edge(tasklet, "out", state.add_write("A"), None, dace.Memlet("A[0]"))
    A = np.zeros(1, dtype=np.int64)
    compiled = sdfg.compile()
    compiled(A=A, **accepted)
    assert A[0] == accepted["M"] + accepted["N"]
    with pytest.raises(ValueError, match="does not hold"):
        compiled(A=A, **refused)


def test_comparisons_of_symbols_and_constants_are_facts_checked_on_entry():
    A, B, X = (symbolic.symbol(name, dace.int64) for name in ("A", "B", "X"))
    sdfg = dace.SDFG("comparison_facts")
    for symbol in (A, B, X):
        sdfg.add_symbol(symbol)
    sdfg.add_array("out", [1], dace.int64)
    state = sdfg.add_state(is_start_block=True)
    tasklet = state.add_tasklet("write", {}, {"o"}, "o = A + B + X")
    state.add_edge(tasklet, "o", state.add_write("out"), None, dace.Memlet("out[0]"))
    for fact in (A > B, A > 2, A < X):
        sdfg.add_symbol_relation(fact)
    sdfg = dace.SDFG.from_json(sdfg.to_json())
    assert symbolic.holds(symbolic.as_relation(X > B + 1), sdfg.facts())

    compiled = sdfg.compile()
    out = np.zeros(1, dtype=np.int64)
    compiled(out=out, A=4, B=3, X=5)
    assert out[0] == 12
    for broken, values in (("B < A", (4, 4, 5)), ("2 < A", (2, 1, 5)), ("A < X", (4, 3, 4))):
        with pytest.raises(ValueError, match=broken):
            compiled(out=out, **dict(zip("ABX", values)))


def test_a_name_bound_after_a_lookup_is_used():
    """``is_name_used`` caches the names scopes and edges bind: binding one after a lookup must still count."""
    sdfg = dace.SDFG("bound_after_lookup")
    sdfg.add_array("A", [4], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    assert all(sdfg.is_name_free(name) for name in ("k", "k2", "l", "m"))
    state.add_mapped_tasklet(
        "t", {"k": "0:4"}, {"a": dace.Memlet("A[k]")}, "b = a", {"b": dace.Memlet("A[k]")}, external_edges=True
    )
    assert sdfg.is_name_used("k")
    loop = LoopRegion("loop", "l < 4", "l", "l = 0", "l = l + 1")
    loop.add_state(is_start_block=True)
    sdfg.add_node(loop)
    sdfg.add_edge(state, loop, dace.InterstateEdge(assignments={"m": "1"}))
    assert sdfg.is_name_used("l") and sdfg.is_name_used("m")
    state.replace_dict({"k": "k2"})
    assert sdfg.is_name_used("k2")


def test_constants_are_substituted_before_declared_facts_are_filtered():
    """``K <= N`` with ``N`` specialized to 5 is checked on entry; an unreadable fact is still refused."""
    sdfg = dace.SDFG("declared_constant_check")
    for name in ("N", "K", "Z"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("A", [1], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    tasklet = state.add_tasklet("write", {}, {"out"}, "out = N + K")
    state.add_edge(tasklet, "out", state.add_write("A"), None, dace.Memlet("A[0]"))
    k, n, z = (symbolic.symbol(name) for name in ("K", "N", "Z"))
    sdfg.add_symbol_relation(symbolic.Relation(symbolic.RelationKind.LE, k, n))
    sdfg.add_constant("N", 5)
    substituted = symbolic.Relation(symbolic.RelationKind.LE, k, symbolic.pystr_to_symbolic("5"))
    assert program_assumptions(sdfg) == [substituted]

    compiled = sdfg.compile()
    A = np.zeros(1, dtype=np.float64)
    with pytest.raises(ValueError, match=r"K <= 5.*K=10"):
        compiled(A=A, K=10)
    compiled(A=A, K=3)
    assert A[0] == 8

    # A relation still naming a symbol outside the signature stays out of the checks and is refused loudly.
    unreadable = symbolic.Relation(symbolic.RelationKind.LE, k, z)
    sdfg.add_symbol_relation(unreadable)
    assert program_assumptions(sdfg) == [substituted]
    with pytest.raises(ValueError, match=r"names \['Z'\].*does not take"):
        assumption_check(sdfg.name, "long long K", [substituted, unreadable], {"K": dace.int64})


if __name__ == "__main__":
    test_entry_checks_compare_signed_and_unsigned_symbols_by_value(
        symbolic.RelationKind.LT, "M", "N", {"M": -1, "N": 5}, {"M": 5, "N": 5}
    )
    test_entry_checks_compare_signed_and_unsigned_symbols_by_value(
        symbolic.RelationKind.LE, "M", "N - 1", {"M": 0, "N": 1}, {"M": 0, "N": 0}
    )
    test_entry_checks_compare_signed_and_unsigned_symbols_by_value(
        symbolic.RelationKind.LE, "M / 2", "N", {"M": 4, "N": 2}, {"M": 5, "N": 2}
    )
    test_a_relation_is_compared_exactly_in_python(symbolic.RelationKind.DIVIDES, "K", "N", {"K": 0, "N": 0}, True)
    test_a_relation_is_compared_exactly_in_python(symbolic.RelationKind.LE, "M / 2", "N", {"M": 5, "N": 2}, False)
    test_an_explicit_declaration_after_a_shape_is_kept()
    test_a_saved_sdfg_lists_its_symbols_and_loads_either_form()
    test_loop_variable_cannot_be_a_symbol()
    test_a_scope_bound_name_cannot_be_added_as_symbol("i")
    test_a_scope_bound_name_cannot_be_added_as_symbol("j")
    test_add_symbol_refuses_a_symbol_whose_declaration_the_arguments_contradict(dace.int64, frozenset(), "int64")
    test_add_symbol_refuses_a_symbol_whose_declaration_the_arguments_contradict(None, NONNEGATIVE, "NONNEGATIVE")
    test_scope_takes_over_a_symbol_a_shape_declared()
    test_scope_keeps_an_explicitly_declared_symbol()
    test_frontend_loop_iterators_are_not_symbols()
    test_frontend_edge_assigned_names_are_not_symbols()
    test_validation_rejects_symbol_bound_by_a_map()
    test_descriptor_sized_by_a_map_parameter_does_not_register_it()
    test_unused_mapping_of_an_undeclared_symbol_is_only_warned_about()
    test_identical_readd_is_a_no_op()
    test_readd_with_other_type_or_predicates_raises("N", dace.int64, NONNEGATIVE)
    test_readd_with_other_type_or_predicates_raises("K", dace.int32, frozenset())
    test_add_symbol_takes_dtype_and_declared_assumptions_of_a_symbol()
    test_symbol_and_descriptor_names_collide()
    test_contradicting_add_leaves_sdfg_unchanged()
    test_symbol_predicates_check_existing_scope_relations()
    test_set_symbol_predicates()
    test_add_symbol_relation()
    test_remove_symbol_drops_predicates_and_refuses_named_ones()
    test_rename_moves_predicates_and_rewrites_relations()
    test_replacing_by_expression_turns_predicates_into_relations()
    test_facts_take_integers_from_dtypes()
    test_sdfg_without_facts_serializes_no_fact_keys()
    test_validation_rejects_facts_on_undeclared_symbols()
    test_symbol_removed_through_the_repository_is_no_longer_shape_declared()
    test_an_undeclared_shape_symbol_gets_the_default_type_and_a_warning()
    test_an_earlier_expression_does_not_type_a_shape_symbol()
    test_replacing_by_expression_keeps_declared_types_and_declares_no_scope_names()
    test_type_inference_takes_the_declared_type_of_a_symbol()
    test_swapping_two_names_keeps_both()
    test_renaming_into_a_declared_name_keeps_its_declaration()
    test_bound_names_stay_fresh()
    test_attached_state_releases_scope_symbols()
    test_replacement_reserves_result_scope_names()
    test_simplify_keeps_a_symbol_a_relation_names()
    test_an_sdfg_saved_without_a_repository_loads_its_symbols()
    test_arglist_passes_a_scalar_argument_a_shape_names()
    test_a_rounding_folds_once_substitution_leaves_an_integer()
    test_a_rounding_of_a_float_or_a_fraction_stays()
    test_comparisons_of_symbols_and_constants_are_facts_checked_on_entry()
    test_a_name_bound_after_a_lookup_is_used()
    test_constants_are_substituted_before_declared_facts_are_filtered()
