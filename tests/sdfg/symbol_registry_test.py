# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.

import pytest
import sympy

import dace
from dace import symbolic
from dace.sdfg.sdfg import NameCollisionError
from dace.sdfg.state import LoopRegion
from dace.sdfg.symbol_repo import scope_bound_names
from dace.sdfg.type_inference import infer_types
from dace.sdfg.validation import InvalidSDFGError
from dace.transformation.interstate import InlineMultistateSDFG, InlineSDFG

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
    with pytest.raises(symbolic.InconsistentAssumptionsError, match=f"Inconsistent facts about {name}"):
        sdfg.add_symbol(name, dtype, predicates=predicates)


def test_add_symbol_takes_dtype_and_declared_assumptions_of_a_symbol():
    by_symbol = dace.SDFG("add_by_symbol")
    by_symbol.add_symbol(dace.symbol("Px", dtype=dace.int32, positive=True))
    by_name = dace.SDFG("add_by_name")
    by_name.add_symbol("Px", dace.int32, predicates=POSITIVE)
    assert by_symbol.symbols == by_name.symbols == {"Px": dace.int32}
    assert by_symbol.symbol_repo.params.predicates == by_name.symbol_repo.params.predicates == {"Px": POSITIVE}
    assert by_name.add_symbol(dace.symbol("Px", dtype=dace.int32, positive=True)) == "Px"


def test_add_symbol_refuses_a_symbol_whose_declaration_the_arguments_contradict():
    sdfg = dace.SDFG("add_by_symbol_conflict")
    with pytest.raises(ValueError, match="int64"):
        sdfg.add_symbol(dace.symbol("Px", dtype=dace.int32), dace.int64)
    with pytest.raises(ValueError, match="NONNEGATIVE"):
        sdfg.add_symbol(dace.symbol("Px", dtype=dace.int32, positive=True), predicates=NONNEGATIVE)
    assert "Px" not in sdfg.symbols


@pytest.mark.parametrize("multistate", [False, True])
def test_inlining_keeps_the_facts_a_nested_sdfg_declares(multistate):
    inner = dace.SDFG(f"inline_facts_inner_{multistate}")
    inner.add_symbol("n", dace.int64, predicates=POSITIVE)
    inner.add_symbol("k", dace.int64)
    inner.add_symbol_relation(less_than("k", "n"))
    inner.add_array("A", [10], dace.float64)
    inner.add_state(is_start_block=True).add_mapped_tasklet(
        "m", {"j": "0:n"}, {}, "a = k", {"a": dace.Memlet("A[j]")}, external_edges=True
    )
    outer = dace.SDFG(f"inline_facts_outer_{multistate}")
    outer.add_symbol("N", dace.int64)
    outer.add_symbol("K", dace.int64)
    outer.add_array("A", [10], dace.float64)
    state = outer.add_state(is_start_block=True)
    node = state.add_nested_sdfg(inner, {}, {"A"}, symbol_mapping={"n": "N", "k": "K"})
    state.add_edge(node, "A", state.add_write("A"), None, dace.Memlet("A[0:10]"))
    transformation = InlineMultistateSDFG if multistate else InlineSDFG
    assert outer.apply_transformations(transformation) == 1
    facts = outer.facts()
    assert symbolic.holds(less_than("0", "N"), facts)
    assert symbolic.holds(less_than("K", "N"), facts)


def test_symbol_and_descriptor_names_collide():
    sdfg = symbols_sdfg("name_collision")
    sdfg.add_array("A", [10], dace.float64)
    with pytest.raises(NameCollisionError, match="used by a data descriptor"):
        sdfg.add_symbol("A", dace.int64)
    with pytest.raises(NameCollisionError, match="used by a symbol"):
        sdfg.add_array("K", [10], dace.float64)


def test_contradicting_add_leaves_sdfg_unchanged():
    sdfg = symbols_sdfg("contradicting_add")
    with pytest.raises(symbolic.InconsistentAssumptionsError):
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
    with pytest.raises(symbolic.InconsistentAssumptionsError):
        repo.add("i", dace.int32, predicates=negative, at=loop)
    assert "i" not in repo.scopes[loop].types

    repo.add("i", dace.int32, at=loop)
    with pytest.raises(symbolic.InconsistentAssumptionsError):
        repo.set_predicates("i", negative, at=loop)
    assert "i" not in repo.scopes[loop].predicates


def test_set_symbol_assumptions():
    sdfg = symbols_sdfg("set_assumptions")
    with pytest.raises(KeyError, match="not declared"):
        sdfg.set_symbol_assumptions("M", POSITIVE)
    sdfg.set_symbol_assumptions("K", NONNEGATIVE)
    sdfg.set_symbol_assumptions("N", frozenset())
    assert sdfg.symbol_repo.params.predicates == {"K": NONNEGATIVE}


def test_add_symbol_relation():
    sdfg = symbols_sdfg("add_relation")
    with pytest.raises(KeyError, match='"M" is not declared'):
        sdfg.add_symbol_relation(less_than("K", "M"))
    sdfg.add_symbol_relation(less_than("K", "N"))
    sdfg.add_symbol_relation(less_than("K", "N"))
    assert sdfg.symbol_repo.params.relations == [less_than("K", "N")]
    with pytest.raises(symbolic.InconsistentAssumptionsError):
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
    assert sdfg.to_json()["attributes"]["symbol_repo"] == {"params": {"types": {"N": "int64"}}}


def test_validation_rejects_facts_on_undeclared_symbols():
    sdfg = symbols_sdfg("undeclared_facts")
    sdfg.symbol_repo.params.predicates["M"] = POSITIVE
    with pytest.raises(InvalidSDFGError, match="undeclared symbols"):
        sdfg.validate()


def test_loop_variable_cannot_be_added_as_symbol():
    sdfg = dace.SDFG("loop_variable_symbol")
    loop = LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True)
    with pytest.raises(NameCollisionError, match="a loop or map scope binds it"):
        sdfg.add_symbol("i", dace.int64)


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


def test_removed_symbol_is_no_longer_shape_declared():
    sdfg = dace.SDFG("repo_removed_shape_symbol")
    with pytest.warns(UserWarning, match='Symbol "i" of data descriptor "t" is not declared'):
        sdfg.add_transient("t", [symbolic.pystr_to_symbolic("i")], dace.float64)
    sdfg.remove_symbol("i")
    sdfg.add_node(LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1"), is_start_block=True)
    assert "i" not in sdfg.symbols


def test_an_undeclared_bare_shape_symbol_gets_the_default_type_and_a_warning():
    """A shape symbol with no declaration and no dtype on its object falls back to the default, with a warning."""
    sdfg = dace.SDFG("shape_symbol_dtype")
    with pytest.warns(UserWarning, match='"L" of data descriptor "A" is not declared.*add_symbol'):
        sdfg.add_array("A", [dace.symbol("L")], dace.float64)
    assert sdfg.symbols["L"] == symbolic.DEFAULT_SYMBOL_TYPE


def test_only_a_declaration_overrides_an_earlier_expression_of_a_shape_symbol():
    """SymPy's cache may hand back an earlier expression whose symbol object has another dtype.

    A declaration wins over it. Without one, the shape symbol takes the dtype of the object the
    expression holds, which is the earlier one.
    """
    first = dace.symbol("Nhist", dace.int32)
    assert 2 * first == 2 * first
    declared = dace.SDFG("declared_extent")
    declared.add_symbol("Nhist", dace.int64)
    declared.add_array("A", [2 * dace.symbol("Nhist", dace.int64)], dace.float64)
    assert declared.symbols["Nhist"] == dace.int64
    undeclared = dace.SDFG("undeclared_extent")
    with pytest.warns(UserWarning, match="add_symbol"):
        undeclared.add_array("A", [2 * dace.symbol("Nhist", dace.int64)], dace.float64)
    assert undeclared.symbols["Nhist"] == dace.int32


def test_replacing_by_expression_keeps_declared_types_and_declares_no_scope_names():
    sdfg = dace.SDFG("replace_keeps_types")
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("A", ["N"], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    state.add_map("m", {"j": "0:N"})
    sdfg.replace_dict({"N": "M + j"})
    assert sdfg.symbols == {"M": dace.int64}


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
    _, entry, _ = state.add_mapped_tasklet(
        "m", {"y": "0:4"}, {}, "a = 1.0", {"a": dace.Memlet("A[y]")}, external_edges=True
    )
    assert "y" in scope_bound_names(sdfg)
    assert sdfg.add_transient("y", [1], dace.float64, find_new_name=True)[0] != "y"
    entry.map.params = ["z"]
    # Used names are cached: an in-place edit of scope parameters needs the drop
    sdfg.drop_bound_names()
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
    with pytest.warns(UserWarning, match="Unused properties: symbols"):
        assert dict(dace.SDFG.from_json(saved).symbols) == {"N": dace.int64}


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
    sdfg = strided_copy(lambda *_: x)
    sdfg.replace("s", "1")
    assert sdfg.arrays["tmp"].shape[0].has(sympy.ceiling)
    sdfg = strided_copy(lambda *_: n)
    sdfg.replace("s", "2")
    assert sdfg.arrays["tmp"].shape[0].has(sympy.ceiling)


# Reproducer: an undeclared shape symbol takes the dtype of its symbol object
def test_an_undeclared_shape_symbol_takes_the_dtype_of_its_object():
    sdfg = dace.SDFG("shape_symbol_object_dtype")
    sdfg.add_array("A", [dace.symbol("N", dace.int64)], dace.float64)
    sdfg.add_array("B", ["M"], dace.float64)
    assert sdfg.symbols["N"] == dace.int64
    assert sdfg.symbols["M"] == symbolic.DEFAULT_SYMBOL_TYPE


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


if __name__ == "__main__":
    test_loop_variable_cannot_be_added_as_symbol()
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
    test_add_symbol_refuses_a_symbol_whose_declaration_the_arguments_contradict()
    test_inlining_keeps_the_facts_a_nested_sdfg_declares(False)
    test_inlining_keeps_the_facts_a_nested_sdfg_declares(True)
    test_symbol_and_descriptor_names_collide()
    test_contradicting_add_leaves_sdfg_unchanged()
    test_symbol_predicates_check_existing_scope_relations()
    test_set_symbol_assumptions()
    test_add_symbol_relation()
    test_remove_symbol_drops_predicates_and_refuses_named_ones()
    test_rename_moves_predicates_and_rewrites_relations()
    test_replacing_by_expression_turns_predicates_into_relations()
    test_facts_take_integers_from_dtypes()
    test_sdfg_without_facts_serializes_no_fact_keys()
    test_validation_rejects_facts_on_undeclared_symbols()
    test_removed_symbol_is_no_longer_shape_declared()
    test_an_undeclared_bare_shape_symbol_gets_the_default_type_and_a_warning()
    test_only_a_declaration_overrides_an_earlier_expression_of_a_shape_symbol()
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
    test_an_undeclared_shape_symbol_takes_the_dtype_of_its_object()
    test_a_name_bound_after_a_lookup_is_used()
