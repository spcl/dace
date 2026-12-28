# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.

import pytest
import sympy

import dace
from dace import symbolic
from dace.sdfg.state import LoopRegion
from dace.sdfg.type_inference import infer_types
from dace.sdfg.validation import InvalidSDFGError

POSITIVE = frozenset({symbolic.Predicate.POSITIVE})
NONNEGATIVE = frozenset({symbolic.Predicate.NONNEGATIVE})
N = dace.symbol("N")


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
    assert sdfg.symbol_repo.predicates == {"N": POSITIVE}


@pytest.mark.parametrize("name, dtype, predicates", [("N", dace.int64, NONNEGATIVE), ("K", dace.int32, frozenset())])
def test_readd_with_other_type_or_predicates_raises(name, dtype, predicates):
    sdfg = symbols_sdfg("readd")
    with pytest.raises(symbolic.InconsistentPremisesError, match=f"Inconsistent facts about {name}"):
        sdfg.add_symbol(name, dtype, predicates=predicates)


def test_add_symbol_takes_dtype_and_predicates_of_a_symbol():
    by_symbol = dace.SDFG("add_by_symbol")
    by_symbol.add_symbol(dace.symbol("Px", dtype=dace.int32, positive=True))
    by_name = dace.SDFG("add_by_name")
    by_name.add_symbol("Px", dace.int32, predicates=POSITIVE)
    assert by_symbol.symbols == by_name.symbols == {"Px": dace.int32}
    assert by_symbol.symbol_repo.predicates == by_name.symbol_repo.predicates == {"Px": POSITIVE}
    assert by_name.add_symbol(dace.symbol("Px", dtype=dace.int32, positive=True)) == "Px"


def test_add_symbol_refuses_a_symbol_whose_declaration_the_arguments_contradict():
    sdfg = dace.SDFG("add_by_symbol_conflict")
    with pytest.raises(ValueError, match="int64"):
        sdfg.add_symbol(dace.symbol("Px", dtype=dace.int32), dace.int64)
    with pytest.raises(ValueError, match="NONNEGATIVE"):
        sdfg.add_symbol(dace.symbol("Px", dtype=dace.int32, positive=True), predicates=NONNEGATIVE)
    assert "Px" not in sdfg.symbols


def test_symbol_and_descriptor_names_collide():
    sdfg = symbols_sdfg("name_collision")
    sdfg.add_array("A", [10], dace.float64)
    with pytest.raises(FileExistsError, match="used by a data descriptor"):
        sdfg.add_symbol("A", dace.int64)
    with pytest.raises(FileExistsError, match="used by a symbol"):
        sdfg.add_array("K", [10], dace.float64)


def test_add_symbol_relation():
    sdfg = symbols_sdfg("add_relation")
    with pytest.raises(KeyError, match='"M" is not declared'):
        sdfg.add_symbol_relation(less_than("K", "M"))
    sdfg.add_symbol_relation(less_than("K", "N"))
    sdfg.add_symbol_relation(less_than("K", "N"))
    assert sdfg.symbol_repo.relations == [less_than("K", "N")]
    with pytest.raises(symbolic.InconsistentPremisesError):
        sdfg.add_symbol_relation(less_than("N", "K"))
    assert sdfg.symbol_repo.relations == [less_than("K", "N")]


def test_remove_symbol_drops_its_predicates_and_relations():
    sdfg = symbols_sdfg("remove_symbol")
    sdfg.add_symbol("M", dace.int64, predicates=POSITIVE)
    sdfg.remove_symbol("M")
    assert "M" not in sdfg.symbol_repo.predicates
    sdfg.add_symbol_relation(less_than("K", "N"))
    sdfg.remove_symbol("K")
    assert not sdfg.symbol_repo.relations


def test_rename_moves_predicates_and_rewrites_relations():
    sdfg = symbols_sdfg("rename_symbols")
    sdfg.add_symbol_relation(less_than("K", "N"))
    sdfg.replace_dict({"N": "M"})
    assert sdfg.symbol_repo.predicates == {"M": POSITIVE}
    assert [str(relation) for relation in sdfg.symbol_repo.relations] == [str(less_than("K", "M"))]


def test_replacing_by_expression_turns_predicates_into_relations():
    sdfg = symbols_sdfg("replace_by_expression")
    sdfg.replace_dict({"N": "K + 1"})
    assert "N" not in sdfg.symbol_repo.predicates
    assert sdfg.symbol_repo.relations == [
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


def test_scope_keeps_an_explicitly_declared_symbol():
    sdfg = dace.SDFG("explicit_iterator_symbol")
    sdfg.add_symbol("i", dace.int64)
    sdfg.add_transient("t", [symbolic.pystr_to_symbolic("i")], dace.float64)
    sdfg.add_node(LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1"), is_start_block=True)
    assert "i" in sdfg.symbols


@dace.program
def iterator_after_loop_program(A: dace.float64[N]):
    for i in range(10):
        A[i] = A[i] + 1
    A[0] = A[i]


def test_frontend_edge_assigned_names_are_not_symbols():
    sdfg = iterator_after_loop_program.to_sdfg(simplify=False)
    sdfg.validate()
    assert set(sdfg.symbols) == {"N"}
    assigned = {name for edge in sdfg.all_interstate_edges() for name in edge.data.assignments}
    assert assigned and assigned.isdisjoint(sdfg.symbols)


def test_validation_rejects_symbol_bound_by_a_map():
    sdfg = dace.SDFG("map_parameter_symbol")
    sdfg.add_array("A", [10], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    state.add_mapped_tasklet("m", {"j": "0:10"}, {}, "a = 1.0", {"a": dace.Memlet("A[j]")}, external_edges=True)
    sdfg.add_symbol("j", dace.int64)
    with pytest.raises(InvalidSDFGError, match="also a symbol"):
        sdfg.validate()


def test_descriptor_sized_by_a_map_parameter_does_not_register_it():
    sdfg = dace.SDFG("scoped_shape")
    sdfg.add_array("A", [10], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    state.add_mapped_tasklet("m", {"j": "0:10"}, {}, "a = 1.0", {"a": dace.Memlet("A[j]")}, external_edges=True)
    sdfg.add_transient("T", [dace.symbol("j") + 1], dace.float64)
    assert "j" not in sdfg.symbols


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
    assert sdfg.symbol_repo.predicates == {"b": POSITIVE}
    assert (sdfg.arrays["x"].dtype, sdfg.arrays["y"].dtype) == (dace.float32, dace.float64)


def test_renaming_into_a_declared_name_keeps_its_declaration():
    """Renaming into a declared name keeps that name's type and predicates."""
    sdfg = dace.SDFG("registry_merge")
    sdfg.add_symbol("a", dace.int64, predicates=POSITIVE)
    sdfg.add_symbol("b", dace.int32)
    sdfg.replace_dict({"a": "b"})
    assert dict(sdfg.symbols) == {"b": dace.int32}
    assert sdfg.symbol_repo.predicates == {}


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
        by_expression.add_symbol("K", dace.int64)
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
    with pytest.warns(UserWarning, match='"M" of data descriptor "B" is not declared.*add_symbol'):
        sdfg.add_array("B", ["M"], dace.float64)
    assert sdfg.symbols["N"] == dace.int64
    assert sdfg.symbols["M"] == symbolic.DEFAULT_SYMBOL_TYPE


def test_a_name_bound_after_a_lookup_is_used():
    """A name bound after a lookup counts as used."""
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
    entry = next(node for node in state.nodes() if isinstance(node, dace.nodes.MapEntry))
    entry.map.params = ["z"]
    assert sdfg.is_name_used("z")


def test_a_saved_sdfg_lists_its_symbols_for_the_viewer():
    sdfg = symbols_sdfg("viewer_symbols")
    assert sdfg.to_json()["attributes"]["symbols"] == {"N": "int64", "K": "int64"}


def test_a_shape_declares_its_symbol_like_add_symbol():
    sdfg = dace.SDFG("declared_by_shape")
    with pytest.warns(UserWarning, match="is not declared"):
        sdfg.add_array("A", ["N"], dace.float64)
    with pytest.raises(symbolic.InconsistentPremisesError, match="Call add_symbol before"):
        sdfg.add_symbol("N", dace.int64)
    with pytest.raises(symbolic.InconsistentPremisesError, match='the shape of "B"'):
        sdfg.add_array("B", [dace.symbol("N", dace.int64)], dace.float64)
    # A name that a scope binds later is no symbol
    sdfg.add_datadesc("T", dace.data.Array(dace.float64, [dace.symbol("i")], transient=True), bound_names={"i"})
    sdfg.add_state(is_start_block=True).add_map("m", {"i": "0:N"})
    assert "i" not in sdfg.symbols


# Reproducer: SymPy's cache returned the symbol of another program, with its type and premises
def test_a_computed_size_brings_no_declaration():
    foreign = dace.symbol("N", dace.int64, positive=True)
    for size in (
        (foreign + 1) - 1,
        1 + (foreign - 1),
        symbolic.pystr_to_symbolic("M") + foreign - symbolic.symbol("M"),
    ):
        assert not size.declaration.explicit and not size.declaration.predicates
    sdfg = dace.SDFG("computed_size")
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_transient("T", [(dace.symbol("N") + 1) - 1], dace.float64)
    assert sdfg.symbols == {"N": dace.int32} and not sdfg.symbol_repo.predicates


@pytest.mark.parametrize("keywords", [{"even": True}, {"integer": False}, {"postive": True}, {"positive": False}])
def test_a_symbol_rejects_keywords_it_does_not_support(keywords):
    with pytest.raises(TypeError, match="does not support"):
        dace.symbol("N", **keywords)
    with pytest.raises(symbolic.InconsistentPremisesError):
        dace.symbol("N", positive=True, negative=True)
    assert dace.symbol("N", integer=True, real=True, positive=True).declaration.predicates == POSITIVE


# Reproducer: ``positive=True`` of a symbol in a shape was dropped
def test_a_shape_adds_its_predicates_to_a_declared_symbol():
    sdfg = dace.SDFG("merged_predicates")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [dace.symbol("N", dace.int64, positive=True)], dace.float64)
    assert sdfg.symbol_repo.predicates == {"N": POSITIVE}
    with pytest.raises(symbolic.InconsistentPremisesError):
        sdfg.add_array("B", [dace.symbol("N", dace.int64, negative=True)], dace.float64)
    assert "B" not in sdfg.arrays


# Reproducer: renaming a symbol into a declared one dropped its premises
# Reproducer (never remove): a rounding around an integer stayed after a replacement, so equal shapes differed
def test_replacing_a_symbol_folds_roundings_of_integers():
    sdfg = symbols_sdfg("folded_rounding")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("half", [symbolic.pystr_to_symbolic("ceiling(N / 2)")], dace.float64)
    sdfg.replace_dict({"N": "2*M"})
    assert sdfg.arrays["half"].shape == (symbolic.symbol("M"),)


if __name__ == "__main__":
    test_replacing_a_symbol_folds_roundings_of_integers()
    test_a_computed_size_brings_no_declaration()
    test_a_symbol_rejects_keywords_it_does_not_support({"even": True})
    test_a_shape_declares_its_symbol_like_add_symbol()
    test_a_shape_adds_its_predicates_to_a_declared_symbol()
    test_scope_keeps_an_explicitly_declared_symbol()
    test_frontend_edge_assigned_names_are_not_symbols()
    test_validation_rejects_symbol_bound_by_a_map()
    test_descriptor_sized_by_a_map_parameter_does_not_register_it()
    test_identical_readd_is_a_no_op()
    test_readd_with_other_type_or_predicates_raises("N", dace.int64, NONNEGATIVE)
    test_readd_with_other_type_or_predicates_raises("K", dace.int32, frozenset())
    test_add_symbol_takes_dtype_and_predicates_of_a_symbol()
    test_add_symbol_refuses_a_symbol_whose_declaration_the_arguments_contradict()
    test_symbol_and_descriptor_names_collide()
    test_add_symbol_relation()
    test_remove_symbol_drops_its_predicates_and_relations()
    test_rename_moves_predicates_and_rewrites_relations()
    test_replacing_by_expression_turns_predicates_into_relations()
    test_facts_take_integers_from_dtypes()
    test_replacing_by_expression_keeps_declared_types_and_declares_no_scope_names()
    test_type_inference_takes_the_declared_type_of_a_symbol()
    test_swapping_two_names_keeps_both()
    test_renaming_into_a_declared_name_keeps_its_declaration()
    test_replacement_reserves_result_scope_names()
    test_simplify_keeps_a_symbol_a_relation_names()
    test_arglist_passes_a_scalar_argument_a_shape_names()
    test_a_rounding_folds_once_substitution_leaves_an_integer()
    test_a_rounding_of_a_float_or_a_fraction_stays()
    test_an_undeclared_shape_symbol_takes_the_dtype_of_its_object()
    test_a_name_bound_after_a_lookup_is_used()
    test_a_saved_sdfg_lists_its_symbols_for_the_viewer()
