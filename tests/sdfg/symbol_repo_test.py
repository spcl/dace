# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import copy
import ctypes
import json

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion, SymbolResolver

POSITIVE = frozenset({symbolic.Predicate.POSITIVE})


def reloaded(sdfg: dace.SDFG) -> dace.SDFG:
    return dace.SDFG.from_json(json.loads(json.dumps(sdfg.to_json())))


def relation(kind: symbolic.RelationKind, lhs: str, rhs: str) -> symbolic.Relation:
    return symbolic.Relation(kind, symbolic.pystr_to_symbolic(lhs), symbolic.pystr_to_symbolic(rhs))


def loop_in_loop_sdfg() -> dace.SDFG:
    """``for i in 0:N: (k = i + 1) for i in 0:k: map j in 0:i`` -- the inner loop shadows ``i``."""
    sdfg = dace.SDFG("loop_in_loop")
    sdfg.add_symbol("N", dace.int64, predicates=POSITIVE)
    sdfg.add_array("A", ["N"], dace.float64)
    outer = LoopRegion("outer", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(outer, is_start_block=True)
    first = outer.add_state("first", is_start_block=True)
    inner = LoopRegion("inner", "i < k", "i", "i = 0", "i = i + 1")
    outer.add_node(inner)
    edge = outer.add_edge(first, inner, dace.InterstateEdge(assignments={"k": "i + 1"}))
    body = inner.add_state("body", is_start_block=True)
    _, entry, _ = body.add_mapped_tasklet(
        "m", {"j": "0:i"}, {}, "a = 1.0", {"a": dace.Memlet("A[j]")}, external_edges=True
    )

    repo = sdfg.symbol_repo
    repo.add("i", dace.int64, at=outer)
    repo.add_relation(relation(symbolic.RelationKind.LT, "i", "N"), at=outer)
    repo.add("i", dace.int32, at=inner)
    repo.add_relation(relation(symbolic.RelationKind.LT, "i", "k"), at=inner)
    repo.add("j", dace.int16, at=entry)
    sdfg.validate()
    return sdfg


def scope_owners(sdfg: dace.SDFG):
    outer = next(block for block in sdfg.nodes() if isinstance(block, LoopRegion))
    inner = next(block for block in outer.nodes() if isinstance(block, LoopRegion))
    entry = next(node for node in inner.start_block.nodes() if isinstance(node, nodes.MapEntry))
    return outer, inner, entry


def test_params_and_facts_round_trip():
    sdfg = dace.SDFG("params_round_trip")
    sdfg.add_state(is_start_block=True)
    sdfg.add_symbol("N", dace.int64, predicates=POSITIVE)
    sdfg.add_symbol("K", dace.uint32)
    sdfg.add_symbol_relation(relation(symbolic.RelationKind.LE, "K", "N"))
    loaded = reloaded(sdfg)
    assert loaded.symbols == {"K": dace.uint32, "N": dace.int64}
    assert loaded.symbol_repo.params.predicates == {"N": POSITIVE}
    assert list(loaded.symbol_repo.params.relations) == [relation(symbolic.RelationKind.LE, "K", "N")]
    assert json.dumps(loaded.to_json()) == json.dumps(sdfg.to_json())


def test_symbols_is_a_read_only_view_of_the_params():
    sdfg = dace.SDFG("read_only_symbols")
    sdfg.add_symbol("N", dace.int64)
    with pytest.raises(TypeError):
        sdfg.symbols["M"] = dace.int64
    sdfg.add_symbol("M", dace.int32)
    assert sdfg.symbols == {"N": dace.int64, "M": dace.int32}


def test_scopes_round_trip_to_their_owners():
    sdfg = loop_in_loop_sdfg()
    loaded = reloaded(sdfg)
    outer, inner, entry = scope_owners(loaded)
    repo = loaded.symbol_repo
    assert list(repo.scopes) == [outer, inner, entry]
    assert repo.scopes[outer].types == {"i": dace.int64}
    assert repo.scopes[inner].types == {"i": dace.int32}
    assert repo.scopes[entry].types == {"j": dace.int16}
    assert json.dumps(loaded.to_json()) == json.dumps(sdfg.to_json())


def test_inner_scope_shadows_outer_after_round_trip():
    loaded = reloaded(loop_in_loop_sdfg())
    outer, inner, entry = scope_owners(loaded)
    resolver = SymbolResolver()
    i_below_n = relation(symbolic.RelationKind.LE, "i", "N - 1")
    # The outer ``i < N`` holds in the outer loop, but not in the inner one, which reopens ``i``
    assert symbolic.ask(i_below_n, resolver.facts_at(outer.start_block)) is symbolic.Truth.TRUE
    at_map = resolver.facts_at(inner.start_block, entry)
    assert symbolic.ask(i_below_n, at_map) is symbolic.Truth.UNKNOWN
    assert symbolic.ask(relation(symbolic.RelationKind.LE, "i", "k - 1"), at_map) is symbolic.Truth.TRUE


def test_deepcopy_keys_scopes_by_the_copied_owners():
    sdfg = loop_in_loop_sdfg()
    copied = copy.deepcopy(sdfg)
    assert list(copied.symbol_repo.scopes) == list(scope_owners(copied))
    copied.validate()


def test_nested_sdfg_round_trips_its_own_repo():
    inner = loop_in_loop_sdfg()
    sdfg = dace.SDFG("nesting")
    sdfg.add_symbol("M", dace.int64, predicates=POSITIVE)
    sdfg.add_array("A", ["M"], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    nsdfg = state.add_nested_sdfg(inner, {}, {"A": None}, symbol_mapping={"N": "M"})
    state.add_edge(nsdfg, "A", state.add_write("A"), None, dace.Memlet("A[0:M]"))
    sdfg.validate()
    loaded = reloaded(sdfg)
    loaded_inner = loaded.start_block.nodes()[0].sdfg
    assert loaded.symbol_repo.params.types == {"M": dace.int64}
    assert not loaded.symbol_repo.scopes
    assert list(loaded_inner.symbol_repo.scopes) == list(scope_owners(loaded_inner))
    assert json.dumps(loaded.to_json()) == json.dumps(sdfg.to_json())


def test_scopes_of_removed_owners_are_ignored():
    """Scopes of removed owners are ignored by validation and serialization."""
    sdfg = loop_in_loop_sdfg()
    outer, inner, entry = scope_owners(sdfg)
    with pytest.raises(ValueError, match="does not bind"):
        sdfg.symbol_repo.add("k2", dace.int64, at=entry)
    edge = outer.edges()[0].data
    outer.remove_node(inner)
    sdfg.validate()
    # A failed change leaves no empty scope
    with pytest.raises(KeyError):
        sdfg.symbol_repo.set_type("k", dace.int32, at=edge)
    assert edge not in sdfg.symbol_repo.scopes
    # Serialization drops scopes of removed owners
    loaded = reloaded(sdfg)
    assert list(loaded.symbol_repo.scopes) == [loaded.start_block]


def test_edge_scopes_declare_no_facts():
    sdfg = loop_in_loop_sdfg()
    edge = scope_owners(sdfg)[0].edges()[0].data
    with pytest.raises(NotImplementedError):
        sdfg.symbol_repo.add("k", dace.int64, POSITIVE, at=edge)


def test_dynamic_map_range_round_trips():
    """A dynamic map input declared in the nested body round-trips."""

    @dace.program
    def dynamic_range(inp: dace.int32[4, 2], out: dace.float64[5, 5]):
        A = np.zeros((5, 5))
        end = inp.shape[1]
        for e in dace.map[0:end]:
            with dace.tasklet:
                a << inp[0, e]
                b << inp[1, e]
                o[a, b] = 1
                o >> A(-1, lambda x, y: x + y)
        out[:] = A

    sdfg = dynamic_range.to_sdfg(simplify=False)
    loaded = reloaded(sdfg)
    assert json.dumps(loaded.to_json()) == json.dumps(sdfg.to_json())


def declared_program(name: str) -> dace.SDFG:
    """Copies a prefix and zeroes the suffix under declared ``0 < N`` and ``M <= N`` facts."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.set_symbol_assumptions("N", POSITIVE)
    sdfg.add_symbol_relation(symbolic.Relation(symbolic.RelationKind.LE, symbolic.symbol("M"), symbolic.symbol("N")))
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_array("B", ["N"], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "copy",
        {"i": "0:N"},
        {"a": dace.Memlet("A[i]")},
        "b = a if i < M else 0.0",
        {"b": dace.Memlet("B[i]")},
        external_edges=True,
    )
    return sdfg


def test_call_checks_declared_assumptions():
    csdfg = declared_program("declared_checked_call").compile()
    A, B = np.arange(8, dtype=np.float64), np.zeros(8)
    csdfg(A=A, B=B, M=5, N=8)
    assert np.array_equal(B[:5], A[:5])
    with pytest.raises(ValueError, match=r"M <= N"):
        csdfg(A=A, B=B, M=9, N=8)
    with pytest.raises(ValueError, match=r"0 < N"):
        csdfg(A=np.zeros(0), B=np.zeros(0), M=0, N=0)


def test_init_refuses_values_that_break_declared_assumptions():
    sdfg = declared_program("declared_checked_init")
    csdfg = sdfg.compile()
    init = csdfg._lib.get_symbol(f"__dace_init_{sdfg.name}", restype=ctypes.c_void_p)
    assert init(ctypes.c_longlong(9), ctypes.c_longlong(8)) is None


def test_divisibility_relations_require_integer_symbols():
    sdfg = dace.SDFG("float_divides")
    sdfg.add_symbol("a", dace.float64)
    sdfg.add_symbol("b", dace.float64)
    relation = symbolic.Relation(
        symbolic.RelationKind.DIVIDES,
        symbolic.symbol("a"),
        symbolic.symbol("b"),
    )
    with pytest.raises(TypeError, match="integer symbols"):
        sdfg.add_symbol_relation(relation)
    assert not sdfg.symbol_repo.params.relations


def test_shape_symbols_take_predicates_only_from_explicit_declarations():
    """An explicitly added symbol keeps its predicates; an auto-declared extent only gets the extent fact."""
    declared = dace.symbol("N", positive=True)
    sdfg = dace.SDFG("shape_declared_predicates")
    sdfg.add_symbol(declared)
    sdfg.add_array("A", [dace.symbol("N", positive=True)], dace.float64)
    assert sdfg.symbol_repo.params.predicates == {"N": POSITIVE}
    assert set(sdfg.facts().relations) == {
        relation(symbolic.RelationKind.LE, "0", "N"),
        relation(symbolic.RelationKind.LT, "0", "N"),
    }
    with pytest.raises(symbolic.InconsistentAssumptionsError, match="POSITIVE"):
        sdfg.add_symbol("N", dace.int32, predicates=frozenset({symbolic.Predicate.NEGATIVE}))

    plain = dace.SDFG("shape_declared_plain")
    with pytest.warns(UserWarning, match="not declared"):
        plain.add_array("A", [dace.symbol("N", positive=True)], dace.float64)
    assert not plain.symbol_repo.params.predicates
    assert list(plain.facts().relations) == [relation(symbolic.RelationKind.LE, "0", "N")]


def test_a_cached_shape_expression_declares_no_predicates():
    """A cached ``R**M`` carries the poisoner's symbol objects; auto-declaration must ignore their declarations."""
    poison = dace.symbol("R", positive=True, integer=True) ** dace.symbol("M", positive=True, integer=True)
    shape = dace.symbol("R", positive=True, integer=True) ** dace.symbol("M", integer=True)
    assert shape is poison  # SymPy's construction cache returned the first expression

    sdfg = dace.SDFG("cached_shape_symbols")
    with pytest.warns(UserWarning, match="not declared"):
        sdfg.add_array("A", [shape], dace.float64)
    assert "M" not in sdfg.symbol_repo.params.predicates
    facts = sdfg.facts()
    assert not any(symbolic.relation_names(r) == {"M"} for r in facts.relations)
    assert symbolic.ask(relation(symbolic.RelationKind.LT, "0", "M"), facts) is symbolic.Truth.UNKNOWN


def test_a_scope_fact_names_only_symbols_visible_at_its_owner():
    """A sibling loop's iterator is not visible in the enclosing chain of another loop's scope."""
    sdfg = dace.SDFG("scope_fact_visibility")
    sdfg.add_symbol("N", dace.int64)
    l1 = LoopRegion("l1", "i < N", "i", "i = 0", "i = i + 1", sdfg=sdfg)
    l2 = LoopRegion("l2", "j < N", "j", "j = 0", "j = j + 1", sdfg=sdfg)
    sdfg.add_node(l1, is_start_block=True)
    sdfg.add_node(l2)
    sdfg.add_edge(l1, l2, dace.InterstateEdge())
    l1.add_state("b1", is_start_block=True)
    l2.add_state("b2", is_start_block=True)
    sdfg.symbol_repo.add("i", dace.int32, at=l1)
    sdfg.symbol_repo.add("j", dace.int32, at=l2)
    sdfg.symbol_repo.add_relation(relation(symbolic.RelationKind.LE, "i", "N"), at=l1)
    sdfg.validate()

    sdfg.symbol_repo.add_relation(relation(symbolic.RelationKind.LE, "i", "j"), at=l1)
    with pytest.raises(dace.sdfg.InvalidSDFGError, match=r"name undeclared symbols \['j'\]"):
        sdfg.validate()


def test_declared_loop_type_is_authoritative():
    sdfg = dace.SDFG("loop_declared_type")
    sdfg.add_symbol("N", dace.int64)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("t", {}, {}, "pass")
    sdfg.symbol_repo.add("i", dace.int32, at=loop)
    assert SymbolResolver().defined_at(body, tasklet)["i"] == dace.int32


def test_declared_consume_type_is_authoritative():
    sdfg = dace.SDFG("consume_declared_type")
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_consume("c", ("pe", "4"))
    tasklet = state.add_tasklet("t", {}, {}, "pass")
    state.add_nedge(entry, tasklet, dace.Memlet())
    state.add_nedge(tasklet, exit_node, dace.Memlet())
    sdfg.symbol_repo.add("pe", dace.int16, at=entry)
    assert SymbolResolver().defined_at(state, tasklet)["pe"] == dace.int16


def test_declared_dynamic_map_connector_type_is_authoritative():
    sdfg = dace.SDFG("dynamic_map_declared_type")
    sdfg.add_array("L", [1], dace.int64)
    sdfg.add_array("A", [10], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("m", {"j": "0:n"})
    entry.add_in_connector("n", dace.int64)
    src, dst = state.add_read("L"), state.add_write("A")
    tasklet = state.add_tasklet("t", {}, {"o"}, "o = 1.0")
    state.add_edge(src, None, entry, "n", dace.Memlet("L[0]"))
    state.add_nedge(entry, tasklet, dace.Memlet())
    state.add_edge(tasklet, "o", dst, None, dace.Memlet("A[j]"))
    state.add_nedge(tasklet, exit_node, dace.Memlet())
    sdfg.symbol_repo.add("n", dace.int16, at=entry)
    assert SymbolResolver().defined_at(state, tasklet)["n"] == dace.int16


def test_attaching_a_detached_region_releases_map_and_consume_symbols():
    sdfg = dace.SDFG("detached_region_release")
    with pytest.warns(UserWarning):
        sdfg.add_transient("T", [dace.symbol("j")], dace.float64)
        sdfg.add_transient("U", [dace.symbol("pe")], dace.float64)
    loop = LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1")
    state = loop.add_state("body", is_start_block=True)
    state.add_map("m", {"j": "0:10"})
    state.add_consume("c", ("pe", "4"))
    sdfg.add_node(loop, is_start_block=True)
    assert "j" not in sdfg.symbols and "pe" not in sdfg.symbols


def test_resolver_forget_updates_interstate_and_loop_symbol_caches():
    sdfg = dace.SDFG("resolver_forget_caches")
    sdfg.add_symbol("N", dace.int64)
    first = sdfg.add_state("first", is_start_block=True)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    edge = sdfg.add_edge(first, loop, dace.InterstateEdge(assignments={"k": "1"}))
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("t", {}, {}, "pass")
    resolver = SymbolResolver()
    assert set(resolver.defined_at(body, tasklet)) == {"N", "k", "i"}
    edge.data.assignments = {"m": "1"}
    resolver.forget(sdfg)
    assert set(resolver.defined_at(body, tasklet)) == {"N", "m", "i"}
    loop.loop_variable = "j"
    loop.loop_condition.as_string = "j < N"
    loop.init_statement.as_string = "j = 0"
    loop.update_statement.as_string = "j = j + 1"
    resolver.forget(sdfg)
    assert set(resolver.defined_at(body, tasklet)) == {"N", "m", "j"}


def test_condition_before_assignment_shape_symbol_is_order_independent():
    def build(array_first: bool) -> dace.SDFG:
        sdfg = dace.SDFG(f"cond_before_assign_{array_first}")
        first = sdfg.add_state("first", is_start_block=True)
        second = sdfg.add_state("second")
        if array_first:
            sdfg.add_array("A", [symbolic.symbol("i", dace.int64)], dace.float64)
            sdfg.add_edge(first, second, dace.InterstateEdge(condition="i < 10", assignments={"i": "0"}))
        else:
            sdfg.add_edge(first, second, dace.InterstateEdge(condition="i < 10", assignments={"i": "0"}))
            sdfg.add_array("A", [symbolic.symbol("i", dace.int64)], dace.float64)
        return sdfg

    array_first, edge_first = build(True), build(False)
    assert array_first.symbols == edge_first.symbols == {"i": dace.int64}
    assert array_first.free_symbols == edge_first.free_symbols == {"i"}
    array_first.validate()
    edge_first.validate()


if __name__ == "__main__":
    test_params_and_facts_round_trip()
    test_symbols_is_a_read_only_view_of_the_params()
    test_scopes_round_trip_to_their_owners()
    test_inner_scope_shadows_outer_after_round_trip()
    test_deepcopy_keys_scopes_by_the_copied_owners()
    test_nested_sdfg_round_trips_its_own_repo()
    test_scopes_of_removed_owners_are_ignored()
    test_edge_scopes_declare_no_facts()
    test_dynamic_map_range_round_trips()
    test_call_checks_declared_assumptions()
    test_init_refuses_values_that_break_declared_assumptions()
    test_divisibility_relations_require_integer_symbols()
    test_shape_symbols_take_predicates_only_from_explicit_declarations()
    test_a_cached_shape_expression_declares_no_predicates()
    test_a_scope_fact_names_only_symbols_visible_at_its_owner()
    test_declared_loop_type_is_authoritative()
    test_declared_consume_type_is_authoritative()
    test_declared_dynamic_map_connector_type_is_authoritative()
    test_attaching_a_detached_region_releases_map_and_consume_symbols()
    test_resolver_forget_updates_interstate_and_loop_symbol_caches()
    test_condition_before_assignment_shape_symbol_is_order_independent()
