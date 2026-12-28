# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import json

import pytest

import dace
from dace import symbolic
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion, SymbolResolver
from dace.sdfg.validation import InvalidSDFGError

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
    outer.add_edge(first, inner, dace.InterstateEdge(assignments={"k": "i + 1"}))
    body = inner.add_state("body", is_start_block=True)
    _, entry, _ = body.add_mapped_tasklet(
        "m", {"j": "0:i"}, {}, "a = 1.0", {"a": dace.Memlet("A[j]")}, external_edges=True
    )

    sdfg.validate()
    return sdfg


def scoped_elements(sdfg: dace.SDFG):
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
    assert loaded.symbol_repo.predicates == {"N": POSITIVE}
    assert list(loaded.symbol_repo.relations) == [relation(symbolic.RelationKind.LE, "K", "N")]
    assert json.dumps(loaded.to_json()) == json.dumps(sdfg.to_json())


def test_symbols_is_a_read_only_view_of_the_params():
    sdfg = dace.SDFG("read_only_symbols")
    sdfg.add_symbol("N", dace.int64)
    with pytest.raises(TypeError):
        sdfg.symbols["M"] = dace.int64
    sdfg.add_symbol("M", dace.int32)
    assert sdfg.symbols == {"N": dace.int64, "M": dace.int32}


def test_inner_scope_shadows_outer_after_round_trip():
    loaded = reloaded(loop_in_loop_sdfg())
    outer, inner, entry = scoped_elements(loaded)
    resolver = SymbolResolver()
    i_below_n = relation(symbolic.RelationKind.LE, "i", "N - 1")
    # The inner loop overwrites ``i``, so ``i < N`` holds in neither loop. ``k`` is assigned before the inner loop.
    assert symbolic.ask(i_below_n, resolver.facts_at(outer.start_block)) is symbolic.Truth.UNKNOWN
    at_map = resolver.facts_at(inner.start_block, entry)
    assert symbolic.ask(i_below_n, at_map) is symbolic.Truth.UNKNOWN
    assert symbolic.ask(relation(symbolic.RelationKind.LE, "i", "k - 1"), at_map) is symbolic.Truth.TRUE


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
    assert loaded.symbol_repo.types == {"M": dace.int64}
    assert loaded.start_block.nodes()[0].sdfg.symbol_repo.predicates == {"N": POSITIVE}
    assert json.dumps(loaded.to_json()) == json.dumps(sdfg.to_json())


def test_validation_rejects_premises_that_do_not_hold_together():
    for text, message in (("N < unknown", "undeclared names"), ("N < 0", "Inconsistent facts")):
        sdfg = loop_in_loop_sdfg()
        sdfg.symbol_repo.relations.add(symbolic.as_relation(text))
        with pytest.raises(InvalidSDFGError, match=message):
            sdfg.validate()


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
    assert not sdfg.symbol_repo.relations


def test_shape_symbols_keep_their_predicates():
    """A symbol that sizes a data container keeps the predicates of its symbol object."""
    declared = dace.symbol("N", positive=True)
    sdfg = dace.SDFG("shape_declared_predicates")
    sdfg.add_symbol(declared)
    sdfg.add_array("A", [dace.symbol("N", positive=True)], dace.float64)
    assert sdfg.symbol_repo.predicates == {"N": POSITIVE}
    assert set(sdfg.facts().relations) == {
        relation(symbolic.RelationKind.LE, "0", "N"),
        relation(symbolic.RelationKind.LT, "0", "N"),
    }
    with pytest.raises(symbolic.InconsistentPremisesError, match="POSITIVE"):
        sdfg.add_symbol("N", dace.int32, predicates=frozenset({symbolic.Predicate.NEGATIVE}))

    plain = dace.SDFG("shape_declared_plain")
    with pytest.warns(UserWarning, match="not declared"):
        plain.add_array("A", [dace.symbol("N", positive=True)], dace.float64)
    assert plain.symbol_repo.predicates == {"N": POSITIVE}
    assert relation(symbolic.RelationKind.LT, "0", "N") in plain.facts().relations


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
    test_inner_scope_shadows_outer_after_round_trip()
    test_nested_sdfg_round_trips_its_own_repo()
    test_validation_rejects_premises_that_do_not_hold_together()
    test_divisibility_relations_require_integer_symbols()
    test_shape_symbols_keep_their_predicates()
    test_resolver_forget_updates_interstate_and_loop_symbol_caches()
    test_condition_before_assignment_shape_symbol_is_order_independent()
