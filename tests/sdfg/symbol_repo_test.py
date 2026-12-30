# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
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
    # The inner loop overwrites ``i``, so ``i < N`` holds only where the outer loop just tested it. ``k`` is assigned
    # before the inner loop.
    assert symbolic.ask(i_below_n, resolver.facts_at(outer.start_block)) is symbolic.Truth.TRUE
    assert symbolic.ask(i_below_n, resolver.facts_at(inner)) is symbolic.Truth.UNKNOWN
    at_map = resolver.facts_at(inner.start_block, entry)
    assert symbolic.ask(i_below_n, at_map) is symbolic.Truth.UNKNOWN
    assert symbolic.ask(relation(symbolic.RelationKind.LE, "i", "k - 1"), at_map) is symbolic.Truth.TRUE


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


def test_scales_and_runtime_premises_round_trip():
    sdfg = dace.SDFG("scales_round_trip")
    sdfg.add_state(is_start_block=True)
    sdfg.add_symbol("K", dace.int64, scale=symbolic.Scale.SMALL)
    sdfg.add_symbol("N", dace.int64)
    sdfg.symbol_repo.runtime_premises.add(relation(symbolic.RelationKind.LT, "K", "N"))
    loaded = reloaded(sdfg)
    assert loaded.symbol_repo.scale("K") is symbolic.Scale.SMALL
    assert loaded.symbol_repo.scale("N") is symbolic.Scale.DEFAULT
    assert loaded.symbol_repo.runtime_premises == sdfg.symbol_repo.runtime_premises


@pytest.mark.parametrize("version, writer", [("1.2.0", "extended 1.2.0,"), (None, "extended 1.2.1 or older")])
def test_a_file_of_an_older_version_names_its_writer_and_says_what_to_do(version: str | None, writer: str):
    saved = loop_in_loop_sdfg().to_json()
    saved["attributes"]["symbol_repo"] = {"params": {}}
    saved["dace_version"] = version
    with pytest.raises(ValueError, match=f"saved by dace-{writer}.*Create the SDFG again from its program"):
        dace.SDFG.from_json(saved)


def test_checked_scoped_data_fact_on_transient_validates_while_declared_refuses():
    """A runtime-CHECKED fact on a transient in a guarded scope validates; a DECLARED one still fails."""
    import sympy

    from dace.sdfg.state import ControlFlowRegion
    from dace.sdfg.validation import InvalidSDFGError
    from dace.symbolic import FactKind, Premise, PremiseSource

    sdfg = dace.SDFG("scoped_transient_premise")
    sdfg.add_transient("idx", [8], dace.int64)
    region = ControlFlowRegion("fast", sdfg=sdfg)
    sdfg.add_node(region, is_start_block=True)
    region.add_state("body", is_start_block=True)
    checked = Premise(
        FactKind.ORDER,
        lo=sympy.Integer(0),
        hi=sympy.Integer(7),
        width=sympy.Integer(3),
        source=PremiseSource.CHECKED,
        origin="guarded",
    )
    sdfg.premise_repo.add("idx", checked, at=region)
    sdfg.validate()

    declared = Premise(
        FactKind.ORDER,
        lo=sympy.Integer(0),
        hi=sympy.Integer(7),
        width=sympy.Integer(3),
        source=PremiseSource.DECLARED,
    )
    sdfg.premise_repo.set("idx", [declared], at=region)
    with pytest.raises(InvalidSDFGError, match='Data facts name "idx"'):
        sdfg.validate()


def hermitian_sdfg() -> tuple[dace.SDFG, "symbolic.Premise"]:
    """``psi`` declared conjugate-symmetric through the index pair ``plus``/``minus`` on a 4x4 grid."""
    import sympy

    from dace.symbolic import FactKind, Premise

    sdfg = dace.SDFG("hermitian_partners")
    sdfg.add_array("psi", [2, 8], dace.complex128)
    sdfg.add_array("plus", [8], dace.int64)
    sdfg.add_array("minus", [8], dace.int64)
    sdfg.add_state("s", is_start_block=True)
    fact = Premise(FactKind.HERMITIAN, partners=("plus", "minus"), grid=(sympy.Integer(4), sympy.Integer(4)))
    sdfg.premise_repo.add("psi", fact)
    return sdfg, fact


def test_removing_a_partner_container_drops_the_facts_naming_it():
    # Reproducer: remove_data dropped only facts naming the container as ``segments``; a HERMITIAN fact naming a
    # removed ``partners`` array survived and the next validation refused the SDFG ('names no container').
    sdfg, _ = hermitian_sdfg()
    sdfg.validate()
    sdfg.remove_data("minus")
    assert sdfg.premise_repo.get("psi") == ()
    sdfg.validate()


def test_a_fact_missing_a_field_its_kind_needs_is_refused():
    # Reproducer: validate_data_fact checked rank, symbols and containers only, so a SEGMENT DISTINCT without its
    # segments validated and the prover later met ``None``.
    from dace.sdfg.validation import InvalidSDFGError
    from dace.symbolic import DistinctGroup, FactKind, Premise

    sdfg = dace.SDFG("missing_segments")
    sdfg.add_array("starts", [8], dace.int64)
    sdfg.add_state("s", is_start_block=True)
    sdfg.premise_repo.add("starts", Premise(FactKind.DISTINCT, group=DistinctGroup.SEGMENT))
    with pytest.raises(InvalidSDFGError, match='DISTINCT of "starts" needs segments'):
        sdfg.validate()
    sdfg.premise_repo.set("starts", [symbolic.disjoint_segments(0, 7, 3)])
    sdfg.validate()


def test_every_fact_form_round_trips_and_an_unknown_kind_name_is_refused():
    import sympy

    from dace.sdfg.premise_repo import premise_from_json, premise_to_json
    from dace.symbolic import DistinctGroup, FactKind, Premise

    zero, seven = sympy.Integer(0), sympy.Integer(7)
    facts = [
        Premise(FactKind.BOUND, zero),
        Premise(FactKind.BOUND, zero, strict=True),
        Premise(FactKind.BOUND, zero, seven),
        Premise(FactKind.ORDER, zero, seven),
        symbolic.disjoint_segments(0, 7, 3),
        symbolic.disjoint_segments(0, 7, symbolic.pystr_to_symbolic("2 * x + 1"), "x"),
        symbolic.permutation(0, 7),
        *(Premise(FactKind.DISTINCT, group=group, segments="s") for group in DistinctGroup),
    ]
    for fact in facts:
        assert premise_from_json(premise_to_json(fact)) == fact
    assert len(set(facts)) == len(facts)
    assert Premise(FactKind.ORDER).width == 0 and Premise(FactKind.DISTINCT).group is DistinctGroup.ALL
    with pytest.raises(KeyError):
        premise_from_json({"kind": "NONNEGATIVE"})


if __name__ == "__main__":
    test_params_and_facts_round_trip()
    test_symbols_is_a_read_only_view_of_the_params()
    test_inner_scope_shadows_outer_after_round_trip()
    test_validation_rejects_premises_that_do_not_hold_together()
    test_divisibility_relations_require_integer_symbols()
    test_resolver_forget_updates_interstate_and_loop_symbol_caches()
    test_condition_before_assignment_shape_symbol_is_order_independent()
    test_checked_scoped_data_fact_on_transient_validates_while_declared_refuses()
    test_removing_a_partner_container_drops_the_facts_naming_it()
    test_a_fact_missing_a_field_its_kind_needs_is_refused()
    test_every_fact_form_round_trips_and_an_unknown_kind_name_is_refused()
    test_scales_and_runtime_premises_round_trip()
    test_a_file_of_an_older_version_names_its_writer_and_says_what_to_do("1.2.0", "extended 1.2.0,")
    test_a_file_of_an_older_version_names_its_writer_and_says_what_to_do(None, "extended 1.2.1 or older")
