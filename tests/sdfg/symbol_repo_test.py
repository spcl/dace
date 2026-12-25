# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy
import ctypes
import json
from unittest import mock

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.properties import CodeBlock
from dace.sdfg import nodes, symbol_repo
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SymbolResolver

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


def test_a_scope_is_saved_with_the_number_of_its_owner():
    """Edges, loops and entries are numbered as spcl/dace does; a branch, an owner here only, comes after them."""
    sdfg = loop_in_loop_sdfg()
    guard = ConditionalBlock("guard")
    sdfg.add_node(guard)
    guard.add_branch(CodeBlock("N > 1"), ControlFlowRegion("branch", sdfg=sdfg))
    saved = sdfg.to_json()["attributes"]["symbol_repo"]["scopes"]
    assert [scope["owner"] for scope in saved] == [0, 2, 3]
    assert [type(owner) for owner in symbol_repo.scope_owners(sdfg)] == [
        LoopRegion,
        dace.InterstateEdge,
        LoopRegion,
        nodes.MapEntry,
        ControlFlowRegion,
    ]


@pytest.mark.parametrize(
    "repository",
    [
        {"scopes": [{"owner": {"kind": "LOOP", "graph": [], "position": 0}, "types": {}}]},
        {"runtime_assumptions": []},
    ],
    ids=["scope", "runtime"],
)
def test_a_repository_of_an_older_version_is_refused_by_name(repository):
    saved = loop_in_loop_sdfg().to_json()
    saved["attributes"]["symbol_repo"].update(repository)
    with pytest.raises(ValueError, match=r"older dace-extended \(before 1.2.0\).*save it again"):
        dace.SDFG.from_json(saved)


def test_an_undefined_mapped_value_has_no_scale() -> None:
    """SymPy expands an undefined value without end, which hung the expansion of every library node under one."""
    undefined = symbolic.UndefinedSymbol()
    inner = dace.SDFG("undefined_scale_inner")
    for name in ("M", "K"):
        inner.add_symbol(name, dace.int64)
    state = dace.SDFG("undefined_scale").add_state(is_start_block=True)
    node = state.add_nested_sdfg(inner, {}, {}, symbol_mapping={"M": undefined, "K": "N"})
    with mock.patch.object(symbolic, "scale_of", autospec=True, side_effect=symbolic.scale_of) as asked:
        scales = symbol_repo.mapped_scales(node, frozenset({"N"}), frozenset({"N", str(undefined)}))
    assert [str(call.args[0]) for call in asked.call_args_list] == ["N"]
    assert scales == {"K": symbolic.Scale.SMALL}


def test_moving_scopes_walks_the_target_only_for_declared_scopes() -> None:
    """Inlining moves the scopes of the nested SDFG into its parent, whose every state the walk visits."""
    declaring, plain, parent = loop_in_loop_sdfg(), dace.SDFG("declares_no_scope"), dace.SDFG("parent")
    walk = symbol_repo.scope_owners
    with mock.patch.object(symbol_repo, "scope_owners", autospec=True, side_effect=walk) as walked:
        symbol_repo.move_scopes(plain, parent)
        assert walked.call_count == 0
        block = declaring.nodes()[0]
        declaring.remove_node(block)
        parent.add_node(block, is_start_block=True)
        symbol_repo.move_scopes(declaring, parent)
    assert not declaring.symbol_repo.scopes
    assert set(parent.symbol_repo.scopes) == set(scope_owners(parent))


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


# Reproducer: Fix the second round of symbol-registry review findings (88205a5616)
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
    sdfg.set_symbol_predicates("N", POSITIVE)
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


def test_call_checks_declared_premises():
    csdfg = declared_program("declared_checked_call").compile()
    A, B = np.arange(8, dtype=np.float64), np.zeros(8)
    csdfg(A=A, B=B, M=5, N=8)
    assert np.array_equal(B[:5], A[:5])
    with pytest.raises(ValueError, match=r"M <= N"):
        csdfg(A=A, B=B, M=9, N=8)
    with pytest.raises(ValueError, match=r"0 < N"):
        csdfg(A=np.zeros(0), B=np.zeros(0), M=0, N=0)


def test_init_refuses_values_that_break_declared_premises():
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
    test_scopes_round_trip_to_their_owners()
    test_a_scope_is_saved_with_the_number_of_its_owner()
    test_an_undefined_mapped_value_has_no_scale()
    test_moving_scopes_walks_the_target_only_for_declared_scopes()
    test_inner_scope_shadows_outer_after_round_trip()
    test_deepcopy_keys_scopes_by_the_copied_owners()
    test_nested_sdfg_round_trips_its_own_repo()
    test_scopes_of_removed_owners_are_ignored()
    test_edge_scopes_declare_no_facts()
    test_dynamic_map_range_round_trips()
    test_call_checks_declared_premises()
    test_init_refuses_values_that_break_declared_premises()
    test_divisibility_relations_require_integer_symbols()
    test_checked_scoped_data_fact_on_transient_validates_while_declared_refuses()
    test_removing_a_partner_container_drops_the_facts_naming_it()
    test_a_fact_missing_a_field_its_kind_needs_is_refused()
    test_every_fact_form_round_trips_and_an_unknown_kind_name_is_refused()
