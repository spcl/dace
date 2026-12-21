# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""SMALL symbols: much smaller than every default symbol (``<<``, which implies ``<``), with each order a proof takes
from the scales checked when the program is called."""

import numpy as np
import pytest
import sympy

import dace
from dace import symbolic
from dace.sdfg import symbol_repo
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, SymbolResolver
from dace.symbolic import Relation, RelationKind, Scale, Truth
from dace.transformation.interstate import LoopToMap
from dace.transformation.passes.megakernel.grid_stride import is_small as grid_small

n1, n2, N = (symbolic.symbol(name) for name in ("n1", "n2", "N"))


def scaled_sdfg(name: str) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("n1", dace.int64, scale=Scale.SMALL)
    sdfg.add_symbol("n2", dace.int64, scale=Scale.SMALL)
    sdfg.add_symbol("N", dace.int64)
    return sdfg


def test_small_symbols_are_much_less_than_default_ones():
    sdfg = scaled_sdfg("scale_orders")
    facts = sdfg.facts()
    assert symbolic.ask(Relation(RelationKind.LT, n1 + n2, N), facts) is Truth.TRUE
    assert symbolic.ask(Relation(RelationKind.MUCH_LT, n1, N - 1), facts) is Truth.TRUE
    assert symbolic.ask(Relation(RelationKind.LE, N, n1), facts) is Truth.FALSE
    # ``10 - N`` shrinks as N grows, and nonlinear products/powers are not scale-ordered
    assert symbolic.ask(Relation(RelationKind.LT, n1, 10 - N), facts) is Truth.UNKNOWN
    assert symbolic.ask(Relation(RelationKind.LT, n1**2, N), facts) is Truth.UNKNOWN
    assert symbolic.ask(Relation(RelationKind.LT, 2**n1, N), facts) is Truth.UNKNOWN
    assert symbolic.ask(Relation(RelationKind.LT, n1, N * n2), facts) is Truth.UNKNOWN
    assert list(sdfg.symbol_repo.runtime_assumptions) == [
        Relation(RelationKind.LT, n1 + n2, N),
        Relation(RelationKind.LT, n1, N - 1),
        Relation(RelationKind.LT, n1, N),
    ]


def test_scales_prove_nothing_without_a_place_to_record():
    """Facts that are not an SDFG's carry no scales, so no order is taken from them unchecked."""
    assert symbolic.ask(Relation(RelationKind.LT, n1 + n2, N), symbolic.Facts.none()) is Truth.UNKNOWN


def test_scales_and_assumptions_survive_serialization():
    sdfg = scaled_sdfg("scale_json")
    symbolic.ask(Relation(RelationKind.LT, n1 + n2, N), sdfg.facts())
    loaded = dace.SDFG.from_json(sdfg.to_json())
    assert list(loaded.symbol_repo.small) == ["n1", "n2"]
    assert list(loaded.symbol_repo.runtime_assumptions) == [Relation(RelationKind.LT, n1 + n2, N)]


def test_a_symbol_declared_small_in_the_program():
    k = dace.symbol("k", dace.int64, small=True)

    @dace.program
    def small_declared(A: dace.float64[k]):
        A[:] = 1.0

    assert list(small_declared.to_sdfg().symbol_repo.small) == ["k"]


def loop_over(extent: str) -> tuple[dace.SDFG, dace.sdfg.state.LoopRegion]:
    sdfg = scaled_sdfg(f"scale_loop_{extent.replace(' ', '').replace('+', '_')}")
    sdfg.add_array("A", ["N"], dace.float64)
    loop = dace.sdfg.state.LoopRegion("loop", f"i < {extent}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("one", {}, {"o"}, "o = 1.0")
    body.add_edge(tasklet, "o", body.add_write("A"), None, dace.Memlet("A[i]"))
    return sdfg, loop


def test_loop_over_small_symbols_maps_unless_asked_to_stay_sequential():
    sdfg, loop = loop_over("n1 + n2")
    assert LoopToMap.can_be_applied_to(sdfg, loop=loop)
    assert not LoopToMap.can_be_applied_to(sdfg, options={"keep_small_loops_sequential": True}, loop=loop)


def test_loop_over_a_default_symbol_becomes_a_map():
    sdfg, loop = loop_over("N")
    assert LoopToMap.can_be_applied_to(sdfg, loop=loop)


def checked_program(name: str) -> dace.SDFG:
    """Copies ``A[0:n1 + n2]`` to ``B``, with the order ``n1 + n2 < N`` taken from the scales, as a proof would."""
    sdfg = scaled_sdfg(name)
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_array("B", ["N"], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "copy",
        {"i": "0:n1 + n2"},
        {"a": dace.Memlet("A[i]")},
        "b = a",
        {"b": dace.Memlet("B[i]")},
        external_edges=True,
    )
    assert symbolic.ask(Relation(RelationKind.LT, n1 + n2, N), sdfg.facts()) is Truth.TRUE
    return sdfg


def test_call_checks_the_assumed_orders():
    csdfg = checked_program("scale_checked_call").compile()
    A, B = np.arange(20, dtype=np.float64), np.zeros(20)
    csdfg(A=A, B=B, n1=3, n2=4, N=20)
    assert np.array_equal(B[:7], A[:7])
    # n1 + n2 = 16 is not below N = 10
    A, B = np.arange(10, dtype=np.float64), np.zeros(10)
    with pytest.raises(ValueError, match=r"n1 \+ n2 < N"):
        csdfg(A=A, B=B, n1=8, n2=8, N=10)
    csdfg2 = checked_program("scale_checked_initialize").compile()
    with pytest.raises(ValueError, match=r"n1 \+ n2 < N"):
        csdfg2.initialize(A=A, B=B, n1=8, n2=8, N=10)


def test_init_refuses_values_that_break_an_assumed_order():
    """A caller outside Python, such as a Fortran binding, gets a null handle from ``__dace_init``."""
    import ctypes

    sdfg = checked_program("scale_checked_init")
    csdfg = sdfg.compile()
    init = csdfg._lib.get_symbol(f"__dace_init_{sdfg.name}", restype=ctypes.c_void_p)
    # The init parameters are the free symbols, sorted by name
    assert init(ctypes.c_longlong(10), ctypes.c_longlong(8), ctypes.c_longlong(8)) is None


def test_a_cached_proof_records_its_assumption_in_every_sdfg():
    """Equal facts share cached proofs, but each SDFG still records the order its result relies on."""
    first, second = scaled_sdfg("scale_cache_first"), scaled_sdfg("scale_cache_second")
    for sdfg in (first, second):
        assert symbolic.simplify(sympy.Max(n1, N), sdfg.facts()) == N
        assert Relation(RelationKind.LT, n1, N) in sdfg.symbol_repo.runtime_assumptions
    facts = first.facts()
    unrecorded = symbolic.Facts(facts.relations, facts.integers, facts.small, facts.parameters)
    assert symbolic.simplify(sympy.Max(n1, N), unrecorded) == sympy.Max(n1, N)


def test_a_scale_disproof_is_not_recorded_by_a_true_only_query():
    """``provably_le`` acts on TRUE alone, so an order that only disproves its query is not checked at run time."""
    sdfg = scaled_sdfg("scale_disproof")
    assert not symbolic.provably_le(N, n1, sdfg.facts())
    assert list(sdfg.symbol_repo.runtime_assumptions) == []
    assert symbolic.provably_le(n1, N, sdfg.facts())
    assert list(sdfg.symbol_repo.runtime_assumptions) == [Relation(RelationKind.LT, n1, N)]


def declared_program(name: str) -> dace.SDFG:
    """Copies ``A[0:M]`` to ``B`` and zeroes the rest of it, the caller having declared ``N`` positive and
    ``M <= N``."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.set_symbol_assumptions("N", frozenset({symbolic.Predicate.POSITIVE}))
    sdfg.add_symbol_relation(Relation(RelationKind.LE, symbolic.symbol("M"), symbolic.symbol("N")))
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


def test_call_checks_the_declared_assumptions():
    """What the caller declared is a precondition the proofs build on, so a call that breaks it is refused."""
    csdfg = declared_program("declared_checked_call").compile()
    A, B = np.arange(8, dtype=np.float64), np.zeros(8)
    csdfg(A=A, B=B, M=5, N=8)
    assert np.array_equal(B[:5], A[:5])
    with pytest.raises(ValueError, match=r"M <= N"):
        csdfg(A=A, B=B, M=9, N=8)
    with pytest.raises(ValueError, match=r"0 < N"):
        csdfg(A=np.zeros(0), B=np.zeros(0), M=0, N=0)


def test_only_linear_sums_of_small_symbols_are_small():
    # Reproducer: a product of SMALL symbols counts as SMALL (``is_small``) and a nonlinear SMALL rest beside a
    # DEFAULT term is taken as much smaller, so ``n1 < N - n1**2`` is assumed and rejects KLEV = 137, NPROMA = 10000.
    sdfg = scaled_sdfg("scale_algebra")
    facts = sdfg.facts()
    assert symbolic.is_small(2 * n1 + n2 - 3, facts)
    assert symbolic.is_small(sympy.Min(n1, 5), facts)
    assert not symbolic.is_small(n1 * n2, facts)
    assert not symbolic.is_small(n1**2, facts)
    assert not symbolic.is_small(sympy.Integer(3), facts)
    assert not grid_small(n1 * n2, {"n1", "n2"})
    assert symbolic.ask(Relation(RelationKind.LT, n1, N - n1**2), facts) is Truth.UNKNOWN
    assert symbolic.ask(Relation(RelationKind.LT, n1, N - n2), facts) is Truth.TRUE
    assert list(sdfg.symbol_repo.runtime_assumptions) == [Relation(RelationKind.LT, n1, N - n2)]


def test_much_less_by_scales_and_by_declared_orders():
    # Reproducer: ``N << n1`` is not refuted by the scales, and ``a << b`` with ``b <= c`` does not give ``a << c``.
    sdfg = scaled_sdfg("scale_much_less")
    assert symbolic.ask(Relation(RelationKind.MUCH_LT, N, n1), sdfg.facts()) is Truth.FALSE
    assert list(sdfg.symbol_repo.runtime_assumptions) == [Relation(RelationKind.LT, n1, N)]
    a, b, c = (symbolic.symbol(name) for name in "abc")
    declared = symbolic.Facts([Relation(RelationKind.MUCH_LT, a, b), Relation(RelationKind.LE, b, c)], frozenset("abc"))
    assert symbolic.ask(Relation(RelationKind.MUCH_LT, a, c), declared) is Truth.TRUE
    assert symbolic.ask(Relation(RelationKind.MUCH_LT, a, c + 1), declared) is Truth.TRUE
    assert symbolic.ask(Relation(RelationKind.MUCH_LT, a, c - 1), declared) is Truth.UNKNOWN


def test_a_small_symbol_merged_into_a_default_one_leaves_it_default():
    # Reproducer: renaming ``n1`` to the declared ``N`` makes ``N`` SMALL.
    sdfg = scaled_sdfg("scale_merge")
    sdfg.replace_dict({"n1": "N"})
    assert list(sdfg.symbol_repo.small) == ["n2"]


def test_adding_a_symbol_again_with_another_scale_raises():
    # Reproducer: re-adding ``n1`` as DEFAULT keeps it SMALL, re-adding ``N`` as SMALL makes it SMALL, and a symbol
    # object drops an explicit scale, all silently.
    sdfg = scaled_sdfg("scale_readd")
    sdfg.add_symbol("n1", dace.int64)
    sdfg.add_symbol("n1", dace.int64, scale=Scale.SMALL)
    with pytest.raises(symbolic.InconsistentAssumptionsError):
        sdfg.add_symbol("n1", dace.int64, scale=Scale.DEFAULT)
    with pytest.raises(symbolic.InconsistentAssumptionsError):
        sdfg.add_symbol("N", dace.int64, scale=Scale.SMALL)
    with pytest.raises(ValueError, match="scale"):
        sdfg.add_symbol(symbolic.symbol("k", dace.int64), scale=Scale.SMALL)
    assert list(sdfg.symbol_repo.small) == ["n1", "n2"]


s, n = symbolic.symbol("s"), symbolic.symbol("n")


def nested_host(name: str, mapping: dict[str, str], copies: int = 1, guarded: bool = False):
    """``N`` DEFAULT, ``n1``, ``n2`` SMALL, calling ``copies`` empty nested SDFGs over ``s``, ``n`` through ``mapping``,
    under ``if N > 3`` when ``guarded``."""
    host = scaled_sdfg(name)
    if guarded:
        block = ConditionalBlock("guard")
        host.add_node(block, is_start_block=True)
        branch = ControlFlowRegion("branch", sdfg=host)
        block.add_branch(dace.properties.CodeBlock("N > 3"), branch)
        state = branch.add_state("call", is_start_block=True)
    else:
        state = host.add_state("call", is_start_block=True)
    nests = []
    for index in range(copies):
        inner = dace.SDFG(f"{name}_inner{index}")
        inner.add_symbol("s", dace.int64)
        inner.add_symbol("n", dace.int64)
        inner.add_state(is_start_block=True)
        nests.append(state.add_nested_sdfg(inner, {}, {}, symbol_mapping=mapping).sdfg)
    return host, nests


def test_a_nested_symbol_has_the_scale_of_its_mapped_value():
    # Reproducer: ``s`` mapped to ``n1 * n1`` is SMALL inside, so ``n1**2 < N`` is assumed.
    host, (inner,) = nested_host("scale_nested_product", {"s": "n1 * n1", "n": "N"})
    assert symbolic.ask(Relation(RelationKind.LT, s, n), SymbolResolver().facts_at(inner.start_block)) is Truth.UNKNOWN
    assert symbolic.ask(Relation(RelationKind.LT, s, n), inner.facts()) is Truth.UNKNOWN
    host, (inner,) = nested_host("scale_nested_sum", {"s": "n1 + n2", "n": "2 * N"})
    for facts in (SymbolResolver().facts_at(inner.start_block), inner.facts()):
        assert symbolic.ask(Relation(RelationKind.LT, s, n), facts) is Truth.TRUE
    assert symbol_repo.program_assumptions(host) == [Relation(RelationKind.LT, n1 + n2, 2 * N)]


def test_a_nested_small_declaration_yields_to_the_mapped_scale():
    # Reproducer: ``s`` declared SMALL inside but mapped to the DEFAULT ``N`` is taken much smaller than ``n``,
    # mapped to ``N - 1``, so ``N < N - 1`` is assumed and every call is refused.
    host, (inner,) = nested_host("scale_nested_declared", {"s": "N", "n": "N - 1"})
    inner.set_symbol_scale("s", Scale.SMALL)
    assert symbolic.ask(Relation(RelationKind.LT, s, n), inner.facts()) is Truth.UNKNOWN
    assert symbol_repo.program_assumptions(host) == []


def test_a_nested_symbol_mapped_to_an_iterator_takes_no_scale_order():
    # Reproducer: the nested SDFG's own facts take ``s < n`` with ``n`` an outer map iterator, which no entry check
    # can read, and code generation fails.
    host = scaled_sdfg("scale_nested_iterator")
    state = host.add_state(is_start_block=True)
    entry, exit_ = state.add_map("over", {"i": "0:N"})
    inner = dace.SDFG("scale_nested_iterator_inner")
    inner.add_symbol("s", dace.int64, scale=Scale.SMALL)
    inner.add_symbol("n", dace.int64)
    inner.add_state(is_start_block=True)
    node = state.add_nested_sdfg(inner, {}, {}, symbol_mapping={"s": "n1", "n": "i"})
    state.add_nedge(entry, node, dace.Memlet())
    state.add_nedge(node, exit_, dace.Memlet())
    assert symbolic.ask(Relation(RelationKind.LT, s, n), inner.facts()) is Truth.UNKNOWN
    assert symbol_repo.program_assumptions(host) == []


def test_a_nested_symbol_mapped_to_a_shadowing_iterator_takes_no_scale_order():
    # Reproducer (733ebff072): a map iterator named ``n1`` shadows the SMALL parameter, yet ``s`` mapped to it is SMALL inside, so
    # ``s < n`` is taken and checked on entry against the parameter ``n1``, not the iterator.
    host = scaled_sdfg("scale_nested_shadow")
    state = host.add_state(is_start_block=True)
    entry, exit_ = state.add_map("over", {"n1": "0:2 * N"})
    inner = dace.SDFG("scale_nested_shadow_inner")
    inner.add_symbol("s", dace.int64)
    inner.add_symbol("n", dace.int64)
    inner.add_state(is_start_block=True)
    node = state.add_nested_sdfg(inner, {}, {}, symbol_mapping={"s": "n1", "n": "N"})
    state.add_nedge(entry, node, dace.Memlet())
    state.add_nedge(node, exit_, dace.Memlet())
    for facts in (SymbolResolver().facts_at(inner.start_block), inner.facts()):
        assert symbolic.ask(Relation(RelationKind.LT, s, n), facts) is Truth.UNKNOWN
    assert symbol_repo.program_assumptions(host) == []


def test_sibling_nested_sdfgs_record_their_own_orders():
    # Reproducer: two nests with equal facts share one interned ``Facts``, so the second one's order is recorded in
    # the first one's assumptions, and is lost with it.
    host, (first, second) = nested_host("scale_siblings", {"s": "n1", "n": "N"}, copies=2)
    resolver = SymbolResolver()
    resolver.facts_at(first.start_block)
    assert symbolic.ask(Relation(RelationKind.LT, s, n), resolver.facts_at(second.start_block)) is Truth.TRUE
    assert list(first.symbol_repo.runtime_assumptions) == []
    assert list(second.symbol_repo.runtime_assumptions) == [Relation(RelationKind.LT, s, n)]


def test_an_order_taken_in_a_guarded_nest_is_checked_on_entry():
    # Reproducer: a nest under a condition is not reached on every call, so the order its proof took is dropped and
    # never checked.
    host, (inner,) = nested_host("scale_guarded", {"s": "n1", "n": "N"}, guarded=True)
    assert symbolic.ask(Relation(RelationKind.LT, s, n), SymbolResolver().facts_at(inner.start_block)) is Truth.TRUE
    assert symbol_repo.program_assumptions(host) == [Relation(RelationKind.LT, n1, N)]


if __name__ == "__main__":
    test_small_symbols_are_much_less_than_default_ones()
    test_scales_prove_nothing_without_a_place_to_record()
    test_scales_and_assumptions_survive_serialization()
    test_a_symbol_declared_small_in_the_program()
    test_loop_over_small_symbols_maps_unless_asked_to_stay_sequential()
    test_loop_over_a_default_symbol_becomes_a_map()
    test_call_checks_the_assumed_orders()
    test_init_refuses_values_that_break_an_assumed_order()
    test_a_cached_proof_records_its_assumption_in_every_sdfg()
    test_a_scale_disproof_is_not_recorded_by_a_true_only_query()
    test_call_checks_the_declared_assumptions()
    test_only_linear_sums_of_small_symbols_are_small()
    test_much_less_by_scales_and_by_declared_orders()
    test_a_small_symbol_merged_into_a_default_one_leaves_it_default()
    test_adding_a_symbol_again_with_another_scale_raises()
    test_a_nested_symbol_has_the_scale_of_its_mapped_value()
    test_a_nested_small_declaration_yields_to_the_mapped_scale()
    test_a_nested_symbol_mapped_to_an_iterator_takes_no_scale_order()
    test_a_nested_symbol_mapped_to_a_shadowing_iterator_takes_no_scale_order()
    test_sibling_nested_sdfgs_record_their_own_orders()
    test_an_order_taken_in_a_guarded_nest_is_checked_on_entry()
