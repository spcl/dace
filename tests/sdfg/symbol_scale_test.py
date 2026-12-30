# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Small symbols: a relation bounds them by a literal of at most 64, so an axis of that size is too short to share out."""

import numpy as np
import pytest
import sympy

import dace
from dace import symbolic
from dace.symbolic import Relation, RelationKind
from dace.transformation.interstate import LoopToMap
from dace.transformation.passes.megakernel.grid_stride import is_small as grid_small

n1, n2, N = (symbolic.symbol(name) for name in ("n1", "n2", "N"))


def scaled_sdfg(name: str) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    for symbol in ("n1", "n2", "N"):
        sdfg.add_symbol(symbol, dace.int64)
    sdfg.add_premise("n1", dace.PremiseKind.SMALL)
    sdfg.add_premise("n2", dace.PremiseKind.SMALL)
    return sdfg


def test_a_literal_bound_of_at_most_64_makes_a_symbol_small():
    sdfg = scaled_sdfg("small_bounds")
    assert sdfg.facts().small == {"n1", "n2"}
    sdfg.add_symbol_relation("N < 65")
    assert sdfg.facts().small == {"n1", "n2"}
    sdfg.add_symbol_relation("N <= 64")
    assert sdfg.facts().small == {"n1", "n2", "N"}
    assert dace.SDFG.from_json(sdfg.to_json()).facts().small == {"n1", "n2", "N"}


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


def declared_program(name: str) -> dace.SDFG:
    """Copies ``A[0:M]`` to ``B`` and zeroes the rest of it, the caller having declared ``N`` positive and
    ``M <= N``."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.set_symbol_predicates("N", frozenset({symbolic.Predicate.POSITIVE}))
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


def test_call_checks_the_declared_premises():
    """What the caller declared is a precondition the proofs build on, so a call that breaks it is refused."""
    csdfg = declared_program("declared_checked_call").compile()
    A, B = np.arange(8, dtype=np.float64), np.zeros(8)
    csdfg(A=A, B=B, M=5, N=8)
    assert np.array_equal(B[:5], A[:5])
    with pytest.raises(ValueError, match=r"M <= N"):
        csdfg(A=A, B=B, M=9, N=8)
    with pytest.raises(ValueError, match=r"0 < N"):
        csdfg(A=np.zeros(0), B=np.zeros(0), M=0, N=0)


def test_the_call_refuses_a_small_symbol_that_is_not():
    sdfg = scaled_sdfg("small_refused")
    sdfg.add_array("A", ["n1 + N"], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "fill", {"i": "0:n1"}, {}, "a = 1.0", {"a": dace.Memlet("A[i]")}, external_edges=True
    )
    csdfg = sdfg.compile()
    csdfg(A=np.zeros(7), n1=3, n2=1, N=4)
    with pytest.raises(ValueError, match="n1 < 64"):
        csdfg(A=np.zeros(104), n1=100, n2=1, N=4)


def test_only_linear_sums_of_small_symbols_are_small():
    # Reproducer: a product of small symbols counts as small (KLEV * NPROMA)
    facts = scaled_sdfg("scale_algebra").facts()
    assert symbolic.is_small(2 * n1 + n2 - 3, facts)
    assert symbolic.is_small(sympy.Min(n1, 5), facts)
    assert not symbolic.is_small(n1 * n2, facts)
    assert not symbolic.is_small(n1**2, facts)
    assert not symbolic.is_small(n1 + N, facts)
    assert not symbolic.is_small(sympy.Integer(3), facts)
    assert not grid_small(n1 * n2, {"n1", "n2"})


@pytest.mark.parametrize(
    "value, iterator, small",
    [("n1", "i", True), ("n1 + 1", "i", True), ("2 * n1", "i", False), ("N", "i", False), ("n1", "n1", False)],
)
def test_a_nested_symbol_is_small_if_its_value_is(value: str, iterator: str, small: bool):
    # Reproducer (733ebff072): a map iterator named ``n1`` hides the small symbol, yet ``s`` mapped to it was small
    host = scaled_sdfg("small_nested")
    state = host.add_state(is_start_block=True)
    entry, exit_ = state.add_map("over", {iterator: "0:2 * N"})
    inner = dace.SDFG("small_nested_inner")
    inner.add_symbol("s", dace.int64)
    inner.add_state(is_start_block=True)
    node = state.add_nested_sdfg(inner, {}, {}, symbol_mapping={"s": value})
    state.add_nedge(entry, node, dace.Memlet())
    state.add_nedge(node, exit_, dace.Memlet())
    assert ("s" in inner.facts().small) is small
    assert ("s" in inner.start_block.facts_at().small) is small


if __name__ == "__main__":
    test_a_literal_bound_of_at_most_64_makes_a_symbol_small()
    test_loop_over_small_symbols_maps_unless_asked_to_stay_sequential()
    test_loop_over_a_default_symbol_becomes_a_map()
    test_call_checks_the_declared_premises()
    test_the_call_refuses_a_small_symbol_that_is_not()
    test_only_linear_sums_of_small_symbols_are_small()
    test_a_nested_symbol_is_small_if_its_value_is("n1", "i", True)
    test_a_nested_symbol_is_small_if_its_value_is("n1 + 1", "i", True)
    test_a_nested_symbol_is_small_if_its_value_is("2 * n1", "i", False)
    test_a_nested_symbol_is_small_if_its_value_is("N", "i", False)
    test_a_nested_symbol_is_small_if_its_value_is("n1", "n1", False)
