# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Declared nested-SDFG assumptions are hoisted only where the nesting is reached on every call; the orders nested
proofs took from the scales always are."""

import dace
from dace.sdfg import symbol_repo

k = dace.symbolic.symbol("k")
N = dace.symbolic.symbol("N")


def assumed_nest(label: str) -> dace.SDFG:
    inner = dace.SDFG(label + "_inner")
    inner.add_symbol("k", dace.int64, predicates=frozenset({dace.symbolic.Predicate.POSITIVE}))
    inner.add_symbol("N", dace.int64)
    inner.add_state(is_start_block=True)
    inner.symbol_repo.runtime_assumptions.add(dace.symbolic.Relation(dace.symbolic.RelationKind.LT, k, N))
    return inner


def host_sdfg(label: str) -> dace.SDFG:
    sdfg = dace.SDFG(label)
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", ["k", "N"], dace.float64)
    return sdfg


def add_nest(state: dace.SDFGState, label: str) -> None:
    state.add_nested_sdfg(assumed_nest(label), {}, {}, symbol_mapping={"k": "k", "N": "N"})


def test_zero_trip_loop_hoists_only_scale_orders():
    """A loop over a free bound may run zero times, so its body's declared assumptions are not the caller's."""
    host = host_sdfg("reach_zero_trip")
    loop = dace.sdfg.state.LoopRegion("maybe_zero", "i < N", "i", "i = 0", "i = i + 1")
    host.add_node(loop, is_start_block=True)
    add_nest(loop.add_state("body", is_start_block=True), "zero_trip")
    assert symbol_repo.declared_assumptions(host) == []
    # Changed with the hoisting rule: an order a proof in the body took is checked, or nothing checks it
    assert symbol_repo.runtime_assumptions(host) == [dace.symbolic.Relation(dace.symbolic.RelationKind.LT, k, N)]
    assert symbol_repo.program_assumptions(host) == [dace.symbolic.Relation(dace.symbolic.RelationKind.LT, k, N)]


def test_proven_nonempty_loop_still_hoists():
    """A loop with a proven first iteration is reached, so its body's assumptions still apply."""
    host = host_sdfg("reach_one_trip")
    loop = dace.sdfg.state.LoopRegion("one_trip", "i < 5", "i", "i = 0", "i = i + 1")
    host.add_node(loop, is_start_block=True)
    add_nest(loop.add_state("body", is_start_block=True), "one_trip")
    assert dace.symbolic.Relation(dace.symbolic.RelationKind.LT, 0, k) in symbol_repo.declared_assumptions(host)
    assert dace.symbolic.Relation(dace.symbolic.RelationKind.LT, k, N) in symbol_repo.runtime_assumptions(host)


def test_conditional_branch_hoists_only_scale_orders():
    """An arm the call may skip contributes no declared assumption to the program."""
    host = host_sdfg("reach_conditional")
    block = dace.sdfg.state.ConditionalBlock("cond")
    host.add_node(block, is_start_block=True)
    branch = dace.sdfg.state.ControlFlowRegion("branch")
    block.add_branch(dace.properties.CodeBlock("k > 0"), branch)
    add_nest(branch.add_state("body", is_start_block=True), "conditional")
    assert symbol_repo.declared_assumptions(host) == []
    assert symbol_repo.runtime_assumptions(host) == [dace.symbolic.Relation(dace.symbolic.RelationKind.LT, k, N)]


def test_undeclared_nested_relation_raises():
    """A nested proof relying on a symbol the caller does not declare is refused, not dropped."""
    inner = dace.SDFG("undeclared_inner")
    inner.add_symbol("k", dace.int64)
    inner.add_symbol("N", dace.int64)
    inner.add_state(is_start_block=True)
    inner.symbol_repo.runtime_assumptions.add(dace.symbolic.Relation(dace.symbolic.RelationKind.LT, k, N))
    outer = dace.SDFG("undeclared_outer")
    outer.add_symbol("N", dace.int64)
    state = outer.add_state(is_start_block=True)
    state.add_nested_sdfg(inner, {}, {}, symbol_mapping={"k": "k", "N": "N"})
    for collect in (symbol_repo.runtime_assumptions, symbol_repo.program_assumptions):
        try:
            collect(outer)
        except dace.sdfg.validation.InvalidSDFGError as error:
            message = str(error)
        else:
            raise AssertionError("undeclared nested relation was dropped silently")
        assert "k < N" in message
        assert "undeclared_inner" in message


if __name__ == "__main__":
    test_zero_trip_loop_hoists_only_scale_orders()
    test_proven_nonempty_loop_still_hoists()
    test_conditional_branch_hoists_only_scale_orders()
    test_undeclared_nested_relation_raises()
