# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Shared guard analysis facts for the conditionals family (ticket 17-A).

Covers the member test programs: MoveIfIntoLoop guards over loops and their loop-variant refusal
(tests/transformations/move_if_into_loop_test.py), SelectBranchMaps if/else maps and its unsafe refusals
(tests/passes/canonicalize/select_branch_maps_test.py), SelectSameElementStores chains and the lone-store refusal
(tests/canonicalize/select_same_element_stores_test.py), constant and dynamic guards (tests/passes/lift_trivial_if_test.py),
coexisting index guards (tests/canonicalize/canonicalize_coexisting_guards_test.py) and the split-merge guards
(tests/canonicalize/guarded_statement_split_merge_test.py).
"""

from typing import Any

import dace
from dace import SDFG, ControlFlowRegion
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.passes.canonicalize.guards import ArmKind, GuardFact, guard_facts
from dace.transformation.passes.canonicalize.select_branch_maps import SelectBranchMaps
from dace.transformation.passes.canonicalize.select_same_element_stores import SelectSameElementStores
from dace.transformation.passes.lift_trivial_if import LiftTrivialIf
from dace.transformation.passes.move_if_into_loop import MoveIfIntoLoop

N = dace.symbol("N")
M = dace.symbol("M")
NC = dace.symbol("NC")
K = dace.symbol("K")


@dace.program
def guarded_loop(a: dace.float64[N], b: dace.float64[N], c: dace.int32[1]):
    if c[0] > 0:
        for i in range(N):
            b[i] = a[i] + 1.0


@dace.program
def loop_var_in_cond(a: dace.float64[N], b: dace.float64[N]):
    for i in range(N):
        if i < 5:
            b[i] = a[i] + 1.0


@dace.program
def nested_guards(a: dace.float64[N], b: dace.float64[N], c: dace.int32[1], d: dace.float64[1]):
    if c[0] > 0:
        if d[0] * d[0] + 1.0 < 100.0:
            for i in range(N):
                b[i] = a[i] * 3.0 - 2.0


@dace.program
def limiter(a: dace.float64[N], b: dace.float64[N], out: dace.float64[N]):
    bl = a - b
    br = a + b
    if M == 5:
        for i in dace.map[0:N]:
            out[i] = bl[i] * br[i]
    else:
        for i in dace.map[0:N]:
            out[i] = 3.0 * abs(bl[i]) - br[i]


@dace.program
def divisor_guarded(a: dace.int64[N], b: dace.int64[N], out: dace.int64[N]):
    bl = a - b
    br = a + b
    if M == 5:
        for i in dace.map[0:N]:
            out[i] = bl[i] // br[i]
    else:
        for i in dace.map[0:N]:
            out[i] = bl[i] - br[i]


@dace.program
def lone_branches(a: dace.float64[N], out: dace.float64[N]):
    if M == 5:
        for i in dace.map[0:N]:
            out[i] = a[i] + 1.0
    else:
        for i in dace.map[0:N]:
            out[i] = a[i] - 1.0


@dace.program
def clip_chain(z: dace.float64[NC], dd: dace.float64[NC], dtime: dace.float64):
    for c in range(NC):
        vcfl = z[c] * dtime / dd[c]
        if vcfl < -0.85:
            z[c] = -0.85 * dd[c] / dtime
        elif vcfl > 0.85:
            z[c] = 0.85 * dd[c] / dtime


@dace.program
def guarded_store(z: dace.float64[NC], g: dace.bool_[NC]):
    for c in range(NC):
        if g[c]:
            z[c] = 1.0


@dace.program
def stride_pick(a: dace.float64[NC], b: dace.float64[NC], c: dace.float64[NC]):
    for i in dace.map[0:NC]:
        if (i % K) == 0:
            a[i] = b[i] * 2.0
        else:
            a[i] = c[i]


@dace.program
def two_guarded_nests(a: dace.float64[N, M], A: dace.float64[N, M], B: dace.float64[N, M]):
    for i in dace.map[0:N]:
        if i % 2 == 0:
            for j in dace.map[0:M]:
                A[i, j] = a[i, j] + 1.0
    for i in dace.map[0:N]:
        for j in dace.map[0:M]:
            if j % 3 == 0:
                B[i, j] = a[i, j] * 2.0


@dace.program
def guarded_independent(cond: dace.int32, a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in range(N):
        if cond > 0:
            b[i] = a[i] + 1.0
            c[i] = a[i] * 2.0


@dace.program
def guarded_index_dependent(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in range(N):
        if i % 2 == 0:
            b[i] = a[i] + 1.0
            c[i] = a[i] * 2.0


def facts_for(program: Any) -> tuple[dace.SDFG, list[GuardFact]]:
    """Build ``program`` with simplify and return the SDFG with its guard facts."""
    sdfg = program.to_sdfg(simplify=True)
    return sdfg, guard_facts(sdfg)


def fact_with_read(facts: list[GuardFact], name: str) -> GuardFact:
    """First fact reading ``name``."""
    for fact in facts:
        if name in fact.reads:
            return fact
    raise AssertionError(f"no fact reads {name}: {[fact.reads for fact in facts]}")


def const_sdfg(condition: str) -> SDFG:
    """One-state SDFG guarded by ``condition`` (covers lift_trivial_if_test.py shapes)."""
    sdfg = dace.SDFG("constguard")
    sdfg.add_array("A", [5], dace.float64)
    sdfg.add_array("B", [5], dace.float64)
    block = ConditionalBlock(label="cfb", sdfg=sdfg, parent=sdfg)
    sdfg.add_node(block, is_start_block=True)
    region = ControlFlowRegion(label="body", sdfg=sdfg, parent=block)
    block.add_branch(condition=CodeBlock(condition), branch=region)
    state = region.add_state(label="work")
    state.add_edge(state.add_read("A"), None, state.add_write("B"), None, dace.Memlet("A[0] -> B[0]"))
    return sdfg


def test_guard_over_loop_found() -> None:
    """MoveIfIntoLoop shape: a loop-invariant guard over one loop is one mixed-arm fact at the top."""
    sdfg, facts = facts_for(guarded_loop)
    assert len(facts) == 1
    fact = facts[0]
    assert len(fact.reads) > 0
    assert isinstance(fact.invariant_up_to, SDFG)
    assert fact.arms == (ArmKind.MIXED,)
    assert MoveIfIntoLoop().apply_pass(sdfg, {}) is not None


def test_loop_variant_guard_stays_inside() -> None:
    """MoveIfIntoLoop refusal: a guard reading the loop variable stays in the loop."""
    sdfg, facts = facts_for(loop_var_in_cond)
    assert len(facts) == 1
    fact = facts[0]
    assert "i" in fact.reads
    assert isinstance(fact.invariant_up_to, LoopRegion)
    assert MoveIfIntoLoop().apply_pass(sdfg, {}) is None


def test_nested_guards_found() -> None:
    """Nested single-branch guards: both facts found, the outer hoistable."""
    sdfg, facts = facts_for(nested_guards)
    assert len(facts) == 2
    assert isinstance(facts[0].invariant_up_to, SDFG)
    assert MoveIfIntoLoop().apply_pass(sdfg, {}) is not None


def test_branch_maps_are_maps_only() -> None:
    """SelectBranchMaps shape: an if/else of same-range maps is two maps-only arms at the top."""
    sdfg, facts = facts_for(limiter)
    assert len(facts) == 1
    fact = facts[0]
    assert "M" in fact.reads
    assert isinstance(fact.invariant_up_to, SDFG)
    assert fact.arms == (ArmKind.MAPS_ONLY, ArmKind.MAPS_ONLY)
    assert SelectBranchMaps().apply_pass(sdfg, {}) == 1


def test_unsafe_branch_still_found_but_member_refuses() -> None:
    """SelectBranchMaps refusal: the guard is found even when the rewrite must keep the branch."""
    sdfg, facts = facts_for(divisor_guarded)
    assert len(facts) == 1
    assert "M" in facts[0].reads
    assert SelectBranchMaps().apply_pass(sdfg, {}) is None


def test_branches_without_partner_stay_apart() -> None:
    """SelectBranchMaps refusal: maps-only arms without a fusion partner stay a branch."""
    sdfg, facts = facts_for(lone_branches)
    assert len(facts) == 1
    assert facts[0].arms == (ArmKind.MAPS_ONLY, ArmKind.MAPS_ONLY)
    assert SelectBranchMaps().apply_pass(sdfg, {}) is None


def test_clip_chain_has_one_element_arms() -> None:
    """SelectSameElementStores shape: the chain stores one element per arm."""
    sdfg, facts = facts_for(clip_chain)
    assert len(facts) >= 1
    kinds: list[ArmKind] = [kind for fact in facts for kind in fact.arms]
    assert ArmKind.ONE_ELEMENT in kinds
    assert SelectSameElementStores().apply_pass(sdfg, {}) == 1


def test_lone_store_found_but_member_refuses() -> None:
    """SelectSameElementStores refusal: a lone guarded store is found but left to masked lifts."""
    sdfg, facts = facts_for(guarded_store)
    assert len(facts) == 1
    assert facts[0].arms == (ArmKind.ONE_ELEMENT,)
    assert SelectSameElementStores().apply_pass(sdfg, {}) is None


def test_constant_guard_found_and_lifted() -> None:
    """LiftTrivialIf shape: a constant guard is found with empty reads and folds away."""
    sdfg = const_sdfg("1 == 1")
    facts = guard_facts(sdfg)
    assert len(facts) == 1
    assert facts[0].reads == ()
    assert isinstance(facts[0].invariant_up_to, SDFG)
    assert LiftTrivialIf().apply_pass(sdfg, {}) is not None


def test_dynamic_guard_found_but_kept() -> None:
    """LiftTrivialIf refusal: a dynamic data guard is found with its container read and kept."""
    sdfg = const_sdfg("A[0]")
    facts = guard_facts(sdfg)
    assert len(facts) == 1
    assert "A" in facts[0].reads
    assert LiftTrivialIf().apply_pass(sdfg, {}) is None


def test_map_index_guard_stays_in_map() -> None:
    """Index-dependent guard in a map: the fact names the map entry as its level."""
    sdfg, facts = facts_for(stride_pick)
    assert len(facts) == 1
    fact = facts[0]
    assert "i" in fact.reads
    assert isinstance(fact.invariant_up_to, nodes.MapEntry)
    assert ArmKind.ONE_ELEMENT in fact.arms


def test_coexisting_guards_both_found() -> None:
    """Coexisting guards: each index guard stays in its own map with its own granularity."""
    sdfg, facts = facts_for(two_guarded_nests)
    assert len(facts) == 2
    for fact in facts:
        assert isinstance(fact.invariant_up_to, nodes.MapEntry)
    kinds: list[ArmKind] = [kind for fact in facts for kind in fact.arms]
    assert ArmKind.MAPS_ONLY in kinds
    assert ArmKind.ONE_ELEMENT in kinds


def test_hoistable_and_index_guards_separated() -> None:
    """Split-merge shapes: a symbol guard hoists to the top, an index guard stays in the loop."""
    hoist_sdfg, hoist_facts = facts_for(guarded_independent)
    assert len(hoist_facts) == 1
    assert isinstance(hoist_facts[0].invariant_up_to, SDFG)
    index_sdfg, index_facts = facts_for(guarded_index_dependent)
    assert len(index_facts) == 1
    assert isinstance(index_facts[0].invariant_up_to, LoopRegion)
    assert hoist_sdfg is not None and index_sdfg is not None


if __name__ == "__main__":
    test_guard_over_loop_found()
    test_loop_variant_guard_stays_inside()
    test_nested_guards_found()
    test_branch_maps_are_maps_only()
    test_unsafe_branch_still_found_but_member_refuses()
    test_branches_without_partner_stay_apart()
    test_clip_chain_has_one_element_arms()
    test_lone_store_found_but_member_refuses()
    test_constant_guard_found_and_lifted()
    test_dynamic_guard_found_but_kept()
    test_map_index_guard_stays_in_map()
    test_coexisting_guards_both_found()
    test_hoistable_and_index_guards_separated()
