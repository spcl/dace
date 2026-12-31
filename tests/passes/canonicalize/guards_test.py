# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared guard analysis facts for the conditionals family (ticket 17-A).

Covers the member test programs: MoveIfIntoLoop guards over loops and their loop-variant refusal
(tests/transformations/move_if_into_loop_test.py), SelectBranchMaps if/else maps and its unsafe refusals
(tests/passes/canonicalize/select_branch_maps_test.py), SelectSameElementStores chains and the lone-store refusal
(tests/canonicalize/select_same_element_stores_test.py), constant and dynamic guards (tests/passes/lift_trivial_if_test.py),
coexisting index guards (tests/canonicalize/canonicalize_coexisting_guards_test.py) and the split-merge guards
(tests/canonicalize/guarded_statement_split_merge_test.py). The branch-map selection and the any-chain splice of
``NormalizeGuards`` rows 3-4 are covered directly at the end.
"""

import warnings
from typing import Any

import numpy as np
import pytest

import dace
from dace import SDFG, ControlFlowRegion, InterstateEdge
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.passes.canonicalize.guard_values import scalar_loads
from dace.transformation.passes.canonicalize.guards import (
    ArmKind,
    GuardFact,
    NormalizeGuards,
    condition_reads,
    distribute_guard,
    guard_facts,
    guarded_chains,
    move_guard_match,
    split_off_first_map,
)
from dace.transformation.passes.canonicalize.pipeline import maximal_fusion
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


@dace.program
def map_symbol_guard(a: dace.float64[N], b: dace.float64[N], flag: dace.int32):
    for i in dace.map[0:N]:
        if flag > 0:
            b[i] = a[i] + 1.0


@dace.program
def guarded_with_producer(a: dace.float64[N], b: dace.float64[N], out: dace.float64[N]):
    tmp = a + b
    if M == 5:
        for i in dace.map[0:N]:
            out[i] = tmp[i] * 2.0


@dace.program
def consecutive_guards(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    if M == 5:
        b[:] = a[:] + 1.0
    if M == 5:
        c[:] = b[:] + 2.0


def facts_for(program: Any) -> tuple[dace.SDFG, list[GuardFact]]:
    """Build ``program`` with simplify and return the SDFG with its guard facts."""
    sdfg = program.to_sdfg(simplify=True)
    return sdfg, guard_facts(sdfg)


def all_guards(sdfg: SDFG) -> list[ConditionalBlock]:
    """Every conditional block of ``sdfg``, nested SDFGs included, in deterministic order."""
    return [block for block in sdfg.all_control_flow_blocks(recursive=True) if isinstance(block, ConditionalBlock)]


def sole_guard_reads(sdfg: SDFG) -> tuple[str, ...]:
    """The names the first condition of the only guard of ``sdfg`` reads."""
    (block,) = all_guards(sdfg)
    condition = block.branches[0][0]
    assert condition is not None
    return condition_reads(block.sdfg, condition)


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
    assert len(sole_guard_reads(sdfg)) > 0
    assert isinstance(fact.invariant_up_to, SDFG)
    assert fact.arms == (ArmKind.MIXED,)
    assert MoveIfIntoLoop().apply_pass(sdfg, {}) is not None


def test_loop_variant_guard_stays_inside() -> None:
    """MoveIfIntoLoop refusal: a guard reading the loop variable stays in the loop."""
    sdfg, facts = facts_for(loop_var_in_cond)
    assert len(facts) == 1
    fact = facts[0]
    assert "i" in sole_guard_reads(sdfg)
    assert isinstance(fact.invariant_up_to, LoopRegion)
    assert MoveIfIntoLoop().apply_pass(sdfg, {}) is None


def test_nested_guards_found() -> None:
    """Nested single-branch guards: both facts found, the outer hoistable."""
    sdfg, facts = facts_for(nested_guards)
    assert len(facts) == 2
    assert isinstance(facts[0].invariant_up_to, SDFG)
    assert MoveIfIntoLoop().apply_pass(sdfg, {}) is not None


def test_branch_maps_are_maps_only() -> None:
    """Row 4 maps-only shape: an if/else of same-range maps is two maps-only arms at the top."""
    sdfg, facts = facts_for(limiter)
    assert len(facts) == 1
    fact = facts[0]
    assert "M" in sole_guard_reads(sdfg)
    assert isinstance(fact.invariant_up_to, SDFG)
    assert fact.arms == (ArmKind.MAPS_ONLY, ArmKind.MAPS_ONLY)
    assert NormalizeGuards().merge_guards(sdfg) == 1


def test_unsafe_branch_still_found_but_member_refuses() -> None:
    """Row 5 refusal: the guard is found even when the rewrite must keep the branch."""
    sdfg, facts = facts_for(divisor_guarded)
    assert len(facts) == 1
    assert "M" in sole_guard_reads(sdfg)
    assert NormalizeGuards().apply_pass(sdfg, {}) is None


def test_branches_without_partner_stay_apart() -> None:
    """Row 5 refusal: maps-only arms without a fusion partner stay a branch."""
    sdfg, facts = facts_for(lone_branches)
    assert len(facts) == 1
    assert facts[0].arms == (ArmKind.MAPS_ONLY, ArmKind.MAPS_ONLY)
    assert NormalizeGuards().apply_pass(sdfg, {}) is None
    assert len(all_guards(sdfg)) == 1


def test_clip_chain_has_one_element_arms() -> None:
    """Row 5 one-element shape: the chain stores one element per arm."""
    sdfg, facts = facts_for(clip_chain)
    assert len(facts) >= 1
    kinds: list[ArmKind] = [kind for fact in facts for kind in fact.arms]
    assert ArmKind.ONE_ELEMENT in kinds
    assert NormalizeGuards().if_convert(sdfg) == 1


def test_lone_store_found_but_member_refuses() -> None:
    """Row 5 refusal: a lone guarded store is found but left to masked lifts."""
    sdfg, facts = facts_for(guarded_store)
    assert len(facts) == 1
    assert facts[0].arms == (ArmKind.ONE_ELEMENT,)
    assert NormalizeGuards().apply_pass(sdfg, {}) is None


def test_constant_guard_found_and_lifted() -> None:
    """LiftTrivialIf shape: a constant guard is found with empty reads and folds away."""
    sdfg = const_sdfg("1 == 1")
    facts = guard_facts(sdfg)
    assert len(facts) == 1
    assert sole_guard_reads(sdfg) == ()
    assert isinstance(facts[0].invariant_up_to, SDFG)
    assert NormalizeGuards().apply_pass(sdfg, {}) is not None


def test_dynamic_guard_found_but_kept() -> None:
    """LiftTrivialIf refusal: a dynamic data guard is found with its container read and kept."""
    sdfg = const_sdfg("A[0]")
    facts = guard_facts(sdfg)
    assert len(facts) == 1
    assert "A" in sole_guard_reads(sdfg)
    assert NormalizeGuards().apply_pass(sdfg, {}) is None


def test_map_index_guard_stays_in_map() -> None:
    """Index-dependent guard in a map: the fact names the map entry as its level."""
    sdfg, facts = facts_for(stride_pick)
    assert len(facts) == 1
    fact = facts[0]
    assert "i" in sole_guard_reads(sdfg)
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


def test_stores_only_arm_found() -> None:
    """Stores-only row: a symbol-guarded pair of writes is one stores-only arm at the top."""
    sdfg, facts = facts_for(guarded_independent)
    assert len(facts) == 1
    assert facts[0].arms == (ArmKind.STORES_ONLY,)
    assert NormalizeGuards().apply_pass(sdfg, {}) is None


def test_unparseable_condition_is_opaque() -> None:
    """Unparseable guard: its names are still read, it is never constant, and it is kept."""
    sdfg = const_sdfg("a @ b")
    facts = guard_facts(sdfg)
    assert len(facts) == 1
    assert len(sole_guard_reads(sdfg)) > 0
    assert NormalizeGuards().apply_pass(sdfg, {}) is None
    assert len(all_guards(sdfg)) == 1


def test_normalize_folds_constant_guard() -> None:
    """Row 1: a constant guard is gone after the joint fixpoint."""
    sdfg = const_sdfg("1 == 1")
    assert NormalizeGuards().apply_pass(sdfg, {}) is not None
    assert not all_guards(sdfg)


def test_normalize_keeps_dynamic_guard() -> None:
    """Row 1 refusal: a data guard reads its container and is kept."""
    sdfg = const_sdfg("A[0]")
    assert NormalizeGuards().apply_pass(sdfg, {}) is None
    assert len(all_guards(sdfg)) == 1


def test_normalize_hoists_map_invariant_guard() -> None:
    """Row 2: a symbol guard nested in a map hoists above it."""
    sdfg = map_symbol_guard.to_sdfg(simplify=True)
    assert NormalizeGuards().apply_pass(sdfg, {}) is not None
    guards = all_guards(sdfg)
    assert len(guards) == 1
    assert guards[0].parent_graph is sdfg


# Reproducer: Tactics item 14 (see test_distribute_leaves_a_guard_over_sole_maps_to_the_hoist). Row 3 used to sink
# this guard into its map and row 2 hoisted it straight back, a round trip that only re-nested the map body.
def test_normalize_leaves_a_guard_around_its_sole_map_in_place() -> None:
    """Rows 2 and 3 together: a guard around the sole map of its state is row 2's form, so nothing moves it."""
    sdfg = guarded_with_producer.to_sdfg(simplify=True)
    assert len(all_guards(sdfg)) == 1
    assert NormalizeGuards().apply_pass(sdfg, {}) is None
    guards = all_guards(sdfg)
    assert len(guards) == 1
    assert guards[0].parent_graph is sdfg


def test_normalize_merges_equal_guards() -> None:
    """Row 4: two consecutive equal guards become one."""
    sdfg = consecutive_guards.to_sdfg(simplify=True)
    assert len(all_guards(sdfg)) == 2
    assert NormalizeGuards().apply_pass(sdfg, {}) is not None
    assert len(all_guards(sdfg)) == 1


def test_normalize_if_converts_chain() -> None:
    """Row 5: a chain storing one element becomes selects, one guard fewer."""
    sdfg = clip_chain.to_sdfg(simplify=True)
    before = len(all_guards(sdfg))
    assert before >= 1
    assert NormalizeGuards().apply_pass(sdfg, {}) is not None
    assert len(all_guards(sdfg)) < before


def nested_chain_sdfg() -> SDFG:
    """``z[c] = x[c] if c < k else (y[c] if c < k + 2 else w[c])``, the second branch nested in the first one's else."""
    sdfg = SDFG("nested_chain")
    for name in "xywz":
        sdfg.add_array(name, [NC], dace.float64)
    sdfg.add_symbol("k", dace.int64)
    loop = LoopRegion("loop", "c < NC", "c", "c = 0", "c = c + 1")
    sdfg.add_node(loop, is_start_block=True)

    def arm(block: ConditionalBlock, condition: str | None, source: str | None) -> ControlFlowRegion:
        region = ControlFlowRegion(f"{block.label}_{source}", sdfg=sdfg)
        block.add_branch(CodeBlock(condition) if condition else None, region)
        if source:
            state = region.add_state(is_start_block=True)
            state.add_nedge(state.add_read(source), state.add_write("z"), dace.Memlet(f"{source}[c] -> [c]"))
        return region

    outer, inner = ConditionalBlock("outer"), ConditionalBlock("inner")
    loop.add_node(outer, is_start_block=True)
    arm(outer, "c < k", "x")
    arm(outer, None, None).add_node(inner, is_start_block=True)
    arm(inner, "c < k + 2", "y")
    arm(inner, None, "w")
    return sdfg


# Reproducer (never remove): the branch nested in a converted else was asked for its facts after its removal, a KeyError
# (QE vexx_bp_k_gpu, CI of 060f7eb148)
def test_if_convert_leaves_the_branch_of_a_converted_else_alone() -> None:
    sdfg = nested_chain_sdfg()
    assert NormalizeGuards().if_convert(sdfg) == 1
    assert not all_guards(sdfg)
    x, y, w = (np.arange(4.0) + 10 * i for i in range(3))
    z = np.zeros(4)
    sdfg(x=x, y=y, w=w, z=z, k=1, NC=4)
    assert np.array_equal(z, [x[0], y[1], y[2], w[3]])


def test_normalize_merges_branch_maps() -> None:
    """Rows 5 then 1: an if/else of same-range maps becomes one map and the trivial guard folds."""
    sdfg = limiter.to_sdfg(simplify=True)
    assert NormalizeGuards().apply_pass(sdfg, {}) is not None
    assert not all_guards(sdfg)


def test_normalize_keeps_lone_store() -> None:
    """Row 5 refusal: a lone guarded store stays a branch for the masked lifts."""
    sdfg = guarded_store.to_sdfg(simplify=True)
    assert NormalizeGuards().apply_pass(sdfg, {}) is None
    assert len(all_guards(sdfg)) == 1


def test_normalize_keeps_unsafe_branch() -> None:
    """Row 5 refusal: an unsafe branch pair stays a branch."""
    sdfg = divisor_guarded.to_sdfg(simplify=True)
    assert NormalizeGuards().apply_pass(sdfg, {}) is None
    assert len(all_guards(sdfg)) == 1


def test_equality_row_ignores_non_pattern() -> None:
    """Row 6 refusal: a guard that binds no axis reports no rewrite and changes nothing."""
    sdfg = stride_pick.to_sdfg(simplify=True)
    assert NormalizeGuards().bind_equality_guarded_axes(sdfg) == 0
    assert len(all_guards(sdfg)) == 1


def branch_maps_sdfg() -> tuple[SDFG, SDFG, ConditionalBlock]:
    """``map i: nested { if s > 0: map k: B[i,k] = k else: map k: B[i,k] = -k }``, with the nested SDFG and block."""
    sdfg = dace.SDFG("branch_maps")
    sdfg.add_array("B", [3, 2], dace.float64)
    sdfg.add_symbol("s", dace.int64)
    state = sdfg.add_state("main", is_start_block=True)
    outer, outer_exit = state.add_map("outer", {"i": "0:3"})
    inner = dace.SDFG("inner")
    inner.add_array("B", [3, 2], dace.float64)
    inner.add_symbol("i", dace.int64)
    inner.add_symbol("s", dace.int64)
    block = ConditionalBlock("guard")
    inner.add_node(block, is_start_block=True)
    for label, condition, value in (("then", "s > 0", "k"), ("else", None, "-k")):
        region = ControlFlowRegion(label, sdfg=inner)
        arm = region.add_state(label + "_arm", is_start_block=True)
        entry, exit_node = arm.add_map(label + "_map", {"k": "0:2"})
        tasklet = arm.add_tasklet(label + "_tasklet", {}, {"out"}, f"out = {value}")
        arm.add_edge(entry, None, tasklet, None, dace.Memlet())
        arm.add_memlet_path(tasklet, exit_node, arm.add_write("B"), src_conn="out", memlet=dace.Memlet("B[i, k]"))
        block.add_branch(CodeBlock(condition) if condition is not None else None, region)
    nested = state.add_nested_sdfg(inner, {}, {"B": None}, symbol_mapping={"i": "i", "s": "s"})
    state.add_edge(outer, None, nested, None, dace.Memlet())
    state.add_memlet_path(nested, outer_exit, state.add_write("B"), src_conn="B", memlet=dace.Memlet("B[0:3, 0:2]"))
    return sdfg, inner, block


def test_branch_map_pair_is_selected_once() -> None:
    """One round of row 4 selects the pair once: no ``_0`` duplicate selects, one copy of the else body."""
    sdfg, inner, block = branch_maps_sdfg()
    normalize = NormalizeGuards()
    assert normalize.merge_guards(sdfg) == 1
    arm = list(block.branches[0][1].states())[0]
    assert sum(1 for node in arm.nodes() if isinstance(node, nodes.Tasklet) and node.label == "else_tasklet") == 1
    assert len([name for name in inner.arrays if name.startswith("__select_")]) == 2
    assert normalize.if_convert(sdfg) == 0
    assert not [name for name in inner.arrays if name.startswith("__select_") and name.endswith("_0")]


def elif_maps_sdfg() -> tuple[SDFG, SDFG, ConditionalBlock]:
    """``map i: nested { producer; if c0 > 0: map k elif c1 > 0: map k else: map k }``, the chain beside a map."""
    sdfg = dace.SDFG("elif_maps")
    sdfg.add_array("B", [3, 2], dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    outer, outer_exit = state.add_map("outer", {"i": "0:3"})
    inner = dace.SDFG("inner")
    inner.add_array("B", [3, 2], dace.float64)
    inner.add_scalar("c0", dace.int64, transient=True)
    inner.add_scalar("c1", dace.int64, transient=True)
    inner.add_symbol("i", dace.int64)
    producer = inner.add_state("producer", is_start_block=True)
    producer_entry, producer_exit = producer.add_map("producer_map", {"k": "0:2"})
    producer_tasklet = producer.add_tasklet("producer_tasklet", {}, {"out"}, "out = k")
    producer.add_edge(producer_entry, None, producer_tasklet, None, dace.Memlet())
    producer.add_memlet_path(
        producer_tasklet, producer_exit, producer.add_write("B"), src_conn="out", memlet=dace.Memlet("B[i, k]")
    )
    block = ConditionalBlock("chain")
    inner.add_node(block)
    inner.add_edge(producer, block, InterstateEdge())
    for index, condition in enumerate(("c0 > 0", "c1 > 0", None)):
        region = ControlFlowRegion(f"arm{index}", sdfg=inner)
        arm = region.add_state(f"arm{index}_state", is_start_block=True)
        entry, exit_node = arm.add_map(f"arm{index}_map", {"k": "0:2"})
        tasklet = arm.add_tasklet(f"arm{index}_tasklet", {}, {"out"}, f"out = {index}")
        arm.add_edge(entry, None, tasklet, None, dace.Memlet())
        arm.add_memlet_path(tasklet, exit_node, arm.add_write("B"), src_conn="out", memlet=dace.Memlet("B[i, k]"))
        block.add_branch(CodeBlock(condition) if condition is not None else None, region)
    nested = state.add_nested_sdfg(inner, {}, {"B": None}, symbol_mapping={"i": "i"})
    state.add_edge(outer, None, nested, None, dace.Memlet())
    state.add_memlet_path(nested, outer_exit, state.add_write("B"), src_conn="B", memlet=dace.Memlet("B[0:3, 0:2]"))
    return sdfg, inner, block


def test_any_chain_reads_only_the_conditions_its_branch_evaluates() -> None:
    """Branch ``i`` of an elif chain takes connectors for ``c0..ci``, never for a later condition."""
    sdfg, inner, block = elif_maps_sdfg()
    found = guarded_chains(block, any_chain=True)
    assert found is not None
    assert [sorted(match.reads) for branch_conditions, branch_states, match in found] == [
        ["c0"],
        ["c0", "c1"],
        ["c0", "c1"],
    ]


def test_final_distribute_splices_an_elif_chain_into_its_maps() -> None:
    """``final_distribute`` splices the chain: one guarded map per branch, each with its own guard conjunction."""
    sdfg, inner, block = elif_maps_sdfg()
    assert NormalizeGuards(final_distribute=True).apply_pass(sdfg, {}) == 1
    assert block not in inner.nodes()
    per_map: dict[str, tuple[list[str], set[str]]] = {}
    for state in inner.states():
        entry = next(node for node in state.nodes() if isinstance(node, nodes.MapEntry))
        nested = next(
            (node for node in state.scope_subgraph(entry).nodes() if isinstance(node, nodes.NestedSDFG)), None
        )
        if nested is None:
            continue
        conditions = sorted(
            cond.as_string
            for guard in nested.sdfg.all_control_flow_blocks()
            if isinstance(guard, ConditionalBlock)
            for cond, branch_region in guard.branches
            if cond is not None
        )
        per_map[entry.map.label] = (conditions, set(nested.sdfg.arrays))
    assert per_map["arm0_map"] == (["(c0 > 0)"], {"B", "c0"})
    assert per_map["arm1_map"] == (["(c1 > 0)", "(not (c0 > 0))"], {"B", "c0", "c1"})
    assert per_map["arm2_map"] == (["(not (c0 > 0))", "(not (c1 > 0))"], {"B", "c0", "c1"})


def test_split_off_first_map_keeps_shared_write_valid() -> None:
    """Splitting a map that shares an output AccessNode with a sibling map must leave no isolated node behind."""
    sdfg = SDFG("split_shared_write")
    sdfg.add_symbol("flag", dace.int32)
    sdfg.add_array("A", [8], dace.float64)
    state = sdfg.add_state("body")
    shared_out = state.add_write("A")
    for idx in range(2):
        me, mx = state.add_map(f"m{idx}", {"i": "0:4"})
        inner = SDFG(f"inner_{idx}")
        inner.add_symbol("flag", dace.int32)
        inner.add_symbol("i", dace.int32)
        inner.add_array("A", [8], dace.float64)
        cb = ConditionalBlock(f"cb_{idx}")
        branch = ControlFlowRegion(f"br_{idx}", sdfg=inner)
        bs = branch.add_state(f"bs_{idx}", is_start_block=True)
        t = bs.add_tasklet(f"t_{idx}", {}, {"o"}, f"o = {float(idx + 1)}")
        bs.add_edge(t, "o", bs.add_write("A"), None, dace.Memlet(f"A[i + {idx * 4}]"))
        cb.add_branch(CodeBlock("flag > 0"), branch)
        inner.add_node(cb, is_start_block=True)
        ns = state.add_nested_sdfg(inner, set(), {"A"}, symbol_mapping={"flag": "flag", "i": "i"})
        state.add_nedge(me, ns, dace.Memlet())
        state.add_memlet_path(ns, mx, shared_out, src_conn="A", memlet=dace.Memlet(f"A[{idx * 4}:{idx * 4 + 4}]"))
    sdfg.validate()
    assert split_off_first_map(sdfg) is True
    sdfg.validate()


GN, GM = dace.symbol("GN"), dace.symbol("GM")


@dace.program
def flag_guarded_inner_map(A: dace.float64[GN, GM], flag: dace.int64):
    for i in dace.map[0:GN]:
        if flag == 0:
            for j in dace.map[0:GM]:
                A[i, j] = A[i, j] + 1.0


def guards_of(sdfg: SDFG) -> list[ConditionalBlock]:
    return [
        b for sd in sdfg.all_sdfgs_recursive() for b in sd.all_control_flow_blocks() if isinstance(b, ConditionalBlock)
    ]


# Reproducer: v1.2.0 RC NormalizeGuards hoist/sink cycle (test_aliased_connectors two-column scatter never finished):
# row 2 hoisted an invariant guard out of the sole map it wrapped and row 3 sank it straight back in, every round.
def test_sink_leaves_a_guard_around_the_sole_map_of_its_state_to_the_hoist() -> None:
    sdfg = flag_guarded_inner_map.to_sdfg(simplify=True)
    (block,) = guards_of(sdfg)
    assert move_guard_match(block, keep_unswitched=True) is None
    assert move_guard_match(block, keep_unswitched=False) is not None


def test_normalize_guards_ends_with_the_invariant_guard_outermost_and_values_kept() -> None:
    sdfg = flag_guarded_inner_map.to_sdfg(simplify=True)
    assert NormalizeGuards().apply_pass(sdfg, {})
    assert [b.sdfg is sdfg for b in guards_of(sdfg)] == [True]
    for flag in (0, 1):
        got = np.arange(12, dtype=np.float64).reshape(3, 4).copy()
        expected = got + (1.0 if flag == 0 else 0.0)
        sdfg(A=got, flag=flag, GN=3, GM=4)
        assert np.array_equal(got, expected)


def test_final_distribute_still_sinks_a_guard_around_a_sole_map() -> None:
    sdfg = flag_guarded_inner_map.to_sdfg(simplify=True)
    assert NormalizeGuards(final_distribute=True).apply_pass(sdfg, {}) == 1


@dace.program
def guard_beside_a_map(A: dace.float64[GN], B: dace.float64[GN], flag: dace.int64):
    if flag == 0:
        for i in dace.map[0:GN]:
            A[i] = A[i] + 1.0
    for i in dace.map[0:GN]:
        B[i] = 2.0 * A[i]


# Reproducer (never remove): maximal_fusion sank a guard into the sole map beside another map and hoisted it back in
# every round until the round limit (icon_velocity_tendencies canonicalize, 1.2.1)
def test_maximal_fusion_settles_with_a_guard_around_a_map_beside_another() -> None:
    sdfg = guard_beside_a_map.to_sdfg(simplify=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="maximal_fusion: round limit")
        maximal_fusion("cpu").apply_pass(sdfg, {})
    for flag in (0, 1):
        a, b = np.arange(5, dtype=np.float64), np.zeros(5)
        sdfg(A=a, B=b, flag=flag, GN=5)
        assert np.array_equal(a, np.arange(5) + (1.0 if flag == 0 else 0.0))
        assert np.array_equal(b, 2.0 * a)


def flag_guarded_map_chain() -> SDFG:
    """``if flag == 0: {map i: A[i] += 1; map i: B[i] = 2 A[i]}; if flag == 1: map i: C[i] = 0; map i: B[i] += A[i]``."""
    sdfg = dace.SDFG("flag_guarded_map_chain")
    sdfg.add_array("A", [GN], dace.float64)
    sdfg.add_array("B", [GN], dace.float64)
    sdfg.add_array("C", [GN], dace.float64)
    sdfg.add_symbol("flag", dace.int64)
    block = ConditionalBlock("flag_guard")
    sdfg.add_node(block, is_start_block=True)
    region = ControlFlowRegion("flag_set", sdfg=sdfg)
    bump = region.add_state("bump", is_start_block=True)
    bump.add_mapped_tasklet(
        "bump",
        {"i": "0:GN"},
        {"a": dace.Memlet("A[i]")},
        "b = a + 1.0",
        {"b": dace.Memlet("A[i]")},
        external_edges=True,
    )
    double = region.add_state_after(bump, "double")
    double.add_mapped_tasklet(
        "double",
        {"i": "0:GN"},
        {"a": dace.Memlet("A[i]")},
        "b = 2.0 * a",
        {"b": dace.Memlet("B[i]")},
        external_edges=True,
    )
    block.add_branch(CodeBlock("flag == 0"), region)
    # A one-map guard opens row 3's maps-only gate; its sweep then reaches the chain above.
    reset = ConditionalBlock("reset_guard")
    sdfg.add_node(reset)
    sdfg.add_edge(block, reset, InterstateEdge())
    region = ControlFlowRegion("flag_reset", sdfg=sdfg)
    region.add_state("zero", is_start_block=True).add_mapped_tasklet(
        "zero", {"i": "0:GN"}, {}, "c = 0.0", {"c": dace.Memlet("C[i]")}, external_edges=True
    )
    reset.add_branch(CodeBlock("flag == 1"), region)
    add = sdfg.add_state_after(reset, "add")
    add.add_mapped_tasklet(
        "add",
        {"i": "0:GN"},
        {"a": dace.Memlet("A[i]"), "b": dace.Memlet("B[i]")},
        "c = a + b",
        {"c": dace.Memlet("B[i]")},
        external_edges=True,
    )
    return sdfg


# Reproducer: Tactics item 14, canonicalize(target="gpu") on ICON velocity tendencies never ended in
# sink_guards_to_maps: row 3 distributed a guard over a chain of sole maps, row 2 hoisted it out of each map,
# row 4 merged the hoisted guards back into one chain, every round.
def test_distribute_leaves_a_guard_over_sole_maps_to_the_hoist() -> None:
    sdfg = flag_guarded_map_chain()
    block = next(b for b in guards_of(sdfg) if b.label == "flag_guard")
    assert not distribute_guard(block, keep_unswitched=True)
    assert distribute_guard(block, keep_unswitched=False)


@pytest.mark.timeout(120)
def test_normalize_guards_ends_on_a_guard_over_a_map_chain_and_values_kept() -> None:
    sdfg = flag_guarded_map_chain()
    NormalizeGuards().apply_pass(sdfg, {})
    for flag in (0, 1):
        a, b, c = np.arange(5, dtype=np.float64), np.ones(5), np.ones(5)
        want_a = a + (1.0 if flag == 0 else 0.0)
        want_b = (want_a * 2.0 if flag == 0 else b) + want_a
        sdfg(A=a, B=b, C=c, flag=flag, GN=5)
        assert (
            np.array_equal(a, want_a) and np.array_equal(b, want_b) and np.array_equal(c, np.full(5, float(flag != 1)))
        )


@pytest.mark.parametrize("kind", ["copy", "accumulation", "wcr", "stream", "view"])
def test_a_state_that_changes_when_run_again_is_no_scalar_load(kind: str):
    """``s = x[0]`` may run any number of times; ``s = s + x[0]``, a stream read and a view of ``x`` may not count as it."""
    sdfg = dace.SDFG(f"scalar_loads_{kind}")
    sdfg.add_scalar("s", dace.float64, transient=True)
    if kind == "stream":
        sdfg.add_stream("x", dace.float64, transient=True)
    elif kind == "view":
        sdfg.add_view("x", [4], dace.float64)
    else:
        sdfg.add_array("x", [4], dace.float64)
    state = sdfg.add_state()
    write = state.add_write("s")
    if kind == "accumulation":
        add = state.add_tasklet("add", {"a", "b"}, {"o"}, "o = a + b")
        state.add_edge(state.add_read("s"), None, add, "a", dace.Memlet("s[0]"))
        state.add_edge(state.add_read("x"), None, add, "b", dace.Memlet("x[0]"))
        state.add_edge(add, "o", write, None, dace.Memlet("s[0]"))
    else:
        load = state.add_tasklet("load", {"a"}, {"o"}, "o = a")
        state.add_edge(state.add_read("x"), None, load, "a", dace.Memlet("x[0]"))
        wcr = "lambda p, q: p + q" if kind == "wcr" else None
        state.add_edge(load, "o", write, None, dace.Memlet(data="s", subset="0", wcr=wcr))
    assert (scalar_loads(state, sdfg) is not None) == (kind == "copy")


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
    test_stores_only_arm_found()
    test_unparseable_condition_is_opaque()
    test_normalize_folds_constant_guard()
    test_normalize_keeps_dynamic_guard()
    test_normalize_hoists_map_invariant_guard()
    test_normalize_leaves_a_guard_around_its_sole_map_in_place()
    test_normalize_merges_equal_guards()
    test_normalize_if_converts_chain()
    test_normalize_merges_branch_maps()
    test_normalize_keeps_lone_store()
    test_normalize_keeps_unsafe_branch()
    test_equality_row_ignores_non_pattern()
    test_branch_map_pair_is_selected_once()
    test_any_chain_reads_only_the_conditions_its_branch_evaluates()
    test_final_distribute_splices_an_elif_chain_into_its_maps()
    test_split_off_first_map_keeps_shared_write_valid()
    test_sink_leaves_a_guard_around_the_sole_map_of_its_state_to_the_hoist()
    test_normalize_guards_ends_with_the_invariant_guard_outermost_and_values_kept()
    test_final_distribute_still_sinks_a_guard_around_a_sole_map()
    test_distribute_leaves_a_guard_over_sole_maps_to_the_hoist()
    test_maximal_fusion_settles_with_a_guard_around_a_map_beside_another()
    test_normalize_guards_ends_on_a_guard_over_a_map_chain_and_values_kept()
    for kind in ("copy", "accumulation", "wcr", "stream", "view"):
        test_a_state_that_changes_when_run_again_is_no_scalar_load(kind)
    test_if_convert_leaves_the_branch_of_a_converted_else_alone()
