# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.interstate import ConditionFusion
from dace.transformation.interstate.condition_fusion import simplify_conjunction
from tests.sdfg.cfg_list_in_place_test import assert_tree_consistent


def assert_cfg_list_matches_reset(sdfg: dace.SDFG) -> None:
    """The kept CFG list and ids equal a fresh copy's after ``reset_cfg_list``, and every parent pointer holds."""
    fresh = copy.deepcopy(sdfg)
    fresh.reset_cfg_list()
    kept = [(type(r).__name__, r.label, r.cfg_id) for r in sdfg.cfg_list]
    assert kept == [(type(r).__name__, r.label, r.cfg_id) for r in fresh.cfg_list]
    assert_tree_consistent(sdfg)


def _branch_conditions(sdfg):
    return [
        cnd.as_string
        for cb, _ in sdfg.all_nodes_recursive()
        if isinstance(cb, ConditionalBlock)
        for cnd, _ in cb.branches
        if cnd is not None
    ]


def test_consecutive_conditions():

    @dace.program
    def tester(a: dace.float64[3]):
        s = 0
        a0 = a[0]
        a1 = a[1]
        if a0 > 10:
            s += 1
        if a1 > 10:
            s += 1
        a[2] = s

    sdfg = tester.to_sdfg(simplify=True)
    sdfg.validate()

    # Should have exactly two conditional block
    cond_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert len(cond_nodes) == 2

    # Apply the transformation
    sdfg.apply_transformations_repeated(ConditionFusion)
    sdfg.validate()

    # Check that the conditional blocks have been fused
    cond_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert len(cond_nodes) == 1


def test_consecutive_conditions2():

    @dace.program
    def tester(a: dace.float64[3]):
        s = 0
        a0 = a[0]
        a1 = a[1]
        if a0 > 10:
            s += 1
        else:
            s += 2
        if a1 > 10:
            s += 1
        else:
            s += 2
        a[2] = s

    sdfg = tester.to_sdfg(simplify=True)
    sdfg.validate()

    # Should have exactly two conditional block
    cond_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert len(cond_nodes) == 2

    # Apply the transformation
    sdfg.apply_transformations_repeated(ConditionFusion)
    sdfg.validate()

    # Check that the conditional blocks have been fused
    cond_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert len(cond_nodes) == 1


def test_nested_conditions():

    @dace.program
    def tester(a: dace.float64[3]):
        s = 0
        a0 = a[0]
        a1 = a[1]
        if a0 > 10:
            if a1 > 10:
                s += 2
        a[2] = s

    sdfg = tester.to_sdfg(simplify=True)
    sdfg.validate()

    # Should have exactly two conditional block
    cond_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert len(cond_nodes) == 2

    # Apply the transformation
    sdfg.apply_transformations_repeated(ConditionFusion)
    sdfg.validate()

    # Check that the conditional blocks have been fused
    cond_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert len(cond_nodes) == 1


def test_deeply_nested_conditions():

    @dace.program
    def tester(a: dace.float64[3]):
        s = 0
        a0 = a[0]
        a1 = a[1]
        if a0 + 2 > 10:
            if a1 + 2 > 10:
                if a0 + 1 > 10:
                    if a1 + 1 > 10:
                        if a0 > 10:
                            if a1 > 10:
                                s += 2
        a[2] = s

    sdfg = tester.to_sdfg(simplify=True)
    sdfg.validate()

    # Should have exactly two conditional block
    cond_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert len(cond_nodes) == 6

    # Apply the transformation
    sdfg.apply_transformations_repeated(ConditionFusion)
    sdfg.validate()

    # Check that the conditional blocks have been fused
    cond_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert len(cond_nodes) == 1


def test_dependent_consecutive_conditions():

    @dace.program
    def tester(a: dace.float64[3]):
        s = 0
        a0 = a[0]
        a1 = a[1]
        if a0 > 10:
            s += 1
        if s == 0:
            s += 1
        a[2] = s

    sdfg = tester.to_sdfg(simplify=True)
    sdfg.validate()

    # Should have exactly two conditional block
    cond_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert len(cond_nodes) == 2

    # Apply the transformation
    sdfg.apply_transformations_repeated(ConditionFusion)
    sdfg.validate()

    # Check that the conditional blocks have not been fused
    cond_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert len(cond_nodes) == 2


def test_dependent_consecutive_conditions2():

    @dace.program
    def tester(a: dace.float64[3]):
        s = 0
        a0 = a[0]
        a1 = a[1]
        if a0 > 10:
            s += 1
        a1 = a1 + 1
        if a1 > 10:
            s += 1
        a[2] = s

    sdfg = tester.to_sdfg(simplify=True)
    sdfg.validate()

    # Should have exactly two conditional block
    cond_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert len(cond_nodes) == 2

    # Apply the transformation
    sdfg.apply_transformations_repeated(ConditionFusion)
    sdfg.validate()

    # Check that the conditional blocks have not been fused
    cond_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert len(cond_nodes) == 2


def test_independent_consecutive_conditions():

    @dace.program
    def tester(a: dace.float64[3]):
        s = 0
        a0 = a[0]
        a1 = a[1]
        if a0 > 10:
            s += 1
        a3 = a[2] + 1
        if a1 > 10:
            s += 1
        a[2] = s + a3

    sdfg = tester.to_sdfg(simplify=True)
    sdfg.validate()

    # Should have exactly two conditional block
    cond_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert len(cond_nodes) == 2

    # Apply the transformation
    sdfg.apply_transformations_repeated(ConditionFusion)
    sdfg.validate()

    # Check that the conditional blocks have not been fused
    cond_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert len(cond_nodes) == 2


def test_mixed_conditions():

    @dace.program
    def tester(a: dace.float64[3]):
        s = 0
        a0 = a[0]
        a1 = a[1]
        if a0 + 1 > 10:
            if a1 + 1 > 10:
                if a0 > 10:
                    if a1 > 10:
                        s += 2
        if a0 + 1 > 5:
            if a1 + 1 > 5:
                if a0 > 5:
                    if a1 > 5:
                        s += 2
        a[2] = s

    sdfg = tester.to_sdfg(simplify=True)
    sdfg.validate()

    # Should have exactly two conditional block
    cond_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert len(cond_nodes) == 8

    # Apply the transformation
    sdfg.apply_transformations_repeated(ConditionFusion)
    sdfg.simplify()  # To fuse empty states
    sdfg.apply_transformations_repeated(ConditionFusion)
    sdfg.validate()

    # Check that the conditional blocks have been fused
    cond_nodes = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert len(cond_nodes) == 1


def test_identical_guards_no_duplicated_conjunct():
    """ConditionFusion of two identical guards must not emit a redundant
    ``(c) and (c)``: no fused branch condition repeats the predicate. The
    satisfiable branch is exactly the original predicate. Value-preserving."""

    @dace.program
    def tester(a: dace.float64[4]):
        c = a[0]
        s = 0.0
        if c > 10:
            s += 1.0
        if c > 10:
            s += 2.0
        a[3] = s

    base = tester.to_sdfg(simplify=True)
    sdfg = tester.to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(ConditionFusion)
    sdfg.validate()

    cbs = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert len(cbs) == 1, f"guards not merged: {len(cbs)}"
    conds = _branch_conditions(sdfg)
    # ConditionFusion simplifies its own output: the redundant ``(c) and
    # (c)`` collapses and the unsatisfiable cross-terms are dropped, so no
    # surviving condition is a conjunction.
    assert all(" and " not in c for c in conds), f"non-minimal condition: {conds}"

    for v in (5.0, 20.0):  # guard not-taken / taken
        ref, out = np.array([v, 0, 0, 0]), np.array([v, 0, 0, 0])
        copy.deepcopy(base)(a=ref)
        sdfg(a=out)
        assert np.allclose(out, ref), f"value mismatch at a[0]={v}: {out} vs {ref}"


def test_three_identical_guards_no_duplicated_conjunct():
    """Three chained identical guards: ConditionFusion still emits no
    branch with a duplicated predicate, and is value-preserving."""

    @dace.program
    def tester(a: dace.float64[5]):
        c = a[0]
        s = 0.0
        if c > 10:
            s += 1.0
        if c > 10:
            s += 2.0
        if c > 10:
            s += 4.0
        a[4] = s

    base = tester.to_sdfg(simplify=True)
    sdfg = tester.to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(ConditionFusion)
    sdfg.validate()

    cbs = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert len(cbs) == 1, f"guards not merged: {len(cbs)}"
    conds = _branch_conditions(sdfg)
    assert all(" and " not in c for c in conds), f"non-minimal condition: {conds}"

    for v in (5.0, 20.0):
        ref, out = np.array([v, 0, 0, 0, 0]), np.array([v, 0, 0, 0, 0])
        copy.deepcopy(base)(a=ref)
        sdfg(a=out)
        assert np.allclose(out, ref), f"value mismatch at a[0]={v}: {out} vs {ref}"


def guarded_nested_sdfg(label, sdfg, condition, value):
    """A ConditionalBlock whose single branch writes ``value`` to ``A[0]`` through a NESTED SDFG."""
    cb = ConditionalBlock(label)
    sdfg.add_node(cb)
    body = ControlFlowRegion(label + "_body", sdfg=sdfg)
    cb.add_branch(CodeBlock(condition), body)
    state = body.add_state(label + "_write", is_start_block=True)
    inner = dace.SDFG(label + "_inner")
    inner.add_array("a", [4], dace.float64)
    inner_state = inner.add_state("w", is_start_block=True)
    tasklet = inner_state.add_tasklet("w", {}, {"o"}, f"o = {value}")
    inner_state.add_edge(tasklet, "o", inner_state.add_write("a"), None, dace.Memlet("a[0]"))
    nsdfg = state.add_nested_sdfg(inner, {}, {"a"})
    state.add_edge(nsdfg, "a", state.add_write("A"), None, dace.Memlet("A[0:4]"))
    return cb


def test_fusing_copied_branches_leaves_every_region_addressable():
    """A fused branch is a DEEP COPY, and a copy arrives with no usable CFG list.

    ``SDFG.__deepcopy__`` leaves a nested copy's ``_cfg_list`` empty and ``ControlFlowBlock`` skips
    the attribute outright -- both by design, leaving it to whoever grafts the copy into a tree. So
    the branch this fusion copies brings a NestedSDFG whose ``cfg_id`` raises ``SDFG (...) is not in
    list`` the first time any later pass asks for it, which is how the CloudSC parallelize pipeline
    died in its fuse phase. Every region must be addressable in the tree it now lives in.
    """
    sdfg = dace.SDFG("cond_fusion_keeps_the_cfg_list")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_symbol("c", dace.int32)
    sdfg.add_symbol("d", dace.int32)
    # INDEPENDENT guards, so the merge-matching-guards shortcut declines and the fusion takes the
    # cartesian branch product -- the path that deep-copies each branch region wholesale.
    first = guarded_nested_sdfg("g1", sdfg, "c > 0", 1.0)
    second = guarded_nested_sdfg("g2", sdfg, "d > 0", 2.0)
    start = sdfg.add_state("start", is_start_block=True)
    sdfg.add_edge(start, first, dace.InterstateEdge())
    sdfg.add_edge(first, second, dace.InterstateEdge())
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(ConditionFusion) > 0, "the independent guards did not fuse"
    sdfg.validate()

    # The property that failed: every region resolves its own index in the list it carries.
    for region in sdfg.all_control_flow_regions(recursive=True):
        assert region.cfg_list, f"{type(region).__name__} {region.label!r} carries an empty CFG list"
        assert region.cfg_id >= 0

    # And the copied branches still compute: the later write wins where both guards hold.
    for c, d, expected in ((1, 0, 1.0), (0, 1, 2.0), (1, 1, 2.0), (0, 0, 0.0)):
        out = np.zeros(4)
        sdfg(A=out, c=c, d=d)
        assert out[0] == expected, f"c={c} d={d}: got {out[0]}, want {expected}"


def test_an_application_never_rebuilds_the_cfg_list(monkeypatch):
    """Every branch a fusion adds used to rebuild the CFG list of the whole tree -- 94% of the
    ``fuse`` stage's ``ConditionFusion`` on warpx_field_gather. The graph operations keep it exact in place."""

    @dace.program
    def tester(a: dace.float64[3]):
        s = 0
        a0 = a[0]
        a1 = a[1]
        if a0 + 2 > 10:
            if a1 + 2 > 10:
                if a0 > 10:
                    if a1 > 10:
                        s += 2
        a[2] = s

    sdfg = tester.to_sdfg(simplify=True)
    lists = [sdfg.cfg_list]
    applications = []
    original_reset = dace.sdfg.state.AbstractControlFlowRegion.reset_cfg_list
    original_apply = ConditionFusion.apply

    def recorded_reset(self):
        result = original_reset(self)
        if sdfg.cfg_list is not lists[-1]:
            lists.append(sdfg.cfg_list)
        return result

    def recorded_apply(self, graph, sd):
        applications.append(self.expr_index)
        return original_apply(self, graph, sd)

    monkeypatch.setattr(dace.sdfg.state.AbstractControlFlowRegion, "reset_cfg_list", recorded_reset)
    monkeypatch.setattr(ConditionFusion, "apply", recorded_apply)
    sdfg.apply_transformations_repeated(ConditionFusion)
    sdfg.validate()
    assert applications == [1, 1, 1], applications
    assert len(lists) == 1, len(lists)
    assert sdfg.cfg_list == list(sdfg.all_control_flow_regions(recursive=True))


@pytest.mark.parametrize(
    "conjunction",
    [
        "(not ((b == 1) and (d == 3))) and (b == 1) and (d == 3)",
        "(d == 2) and (d == 3)",
        "(d != 3) and (d == 3)",
        "(a < 1) and (a >= 1)",
        "(c > 10) and (not (c > 10))",
    ],
)
def test_an_unsatisfiable_cross_term_simplifies_to_false(conjunction):
    """A cross-term the branch product builds and does not prune is copied into every later product:
    warpx_field_gather's guard chain grew 9 -> 31 -> ... -> 12573 branches."""
    assert simplify_conjunction(conjunction) == "False"


@pytest.mark.parametrize(
    "conjunction",
    [
        "(not ((b == 1) and (d != 3))) and (b == 1) and (d == 3)",
        "(d == 2) and (e == 3)",
        "(a > 1) and (a > 2)",
    ],
)
def test_a_satisfiable_conjunction_is_kept(conjunction):
    assert simplify_conjunction(conjunction) != "False"


def test_a_deduplicated_negation_stays_a_logical_not():
    """``str`` of a sympy negation is ``~x``, which parses back as a BITWISE invert: ``~True`` is -2,
    which is true, so the fused branch runs exactly when it must not."""
    simplified = simplify_conjunction("(not ((a > 1) and (b > 1))) and (c > 1) and (c > 1)")
    assert "invert" not in str(symbolic.pystr_to_symbolic(simplified)), simplified
    reparsed = symbolic.pystr_to_symbolic(simplified)
    for a, b in ((0, 0), (0, 2), (2, 0), (2, 2)):
        want = not (a > 1 and b > 1)
        assert bool(reparsed.subs({"a": a, "b": b, "c": 2})) == want, (simplified, a, b)


def test_fusing_two_if_else_chains_builds_exactly_their_product():
    """The clone loop re-read the growing branch list, so fusing an ``if/elif`` into another left extra
    branches with bare conditions behind the product -- unreachable, and copied again by every later
    fusion: warpx_field_gather's guard chain doubled to 2120 branches."""

    @dace.program
    def tester(a: dace.float64[4], b: dace.int64, d: dace.int64):
        s = 0.0
        if b == 1 and d == 2:
            s += 1.0
        elif b == 1 and d != 2:
            s += 2.0
        if b == 1 and d == 2:
            s += 4.0
        elif b == 1 and d != 2:
            s += 8.0
        a[3] = s

    base = tester.to_sdfg(simplify=True)
    sdfg = tester.to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(ConditionFusion)
    sdfg.validate()
    cbs = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    assert len(cbs) == 1, len(cbs)
    assert len(cbs[0].branches) <= 3, [c.as_string if c else None for c, _ in cbs[0].branches]
    for bv, dv in ((1, 2), (1, 3), (0, 2)):
        ref, out = np.zeros(4), np.zeros(4)
        copy.deepcopy(base)(a=ref, b=bv, d=dv)
        sdfg(a=out, b=bv, d=dv)
        assert np.allclose(out, ref), (bv, dv, out, ref)


@dace.program
def independent_guards(a: dace.float64[4], b: dace.int64, d: dace.int64):
    s = 0.0
    if b > 0:
        s += 1.0
    if d > 0:
        s += 2.0
    a[3] = s


@dace.program
def equal_guards(a: dace.float64[4], b: dace.int64, d: dace.int64):
    if b > 0:
        a[0] = 1.0
    if b > 0:
        a[1] = 2.0


@dace.program
def opposite_guards(a: dace.float64[4], b: dace.int64, d: dace.int64):
    if b > 0:
        a[0] = 1.0
    if not (b > 0):
        a[1] = 2.0


@dace.program
def nested_guards(a: dace.float64[4], b: dace.int64, d: dace.int64):
    if b > 0:
        if d > 0:
            a[2] = 3.0


@pytest.mark.parametrize("program", [independent_guards, equal_guards, opposite_guards, nested_guards])
def test_moved_branch_bodies_keep_the_cfg_list_of_a_fresh_reset(program):
    """The blocks of the dropped conditional move instead of being copied; the tree stays exact and the values hold."""
    base = program.to_sdfg(simplify=True)
    sdfg = program.to_sdfg(simplify=True)
    assert sdfg.apply_transformations_repeated(ConditionFusion) > 0
    sdfg.validate()
    assert_cfg_list_matches_reset(sdfg)
    for bv, dv in ((1, 1), (1, 0), (0, 1), (0, 0)):
        ref, out = np.zeros(4), np.zeros(4)
        copy.deepcopy(base)(a=ref, b=bv, d=dv)
        sdfg(a=out, b=bv, d=dv)
        assert np.allclose(out, ref), (bv, dv, out, ref)


def guard_rewritten_by_its_own_arm() -> dace.SDFG:
    """``if c: c = B[0] > 0`` then ``if c: A[0] = 1``, the form ``if c and B[0] > 0`` is lowered to."""
    sdfg = dace.SDFG("guard_rewritten_by_its_own_arm")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_scalar("c", dace.bool_)
    first, second = ConditionalBlock("first"), ConditionalBlock("second")
    sdfg.add_node(first, is_start_block=True)
    sdfg.add_node(second)
    sdfg.add_edge(first, second, dace.InterstateEdge())
    for block, code, target in ((first, "_o = _i > 0", "c"), (second, "_o = 1.0", "A")):
        arm = ControlFlowRegion(f"{block.label}_arm", sdfg=sdfg)
        block.add_branch(CodeBlock("c"), arm)
        state = arm.add_state(is_start_block=True)
        tasklet = state.add_tasklet("t", {"_i"} if target == "c" else {}, {"_o"}, code)
        if target == "c":
            state.add_edge(state.add_read("B"), None, tasklet, "_i", dace.Memlet("B[0]"))
        state.add_edge(tasklet, "_o", state.add_write(target), None, dace.Memlet(f"{target}[0]"))
    return sdfg


def test_a_guard_the_first_block_rewrites_does_not_fuse():
    """CloudSC: every ``a and b`` guard ran its body whenever ``a`` held."""
    for matching_only in (False, True):
        sdfg = guard_rewritten_by_its_own_arm()
        assert sdfg.apply_transformations_repeated(ConditionFusion, options={"matching_only": matching_only}) == 0
        for b, expected in ((-1.0, 0.0), (1.0, 1.0)):
            a = np.zeros(1)
            sdfg(A=a, B=np.array([b]), c=True)
            assert a[0] == expected


def symbol_set_between_guards(second_guard: str, read_after: bool) -> dace.SDFG:
    """``if c: A[0] = 1``, ``s = k + 1``, ``if <second_guard>: A[1] = s`` and, with ``read_after``, ``A[2] = s``."""
    sdfg = dace.SDFG("symbol_set_between_guards")
    sdfg.add_array("A", [3], dace.int64)
    for name, dtype in (("c", dace.bool_), ("k", dace.int64), ("s", dace.int64)):
        sdfg.add_symbol(name, dtype)

    def store(state: dace.SDFGState, element: int, code: str) -> None:
        tasklet = state.add_tasklet("store", {}, {"o"}, f"o = {code}")
        state.add_edge(tasklet, "o", state.add_write("A"), None, dace.Memlet(f"A[{element}]"))

    blocks = []
    for element, (condition, code) in enumerate((("c", "1"), (second_guard, "s"))):
        block, body = ConditionalBlock(f"guard_{element}"), ControlFlowRegion(f"body_{element}")
        store(body.add_state(is_start_block=True), element, code)
        block.add_branch(CodeBlock(condition), body)
        sdfg.add_node(block, is_start_block=not element)
        blocks.append(block)
    sdfg.add_edge(*blocks, dace.InterstateEdge(assignments={"s": "k + 1"}))
    last = sdfg.add_state("last")
    sdfg.add_edge(blocks[1], last, dace.InterstateEdge())
    if read_after:
        store(last, 2, "s")
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("read_after", [False, True])
@pytest.mark.parametrize("matching_only", [False, True])
@pytest.mark.parametrize("second_guard", ["c", "not c"])
def test_a_symbol_set_between_two_guards_keeps_its_value(second_guard, matching_only, read_after):
    """CloudSC: the assignment went under the guard, and a read behind it made the symbol a program argument."""
    sdfg = symbol_set_between_guards(second_guard, read_after)
    applied = sdfg.apply_transformations_repeated(ConditionFusion, options={"matching_only": matching_only})
    assert applied == (0 if matching_only and read_after else 1)
    assert "s" not in {str(name) for name in sdfg.free_symbols}
    for c in (True, False):
        a = np.zeros(3, dtype=np.int64)
        sdfg(A=a, c=c, k=4)
        second = c if second_guard == "c" else not c
        assert a.tolist() == [int(c), 5 * second, 5 * read_after]


if __name__ == "__main__":
    test_consecutive_conditions()
    test_consecutive_conditions2()
    test_nested_conditions()
    test_deeply_nested_conditions()
    test_dependent_consecutive_conditions()
    test_dependent_consecutive_conditions2()
    test_independent_consecutive_conditions()
    test_mixed_conditions()
    test_identical_guards_no_duplicated_conjunct()
    test_three_identical_guards_no_duplicated_conjunct()
    test_fusing_copied_branches_leaves_every_region_addressable()
    test_a_guard_the_first_block_rewrites_does_not_fuse()
    for guard in ("c", "not c"):
        for matching in (False, True):
            for read in (False, True):
                test_a_symbol_set_between_two_guards_keeps_its_value(guard, matching, read)
