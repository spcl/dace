# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests the scalar fission pass."""

import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.interstate import LoopToMap
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.scalar_fission import PrivatizeScalarsAndArrays, ScalarFission, rename_access
from dace.transformation.passes.simplification.control_flow_raising import ControlFlowRaising
from dace.transformation.passes.simplification.prune_empty_conditional_branches import PruneEmptyConditionalBranches


@pytest.mark.parametrize("with_raising", (False, True))
def test_scalar_fission(with_raising):
    """
    Test the scalar fission pass.
    This heavily relies on the scalar write shadow scopes pass, which is tested separately.

    :see: ``tests.passes.scalar_write_shadow_scopes_test``
    """
    # Construct the SDFG.
    sdfg = dace.SDFG("scalar_isedge")

    N = dace.symbol("N")
    sdfg.add_array("A", [N], dace.int32)
    sdfg.add_array("B", [N], dace.int32)
    sdfg.add_array("tmp", [1], dace.int32, transient=True)

    init_state = sdfg.add_state("init")
    guard_1 = sdfg.add_state("guard_1")
    loop_1_1 = sdfg.add_state("loop_1_1")
    loop_1_2 = sdfg.add_state("loop_1_2")
    intermediate = sdfg.add_state("intermediate")
    guard_2 = sdfg.add_state("guard_2")
    loop_2_1 = sdfg.add_state("loop_2_1")
    loop_2_2 = sdfg.add_state("loop_2_2")
    end_state = sdfg.add_state("end")

    init_tasklet = init_state.add_tasklet("init", {}, {"out"}, "out = 0")
    init_write = init_state.add_write("tmp")
    init_state.add_edge(init_tasklet, "out", init_write, None, dace.Memlet("tmp[0]"))

    tmp1_tasklet = loop_1_1.add_tasklet("tmp1", {"a", "b"}, {"out"}, "out = a * b")
    tmp1_write = loop_1_1.add_write("tmp")
    a1_read = loop_1_1.add_read("A")
    b1_read = loop_1_1.add_read("B")
    loop_1_1.add_edge(a1_read, None, tmp1_tasklet, "a", dace.Memlet("A[i]"))
    loop_1_1.add_edge(b1_read, None, tmp1_tasklet, "b", dace.Memlet("B[i]"))
    loop_1_1.add_edge(tmp1_tasklet, "out", tmp1_write, None, dace.Memlet("tmp[0]"))

    loop1_tasklet_1 = loop_1_2.add_tasklet("loop1_1", {"ap", "t"}, {"a"}, "a = ap + 2 * t")
    loop1_tasklet_2 = loop_1_2.add_tasklet("loop1_2", {"bp", "t"}, {"b"}, "b = bp - 2 * t")
    loop1_read_tmp = loop_1_2.add_read("tmp")
    loop1_read_a = loop_1_2.add_read("A")
    loop1_read_b = loop_1_2.add_read("B")
    loop1_write_a = loop_1_2.add_write("A")
    loop1_write_b = loop_1_2.add_write("B")
    loop_1_2.add_edge(loop1_read_tmp, None, loop1_tasklet_1, "t", dace.Memlet("tmp[0]"))
    loop_1_2.add_edge(loop1_read_tmp, None, loop1_tasklet_2, "t", dace.Memlet("tmp[0]"))
    loop_1_2.add_edge(loop1_read_a, None, loop1_tasklet_1, "ap", dace.Memlet("A[i + 1]"))
    loop_1_2.add_edge(loop1_read_b, None, loop1_tasklet_2, "bp", dace.Memlet("B[i + 1]"))
    loop_1_2.add_edge(loop1_tasklet_1, "a", loop1_write_a, None, dace.Memlet("A[i]"))
    loop_1_2.add_edge(loop1_tasklet_2, "b", loop1_write_b, None, dace.Memlet("B[i]"))

    tmp2_tasklet = loop_2_1.add_tasklet("tmp2", {"a", "b"}, {"out"}, "out = a / b")
    tmp2_write = loop_2_1.add_write("tmp")
    a2_read = loop_2_1.add_read("A")
    b2_read = loop_2_1.add_read("B")
    loop_2_1.add_edge(a2_read, None, tmp2_tasklet, "a", dace.Memlet("A[i + 1]"))
    loop_2_1.add_edge(b2_read, None, tmp2_tasklet, "b", dace.Memlet("B[i + 1]"))
    loop_2_1.add_edge(tmp2_tasklet, "out", tmp2_write, None, dace.Memlet("tmp[0]"))

    loop2_tasklet_1 = loop_2_2.add_tasklet("loop2_1", {"ap", "t"}, {"a"}, "a = ap + t * t")
    loop2_tasklet_2 = loop_2_2.add_tasklet("loop2_2", {"bp", "t"}, {"b"}, "b = bp - t * t")
    loop2_read_tmp = loop_2_2.add_read("tmp")
    loop2_read_a = loop_2_2.add_read("A")
    loop2_read_b = loop_2_2.add_read("B")
    loop2_write_a = loop_2_2.add_write("A")
    loop2_write_b = loop_2_2.add_write("B")
    loop_2_2.add_edge(loop2_read_tmp, None, loop2_tasklet_1, "t", dace.Memlet("tmp[0]"))
    loop_2_2.add_edge(loop2_read_tmp, None, loop2_tasklet_2, "t", dace.Memlet("tmp[0]"))
    loop_2_2.add_edge(loop2_read_a, None, loop2_tasklet_1, "ap", dace.Memlet("A[i]"))
    loop_2_2.add_edge(loop2_read_b, None, loop2_tasklet_2, "bp", dace.Memlet("B[i]"))
    loop_2_2.add_edge(loop2_tasklet_1, "a", loop2_write_a, None, dace.Memlet("A[i + 1]"))
    loop_2_2.add_edge(loop2_tasklet_2, "b", loop2_write_b, None, dace.Memlet("B[i + 1]"))

    sdfg.add_edge(init_state, guard_1, dace.InterstateEdge(assignments={"i": 0}))
    sdfg.add_edge(guard_1, loop_1_1, dace.InterstateEdge(condition="i < (N - 1)"))
    tmp1_edge = dace.InterstateEdge(assignments={"j": "tmp"})
    sdfg.add_edge(loop_1_1, loop_1_2, tmp1_edge)
    sdfg.add_edge(loop_1_2, guard_1, dace.InterstateEdge(assignments={"i": "i + 1"}))
    sdfg.add_edge(guard_1, intermediate, dace.InterstateEdge(condition="i >= (N - 1)"))

    sdfg.add_edge(intermediate, guard_2, dace.InterstateEdge(assignments={"i": 0}))
    sdfg.add_edge(guard_2, loop_2_1, dace.InterstateEdge(condition="i < (N - 1)"))
    tmp2_edge = dace.InterstateEdge(assignments={"j": "tmp"})
    sdfg.add_edge(loop_2_1, loop_2_2, tmp2_edge)
    sdfg.add_edge(loop_2_2, guard_2, dace.InterstateEdge(assignments={"i": "i + 1"}))
    sdfg.add_edge(guard_2, end_state, dace.InterstateEdge(condition="i >= (N - 1)"))

    if with_raising:
        Pipeline([ControlFlowRaising(), PruneEmptyConditionalBranches()]).apply_pass(sdfg, {})

    # Test the pass.
    pipeline = Pipeline([ScalarFission()])
    pipeline.apply_pass(sdfg, {})

    # Both interstate edges should be different now.
    assert tmp1_edge.assignments != tmp2_edge.assignments
    # There should now be 5 arrays in the SDFG, i.e. 2 more than before since two isolated scopes of tmp exist.
    assert len(sdfg.arrays.keys()) == 5
    # Assert all accesses per scope are identical.
    assert all(n.data == list(tmp1_edge.assignments.values())[0] for n in [tmp1_write, loop1_read_tmp])
    assert all(n.data == list(tmp2_edge.assignments.values())[0] for n in [tmp2_write, loop2_read_tmp])


@pytest.mark.parametrize("with_raising", (False, True))
def test_branch_subscopes_nofission(with_raising):
    sdfg = dace.SDFG("branch_subscope_fission")
    sdfg.add_symbol("i", dace.int32)
    sdfg.add_array("A", [2], dace.int32)
    sdfg.add_array("B", [1], dace.int32, transient=True)
    sdfg.add_array("C", [1], dace.int32)
    init_state = sdfg.add_state("init")
    guard_1 = sdfg.add_state("guard_1")
    guard_2 = sdfg.add_state("guard_2")
    right1_state = sdfg.add_state("right1")
    right2_state = sdfg.add_state("right2")
    left2_state = sdfg.add_state("left2")
    merge_1 = sdfg.add_state("merge_1")
    merge_2 = sdfg.add_state("merge_2")
    guard_after = sdfg.add_state("guard_after")
    left_after = sdfg.add_state("left_after")
    right_after = sdfg.add_state("right_after")
    merge_after = sdfg.add_state("merge_after")
    first_assign = dace.InterstateEdge(assignments={"i": "A[0]"})
    sdfg.add_edge(init_state, guard_1, first_assign)
    combined_assign_cond = dace.InterstateEdge(assignments={"i": "A[1]"}, condition="i > 0")
    sdfg.add_edge(guard_1, guard_2, combined_assign_cond)
    right_cond = dace.InterstateEdge(condition="i <= 0")
    left_2_cond = dace.InterstateEdge(condition="i <= 0")
    right_2_cond = dace.InterstateEdge(condition="i > 0")
    sdfg.add_edge(guard_1, right1_state, right_cond)
    sdfg.add_edge(guard_2, right2_state, right_2_cond)
    sdfg.add_edge(guard_2, left2_state, left_2_cond)
    sdfg.add_edge(right1_state, merge_1, dace.InterstateEdge())
    sdfg.add_edge(right2_state, merge_2, dace.InterstateEdge())
    sdfg.add_edge(left2_state, merge_2, dace.InterstateEdge())
    sdfg.add_edge(merge_2, merge_1, dace.InterstateEdge())
    sdfg.add_edge(merge_1, guard_after, dace.InterstateEdge())
    after_cond_left = dace.InterstateEdge(condition="i <= 0")
    after_cond_right = dace.InterstateEdge(condition="i > 0")
    sdfg.add_edge(guard_after, left_after, after_cond_left)
    sdfg.add_edge(guard_after, right_after, after_cond_right)
    sdfg.add_edge(left_after, merge_after, dace.InterstateEdge())
    sdfg.add_edge(right_after, merge_after, dace.InterstateEdge())

    t1 = guard_1.add_tasklet("t1", {}, {"b"}, "b = 1")
    a1 = guard_1.add_access("B")
    guard_1.add_edge(t1, "b", a1, None, dace.Memlet("B[0]"))

    t0 = guard_2.add_tasklet("t1", {}, {"b"}, "b = 0")
    a0 = guard_2.add_access("B")
    guard_2.add_edge(t0, "b", a0, None, dace.Memlet("B[0]"))

    a2 = left2_state.add_access("B")
    t2 = left2_state.add_tasklet("t2", {"b"}, {"c"}, "c = b")
    a3 = left2_state.add_access("C")
    left2_state.add_edge(a2, None, t2, "b", dace.Memlet("B[0]"))
    left2_state.add_edge(t2, "c", a3, None, dace.Memlet("C[0]"))

    a4 = right2_state.add_access("B")
    t3 = right2_state.add_tasklet("t3", {"b"}, {"c"}, "c = b + 1")
    a5 = right2_state.add_access("C")
    right2_state.add_edge(a4, None, t3, "b", dace.Memlet("B[0]"))
    right2_state.add_edge(t3, "c", a5, None, dace.Memlet("C[0]"))

    a6 = right1_state.add_access("B")
    t4 = right1_state.add_tasklet("t4", {"b"}, {"c"}, "c = b - 1")
    a7 = right1_state.add_access("C")
    right1_state.add_edge(a6, None, t4, "b", dace.Memlet("B[0]"))
    right1_state.add_edge(t4, "c", a7, None, dace.Memlet("C[0]"))

    a8 = left_after.add_access("B")
    t5 = left_after.add_tasklet("t5", {"b"}, {"c"}, "c = b * 2")
    a9 = left_after.add_access("C")
    left_after.add_edge(a8, None, t5, "b", dace.Memlet("B[0]"))
    left_after.add_edge(t5, "c", a9, None, dace.Memlet("C[0]"))

    a10 = right_after.add_access("B")
    t6 = right_after.add_tasklet("t6", {"b"}, {"c"}, "c = b * 3")
    a11 = right_after.add_access("C")
    right_after.add_edge(a10, None, t6, "b", dace.Memlet("B[0]"))
    right_after.add_edge(t6, "c", a11, None, dace.Memlet("C[0]"))

    if with_raising:
        Pipeline([ControlFlowRaising(), PruneEmptyConditionalBranches()]).apply_pass(sdfg, {})

    Pipeline([ScalarFission()]).apply_pass(sdfg, {})

    assert set(sdfg.arrays.keys()) == {"A", "B", "C"}


@pytest.mark.parametrize("with_raising", (False, True))
def test_branch_subscopes_fission(with_raising):
    sdfg = dace.SDFG("branch_subscope_fission")
    sdfg.add_symbol("i", dace.int32)
    sdfg.add_array("A", [2], dace.int32)
    sdfg.add_array("B", [1], dace.int32, transient=True)
    sdfg.add_array("C", [1], dace.int32)
    init_state = sdfg.add_state("init")
    guard_1 = sdfg.add_state("guard_1")
    guard_2 = sdfg.add_state("guard_2")
    right1_state = sdfg.add_state("right1")
    right2_state = sdfg.add_state("right2")
    left2_state = sdfg.add_state("left2")
    merge_1 = sdfg.add_state("merge_1")
    merge_2 = sdfg.add_state("merge_2")
    guard_after = sdfg.add_state("guard_after")
    left_after = sdfg.add_state("left_after")
    right_after = sdfg.add_state("right_after")
    merge_after = sdfg.add_state("merge_after")
    first_assign = dace.InterstateEdge(assignments={"i": "A[0]"})
    sdfg.add_edge(init_state, guard_1, first_assign)
    combined_assign_cond = dace.InterstateEdge(assignments={"i": "A[1]"}, condition="i > 0")
    sdfg.add_edge(guard_1, guard_2, combined_assign_cond)
    right_cond = dace.InterstateEdge(condition="i <= 0")
    left_2_cond = dace.InterstateEdge(condition="i <= 0")
    right_2_cond = dace.InterstateEdge(condition="i > 0")
    sdfg.add_edge(guard_1, right1_state, right_cond)
    sdfg.add_edge(guard_2, right2_state, right_2_cond)
    sdfg.add_edge(guard_2, left2_state, left_2_cond)
    sdfg.add_edge(right1_state, merge_1, dace.InterstateEdge())
    sdfg.add_edge(right2_state, merge_2, dace.InterstateEdge())
    sdfg.add_edge(left2_state, merge_2, dace.InterstateEdge())
    sdfg.add_edge(merge_2, merge_1, dace.InterstateEdge())
    sdfg.add_edge(merge_1, guard_after, dace.InterstateEdge())
    after_cond_left = dace.InterstateEdge(condition="i <= 0")
    after_cond_right = dace.InterstateEdge(condition="i > 0")
    sdfg.add_edge(guard_after, left_after, after_cond_left)
    sdfg.add_edge(guard_after, right_after, after_cond_right)
    sdfg.add_edge(left_after, merge_after, dace.InterstateEdge())
    sdfg.add_edge(right_after, merge_after, dace.InterstateEdge())

    t1 = guard_1.add_tasklet("t1", {}, {"b"}, "b = 1")
    a1 = guard_1.add_access("B")
    guard_1.add_edge(t1, "b", a1, None, dace.Memlet("B[0]"))

    t0 = guard_2.add_tasklet("t1", {}, {"b"}, "b = 0")
    a0 = guard_2.add_access("B")
    guard_2.add_edge(t0, "b", a0, None, dace.Memlet("B[0]"))

    a2 = left2_state.add_access("B")
    t2 = left2_state.add_tasklet("t2", {"b"}, {"c"}, "c = b")
    a3 = left2_state.add_access("C")
    left2_state.add_edge(a2, None, t2, "b", dace.Memlet("B[0]"))
    left2_state.add_edge(t2, "c", a3, None, dace.Memlet("C[0]"))

    a4 = right2_state.add_access("B")
    t3 = right2_state.add_tasklet("t3", {"b"}, {"c"}, "c = b + 1")
    a5 = right2_state.add_access("C")
    right2_state.add_edge(a4, None, t3, "b", dace.Memlet("B[0]"))
    right2_state.add_edge(t3, "c", a5, None, dace.Memlet("C[0]"))

    a6 = right1_state.add_access("B")
    t4 = right1_state.add_tasklet("t4", {"b"}, {"c"}, "c = b - 1")
    a7 = right1_state.add_access("C")
    right1_state.add_edge(a6, None, t4, "b", dace.Memlet("B[0]"))
    right1_state.add_edge(t4, "c", a7, None, dace.Memlet("C[0]"))

    t7 = guard_after.add_tasklet("t7", {}, {"b"}, "b = 5")
    a12 = guard_after.add_access("B")
    guard_after.add_edge(t7, "b", a12, None, dace.Memlet("B[0]"))

    a8 = left_after.add_access("B")
    t5 = left_after.add_tasklet("t5", {"b"}, {"c"}, "c = b * 2")
    a9 = left_after.add_access("C")
    left_after.add_edge(a8, None, t5, "b", dace.Memlet("B[0]"))
    left_after.add_edge(t5, "c", a9, None, dace.Memlet("C[0]"))

    a10 = right_after.add_access("B")
    t6 = right_after.add_tasklet("t6", {"b"}, {"c"}, "c = b * 3")
    a11 = right_after.add_access("C")
    right_after.add_edge(a10, None, t6, "b", dace.Memlet("B[0]"))
    right_after.add_edge(t6, "c", a11, None, dace.Memlet("C[0]"))

    a13 = merge_1.add_access("B")
    t8 = merge_1.add_tasklet("t8", {"b"}, {"c"}, "c = b + 1")
    a14 = merge_1.add_access("C")
    merge_1.add_edge(a13, None, t8, "b", dace.Memlet("B[0]"))
    merge_1.add_edge(t8, "c", a14, None, dace.Memlet("C[0]"))

    if with_raising:
        Pipeline([ControlFlowRaising(), PruneEmptyConditionalBranches()]).apply_pass(sdfg, {})

    Pipeline([ScalarFission()]).apply_pass(sdfg, {})

    assert set(sdfg.arrays.keys()) == {"A", "B", "C", "B_0", "B_1"}


def _build_outer_inner_scalar_sdfg():
    """Build a minimal SDFG that ``ScalarFission`` would rename, with the
    scalar carried across a NestedSDFG boundary.

    Shape:
      outer SDFG
        state s_init: A[0]   -> seed -> X (transient scalar, OUTER)
        state s_use:  X (read) -> NestedSDFG(in_conn='X', body reads inner X
                                              and writes inner Y)
                                  -> Y (transient scalar, OUTER)
                                  -> consumer tasklet -> B[0]
        state s_wb:   X (read) -> writeback into B[1]

    Plus the NestedSDFG carries ``X`` as a symbol_mapping entry to test the
    fifth requirement (symbol_mapping update on rename).
    """
    sdfg = dace.SDFG("cross_nsdfg_scalar")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    sdfg.add_scalar("X", dace.float64, transient=True)
    sdfg.add_scalar("Y", dace.float64, transient=True)
    sdfg.add_symbol("xsym", dace.int64)

    # s_init: write X from A[0]
    s_init = sdfg.add_state("s_init", is_start_block=True)
    a_r = s_init.add_read("A")
    x_w = s_init.add_write("X")
    seed = s_init.add_tasklet("seed", {"_in"}, {"_out"}, "_out = _in")
    s_init.add_edge(a_r, None, seed, "_in", dace.Memlet("A[0]"))
    s_init.add_edge(seed, "_out", x_w, None, dace.Memlet("X[0]"))

    # NestedSDFG body: read X, write Y = X * 2.0
    body = dace.SDFG("body")
    body.add_scalar("X", dace.float64)
    body.add_scalar("Y", dace.float64)
    body.add_symbol("xsym", dace.int64)
    bs = body.add_state("only", is_start_block=True)
    bx = bs.add_read("X")
    by = bs.add_write("Y")
    bt = bs.add_tasklet("mul", {"_in"}, {"_out"}, "_out = _in * 2.0")
    bs.add_edge(bx, None, bt, "_in", dace.Memlet("X[0]"))
    bs.add_edge(bt, "_out", by, None, dace.Memlet("Y[0]"))

    # s_use: X -> NestedSDFG -> Y -> consume -> B[0]
    s_use = s_init.parent.add_state("s_use")
    sdfg.add_edge(s_init, s_use, dace.InterstateEdge())
    x_r = s_use.add_read("X")
    y_w = s_use.add_access("Y")
    nsdfg = s_use.add_nested_sdfg(body, inputs={"X"}, outputs={"Y"}, symbol_mapping={"xsym": "xsym"})
    s_use.add_edge(x_r, None, nsdfg, "X", dace.Memlet("X[0]"))
    s_use.add_edge(nsdfg, "Y", y_w, None, dace.Memlet("Y[0]"))
    b_w0 = s_use.add_write("B")
    consume = s_use.add_tasklet("consume", {"_in"}, {"_out"}, "_out = _in + 1.0")
    s_use.add_edge(y_w, None, consume, "_in", dace.Memlet("Y[0]"))
    s_use.add_edge(consume, "_out", b_w0, None, dace.Memlet("B[0]"))

    # s_wb: write X back into B[1]
    s_wb = sdfg.add_state("s_wb")
    sdfg.add_edge(s_use, s_wb, dace.InterstateEdge())
    x_r2 = s_wb.add_read("X")
    b_w1 = s_wb.add_write("B")
    wb = s_wb.add_tasklet("wb", {"_in"}, {"_out"}, "_out = _in")
    s_wb.add_edge(x_r2, None, wb, "_in", dace.Memlet("X[0]"))
    s_wb.add_edge(wb, "_out", b_w1, None, dace.Memlet("B[1]"))

    sdfg.validate()
    return sdfg


def test_scalar_fission_propagates_rename_into_nsdfg():
    """Pin the cross-SDFG-rename bug in ``ScalarFission`` /
    ``PrivatizeScalarsAndArrays``: when the matcher renames a scalar that
    crosses a ``NestedSDFG`` boundary, it must update on EVERY side:

    * outer ``AccessNode.data``
    * outer arrays catalog
    * outer memlets referencing the scalar
    * NestedSDFG input/output **connector name** matching the scalar
    * NestedSDFG inner **arrays catalog** entry for the scalar
    * NestedSDFG inner ``AccessNode.data`` for every inner access
    * NestedSDFG inner memlets referencing the scalar
    * NestedSDFG ``symbol_mapping`` (both as key and value expression
      if the scalar appears there)

    Without all six updates the SDFG fails ``validate()``.

    This test forces an actual rename by inserting a SECOND dominating
    write to ``X`` (in ``s_use``), which makes ``ScalarFission`` split
    ``X`` into per-scope copies.
    """
    sdfg = _build_outer_inner_scalar_sdfg()
    # Force a non-trivial fission: add a second write to X inside s_use
    # AFTER the NestedSDFG reads it, so X has TWO dominating-write scopes
    # (s_init's write and s_use's write). The first dominating write's
    # shadowed reads + s_use's write trigger the rename path.
    s_use = next(s for s in sdfg.states() if s.label == "s_use")
    a_node = next(s for s in sdfg.states() if s.label == "s_init").nodes()
    # Take the last node in s_use (the B-write) and chain a second X write
    # off the consume tasklet so X gets written twice (once in init, once
    # in use), forcing the dominating-write split.
    y_an = next(n for n in s_use.nodes() if isinstance(n, dace.nodes.AccessNode) and n.data == "Y")
    x_w2 = s_use.add_access("X")
    set_one = s_use.add_tasklet("set_one", {"_in"}, {"_out"}, "_out = _in + 1.0")
    s_use.add_edge(y_an, None, set_one, "_in", dace.Memlet("Y[0]"))
    s_use.add_edge(set_one, "_out", x_w2, None, dace.Memlet("X[0]"))
    sdfg.validate()

    pre_arrays_outer = set(sdfg.arrays.keys())
    nsdfg_node = next(n for n in s_use.nodes() if isinstance(n, dace.nodes.NestedSDFG))
    pre_arrays_inner = set(nsdfg_node.sdfg.arrays.keys())

    PrivatizeScalarsAndArrays().apply_pass(sdfg, {})

    # ScalarFission must rename X under the dominating-write shape.
    post_arrays_outer = set(sdfg.arrays.keys())
    new_arrays = post_arrays_outer - pre_arrays_outer
    assert new_arrays, (
        "ScalarFission must rename X under a second-dominating-write shape; "
        f"no new arrays created (have {post_arrays_outer})."
    )
    assert all(n.startswith("X") for n in new_arrays), f"unexpected new arrays {new_arrays}"

    # Cross-NSDFG contract: every cross edge into or out of the NSDFG
    # must (a) reference an outer AccessNode whose data exists in the
    # outer arrays catalog, and (b) the connector name on the NSDFG side
    # must EQUAL the outer AccessNode's data (DaCe binds connector -> inner
    # descriptor by name), and (c) the inner arrays catalog must contain
    # that name (no dangling descriptor).
    for e in s_use.in_edges(nsdfg_node):
        if not isinstance(e.src, dace.nodes.AccessNode):
            continue
        if e.src.data == "A":  # cross edges from the unrelated A array don't apply
            continue
        outer_name = e.src.data
        conn_name = e.dst_conn
        assert outer_name in sdfg.arrays, f"outer array {outer_name!r} not in catalog"
        assert conn_name == outer_name, (
            f"NestedSDFG input connector {conn_name!r} does not match outer "
            f"AccessNode data {outer_name!r}; cross-NSDFG rename failed"
        )
        assert conn_name in nsdfg_node.sdfg.arrays, (
            f"inner arrays catalog missing {conn_name!r}; cross-NSDFG rename did not propagate the descriptor"
        )
    # The inner SDFG must contain NO dangling AccessNode whose data was
    # removed from its arrays catalog.
    for st in nsdfg_node.sdfg.states():
        for an in st.data_nodes():
            assert an.data in nsdfg_node.sdfg.arrays, f"inner AccessNode {an.data!r} not in inner arrays catalog"
    # Final invariant: the SDFG must validate end-to-end.
    sdfg.validate()


def ordering_edge_between_writes_sdfg() -> dace.SDFG:
    """Two real writes to ``s``, with an ordering edge landing on the second one's node.

    The eigh_test shape: the empty memlet transfers nothing, so the node it reaches is a READ of the
    preceding write, not a write of its own.
    """
    sdfg = dace.SDFG("ordering_edge_between_writes")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    sdfg.add_scalar("order", dace.float64, transient=True)

    state = sdfg.add_state("main", is_start_block=True)
    a_read = state.add_read("A")
    written = state.add_access("s")
    ordered = state.add_access("s")
    order_src = state.add_access("order")
    out_write = state.add_write("out")

    init = state.add_tasklet("init", {"i"}, {"o"}, "o = i * 2.0")
    side = state.add_tasklet("side", {"i"}, {"o"}, "o = i")
    consumer = state.add_tasklet("consumer", {"i"}, {"o"}, "o = i + 1.0")

    state.add_edge(a_read, None, init, "i", dace.Memlet("A[0]"))
    state.add_edge(init, "o", written, None, dace.Memlet("s[0]"))
    state.add_edge(a_read, None, side, "i", dace.Memlet("A[0]"))
    state.add_edge(side, "o", order_src, None, dace.Memlet("order[0]"))
    state.add_edge(written, None, ordered, None, dace.Memlet())
    state.add_edge(order_src, None, ordered, None, dace.Memlet())
    state.add_edge(ordered, None, consumer, "i", dace.Memlet("s[0]"))
    state.add_edge(consumer, "o", out_write, None, dace.Memlet("out[0]"))

    second = sdfg.add_state_after(state, "second")
    reread = second.add_read("s")
    tail = second.add_tasklet("tail", {"i"}, {"o"}, "o = i")
    second.add_edge(reread, None, tail, "i", dace.Memlet("s[0]"))
    second.add_edge(tail, "o", second.add_write("out"), None, dace.Memlet("out[0]"))
    return sdfg


def assert_memlets_name_an_endpoint(sdfg: dace.SDFG) -> None:
    """Every data memlet names the container of the AccessNode it touches."""
    for sub in sdfg.all_sdfgs_recursive():
        for state in sub.states():
            for edge in state.edges():
                if edge.data.data is None:
                    continue
                endpoints = [n.data for n in (edge.src, edge.dst) if isinstance(n, dace.nodes.AccessNode)]
                assert not endpoints or edge.data.data in endpoints, (
                    f"{state.label}: memlet {edge.data.data} on {edge.src} -> {edge.dst} names no endpoint"
                )


def test_ordering_edge_does_not_start_a_version():
    """An access node reached only by empty memlets is not a dominating write.

    Treating it as one split ``s`` into two versions, left a memlet naming the first while its node
    carried the second, and versioned the later read onto a container nothing writes.
    """
    sdfg = ordering_edge_between_writes_sdfg()
    sdfg.validate()
    before = set(sdfg.arrays.keys())

    Pipeline([ScalarFission()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert_memlets_name_an_endpoint(sdfg)

    minted = set(sdfg.arrays.keys()) - before
    assert not minted, f"the ordering edge is not a write, so nothing may be versioned: {sorted(minted)}"

    A = np.array([3.0], dtype=np.float64)
    out = np.zeros(1, dtype=np.float64)
    sdfg(A=A, out=out)
    assert out[0] == 6.0, f"got {out[0]}"


def test_rename_access_follows_an_earlier_version():
    """The rename guard must accept a memlet already pointing at an earlier version of the name.

    A node renamed twice in one pass no longer carries the ORIGINAL container on its memlets, and a
    guard comparing only against that name skips them -- leaving an edge whose memlet matches
    neither endpoint.
    """
    sdfg = dace.SDFG("rename_alias")
    sdfg.add_scalar("s", dace.float64, transient=True)
    sdfg.add_scalar("s_0", dace.float64, transient=True)
    sdfg.add_scalar("s_1", dace.float64, transient=True)
    state = sdfg.add_state("main", is_start_block=True)
    node = state.add_access("s_0")
    sink = state.add_tasklet("sink", {"i"}, {}, "pass")
    state.add_edge(node, None, sink, "i", dace.Memlet("s_0[0]"))

    rename_access(state, node, {"s", "s_0"}, "s_1")

    assert state.out_edges(node)[0].data.data == "s_1", "a memlet on an already-renamed node stayed stale"


def test_scalar_read_by_a_branch_condition_is_private_to_each_loop():
    """Two loops each set the guard ``c = A[i] > 0.5`` and branch on it, as CloudSC's demoted ``if_cond`` scalars do.

    The condition reads ``c`` on entry to the conditional, after that iteration's write: each loop gets its own version,
    and both loops map. Without the condition counted as a read, the writes shadowed nothing and ``c`` stayed one
    container shared by the loops.
    """
    sdfg = dace.SDFG("scalar_read_by_a_branch_condition")
    sdfg.add_symbol("N", dace.int64)
    for name in ("A", "B", "C"):
        sdfg.add_array(name, ["N"], dace.float64)
    sdfg.add_scalar("c", dace.bool, transient=True)
    previous = None
    for out, value in (("B", "1.0"), ("C", "2.0")):
        loop = LoopRegion(f"loop_{out}", "i < N", "i", "i = 0", "i = i + 1")
        sdfg.add_node(loop, is_start_block=previous is None)
        if previous is not None:
            sdfg.add_edge(previous, loop, dace.InterstateEdge())
        guard = loop.add_state(f"guard_{out}", is_start_block=True)
        test = guard.add_tasklet("test", {"a"}, {"o"}, "o = a > 0.5")
        guard.add_edge(guard.add_read("A"), None, test, "a", dace.Memlet("A[i]"))
        guard.add_edge(test, "o", guard.add_write("c"), None, dace.Memlet("c[0]"))
        cond = ConditionalBlock(f"if_{out}")
        branch = ControlFlowRegion(f"then_{out}")
        body = branch.add_state(f"set_{out}", is_start_block=True)
        store = body.add_tasklet("store", {}, {"o"}, f"o = {value}")
        body.add_edge(store, "o", body.add_write(out), None, dace.Memlet(f"{out}[i]"))
        cond.add_branch(dace.properties.CodeBlock("c"), branch)
        loop.add_node(cond)
        loop.add_edge(guard, cond, dace.InterstateEdge())
        previous = loop
    sdfg.validate()

    assert Pipeline([ScalarFission()]).apply_pass(sdfg, {})["ScalarFission"]["c"] == {"c_0", "c_1"}
    sdfg.validate()
    assert sdfg.apply_transformations_repeated(LoopToMap) == 2, "each loop owns its version of c and maps"

    A = np.arange(16, dtype=np.float64) / 15.0
    B, C = np.zeros_like(A), np.zeros_like(A)
    sdfg(A=A, B=B, C=C, N=A.size)
    assert np.array_equal(B, np.where(A > 0.5, 1.0, 0.0))
    assert np.array_equal(C, np.where(A > 0.5, 2.0, 0.0))


def test_an_access_in_two_write_scopes_leaves_the_scalar_whole():
    """A read the analysis files under two writes (CloudSC's ``llo1``, read after a conditional whose branches write it
    inside nested loops) can carry only one version's name, so it would read one branch's value after the other ran.
    ScalarFission must then leave the container whole."""
    sdfg = dace.SDFG("access_in_two_scopes")
    sdfg.add_array("R", [1], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    writes = []
    previous = None
    for value in ("1.0", "2.0"):
        state = sdfg.add_state(f"write_{value[0]}", is_start_block=previous is None)
        if previous is not None:
            sdfg.add_edge(previous, state, dace.InterstateEdge())
        tasklet = state.add_tasklet("w", {}, {"o"}, f"o = {value}")
        node = state.add_write("t")
        state.add_edge(tasklet, "o", node, None, dace.Memlet("t[0]"))
        writes.append((state, node))
        previous = state
    end = sdfg.add_state_after(previous, "end")
    read = end.add_read("t")
    tasklet = end.add_tasklet("r", {"x"}, {"o"}, "o = x")
    end.add_edge(read, None, tasklet, "x", dace.Memlet("t[0]"))
    end.add_edge(tasklet, "o", end.add_write("R"), None, dace.Memlet("R[0]"))
    scopes = {"t": {writes[0]: {writes[0], (end, read)}, writes[1]: {writes[1], (end, read)}}}

    renamed = ScalarFission().apply_pass(sdfg, {"FissionableScalarWriteShadowScopes": {sdfg.cfg_id: scopes}})
    assert not renamed, f"an access shared by two scopes must not be versioned, got {renamed}"
    assert read.data == "t" and all(node.data == "t" for _, node in writes)


def test_privatize_loop_local_undominated_through_map_scope():
    """A loop-local scalar accumulated through a MAP scope (WCR write via ``map_exit``),
    written in both branches of a conditional (undominated / ``None`` write-scope) and
    read after the merge, must be privatized WITHOUT leaving an ``IN_x``/``OUT_x`` name
    mismatch across the map's exit. The undominated privatization path must rename the
    FULL memlet path (inner ``tasklet->exit`` edge AND outer ``exit->access-node`` edge),
    not just the immediate edge -- otherwise the scope node's pass-through data keeps the
    old name and the SDFG fails validation. Regression: polybench ``durbin`` (loop-local
    reduction accumulator ``sum``). A scalar that one loop alone holds has nothing to split and keeps its name.
    """
    from dace.sdfg.state import LoopRegion

    sdfg = dace.SDFG("durbin_undominated_through_map")
    sdfg.add_array("data", [8, 8], dace.float64)
    sdfg.add_array("out", [2, 8], dace.float64)
    sdfg.add_scalar("acc", dace.float64, transient=True)
    previous = None
    for part in range(2):
        loop = LoopRegion(f"loop_{part}", "i < 8", "i", "i = 0", "i = i + 1")
        sdfg.add_node(loop, is_start_block=previous is None)
        if previous is not None:
            sdfg.add_edge(previous, loop, dace.InterstateEdge())
        previous = loop
        guard = loop.add_state("guard", is_start_block=True)
        brA = loop.add_state("brA")
        brB = loop.add_state("brB")
        after = loop.add_state("after")
        loop.add_edge(guard, brA, dace.InterstateEdge(condition="i > 0"))
        loop.add_edge(guard, brB, dace.InterstateEdge(condition="i <= 0"))
        loop.add_edge(brA, after, dace.InterstateEdge())
        loop.add_edge(brB, after, dace.InterstateEdge())
        for state in (brA, brB):
            d = state.add_access("data")
            me, mx = state.add_map("m", dict(k="0:8"))
            t = state.add_tasklet("acc", {"d"}, {"a"}, "a = d")
            a = state.add_access("acc")
            state.add_memlet_path(d, me, t, dst_conn="d", memlet=dace.Memlet("data[i, k]"))
            state.add_memlet_path(t, mx, a, src_conn="a", memlet=dace.Memlet("acc[0]", wcr="lambda x, y: x + y"))
        ra = after.add_access("acc")
        tr = after.add_tasklet("rd", {"a"}, {"o"}, "o = a")
        ro = after.add_access("out")
        after.add_edge(ra, None, tr, "a", dace.Memlet("acc[0]"))
        after.add_edge(tr, "o", ro, None, dace.Memlet(f"out[{part}, i]"))
    sdfg.validate()

    Pipeline([ScalarFission()]).apply_pass(sdfg, {})

    # Each loop has its own scalar (undominated path) ...
    written = [{n.data for s in loop.states() for n in s.data_nodes() if s.in_degree(n)} - {"out"} for loop in sdfg]
    assert len(written[0]) == len(written[1]) == 1 and written[0] != written[1]
    # ... and the FULL memlet path was renamed, so the SDFG still validates (no
    # IN_x(old)/OUT_x(new) mismatch across the map exit).
    sdfg.validate()


def test_a_scalar_one_scope_holds_keeps_its_name():
    """Every application renamed it again, so a fixpoint around the pass never settled (cloudsc zcdmax)."""
    sdfg = dace.SDFG("one_scope")
    sdfg.add_array("out", [8], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    loop = LoopRegion("loop", "i < 8", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    choice = ConditionalBlock("choice")
    loop.add_node(choice, is_start_block=True)
    for value, condition in ((1.0, CodeBlock("i > 3")), (2.0, None)):
        branch = ControlFlowRegion(f"branch_{value:.0f}", sdfg=sdfg)
        choice.add_branch(condition, branch)
        arm = branch.add_state(is_start_block=True)
        arm.add_edge(
            arm.add_tasklet("w", {}, {"o"}, f"o = {value}"), "o", arm.add_write("t"), None, dace.Memlet("t[0]")
        )
    after = loop.add_state_after(choice, "after")
    after.add_nedge(after.add_read("t"), after.add_write("out"), dace.Memlet("out[i]"))
    PrivatizeScalarsAndArrays().apply_pass(sdfg, {})
    assert set(sdfg.arrays) == {"out", "t"}


def loop_region_versions_sdfg(condition: str) -> dace.SDFG:
    """``for i in <condition>: A = 1; out[0] = A; A = 2; out[1] = A`` then ``out[2] = A``.

    Every top-level block is a ``LoopRegion``, so the read in ``end`` has a dominating write only
    if a region may be one. Both body writes are also read in their own state, so neither is a
    fake shadow of the other.
    """
    tag = "".join(c if c.isalnum() else "_" for c in condition)
    sdfg = dace.SDFG(f"loop_region_scalar_versions_{tag}")
    sdfg.add_array("out", [3], dace.float64)
    sdfg.add_scalar("A", dace.float64, transient=True)

    loop = LoopRegion("loop", condition, "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    previous = None
    for idx, value in enumerate((1.0, 2.0)):
        state = loop.add_state(f"body{idx}", is_start_block=previous is None)
        if previous is not None:
            loop.add_edge(previous, state, dace.InterstateEdge())
        previous = state
        access = state.add_access("A")
        writer = state.add_tasklet(f"w{idx}", {}, {"a"}, f"a = {value}")
        reader = state.add_tasklet(f"r{idx}", {"a"}, {"o"}, "o = a")
        out = state.add_access("out")
        state.add_edge(writer, "a", access, None, dace.Memlet("A[0]"))
        state.add_edge(access, None, reader, "a", dace.Memlet("A[0]"))
        state.add_edge(reader, "o", out, None, dace.Memlet(f"out[{idx}]"))

    end = sdfg.add_state("end")
    sdfg.add_edge(loop, end, dace.InterstateEdge())
    end_read = end.add_access("A")
    end_tasklet = end.add_tasklet("re", {"a"}, {"o"}, "o = a")
    end_out = end.add_access("out")
    end.add_edge(end_read, None, end_tasklet, "a", dace.Memlet("A[0]"))
    end.add_edge(end_tasklet, "o", end_out, None, dace.Memlet("out[2]"))

    sdfg.validate()
    return sdfg


def test_loop_region_write_versions_scalar():
    """The last write of a provably nonempty loop body roots the read after the loop.

    Without that, the read in ``end`` is undominated and the two body writes are coarsened into
    its scope, leaving one equivalence class and nothing to version.
    """
    sdfg = loop_region_versions_sdfg("i < 10")
    renamed = Pipeline([ScalarFission()]).apply_pass(sdfg, {})["ScalarFission"]
    sdfg.validate()
    assert len(renamed["A"]) == 2, f"expected one container per body write, got {dict(renamed)}"


@pytest.mark.parametrize("condition, trips", (("i < 10", 10), ("i < 0", 0)))
def test_loop_region_write_versions_scalar_value_preserving(condition, trips):
    want = np.array([1.0, 2.0, 2.0] if trips else [0.0, 0.0, 0.0])

    reference = loop_region_versions_sdfg(condition)
    reference.name = f"scalar_fission_region_reference_{trips}"
    base = np.zeros(3)
    reference.compile()(out=base)
    assert np.allclose(base, want, rtol=1e-12, atol=1e-12), "fixture does not compute what the test claims"

    sdfg = loop_region_versions_sdfg(condition)
    sdfg.name = f"scalar_fission_region_value_{trips}"
    Pipeline([ScalarFission()]).apply_pass(sdfg, {})
    got = np.zeros(3)
    sdfg.compile()(out=got)
    assert np.allclose(got, want, rtol=1e-12, atol=1e-12)


def wcr_loop_accumulator_sdfg(name):
    """``acc = 100``; ``chk[0] = acc``; then for i: ``acc += A[i]``; ``out[i] = acc``.

    The in-loop read of ``acc`` is dominated by the WCR write inside the loop body, so that
    write becomes its own write-scope key. It is a read-modify-write, though: versioning it
    restarts the accumulator from never-written storage and drops the seed.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("chk", [1], dace.float64)
    sdfg.add_array("out", [8], dace.float64)
    sdfg.add_scalar("acc", dace.float64, transient=True)

    init = sdfg.add_state("init", is_start_block=True)
    t_seed = init.add_tasklet("seed", {}, {"o"}, "o = 100.0")
    init.add_edge(t_seed, "o", init.add_access("acc"), None, dace.Memlet("acc[0]"))

    # A read of the seed, so the seeding write is a write-scope of its own and the fission
    # path (more than one dominating scope) is actually reached.
    pre = sdfg.add_state("pre")
    sdfg.add_edge(init, pre, dace.InterstateEdge())
    t_peek = pre.add_tasklet("peek", {"i"}, {"o"}, "o = i")
    pre.add_edge(pre.add_read("acc"), None, t_peek, "i", dace.Memlet("acc[0]"))
    pre.add_edge(t_peek, "o", pre.add_write("chk"), None, dace.Memlet("chk[0]"))

    loop = LoopRegion("loop", "i < 8", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(pre, loop, dace.InterstateEdge())

    body = loop.add_state("body", is_start_block=True)
    t_add = body.add_tasklet("add", {"a"}, {"o"}, "o = a")
    body.add_edge(body.add_read("A"), None, t_add, "a", dace.Memlet("A[i]"))
    body.add_edge(t_add, "o", body.add_access("acc"), None, dace.Memlet("acc[0]", wcr="lambda x, y: x + y"))

    tail = loop.add_state("tail")
    loop.add_edge(body, tail, dace.InterstateEdge())
    t_store = tail.add_tasklet("store", {"a"}, {"o"}, "o = a")
    tail.add_edge(tail.add_read("acc"), None, t_store, "a", dace.Memlet("acc[0]"))
    tail.add_edge(t_store, "o", tail.add_write("out"), None, dace.Memlet("out[i]"))

    sdfg.validate()
    return sdfg


def wcr_between_plain_writes_sdfg(name, wcr):
    """``s = A[0]``; ``m1 = s``; ``s <op>= 2``; ``m2 = s``; ``s = 5``; ``out = s``.

    Three dominating write-scopes, the middle one a read-modify-write when ``wcr`` is set.

    :param name: SDFG name.
    :param wcr: Write-conflict-resolution lambda source for the middle write, or ``None`` for a
                plain (killing) write.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("m1", [1], dace.float64)
    sdfg.add_array("m2", [1], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)

    init = sdfg.add_state("init", is_start_block=True)
    t_init = init.add_tasklet("t_init", {"i"}, {"o"}, "o = i")
    init.add_edge(init.add_read("A"), None, t_init, "i", dace.Memlet("A[0]"))
    init.add_edge(t_init, "o", init.add_access("s"), None, dace.Memlet("s[0]"))

    peek1 = sdfg.add_state("peek1")
    sdfg.add_edge(init, peek1, dace.InterstateEdge())
    t_p1 = peek1.add_tasklet("t_p1", {"i"}, {"o"}, "o = i")
    peek1.add_edge(peek1.add_read("s"), None, t_p1, "i", dace.Memlet("s[0]"))
    peek1.add_edge(t_p1, "o", peek1.add_write("m1"), None, dace.Memlet("m1[0]"))

    upd = sdfg.add_state("upd")
    sdfg.add_edge(peek1, upd, dace.InterstateEdge())
    t_upd = upd.add_tasklet("t_upd", {}, {"o"}, "o = 2.0")
    upd.add_edge(t_upd, "o", upd.add_access("s"), None, dace.Memlet("s[0]", wcr=wcr))

    peek2 = sdfg.add_state("peek2")
    sdfg.add_edge(upd, peek2, dace.InterstateEdge())
    t_p2 = peek2.add_tasklet("t_p2", {"i"}, {"o"}, "o = i")
    peek2.add_edge(peek2.add_read("s"), None, t_p2, "i", dace.Memlet("s[0]"))
    peek2.add_edge(t_p2, "o", peek2.add_write("m2"), None, dace.Memlet("m2[0]"))

    reset = sdfg.add_state("reset")
    sdfg.add_edge(peek2, reset, dace.InterstateEdge())
    t_reset = reset.add_tasklet("t_reset", {}, {"o"}, "o = 5.0")
    reset.add_edge(t_reset, "o", reset.add_access("s"), None, dace.Memlet("s[0]"))

    use = sdfg.add_state("use")
    sdfg.add_edge(reset, use, dace.InterstateEdge())
    t_use = use.add_tasklet("t_use", {"i"}, {"o"}, "o = i")
    use.add_edge(use.add_read("s"), None, t_use, "i", dace.Memlet("s[0]"))
    use.add_edge(t_use, "o", use.add_write("out"), None, dace.Memlet("out[0]"))

    sdfg.validate()
    return sdfg


def test_wcr_accumulator_in_loop_not_versioned():
    """A WCR accumulator whose result is read inside the loop must not be versioned.

    Without the guard the pass split ``acc`` into ``acc``/``acc_0``/``acc_1``; the loop then
    accumulated into the never-seeded ``acc_1`` and produced ``[1, 3, 6, ... 36]`` instead of
    ``[101, 103, 106, ... 136]`` -- the seed was silently dropped.
    """
    sdfg = wcr_loop_accumulator_sdfg("wcr_loop_accumulator")
    before = set(sdfg.arrays.keys())

    Pipeline([ScalarFission()]).apply_pass(sdfg, {})
    sdfg.validate()

    A = np.arange(1.0, 9.0, dtype=np.float64)
    chk = np.zeros(1, dtype=np.float64)
    out = np.zeros(8, dtype=np.float64)
    sdfg(A=A, chk=chk, out=out)
    assert np.allclose(out, 100.0 + np.cumsum(A)), f"WCR accumulator computed {out.tolist()}"
    assert chk[0] == 100.0
    assert set(sdfg.arrays.keys()) == before, (
        f"ScalarFission versioned a WCR accumulator: {sorted(set(sdfg.arrays.keys()) - before)}"
    )


def test_wcr_write_between_plain_writes_not_versioned():
    """A WCR write between two plain writes must not start a version.

    Without the guard the three scopes became ``s``/``s_0``/``s_1``/``s_2``, the ``CR: Product``
    combined against never-written storage and ``m2`` came out ``0.0`` instead of ``6.0``. The
    trailing plain write is a legitimate version boundary, but the chain it would cut runs
    through the WCR write, so the whole container is left alone.
    """
    sdfg = wcr_between_plain_writes_sdfg("wcr_between_plain", "lambda x, y: x * y")
    before = set(sdfg.arrays.keys())

    Pipeline([ScalarFission()]).apply_pass(sdfg, {})
    sdfg.validate()

    A = np.array([3.0], dtype=np.float64)
    m1 = np.zeros(1, dtype=np.float64)
    m2 = np.zeros(1, dtype=np.float64)
    out = np.zeros(1, dtype=np.float64)
    sdfg(A=A, m1=m1, m2=m2, out=out)
    assert (m1[0], m2[0], out[0]) == (3.0, 6.0, 5.0), f"got {m1[0]}, {m2[0]}, {out[0]}"
    assert set(sdfg.arrays.keys()) == before, (
        f"ScalarFission versioned a WCR-updated scalar: {sorted(set(sdfg.arrays.keys()) - before)}"
    )


def test_plain_writes_still_fission():
    """Guard against over-reach: the same shape with a plain middle write MUST still fission."""
    sdfg = wcr_between_plain_writes_sdfg("plain_between_plain", None)
    before = set(sdfg.arrays.keys())

    Pipeline([ScalarFission()]).apply_pass(sdfg, {})
    sdfg.validate()

    assert set(sdfg.arrays.keys()) - before, "plain dominating writes must still be versioned"

    A = np.array([3.0], dtype=np.float64)
    m1 = np.zeros(1, dtype=np.float64)
    m2 = np.zeros(1, dtype=np.float64)
    out = np.zeros(1, dtype=np.float64)
    sdfg(A=A, m1=m1, m2=m2, out=out)
    assert (m1[0], m2[0], out[0]) == (3.0, 2.0, 5.0), f"got {m1[0]}, {m2[0]}, {out[0]}"


def staging_copy_through_map_sdfg(name: str = "staging_copy") -> dace.SDFG:
    """``c`` written outside a map and staged into a second access node INSIDE it.

    Both accesses are dominating writes of one container, so fission versions them apart -- which
    is the only shape where the two ends of a staging copy stop sharing a name.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_scalar("c", dace.float64, transient=True)
    state = sdfg.add_state("main")

    seed = state.add_tasklet("seed", {}, {"o"}, "o = 2.0")
    outer = state.add_access("c")
    state.add_edge(seed, "o", outer, None, dace.Memlet("c[0]"))

    me, mx = state.add_map("m", {"i": "0:8"})
    inner = state.add_access("c")
    body = state.add_tasklet("use", {"x"}, {"o"}, "o = x + i")
    write = state.add_write("A")

    state.add_edge(outer, None, me, "IN_c", dace.Memlet("c[0]"))
    me.add_in_connector("IN_c")
    me.add_out_connector("OUT_c")
    state.add_edge(me, "OUT_c", inner, None, dace.Memlet("c[0]"))
    state.add_edge(inner, None, body, "x", dace.Memlet("c[0]"))
    state.add_edge(body, "o", mx, "IN_A", dace.Memlet("A[i]"))
    mx.add_in_connector("IN_A")
    mx.add_out_connector("OUT_A")
    state.add_edge(mx, "OUT_A", write, None, dace.Memlet("A[0:8]"))
    return sdfg


def test_a_versioned_staging_copy_keeps_its_boundary_memlet_on_the_outer_container():
    """Fissioning the two ends of a staging copy must leave every memlet naming an endpoint.

    A memlet records which SIDE of the copy its ``data`` names (``_is_data_src``). While both ends
    share one name the flag cannot be wrong; versioning them apart is exactly when it can, and
    ``align_memlet`` trusts it to decide a boundary memlet needs no realignment. Carried over
    unchanged, it made memlet propagation stamp the INNER version onto the edge LEAVING the outer
    access node -- an edge naming neither endpoint, which validation rejects.
    """
    from dace.sdfg.propagation import propagate_memlets_sdfg

    sdfg = staging_copy_through_map_sdfg()
    Pipeline([ScalarFission()]).apply_pass(sdfg, {})
    propagate_memlets_sdfg(sdfg)
    sdfg.validate()

    state = next(iter(sdfg.states()))
    entry = next(n for n in state.nodes() if isinstance(n, dace.sdfg.nodes.MapEntry))
    boundary = state.in_edges(entry)
    assert len(boundary) == 1, f"expected one edge into the map entry, got {len(boundary)}"
    edge = boundary[0]
    assert edge.data.data == edge.src.data, (
        f"boundary memlet names {edge.data.data!r}, but the access node it leaves is {edge.src.data!r}"
    )

    out = np.zeros(8, dtype=np.float64)
    sdfg(A=out)
    assert np.allclose(out, 2.0 + np.arange(8)), f"got {out}"


@dace.program
def inner_loop_last_value(out: dace.float64[3]):
    for lv in range(3):
        rho = 0.0
        for it in range(4):
            rho = it + 1.0
        out[lv] = rho


def test_a_scalar_live_out_of_an_inner_loop_keeps_its_last_value():
    """A scalar reset in an outer loop, updated in an inner loop and read after it is one value across both
    loops. Privatizing it per innermost loop bound the read to the reset, which zeroed amg_setup's ``rho``."""
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = inner_loop_last_value.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    out = np.zeros(3)
    sdfg(out=out)
    assert np.array_equal(out, np.full(3, 4.0)), out


def _branchy_loop(sdfg: dace.SDFG, name: str, threshold: float, then_value: str, out: str, scale: float) -> LoopRegion:
    """``for i: if A[i] > threshold: t = then_value else: t = A[i]; out[i] = scale * t``."""
    loop = LoopRegion(name, "i < N", "i", "i = 0", "i = i + 1")
    cond = ConditionalBlock(f"{name}_if")
    for condition, value in ((f"A[i] > {threshold}", then_value), (None, "a")):
        branch = ControlFlowRegion(f"{name}_branch_{len(cond.branches)}")
        state = branch.add_state(is_start_block=True)
        write = state.add_tasklet("set_t", {"a"} if value == "a" else set(), {"o"}, f"o = {value}")
        if value == "a":
            state.add_edge(state.add_read("A"), None, write, "a", dace.Memlet("A[i]"))
        state.add_edge(write, "o", state.add_write("t"), None, dace.Memlet("t[0]"))
        cond.add_branch(None if condition is None else dace.properties.CodeBlock(condition), branch)
    loop.add_node(cond, is_start_block=True)
    use = loop.add_state(f"{name}_use")
    loop.add_edge(cond, use, dace.InterstateEdge())
    consume = use.add_tasklet("use_t", {"x"}, {"o"}, f"o = {scale} * x")
    use.add_edge(use.add_read("t"), None, consume, "x", dace.Memlet("t[0]"))
    use.add_edge(consume, "o", use.add_write(out), None, dace.Memlet(f"{out}[i]"))
    return loop


def test_scalar_written_in_every_branch_is_private_to_each_loop():
    """Two loops each set the scalar ``t`` in both arms of an if/else and then read it, as CloudSC's ``ZFAC`` is.

    Every path through each conditional writes ``t``, so its reads see that iteration's write: each loop gets its own
    version, and both loops map. Treated as live-in, ``t`` stayed one container shared by the loops and neither mapped.
    """
    sdfg = dace.SDFG("scalar_written_in_every_branch")
    sdfg.add_symbol("N", dace.int64)
    for name in ("A", "B", "C"):
        sdfg.add_array(name, ["N"], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    first = _branchy_loop(sdfg, "first", 0.5, "1.0", "B", 2.0)
    second = _branchy_loop(sdfg, "second", 0.25, "3.0", "C", 1.0)
    sdfg.add_node(first, is_start_block=True)
    sdfg.add_node(second)
    sdfg.add_edge(first, second, dace.InterstateEdge())
    sdfg.validate()

    Pipeline([ScalarFission()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert sdfg.apply_transformations_repeated(LoopToMap) == 2, "each loop owns its version of t and maps"

    A = np.arange(16, dtype=np.float64) / 15.0
    B, C = np.zeros_like(A), np.zeros_like(A)
    sdfg(A=A, B=B, C=C, N=A.size)
    assert np.array_equal(B, 2.0 * np.where(A > 0.5, 1.0, A))
    assert np.array_equal(C, np.where(A > 0.25, 3.0, A))


def test_a_scalar_private_to_each_branch_of_a_nested_sdfg_is_versioned():
    """The fission covers every SDFG of the tree: a nested SDFG whose two branches each write ``s`` before reading it
    in a map gets one version per branch (CloudSC's ``zdtdp``, which a later nesting of each branch's map could not
    keep local while both branches shared the name)."""
    inner = dace.SDFG("inner")
    inner.add_array("out", [8], dace.float64)
    inner.add_scalar("c", dace.int32)
    inner.add_scalar("s", dace.float64, transient=True)
    guard = ConditionalBlock("guard")
    inner.add_node(guard, is_start_block=True)
    for k, cond in enumerate(("c > 0", None)):
        branch = ControlFlowRegion(f"branch_{k}")
        guard.add_branch(CodeBlock(cond) if cond else None, branch)
        state = branch.add_state("body", is_start_block=True)
        entry, exit_ = state.add_map("m", {"i": "0:8"})
        produce = state.add_tasklet("produce", {}, {"o"}, f"o = {k}.0 + i")
        consume = state.add_tasklet("consume", {"a"}, {"o"}, "o = a * 2")
        value = state.add_access("s")
        state.add_nedge(entry, produce, dace.Memlet())
        state.add_edge(produce, "o", value, None, dace.Memlet("s[0]"))
        state.add_edge(value, None, consume, "a", dace.Memlet("s[0]"))
        state.add_memlet_path(consume, exit_, state.add_write("out"), src_conn="o", memlet=dace.Memlet("out[i]"))

    sdfg = dace.SDFG("nested_branch_scalars")
    sdfg.add_array("out", [8], dace.float64)
    sdfg.add_scalar("c", dace.int32)
    outer = sdfg.add_state("outer", is_start_block=True)
    nested = outer.add_nested_sdfg(inner, {"c": None}, {"out": None})
    outer.add_edge(outer.add_read("c"), None, nested, "c", dace.Memlet("c[0]"))
    outer.add_edge(nested, "out", outer.add_write("out"), None, dace.Memlet("out[0:8]"))
    sdfg.validate()

    PrivatizeScalarsAndArrays().apply_pass(sdfg, {})
    names = [node.data for state in inner.states() for node in state.data_nodes() if node.data.startswith("s")]
    assert len(names) == 2 and len(set(names)) == 2, names
    sdfg.validate()

    out = np.zeros(8)
    sdfg(out=out, c=np.int32(1))
    assert np.allclose(out, 2 * np.arange(8))
    sdfg(out=out, c=np.int32(0))
    assert np.allclose(out, 2 * (1.0 + np.arange(8)))


if __name__ == "__main__":
    test_scalar_written_in_every_branch_is_private_to_each_loop()
    test_scalar_fission(False)
    test_branch_subscopes_nofission(False)
    test_branch_subscopes_fission(False)
    test_scalar_fission(True)
    test_branch_subscopes_nofission(True)
    test_branch_subscopes_fission(True)
    test_scalar_fission_propagates_rename_into_nsdfg()
    test_privatize_loop_local_undominated_through_map_scope()
    test_a_scalar_one_scope_holds_keeps_its_name()
    test_ordering_edge_does_not_start_a_version()
    test_rename_access_follows_an_earlier_version()
    test_scalar_read_by_a_branch_condition_is_private_to_each_loop()
    test_an_access_in_two_write_scopes_leaves_the_scalar_whole()
    test_a_scalar_private_to_each_branch_of_a_nested_sdfg_is_versioned()
