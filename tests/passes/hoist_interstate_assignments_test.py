# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``HoistInterstateAssignments``: assignment-only conditionals fold, and interstate assignments move up through the blocks that
neither read their symbol nor change what they read, and out of the loops and branches they do not depend on."""

from unittest import mock

import numpy as np

import dace
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import AbstractControlFlowRegion, ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.hoist_interstate_assignments import HoistInterstateAssignments
from dace.transformation.passes.parallelization.parallelize_loops import ParallelizeLoops
from dace.transformation.passes.scalar_to_symbol import ScalarToSymbolPromotion
from dace.transformation.passes.simplification.control_flow_raising import ControlFlowRaising
from tests.cfg_tree import assert_tree_matches_a_reset

N = dace.symbol("N")
K = dace.symbol("K")
M = dace.symbol("M")


def apply(sdfg: dace.SDFG) -> int:
    return HoistInterstateAssignments().apply_pass(sdfg, {}) or 0


def all_assignments(sdfg: dace.SDFG) -> list[tuple[str, str, str]]:
    """``(region label, lhs, rhs)`` of every interstate assignment in ``sdfg``."""
    return [
        (cfg.label, lhs, str(rhs))
        for cfg in sdfg.all_control_flow_regions(recursive=True)
        for e in cfg.edges()
        for lhs, rhs in e.data.assignments.items()
    ]


def in_loop(cfg: ControlFlowRegion, sdfg: dace.SDFG) -> bool:
    while cfg is not None and cfg is not sdfg:
        if isinstance(cfg, LoopRegion):
            return True
        cfg = cfg.parent_graph
    return False


def assignments_inside_loops(sdfg: dace.SDFG) -> list[tuple[str, str, str]]:
    return [
        (cfg.label, lhs, str(rhs))
        for cfg in sdfg.all_control_flow_regions(recursive=True)
        if in_loop(cfg, sdfg)
        for e in cfg.edges()
        for lhs, rhs in e.data.assignments.items()
    ]


def root_assignments(sdfg: dace.SDFG) -> list[tuple[str, str]]:
    return [(lhs, str(rhs)) for e in sdfg.edges() for lhs, rhs in e.data.assignments.items()]


def assigned_on(sdfg: dace.SDFG, src: str) -> dict[str, str]:
    edge = next(e for e in sdfg.edges() if e.src.label == src)
    return {k: str(v) for k, v in edge.data.assignments.items()}


def conditionals(sdfg: dace.SDFG) -> int:
    return sum(1 for b in sdfg.all_control_flow_blocks(recursive=True) if isinstance(b, ConditionalBlock))


def loop_with_assignment(name: str, key: str, rhs: str, loop_var: str = "i") -> LoopRegion:
    loop = LoopRegion(name, f"{loop_var} < N", loop_var, f"{loop_var} = 0", f"{loop_var} = {loop_var} + 1")
    pre = loop.add_state(f"{name}_body_pre", is_start_block=True)
    loop.add_edge(pre, loop.add_state(f"{name}_body_post"), InterstateEdge(assignments={key: rhs}))
    return loop


def nested_loops(sdfg: dace.SDFG, key: str, rhs: str, loop_vars: list[str]) -> LoopRegion:
    """``for v0: for v1: ...: { body_pre -[key = rhs]-> body_post }`` directly under ``sdfg``; the innermost loop."""
    sdfg.add_symbol("N", dace.int64)
    parent: ControlFlowRegion = sdfg
    for var in loop_vars:
        loop = LoopRegion(f"loop_{var}", f"{var} < N", var, f"{var} = 0", f"{var} = {var} + 1")
        parent.add_node(loop, is_start_block=True)
        parent = loop
    pre = parent.add_state("body_pre", is_start_block=True)
    parent.add_edge(pre, parent.add_state("body_post"), InterstateEdge(assignments={key: rhs}))
    return parent


def write_symbol(state: dace.SDFGState, name: str, array: str = "out") -> None:
    tasklet = state.add_tasklet("t", {}, {"o"}, f"o = {name}")
    state.add_edge(tasklet, "o", state.add_write(array), None, dace.Memlet(f"{array}[0]"))


def loop_after_entry(condition: str = "i < 2", init: str = "i = 0", assignments: dict | None = None):
    """``entry -[assignments]-> loop``, in an SDFG with ``out[1]``, the empty loop returned for its body."""
    sdfg = dace.SDFG("hoist_refusal")
    sdfg.add_array("out", [1], dace.int64)
    for name in ("k", "M", "N"):
        sdfg.add_symbol(name, dace.int64)
    entry = sdfg.add_state("entry", is_start_block=True)
    loop = LoopRegion("loop", condition, "i", init, "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(entry, loop, InterstateEdge(assignments=assignments or {}))
    return sdfg, loop


def chain_with_a_late_assignment(reader_writes_bounds: bool) -> dace.SDFG:
    """``init -> a -> b -[k = bounds[0]]-> c``, ``c`` reads ``k``; ``a`` writes ``bounds`` when
    ``reader_writes_bounds``."""
    sdfg = dace.SDFG(f"sift_{int(reader_writes_bounds)}")
    sdfg.add_array("bounds", [1], dace.int64)
    sdfg.add_array("out", [1], dace.int64)
    sdfg.add_symbol("k", dace.int64)
    init = sdfg.add_state("init", is_start_block=True)
    a, b, c = sdfg.add_state("a"), sdfg.add_state("b"), sdfg.add_state("c")
    sdfg.add_edge(init, a, InterstateEdge())
    sdfg.add_edge(a, b, InterstateEdge())
    sdfg.add_edge(b, c, InterstateEdge(assignments={"k": "bounds[0]"}))
    if reader_writes_bounds:
        tasklet = a.add_tasklet("bump", {}, {"o"}, "o = 7")
        a.add_edge(tasklet, "o", a.add_write("bounds"), None, dace.Memlet("bounds[0]"))
    write_symbol(c, "k")
    return sdfg


def test_an_assignment_moves_to_the_head_of_the_chain():
    sdfg = chain_with_a_late_assignment(reader_writes_bounds=False)
    assert apply(sdfg) == 2
    sdfg.validate()
    assert "k" in assigned_on(sdfg, "init") and not assigned_on(sdfg, "b")


def test_an_assignment_stops_below_a_state_writing_what_it_reads():
    sdfg = chain_with_a_late_assignment(reader_writes_bounds=True)
    assert apply(sdfg) == 1
    sdfg.validate()
    assert "k" in assigned_on(sdfg, "a") and not assigned_on(sdfg, "init")
    bounds, out = np.array([3], dtype=np.int64), np.zeros(1, dtype=np.int64)
    sdfg(bounds=bounds, out=out)
    assert out[0] == 7


def scale_sdfg() -> dace.SDFG:
    """``out[0:k] = a * w`` after a map that writes ``a``, with ``w = 0.65 / dt if flag[0] else 0.85 / dt`` assigned
    behind it and ``k = lim[1]`` read from data nothing writes."""
    sdfg = dace.SDFG("hoist_scale")
    sdfg.add_array("a", [8], dace.float64)
    sdfg.add_array("out", [8], dace.float64)
    sdfg.add_array("flag", [1], dace.int32)
    sdfg.add_array("lim", [2], dace.int32)
    sdfg.add_symbol("dt", dace.float64)
    sdfg.add_symbol("w", dace.float64)
    sdfg.add_symbol("k", dace.int32)
    first = sdfg.add_state("double_a", is_start_block=True)
    first.add_mapped_tasklet(
        "double", {"i": "0:8"}, {"x": dace.Memlet("a[i]")}, "y = 2 * x", {"y": dace.Memlet("a[i]")}, external_edges=True
    )
    choose = ConditionalBlock("choose_w")
    sdfg.add_node(choose)
    sdfg.add_edge(first, choose, InterstateEdge(assignments={"k": "lim[1]"}))
    for condition, value in (("flag[0] != 0", "0.65 / dt"), (None, "0.85 / dt")):
        branch = ControlFlowRegion(f"w_{value[:4]}", sdfg=sdfg)
        start = branch.add_state("start", is_start_block=True)
        branch.add_edge(start, branch.add_state("set"), InterstateEdge(assignments={"w": value}))
        choose.add_branch(None if condition is None else dace.properties.CodeBlock(condition), branch)
    last = sdfg.add_state("scale")
    sdfg.add_edge(choose, last, InterstateEdge())
    last.add_mapped_tasklet(
        "scale",
        {"i": "0:k"},
        {"x": dace.Memlet("a[i]")},
        "y = x * w",
        {"y": dace.Memlet("out[i]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def run_scale(sdfg: dace.SDFG, flag: int) -> np.ndarray:
    a = np.arange(8, dtype=np.float64)
    out = np.zeros(8)
    sdfg(a=a, out=out, flag=np.array([flag], dtype=np.int32), lim=np.array([0, 6], dtype=np.int32), dt=2.0)
    return out


def test_an_assignment_only_if_else_folds_and_invariant_assignments_move_to_the_start():
    # Reproducer: VT's cfl_w_limit (an if/else of two assignments) and the block bounds read from p_patch arrays sat
    # behind the conditional blocks and maps of the program instead of at its start
    sdfg = scale_sdfg()
    want = [run_scale(scale_sdfg(), flag) for flag in (0, 1)]
    # One fold, ``w`` through the folded state, ``k`` and ``w`` through the map state
    assert apply(sdfg) == 4
    sdfg.validate()
    assert conditionals(sdfg) == 0
    head = {k for e in sdfg.out_edges(sdfg.start_block) for k in e.data.assignments}
    assert head == {"k", "w"}
    for flag, expected in zip((0, 1), want):
        assert np.allclose(run_scale(sdfg, flag), expected)
    assert np.allclose(want[1][:6], 2 * np.arange(6) * 0.325) and np.allclose(want[1][6:], 0.0)


def test_a_branch_left_alone_keeps_the_value_the_edge_into_it_assigned():
    # Reproducer: ICON's get_indices: ``e = nproma; if jb == endblk: e = e_in`` has no else; it folds into
    # ``e = (e_in if jb == endblk else nproma)`` once composed with the edge before it
    sdfg = dace.SDFG("hoist_get_indices")
    sdfg.add_array("out", [1], dace.int64)
    for name in ("jb", "endblk", "e_in", "e"):
        sdfg.add_symbol(name, dace.int64)
    start = sdfg.add_state("start", is_start_block=True)
    check = ConditionalBlock("last_block")
    sdfg.add_node(check)
    sdfg.add_edge(start, check, InterstateEdge(assignments={"e": "16"}))
    branch = ControlFlowRegion("last", sdfg=sdfg)
    inner = branch.add_state("inner", is_start_block=True)
    branch.add_edge(inner, branch.add_state("set"), InterstateEdge(assignments={"e": "e_in"}))
    check.add_branch(dace.properties.CodeBlock("jb == endblk"), branch)
    store = sdfg.add_state("store")
    sdfg.add_edge(check, store, InterstateEdge())
    write_symbol(store, "e")
    assert apply(sdfg) > 0
    sdfg.validate()
    assert conditionals(sdfg) == 0
    for jb, expected in ((3, 7), (2, 16)):
        out = np.zeros(1, dtype=np.int64)
        sdfg(out=out, jb=jb, endblk=3, e_in=7)
        assert out[0] == expected


def test_a_branch_with_dataflow_and_a_read_of_written_data_stay():
    sdfg = scale_sdfg()
    # The map writes lim before k reads it, and a branch now computes data
    first = sdfg.start_block
    first.add_mapped_tasklet("touch", {"i": "0:2"}, {}, "y = 3", {"y": dace.Memlet("lim[i]")}, external_edges=True)
    branch = next(b for b in sdfg.all_control_flow_blocks(recursive=True) if isinstance(b, ConditionalBlock))
    branch.branches[0][1].start_block.add_tasklet("work", {}, {}, "")
    assert apply(sdfg) == 0


def test_an_invariant_assignment_leaves_its_loop():
    sdfg = dace.SDFG("outer_only_single_hoist")
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_symbol("kp1", dace.int64)
    sdfg.add_node(loop_with_assignment("outer_loop", "kp1", "K + 1"), is_start_block=True)
    assert apply(sdfg) == 1
    assert not assignments_inside_loops(sdfg)
    assert ("kp1", "K + 1") in root_assignments(sdfg)
    assert apply(sdfg) == 0


def test_assignments_after_a_loop_or_conditional_stay_after_it():
    # Reproducer: a CRC bit step and a loop's final value must stay on the edge after their block
    sdfg = dace.SDFG("hoist_stays_after_blocks")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("cur", dace.int64)
    start = sdfg.add_state("start", is_start_block=True)
    loop = loop_with_assignment("rows", "unused", "0")
    sdfg.add_node(loop)
    check = ConditionalBlock("odd")
    sdfg.add_node(check)
    branch = ControlFlowRegion("odd_body", sdfg=sdfg)
    branch.add_state("odd_state", is_start_block=True)
    check.add_branch(dace.properties.CodeBlock("cur % 2 == 1"), branch)
    end = sdfg.add_state("end")
    sdfg.add_edge(start, loop, InterstateEdge())
    sdfg.add_edge(loop, check, InterstateEdge(assignments={"i_end": "N"}))
    sdfg.add_edge(check, end, InterstateEdge(assignments={"cur": "cur >> 1"}))
    apply(sdfg)
    sdfg.validate()
    assert sdfg.edges_between(loop, check)[0].data.assignments.keys() == {"i_end"}
    assert sdfg.edges_between(check, end)[0].data.assignments.keys() == {"cur"}


def test_two_sibling_loops_each_hoist_the_same_value():
    sdfg = dace.SDFG("two_sibling_loops")
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_symbol("kp1", dace.int64)
    first, second = loop_with_assignment("loop_a", "kp1", "K + 1"), loop_with_assignment("loop_b", "kp1", "K + 1")
    sdfg.add_node(first, is_start_block=True)
    sdfg.add_node(second)
    sdfg.add_edge(first, second, InterstateEdge())
    assert apply(sdfg) == 2
    assert not assignments_inside_loops(sdfg)


def test_an_assignment_reading_the_loop_variable_stays():
    sdfg = dace.SDFG("mixed_outer_plus_loop_var")
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_symbol("tmp", dace.int64)
    sdfg.add_node(loop_with_assignment("mix_loop", "tmp", "K + i"), is_start_block=True)
    assert apply(sdfg) == 0
    assert ("mix_loop", "tmp", "K + i") in assignments_inside_loops(sdfg)


def test_an_assignment_reading_a_per_iteration_symbol_stays():
    sdfg = dace.SDFG("data_dependent")
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_symbol("per_iter", dace.int64)
    sdfg.add_symbol("derived", dace.int64)
    loop = LoopRegion("dd_loop", "i < N", "i", "i = 0", "i = i + 1")
    s0, s1, s2 = loop.add_state("s0", is_start_block=True), loop.add_state("s1"), loop.add_state("s2")
    loop.add_edge(s0, s1, InterstateEdge(assignments={"per_iter": "K * i"}))
    loop.add_edge(s1, s2, InterstateEdge(assignments={"derived": "per_iter + 1"}))
    sdfg.add_node(loop, is_start_block=True)
    assert apply(sdfg) == 0
    inside = assignments_inside_loops(sdfg)
    assert ("dd_loop", "per_iter", "K * i") in inside
    assert ("dd_loop", "derived", "per_iter + 1") in inside


def test_a_branch_assignment_read_nowhere_else_leaves_the_branch_and_the_loop():
    sdfg = dace.SDFG("conditional_branch")
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_symbol("c", dace.int64)
    sdfg.add_symbol("kp1", dace.int64)
    sdfg.add_symbol("N", dace.int64)
    loop = LoopRegion("guard_loop", "i < N", "i", "i = 0", "i = i + 1")
    branch = ControlFlowRegion("branch_body")
    bs0 = branch.add_state("bs0", is_start_block=True)
    branch.add_edge(bs0, branch.add_state("bs1"), InterstateEdge(assignments={"kp1": "K + 1"}))
    block = ConditionalBlock("guard")
    block.add_branch(dace.properties.CodeBlock("c > 0"), branch)
    loop.add_node(block, is_start_block=True)
    sdfg.add_node(loop, is_start_block=True)
    # Out of the branch, then out of the loop
    assert apply(sdfg) == 2
    sdfg.validate()
    assert ("kp1", "K + 1") in root_assignments(sdfg)


def test_a_nested_sdfg_hoists_within_itself_only():
    outer = dace.SDFG("outer_cross_nsdfg_hoist_l6_stops_at_boundary")
    outer.add_symbol("K", dace.int64)
    outer.add_symbol("N", dace.int64)
    inner = dace.SDFG("inner_cross_nsdfg_hoist_l6_stops_at_boundary")
    for name in ("K", "kp1", "N"):
        inner.add_symbol(name, dace.int64)
    inner.add_node(loop_with_assignment("inner_loop", "kp1", "K + 1"), is_start_block=True)
    st = outer.add_state("st", is_start_block=True)
    st.add_nested_sdfg(inner, inputs=set(), outputs=set(), symbol_mapping={"K": "K", "N": "N"})
    assert apply(outer) == 1
    assert not assignments_inside_loops(inner)
    assert ("kp1", "K + 1") in root_assignments(inner)
    assert ("kp1", "K + 1") not in root_assignments(outer)
    outer.validate()


def test_a_transitive_chain_leaves_the_loop():
    sdfg = dace.SDFG("transitive_chain")
    for name in ("K", "s1", "s2"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_symbol("N", dace.int64)
    loop = LoopRegion("chain_loop", "i < N", "i", "i = 0", "i = i + 1")
    s0, s1, s2 = loop.add_state("s0", is_start_block=True), loop.add_state("s1"), loop.add_state("s2")
    loop.add_edge(s0, s1, InterstateEdge(assignments={"s1": "K + 1"}))
    loop.add_edge(s1, s2, InterstateEdge(assignments={"s2": "2 * s1"}))
    sdfg.add_node(loop, is_start_block=True)
    # ``s1`` out of the loop, then ``s2`` through ``s1`` and out of the loop
    assert apply(sdfg) == 3
    sdfg.validate()
    assert not assignments_inside_loops(sdfg)


def test_an_assignment_reading_the_inner_loop_variable_stays():
    sdfg = dace.SDFG("all_or_nothing")
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_symbol("kp1", dace.int64)
    nested_loops(sdfg, "kp1", "K + j + 1", ["i", "j"])
    assert apply(sdfg) == 0
    assert ("loop_j", "kp1", "K + j + 1") in assignments_inside_loops(sdfg)


def test_an_invariant_assignment_leaves_two_loops():
    sdfg = dace.SDFG("all_or_nothing_yes")
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_symbol("kp1", dace.int64)
    nested_loops(sdfg, "kp1", "K + 1", ["i", "j"])
    assert apply(sdfg) == 2
    assert not assignments_inside_loops(sdfg)


@dace.program
def frontend_kp1(a: dace.float64[N], b: dace.float64[N], K_in: dace.int64):
    for i in range(0, K_in + 1):
        b[i] = a[i] * 2.0


def test_frontend_kp1_value_preserving():
    n, k_in = 10, 6
    a = np.random.rand(n)
    sdfg = frontend_kp1.to_sdfg(simplify=True)
    apply(sdfg)
    sdfg.validate()
    out = np.zeros(n)
    sdfg(a=a, b=out, K_in=np.int64(k_in), N=n)
    exp = np.zeros(n)
    exp[: k_in + 1] = a[: k_in + 1] * 2.0
    assert np.allclose(out, exp)


def test_an_assignment_ahead_of_a_loop_stays():
    sdfg = dace.SDFG("already_at_root")
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_symbol("kp1", dace.int64)
    pre = sdfg.add_state("pre", is_start_block=True)
    loop = LoopRegion("post_loop", "i < N", "i", "i = 0", "i = i + 1")
    loop.add_state("body", is_start_block=True)
    sdfg.add_node(loop)
    sdfg.add_edge(pre, loop, InterstateEdge(assignments={"kp1": "K + 1"}))
    assert apply(sdfg) == 0
    assert ("kp1", "K + 1") in root_assignments(sdfg)


def test_per_iteration_bounds_of_inner_loops_stay():
    sdfg = dace.SDFG("icon_pattern_per_i_beg_end")
    for name in ("N", "beg", "end"):
        sdfg.add_symbol(name, dace.int64)
    outer = LoopRegion("outer_i", "i < N", "i", "i = 0", "i = i + 1")
    setup = outer.add_state("setup", is_start_block=True)
    inner = []
    for var in ("ja", "jb", "jc"):
        loop = LoopRegion(f"inner_{var}", f"{var} < end", var, f"{var} = beg", f"{var} = {var} + 1")
        loop.add_state(f"body_{var}", is_start_block=True)
        outer.add_node(loop)
        inner.append(loop)
    outer.add_edge(setup, inner[0], InterstateEdge(assignments={"beg": "2 * i", "end": "2 * i + 8"}))
    outer.add_edge(inner[0], inner[1], InterstateEdge())
    outer.add_edge(inner[1], inner[2], InterstateEdge())
    sdfg.add_node(outer, is_start_block=True)
    assert apply(sdfg) == 0
    sdfg.validate()


@dace.program
def icon_pattern_frontend(arr: dace.float64[N, M], out: dace.float64[N]):
    for i in range(0, N):
        s1 = 0.0
        for j in range(2 * i, 2 * i + 4):
            s1 += arr[i, j]
        s2 = 0.0
        for j in range(2 * i, 2 * i + 4):
            s2 += arr[i, j] * 2.0
        out[i] = s1 + s2


def test_icon_pattern_frontend_value_preserving():
    n = 6
    m = 2 * n + 4
    arr = np.random.default_rng(7).standard_normal((n, m))
    sdfg = icon_pattern_frontend.to_sdfg(simplify=True)
    apply(sdfg)
    sdfg.validate()
    out = np.zeros(n)
    sdfg(arr=arr, out=out, N=n, M=m)
    exp = np.array([3.0 * arr[i, 2 * i : 2 * i + 4].sum() for i in range(n)])
    assert np.allclose(out, exp)


def test_an_invariant_assignment_leaves_three_loops():
    sdfg = dace.SDFG("three_level_nest")
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_symbol("kp1", dace.int64)
    nested_loops(sdfg, "kp1", "K + 1", ["i", "j", "k"])
    assert apply(sdfg) == 3
    assert not assignments_inside_loops(sdfg)
    assert ("kp1", "K + 1") in root_assignments(sdfg)


def test_a_value_read_from_a_root_assignment_leaves_three_loops():
    sdfg = dace.SDFG("rhs_from_parent")
    for name in ("K", "s1", "s2"):
        sdfg.add_symbol(name, dace.int64)
    nested_loops(sdfg, "s2", "s1 + 1", ["i", "j", "k"])
    sdfg.add_state_before(sdfg.start_block, "root_pre", is_start_block=True, assignments={"s1": "K + 1"})
    assert apply(sdfg) >= 3
    sdfg.validate()
    assert not assignments_inside_loops(sdfg)
    assert "s2" in dict(root_assignments(sdfg))


def test_a_transitive_chain_leaves_four_loops():
    sdfg = dace.SDFG("four_level_chain")
    for name in ("K", "a", "b", "c"):
        sdfg.add_symbol(name, dace.int64)
    body = nested_loops(sdfg, "a", "K + 1", ["i", "j", "k", "l"])
    s0 = body.start_block
    s1 = body.out_edges(s0)[0].dst
    s2, s3 = body.add_state("s2"), body.add_state("s3")
    body.add_edge(s1, s2, InterstateEdge(assignments={"b": "a * 2"}))
    body.add_edge(s2, s3, InterstateEdge(assignments={"c": "b + 3"}))
    assert apply(sdfg) >= 3
    sdfg.validate()
    assert not assignments_inside_loops(sdfg)
    assert {"a", "b", "c"} <= {lhs for lhs, rhs in root_assignments(sdfg)}


def test_an_assignment_reading_the_middle_loop_variable_leaves_the_inner_loop_only():
    sdfg = dace.SDFG("rhs_middle_loopvar")
    sdfg.add_symbol("x", dace.int64)
    nested_loops(sdfg, "x", "j + 1", ["i", "j", "k"])
    assert apply(sdfg) == 1
    sdfg.validate()
    assert [(label, lhs) for label, lhs, rhs in assignments_inside_loops(sdfg)] == [("loop_j", "x")]


def test_a_read_of_the_key_before_the_assignment_inside_the_body_keeps_it():
    sdfg = dace.SDFG("read_before_assign")
    for name in ("N", "K", "kp1"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("a", [4], dace.float64)
    entry = sdfg.add_state("entry", is_start_block=True)
    loop = LoopRegion("body_loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(entry, loop, InterstateEdge(assignments={"kp1": "0"}))
    body_pre = loop.add_state("body_pre", is_start_block=True)
    tasklet = body_pre.add_tasklet("use_kp1", {}, {"o"}, "o = 1.0")
    body_pre.add_edge(tasklet, "o", body_pre.add_access("a"), None, dace.Memlet("a[kp1]"))
    loop.add_edge(body_pre, loop.add_state("body_post"), InterstateEdge(assignments={"kp1": "K + 1"}))
    assert apply(sdfg) == 0
    assert ("body_loop", "kp1", "K + 1") in assignments_inside_loops(sdfg)
    # N = 2, K = 1: iteration 0 reads kp1 == 0, iteration 1 reads kp1 == 2
    a = np.zeros(4)
    sdfg(a=a, N=2, K=1)
    assert np.array_equal(a, np.array([1.0, 0.0, 1.0, 0.0]))


@dace.program
def accumulate_in_place(A: dace.int64[N]):
    for i in range(N):
        A[0] = A[0] + A[i]


def test_constant_index_element_read_of_a_loop_written_array_stays_inside():
    n = 8
    sdfg = accumulate_in_place.to_sdfg(simplify=False)
    sdfg.simplify()
    ScalarToSymbolPromotion().apply_pass(sdfg, {})
    ControlFlowRaising().apply_pass(sdfg, {})
    # Pin the shape the pass is asked about, so a frontend change cannot make this vacuous
    assert any(rhs == "A[0]" for label, lhs, rhs in all_assignments(sdfg))
    apply(sdfg)
    assert [rhs for label, lhs, rhs in assignments_inside_loops(sdfg) if rhs == "A[0]"]
    oracle = np.arange(1, n + 1, dtype=np.int64)
    for i in range(n):
        oracle[0] = oracle[0] + oracle[i]
    got = np.arange(1, n + 1, dtype=np.int64)
    sdfg(A=got, N=n)
    assert got[0] == oracle[0]


# Reproducer: Passes that move blocks through add_node no longer run set_nested_sdfg_parent_references (bdf3ecd50e)
def test_hoisting_keeps_the_cfg_list_of_a_fresh_reset():
    sdfg = dace.SDFG("two_sibling_loops_cfg")
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_symbol("kp1", dace.int64)
    first, second = loop_with_assignment("loop_a", "kp1", "K + 1"), loop_with_assignment("loop_b", "kp1", "K + 1")
    sdfg.add_node(first, is_start_block=True)
    sdfg.add_node(second)
    sdfg.add_edge(first, second, InterstateEdge())
    original = AbstractControlFlowRegion.reset_cfg_list
    with mock.patch.object(AbstractControlFlowRegion, "reset_cfg_list", autospec=True, side_effect=original) as resets:
        assert apply(sdfg) == 2
    assert resets.call_count == 0
    assert not assignments_inside_loops(sdfg)
    assert_tree_matches_a_reset(sdfg)


def test_a_read_in_a_preceding_conditional_block_blocks_the_hoist():
    sdfg, loop = loop_after_entry(assignments={"k": "3"})
    block = ConditionalBlock("read_first")
    loop.add_node(block, is_start_block=True)
    branch = ControlFlowRegion("then", sdfg=sdfg)
    write_symbol(branch.add_state("read", is_start_block=True), "k")
    block.add_branch(dace.properties.CodeBlock("i == 0"), branch)
    loop.add_edge(block, loop.add_state("after"), InterstateEdge(assignments={"k": "M + 2"}))
    assert apply(sdfg) == 0


def test_an_iterator_of_a_preceding_loop_blocks_the_hoist():
    sdfg, loop = loop_after_entry(assignments={"j": "7"})
    inner = LoopRegion("inner", "j < 3", "j", "j = 0", "j = j + 1")
    loop.add_node(inner, is_start_block=True)
    inner.add_state("empty", is_start_block=True)
    loop.add_edge(inner, loop.add_state("after"), InterstateEdge(assignments={"k": "j + 1"}))
    assert apply(sdfg) == 0


def test_a_loop_header_reading_the_symbol_blocks_the_hoist():
    sdfg, loop = loop_after_entry("i < k", "i = k - 3", {"k": "3"})
    first = loop.add_state("first", is_start_block=True)
    loop.add_edge(first, loop.add_state("second"), InterstateEdge(assignments={"k": "M"}))
    assert apply(sdfg) == 0


def test_a_read_after_a_zero_trip_loop_blocks_the_hoist():
    sdfg, loop = loop_after_entry("i < N", assignments={"k": "3"})
    first = loop.add_state("first", is_start_block=True)
    loop.add_edge(first, loop.add_state("second"), InterstateEdge(assignments={"k": "N + 5"}))
    write_symbol(sdfg.add_state_after(loop, "after"), "k")
    assert apply(sdfg) == 0


def test_an_array_read_does_not_move_past_a_zero_trip_loop():
    sdfg, loop = loop_after_entry("i < N")
    sdfg.add_array("a", [10], dace.int64)
    first, second = loop.add_state("first", is_start_block=True), loop.add_state("second")
    loop.add_edge(first, second, InterstateEdge(assignments={"k": "a[M]"}))
    write_symbol(second, "k")
    assert apply(sdfg) == 0


def test_a_conditional_edge_keeps_its_assignment():
    sdfg, loop = loop_after_entry(assignments={"k": "3"})
    first, taken, join = loop.add_state("first", is_start_block=True), loop.add_state("taken"), loop.add_state("join")
    loop.add_edge(first, taken, InterstateEdge(condition="M > 100", assignments={"k": "M + 2"}))
    loop.add_edge(first, join, InterstateEdge(condition="M <= 100"))
    loop.add_edge(taken, join, InterstateEdge())
    write_symbol(join, "k")
    assert apply(sdfg) == 0


def test_an_assignment_ahead_that_reads_the_symbol_blocks_the_hoist():
    sdfg, loop = loop_after_entry("i < 1", assignments={"k": "3"})
    sdfg.name = "hoist_refusal_read_on_an_edge_ahead"
    sdfg.add_symbol("m", dace.int64)
    first, second, third = (
        loop.add_state("first", is_start_block=True),
        loop.add_state("second"),
        loop.add_state("third"),
    )
    loop.add_edge(first, second, InterstateEdge(assignments={"m": "k + 1"}))
    loop.add_edge(second, third, InterstateEdge(assignments={"k": "M + 2"}))
    write_symbol(third, "m")
    assert apply(sdfg) == 0
    out = np.zeros(1, np.int64)
    sdfg(out=out, M=10, N=1)
    assert out[0] == 4


def test_a_read_after_the_branch_holding_a_zero_trip_loop_blocks_the_hoist():
    sdfg = dace.SDFG("hoist_refusal_read_after_the_branch")
    sdfg.add_array("out", [1], dace.int64)
    for name in ("k", "M", "N"):
        sdfg.add_symbol(name, dace.int64)
    block = ConditionalBlock("guard")
    sdfg.add_node(block)
    sdfg.add_edge(sdfg.add_state("entry", is_start_block=True), block, InterstateEdge(assignments={"k": "3"}))
    branch = ControlFlowRegion("then", sdfg=sdfg)
    block.add_branch(dace.properties.CodeBlock("M > 0"), branch)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    branch.add_node(loop, is_start_block=True)
    first = loop.add_state("first", is_start_block=True)
    loop.add_edge(first, loop.add_state("second"), InterstateEdge(assignments={"k": "N + 5"}))
    write_symbol(sdfg.add_state_after(block, "after"), "k")
    assert apply(sdfg) == 0
    out = np.zeros(1, np.int64)
    sdfg(out=out, M=1, N=0)
    assert out[0] == 3


def test_an_array_read_in_a_nested_sdfg_does_not_move_past_a_zero_trip_loop():
    inner, loop = loop_after_entry("i < N")
    inner.add_array("a", [10], dace.int64)
    first, second = loop.add_state("first", is_start_block=True), loop.add_state("second")
    loop.add_edge(first, second, InterstateEdge(assignments={"k": "a[M]"}))
    write_symbol(second, "k")
    sdfg = dace.SDFG("hoist_refusal_array_read_in_a_nest")
    sdfg.add_array("A", [10], dace.int64)
    sdfg.add_array("O", [1], dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_symbol("N", dace.int64)
    state = sdfg.add_state("call", is_start_block=True)
    nest = state.add_nested_sdfg(inner, {"a": None}, {"out": None}, symbol_mapping={"M": "M", "N": "N"})
    state.add_edge(state.add_read("A"), None, nest, "a", dace.Memlet("A[0:10]"))
    state.add_edge(nest, "out", state.add_write("O"), None, dace.Memlet("O[0]"))
    assert apply(sdfg) == 0
    out = np.zeros(1, np.int64)
    sdfg(A=np.arange(10, dtype=np.int64), O=out, M=4, N=2)
    assert out[0] == 4


def build_gather_loop() -> dace.SDFG:
    """TSVC s353: an indirect read ``ip_index = ip[i]`` one edge after the counter update ``i = i + 1``."""
    sdfg = dace.SDFG("s353_gather")
    sdfg.add_array("ip", [16], dace.int64)
    sdfg.add_array("a", [16], dace.float64)
    sdfg.add_symbol("ip_index", dace.int64)
    sdfg.add_symbol("i", dace.int64)
    outer = LoopRegion("outer", "k < 4", "k", "k = 0", "k = k + 1")
    sdfg.add_node(outer, is_start_block=True)
    body, tail = outer.add_state("body", is_start_block=True), outer.add_state("tail")
    outer.add_edge(body, tail, InterstateEdge(assignments={"i": "i + 1"}))
    outer.add_edge(tail, outer.add_state("inner"), InterstateEdge(assignments={"ip_index": "ip[i]"}))
    return sdfg


# Reproducer: Stop losing ordering edges and stale destinations across fusion, arglist and hoisting (d4f5cd7e28)
def test_an_assignment_never_joins_an_edge_assigning_what_it_reads():
    sdfg = build_gather_loop()
    sdfg.validate()
    before = {(e.src.label, e.dst.label): dict(e.data.assignments) for e in sdfg.all_interstate_edges()}
    assert apply(sdfg) == 0
    sdfg.validate()
    assert {(e.src.label, e.dst.label): dict(e.data.assignments) for e in sdfg.all_interstate_edges()} == before


# Reproducer: SiftAssignmentsUp counted only interstate assignments as definitions, so it moved ``n = 5`` out of
# its branch although the argument ``n`` keeps its value on the path that skips the branch and is read after it
def test_an_argument_assigned_in_a_branch_and_read_after_it_stays_in_the_branch():
    sdfg = dace.SDFG("hoist_argument_in_a_branch")
    sdfg.add_array("out", [1], dace.int64)
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_symbol("c", dace.int64)
    block = ConditionalBlock("maybe_set_n")
    sdfg.add_node(block)
    sdfg.add_edge(sdfg.add_state("entry", is_start_block=True), block, InterstateEdge())
    branch = ControlFlowRegion("set_n", sdfg=sdfg)
    start = branch.add_state("start", is_start_block=True)
    branch.add_edge(start, branch.add_state("set"), InterstateEdge(assignments={"n": "5"}))
    block.add_branch(dace.properties.CodeBlock("c > 0"), branch)
    write_symbol(sdfg.add_state_after(block, "after"), "n")
    assert apply(sdfg) == 0
    assert all_assignments(sdfg) == [("set_n", "n", "5")]
    for c, expected in ((0, 3), (1, 5)):
        out = np.zeros(1, np.int64)
        sdfg(out=out, n=3, c=c)
        assert out[0] == expected


# Reproducer: SiftAssignmentsUp took ``a[n - 1]`` as safe to read before a loop because ``n`` is ``a``'s extent, but
# with ``n == 0`` the loop never ran and the hoisted read was out of bounds
def test_an_element_read_not_provably_in_bounds_stays_in_a_zero_trip_loop():
    sdfg = dace.SDFG("hoist_speculative_read")
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_symbol("b", dace.int64)
    sdfg.add_array("a", ["n"], dace.int64)
    sdfg.add_array("bounds", [2], dace.int64)
    sdfg.add_array("out", ["n"], dace.int64)
    loop = LoopRegion("loop", "i < n", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(sdfg.add_state("entry", is_start_block=True), loop, InterstateEdge())
    first, second = loop.add_state("first", is_start_block=True), loop.add_state("second")
    loop.add_edge(first, second, InterstateEdge(assignments={"k": "a[n - 1]", "b": "bounds[1]"}))
    tasklet = second.add_tasklet("t", {}, {"o"}, "o = k + b")
    second.add_edge(tasklet, "o", second.add_write("out"), None, dace.Memlet("out[i]"))
    # ``bounds[1]`` is in bounds of ``bounds[2]`` whatever runs, ``a[n - 1]`` only when the loop does
    assert apply(sdfg) == 1
    sdfg.validate()
    assert [(lhs, rhs) for label, lhs, rhs in assignments_inside_loops(sdfg)] == [("k", "a[n - 1]")]
    assert ("b", "bounds[1]") in root_assignments(sdfg)
    out = np.zeros(3, np.int64)
    sdfg(a=np.array([1, 2, 3], np.int64), bounds=np.array([0, 10], np.int64), out=out, n=3)
    assert np.array_equal(out, [13, 13, 13])


def test_a_self_updating_recurrence_stays_at_the_end_of_its_loop():
    # Reproducer: bitonic_sort's ``j = j >> 1`` was hoisted past intermediate maps and landed between
    # the first map (which reads ``j``) and the rest, blocking state and map fusion.
    sdfg = dace.SDFG("hoist_self_update_recurrence")
    sdfg.add_array("a", [4], dace.int64)
    sdfg.add_array("b", [4], dace.int64)
    sdfg.add_symbol("j", dace.int64)
    entry = sdfg.add_state("entry", is_start_block=True)
    loop = LoopRegion("while_j", "j > 0", None, None, None)
    sdfg.add_node(loop)
    sdfg.add_edge(entry, loop, InterstateEdge(assignments={"j": "4"}))
    s0, s1, post = loop.add_state("s0", is_start_block=True), loop.add_state("s1"), loop.add_state("post")
    write_symbol(s0, "j", "a")
    t1 = s1.add_tasklet("t1", {"x"}, {"y"}, "y = x + 1")
    s1.add_edge(s1.add_read("a"), None, t1, "x", dace.Memlet("a[0]"))
    s1.add_edge(t1, "y", s1.add_write("b"), None, dace.Memlet("b[0]"))
    post.add_nedge(post.add_read("b"), post.add_write("a"), dace.Memlet("a[0]"))
    loop.add_edge(s0, s1, InterstateEdge())
    loop.add_edge(s1, post, InterstateEdge(assignments={"j": "j >> 1"}))
    assert apply(sdfg) == 0
    sdfg.validate()
    assert not loop.edges_between(s0, s1)[0].data.assignments
    assert loop.edges_between(s1, post)[0].data.assignments == {"j": "j >> 1"}


def guarded_scratch_read(guarded_write: bool) -> tuple[dace.SDFG, LoopRegion]:
    """``for i: (if flag:) idx[0] = i % 2; if flag: k = idx[0]; out[i, k] += 1``; returns the SDFG and the loop."""
    sdfg = dace.SDFG(f"guarded_scratch_read_{guarded_write}")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("flag", dace.int64)
    sdfg.add_array("out", [N, 2], dace.float64)
    sdfg.add_array("idx", [1], dace.int64, transient=True)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)

    def guarded(label: str) -> ControlFlowRegion:
        block = ConditionalBlock(label)
        region = ControlFlowRegion(f"{label}_body")
        block.add_branch("flag > 0", region)
        loop.add_node(block)
        return region

    if guarded_write:
        region = guarded("fill")
        fill = region.add_state("fill_state", is_start_block=True)
        first = region.parent_graph
    else:
        fill = first = loop.add_state("fill_state")
    loop.start_block = loop.node_id(first)
    tasklet = fill.add_tasklet("index", {}, {"o"}, "o = i % 2")
    fill.add_edge(tasklet, "o", fill.add_write("idx"), None, dace.Memlet("idx[0]"))
    use = guarded("use")
    head = use.add_state("head", is_start_block=True)
    body = use.add_state("body")
    use.add_edge(head, body, InterstateEdge(assignments={"k": "idx[0]"}))
    body.add_mapped_tasklet(
        "add", {"j": "0:1"}, {}, "o = 1", {"o": dace.Memlet("out[i, k]", wcr="lambda x, y: x + y")}, external_edges=True
    )
    loop.add_edge(first, use.parent_graph, InterstateEdge())
    sdfg.validate()
    return sdfg, loop


# Reproducer: QE vexx_k read its per-band ``ikb`` scratch outside the guard that fills it, which kept the band loop
# sequential (16.7x slower than 1.1.10)
def test_a_read_of_a_transient_written_under_the_guard_stays_under_it():
    sdfg, loop = guarded_scratch_read(guarded_write=True)
    apply(sdfg)
    assert [(lhs, rhs) for _, lhs, rhs in all_assignments(sdfg)] == [("k", "idx[0]")]
    assert assignments_inside_loops(sdfg)[0][0] == "use_body"
    ParallelizeLoops().apply_pass(sdfg, {})
    assert not any(isinstance(b, LoopRegion) for b in sdfg.all_control_flow_blocks(recursive=True))
    out = np.zeros((5, 2))
    sdfg(out=out, N=5, flag=1)
    assert np.array_equal(out, np.eye(2)[np.arange(5) % 2])


def test_a_read_of_a_transient_written_on_every_path_leaves_the_branch():
    sdfg, loop = guarded_scratch_read(guarded_write=False)
    apply(sdfg)
    assert [region for region, _, _ in all_assignments(sdfg)] == ["loop"]


if __name__ == "__main__":
    test_an_assignment_moves_to_the_head_of_the_chain()
    test_an_assignment_stops_below_a_state_writing_what_it_reads()
    test_an_assignment_only_if_else_folds_and_invariant_assignments_move_to_the_start()
    test_a_branch_left_alone_keeps_the_value_the_edge_into_it_assigned()
    test_a_branch_with_dataflow_and_a_read_of_written_data_stay()
    test_an_invariant_assignment_leaves_its_loop()
    test_assignments_after_a_loop_or_conditional_stay_after_it()
    test_two_sibling_loops_each_hoist_the_same_value()
    test_an_assignment_reading_the_loop_variable_stays()
    test_an_assignment_reading_a_per_iteration_symbol_stays()
    test_a_branch_assignment_read_nowhere_else_leaves_the_branch_and_the_loop()
    test_a_nested_sdfg_hoists_within_itself_only()
    test_a_transitive_chain_leaves_the_loop()
    test_an_assignment_reading_the_inner_loop_variable_stays()
    test_an_invariant_assignment_leaves_two_loops()
    test_frontend_kp1_value_preserving()
    test_an_assignment_ahead_of_a_loop_stays()
    test_per_iteration_bounds_of_inner_loops_stay()
    test_icon_pattern_frontend_value_preserving()
    test_an_invariant_assignment_leaves_three_loops()
    test_a_value_read_from_a_root_assignment_leaves_three_loops()
    test_a_transitive_chain_leaves_four_loops()
    test_an_assignment_reading_the_middle_loop_variable_leaves_the_inner_loop_only()
    test_a_read_of_the_key_before_the_assignment_inside_the_body_keeps_it()
    test_constant_index_element_read_of_a_loop_written_array_stays_inside()
    test_hoisting_keeps_the_cfg_list_of_a_fresh_reset()
    test_a_read_in_a_preceding_conditional_block_blocks_the_hoist()
    test_an_iterator_of_a_preceding_loop_blocks_the_hoist()
    test_a_loop_header_reading_the_symbol_blocks_the_hoist()
    test_a_read_after_a_zero_trip_loop_blocks_the_hoist()
    test_an_array_read_does_not_move_past_a_zero_trip_loop()
    test_a_conditional_edge_keeps_its_assignment()
    test_an_assignment_ahead_that_reads_the_symbol_blocks_the_hoist()
    test_a_read_after_the_branch_holding_a_zero_trip_loop_blocks_the_hoist()
    test_an_array_read_in_a_nested_sdfg_does_not_move_past_a_zero_trip_loop()
    test_an_assignment_never_joins_an_edge_assigning_what_it_reads()
    test_an_argument_assigned_in_a_branch_and_read_after_it_stays_in_the_branch()
    test_an_element_read_not_provably_in_bounds_stays_in_a_zero_trip_loop()
    test_a_self_updating_recurrence_stays_at_the_end_of_its_loop()
    test_a_read_of_a_transient_written_under_the_guard_stays_under_it()
    test_a_read_of_a_transient_written_on_every_path_leaves_the_branch()
