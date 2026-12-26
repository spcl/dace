# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Equal invariant guards around unguarded work unswitch together out of a loop (``MoveLoopInvariantIfUp``) or a
map (row 2, ``hoist_map_invariant_guards``): ``if c: A; B; if c: C`` becomes ``if c: {A; B; C} else: {B}``."""

import numpy as np

import dace
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.interstate.move_loop_invariant_if_up import MoveLoopInvariantIfUp
from dace.transformation.passes.canonicalize.guards import hoist_map_invariant_guards
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")
C = dace.symbol("C")


@dace.program
def two_equal_guards_in_loop(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in range(N):
        if C > 0:
            b[i] = a[i] + 1.0
        c[i] = a[i] * 2.0
        if 0 < C:
            b[i] = b[i] + c[i]


@dace.program
def three_equal_guards_in_loop(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in range(N):
        if C > 0:
            b[i] = a[i] + 1.0
        c[i] = a[i] * 2.0
        if C > 0:
            b[i] = b[i] * c[i]
        c[i] = c[i] + 3.0
        if 0 < C:
            b[i] = b[i] - c[i]


@dace.program
def unequal_guards_in_loop(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in range(N):
        if C > 0:
            b[i] = a[i] + 1.0
        c[i] = a[i] * 2.0
        if C > 1:
            b[i] = b[i] + c[i]


@dace.program
def guard_data_written_in_loop(a: dace.float64[N], b: dace.float64[N], g: dace.float64[1]):
    for i in range(N):
        if g[0] > 0.0:
            b[i] = a[i] + 1.0
        g[0] = a[i]
        if g[0] > 0.0:
            b[i] = b[i] * 2.0


@dace.program
def guard_data_read_only_in_loop(a: dace.float64[N], b: dace.float64[N], g: dace.float64[1], h: dace.float64[1]):
    for i in range(N):
        if g[0] > 0.0:
            b[i] = a[i] + 1.0
        h[0] = a[i]
        if g[0] > 0.0:
            b[i] = b[i] * 2.0


@dace.program
def equal_guards_in_map(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in dace.map[0:N]:
        if C > 0:
            b[i] = a[i] + 1.0
        c[i] = a[i] * 2.0
        if 0 < C:
            b[i] = b[i] + c[i]


@dace.program
def unequal_guards_in_map(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in dace.map[0:N]:
        if C > 0:
            b[i] = a[i] + 1.0
        c[i] = a[i] * 2.0
        if C > 1:
            b[i] = b[i] + c[i]


def outputs(sdfg: dace.SDFG, c: int, **extra) -> list[np.ndarray]:
    arrays = {"a": np.linspace(-2.0, 2.0, 9), "b": np.full(9, 7.0)}
    arrays.update({k: v.copy() for k, v in extra.items()})
    if "c" in sdfg.arrays:
        arrays["c"] = np.zeros(9)
    sdfg(**arrays, N=9, C=c)
    return [v for k, v in sorted(arrays.items()) if k != "a"]


def assert_same_outputs(sdfg: dace.SDFG, program, values=(1, 0), **extra) -> None:
    reference = program.to_sdfg(simplify=True)
    reference.name = sdfg.name + "_reference"
    for c in values:
        for got, want in zip(outputs(sdfg, c, **extra), outputs(reference, c, **extra)):
            assert np.array_equal(got, want)


def loops_per_arm(sdfg: dace.SDFG) -> list[int]:
    guard = next(b for b in sdfg.nodes() if isinstance(b, ConditionalBlock))
    return [sum(isinstance(r, LoopRegion) for r in arm.all_control_flow_regions()) for _, arm in guard.branches]


def test_two_equal_invariant_guards_unswitch_out_of_a_loop():
    sdfg = two_equal_guards_in_loop.to_sdfg(simplify=True)
    assert MoveLoopInvariantIfUp().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert [type(b) for b in sdfg.nodes()] == [ConditionalBlock]
    assert loops_per_arm(sdfg) == [1, 1]
    assert_same_outputs(sdfg, two_equal_guards_in_loop)


def test_three_equal_invariant_guards_unswitch_out_of_a_loop():
    sdfg = three_equal_guards_in_loop.to_sdfg(simplify=True)
    assert MoveLoopInvariantIfUp().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert loops_per_arm(sdfg) == [1, 1]
    guard = next(b for b in sdfg.nodes() if isinstance(b, ConditionalBlock))
    assert not any(isinstance(b, ConditionalBlock) for _, arm in guard.branches for b in arm.all_control_flow_blocks())
    assert_same_outputs(sdfg, three_equal_guards_in_loop)


def test_guards_not_provably_equal_stay_in_the_loop():
    sdfg = unequal_guards_in_loop.to_sdfg(simplify=True)
    assert MoveLoopInvariantIfUp().apply_pass(sdfg, {}) is None
    assert any(isinstance(b, LoopRegion) for b in sdfg.nodes())
    assert_same_outputs(sdfg, unequal_guards_in_loop, values=(2, 1, 0))


def test_a_guard_reading_data_the_loop_writes_stays_in_the_loop():
    sdfg = guard_data_written_in_loop.to_sdfg(simplify=True)
    assert MoveLoopInvariantIfUp().apply_pass(sdfg, {}) is None
    assert any(isinstance(b, LoopRegion) for b in sdfg.nodes())
    assert_same_outputs(sdfg, guard_data_written_in_loop, g=np.array([1.0]))


def test_guards_reading_the_same_unwritten_element_unswitch_out_of_a_loop():
    """Each guard reads ``g[0]`` through its own prep symbol; the conditions are compared with the prep expanded."""
    sdfg = guard_data_read_only_in_loop.to_sdfg(simplify=True)
    assert MoveLoopInvariantIfUp().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert loops_per_arm(sdfg) == [1, 1]
    for g in (1.0, -1.0):
        assert_same_outputs(sdfg, guard_data_read_only_in_loop, values=(0,), g=np.array([g]), h=np.zeros(1))


def test_equal_invariant_guards_unswitch_out_of_a_map():
    sdfg = equal_guards_in_map.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    # Canonicalize hoists invariant guards above their maps itself (owner ruling 12-02, r4): nothing is left to move
    assert hoist_map_invariant_guards(sdfg) is None
    guard = next(b for b in sdfg.nodes() if isinstance(b, ConditionalBlock))
    maps = [
        sum(isinstance(n, nodes.MapEntry) for n, parent in arm.all_nodes_recursive()) for cond, arm in guard.branches
    ]
    assert maps == [1, 1]
    assert_same_outputs(sdfg, equal_guards_in_map)


def test_guards_not_provably_equal_unswitch_apart():
    """Distribution gives each guard a map of its own: each unswitches alone, and the two unequal conditions are
    never merged into one guard. Canonicalize hoists both itself (owner ruling 12-02, r4)."""
    sdfg = unequal_guards_in_map.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert hoist_map_invariant_guards(sdfg) is None
    guards = [b for b in sdfg.nodes() if isinstance(b, ConditionalBlock)]
    assert sorted(guard.branches[0][0].as_string for guard in guards) == ["(C > 0)", "(C > 1)"]
    assert_same_outputs(sdfg, unequal_guards_in_map, values=(2, 1, 0))


def test_work_reading_a_guards_in_place_value_keeps_the_guard_in_the_map():
    """The arm without the guard would have to route ``x`` around the removed nest; the guard stays in the map."""
    inner = dace.SDFG("in_place_guard_inner")
    inner.add_scalar("x", dace.float64)
    inner.add_symbol("c", dace.int64)
    branch = ControlFlowRegion("taken")
    state = branch.add_state(is_start_block=True)
    tasklet = state.add_tasklet("double", {"q": None}, {"o": None}, "o = q * 2")
    state.add_edge(state.add_read("x"), None, tasklet, "q", dace.Memlet("x[0]"))
    state.add_edge(tasklet, "o", state.add_write("x"), None, dace.Memlet("x[0]"))
    guard = ConditionalBlock("guard")
    guard.add_branch(dace.properties.CodeBlock("c > 0"), branch)
    inner.add_node(guard, is_start_block=True)

    sdfg = dace.SDFG("in_place_guard")
    sdfg.add_array("a", [4], dace.float64)
    sdfg.add_array("b", [4], dace.float64)
    sdfg.add_scalar("x", dace.float64, transient=True)
    sdfg.add_symbol("c", dace.int64)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("m", {"i": "0:4"})
    first = state.add_tasklet("first", {"q": None}, {"o": None}, "o = q + 1")
    state.add_memlet_path(state.add_read("a"), entry, first, dst_conn="q", memlet=dace.Memlet("a[i]"))
    before, after = state.add_access("x"), state.add_access("x")
    state.add_edge(first, "o", before, None, dace.Memlet("x[0]"))
    nest = state.add_nested_sdfg(inner, {"x": None}, {"x": None}, symbol_mapping={"c": "c"})
    state.add_edge(before, None, nest, "x", dace.Memlet("x[0]"))
    state.add_edge(nest, "x", after, None, dace.Memlet("x[0]"))
    last = state.add_tasklet("last", {"q": None}, {"o": None}, "o = q + 100")
    state.add_edge(after, None, last, "q", dace.Memlet("x[0]"))
    state.add_memlet_path(last, exit_node, state.add_write("b"), src_conn="o", memlet=dace.Memlet("b[i]"))
    sdfg.validate()

    hoist_map_invariant_guards(sdfg)

    sdfg.validate()
    assert state in sdfg.nodes()


def test_the_arm_without_the_guard_drops_the_access_node_it_wrote():
    """The guard writes ``b`` through an access node in the map body; the arm without it drops that node too."""
    inner = dace.SDFG("written_guard_inner")
    inner.add_array("y", [4], dace.float64)
    inner.add_symbol("i", dace.int64)
    inner.add_symbol("c", dace.int64)
    branch = ControlFlowRegion("taken")
    state = branch.add_state(is_start_block=True)
    tasklet = state.add_tasklet("inc", {"q": None}, {"o": None}, "o = q + 1")
    state.add_edge(state.add_read("y"), None, tasklet, "q", dace.Memlet("y[i]"))
    state.add_edge(tasklet, "o", state.add_write("y"), None, dace.Memlet("y[i]"))
    guard = ConditionalBlock("guard")
    guard.add_branch(dace.properties.CodeBlock("c > 0"), branch)
    inner.add_node(guard, is_start_block=True)

    sdfg = dace.SDFG("written_guard")
    for name in ("a", "b", "d"):
        sdfg.add_array(name, [4], dace.float64)
    sdfg.add_symbol("c", dace.int64)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("m", {"i": "0:4"})
    work = state.add_tasklet("work", {"q": None}, {"o": None}, "o = q * 2")
    state.add_memlet_path(state.add_read("a"), entry, work, dst_conn="q", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(work, exit_node, state.add_write("d"), src_conn="o", memlet=dace.Memlet("d[i]"))
    nest = state.add_nested_sdfg(inner, {"y"}, {"y"}, symbol_mapping={"c": "c", "i": "i"})
    state.add_memlet_path(state.add_read("b"), entry, nest, dst_conn="y", memlet=dace.Memlet("b[0:4]"))
    written = state.add_access("b")
    state.add_edge(nest, "y", written, None, dace.Memlet("b[0:4]"))
    state.add_memlet_path(written, exit_node, state.add_write("b"), memlet=dace.Memlet("b[0:4]"))
    sdfg.validate()

    assert hoist_map_invariant_guards(sdfg) == 1

    sdfg.validate()
    for c, want in ((1, 6.0), (0, 5.0)):
        a, b, d = np.arange(4.0), np.full(4, 5.0), np.zeros(4)
        sdfg(a=a, b=b, d=d, c=c)
        assert np.array_equal(b, np.full(4, want)) and np.array_equal(d, 2 * a)


def staged_guard_nest(name: str) -> dace.SDFG:
    """``t = g[i]; if t > 0: y[i] = y[i] * 2``: a guard whose test the derive-stage demotion staged into a scalar."""
    inner = dace.SDFG(name)
    inner.add_array("g", [4], dace.float64)
    inner.add_array("y", [4], dace.float64)
    inner.add_scalar("t", dace.float64, transient=True)
    inner.add_symbol("i", dace.int64)
    stage = inner.add_state("stage", is_start_block=True)
    stage.add_nedge(stage.add_read("g"), stage.add_write("t"), dace.Memlet("g[i]"))
    branch = ControlFlowRegion("taken")
    state = branch.add_state(is_start_block=True)
    tasklet = state.add_tasklet("double", {"q": None}, {"o": None}, "o = q * 2")
    state.add_edge(state.add_read("y"), None, tasklet, "q", dace.Memlet("y[i]"))
    state.add_edge(tasklet, "o", state.add_write("y"), None, dace.Memlet("y[i]"))
    guard = ConditionalBlock("guard")
    guard.add_branch(dace.properties.CodeBlock("t > 0"), branch)
    inner.add_node(guard)
    inner.add_edge(stage, guard, dace.InterstateEdge())
    return inner


def invariant_guard_nest(name: str, shape: tuple[int, ...] = (4,), element: str = "z[i]") -> dace.SDFG:
    """``if c > 0: z[i] = z[i] + 1``, for the ``element`` of ``z``."""
    inner = dace.SDFG(name)
    inner.add_array("z", shape, dace.float64)
    inner.add_symbol("i", dace.int64)
    inner.add_symbol("c", dace.int64)
    branch = ControlFlowRegion("taken")
    state = branch.add_state(is_start_block=True)
    tasklet = state.add_tasklet("inc", {"q": None}, {"o": None}, "o = q + 1")
    state.add_edge(state.add_read("z"), None, tasklet, "q", dace.Memlet(element))
    state.add_edge(tasklet, "o", state.add_write("z"), None, dace.Memlet(element))
    guard = ConditionalBlock("guard")
    guard.add_branch(dace.properties.CodeBlock("c > 0"), branch)
    inner.add_node(guard, is_start_block=True)
    return inner


def test_the_arm_without_the_guards_drops_all_their_writes_through_one_exit_connector():
    """Dropping the first write took the edge behind the map exit along, and the second one stopped the hoist."""
    sdfg = dace.SDFG("guards_sharing_an_exit_connector")
    for name, shape in (("a", [4]), ("b", [2, 4]), ("d", [4])):
        sdfg.add_array(name, shape, dace.float64)
    sdfg.add_symbol("c", dace.int64)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("m", {"i": "0:4"})
    work = state.add_tasklet("work", {"q": None}, {"o": None}, "o = q * 2")
    state.add_memlet_path(state.add_read("a"), entry, work, dst_conn="q", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(work, exit_node, state.add_write("d"), src_conn="o", memlet=dace.Memlet("d[i]"))
    old = state.add_read("b")
    exit_node.add_in_connector("IN_b")
    exit_node.add_out_connector("OUT_b")
    for row in range(2):
        nest = state.add_nested_sdfg(
            invariant_guard_nest(f"guard_{row}", (2, 4), f"z[{row}, i]"),
            {"z"},
            {"z"},
            symbol_mapping={"c": "c", "i": "i"},
        )
        written = state.add_access("b")
        state.add_memlet_path(old, entry, nest, dst_conn="z", memlet=dace.Memlet("b[0:2, 0:4]"))
        state.add_edge(nest, "z", written, None, dace.Memlet("b[0:2, 0:4]"))
        state.add_edge(written, None, exit_node, "IN_b", dace.Memlet("b[0:2, 0:4]"))
    state.add_edge(exit_node, "OUT_b", state.add_write("b"), None, dace.Memlet("b[0:2, 0:4]"))
    sdfg.validate()

    assert hoist_map_invariant_guards(sdfg) == 1

    sdfg.validate()
    for c, want in ((1, 6.0), (0, 5.0)):
        a, b, d = np.arange(4.0), np.full((2, 4), 5.0), np.zeros(4)
        sdfg(a=a, b=b, d=d, c=c)
        assert np.array_equal(b, np.full((2, 4), want)) and np.array_equal(d, 2 * a)


# Reproducer (never remove): the derive-stage demotion stages ``cond[i]`` into a scalar, so the per-element guard no
# longer read as a guard and the invariant ``K > 0`` guard beside it unswitched the fused map into two (focus40
# fuse_move_ifs, 3 maps instead of 1)
def test_an_invariant_guard_beside_a_staged_per_element_guard_stays_a_predicate():
    sdfg = dace.SDFG("staged_guard_beside_invariant")
    for name in ("g", "b", "d"):
        sdfg.add_array(name, [4], dace.float64)
    sdfg.add_symbol("c", dace.int64)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("m", {"i": "0:4"})
    staged = state.add_nested_sdfg(staged_guard_nest("staged"), {"g", "y"}, {"y"}, symbol_mapping={"i": "i"})
    state.add_memlet_path(state.add_read("g"), entry, staged, dst_conn="g", memlet=dace.Memlet("g[0:4]"))
    state.add_memlet_path(state.add_read("b"), entry, staged, dst_conn="y", memlet=dace.Memlet("b[0:4]"))
    state.add_memlet_path(staged, exit_node, state.add_write("b"), src_conn="y", memlet=dace.Memlet("b[0:4]"))
    invariant = state.add_nested_sdfg(
        invariant_guard_nest("invariant"), {"z"}, {"z"}, symbol_mapping={"i": "i", "c": "c"}
    )
    state.add_memlet_path(state.add_read("d"), entry, invariant, dst_conn="z", memlet=dace.Memlet("d[0:4]"))
    state.add_memlet_path(invariant, exit_node, state.add_write("d"), src_conn="z", memlet=dace.Memlet("d[0:4]"))
    sdfg.validate()

    assert hoist_map_invariant_guards(sdfg) is None

    assert not any(isinstance(b, ConditionalBlock) for b in sdfg.nodes())
    assert sum(isinstance(n, nodes.MapEntry) for n, parent in sdfg.all_nodes_recursive()) == 1


# Reproducer (never remove): the arm without the guard is a copy of the state outside the graph, and removing the
# guard and its token from it looked up their descriptors through the copy's missing SDFG (AttributeError on
# ``arrays``, ICON velocity tendencies, warpx, ls3df in the 12-08 canonicalize sweep)
def test_the_arm_without_a_token_ordered_guard_drops_the_guard_and_its_token():
    inner = dace.SDFG("token_guard_inner")
    inner.add_array("y", [4], dace.float64)
    inner.add_symbol("i", dace.int64)
    inner.add_symbol("c", dace.int64)
    branch = ControlFlowRegion("taken")
    state = branch.add_state(is_start_block=True)
    tasklet = state.add_tasklet("inc", {"q": None}, {"o": None}, "o = q + 1")
    state.add_edge(state.add_read("y"), None, tasklet, "q", dace.Memlet("y[i]"))
    state.add_edge(tasklet, "o", state.add_write("y"), None, dace.Memlet("y[i]"))
    guard = ConditionalBlock("guard")
    guard.add_branch(dace.properties.CodeBlock("c > 0"), branch)
    inner.add_node(guard, is_start_block=True)

    sdfg = dace.SDFG("token_guard")
    for name in ("a", "b", "d"):
        sdfg.add_array(name, [4], dace.float64)
    sdfg.add_symbol("c", dace.int64)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("m", {"i": "0:4"})
    work = state.add_tasklet("work", {"q": None}, {"o": None}, "o = q * 2")
    state.add_memlet_path(state.add_read("a"), entry, work, dst_conn="q", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(work, exit_node, state.add_write("d"), src_conn="o", memlet=dace.Memlet("d[i]"))
    nest = state.add_nested_sdfg(inner, {"y"}, {"y"}, symbol_mapping={"c": "c", "i": "i"})
    state.add_memlet_path(state.add_read("b"), entry, nest, dst_conn="y", memlet=dace.Memlet("b[0:4]"))
    written = state.add_access("b")
    state.add_edge(nest, "y", written, None, dace.Memlet("b[0:4]"))
    state.add_memlet_path(written, exit_node, state.add_write("b"), memlet=dace.Memlet("b[0:4]"))
    state.add_order(work, nest)
    sdfg.validate()

    assert hoist_map_invariant_guards(sdfg) == 1

    sdfg.validate()
    for c, want in ((1, 6.0), (0, 5.0)):
        a, b, d = np.arange(4.0), np.full(4, 5.0), np.zeros(4)
        sdfg(a=a, b=b, d=d, c=c)
        assert np.array_equal(b, np.full(4, want)) and np.array_equal(d, 2 * a)


def test_the_arm_without_an_in_place_guard_keeps_the_value_it_read():
    """``b[i] = 2 * a[i]; if c > 0: b[i] = b[i] + 1`` with the guard writing the map exit: the arm without the guard
    stores the value the guard read (velocity_tendencies' ``vcflmax = full(); if ...: vcflmax = maximum(...)``)."""
    inner = dace.SDFG("in_place_exit_guard_inner")
    inner.add_array("y", [4], dace.float64)
    inner.add_symbol("i", dace.int64)
    inner.add_symbol("c", dace.int64)
    branch = ControlFlowRegion("taken")
    state = branch.add_state(is_start_block=True)
    tasklet = state.add_tasklet("inc", {"q": None}, {"o": None}, "o = q + 1")
    state.add_edge(state.add_read("y"), None, tasklet, "q", dace.Memlet("y[i]"))
    state.add_edge(tasklet, "o", state.add_write("y"), None, dace.Memlet("y[i]"))
    guard = ConditionalBlock("guard")
    guard.add_branch(dace.properties.CodeBlock("c > 0"), branch)
    inner.add_node(guard, is_start_block=True)

    sdfg = dace.SDFG("in_place_exit_guard")
    for name in ("a", "b"):
        sdfg.add_array(name, [4], dace.float64)
    sdfg.add_symbol("c", dace.int64)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("m", {"i": "0:4"})
    work = state.add_tasklet("work", {"q": None}, {"o": None}, "o = q * 2")
    state.add_memlet_path(state.add_read("a"), entry, work, dst_conn="q", memlet=dace.Memlet("a[i]"))
    value = state.add_access("b")
    state.add_edge(work, "o", value, None, dace.Memlet("b[i]"))
    nest = state.add_nested_sdfg(inner, {"y"}, {"y"}, symbol_mapping={"c": "c", "i": "i"})
    state.add_edge(value, None, nest, "y", dace.Memlet("b[0:4]"))
    state.add_memlet_path(nest, exit_node, state.add_write("b"), src_conn="y", memlet=dace.Memlet("b[0:4]"))
    sdfg.validate()

    assert hoist_map_invariant_guards(sdfg) == 1

    sdfg.validate()
    for c, extra in ((1, 1.0), (0, 0.0)):
        a, b = np.arange(4.0), np.zeros(4)
        sdfg(a=a, b=b, c=c)
        assert np.array_equal(b, 2 * a + extra), (c, b)


def guarded_tasklet(sdfg: dace.SDFG, state: dace.SDFGState, code: str, source: str, target: str) -> nodes.NestedSDFG:
    """``if c > 0: target = code(source)`` as a nested SDFG in ``state``; both name an element, as ``a[n, i]``."""
    names = [element.split("[")[0] for element in (source, target)]
    inner = dace.SDFG(f"guarded_{names[1]}")
    for name in names:
        inner.add_array(name, sdfg.arrays[name].shape, dace.float64)
    branch = ControlFlowRegion("taken")
    taken = branch.add_state(is_start_block=True)
    tasklet = taken.add_tasklet("work", {"q"}, {"o"}, code)
    taken.add_edge(taken.add_read(names[0]), None, tasklet, "q", dace.Memlet(source))
    taken.add_edge(tasklet, "o", taken.add_write(names[1]), None, dace.Memlet(target))
    guard = ConditionalBlock("guard")
    guard.add_branch(dace.properties.CodeBlock("c > 0"), branch)
    inner.add_node(guard, is_start_block=True)
    symbols = [name for name in ("c", "n", "i") if name == "c" or name in source + target]
    for name in symbols:
        inner.add_symbol(name, dace.int64)
    return state.add_nested_sdfg(inner, {names[0]}, {names[1]}, symbol_mapping={name: name for name in symbols})


def guarded_inner_maps(unguarded_work: bool) -> dace.SDFG:
    """``for n: for i: if c: g[i] = a[n, i] + 1`` and ``for i: if c: b[n, i] = 2 * g[i]`` in the map over ``n``, with
    ``d[n] = 5`` beside them if ``unguarded_work``."""
    sdfg = dace.SDFG(f"guarded_inner_maps_{unguarded_work}")
    sdfg.add_array("a", [3, 8], dace.float64)
    sdfg.add_array("b", [3, 8], dace.float64)
    sdfg.add_array("d", [3], dace.float64)
    sdfg.add_transient("g", [8], dace.float64)
    sdfg.add_symbol("c", dace.int64)
    state = sdfg.add_state(is_start_block=True)
    outer, outer_exit = state.add_map("edges", {"n": "0:3"})
    fill, fill_exit = state.add_map("fill", {"i": "0:8"})
    use, use_exit = state.add_map("use", {"i": "0:8"})
    first = guarded_tasklet(sdfg, state, "o = q + 1", "a[n, i]", "g[i]")
    second = guarded_tasklet(sdfg, state, "o = 2 * q", "g[i]", "b[n, i]")
    buffer = state.add_access("g")
    state.add_memlet_path(state.add_read("a"), outer, fill, first, dst_conn="a", memlet=dace.Memlet("a[n, i]"))
    state.add_memlet_path(first, fill_exit, buffer, src_conn="g", memlet=dace.Memlet("g[i]", dynamic=True))
    state.add_memlet_path(buffer, use, second, dst_conn="g", memlet=dace.Memlet("g[i]"))
    state.add_memlet_path(
        second, use_exit, outer_exit, state.add_write("b"), src_conn="b", memlet=dace.Memlet("b[n, i]", dynamic=True)
    )
    if unguarded_work:
        five = state.add_tasklet("five", {}, {"o"}, "o = 5")
        state.add_edge(outer, None, five, None, dace.Memlet())
        state.add_memlet_path(five, outer_exit, state.add_write("d"), src_conn="o", memlet=dace.Memlet("d[n]"))
    sdfg.validate()
    return sdfg


def check_guarded_inner_maps(sdfg: dace.SDFG, unguarded_work: bool) -> None:
    for c in (1, 0):
        a, b, d = np.random.default_rng(c).random((3, 8)), np.full((3, 8), 7.0), np.zeros(3)
        sdfg(a=a, b=b, d=d, c=c)
        assert np.array_equal(b, 2 * (a + 1) if c else np.full((3, 8), 7.0))
        assert np.array_equal(d, np.full(3, 5.0 if unguarded_work else 0.0))


def test_equal_guards_in_the_inner_maps_of_a_map_unswitch_together():
    """Reproducer (12-24): only the reading map got rid of its guard, into a nested SDFG of its own, which kept ICON
    velocity tendencies' gather buffer from fusing away and tore the level map around it into a host loop."""
    sdfg = guarded_inner_maps(unguarded_work=False)
    assert hoist_map_invariant_guards(sdfg) == 1
    sdfg.validate()
    (guard,) = sdfg.nodes()
    assert isinstance(guard, ConditionalBlock) and len(guard.branches) == 1
    assert not any(
        isinstance(block, ConditionalBlock)
        for nested in guard.branches[0][1].all_nodes_recursive()
        if isinstance(nested[0], nodes.NestedSDFG)
        for block in nested[0].sdfg.nodes()
    )
    check_guarded_inner_maps(sdfg, unguarded_work=False)


def test_work_beside_guarded_inner_maps_runs_where_the_guard_fails():
    sdfg = guarded_inner_maps(unguarded_work=True)
    hoist_map_invariant_guards(sdfg)
    sdfg.validate()
    check_guarded_inner_maps(sdfg, unguarded_work=True)


if __name__ == "__main__":
    test_two_equal_invariant_guards_unswitch_out_of_a_loop()
    test_three_equal_invariant_guards_unswitch_out_of_a_loop()
    test_guards_not_provably_equal_stay_in_the_loop()
    test_a_guard_reading_data_the_loop_writes_stays_in_the_loop()
    test_guards_reading_the_same_unwritten_element_unswitch_out_of_a_loop()
    test_equal_invariant_guards_unswitch_out_of_a_map()
    test_guards_not_provably_equal_unswitch_apart()
    test_work_reading_a_guards_in_place_value_keeps_the_guard_in_the_map()
    test_the_arm_without_the_guard_drops_the_access_node_it_wrote()
    test_the_arm_without_the_guards_drops_all_their_writes_through_one_exit_connector()
    test_an_invariant_guard_beside_a_staged_per_element_guard_stays_a_predicate()
    test_the_arm_without_a_token_ordered_guard_drops_the_guard_and_its_token()
    test_the_arm_without_an_in_place_guard_keeps_the_value_it_read()
    test_equal_guards_in_the_inner_maps_of_a_map_unswitch_together()
    test_work_beside_guarded_inner_maps_runs_where_the_guard_fails()
