# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Equal invariant guards around unguarded work unswitch together out of a loop (``MoveLoopInvariantIfUp``) or a
map (``MoveMapInvariantIfUp``): ``if c: A; B; if c: C`` becomes ``if c: {A; B; C} else: {B}``."""

import numpy as np

import dace
from dace import data as dt
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.interstate.move_loop_invariant_if_up import MoveLoopInvariantIfUp
from dace.transformation.interstate.move_map_invariant_if_up import MoveMapInvariantIfUp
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
    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) is None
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
    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) is None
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

    MoveMapInvariantIfUp().apply_pass(sdfg, {})

    sdfg.validate()
    assert state in sdfg.nodes()


def written_guard_sdfg() -> tuple[dace.SDFG, dace.SDFGState, nodes.Tasklet, nodes.NestedSDFG]:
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
    return sdfg, state, work, nest


def assert_written_guard_outputs(sdfg: dace.SDFG) -> None:
    for c, want in ((1, 6.0), (0, 5.0)):
        a, b, d = np.arange(4.0), np.full(4, 5.0), np.zeros(4)
        sdfg(a=a, b=b, d=d, c=c)
        assert np.array_equal(b, np.full(4, want)) and np.array_equal(d, 2 * a)


def test_the_arm_without_the_guard_drops_the_access_node_it_wrote():
    """The guard writes ``b`` through an access node in the map body; the arm without it drops that node too."""
    sdfg, _, _, _ = written_guard_sdfg()

    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) == 1

    sdfg.validate()
    assert_written_guard_outputs(sdfg)


def test_a_token_ordered_guard_unswitches_without_losing_its_live_token():
    """Pruning a token-ordered guard keeps its descriptor alive and bypasses it without losing the order it carried."""
    sdfg, state, work, nest = written_guard_sdfg()
    after = state.add_tasklet("after", {}, {}, "")
    token = state.add_dependency(work, nest)
    produced = next(edge for edge in state.out_edges(work) if edge.dst is token)
    state.remove_edge(produced)
    work.add_out_connector("OUT_dep")
    state.add_edge(work, "OUT_dep", token, None, produced.data)
    state.add_nedge(nest, after, dace.Memlet())
    sdfg.validate()

    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) == 1

    sdfg.validate()
    outer = next(block for block in sdfg.nodes() if isinstance(block, ConditionalBlock))
    taken = next(iter(outer.branches[0][1].states()))
    ordered = next(node for node in taken.nodes() if isinstance(node, nodes.AccessNode) and node.data == token.data)
    assert [edge.src.label for edge in taken.in_edges(ordered)] == [work.label]
    assert [edge.dst.label for edge in taken.out_edges(ordered)] == [nest.label]
    skipped = next(iter(outer.branches[1][1].states()))
    skipped_work = next(node for node in skipped.nodes() if node.label == work.label)
    assert "OUT_dep" not in skipped_work.out_connectors
    assert any(
        edge.src.label == work.label and edge.dst.label == after.label and edge.data.is_empty()
        for edge in skipped.edges()
    )
    tokens = [
        node.data
        for _, arm in outer.branches
        for branch_state in arm.states()
        for node in branch_state.data_nodes()
        if isinstance(node.desc(sdfg), dt.NonMaterial)
    ]
    assert tokens == [token.data]
    assert_written_guard_outputs(sdfg)


def test_an_unrelated_dependency_survives_in_both_arms_with_distinct_tokens():
    """A surviving dependency lives in both cloned arms, but each arm owns its token and descriptor."""
    sdfg, state, work, _ = written_guard_sdfg()
    later = state.add_tasklet("later", {"q": None}, {}, "pass")
    entry = next(node for node in state.nodes() if isinstance(node, nodes.MapEntry))
    state.add_memlet_path(state.add_read("a"), entry, later, dst_conn="q", memlet=dace.Memlet("a[i]"))
    state.add_dependency(work, later)
    sdfg.validate()

    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) == 1

    sdfg.validate()
    outer = next(block for block in sdfg.nodes() if isinstance(block, ConditionalBlock))
    names = []
    for _, arm in outer.branches:
        branch_state = next(iter(arm.states()))
        token = next(node for node in branch_state.data_nodes() if isinstance(node.desc(sdfg), dt.NonMaterial))
        assert [edge.src.label for edge in branch_state.in_edges(token)] == [work.label]
        assert [edge.dst.label for edge in branch_state.out_edges(token)] == [later.label]
        names.append(token.data)
    assert names[0] != names[1]
    assert_written_guard_outputs(sdfg)


def test_a_material_ordering_input_is_bypassed_before_its_path_is_pruned():
    """A guard with no token input still carries order from a material producer to an empty-edge successor."""
    sdfg, state, _, nest = written_guard_sdfg()
    nest.sdfg.add_array("x", [4], dace.float64)
    nest.add_in_connector("x")
    sdfg.add_array("x", [4], dace.float64, transient=True)
    value = state.add_access("x")
    producer = state.add_tasklet("producer", {"q": None}, {"o": None}, "o = q")
    entry = next(node for node in state.nodes() if isinstance(node, nodes.MapEntry))
    state.add_memlet_path(state.add_read("a"), entry, producer, dst_conn="q", memlet=dace.Memlet("a[i]"))
    state.add_edge(producer, "o", value, None, dace.Memlet("x[i]"))
    state.add_edge(value, None, nest, "x", dace.Memlet("x[0:4]"))
    after = state.add_tasklet("after", {}, {}, "")
    state.add_nedge(nest, after, dace.Memlet())
    sdfg.validate()

    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) == 1

    sdfg.validate()
    outer = next(block for block in sdfg.nodes() if isinstance(block, ConditionalBlock))
    skipped = next(iter(outer.branches[1][1].states()))
    assert any(
        edge.src.label == value.label and edge.dst.label == after.label and edge.data.is_empty()
        for edge in skipped.edges()
    )
    assert_written_guard_outputs(sdfg)


def test_pruning_a_guard_removes_its_named_map_order_connector():
    """Connector pruning still applies to ordering edges left in place while order is reconnected."""
    sdfg, state, _, nest = written_guard_sdfg()
    entry = next(node for node in state.nodes() if isinstance(node, nodes.MapEntry))
    entry.add_in_connector("IN_order")
    entry.add_out_connector("OUT_order")
    state.add_edge(state.add_read("a"), None, entry, "IN_order", dace.Memlet("a[0]"))
    state.add_edge(entry, "OUT_order", nest, None, dace.Memlet())
    sdfg.validate()

    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) == 1

    sdfg.validate()
    outer = next(block for block in sdfg.nodes() if isinstance(block, ConditionalBlock))
    skipped = next(iter(outer.branches[1][1].states()))
    pruned_entry = next(node for node in skipped.nodes() if isinstance(node, nodes.MapEntry))
    assert "OUT_order" not in pruned_entry.out_connectors
    assert_written_guard_outputs(sdfg)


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

    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) == 1

    sdfg.validate()
    for c, extra in ((1, 1.0), (0, 0.0)):
        a, b = np.arange(4.0), np.zeros(4)
        sdfg(a=a, b=b, c=c)
        assert np.array_equal(b, 2 * a + extra), (c, b)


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
    test_a_token_ordered_guard_unswitches_without_losing_its_live_token()
    test_an_unrelated_dependency_survives_in_both_arms_with_distinct_tokens()
    test_a_material_ordering_input_is_bypassed_before_its_path_is_pruned()
    test_pruning_a_guard_removes_its_named_map_order_connector()
    test_the_arm_without_an_in_place_guard_keeps_the_value_it_read()
