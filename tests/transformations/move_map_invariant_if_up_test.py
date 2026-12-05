# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``MoveMapInvariantIfUp``: hoisting a map-invariant guard out of its map.

Covers the single-map case, the map-chain case (the guard lands between the
maps), and the negative cases where the guard is genuinely per-element and must
stay put.
"""

import copy

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ConditionalBlock
from dace.transformation.interstate.move_map_invariant_if_up import MoveMapInvariantIfUp
from tests.cfg_tree import assert_tree_matches_a_reset, spy_on_resets

N = 8


def _conditionals(sdfg: dace.SDFG):
    """Every ConditionalBlock at any nesting depth."""
    return [
        b for sd in sdfg.all_sdfgs_recursive() for b in sd.all_control_flow_blocks() if isinstance(b, ConditionalBlock)
    ]


def _guard_depth(sdfg: dace.SDFG) -> int:
    """How many map entries enclose the guard (0 = outside every map)."""
    for sd in sdfg.all_sdfgs_recursive():
        for b in sd.all_control_flow_blocks():
            if not isinstance(b, ConditionalBlock):
                continue
            depth, node = 0, sd.parent_nsdfg_node
            state = sd.parent
            while node is not None and state is not None:
                scope = state.entry_node(node)
                while scope is not None:
                    depth += 1
                    scope = state.entry_node(scope)
                sd2 = state.sdfg
                node, state = sd2.parent_nsdfg_node, sd2.parent
            return depth
    return -1


def _run(sdfg, **kwargs):
    """Compile and run a copy of the SDFG, returning the output array."""
    out = np.zeros((N, N))
    csdfg = copy.deepcopy(sdfg)
    csdfg(b=out, **kwargs)
    return out


def test_chain_guard_lands_between_maps():
    """``map i: map j: if a[i]`` -- invariant w.r.t. j, not i, so the guard is
    hoisted out of j only and comes to rest between the two maps."""

    @dace.program
    def kern_chain_guard_lands_between_maps(a: dace.float64[N], b: dace.float64[N, N]):
        for i in dace.map[0:N]:
            for j in dace.map[0:N]:
                if a[i] > 0.0:
                    b[i, j] = 1.0

    sdfg = kern_chain_guard_lands_between_maps.to_sdfg(simplify=True)
    a = np.array([1.0, -1.0] * (N // 2))
    before = _run(sdfg, a=a)

    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    # Still inside the outer map (it reads a[i]), no longer inside the inner one.
    assert _guard_depth(sdfg) == 1
    assert np.allclose(_run(sdfg, a=a), before, rtol=1e-9, atol=1e-9, equal_nan=True)


def test_chain_guard_value_preserving_both_branches():
    """A guard with an else branch keeps both branches' values."""

    @dace.program
    def kern_chain_guard_value_preserving_both_branches(a: dace.float64[N], b: dace.float64[N, N]):
        for i in dace.map[0:N]:
            for j in dace.map[0:N]:
                if a[i] > 0.0:
                    b[i, j] = 2.0
                else:
                    b[i, j] = -3.0

    sdfg = kern_chain_guard_value_preserving_both_branches.to_sdfg(simplify=True)
    a = np.array([1.0, -1.0] * (N // 2))
    before = _run(sdfg, a=a)

    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    after = _run(sdfg, a=a)
    assert np.allclose(after, before, rtol=1e-9, atol=1e-9, equal_nan=True)
    ref = np.where((a > 0.0)[:, None], 2.0, -3.0)
    assert np.allclose(after, ref, rtol=1e-9, atol=1e-9, equal_nan=True)


def test_symbolic_condition_leaves_every_map():
    """A guard reading only a free symbol is invariant w.r.t. both maps, so
    repeated application walks it clear of the whole chain -- one level per
    hoist, ending outside every map."""
    K = dace.symbol("K")

    @dace.program
    def kern_symbolic_condition_leaves_every_map(b: dace.float64[N, N]):
        for i in dace.map[0:N]:
            for j in dace.map[0:N]:
                if K > 0:
                    b[i, j] = 1.0

    sdfg = kern_symbolic_condition_leaves_every_map.to_sdfg(simplify=True)
    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) == 2, "one hoist per map level"
    sdfg.validate()
    assert _guard_depth(sdfg) == 0, "a fully invariant guard must clear the whole chain"

    out = np.zeros((N, N))
    copy.deepcopy(sdfg)(b=out, K=1)
    assert np.allclose(out, np.ones((N, N)), rtol=1e-9, atol=1e-9, equal_nan=True)

    out0 = np.zeros((N, N))
    copy.deepcopy(sdfg)(b=out0, K=0)
    assert np.allclose(out0, np.zeros((N, N)), rtol=1e-9, atol=1e-9, equal_nan=True)


def test_inner_param_dependent_guard_is_not_hoisted():
    """``if a[j]`` varies with the inner map's own parameter -- a genuine
    per-element mask that must stay inside."""

    @dace.program
    def kern_inner_param_dependent_guard_is_not_hoisted(a: dace.float64[N], b: dace.float64[N, N]):
        for i in dace.map[0:N]:
            for j in dace.map[0:N]:
                if a[j] > 0.0:
                    b[i, j] = 1.0

    sdfg = kern_inner_param_dependent_guard_is_not_hoisted.to_sdfg(simplify=True)
    before = copy.deepcopy(sdfg)
    a = np.array([1.0, -1.0] * (N // 2))
    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) is None
    assert np.allclose(_run(sdfg, a=a), _run(before, a=a), rtol=1e-9, atol=1e-9, equal_nan=True)


def test_two_dimensional_guard_is_not_hoisted():
    """``if a2[i, j]`` depends on both parameters; neither level accepts it."""

    @dace.program
    def kern_two_dimensional_guard_is_not_hoisted(a2: dace.float64[N, N], b: dace.float64[N, N]):
        for i in dace.map[0:N]:
            for j in dace.map[0:N]:
                if a2[i, j] > 0.0:
                    b[i, j] = 1.0

    sdfg = kern_two_dimensional_guard_is_not_hoisted.to_sdfg(simplify=True)
    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) is None


def test_collapsed_map_checks_every_parameter():
    """A single N-dimensional map is invariant only if the condition avoids
    *all* of its parameters, not just the first."""

    @dace.program
    def kern_collapsed_map_checks_every_parameter(a: dace.float64[N], b: dace.float64[N, N]):
        for i, j in dace.map[0:N, 0:N]:
            if a[j] > 0.0:
                b[i, j] = 1.0

    sdfg = kern_collapsed_map_checks_every_parameter.to_sdfg(simplify=True)
    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) is None, "j is a parameter of the collapsed map"


def test_collapsed_map_invariant_condition_hoists():
    """The same collapsed map with a genuinely invariant condition hoists."""
    K = dace.symbol("K")

    @dace.program
    def kern_collapsed_map_invariant_condition_hoists(b: dace.float64[N, N]):
        for i, j in dace.map[0:N, 0:N]:
            if K > 0:
                b[i, j] = 1.0

    sdfg = kern_collapsed_map_invariant_condition_hoists.to_sdfg(simplify=True)
    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert _guard_depth(sdfg) == 0, "a single collapsed map has no chain to stall in"


def test_no_match_leaves_graph_untouched():
    """A pass that does not apply must not mutate the graph."""

    @dace.program
    def kern_no_match_leaves_graph_untouched(a2: dace.float64[N, N], b: dace.float64[N, N]):
        for i in dace.map[0:N]:
            for j in dace.map[0:N]:
                if a2[i, j] > 0.0:
                    b[i, j] = 1.0

    sdfg = kern_no_match_leaves_graph_untouched.to_sdfg(simplify=True)
    before = sdfg.to_json()
    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before, "no-apply must be a no-op on the graph"


def test_guard_whose_branch_holds_a_map_is_value_preserving():
    """A branch containing a further map does not block the hoist -- the
    condition is evaluated outside that map and cannot depend on it -- but the
    result must still compute the same values."""

    @dace.program
    def kern_guard_whose_branch_holds_a_map_is_value_preserving(a: dace.float64[N], b: dace.float64[N, N]):
        for i in dace.map[0:N]:
            if a[i] > 0.0:
                for j in dace.map[0:N]:
                    b[i, j] = 1.0

    sdfg = kern_guard_whose_branch_holds_a_map_is_value_preserving.to_sdfg(simplify=True)
    a = np.array([1.0, -1.0] * (N // 2))
    before = _run(sdfg, a=a)
    MoveMapInvariantIfUp().apply_pass(sdfg, {})
    sdfg.validate()
    after = _run(sdfg, a=a)
    assert np.allclose(after, before, rtol=1e-9, atol=1e-9, equal_nan=True)
    ref = np.where((a > 0.0)[:, None], 1.0, 0.0)
    assert np.allclose(after, ref, rtol=1e-9, atol=1e-9, equal_nan=True)


def test_body_defined_condition_symbol_is_never_stranded():
    """Regression: hoisting past the outer map must not leave the condition's
    defining assignment behind.

    After ``if a[i]`` clears the inner map, its condition is a symbol assigned
    on an interstate edge one level in. The plain hoist can only re-express a
    condition through ``symbol_mapping``, so accepting a body-defined symbol
    there would move the guard out while its definition stayed put, leaving the
    symbol undefined at the outer scope (a KeyError at code generation).
    """

    @dace.program
    def kern_body_defined_condition_symbol_is_never_stranded(a: dace.float64[N], b: dace.float64[N, N]):
        for i in dace.map[0:N]:
            for j in dace.map[0:N]:
                if a[i] > 0.0:
                    b[i, j] = 1.0

    sdfg = kern_body_defined_condition_symbol_is_never_stranded.to_sdfg(simplify=True)
    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) == 1, "must stop at the map its condition reads"
    sdfg.validate()
    # Code generation resolves every free symbol -- this is what regressed.
    sdfg.generate_code()

    a = np.array([1.0, -1.0] * (N // 2))
    ref = np.where((a > 0.0)[:, None], 1.0, 0.0)
    assert np.allclose(_run(sdfg, a=a), ref, rtol=1e-9, atol=1e-9, equal_nan=True)


# Reproducer: Fix adi/gemver/ludcmp miscompiles; canonicalization stage-order (a47792b2a1)
def test_require_full_hoist_refuses_a_partial_hoist():
    """GPU mode: a guard that would stall between two maps is left alone.

    ``a[i]`` clears ``map j`` but not ``map i``, so hoisting it splits the nest
    between the two levels -- one kernel would become a branch around several
    launches. All-or-nothing mode declines it entirely.
    """

    @dace.program
    def kern_require_full_hoist_refuses_a_partial_hoist(a: dace.float64[N], b: dace.float64[N, N]):
        for i in dace.map[0:N]:
            for j in dace.map[0:N]:
                if a[i] > 0.0:
                    b[i, j] = 1.0

    sdfg = kern_require_full_hoist_refuses_a_partial_hoist.to_sdfg(simplify=True)
    before = sdfg.to_json()
    assert MoveMapInvariantIfUp(require_full_hoist=True).apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before, "declining must not mutate the graph"
    # The permissive (CPU) mode does take it.
    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) == 1


# Reproducer: Fix adi/gemver/ludcmp miscompiles; canonicalization stage-order (a47792b2a1)
def test_require_full_hoist_takes_a_whole_chain_hoist():
    """GPU mode still accepts a guard invariant w.r.t. every enclosing map."""
    K = dace.symbol("K")

    @dace.program
    def kern_require_full_hoist_takes_a_whole_chain_hoist(b: dace.float64[N, N]):
        for i in dace.map[0:N]:
            for j in dace.map[0:N]:
                if K > 0:
                    b[i, j] = 1.0

    sdfg = kern_require_full_hoist_takes_a_whole_chain_hoist.to_sdfg(simplify=True)
    assert MoveMapInvariantIfUp(require_full_hoist=True).apply_pass(sdfg, {}) == 2
    sdfg.validate()
    assert _guard_depth(sdfg) == 0

    out = np.zeros((N, N))
    copy.deepcopy(sdfg)(b=out, K=1)
    assert np.allclose(out, np.ones((N, N)), rtol=1e-9, atol=1e-9, equal_nan=True)


# Reproducer: Fix adi/gemver/ludcmp miscompiles; canonicalization stage-order (a47792b2a1)
def test_does_not_ping_pong_with_move_if_into_map():
    """The two passes must not trade the same guard back and forth.

    ``MoveIfIntoMap`` pushes a guard down into inner maps to co-locate them for
    fusion, producing ``map i: { if c: { map j } }``. Hoisting that guard back
    one level would undo the push, and repeatedly applying both would never
    converge. Hoisting is therefore only taken when the guard clears the whole
    chain -- a move ``MoveIfIntoMap`` does not reverse.
    """
    from dace.transformation.interstate.move_if_into_map import MoveIfIntoMap
    from dace.transformation.passes.pattern_matching import PatternMatchAndApplyRepeated

    @dace.program
    def kern_does_not_ping_pong_with_move_if_into_map(a: dace.float64[N], b: dace.float64[N, N], thr: dace.float64):
        for i in dace.map[0:N]:
            if a[i] > thr:
                for j in dace.map[0:N]:
                    b[i, j] = 1.0

    sdfg = kern_does_not_ping_pong_with_move_if_into_map.to_sdfg(simplify=True)
    a = np.array([1.0, -1.0] * (N // 2))
    ref = np.where((a > 0.0)[:, None], 1.0, 0.0)

    for _round in range(4):
        pushed = PatternMatchAndApplyRepeated([MoveIfIntoMap()]).apply_pass(sdfg, {})
        hoisted = MoveMapInvariantIfUp().apply_pass(sdfg, {})
        if not pushed and not hoisted:
            break
    else:
        pytest.fail("MoveIfIntoMap and MoveMapInvariantIfUp did not converge")

    sdfg.validate()
    out = np.zeros((N, N))
    copy.deepcopy(sdfg)(a=a, b=out, thr=0.0)
    assert np.allclose(out, ref, rtol=1e-9, atol=1e-9, equal_nan=True)


# Reproducer: Fix adi/gemver/ludcmp miscompiles; canonicalization stage-order (a47792b2a1)
def test_partial_hoist_over_a_branch_with_maps_is_refused():
    """A guard over a branch holding a map is only hoisted if it clears the
    whole chain; a partial hoist would undo ``MoveIfIntoMap``'s co-location."""

    @dace.program
    def kern_partial_hoist_over_a_branch_with_maps_is_refused(a: dace.float64[N], b: dace.float64[N, N]):
        for i in dace.map[0:N]:
            if a[i] > 0.0:
                for j in dace.map[0:N]:
                    b[i, j] = 1.0

    sdfg = kern_partial_hoist_over_a_branch_with_maps_is_refused.to_sdfg(simplify=True)
    before = sdfg.to_json()
    # ``a[i]`` cannot clear ``map i``, and its branch holds ``map j``.
    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before, "refusing must not mutate the graph"


# Reproducer: Fix adi/gemver/ludcmp miscompiles; canonicalization stage-order (a47792b2a1)
def test_unrelated_dataflow_in_the_state_blocks_the_hoist():
    """A map-free component sharing the state must not be swept into the guard.

    Replacing the whole state with ``if c: {state}`` would make an
    unconditional copy conditional -- it would stop running when the guard is
    false. Being an ``AccessNode`` is not enough; it has to be wired through
    the map.
    """
    sdfg = dace.SDFG("unrelated")
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_array("c", [N], dace.float64)
    sdfg.add_array("d", [N], dace.float64)
    st = sdfg.add_state("main", is_start_block=True)

    # Guarded map writing b from a.
    inner = dace.SDFG("body_unrelated_dataflow_in_the_state_blocks_the_hoist")
    inner.add_array("ai", [1], dace.float64)
    inner.add_array("bo", [1], dace.float64)
    cb = ConditionalBlock("guard")
    inner.add_node(cb, is_start_block=True)
    region = dace.sdfg.state.ControlFlowRegion("then", sdfg=inner)
    bs = region.add_state("w", is_start_block=True)
    t = bs.add_tasklet("cp", {"i"}, {"o"}, "o = i")
    bs.add_edge(bs.add_access("ai"), None, t, "i", dace.Memlet("ai[0]"))
    bs.add_edge(t, "o", bs.add_access("bo"), None, dace.Memlet("bo[0]"))
    cb.add_branch(dace.properties.CodeBlock("K > 0"), region)

    me, mx = st.add_map("m", dict(i="0:%d" % N))
    nsdfg = st.add_nested_sdfg(inner, {"ai"}, {"bo"}, symbol_mapping={"K": "K"})
    st.add_memlet_path(st.add_access("a"), me, nsdfg, dst_conn="ai", memlet=dace.Memlet("a[i]"))
    st.add_memlet_path(nsdfg, mx, st.add_access("b"), src_conn="bo", memlet=dace.Memlet("b[i]"))

    # Unrelated, unconditional copy in the SAME state: d[:] = c[:].
    st.add_edge(st.add_access("c"), None, st.add_access("d"), None, dace.Memlet("c[0:%d]->[0:%d]" % (N, N)))

    before = sdfg.to_json()
    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) is None, "must not sweep unrelated dataflow into the guard"
    assert sdfg.to_json() == before


def test_idempotent():
    """Re-running finds nothing new once the guard has settled."""

    @dace.program
    def kern_idempotent(a: dace.float64[N], b: dace.float64[N, N]):
        for i in dace.map[0:N]:
            for j in dace.map[0:N]:
                if a[i] > 0.0:
                    b[i, j] = 1.0

    sdfg = kern_idempotent.to_sdfg(simplify=True)
    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) == 1
    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) is None
    sdfg.validate()


# Reproducer: Passes that move blocks through add_node no longer run set_nested_sdfg_parent_references (bdf3ecd50e)
def test_hoisting_through_every_map_level_keeps_the_cfg_list_of_a_fresh_reset(monkeypatch):
    """Each hoist and each inner-map isolation rebuilt the whole CFG list; the graph operations keep it."""
    K = dace.symbol("K")

    @dace.program
    def kern_hoisting_through_every_map_level_keeps_the_cfg_list_of_a_fresh_reset(b: dace.float64[N, N]):
        for i in dace.map[0:N]:
            for j in dace.map[0:N]:
                if K > 0:
                    b[i, j] = 1.0

    sdfg = kern_hoisting_through_every_map_level_keeps_the_cfg_list_of_a_fresh_reset.to_sdfg(simplify=True)
    resets = spy_on_resets(monkeypatch)
    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) == 2
    monkeypatch.undo()
    assert resets == []
    assert_tree_matches_a_reset(sdfg)
    sdfg.validate()


def test_guard_lifted_between_maps_keeps_the_type_of_its_symbol():
    """``g = a[0]`` of a float ``a``: an integer symbol at the new level would truncate 0.7 and flip ``g > 0.5``."""
    from dace.properties import CodeBlock
    from dace.sdfg.state import ControlFlowRegion

    def build(name: str) -> dace.SDFG:
        inner = dace.SDFG(f"{name}_body")
        inner.add_array("a", [1], dace.float64)
        inner.add_array("b", [3, 3], dace.int64)
        inner.add_symbol("i", dace.int64)
        inner.add_symbol("j", dace.int64)
        prep = inner.add_state("prep", is_start_block=True)
        guard = ConditionalBlock("guard")
        inner.add_node(guard)
        inner.add_edge(prep, guard, dace.InterstateEdge(assignments={"g": "a[0]"}))
        arm = ControlFlowRegion("arm", sdfg=inner)
        guard.add_branch(CodeBlock("g > 0.5"), arm)
        write = arm.add_state("write", is_start_block=True)
        tasklet = write.add_tasklet("one", {}, {"y"}, "y = 1")
        write.add_edge(tasklet, "y", write.add_write("b"), None, dace.Memlet("b[i, j]"))

        sdfg = dace.SDFG(name)
        sdfg.add_array("a", [1], dace.float64)
        sdfg.add_array("b", [3, 3], dace.int64)
        state = sdfg.add_state("state", is_start_block=True)
        outer_entry, outer_exit = state.add_map("outer", dict(i="0:3"))
        inner_entry, inner_exit = state.add_map("inner", dict(j="0:3"))
        body = state.add_nested_sdfg(inner, {"a": None}, {"b": None}, symbol_mapping={"i": "i", "j": "j"})
        state.add_memlet_path(
            state.add_read("a"), outer_entry, inner_entry, body, memlet=dace.Memlet("a[0]"), dst_conn="a"
        )
        state.add_memlet_path(
            body, inner_exit, outer_exit, state.add_write("b"), memlet=dace.Memlet("b[i, j]"), src_conn="b"
        )
        return sdfg

    sdfg = build("float_guard_lifted")
    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) is not None
    b = np.zeros((3, 3), dtype=np.int64)
    sdfg(a=np.array([0.7]), b=b)
    assert (b == 1).all()


def test_swapped_symbols_resolve_simultaneously():
    """Inner ``i``, ``j`` bound to outer ``j``, ``i``: resolving one name must not rewrite the other a second time."""
    from dace.properties import CodeBlock
    from dace.transformation.interstate.move_map_invariant_if_up import _resolve_through_mapping

    resolved, free = _resolve_through_mapping(CodeBlock("i < j + 1"), {"i": "j", "j": "i"})
    assert dace.symbolic.guards_equal(resolved, "j < i + 1")
    assert free == {"i", "j"}


def test_maps_writing_one_access_node_are_not_split_off():
    """Sibling maps sharing their output node cannot part: the pass ends and computes the same."""

    @dace.program
    def kern_maps_writing_one_access_node(g: dace.int64, b: dace.float64[N, N]):
        for i in dace.map[0:N]:
            if g > 0:
                b[i, 0] = 1.0
        for i in dace.map[0:N]:
            if g > 0:
                b[i, 1] = 2.0

    sdfg = kern_maps_writing_one_access_node.to_sdfg(simplify=True)
    sdutil.fuse_states(sdfg)
    state = next(s for s in sdfg.states() if sum(isinstance(n, nodes.MapEntry) for n in s.nodes()) == 2)
    sink, *others = [n for n in state.data_nodes() if n.data == "b" and state.in_degree(n)]
    for other in others:
        sdutil.change_edge_dest(state, other, sink)
        state.remove_node(other)
    sdfg.validate()

    MoveMapInvariantIfUp().apply_pass(sdfg, {})

    sdfg.validate()
    expected = np.zeros((N, N))
    expected[:, 0], expected[:, 1] = 1.0, 2.0
    assert np.array_equal(_run(sdfg, g=1), expected)


def test_guard_on_a_value_the_map_body_stages_is_not_hoisted():
    """``map i: c = a[i]; if c > 0: b[i] = 1`` with ``c`` staged into the body by a copy: the connector's memlet
    ``c[0]`` names no map parameter, but the body writes ``c`` per element, so the guard stays inside."""
    from dace.properties import CodeBlock
    from dace.sdfg.state import ControlFlowRegion

    body = dace.SDFG("guarded_body")
    body.add_scalar("c", dace.float64)
    body.add_array("b", [N], dace.float64)
    body.add_symbol("i", dace.int64)
    guard = ConditionalBlock("guard")
    body.add_node(guard, is_start_block=True)
    region = ControlFlowRegion("then", sdfg=body)
    guard.add_branch(CodeBlock("c > 0.0"), region)
    st = region.add_state("set", is_start_block=True)
    t = st.add_tasklet("one", {}, {"o"}, "o = 1.0")
    st.add_edge(t, "o", st.add_write("b"), None, dace.Memlet("b[i]"))

    sdfg = dace.SDFG("guard_on_a_staged_value")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_scalar("c", dace.float64, transient=True)
    state = sdfg.add_state()
    me, mx = state.add_map("m", dict(i=f"0:{N}"))
    staged = state.add_access("c")
    state.add_memlet_path(state.add_read("a"), me, staged, memlet=dace.Memlet("a[i] -> [0]"))
    node = state.add_nested_sdfg(body, {"c"}, {"b"}, symbol_mapping={"i": "i"})
    state.add_edge(staged, None, node, "c", dace.Memlet("c[0]"))
    state.add_memlet_path(node, mx, state.add_write("b"), src_conn="b", memlet=dace.Memlet("b[i]"))
    sdfg.validate()

    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) is None
    a, b = np.array([1.0, -1.0] * (N // 2)), np.zeros(N)
    sdfg(a=a, b=b)
    assert np.array_equal(b, (a > 0).astype(np.float64))


def test_guard_on_a_value_the_state_copies_in_beside_the_map_is_not_hoisted():
    """``c = b[1]`` copied in the map's own state, ``map i: if c < 0: b[i] = -b[i]``: the guard above the state would
    read ``c`` before the copy, and the pass moved the copy into the branch (qe_regterg's pivot sign)."""
    from dace.properties import CodeBlock
    from dace.sdfg.state import ControlFlowRegion

    body = dace.SDFG("guarded_body_copy")
    body.add_scalar("c", dace.float64)
    body.add_array("b", [N], dace.float64)
    body.add_symbol("i", dace.int64)
    guard = ConditionalBlock("guard")
    body.add_node(guard, is_start_block=True)
    region = ControlFlowRegion("then", sdfg=body)
    guard.add_branch(CodeBlock("c < 0.0"), region)
    st = region.add_state("negate", is_start_block=True)
    t = st.add_tasklet("neg", {"x"}, {"o"}, "o = -x")
    st.add_edge(st.add_read("b"), None, t, "x", dace.Memlet("b[i]"))
    st.add_edge(t, "o", st.add_write("b"), None, dace.Memlet("b[i]"))

    sdfg = dace.SDFG("guard_on_a_value_copied_in")
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_scalar("c", dace.float64, transient=True)
    state = sdfg.add_state()
    source = state.add_read("b")
    copied = state.add_access("c")
    state.add_nedge(source, copied, dace.Memlet("b[1] -> [0]"))
    me, mx = state.add_map("m", dict(i=f"0:{N}"))
    node = state.add_nested_sdfg(body, {"c", "b"}, {"b"}, symbol_mapping={"i": "i"})
    state.add_memlet_path(copied, me, node, dst_conn="c", memlet=dace.Memlet("c[0]"))
    state.add_memlet_path(source, me, node, dst_conn="b", memlet=dace.Memlet("b[0:N]", dynamic=True))
    state.add_memlet_path(node, mx, state.add_write("b"), src_conn="b", memlet=dace.Memlet("b[0:N]", dynamic=True))
    sdfg.validate()

    assert MoveMapInvariantIfUp().apply_pass(sdfg, {}) is None


def test_apply_to_map_hoists_only_the_given_maps_guard():
    """Two maps under liftable guards in one state: ``apply_to_map`` lifts the first one's guard, not the other's."""

    @dace.program
    def kern_two_guarded_maps(g: dace.int64, b: dace.float64[N], c: dace.float64[N]):
        for i in dace.map[0:N]:
            if g > 0:
                b[i] = 1.0
        for i in dace.map[0:N]:
            if g > 0:
                c[i] = 2.0

    sdfg = kern_two_guarded_maps.to_sdfg(simplify=True)
    sdutil.fuse_states(sdfg)
    state = next(s for s in sdfg.states() if sum(isinstance(n, nodes.MapEntry) for n in s.nodes()) == 2)
    first, second = sorted((n for n in state.nodes() if isinstance(n, nodes.MapEntry)), key=lambda n: n.map.label)
    reference = copy.deepcopy(sdfg)

    assert MoveMapInvariantIfUp().apply_to_map(state, first)

    sdfg.validate()
    assert len([b for b in sdfg.nodes() if isinstance(b, ConditionalBlock)]) == 1
    (still_guarded,) = [st for st in sdfg.states() if second in st.nodes()]
    assert still_guarded.parent_graph is sdfg
    assert MoveMapInvariantIfUp().apply_to_map(still_guarded, second)
    assert len([b for b in sdfg.nodes() if isinstance(b, ConditionalBlock)]) == 2
    for g in (0, 1):
        expected_b, expected_c, b, c = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
        reference(g=g, b=expected_b, c=expected_c)
        sdfg(g=g, b=b, c=c)
        assert np.array_equal(b, expected_b) and np.array_equal(c, expected_c)


if __name__ == "__main__":
    test_chain_guard_lands_between_maps()
    test_chain_guard_value_preserving_both_branches()
    test_symbolic_condition_leaves_every_map()
    test_inner_param_dependent_guard_is_not_hoisted()
    test_two_dimensional_guard_is_not_hoisted()
    test_collapsed_map_checks_every_parameter()
    test_collapsed_map_invariant_condition_hoists()
    test_no_match_leaves_graph_untouched()
    test_guard_whose_branch_holds_a_map_is_value_preserving()
    test_body_defined_condition_symbol_is_never_stranded()
    test_require_full_hoist_refuses_a_partial_hoist()
    test_require_full_hoist_takes_a_whole_chain_hoist()
    test_does_not_ping_pong_with_move_if_into_map()
    test_partial_hoist_over_a_branch_with_maps_is_refused()
    test_unrelated_dataflow_in_the_state_blocks_the_hoist()
    test_idempotent()
    test_hoisting_through_every_map_level_keeps_the_cfg_list_of_a_fresh_reset(pytest.MonkeyPatch())
    test_guard_lifted_between_maps_keeps_the_type_of_its_symbol()
    test_swapped_symbols_resolve_simultaneously()
    test_maps_writing_one_access_node_are_not_split_off()
    test_guard_on_a_value_the_map_body_stages_is_not_hoisted()
    test_guard_on_a_value_the_state_copies_in_beside_the_map_is_not_hoisted()
    test_apply_to_map_hoists_only_the_given_maps_guard()
