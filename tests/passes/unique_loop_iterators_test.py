# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for the ``UniqueLoopIterators`` pass."""

from math import exp

import numpy as np
import pytest

import dace
from dace.libraries.tileops.nodes.tile_binop import TileBinop
from dace.sdfg.state import BreakBlock, ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.unique_loop_iterators import UniqueLoopIterators


@dace.program
def foo(A: dace.float64[10, 10], idx: dace.int32[10, 10], B: dace.float64[5, 10]):
    for i in range(5):
        for j, k in dace.map[0:10, 0:10]:
            A[j, k] = 1.1 * A[j, k] + 1.2 * B[i, idx[j, k]]


def test_nested_sdfg_symbol_mapping():
    """A unique loop iterator keeps its name, and its nested SDFG's identity mapping stays intact."""

    sdfg = foo.to_sdfg(simplify=False)

    # Before: confirm ``i`` is the loop variable and appears in a nested SDFG mapping
    loops_before = [cfg for cfg in sdfg.all_control_flow_regions() if isinstance(cfg, LoopRegion)]
    assert len(loops_before) == 1
    assert loops_before[0].loop_variable == "i"

    found_i_in_mapping = False
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, dace.nodes.NestedSDFG):
                if "i" in node.symbol_mapping:
                    found_i_in_mapping = True
    assert found_i_in_mapping, "Expected 'i' in nested SDFG symbol_mapping before pass"

    UniqueLoopIterators().apply_pass(sdfg, None)
    sdfg.validate()

    # After: ``i`` is unique in the SDFG tree, so it is kept, with its identity mapping
    assert loops_before[0].loop_variable == "i"
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, dace.nodes.NestedSDFG):
                assert "i" in node.symbol_mapping and str(node.symbol_mapping["i"]) == "i", node.symbol_mapping
                assert "_loop_it_0" not in node.symbol_mapping, node.symbol_mapping

    A = np.random.rand(10, 10)
    idx = np.random.randint(0, 10, size=(10, 10), dtype=np.int32)
    B = np.random.rand(5, 10)

    A_ref = A.copy()
    for i in range(5):
        for j in range(10):
            for k in range(10):
                A_ref[j, k] = 1.1 * A_ref[j, k] + 1.2 * B[i, idx[j, k]]

    csdfg = sdfg.compile()
    csdfg(A=A, idx=idx, B=B)
    assert np.allclose(A, A_ref), f"Max error: {np.max(np.abs(A - A_ref))}"


@dace.program
def loop_var_unread_after(A: dace.float64[10], B: dace.float64[10]):
    for i in range(10):
        A[i] = 2.0 * B[i]


def loop_then_read(read_after: bool) -> dace.SDFG:
    """``for i in range(10)``, then a state that writes ``i`` (or a constant) to ``out[0]``."""
    sdfg = dace.SDFG(f"loop_then_read_{int(read_after)}")
    sdfg.add_array("out", [1], dace.int64)
    sdfg.add_symbol("i", dace.int64)
    loop = LoopRegion("loop", condition_expr="i < 10", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True)
    after = sdfg.add_state("after")
    sdfg.add_edge(loop, after, dace.InterstateEdge())
    t = after.add_tasklet("read", set(), {"_o"}, "_o = i" if read_after else "_o = 0")
    after.add_edge(t, "_o", after.add_access("out"), None, dace.Memlet("out[0]"))
    return sdfg


def post_value_states(sdfg: dace.SDFG) -> list:
    return [s for s in sdfg.states() if "loop_iter_post_value" in s.label]


def test_loop_var_reconstruction():
    """A read of the iterator after the loop sees its exit value, one step past the last iteration (Fortran ``DO``)."""
    sdfg = loop_then_read(read_after=True)
    UniqueLoopIterators().apply_pass(sdfg, None)
    sdfg.validate()
    assert len(post_value_states(sdfg)) == 1

    loop = next(cfg for cfg in sdfg.all_control_flow_regions() if isinstance(cfg, LoopRegion))
    assert loop.loop_variable == "i_1", "declared symbol i forces the loop iterator to a suffix"
    out_edges = loop.parent_graph.out_edges(loop)
    assert len(out_edges) == 1
    assignments = out_edges[0].data.assignments
    assert "i" in assignments, f"Expected assignment to 'i', got {assignments}"

    loop_end = loop_analysis.get_loop_end(loop)
    init = loop_analysis.get_init_assignment(loop)
    stride = loop_analysis.get_loop_stride(loop)
    import sympy as sp

    expected_post = init + (loop_end - init + stride) - sp.Mod(loop_end - init + stride, stride)
    assert str(assignments["i"]) == f"({expected_post})", f"Expected post-value {expected_post}, got {assignments['i']}"

    out = np.zeros(1, dtype=np.int64)
    sdfg(out=out)
    assert out[0] == 10


def test_no_post_value_without_a_read_after_the_loop():
    for sdfg in (loop_then_read(read_after=False), loop_var_unread_after.to_sdfg(simplify=False)):
        UniqueLoopIterators().apply_pass(sdfg, None)
        sdfg.validate()
        assert post_value_states(sdfg) == []


def test_a_sibling_loop_reading_its_own_iterator_is_not_a_read_after():
    sdfg = dace.SDFG("sibling_same_name")
    sdfg.add_array("out", [10], dace.int64)
    sdfg.add_symbol("i", dace.int64)
    previous = None
    for index in range(2):
        loop = LoopRegion(f"l{index}", "i < 10", "i", "i = 0", "i = i + 1")
        sdfg.add_node(loop, is_start_block=previous is None)
        body = loop.add_state("body", is_start_block=True)
        t = body.add_tasklet("w", set(), {"_o"}, "_o = i")
        body.add_edge(t, "_o", body.add_access("out"), None, dace.Memlet("out[i]"))
        if previous is not None:
            sdfg.add_edge(previous, loop, dace.InterstateEdge())
        previous = loop
    UniqueLoopIterators().apply_pass(sdfg, None)
    sdfg.validate()
    assert post_value_states(sdfg) == []


@dace.program
def nested_loops(A: dace.float64[8, 8]):
    for i in range(8):
        for j in range(8):
            A[i, j] = A[i, j] + 1.0


def test_loop_bound_with_indirect_array():
    """Loop bound is ``row_ptr(i+1) - 1`` -- sympy's default ``str``
    would render the array access as a function call.  The pass must use
    ``arrayexprs=`` so the reconstruction assignment carries the
    Python subscript form."""

    sdfg = dace.SDFG("indirect_bound")
    sdfg.add_array("row_ptr", [11], dace.int64)
    sdfg.add_array("values", [20], dace.float64)
    sdfg.add_array("acc", [10], dace.float64)
    sdfg.add_symbol("i", dace.int64)
    sdfg.add_symbol("j", dace.int64)

    outer = LoopRegion("outer", condition_expr="i < 10", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    sdfg.add_node(outer, is_start_block=True)
    body = outer.add_state("outer_body", is_start_block=True)
    inner = LoopRegion(
        "inner",
        condition_expr="j < row_ptr[i + 1]",
        loop_var="j",
        initialize_expr="j = row_ptr[i]",
        update_expr="j = j + 1",
    )
    outer.add_node(inner)
    outer.add_edge(body, inner, dace.InterstateEdge())
    # Reads ``j`` after the inner loop, so the loop needs its exit value
    sdfg.add_symbol("last_j", dace.int64)
    outer.add_edge(inner, outer.add_state("after_inner"), dace.InterstateEdge(assignments={"last_j": "j"}))

    inner_body = inner.add_state("inner_body", is_start_block=True)
    rd = inner_body.add_access("values")
    wr = inner_body.add_access("acc")
    t = inner_body.add_tasklet("add", {"_v": None, "_a": None}, {"_o": None}, "_o = _v + _a")
    inner_body.add_edge(rd, None, t, "_v", dace.Memlet("values[j]"))
    inner_body.add_edge(wr, None, t, "_a", dace.Memlet("acc[i]"))
    wr2 = inner_body.add_access("acc")
    inner_body.add_edge(t, "_o", wr2, None, dace.Memlet("acc[i]"))

    pass_ = UniqueLoopIterators()
    pass_.apply_pass(sdfg, None)
    sdfg.validate()

    # The inner-loop reconstruction state must use Python subscript form.
    recon = [s for s in sdfg.states() if hasattr(s, "label") and "loop_iter_post_value" in s.label]
    rhs_strings = [str(rhs) for s in recon for e in s.parent_graph.in_edges(s) for rhs in e.data.assignments.values()]

    assert any("row_ptr[" in s for s in rhs_strings), (
        f"Reconstruction RHS must use Python subscript form: {rhs_strings}"
    )
    assert all("row_ptr(" not in s for s in rhs_strings), (
        f"Reconstruction RHS must not use function-call form: {rhs_strings}"
    )


def test_while_loop_no_induction_var():
    """A LoopRegion that wasn't synthesised from a counted ``for`` (no
    ``loop_variable``) has nothing to rename.  The pass must skip it
    cleanly (there's no induction variable to leave a post-value for)."""

    sdfg = dace.SDFG("whileloop")
    sdfg.add_symbol("flag", dace.int64)

    body = LoopRegion("body", condition_expr="flag != 0", loop_var=None)
    sdfg.add_node(body, is_start_block=True)
    inner = body.add_state("inner", is_start_block=True)
    t = inner.add_tasklet("flip", set(), {"_o"}, "_o = 0")
    sdfg.add_array("out", [1], dace.int64)
    a = inner.add_access("out")
    inner.add_edge(t, "_o", a, None, dace.Memlet("out[0]"))

    pass_ = UniqueLoopIterators()
    pass_.apply_pass(sdfg, None)

    recon = [s for s in sdfg.states() if hasattr(s, "label") and "loop_iter_post_value" in s.label]
    assert recon == [], f"Unexpected reconstruction states: {[s.label for s in recon]}"


def test_no_postamble_drops_dead_symbol_declaration():
    """Nothing reads ``i`` after the loops, so the renamed iterator
    has no surviving reader, so the stale ``sdfg.symbols[old_name]``
    declaration left by the frontend must be removed -- otherwise it leaks
    as a phantom free symbol on the enclosing NestedSDFG boundary
    (validation: ``Missing symbols on nested SDFG: ['i']``)."""

    @dace.program
    def sibling_for_loops(x: dace.float64[10, 10]):
        for j in dace.map[0:10]:
            for i in range(10):
                x[i, j] = 1.0
            for i in range(10):
                x[i, j] += 2.0

    sdfg = sibling_for_loops.to_sdfg(simplify=False)

    # A loop iterator is never a declared symbol, so the frontend leaves no declaration of ``i`` to go stale; the
    # renaming must not introduce one either.
    body_nsdfgs = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG)]

    p = UniqueLoopIterators()
    p.apply_pass(sdfg, {})

    # The two sibling loops named ``i`` both get readable suffixes, and stay unique.
    loopvars = [n.loop_variable for n, _ in sdfg.all_nodes_recursive() if isinstance(n, LoopRegion)]
    assert loopvars == sorted(set(loopvars))
    assert sorted(loopvars) == ["i_1", "i_2"], loopvars
    assert not any("_loop_it_" in v for v in loopvars), loopvars

    # No stale ``i`` declaration leaks out of the nested SDFG.
    for n in body_nsdfgs:
        assert "i" not in n.sdfg.symbols, f"stale 'i' still declared in {n.sdfg.name}.symbols"

    sdfg.validate()


def test_idempotent_skips_already_unique_iterators():
    """A second run renames nothing: unique source names stay, so a grandchild nested SDFG's import stays intact."""

    # A map body (nested SDFG) with two nested loops, then a deeper nest --
    # the shape where a grandchild NSDFG imports the outer iterators.
    sdfg = nested_loops.to_sdfg(simplify=False)

    UniqueLoopIterators().apply_pass(sdfg, None)
    sdfg.validate()
    names_after_first = sorted(lr.loop_variable for lr in sdfg.all_control_flow_regions() if isinstance(lr, LoopRegion))
    assert names_after_first == ["i", "j"], names_after_first
    assert not any("_loop_it_" in n for n in names_after_first), names_after_first

    # Second application: the iterators are already unique; nothing changes
    # and the SDFG stays valid (no "Missing symbols" crash).
    UniqueLoopIterators().apply_pass(sdfg, None)
    sdfg.validate()
    names_after_second = sorted(
        lr.loop_variable for lr in sdfg.all_control_flow_regions() if isinstance(lr, LoopRegion)
    )
    assert names_after_second == names_after_first, (
        f"second pass re-renamed already-unique iterators: {names_after_first} -> {names_after_second}"
    )

    A = np.random.rand(8, 8)
    exp = A + 1.0
    csdfg = sdfg.compile()
    csdfg(A=A)
    assert np.allclose(A, exp)


N = dace.symbol("N")


@dace.program
def sibling_kbound_loops(out: dace.float64[N, N], arr: dace.float64[N, N], x: dace.int32):
    """Map body with two sibling ``k``-loops that share the name ``k`` and
    the same per-``i`` bounds, one of them inside an ``if`` guard. Both
    accumulate into ``out`` over the same sparse ``[beg:end)`` range."""
    for i in dace.map[0:N]:
        beg = i // 2 + 1
        end = beg + 2
        for k in range(beg, end):
            out[i, k] += arr[i, k]
        if x > 0:
            for k in range(beg, end):
                out[i, k] += 2.0 * arr[i, k]


def _sibling_kbound_oracle(arr, x, n):
    out = np.zeros((n, n))
    for i in range(n):
        beg, end = i // 2 + 1, i // 2 + 3
        for k in range(beg, min(end, n)):
            out[i, k] += arr[i, k]
        if x > 0:
            for k in range(beg, min(end, n)):
                out[i, k] += 2.0 * arr[i, k]
    return out


def test_value_preserving_sibling_kbound_loops():
    """Renaming two sibling loops that share the iterator ``k`` keeps their memlets apart, including the identical
    ``arr[i, k]`` reads the frontend builds for both, and the guarded accumulation keeps its value."""
    n = 8
    rng = np.random.default_rng(1)
    arr = rng.standard_normal((n, n))
    for x in (1, 0):
        sdfg = sibling_kbound_loops.to_sdfg(simplify=True)
        UniqueLoopIterators().apply_pass(sdfg, {})
        sdfg.validate()
        out = np.zeros((n, n))
        sdfg(out=out, arr=arr.copy(), x=np.int32(x), N=n)
        assert np.allclose(out, _sibling_kbound_oracle(arr, x, n)), f"value corrupted for x={x}"


@dace.program
def descending_loop(A: dace.float64[10], B: dace.float64[10]):
    for i in range(9, -1, -1):
        A[i] = 2.0 * B[i] + i


def test_negative_step_loop_value_preserving():
    """A loop with a negative step (``range(9, -1, -1)``) keeps its unique source name and stays value-preserving."""
    sdfg = descending_loop.to_sdfg(simplify=False)
    UniqueLoopIterators().apply_pass(sdfg, None)
    sdfg.validate()

    loopvars = [r.loop_variable for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    assert loopvars == ["i"], loopvars

    A = np.zeros(10)
    B = np.random.rand(10)
    sdfg.compile()(A=A, B=B)
    assert np.allclose(A, 2.0 * B + np.arange(10))


def test_a_map_parameter_with_the_loop_name_forces_a_readable_suffix():
    """A loop named like a map parameter is not unique in its SDFG, so it gets a readable suffix and neither aliases."""
    sdfg = dace.SDFG("seed_past_map")
    sdfg.add_array("mout", [5], dace.int64)
    sdfg.add_array("out", [10], dace.int64)

    mstate = sdfg.add_state("mstate", is_start_block=True)
    mstate.add_mapped_tasklet(
        "themap",
        {"i": "0:5"},
        {},
        "_o = i",
        {"_o": dace.Memlet("mout[i]")},
        external_edges=True,
    )

    fresh = LoopRegion("fresh", condition_expr="i < 10", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1")
    sdfg.add_node(fresh)
    sdfg.add_edge(mstate, fresh, dace.InterstateEdge())
    fs = fresh.add_state("fs", is_start_block=True)
    ft = fs.add_tasklet("w", set(), {"_o"}, "_o = i")
    fa = fs.add_access("out")
    fs.add_edge(ft, "_o", fa, None, dace.Memlet("out[i]"))

    UniqueLoopIterators().apply_pass(sdfg, None)
    sdfg.validate()

    loopvars = {r.loop_variable for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)}
    assert loopvars == {"i_1"}, f"loop must take a readable suffix beside the map parameter: {loopvars}"
    mapparams = {p for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry) for p in n.map.params}
    assert mapparams == {"i"}, f"map parameter must be left untouched: {mapparams}"


@dace.program
def shadowing_loops(A: dace.float64[4]):
    for i in range(2):
        for i in range(3):
            A[:] = A + 1.0


def test_an_inner_loop_shadowing_the_outer_iterator_keeps_its_own_iterator():
    """Two loops rebinding the same name both get distinct readable suffixes."""
    sdfg = shadowing_loops.to_sdfg(simplify=False)
    loops = [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    # The frontend gives the inner loop its own name, other frontends may not
    outer, inner = loops
    inner.replace_dict({inner.loop_variable: outer.loop_variable})
    assert [loop.loop_variable for loop in loops] == ["i", "i"]

    UniqueLoopIterators().apply_pass(sdfg, None)
    sdfg.validate()
    assert sorted(loop.loop_variable for loop in loops) == ["i_1", "i_2"]
    assert len({loop.loop_variable for loop in loops}) == 2

    A = np.zeros(4)
    sdfg(A=A)
    assert np.allclose(A, 6.0)


def test_zero_trip_loop_leaves_the_iterator_at_init():
    """A loop that runs no iteration leaves its iterator at ``init``, not below it."""
    sdfg = dace.SDFG("zero_trip_loop_exit_value")
    sdfg.add_array("out", [1], dace.int64)
    sdfg.add_symbol("i", dace.int64)
    sdfg.add_symbol("n", dace.int64)
    loop = LoopRegion("loop", condition_expr="i < n", loop_var="i", initialize_expr="i = 3", update_expr="i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True)
    after = sdfg.add_state("after")
    sdfg.add_edge(loop, after, dace.InterstateEdge())
    t = after.add_tasklet("read", {}, {"_o": None}, "_o = i")
    after.add_edge(t, "_o", after.add_access("out"), None, dace.Memlet("out[0]"))

    UniqueLoopIterators().apply_pass(sdfg, None)
    sdfg.validate()
    csdfg = sdfg.compile()
    for n, expected in ((0, 3), (1, 3), (3, 3), (7, 7)):
        out = np.zeros(1, dtype=np.int64)
        csdfg(out=out, n=n)
        assert out[0] == expected, (n, out[0])


def test_duplicate_loops_get_readable_suffixes_and_unique_ones_keep_their_names():
    """Sibling ``i`` loops become ``i_1``/``i_2``; a unique ``j`` loop beside them stays ``j``."""
    sdfg = dace.SDFG("duplicates")
    sdfg.add_array("out", [10], dace.int64)
    previous = None
    for index, name in enumerate(("i", "i", "j")):
        loop = LoopRegion(f"l{index}", f"{name} < 10", name, f"{name} = 0", f"{name} = {name} + 1")
        sdfg.add_node(loop, is_start_block=previous is None)
        loop.add_state("body", is_start_block=True)
        if previous is not None:
            sdfg.add_edge(previous, loop, dace.InterstateEdge())
        previous = loop
    UniqueLoopIterators().apply_pass(sdfg, None)
    sdfg.validate()
    assert sorted(r.loop_variable for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)) == [
        "i_1",
        "i_2",
        "j",
    ]


def test_a_suffix_never_starts_with_an_underscore():
    """Duplicate loops named ``_x`` get ``x_1``/``x_2``, never a leading underscore."""
    sdfg = dace.SDFG("underscored")
    sdfg.add_array("out", [3], dace.int64)
    previous = None
    for index in range(2):
        loop = LoopRegion(f"l{index}", "_x < 3", "_x", "_x = 0", "_x = _x + 1")
        sdfg.add_node(loop, is_start_block=previous is None)
        loop.add_state("body", is_start_block=True)
        if previous is not None:
            sdfg.add_edge(previous, loop, dace.InterstateEdge())
        previous = loop
    UniqueLoopIterators().apply_pass(sdfg, None)
    sdfg.validate()
    assert sorted(r.loop_variable for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)) == [
        "x_1",
        "x_2",
    ]


def test_a_nested_sdfgs_distinct_mapped_symbol_forces_a_suffix():
    """A nested symbol ``i`` mapped from another outer symbol is a distinct binding beside loop ``i``."""
    sdfg = dace.SDFG("distinct_mapped")
    sdfg.add_array("out", [4], dace.int64)
    sdfg.add_symbol("K", dace.int64)
    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    inner = dace.SDFG("inner")
    inner.add_symbol("i", dace.int64)
    inner_state = inner.add_state("inner_state", is_start_block=True)
    inner_state.add_tasklet("t", set(), set(), "unused = i")
    node = body.add_nested_sdfg(inner, set(), set(), symbol_mapping={"i": "K"})
    UniqueLoopIterators().apply_pass(sdfg, None)
    sdfg.validate()
    assert loop.loop_variable == "i_1"
    assert {str(k): str(v) for k, v in node.symbol_mapping.items()} == {"i": "K"}
    assert "i" in inner.symbols


def test_a_post_value_loop_keeps_its_name_and_a_second_pass_changes_nothing():
    """A unique loop read after it keeps its name; its exit-value state is added once and the pass is idempotent."""
    sdfg = dace.SDFG("post_value_kept")
    sdfg.add_array("out", [1], dace.int64)
    loop = LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True)
    after = sdfg.add_state("after")
    sdfg.add_edge(loop, after, dace.InterstateEdge())
    tasklet = after.add_tasklet("read", set(), {"_o"}, "_o = i")
    after.add_edge(tasklet, "_o", after.add_access("out"), None, dace.Memlet("out[0]"))

    UniqueLoopIterators().apply_pass(sdfg, None)
    sdfg.validate()
    assert loop.loop_variable == "i"
    assert [s.label for s in sdfg.states() if s.label.startswith("loop_iter_post_value")] == ["loop_iter_post_value_i"]

    assert UniqueLoopIterators().apply_pass(sdfg, None) is None
    sdfg.validate()
    assert loop.loop_variable == "i"
    assert len([s for s in sdfg.states() if s.label.startswith("loop_iter_post_value")]) == 1

    out = np.zeros(1, dtype=np.int64)
    sdfg(out=out)
    assert out[0] == 10


@dace.program
def two_loops_with_one_name(A: dace.float64[16], B: dace.float64[16]):
    for i in range(1, 16):
        B[i] = B[i - 1] + exp(A[i]) + i
    for i in range(16):
        A[i] = 2.0 * B[i] + i


def test_two_loops_with_one_name_canonicalize_to_the_same_values():
    A, B = np.linspace(0, 1, 16), np.zeros(16)
    a, b = A.copy(), B.copy()
    for i in range(1, 16):
        b[i] = b[i - 1] + exp(a[i]) + i
    a[:] = 2.0 * b + np.arange(16)
    sdfg = two_loops_with_one_name.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    sdfg(A=A, B=B)
    assert np.allclose(A, a) and np.allclose(B, b)


def counted_loop(name: str, extra_arrays: tuple[str, ...] = ()) -> tuple[dace.SDFG, dace.SDFGState]:
    """``for {name} in range(4)`` with an empty body state, beside arrays ``A``, ``out`` and ``extra_arrays``."""
    sdfg = dace.SDFG("counted_loop")
    for array in ("A", "out", *extra_arrays):
        sdfg.add_array(array, [4], dace.int64)
    loop = LoopRegion("loop", f"{name} < 4", name, f"{name} = 0", f"{name} = {name} + 1")
    sdfg.add_node(loop, is_start_block=True)
    return sdfg, loop.add_state("body", is_start_block=True)


def renamed_once(sdfg: dace.SDFG, name: str) -> None:
    """The one loop of ``sdfg`` takes ``name``, and a second run finds nothing to do."""
    sdfg.validate()
    UniqueLoopIterators().apply_pass(sdfg, None)
    sdfg.validate()
    loops = [r.loop_variable for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    assert loops == [name], loops
    assert UniqueLoopIterators().apply_pass(sdfg, None) is None


def test_a_tasklet_connector_with_the_loop_name_keeps_reading_its_memlet():
    sdfg, body = counted_loop("i")
    t = body.add_tasklet("t", {"i"}, {"o"}, "o = i + 100")
    body.add_edge(body.add_read("A"), None, t, "i", dace.Memlet("A[i]"))
    body.add_edge(t, "o", body.add_write("out"), None, dace.Memlet("out[i]"))
    renamed_once(sdfg, "i_1")
    out = np.zeros(4, np.int64)
    sdfg(A=np.arange(4), out=out)
    assert np.array_equal(out, np.arange(100, 104))


def test_a_map_parameter_shadowing_the_loop_gets_a_name_of_its_own():
    """Renamed with the loop, the two shared the new name and every further run renamed both again."""
    sdfg, body = counted_loop("i", extra_arrays=("B",))
    body.add_mapped_tasklet(
        "m", {"i": "0:4"}, {"v": dace.Memlet("A[i]")}, "o = v + i", {"o": dace.Memlet("out[i]")}, external_edges=True
    )
    t = body.add_tasklet("t", {}, {"o": None}, "o = i")
    body.add_edge(t, "o", body.add_write("B"), None, dace.Memlet("B[i]"))
    renamed_once(sdfg, "i_1")
    assert [n.map.params for n in body.nodes() if isinstance(n, dace.nodes.MapEntry)] == [["i_2"]]
    out, b = np.zeros(4, np.int64), np.zeros(4, np.int64)
    sdfg(A=np.arange(4), B=b, out=out)
    assert np.array_equal(out, 2 * np.arange(4)) and np.array_equal(b, np.arange(4))


# A C keyword, names the generated Python binds, and the ``__`` space of generated code
@pytest.mark.parametrize("name, renamed", [("double", "double_1"), ("range", "range_1"), ("__state", "state_1")])
def test_a_name_the_generated_code_cannot_declare_is_suffixed(name: str, renamed: str):
    for backend in ("cpp", "python"):
        sdfg, body = counted_loop(name)
        t = body.add_tasklet("t", {"v"}, {"o"}, "o = v + 100")
        body.add_edge(body.add_read("A"), None, t, "v", dace.Memlet(f"A[{name}]"))
        body.add_edge(t, "o", body.add_write("out"), None, dace.Memlet(f"out[{name}]"))
        renamed_once(sdfg, renamed)
        sdfg.name = f"reserved_{renamed}_{backend}"
        out = np.zeros(4, np.int64)
        with dace.config.set_temporary("compiler", "backend", value=backend):
            sdfg(A=np.arange(4), out=out)
        assert np.array_equal(out, np.arange(100, 104))


def test_a_container_named_like_the_iterator_keeps_its_name():
    """The rename took the container's accesses along, and no such array existed (KeyError)."""
    sdfg = dace.SDFG("container_named_like_the_iterator")
    sdfg.add_array("i", [4], dace.int64)
    sdfg.add_array("out", [4], dace.int64)
    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("t", {"v"}, {"o"}, "o = v + 1")
    body.add_edge(body.add_read("i"), None, tasklet, "v", dace.Memlet("i[i]"))
    body.add_edge(tasklet, "o", body.add_write("out"), None, dace.Memlet("out[i]"))

    assert UniqueLoopIterators().apply_pass(sdfg, {}) == {"i_1"}
    sdfg.validate()

    out = np.zeros(4, np.int64)
    sdfg(i=np.arange(10, 14), out=out)
    np.testing.assert_array_equal(out, np.arange(11, 15))


def test_an_expression_a_tile_node_spells_follows_the_rename():
    """The vectorizer's two copies of a loop get names of their own, and a tile node still read the old one."""
    sdfg = dace.SDFG("tile_expression_of_an_iterator")
    node = TileBinop("sum", op="+", kind_a="Symbol", kind_b="Symbol", expr_a="j", expr_b="j + 1", widths=(8,))
    state = sdfg.add_state()
    state.add_node(node)

    state.replace_dict({"j": "j_1"})

    assert (node.expr_a, node.expr_b, node.op) == ("j_1", "j_1 + 1", "+")


def loop_beside_a_container_of_its_name(scalar: bool = False) -> tuple[dace.SDFG, LoopRegion]:
    sdfg = dace.SDFG(f"container_in_flow_code_{'scalar' if scalar else 'array'}")
    if scalar:
        sdfg.add_scalar("i", dace.int64)
    else:
        sdfg.add_array("i", [4], dace.int64)
    sdfg.add_array("out", [4], dace.int64)
    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    return sdfg, loop


def write_out(state: dace.SDFGState, value: str) -> None:
    tasklet = state.add_tasklet("t", set(), {"o"}, f"o = {value}")
    state.add_edge(tasklet, "o", state.add_write("out"), None, dace.Memlet("out[i]"))


def interstate_read(sdfg: dace.SDFG, loop: LoopRegion, value: str) -> None:
    before = loop.add_state("before", is_start_block=True)
    after = loop.add_state("after")
    sdfg.add_symbol("v", dace.int64)
    loop.add_edge(before, after, dace.InterstateEdge(assignments={"v": value}))
    write_out(after, "v")


def test_a_subscripted_container_on_an_interstate_edge_keeps_its_name():
    sdfg, loop = loop_beside_a_container_of_its_name()
    interstate_read(sdfg, loop, "i[0] + i")

    assert UniqueLoopIterators().apply_pass(sdfg, {}) == {"i_1"}
    sdfg.validate()

    out = np.zeros(4, np.int64)
    sdfg(i=np.arange(10, 14), out=out)
    np.testing.assert_array_equal(out, np.arange(10, 14))


def test_a_subscripted_container_in_a_condition_keeps_its_name():
    sdfg, loop = loop_beside_a_container_of_its_name()
    branches = ConditionalBlock("branches")
    loop.add_node(branches, is_start_block=True)
    branch = ControlFlowRegion("branch")
    branches.add_branch("i[i] > 11", branch)
    write_out(branch.add_state("write", is_start_block=True), "7")

    assert UniqueLoopIterators().apply_pass(sdfg, {}) == {"i_1"}
    sdfg.validate()

    out = np.zeros(4, np.int64)
    sdfg(i=np.arange(10, 14), out=out)
    np.testing.assert_array_equal(out, [0, 0, 7, 7])


def test_a_bare_read_beside_a_scalar_of_the_name_leaves_the_iterator_alone():
    """``i + 1`` may read the scalar or the iterator, so nothing is renamed."""
    sdfg, loop = loop_beside_a_container_of_its_name(scalar=True)
    interstate_read(sdfg, loop, "i + 1")

    assert UniqueLoopIterators().apply_pass(sdfg, {}) is None
    assert loop.loop_variable == "i"


def test_a_bare_read_after_the_loop_beside_a_container_leaves_the_iterator_alone():
    """The exit value would need a symbol named like the container."""
    sdfg, loop = loop_beside_a_container_of_its_name()
    write_out(loop.add_state("body", is_start_block=True), "1")
    after = sdfg.add_state("after")
    sdfg.add_symbol("v", dace.int64)
    sdfg.add_edge(loop, after, dace.InterstateEdge(assignments={"v": "i"}))

    assert UniqueLoopIterators().apply_pass(sdfg, {}) is None
    assert loop.loop_variable == "i"


def test_only_the_given_loops_are_renamed():
    """The parts of a distributed loop share the source's iterator; naming the copies of one loop leaves them alone."""

    @dace.program
    def three(a: dace.float64[10], b: dace.float64[10]):
        for i in range(10):
            a[i] = 1.0
        for i in range(10):
            b[i] = a[i]
        for i in range(10):
            a[i] = b[i] + 1.0

    sdfg = three.to_sdfg(simplify=True)
    loops = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]
    given = loops[1]

    assert UniqueLoopIterators(only=[given]).apply_pass(sdfg, {}) == {"i_1"}
    assert [loop.loop_variable for loop in loops] == ["i_1" if loop is given else "i" for loop in loops]
    sdfg.validate()


def loops_left_by_break() -> dace.SDFG:
    """Two loops over ``i`` as a Fortran ``DO`` with ``EXIT``: each leaves at the first positive entry, and the
    iterator read after it is that of the breaking iteration."""
    sdfg = dace.SDFG("loops_left_by_break")
    before = sdfg.add_state("before", is_start_block=True)
    for k, name in enumerate(("A", "B")):
        sdfg.add_array(name, [20], dace.float64)
        sdfg.add_array(f"out{name}", [1], dace.int64)
        loop = LoopRegion(f"loop{k}", "i < 20", "i", "i = 0", "i = i + 1")
        sdfg.add_node(loop)
        sdfg.add_edge(before, loop, dace.InterstateEdge())
        head = loop.add_state("head", is_start_block=True)
        check = ConditionalBlock(f"check{k}")
        loop.add_node(check)
        loop.add_edge(head, check, dace.InterstateEdge())
        branch = ControlFlowRegion(f"then{k}", sdfg=sdfg)
        check.add_branch(dace.properties.CodeBlock(f"{name}[i] > 0"), branch)
        branch.add_node(BreakBlock(f"leave{k}"), is_start_block=True)
        before = sdfg.add_state(f"after{k}")
        sdfg.add_edge(loop, before, dace.InterstateEdge())
        tasklet = before.add_tasklet(f"store{k}", {}, {"o"}, "o = i")
        before.add_edge(tasklet, "o", before.add_write(f"out{name}"), None, dace.Memlet(f"out{name}[0]"))
    return sdfg


# Reproducer (never remove): a loop left by ``break`` had its iterator overwritten with the full-run exit value.
@pytest.mark.parametrize("through_canonicalize", [False, True])
def test_a_break_keeps_the_iterator_of_the_iteration_that_broke(through_canonicalize):
    sdfg = loops_left_by_break()
    if through_canonicalize:
        canonicalize(sdfg, validate=True)
    else:
        UniqueLoopIterators().apply_pass(sdfg, {})
    for first_a, first_b in ((3, 7), (None, 0), (19, None), (None, None)):
        a, b = np.zeros(20), np.zeros(20)
        out_a, out_b = np.zeros(1, np.int64), np.zeros(1, np.int64)
        if first_a is not None:
            a[first_a] = 1
        if first_b is not None:
            b[first_b] = 1
        sdfg(A=a, B=b, outA=out_a, outB=out_b)
        # A loop that runs to its end leaves the exit value, 20
        assert out_a[0] == (20 if first_a is None else first_a), (first_a, out_a)
        assert out_b[0] == (20 if first_b is None else first_b), (first_b, out_b)


if __name__ == "__main__":
    test_nested_sdfg_symbol_mapping()
    test_loop_var_reconstruction()
    test_no_post_value_without_a_read_after_the_loop()
    test_a_sibling_loop_reading_its_own_iterator_is_not_a_read_after()
    test_loop_bound_with_indirect_array()
    test_while_loop_no_induction_var()
    test_no_postamble_drops_dead_symbol_declaration()
    test_idempotent_skips_already_unique_iterators()
    test_value_preserving_sibling_kbound_loops()
    test_negative_step_loop_value_preserving()
    test_a_map_parameter_with_the_loop_name_forces_a_readable_suffix()
    test_an_inner_loop_shadowing_the_outer_iterator_keeps_its_own_iterator()
    test_zero_trip_loop_leaves_the_iterator_at_init()
    test_duplicate_loops_get_readable_suffixes_and_unique_ones_keep_their_names()
    test_a_suffix_never_starts_with_an_underscore()
    test_a_nested_sdfgs_distinct_mapped_symbol_forces_a_suffix()
    test_a_post_value_loop_keeps_its_name_and_a_second_pass_changes_nothing()
    test_renamed_memlet_subscripts_stay_the_loop_iterator()
    test_a_tasklet_connector_with_the_loop_name_keeps_reading_its_memlet()
    test_a_map_parameter_shadowing_the_loop_gets_a_name_of_its_own()
    test_a_name_the_generated_code_cannot_declare_is_suffixed("double", "double_1")
    test_a_name_the_generated_code_cannot_declare_is_suffixed("range", "range_1")
    test_a_name_the_generated_code_cannot_declare_is_suffixed("__state", "state_1")
    test_a_container_named_like_the_iterator_keeps_its_name()
    test_an_expression_a_tile_node_spells_follows_the_rename()
    test_a_subscripted_container_on_an_interstate_edge_keeps_its_name()
    test_a_subscripted_container_in_a_condition_keeps_its_name()
    test_a_bare_read_beside_a_scalar_of_the_name_leaves_the_iterator_alone()
    test_a_bare_read_after_the_loop_beside_a_container_leaves_the_iterator_alone()
    test_a_break_keeps_the_iterator_of_the_iteration_that_broke(False)
    test_a_break_keeps_the_iterator_of_the_iteration_that_broke(True)
