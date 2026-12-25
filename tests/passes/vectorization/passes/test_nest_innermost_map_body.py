# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Unit tests for ``NestInnermostMapBodyIntoNSDFG`` (P1 vectorization-prep).

After the pass:
- Every innermost map whose body had bare tasklets is wrapped in a
  single NestedSDFG.
- Innermost maps that already contained one NestedSDFG are left alone.
- Outer maps are not touched.

End-to-end numerical correctness is verified against the pre-pass SDFG
output, the rewrite is a pure SDFG-shape transform.
"""

import numpy as np
import pytest

import dace
from dace.memlet import Memlet
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA, RemainderStrategy
from dace.transformation.passes.vectorization.nest_innermost_map_body import (
    NestInnermostMapBodyIntoNSDFG,
)
from dace.transformation.passes.vectorization.utils.map_predicates import (
    get_single_nsdfg_inside_map,
    is_innermost_map,
)
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

N = dace.symbol("N")


@dace.program
def bare_tasklet_body(a: dace.float64[N], b: dace.float64[N]):
    for i in dace.map[0:N]:
        b[i] = a[i] * 2.0


@dace.program
def nested_map_program(a: dace.float64[N, N], b: dace.float64[N, N]):
    for i in dace.map[0:N]:
        for j in dace.map[0:N]:
            b[i, j] = a[i, j] + 1.0


def _innermost_maps(sdfg: dace.SDFG):
    return [
        (n, g)
        for n, g in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and isinstance(g, dace.SDFGState) and is_innermost_map(g, n)
    ]


def test_bare_tasklet_body_gets_nested():
    sdfg = bare_tasklet_body.to_sdfg(simplify=True)
    inner = _innermost_maps(sdfg)
    assert inner, "test setup: expected at least one innermost map"
    # Pre-pass: none of the innermost maps already wrap a single nested SDFG.
    assert all(get_single_nsdfg_inside_map(g, n) is None for n, g in inner)

    n_applied = NestInnermostMapBodyIntoNSDFG().apply_pass(sdfg, {})
    assert n_applied is not None and n_applied >= 1

    inner_post = _innermost_maps(sdfg)
    assert all(get_single_nsdfg_inside_map(g, n) is not None for n, g in inner_post), (
        "every innermost map should now wrap a single NestedSDFG"
    )


def test_nested_pass_is_idempotent_on_already_wrapped_body():
    sdfg = bare_tasklet_body.to_sdfg(simplify=True)
    NestInnermostMapBodyIntoNSDFG().apply_pass(sdfg, {})
    # A second invocation must be a no-op.
    second = NestInnermostMapBodyIntoNSDFG().apply_pass(sdfg, {})
    assert second is None


def test_pass_does_not_touch_outer_maps_in_nested_map_program():
    sdfg = nested_map_program.to_sdfg(simplify=True)
    # Snapshot which maps are outer vs inner.
    outers_before = [
        (n, g)
        for n, g in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and isinstance(g, dace.SDFGState) and not is_innermost_map(g, n)
    ]
    NestInnermostMapBodyIntoNSDFG().apply_pass(sdfg, {})
    outers_after = [
        (n, g)
        for n, g in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and isinstance(g, dace.SDFGState) and not is_innermost_map(g, n)
    ]
    # The outer map count is preserved (the pass only touches innermost maps).
    assert len(outers_before) == len(outers_after)


def test_numerical_correctness_bare_tasklet_body():
    sdfg = bare_tasklet_body.to_sdfg(simplify=True)

    rng = np.random.default_rng(seed=0)
    a = rng.standard_normal(32).astype(np.float64)
    b_ref = np.zeros_like(a)
    b_post = np.zeros_like(a)

    # Reference output (pre-pass).
    sdfg(a=a, b=b_ref, N=32)

    sdfg_pass = bare_tasklet_body.to_sdfg(simplify=True)
    NestInnermostMapBodyIntoNSDFG().apply_pass(sdfg_pass, {})
    sdfg_pass(a=a, b=b_post, N=32)

    np.testing.assert_allclose(b_post, b_ref)


NK = dace.symbol("NK")
NJ = dace.symbol("NJ")


@dace.program
def _k2_col_broadcast(a: dace.float64[NK], c: dace.float64[NK, NJ]):
    """K=2 cross-dim broadcast write: ``a[jk // 2]`` (1-D source) broadcast across
    the ``jc`` lane into the 2-D tile ``c[jk, jc]``. The broadcast is staged through
    a frontend ``c_slice`` transient."""
    for jk in range(NK):
        for jc in range(NJ):
            c[jk, jc] = a[jk // 2]


# Reproducer: fix(vectorization): multi-dim tile-op session checkpoint + inner-dim stencil offset fix (d761436fde)
def test_k2_broadcast_tile_k1_tail_stays_valid_through_nest():
    """Regression for the #1d descent gap (symbolic-dim K=2 broadcast + tile_k1 tail).

    Root cause (caught by the orchestrator's per-subpass validate gate): with symbolic
    dims the tile dims are not provably divisible, so ``SplitMapForTileRemainder`` peels a
    ``__tile_k1_tail`` and, while replicating the broadcast scope, emits boundary edges
    whose SOURCE AccessNode (``a``) disagrees with the memlet array (the renamed
    ``c_slice_0`` tail copy). DaCe ``validate()`` tolerates that as long as ``c_slice_0``
    still exists, so it only becomes a hard failure once
    ``NestInnermostMapBodyIntoNSDFG`` moves ``c_slice_0`` inside the body NSDFG, leaving
    the outer edge dangling (``Array "c_slice_0" not found in SDFG``).

    The orchestrator must drive this kernel through preprocessing without leaving a
    malformed SDFG (the final validate must pass).
    """
    from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

    sdfg = _k2_col_broadcast.to_sdfg(simplify=True)
    # tile_k1 tail is the configuration that exposes the bug. expand_tile_nodes=False keeps
    # it a transform-only check (no compile -> no UCX flake); the per-subpass validate gate
    # inside the orchestrator is what asserts each preprocessing pass left the SDFG valid.
    VectorizeCPUMultiDim(
        VectorizeConfig(
            widths=(8, 8),
            target_isa=ISA.SCALAR,
            remainder_strategy=RemainderStrategy.SCALAR_POSTAMBLE,
            scalar_remainder_emit="tile_k1",
            expand_tile_nodes=False,
        )
    ).apply_pass(sdfg, {})
    sdfg.validate()


def _build_k2_scalar_staged_map_body() -> dace.SDFG:
    """Build a K=2 map whose body stages a 2-D global read through a Scalar.

    Mirrors the post-split shape the orchestrator hands :class:`NestInnermostMapBodyIntoNSDFG`:
    a ``jk, jc`` map whose body copies ``a[jk, jc]`` (subset rank 2) into a
    frontend ``c_slice``-style transient :class:`~dace.data.Scalar` (the
    ``other_subset`` ``[0]`` is rank 1) before the compute tasklet, then stores
    back to the global ``c``. This is the exact element that, before the fix, left
    the body-NSDFG boundary edge carrying a stale rank-1 ``other_subset`` against
    the rank-2 source array, so ``validate()`` rejected it with
    ``Memlet other_subset does not match node dimension``.
    """
    NK, NJ = dace.symbol("NK"), dace.symbol("NJ")
    sdfg = dace.SDFG("k2_scalar_staged")
    sdfg.add_array("a", (NK, NJ), dace.float64)
    sdfg.add_array("c", (NK, NJ), dace.float64)
    sdfg.add_scalar("c_slice", dace.float64, transient=True)
    state = sdfg.add_state("main")
    a = state.add_access("a")
    c = state.add_access("c")
    cs = state.add_access("c_slice")
    me, mx = state.add_map("m", dict(jk="0:NK", jc="0:NJ"))
    tlet = state.add_tasklet("assign", {"_inp"}, {"_out"}, "_out = _inp")
    me.add_in_connector("IN_a")
    me.add_out_connector("OUT_a")
    mx.add_in_connector("IN_c")
    mx.add_out_connector("OUT_c")
    # Outer full-array read into the map.
    state.add_edge(a, None, me, "IN_a", Memlet(data="a", subset="0:NK, 0:NJ"))
    # Scalar-staging copy: a[jk, jc] -> c_slice[0] (subset rank 2, other_subset rank 1).
    state.add_edge(me, "OUT_a", cs, None, Memlet(data="a", subset="jk, jc", other_subset="0"))
    state.add_edge(cs, None, tlet, "_inp", Memlet("c_slice[0]"))
    # Compute store back to the global.
    state.add_edge(tlet, "_out", mx, "IN_c", Memlet(data="c", subset="jk, jc"))
    state.add_edge(mx, "OUT_c", c, None, Memlet(data="c", subset="0:NK, 0:NJ"))
    return sdfg


# Reproducer: fix(vectorization): multi-dim tile-op session checkpoint + inner-dim stencil offset fix (d761436fde)
def test_k2_scalar_staged_body_nest_alone_is_valid():
    """Nesting a K=2 scalar-staged body must leave a VALID SDFG on its own.

    Regression for the transiently-invalid boundary the pass used to leave: with a
    scalar-staging element in the body, ``nest_state_subgraph`` deep-copied the
    ``a[jk, jc] -> c_slice[0]`` memlet onto the reconnected boundary edge, so the
    body-NSDFG connector edge carried a stale rank-1 ``other_subset`` against the
    rank-2 source array ``a`` and ``sdfg.validate()`` failed with
    ``Memlet other_subset does not match node dimension``. The pass now clears that
    stale ``other_subset`` on the boundary, so validate passes IMMEDIATELY after the
    pass -- without relying on the downstream ``ExpandNestedSDFGInputs`` repair.
    """
    sdfg = _build_k2_scalar_staged_map_body()
    sdfg.validate()  # the input is well-formed

    n_applied = NestInnermostMapBodyIntoNSDFG(nest_provably_divisible=True).apply_pass(sdfg, {})
    assert n_applied == 1, "expected the single innermost map body to be nested"

    # The boundary edges into/out of the body NSDFG must not carry a stale
    # other_subset (the connector descriptor defines the inner shape).
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, dace.nodes.NestedSDFG):
                for edge in (*state.in_edges(node), *state.out_edges(node)):
                    if edge.data is not None and edge.data.data is not None:
                        assert edge.data.other_subset is None, (
                            f"boundary edge {edge.data.data} still carries other_subset {edge.data.other_subset}"
                        )

    # Nest alone must produce a valid SDFG (no ExpandNestedSDFGInputs needed).
    sdfg.validate()


def test_numerical_correctness_nested_map_program():
    sdfg = nested_map_program.to_sdfg(simplify=True)
    rng = np.random.default_rng(seed=1)
    a = rng.standard_normal((16, 16)).astype(np.float64)
    b_ref = np.zeros_like(a)
    b_post = np.zeros_like(a)
    sdfg(a=a, b=b_ref, N=16)

    sdfg_pass = nested_map_program.to_sdfg(simplify=True)
    NestInnermostMapBodyIntoNSDFG().apply_pass(sdfg_pass, {})
    sdfg_pass(a=a, b=b_post, N=16)

    np.testing.assert_allclose(b_post, b_ref)


def stencil_over_written_access_node() -> tuple[dace.SDFG, dace.nodes.MapEntry]:
    """A stencil whose three reads all pass through the ONE access node the previous map wrote."""
    sdfg = dace.SDFG("stencil_over_written")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64, transient=True)
    sdfg.add_array("C", [8], dace.float64)
    state = sdfg.add_state()

    b = state.add_access("B")
    fill_entry, fill_exit = state.add_map("fill", dict(j="0:8"))
    fill = state.add_tasklet("fill", {"a": None}, {"o": None}, "o = a * 2.0")
    state.add_memlet_path(state.add_read("A"), fill_entry, fill, dst_conn="a", memlet=Memlet("A[j]"))
    state.add_memlet_path(fill, fill_exit, b, src_conn="o", memlet=Memlet("B[j]"))

    me, mx = state.add_map("stencil", dict(i="1:7"))
    tasklet = state.add_tasklet("t", {"l": None, "m": None, "r": None}, {"z": None}, "z = l + m + r")
    for conn, index in (("l", "i - 1"), ("m", "i"), ("r", "i + 1")):
        state.add_memlet_path(b, me, tasklet, dst_conn=conn, memlet=Memlet(f"B[{index}]"))
    state.add_memlet_path(tasklet, mx, state.add_write("C"), src_conn="z", memlet=Memlet("C[i]"))
    sdfg.validate()
    return sdfg, me


def test_reads_of_one_written_access_node_leave_no_dangling_connector():
    """Nesting routes the whole body through ONE connector per container, so the map entry must
    not keep the other reads' connectors behind -- they would dangle with no edge to carry."""
    sdfg, map_entry = stencil_over_written_access_node()
    assert len([c for c in map_entry.out_connectors if c.startswith("OUT_")]) == 3, (
        "test setup: expected the three stencil reads on separate connectors"
    )

    ref = np.arange(8, dtype=np.float64)
    expected = np.zeros(8)
    sdfg(A=ref.copy(), C=expected)

    assert NestInnermostMapBodyIntoNSDFG(nest_provably_divisible=True).apply_pass(sdfg, {})

    for state in sdfg.states():
        for node in state.nodes():
            for conn in node.out_connectors:
                assert any(e.src_conn == conn for e in state.out_edges(node)), (
                    f"dangling out-connector {conn} on {node}"
                )
            for conn in node.in_connectors:
                assert any(e.dst_conn == conn for e in state.in_edges(node)), f"dangling in-connector {conn} on {node}"
    sdfg.validate()

    got = np.zeros(8)
    sdfg(A=ref.copy(), C=got)
    np.testing.assert_allclose(got, expected)


def map_with_a_nested_body_reading_a_prefix() -> dace.SDFG:
    """A map whose body holds a two-state NestedSDFG next to a tasklet, the NestedSDFG wired through
    prefix memlets (``a[0:i + 1]``) over full-size inner arrays, as CloudSC's peeled ``zqxn`` solve.
    ``b[i] = 3 * a[i] + 1.5`` and ``d[i] = 3 * c[i]``."""
    inner = dace.SDFG("two_state_body")
    inner.add_symbol("i", dace.int64)
    inner.add_array("a", ("N",), dace.float64)
    inner.add_array("b", ("N",), dace.float64)
    inner.add_scalar("t", dace.float64, transient=True)
    first = inner.add_state("first", is_start_block=True)
    second = inner.add_state("second")
    inner.add_edge(first, second, dace.InterstateEdge())
    double = first.add_tasklet("double", {"x": None}, {"o": None}, "o = x * 2.0")
    first.add_edge(first.add_read("a"), None, double, "x", Memlet("a[i]"))
    doubled = first.add_access("t")
    first.add_edge(double, "o", doubled, None, Memlet("t"))
    shift = first.add_tasklet("shift", {"x": None}, {"o": None}, "o = x + 0.5")
    first.add_edge(doubled, None, shift, "x", Memlet("t"))
    first.add_edge(shift, "o", first.add_write("t"), None, Memlet("t"))
    bump = second.add_tasklet("bump", {"x": None}, {"o": None}, "o = x + 1.0")
    second.add_edge(second.add_read("t"), None, bump, "x", Memlet("t"))
    bumped = second.add_access("t")
    second.add_edge(bump, "o", bumped, None, Memlet("t"))
    store = second.add_tasklet("store", {"x": None, "y": None}, {"o": None}, "o = x + y")
    second.add_edge(bumped, None, store, "x", Memlet("t"))
    second.add_edge(second.add_read("a"), None, store, "y", Memlet("a[i]"))
    second.add_edge(store, "o", second.add_write("b"), None, Memlet("b[i]"))

    sdfg = dace.SDFG("nested_body_reading_a_prefix")
    for name in "abcd":
        sdfg.add_array(name, ("N",), dace.float64)
    state = sdfg.add_state("main")
    me, mx = state.add_map("m", dict(i="0:N"))
    body = state.add_nested_sdfg(inner, {"a": None}, {"b": None}, symbol_mapping={"i": "i", "N": "N"})
    state.add_memlet_path(state.add_read("a"), me, body, dst_conn="a", memlet=Memlet("a[0:i + 1]"))
    state.add_memlet_path(body, mx, state.add_write("b"), src_conn="b", memlet=Memlet("b[0:i + 1]"))
    triple = state.add_tasklet("triple", {"x": None}, {"o": None}, "o = x * 3.0")
    state.add_memlet_path(state.add_read("c"), me, triple, dst_conn="x", memlet=Memlet("c[i]"))
    state.add_memlet_path(triple, mx, state.add_write("d"), src_conn="o", memlet=Memlet("d[i]"))
    sdfg.validate()
    return sdfg


def test_nested_body_reading_a_prefix_is_flattened_into_the_body():
    """The walker never descends into a NestedSDFG inside a body, so one left there runs once per tile."""
    sdfg = map_with_a_nested_body_reading_a_prefix()

    NestInnermostMapBodyIntoNSDFG(nest_provably_divisible=True).apply_pass(sdfg, {})

    sdfg.validate()
    bodies = [node for node in next(iter(sdfg.states())).nodes() if isinstance(node, dace.nodes.NestedSDFG)]
    assert len(bodies) == 1
    assert not any(isinstance(node, dace.nodes.NestedSDFG) for node, _ in bodies[0].sdfg.all_nodes_recursive())


@pytest.mark.parametrize("n", [16, 17])
def test_nested_body_reading_a_prefix_writes_every_lane(n):
    rng = np.random.default_rng(seed=n)
    a, c = rng.random(n), rng.random(n)
    b, d = np.zeros(n), np.zeros(n)
    sdfg = map_with_a_nested_body_reading_a_prefix()
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=ISA.SCALAR)).apply_pass(sdfg, {})

    sdfg(a=a.copy(), b=b, c=c.copy(), d=d, N=n)

    np.testing.assert_allclose(b, 3.0 * a + 1.5, rtol=1e-12)
    np.testing.assert_allclose(d, 3.0 * c, rtol=1e-12)
