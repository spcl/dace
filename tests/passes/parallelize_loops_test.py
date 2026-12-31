# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the ``ParallelizeLoops`` pass.

What needs guarding is not "does it lift a loop" -- ``LoopToMap`` owns that -- but the assumptions
that let the pass reuse analysis across probes:

* a lift never changes a surviving block's ``free_symbols``, which is what lets the memo live for
  the whole pass instead of being rebuilt per lift. A stale entry makes the "symbol used after the
  loop" check wrongly ACCEPT, which is a miscompile, so it is asserted rather than argued.
* reusing analysis never costs a map against the plain matcher. An earlier version cached refusals
  too and lost one here, because a lift can make a loop liftable that is nowhere near it.
"""

import copy
import warnings
from collections import Counter
from typing import Any
from unittest import mock

import numpy as np
import pytest

import dace
from dace.libraries.blas import MatMul
from dace.libraries.standard.nodes import FillLibraryNode
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.facts_analysis import FactsAnalysis
from dace.sdfg.propagation import propagate_memlets_sdfg
from dace.sdfg.state import BreakBlock, ConditionalBlock, ControlFlowRegion, LoopRegion, SymbolResolver
from dace.sdfg.utils import prune_stale_symbol_mappings
from dace.transformation.interstate.loop_to_map import (
    LiftContext,
    LoopLift,
    LoopToMap,
    block_free_symbols,
    build_lift_context,
    build_lift_invariants,
    control_flow_reads,
    loop_facts_of,
    read_before_written,
)
from dace.transformation.passes.analysis import smt_dependence
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR
from dace.transformation.passes.canonicalize.pipeline import CanonicalizationPipeline, canonicalize
from dace.transformation.passes.parallelization import parallelize_loops
from dace.transformation.passes.parallelization.contracts import versioning
from dace.transformation.passes.parallelization.contracts.guarded_scatter import ScatterToGuardedMaps
from dace.transformation.passes.parallelization.parallelize_loops import (
    REFUSALS,
    ParallelizeLoops,
    ProbeSession,
    candidate_loops,
    loop_order_key,
    loop_parallelizes,
    parallelize_loop,
)
from dace.transformation.passes.pattern_matching import PatternMatchAndApplyRepeated

N = 24


@dace.program
def three_independent_sweeps(a: dace.float64[N, N], b: dace.float64[N, N], c: dace.float64[N]):
    for i in range(N):
        for j in range(N):
            a[i, j] = b[i, j] * 2.0 + 1.0
    for i in range(N):
        c[i] = a[i, i]
    for i in range(N):
        for j in range(N):
            b[i, j] = a[i, j] - c[i]


def map_count(sdfg: dace.SDFG) -> int:
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))


def loop_count(sdfg: dace.SDFG) -> int:
    return sum(
        1 for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion) and r.loop_variable
    )


def all_blocks(sdfg: dace.SDFG):
    out = []
    for sd in sdfg.all_sdfgs_recursive():
        for cfg in sd.all_control_flow_regions(recursive=True):
            out.append(cfg)
            out.extend(cfg.nodes())
    return out


def test_lift_never_changes_a_surviving_blocks_free_symbols():
    """The invariant the pass-lifetime ``free_symbols`` memo rests on.

    A lift swaps a LoopRegion for a state holding a Map plus a NestedSDFG. The map range reuses the
    loop's own bound expressions, and the iterate is defined by the loop before and by the map scope
    after -- so no block that survives the lift gains or loses a free symbol.
    """
    sdfg = three_independent_sweeps.to_sdfg(simplify=True)
    real_apply = LoopLift.lift_in
    mismatches = []
    comparisons = 0

    def checking_apply(self, graph, inner_sdfg):
        root = inner_sdfg
        while root.parent_sdfg is not None:
            root = root.parent_sdfg
        before = {b: set(b.free_symbols) for b in all_blocks(root)}
        out = real_apply(self, graph, inner_sdfg)
        nonlocal comparisons
        for block, was in before.items():
            if block.parent_graph is None and not isinstance(block, dace.SDFG):
                continue  # detached by the lift; the memo can never be asked about it again
            comparisons += 1
            now = set(block.free_symbols)
            if now != was:
                mismatches.append((block, sorted(was - now), sorted(now - was)))
        return out

    LoopLift.lift_in = checking_apply
    try:
        ParallelizeLoops(propagate=False).apply_pass(sdfg, {})
    finally:
        LoopLift.lift_in = real_apply

    assert comparisons > 0, "no lift happened, so the invariant was never exercised"
    assert not mismatches, (
        f"a lift changed a surviving block's free symbols, so the pass-lifetime memo is unsound: {mismatches}"
    )


def test_reused_analysis_costs_no_maps_against_the_matcher():
    """Sharing analysis must not lose parallelism. Caching REFUSALS did, which is why it is gone."""
    base = three_independent_sweeps.to_sdfg(simplify=True)

    reference = copy.deepcopy(base)
    PatternMatchAndApplyRepeated([LoopToMap()]).apply_pass(reference, {})

    candidate = copy.deepcopy(base)
    ParallelizeLoops().apply_pass(candidate, {})

    assert map_count(candidate) >= map_count(reference)
    assert loop_count(candidate) <= loop_count(reference)
    candidate.validate()


def test_lifts_outermost_first():
    """Order is correctness-relevant, not a preference: lifting the inner loop first puts the body
    behind a NestedSDFG whose propagated memlet fails the enclosing loop's ``a*i+b`` write check."""
    sdfg = three_independent_sweeps.to_sdfg(simplify=True)
    depths = [loop_order_key(loop) for loop in sorted(candidate_loops(sdfg), key=loop_order_key)]
    assert depths == sorted(depths), "candidates must be visited outermost-first"


def test_invariants_survive_the_per_lift_context_rebuild():
    """The memo has to outlive the context, or it saves nothing: contexts are dropped every lift."""
    sdfg = three_independent_sweeps.to_sdfg(simplify=True)
    invariants = build_lift_invariants(sdfg)
    assert invariants.block_free_symbols == {}

    block = all_blocks(sdfg)[0]
    ctx = build_lift_context(sdfg, invariants)
    assert isinstance(ctx, LiftContext) and ctx.invariants is invariants
    first = block_free_symbols(block, ctx)

    rebuilt = build_lift_context(sdfg, invariants)
    assert block in rebuilt.invariants.block_free_symbols, "the memo did not survive the rebuild"
    assert block_free_symbols(block, rebuilt) is first


@dace.program
def prefix_max(x: dace.float64[N], out: dace.float64[N]):
    best = -1.0
    for i in range(N):
        v = abs(x[i])
        if v > best:
            best = v + 0
        out[i] = best


def test_a_running_max_with_a_conditional_update_stays_a_loop():
    """``best`` becomes a symbol read by the ``if`` and assigned in its branch; hiding that read made
    the loop look parallel and the map computed a per-element max, not a prefix max (cegterg)."""
    sdfg = prefix_max.to_sdfg(simplify=True)
    ParallelizeLoops().apply_pass(sdfg, {})
    sdfg.validate()

    assert any(isinstance(region, LoopRegion) for region in sdfg.all_control_flow_regions(recursive=True))
    x = np.random.default_rng(7).standard_normal(N) * 4.0
    out = np.zeros(N)
    sdfg(x=x, out=out)
    assert np.array_equal(out, np.maximum.accumulate(np.maximum(np.abs(x), -1.0)))


def test_numerics_survive_the_pass():
    sdfg = three_independent_sweeps.to_sdfg(simplify=True)
    ParallelizeLoops().apply_pass(sdfg, {})
    sdfg.validate()

    a = np.zeros((N, N))
    b = np.random.rand(N, N)
    c = np.zeros(N)
    a_ref, b_ref, c_ref = a.copy(), b.copy(), c.copy()
    three_independent_sweeps.f(a_ref, b_ref, c_ref)

    sdfg(a=a, b=b, c=c)
    assert np.allclose(a, a_ref)
    assert np.allclose(b, b_ref)
    assert np.allclose(c, c_ref)


def test_a_lift_never_moves_the_sdfgs_own_free_symbols():
    """The invariant the whole-graph walk gate rests on.

    ``LoopToMap.apply`` used to ask for ``sdfg.free_symbols`` twice per lift -- once mid-rewrite and
    once at the end -- purely to spot symbols the lift turned free. It cannot turn any symbol free
    that the loop did not itself define: the iterate is defined by the loop before and the map after,
    and the body's interstate assignments move inside the nested SDFG together with every use of
    them. So the set is the same on both sides of a lift, and a loop declaring none of those symbols
    skips both walks. Measured on CloudSC: unchanged across all 314 lifts, 310 of which declare
    nothing. Asserted rather than argued -- a lift that did move the set would leave the next
    context holding a stale ``sdfg_free_symbols`` and mis-report what the FOLLOWING lift freed.
    """
    sdfg = three_independent_sweeps.to_sdfg(simplify=True)
    real_apply = LoopLift.lift_in
    moved = []
    lifts = 0

    def checking_apply(self, graph, inner_sdfg):
        before = set(inner_sdfg.free_symbols)
        out = real_apply(self, graph, inner_sdfg)
        nonlocal lifts
        lifts += 1
        after = set(inner_sdfg.free_symbols)
        if after != before:
            moved.append((inner_sdfg.label, sorted(after - before), sorted(before - after)))
        return out

    LoopLift.lift_in = checking_apply
    try:
        ParallelizeLoops(propagate=False).apply_pass(sdfg, {})
    finally:
        LoopLift.lift_in = real_apply

    assert lifts > 0, "nothing was lifted, so the invariant was never exercised"
    assert not moved, f"a lift moved the SDFG free symbols: {moved}"
    sdfg.validate()


def test_a_loop_that_declares_a_body_symbol_still_gets_it_deregistered():
    """The gate must NOT fire for a loop whose body assigns a declared symbol.

    This is the case the two whole-graph walks exist for: ``k`` is declared on the SDFG and assigned
    on an interstate edge INSIDE the loop body, so the lift moves its definition into the nested
    SDFG. The lift has to deregister it and let the nested node map what it still needs; skipping
    the walk here would leave ``sdfg.symbols`` holding a symbol nothing defines any more.
    """
    sdfg = dace.SDFG("declared_body_symbol")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_symbol("n", dace.int64)
    loop = LoopRegion("sweep", "i < n", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    first = loop.add_state("assign_k", is_start_block=True)
    second = loop.add_state("use_k")
    # ``k`` is DECLARED on the SDFG and defined only here, inside the body.
    loop.add_edge(first, second, dace.InterstateEdge(assignments={"k": "i"}))
    tasklet = second.add_tasklet("w", {}, {"o"}, "o = k")
    second.add_edge(tasklet, "o", second.add_write("a"), None, dace.Memlet("a[i]"))
    sdfg.validate()

    assert ParallelizeLoops(propagate=False).apply_pass(sdfg, {}), "the loop was not lifted"
    sdfg.validate()
    assert "k" not in sdfg.symbols, "a symbol defined only inside the lifted body stayed declared"

    out = np.zeros(N)
    sdfg(a=out, n=N)
    assert np.allclose(out, np.arange(N)), f"wrong values after the lift: {out}"


@dace.program
def sequential_outer_parallel_inner(a: dace.float64[N, N], b: dace.float64[N, N]):
    """A carried outer sweep over parallel inner ones, so a lift always has an ENCLOSING region."""
    for t in range(1, N):
        for j in range(N):
            b[t, j] = a[t - 1, j] * 2.0
        for j in range(N):
            a[t, j] = b[t, j] + 1.0


def test_a_lift_only_ever_removes_from_an_enclosing_regions_read_write_sets():
    """The invariant that lets an ancestor's cached read/write sets be PATCHED, not rebuilt.

    A lift adds no access: it re-homes the ones it finds behind a nested SDFG that re-exposes them
    through its connectors. So nothing can enter an enclosing region's read or write set, and the
    only names that leave are the body-local containers the lift internalized. Measured over every
    CloudSC lift -- 334 enclosing observations, 0 additions -- and asserted here, because an
    addition would leave an ancestor's patched set MISSING a container and the write analysis that
    reads it would then accept a loop it must refuse.
    """
    sdfg = sequential_outer_parallel_inner.to_sdfg(simplify=True)
    real_apply = LoopLift.lift_in
    additions = []
    unexplained = []
    observations = 0

    def checking_apply(self, graph, inner_sdfg):
        ancestors = []
        region = graph
        while region is not None and not isinstance(region, dace.SDFG):
            read_set, write_set = region.read_and_write_sets()
            ancestors.append((region, set(read_set), set(write_set)))
            region = region.parent_graph
        out = real_apply(self, graph, inner_sdfg)
        ctx = vars(self).get("lift_context")
        gone = set() if ctx is None or ctx.internalized_data is None else ctx.internalized_data
        nonlocal observations
        for region, was_read, was_written in ancestors:
            if region.parent_graph is None:
                continue  # detached by the lift; nothing will ask about it again
            observations += 1
            now_read, now_written = region.read_and_write_sets()
            added = (set(now_read) - was_read) | (set(now_written) - was_written)
            removed = (was_read - set(now_read)) | (was_written - set(now_written))
            if added:
                additions.append((region.label, sorted(added)))
            if removed - gone:
                unexplained.append((region.label, sorted(removed - gone)))
        return out

    LoopLift.lift_in = checking_apply
    try:
        ParallelizeLoops(propagate=False).apply_pass(sdfg, {})
    finally:
        LoopLift.lift_in = real_apply

    assert observations > 0, "no enclosing region was observed, so the invariant was never exercised"
    assert not additions, f"a lift ADDED to an enclosing region read/write set: {additions}"
    assert not unexplained, f"a name left an enclosing set without being internalized: {unexplained}"


GATHER_SUM_LEN = dace.symbol("GATHER_SUM_LEN")


@dace.program
def gathered_sum(
    a: dace.float64[GATHER_SUM_LEN],
    b: dace.float64[GATHER_SUM_LEN],
    ip: dace.int32[GATHER_SUM_LEN],
    out: dace.float64[1],
):
    total = 0.0
    for i in range(GATHER_SUM_LEN):
        total = total + a[i] * b[ip[i]]
    out[0] = total


def test_a_lifted_gather_reduction_keeps_its_accumulator():
    """s4115: re-propagating the lifted reduction's nested body lost the sum (it came back 0)."""
    from dace.transformation.passes.canonicalize.pipeline import canonicalize
    from dace.transformation.passes.finalize.finalize import finalize_for_target

    sdfg = gathered_sum.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=True, validate_all=False, target="cpu")
    finalize_for_target(sdfg, "cpu", validate=True)
    rng = np.random.default_rng(0)
    a, b = rng.random(64), rng.random(64)
    ip = rng.integers(0, 64, 64).astype(np.int32)
    out = np.zeros(1)
    sdfg(a=a, b=b, ip=ip, out=out, GATHER_SUM_LEN=64)
    assert np.isclose(out[0], np.sum(a * b[ip])), (out[0], np.sum(a * b[ip]))


def test_a_mapping_the_callee_stopped_needing_is_pruned():
    """A nested SDFG node must not map a symbol its own SDFG no longer reads.

    A lift moves the loop's interstate assignments INTO the new body, so a symbol the enclosing
    SDFG used to receive from outside can end up produced inside it. The wrapping node still maps
    it, and a mapping's VALUE is what keeps a name alive in the CALLER -- so the entry holds a
    symbol one level up that nothing defines any more. Harmless where it sits, and a hard failure
    the moment that scope is itself nested: azimint_naive died on ``Missing symbols on nested SDFG:
    ['__map_fusion___tmp0', '__map_fusion___tmp1']``, one lift making the entry stale and a later
    one tripping over it.
    """
    inner = dace.SDFG("callee_binds_it")
    inner.add_array("a", (4,), dace.float64)
    inner.add_symbol("k", dace.int64)
    first = inner.add_state("first", is_start_block=True)
    second = inner.add_state("second")
    # ``k`` is ASSIGNED here, so the callee does not need it from outside -- it is not free.
    inner.add_edge(first, second, dace.InterstateEdge(assignments={"k": "1"}))
    second.add_edge(
        second.add_tasklet("w", {}, {"o"}, "o = 2.0"), "o", second.add_write("a"), None, dace.Memlet("a[k]")
    )

    sdfg = dace.SDFG("caller")
    sdfg.add_array("a", (4,), dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    node = state.add_nested_sdfg(inner, {}, {"a"})
    state.add_edge(node, "a", state.add_write("a"), None, dace.Memlet("a[0:4]"))
    node.symbol_mapping["k"] = dace.symbolic.pystr_to_symbolic("k")

    assert "k" not in {str(s) for s in inner.free_symbols}, "fixture broken: the callee still needs k"
    assert "k" in {str(s) for s in sdfg.free_symbols}, "the stale entry should keep k alive in the caller"

    assert prune_stale_symbol_mappings(sdfg) == 1
    assert "k" not in node.symbol_mapping
    assert "k" not in {str(s) for s in sdfg.free_symbols}, "pruning did not release the caller"
    sdfg.validate()


def test_an_extent_only_a_library_node_needs_stays_mapped():
    """A GEMM's summed extent stands in no code until the node is expanded. Pruned before that, it became a program
    argument (qe_cegterg asked for ``K``)."""
    fill = dace.SDFG("fill_rows")
    for name in ("K", "C"):
        fill.add_symbol(name, dace.int64)
    fill.add_array("a", ["C", "C"], dace.float64)
    fill.add_view("rows", ["K", "C"], dace.float64, strides=[dace.symbol("C"), 1])
    state = fill.add_state()
    three = FillLibraryNode("three", value=3.0)
    rows = state.add_access("rows")
    state.add_edge(three, FillLibraryNode.OUTPUT_CONNECTOR_NAME, rows, None, dace.Memlet("rows[0:K, 0:C]"))
    state.add_edge(rows, "views", state.add_write("a"), None, dace.Memlet("a[0:C, 0:C]"))

    middle = dace.SDFG("middle")
    for name in ("rows_filled", "C"):
        middle.add_symbol(name, dace.int64)
    middle.add_array("a", ["C", "C"], dace.float64)
    state = middle.add_state()
    inner = state.add_nested_sdfg(fill, {}, {"a"}, {"K": "rows_filled", "C": "C"})
    state.add_edge(inner, "a", state.add_write("a"), None, dace.Memlet("a[0:C, 0:C]"))

    sdfg = dace.SDFG("caller_of_a_library_node")
    for name in ("R", "C"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("a", ["C", "C"], dace.float64)
    state = sdfg.add_state()
    outer = state.add_nested_sdfg(middle, {}, {"a"}, {"rows_filled": "R - 1", "C": "C"})
    state.add_edge(outer, "a", state.add_write("a"), None, dace.Memlet("a[0:C, 0:C]"))

    assert "K" not in fill.used_symbols(all_symbols=False), "fixture broken: something but the library node uses K"
    assert prune_stale_symbol_mappings(sdfg) == 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sdfg.validate()
    a = np.zeros((5, 5))
    sdfg(a=a, R=4, C=5)
    assert np.array_equal(a, np.repeat([[3.0], [3.0], [3.0], [0.0], [0.0]], 5, axis=1))


def test_a_symbol_only_the_shape_of_a_view_names_stays_mapped():
    """Reproducer (never remove): the batch size of a product on views was pruned as unused, so the expanded product
    ran with an unbound size (cp2k_density_matrix_trs4 crashed)."""
    inner = dace.SDFG("product_on_views")
    batch, size, total = (dace.symbol(name, dace.int64) for name in ("BATCH", "M", "TOTAL"))
    for symbol in (batch, size, total):
        inner.add_symbol(symbol.name, dace.int64)
    state = inner.add_state()
    product = MatMul("product")
    state.add_node(product)
    for name in ("a", "b", "c"):
        inner.add_array(name, [total], dace.float64)
        inner.add_view(f"{name}_view", [batch, size, size], dace.float64)
        view, whole = state.add_access(f"{name}_view"), dace.Memlet(f"{name}_view[0:BATCH, 0:M, 0:M]")
        if name == "c":
            state.add_edge(product, "_c", view, None, whole)
            state.add_edge(view, "views", state.add_write(name), None, dace.Memlet(f"{name}[0:TOTAL]"))
        else:
            state.add_edge(state.add_read(name), None, view, "views", dace.Memlet(f"{name}[0:TOTAL]"))
            state.add_edge(view, None, product, f"_{name}", whole)
    sdfg = dace.SDFG("caller_of_product")
    for name in ("B", "M"):
        sdfg.add_symbol(name, dace.int64)
    state = sdfg.add_state()
    mapping = {"BATCH": "B", "M": "M", "TOTAL": "B * M * M"}
    node = state.add_nested_sdfg(inner, {"a", "b"}, {"c"}, mapping)
    for name in ("a", "b", "c"):
        sdfg.add_array(name, ["B * M * M"], dace.float64)
        whole = dace.Memlet(f"{name}[0:B * M * M]")
        if name == "c":
            state.add_edge(node, name, state.add_write(name), None, whole)
        else:
            state.add_edge(state.add_read(name), None, node, name, whole)

    assert prune_stale_symbol_mappings(sdfg) == 0
    assert node.symbol_mapping.keys() == mapping.keys()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sdfg.validate()

    rng = np.random.default_rng(3)
    a, b, c = rng.random(36), rng.random(36), np.zeros(36)
    sdfg(a=a, b=b, c=c, B=4, M=3)
    assert np.allclose(c.reshape(4, 3, 3), a.reshape(4, 3, 3) @ b.reshape(4, 3, 3))


@dace.program
def one_sweep(a: dace.float64[N], b: dace.float64[N]):
    for i in range(N):
        b[i] = a[i] * 2.0 + 1.0


@dace.program
def carried_sweep(a: dace.float64[N], b: dace.float64[N]):
    for i in range(1, N):
        a[i] = a[i - 1] + b[i]


@dace.program
def permuted_scatter(a: dace.float64[N], b: dace.float64[N], idx: dace.int64[N]):
    for i in range(N):
        a[idx[i]] = b[i]


def test_lifting_one_loop_leaves_the_sdfg_the_sweep_leaves():
    """A pass that lifts one given loop must get the sweep's post-lift steps, not a bare ``LoopToMap.apply``."""
    swept = one_sweep.to_sdfg(simplify=True)
    ParallelizeLoops().apply_pass(swept, {})

    single = one_sweep.to_sdfg(simplify=True)
    (loop,) = candidate_loops(single)
    assert parallelize_loop(single, loop)

    single.validate()
    assert single.hash_sdfg() == swept.hash_sdfg()


def test_a_loop_the_probe_refuses_is_left_untouched():
    sdfg = carried_sweep.to_sdfg(simplify=True)
    before = sdfg.hash_sdfg()
    (loop,) = candidate_loops(sdfg)

    assert not parallelize_loop(sdfg, loop)
    assert sdfg.hash_sdfg() == before


def test_a_proven_lift_is_taken_where_the_probe_refuses():
    """A caller's own proof (here: ``idx`` is a permutation) replaces the probe, which cannot see it."""
    sdfg = permuted_scatter.to_sdfg(simplify=True)
    (loop,) = candidate_loops(sdfg)
    assert not LoopToMap.can_be_applied_to(sdfg, loop=loop), "fixture broken: the probe accepts the scatter"

    assert parallelize_loop(sdfg, loop, proven=True)
    assert loop_count(sdfg) == 0
    sdfg.validate()

    rng = np.random.default_rng(0)
    a = np.zeros(N)
    b = rng.random(N)
    idx = rng.permutation(N).astype(np.int64)
    a_ref = a.copy()
    a_ref[idx] = b
    sdfg(a=a, b=b, idx=idx)
    np.testing.assert_array_equal(a, a_ref)


@dace.program
def two_deep_nest(a: dace.float64[N, N], b: dace.float64[N, N]):
    for i in range(N):
        for j in range(N):
            a[i, j] = b[i, j] + 1.0


def lifted_states(sdfg: dace.SDFG) -> list[dace.SDFGState]:
    captured: list[dace.SDFGState] = []
    original = parallelize_loops.propagate_lifted

    def capture(states, resolver, within=None):
        if within is None:
            captured.extend(states)
        return original(states, resolver, within)

    with mock.patch.object(parallelize_loops, "propagate_lifted", side_effect=capture):
        assert ParallelizeLoops(propagate=False).apply_pass(sdfg, {}) == 2
    return captured


def memlet_texts(sdfg: dace.SDFG) -> list[str]:
    return [str(e.data) for sd in sdfg.all_sdfgs_recursive() for st in sd.states() for e in st.edges()]


def propagated_directly(states: list[dace.SDFGState]) -> list[dace.SDFGState]:
    original = parallelize_loops.propagate_memlets_state
    with mock.patch.object(parallelize_loops, "propagate_memlets_state", side_effect=original) as spy:
        parallelize_loops.propagate_lifted(list(states), SymbolResolver())
    return [c.args[1] for c in spy.call_args_list]


def test_a_lifted_state_inside_another_lifted_state_is_propagated_once_through_it():
    sdfg = two_deep_nest.to_sdfg(simplify=True)
    outer, inner = sorted(lifted_states(sdfg), key=lambda st: st.sdfg is not sdfg)
    assert inner.sdfg.parent is outer, "fixture broken: the inner lift is not nested in the outer one"
    lifted = memlet_texts(sdfg)

    reference = copy.deepcopy(sdfg)
    propagate_memlets_sdfg(reference)
    assert lifted == memlet_texts(reference)
    assert propagated_directly([inner, outer]) == [outer]


def test_a_lifted_state_whose_holder_is_not_pending_is_propagated_itself():
    sdfg = two_deep_nest.to_sdfg(simplify=True)
    outer, inner = sorted(lifted_states(sdfg), key=lambda st: st.sdfg is not sdfg)
    assert inner.sdfg.parent is outer
    assert propagated_directly([inner]) == [inner]


def context_facts(sd: dace.SDFG) -> tuple[dict[str, list[dace.SDFGState]], list[Any], set[str]]:
    ctx = build_lift_context(sd, build_lift_invariants(sd))
    access = {name: list(states) for name, states in ctx.access_states.items()}
    return access, list(ctx.block_order), set(sd.free_symbols)


def test_a_lift_leaves_every_other_sdfgs_context_exact() -> None:
    """The invariant that lets a lift drop only its OWN SDFG's context.

    A lift rewrites its own SDFG, and outside it touches only the mapping of the node nesting it,
    which only the parent's free symbols read. So every other SDFG's access-node index, block order
    and free symbols are unchanged. A kept context that went stale would hand the next probe a wrong
    index or a wrong "used after the loop" answer, which is a miscompile, so it is asserted.
    """
    sdfg = three_independent_sweeps.to_sdfg(simplify=True)
    real_apply = LoopLift.lift_in
    stale: list[str] = []
    comparisons = 0
    nested_lifts = 0

    def checking_apply(self: LoopToMap, graph: ControlFlowRegion, inner_sdfg: dace.SDFG) -> Any:
        root = inner_sdfg
        while root.parent_sdfg is not None:
            root = root.parent_sdfg
        pnode = inner_sdfg.parent_nsdfg_node
        keys = None if pnode is None else tuple(pnode.symbol_mapping.keys())
        before = {sd: context_facts(sd) for sd in root.all_sdfgs_recursive() if sd is not inner_sdfg}
        out = real_apply(self, graph, inner_sdfg)
        nonlocal comparisons, nested_lifts
        nested_lifts += pnode is not None
        mapping_moved = pnode is not None and keys != tuple(pnode.symbol_mapping.keys())
        for sd, was in before.items():
            if mapping_moved and sd is inner_sdfg.parent_sdfg:
                continue  # the one context the pass drops besides the lifted SDFG's own
            comparisons += 1
            if context_facts(sd) != was:
                stale.append(sd.label)
        return out

    LoopLift.lift_in = checking_apply
    try:
        ParallelizeLoops(propagate=False).apply_pass(sdfg, {})
    finally:
        LoopLift.lift_in = real_apply

    assert nested_lifts > 0 and comparisons > 0, "no lift ran beside another SDFG, so nothing was exercised"
    assert not stale, f"a lift changed the context of an SDFG it did not lift in: {stale}"


@dace.program
def colliding_scatter_then_independent(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in range(N):
        a[min(i, N - 1 - i)] = b[i]
    for i in range(N):
        c[i] = b[i] + 1.0


def test_a_refused_loop_is_probed_once() -> None:
    """The sweep probes each loop of a level once: a refused loop is not re-probed after the lifts around it."""
    sdfg = colliding_scatter_then_independent.to_sdfg(simplify=True)
    real_can = LoopLift.can_lift
    probes: list[LoopRegion] = []

    def spy_can(self: LoopLift, graph: ControlFlowRegion, inner_sdfg: dace.SDFG, permissive: bool = False) -> bool:
        probes.append(self.loop)
        return real_can(self, graph, inner_sdfg, permissive)

    LoopLift.can_lift = spy_can
    try:
        ParallelizeLoops(propagate=False).apply_pass(sdfg, {})
    finally:
        LoopLift.can_lift = real_can

    refused = candidate_loops(sdfg)
    assert len(refused) == 1 and map_count(sdfg) == 1, "the colliding scatter must stay a loop, the other lift"
    assert probes.count(refused[0]) == 1, probes


def test_a_sweep_never_rebuilds_the_cfg_list(monkeypatch) -> None:
    """Every lift rebuilt the CFG list of the whole tree: 9% of the parallelize stage on warpx_field_gather
    (3300 lifts in one SDFG). The graph operations keep it exact in place."""
    sdfg = three_independent_sweeps.to_sdfg(simplify=True)
    lists = [sdfg.cfg_list]
    original = dace.sdfg.state.AbstractControlFlowRegion.reset_cfg_list

    def recorded(self):
        result = original(self)
        if sdfg.cfg_list is not lists[-1]:
            lists.append(sdfg.cfg_list)
        return result

    monkeypatch.setattr(dace.sdfg.state.AbstractControlFlowRegion, "reset_cfg_list", recorded)
    lifted = ParallelizeLoops(propagate=False).apply_pass(sdfg, {})
    assert lifted and lifted > 1, lifted
    assert len(lists) == 1, len(lists)
    assert sdfg.cfg_list == list(sdfg.all_control_flow_regions(recursive=True))
    sdfg.validate()


@dace.program
def many_sibling_sweeps(a: dace.float64[N, N], b: dace.float64[N, N], c: dace.float64[N]):
    for i in range(N):
        for j in range(N):
            a[i, j] = b[i, j] * 2.0
    for i in range(N):
        c[i] = a[i, i] + 1.0
    for i in range(N):
        for j in range(N):
            b[i, j] = a[i, j] - c[j]
    for i in range(N):
        c[i] = c[i] * b[i, 0]
    for i in range(N):
        for j in range(N):
            a[i, j] = a[i, j] + b[j, i]


def test_a_sweep_patches_its_context_instead_of_rebuilding_it_per_lift(monkeypatch) -> None:
    """Rebuilding the context walks the whole SDFG once per lift: quadratic in the loop count, 22% of
    the parallelize stage on warpx_field_gather (3300 lifts in one SDFG)."""
    from dace.transformation.passes.parallelization import parallelize_loops

    sdfg = many_sibling_sweeps.to_sdfg(simplify=True)
    built: list[dace.SDFG] = []
    original = parallelize_loops.build_lift_context

    def recorded(sd, *args, **kwargs):
        built.append(sd)
        return original(sd, *args, **kwargs)

    monkeypatch.setattr(parallelize_loops, "build_lift_context", recorded)
    lifted = ParallelizeLoops(propagate=False).apply_pass(sdfg, {})
    assert lifted and lifted >= 5, lifted
    assert len(built) == len(set(map(id, built))), f"a context was rebuilt: {[sd.label for sd in built]}"


def test_a_patched_context_is_the_context_a_rebuild_builds(monkeypatch) -> None:
    """A patched context that drifted from the graph hands the next probe a wrong access index or a
    wrong "used after the loop" answer, which is a miscompile."""
    from dace.transformation.interstate.loop_to_map import symbol_bindings
    from dace.transformation.passes.parallelization import parallelize_loops

    sdfg = many_sibling_sweeps.to_sdfg(simplify=True)
    checked = []
    original_context = parallelize_loops.patch_context

    def checked_context(ctx, sd, loop, region, site, added):
        patched = original_context(ctx, sd, loop, region, site, added)
        if patched:
            fresh = build_lift_context(sd, ctx.invariants)
            assert [id(b) for b in ctx.block_order] == [id(b) for b in fresh.block_order]
            assert {k: set(map(id, v)) for k, v in ctx.access_states.items() if v} == {
                k: set(map(id, v)) for k, v in fresh.access_states.items() if v
            }
            assert set(ctx.sdfg_free_symbols) == set(fresh.sdfg_free_symbols)
            if ctx.edge_assignments is not None:
                assert +ctx.edge_assignments == +symbol_bindings(fresh, sd)[0]
            checked.append(loop)
        return patched

    monkeypatch.setattr(parallelize_loops, "patch_context", checked_context)
    ParallelizeLoops(propagate=False).apply_pass(sdfg, {})
    assert len(checked) >= 5, "no context was patched, so nothing was exercised"


@dace.program
def colliding_scatter_then_four_independent(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N, 4]):
    for i in range(N):
        a[min(i, N - 1 - i)] = b[i]
    for i in range(N):
        c[i, 0] = b[i] + 1.0
    for i in range(N):
        c[i, 1] = b[i] + 2.0
    for i in range(N):
        c[i, 2] = b[i] + 3.0
    for i in range(N):
        c[i, 3] = b[i] + 4.0


@dace.program
def rows_with_a_scatter_then_four_independent(a: dace.float64[N, N], b: dace.float64[N, N], c: dace.float64[N, N, 4]):
    for i in range(N):
        for j in range(N):
            a[i, min(j, N - 1 - j)] = b[i, j]
        for j in range(N):
            c[i, j, 0] = b[i, j] + 1.0
        for j in range(N):
            c[i, j, 1] = b[i, j] + 2.0
        for j in range(N):
            c[i, j, 2] = b[i, j] + 3.0
        for j in range(N):
            c[i, j, 3] = b[i, j] + 4.0


def test_a_sweep_derives_an_sdfgs_facts_once_per_lift_in_it(monkeypatch) -> None:
    """Every lift restarts the sweep, and every probe read its SDFG's facts by walking all its interstate edges and
    descriptors: quadratic in the loop count, 41% of canonicalizing warpx_esirkepov_deposition."""
    sdfg = colliding_scatter_then_four_independent.to_sdfg(simplify=True)
    walked: list[dace.SDFG] = []
    applying = [False]
    original_walk, original_apply = dace.sdfg.sdfg.interstate_bound_names, LoopLift.lift_in

    def recorded(sd: dace.SDFG, *scope: Any) -> set[str]:
        if not applying[0]:
            walked.append(sd)
        return original_walk(sd, *scope)

    def apply(self: LoopToMap, graph: ControlFlowRegion, sd: dace.SDFG) -> None:
        applying[0] = True
        try:
            original_apply(self, graph, sd)
        finally:
            applying[0] = False

    monkeypatch.setattr(dace.sdfg.sdfg, "interstate_bound_names", recorded)
    monkeypatch.setattr(LoopLift, "lift_in", apply)
    lifted = ParallelizeLoops(propagate=False).apply_pass(sdfg, {})
    assert lifted == 4 and len(candidate_loops(sdfg)) == 1, "the scatter must stay a loop, every other lift"
    assert 0 < walked.count(sdfg) <= lifted + 1, f"{walked.count(sdfg)} probe walks for {lifted} lifts"


def test_the_probes_of_a_sweep_derive_each_scopes_facts_once_per_lift(monkeypatch) -> None:
    """Every probe derived the facts of its loop's scope and of each scope and SDFG enclosing it afresh: one Facts
    construction per nesting level per probe, the bulk of the parallelize stage on warpx_esirkepov_deposition. A
    lift re-derives them only inside the SDFG it lands in."""
    from dace.sdfg.state import SymbolResolver

    sdfg = rows_with_a_scatter_then_four_independent.to_sdfg(simplify=True)
    derived: Counter = Counter()
    outside: Counter = Counter()
    probing = [False]
    original_derive, original_probe = FactsAnalysis.established, LoopLift.can_lift

    def derive(self: SymbolResolver, block: Any, entry: Any) -> list[dace.symbolic.Relation]:
        if probing[0]:
            derived[(id(block), id(entry))] += 1
            if block.sdfg is sdfg:
                outside[(id(block), id(entry))] += 1
        return original_derive(self, block, entry)

    def probe(self: LoopLift, graph: ControlFlowRegion, sd: dace.SDFG, permissive=False) -> bool:
        probing[0] = True
        try:
            return original_probe(self, graph, sd, permissive)
        finally:
            probing[0] = False

    monkeypatch.setattr(FactsAnalysis, "established", derive)
    monkeypatch.setattr(LoopLift, "can_lift", probe)
    lifted = ParallelizeLoops(propagate=False).apply_pass(sdfg, {})
    assert lifted == 5 and len(candidate_loops(sdfg)) == 1, "the inner scatter must stay a loop, every other lift"
    assert max(derived.values()) <= lifted + 1, f"a scope's facts were derived {max(derived.values())} times"
    # The four inner lifts each change only the nested SDFG they land in, never the root's scopes
    assert outside and max(outside.values()) <= 2, f"a root scope's facts were derived {max(outside.values())} times"


@pytest.mark.parametrize("program", [rows_with_a_scatter_then_four_independent, many_sibling_sweeps])
def test_every_shared_scope_fact_of_a_sweep_is_the_derived_one(program, monkeypatch) -> None:
    """A lift keeps what the shared resolver derived outside the lifted SDFG; kept stale, it flips a verdict."""
    from dace.sdfg.state import SymbolResolver

    sdfg = program.to_sdfg(simplify=True)
    checked = [0]
    original = FactsAnalysis.facts_in_scope

    def checked_facts(self: SymbolResolver, block: Any, entry: Any) -> dace.symbolic.Facts:
        facts = original(self, block, entry)
        if self._facts:
            assert facts == original(SymbolResolver(), block, entry), f"stale facts at {block}"
            checked[0] += 1
        return facts

    monkeypatch.setattr(FactsAnalysis, "facts_in_scope", checked_facts)
    assert ParallelizeLoops(propagate=False).apply_pass(sdfg, {})
    assert checked[0] > 10, "no shared facts were read, so nothing was exercised"


def test_every_memoized_fact_of_a_sweep_is_the_derived_one(monkeypatch) -> None:
    """A stale memo hands a probe the facts of a graph a lift already changed, which can flip its verdict."""
    sdfg = colliding_scatter_then_four_independent.to_sdfg(simplify=True)
    hits: list[dace.SDFG] = []
    original = dace.SDFG.facts

    def checked(sd: dace.SDFG, assigned=None) -> dace.symbolic.Facts:
        facts = original(sd, assigned)
        assert facts == sd.derive_facts(), f"stale facts for {sd.label}"
        hits.append(sd)
        return facts

    monkeypatch.setattr(dace.SDFG, "facts", checked)
    assert ParallelizeLoops(propagate=False).apply_pass(sdfg, {}) == 4
    assert hits.count(sdfg) > 5, "the root SDFG's facts were not read across lifts, so nothing was exercised"


def iterator_read_after(kill: bool) -> tuple[dace.SDFG, LoopRegion]:
    """A loop whose iterator a later state reads, with or without an edge reassigning it in between."""
    sdfg = dace.SDFG("iterator_read_after")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [1], dace.float64)
    entry = sdfg.add_state("entry", is_start_block=True)
    loop = LoopRegion("loop", f"i < {N}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    body = loop.add_state("body", is_start_block=True)
    body.add_mapped_tasklet("w", {"k": "0:1"}, {}, "o = 1.0", {"o": dace.Memlet("a[i]")}, external_edges=True)
    sdfg.add_edge(entry, loop, dace.InterstateEdge())
    middle = sdfg.add_state("middle")
    sdfg.add_edge(loop, middle, dace.InterstateEdge())
    after = sdfg.add_state("after")
    sdfg.add_edge(middle, after, dace.InterstateEdge(assignments={"i": "0"} if kill else None))
    after.add_mapped_tasklet(
        "r", {"k": "0:1"}, {"x": dace.Memlet("a[i]")}, "o = x", {"o": dace.Memlet("b[0]")}, external_edges=True
    )
    return sdfg, loop


@pytest.mark.parametrize("kill", [False, True])
def test_the_use_index_decides_as_the_walk_does(kill: bool) -> None:
    """A probe with a context and one without decide alike; a wrong verdict lifts a loop whose iterator is read
    after it."""
    verdicts = []
    for with_context in (False, True):
        sdfg, loop = iterator_read_after(kill)
        xform = LoopToMap()
        if with_context:
            xform.lift_context = build_lift_context(sdfg, build_lift_invariants(sdfg))
        xform.setup_match(sdfg, -1, -1, {LoopToMap.loop: loop}, 0, override=True)
        verdicts.append(xform.can_be_applied(sdfg, 0, sdfg))
    assert verdicts[0] == verdicts[1] == kill, verdicts


def symbol_left_behind(place: str) -> tuple[dace.SDFG, LoopRegion]:
    """A loop assigning ``k``, whose last value ``place`` reads."""

    def read_k(region: ControlFlowRegion) -> dace.SDFGState:
        state = region.add_state("read_k")
        out = state.add_tasklet("r", {}, {"o": None}, "o = k")
        state.add_edge(out, "o", state.add_write("b"), None, dace.Memlet("b[0]"))
        return state

    sdfg = dace.SDFG(f"symbol_left_behind_{place}")
    sdfg.add_array("a", [8], dace.float64)
    sdfg.add_array("b", [1], dace.float64)
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_symbol("c", dace.int64)
    loop = LoopRegion("loop", "i < 1" if place == "after_one_trip" else "i < 8", "i", "i = 0", "i = i + 1", sdfg=sdfg)
    assign = loop.add_state("assign", is_start_block=True)
    body = loop.add_state("body")
    loop.add_edge(assign, body, dace.InterstateEdge(assignments={"k": "i"}))
    body.add_mapped_tasklet("w", {"m": "0:1"}, {}, "o = k", {"o": dace.Memlet("a[i]")}, external_edges=True)
    if place == "next_outer_iteration":
        outer = LoopRegion("outer", "t < 8", "t", "t = 0", "t = t + 1", sdfg=sdfg)
        sdfg.add_node(outer, is_start_block=True)
        first = read_k(outer)
        outer.add_node(loop)
        outer.add_edge(first, loop, dace.InterstateEdge())
        return sdfg, loop
    sdfg.add_node(loop, is_start_block=True)
    tail = read_k(sdfg)
    if place == "behind_a_branch":
        guard = ConditionalBlock("guard", sdfg=sdfg, parent=sdfg)
        arm = ControlFlowRegion("arm", sdfg=sdfg, parent=guard)
        guard.add_branch(CodeBlock("c > 0"), arm)
        arm.add_edge(
            arm.add_state("a", is_start_block=True), arm.add_state("b"), dace.InterstateEdge(assignments={"k": "1"})
        )
        sdfg.add_edge(loop, guard, dace.InterstateEdge())
        sdfg.add_edge(guard, tail, dace.InterstateEdge())
    else:
        sdfg.add_edge(loop, tail, dace.InterstateEdge())
    return sdfg, loop


@pytest.mark.parametrize("place", ["next_outer_iteration", "behind_a_branch", "after_one_trip"])
@pytest.mark.parametrize("with_context", [False, True])
def test_a_symbol_read_after_the_loop_on_any_path_refuses_the_lift(place: str, with_context: bool) -> None:
    sdfg, loop = symbol_left_behind(place)
    xform = LoopToMap()
    if with_context:
        xform.lift_context = build_lift_context(sdfg, build_lift_invariants(sdfg))
    xform.setup_match(sdfg, loop.parent_graph.cfg_id, -1, {LoopToMap.loop: loop}, 0, override=True)
    assert not xform.can_be_applied(loop.parent_graph, 0, sdfg)


def test_a_body_reassigning_the_iterator_refuses_the_lift() -> None:
    sdfg = dace.SDFG("reassigned_iterator")
    sdfg.add_array("a", [8], dace.float64)
    loop = LoopRegion("loop", "i < 8", "i", "i = 0", "i = i + 1", sdfg=sdfg)
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    body.add_mapped_tasklet("w", {"m": "0:1"}, {}, "o = 1.0", {"o": dace.Memlet("a[i]")}, external_edges=True)
    loop.add_edge(body, loop.add_state("next"), dace.InterstateEdge(assignments={"i": "i + 1"}))
    xform = LoopToMap()
    xform.setup_match(sdfg, sdfg.cfg_id, -1, {LoopToMap.loop: loop}, 0, override=True)
    assert not xform.can_be_applied(sdfg, 0, sdfg)


def test_two_copies_into_one_array_are_compared_at_their_destinations() -> None:
    sdfg = dace.SDFG("copies_collide")
    for name in "abc":
        sdfg.add_array(name, [8], dace.float64)
    loop = LoopRegion("loop", "i < 8", "i", "i = 0", "i = i + 1", sdfg=sdfg)
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    body.add_nedge(body.add_read("a"), body.add_write("b"), dace.Memlet(data="a", subset="i", other_subset="i"))
    body.add_nedge(body.add_read("c"), body.add_write("b"), dace.Memlet(data="c", subset="i", other_subset="7 - i"))
    xform = LoopToMap()
    xform.setup_match(sdfg, sdfg.cfg_id, -1, {LoopToMap.loop: loop}, 0, override=True)
    assert not xform.can_be_applied(sdfg, 0, sdfg)


# Reproducer: LoopToMap: an elif arm does not guard a later branch on its own condition (39319a4b47)
def test_an_elif_arm_does_not_cover_a_later_branch_on_its_condition() -> None:
    sdfg = dace.SDFG("elif_write_guard")
    for name, size in (("x", 8), ("o", 8), ("t", 1)):
        sdfg.add_array(name, [size], dace.float64, transient=name == "t")
    sdfg.add_symbol("c", dace.int64)
    loop = LoopRegion("loop", "i < 8", "i", "i = 0", "i = i + 1", sdfg=sdfg)
    sdfg.add_node(loop, is_start_block=True)
    write = ConditionalBlock("write", sdfg=sdfg, parent=loop)
    loop.add_node(write, is_start_block=True)
    write.add_branch(CodeBlock("i % 2 == 1"), ControlFlowRegion("odd", sdfg=sdfg, parent=write))
    write.branches[0][1].add_state("nothing", is_start_block=True)
    arm = ControlFlowRegion("arm", sdfg=sdfg, parent=write)
    write.add_branch(CodeBlock("c > 0"), arm)
    store = arm.add_state("store", is_start_block=True)
    store.add_nedge(store.add_read("x"), store.add_write("t"), dace.Memlet("x[i] -> [0]"))
    read = ConditionalBlock("read", sdfg=sdfg, parent=loop)
    arm = ControlFlowRegion("reader", sdfg=sdfg, parent=read)
    read.add_branch(CodeBlock("c > 0"), arm)
    load = arm.add_state("load", is_start_block=True)
    load.add_nedge(load.add_read("t"), load.add_write("o"), dace.Memlet("t[0] -> [i]"))
    loop.add_edge(write, read, dace.InterstateEdge())
    assert read_before_written(loop, {"t"}) == {"t"}


def test_a_condition_reading_a_loop_local_before_its_write_refuses_the_lift() -> None:
    sdfg = dace.SDFG("condition_reads_local")
    sdfg.add_array("o", [8], dace.float64)
    sdfg.add_array("x", [8], dace.float64)
    sdfg.add_array("t", [1], dace.float64, transient=True)
    loop = LoopRegion("loop", "i < 8", "i", "i = 0", "i = i + 1", sdfg=sdfg)
    sdfg.add_node(loop, is_start_block=True)
    write = ConditionalBlock("write", sdfg=sdfg, parent=loop)
    loop.add_node(write, is_start_block=True)
    arm = ControlFlowRegion("store", sdfg=sdfg, parent=write)
    write.add_branch(CodeBlock("i % 3 == 0"), arm)
    store = arm.add_state("store", is_start_block=True)
    store.add_nedge(store.add_read("x"), store.add_write("t"), dace.Memlet("x[i] -> [0]"))
    read = ConditionalBlock("read", sdfg=sdfg, parent=loop)
    arm = ControlFlowRegion("reader", sdfg=sdfg, parent=read)
    read.add_branch(CodeBlock("t[0] > 3"), arm)
    use = arm.add_state("use", is_start_block=True)
    tasklet = use.add_tasklet("one", {}, {"o": None}, "o = 1")
    use.add_edge(tasklet, "o", use.add_write("o"), None, dace.Memlet("o[i]"))
    loop.add_edge(write, read, dace.InterstateEdge())
    xform = LoopToMap()
    xform.setup_match(sdfg, sdfg.cfg_id, -1, {LoopToMap.loop: loop}, 0, override=True)
    assert not xform.can_be_applied(sdfg, 0, sdfg)


@dace.program
def carried_rows_beside_parallel_rows(
    a: dace.float64[N, N], b: dace.float64[N, N], c: dace.float64[N, N], d: dace.float64[N, N], e: dace.float64[N]
):
    for t in range(1, N):
        e[t] = e[t - 1] + 1.0
    for i in range(N):
        for j in range(N):
            b[i, j] = c[i, j] * 2.0
    for i in range(N):
        for j in range(N):
            d[i, j] = c[j, i] + b[i, j]
    for i in range(N):
        for j in range(1, N):
            a[i, j] = a[i, j - 1] + 1.0


def stale_nested_references(root: dace.SDFG) -> list[str]:
    stale = []
    pending = [root]
    while pending:
        for state in pending.pop().states():
            for node in state.nodes():
                if isinstance(node, nodes.NestedSDFG):
                    inner = node.sdfg
                    if (
                        inner.parent is not state
                        or inner.parent_sdfg is not state.sdfg
                        or inner.parent_nsdfg_node is not node
                    ):
                        stale.append(inner.label)
                    pending.append(inner)
    return stale


def test_every_lift_of_a_sweep_leaves_the_nested_references_exact() -> None:
    """A sweep re-derives the nested SDFGs' parent references once per SDFG instead of after every lift; a
    stale one sends the next lift in that body to the wrong parent mapping."""
    sdfg = carried_rows_beside_parallel_rows.to_sdfg(simplify=True)
    real_apply = LoopLift.lift_in
    stale: list[str] = []
    lifts = 0

    def checking_apply(self: LoopToMap, graph: ControlFlowRegion, inner_sdfg: dace.SDFG) -> Any:
        out = real_apply(self, graph, inner_sdfg)
        nonlocal lifts
        lifts += 1
        stale.extend(stale_nested_references(sdfg))
        return out

    LoopLift.lift_in = checking_apply
    try:
        ParallelizeLoops(propagate=False).apply_pass(sdfg, {})
    finally:
        LoopLift.lift_in = real_apply

    assert lifts >= 4, "too few lifts to reach a nested SDFG twice"
    assert not stale, f"nested SDFGs with stale parent references: {stale}"


def control_flow_read_sites(root: dace.SDFG) -> dict[Any, set]:
    sites: dict[Any, set] = {}
    for sd in root.all_sdfgs_recursive():
        for cfg in sd.all_control_flow_regions():
            for e in cfg.edges():
                sites[e.data] = (set(e.data.free_symbols), e.data.read_symbols())
            for block in cfg.nodes():
                sites[block] = {s for c in block.get_meta_codeblocks() for s in c.get_free_symbols()}
    return sites


def test_a_lift_never_changes_what_a_surviving_edge_or_header_reads() -> None:
    """The invariant the pass-lifetime ``control_flow_reads`` memo rests on; a stale entry hides a read of
    a loop-local transient and lets a lift privatize a carried value."""
    sdfg = carried_rows_beside_parallel_rows.to_sdfg(simplify=True)
    real_apply = LoopLift.lift_in
    changed: list[str] = []
    comparisons = 0

    def checking_apply(self: LoopToMap, graph: ControlFlowRegion, inner_sdfg: dace.SDFG) -> Any:
        before = control_flow_read_sites(sdfg)
        out = real_apply(self, graph, inner_sdfg)
        nonlocal comparisons
        after = control_flow_read_sites(sdfg)
        for site, names in before.items():
            if site in after:
                comparisons += 1
                if after[site] != names:
                    changed.append(f"{site}: {names} -> {after[site]}")
        return out

    LoopLift.lift_in = checking_apply
    try:
        ParallelizeLoops(propagate=False).apply_pass(sdfg, {})
    finally:
        LoopLift.lift_in = real_apply

    assert comparisons > 0, "no edge or header survived a lift, so nothing was exercised"
    assert not changed, f"a lift changed what a surviving edge or header reads: {changed}"


def test_the_memoized_control_flow_reads_are_the_walked_ones() -> None:
    """``observable_locals`` reads the memo instead of walking; a memo that differs decides a carry wrongly."""
    sdfg = prefix_max.to_sdfg(simplify=True)
    ctx = build_lift_context(sdfg, build_lift_invariants(sdfg))
    for loop in candidate_loops(sdfg):
        walked = control_flow_reads(loop)
        assert control_flow_reads(loop, ctx) == walked
        assert control_flow_reads(loop, ctx) == walked, "the second, memoized, answer differs"
        assert walked, "the loop reads nothing in its control flow, so nothing was exercised"


T = 6


@dace.program
def carried_time_steps(x: dace.float64[N], y: dace.float64[T, N], z: dace.float64[N], w: dace.float64[N]):
    for t in range(T):
        for i in range(N):
            x[i] = x[i] + y[t, i]
        for j in range(N):
            z[j] = z[j] + x[j]
        for k in range(N):
            w[k] = w[k] + z[k]


@dace.program
def carried_rows(a: dace.float64[N, N], b: dace.float64[N, N]):
    for i in range(1, N):
        for j in range(N):
            a[i, j] = a[i - 1, j] + 1.0
        for k in range(N):
            b[i, k] = a[i, k] * 2.0


@dace.program
def carried_local_cover(x: dace.float64[T, N], y: dace.float64[T, N]):
    cover = np.ndarray([N], dtype=np.float64)
    for t in range(T):
        for i in range(N):
            y[t, i] = cover[i] + x[t, i]
        for j in range(N):
            cover[j] = x[t, j] * 2.0


def sweep_with_witnesses(sdfg: dace.SDFG, use_witnesses: bool) -> list[tuple[str, bool]]:
    """Run the sweep, logging every probe verdict; ``use_witnesses=False`` forces the full analysis."""
    real_can = LoopLift.can_lift
    real_witness = LoopLift.witnessed_refusal
    log: list[tuple[str, bool]] = []

    def spy_can(self: LoopLift, graph: ControlFlowRegion, inner_sdfg: dace.SDFG, permissive: bool = False) -> bool:
        verdict = real_can(self, graph, inner_sdfg, permissive)
        log.append((self.loop.label, verdict))
        return verdict

    LoopLift.can_lift = spy_can
    if not use_witnesses:
        LoopLift.witnessed_refusal = lambda self, *args: None
    try:
        ParallelizeLoops().apply_pass(sdfg, {})
    finally:
        LoopLift.can_lift = real_can
        LoopLift.witnessed_refusal = real_witness
    return log


@pytest.mark.parametrize("program", [carried_time_steps, carried_rows, carried_local_cover])
def test_a_witnessed_refusal_decides_every_probe_as_the_full_analysis(program) -> None:
    """A witness is re-checked instead of re-running the analysis; a verdict it got wrong would lift a carried
    loop (a race) or keep a parallel one."""
    reference = program.to_sdfg(simplify=True)
    candidate = copy.deepcopy(reference)
    want = sweep_with_witnesses(reference, use_witnesses=False)
    got = sweep_with_witnesses(candidate, use_witnesses=True)
    assert got == want
    assert map_count(candidate) == map_count(reference) and loop_count(candidate) == loop_count(reference) == 1
    candidate.validate()


@pytest.mark.parametrize("first, second", [("i, i:M", "i:M, i"), ("i, 0:M", "i + 1, 0:M"), ("i, 0:M", "0:M, i")])
def test_a_disjoint_box_verdict_is_asked_of_z3_once(first: str, second: str, monkeypatch) -> None:
    """A read witness re-asks each of its read-write pairs per re-probe (70 s of CloudSC's parallelize stage);
    the memoized verdict must be the oracle's own."""
    from dace import subsets
    from dace.transformation.interstate import loop_to_map

    i = dace.symbolic.pystr_to_symbolic("i")
    boxes = (subsets.Range.from_string(first), subsets.Range.from_string(second))
    want = loop_to_map.smt_proves_disjoint_boxes(*boxes, i, 0, "M - 1", 1, set())
    asked = []
    real = smt_dependence.prove_disjoint_access_boxes

    def spy(*args: Any, **kwargs: Any) -> bool | None:
        asked.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(smt_dependence, "prove_disjoint_access_boxes", spy)
    verdicts: dict[tuple[str, ...], bool] = {}
    got = [loop_to_map.smt_proves_disjoint_boxes(*boxes, i, 0, "M - 1", 1, set(), verdicts) for attempt in range(3)]
    assert got == [want] * 3 and len(asked) == 1, (got, want, len(asked))


def test_a_declared_body_symbol_has_the_type_the_parent_walk_gives(monkeypatch) -> None:
    """``declare_lifted_symbols`` spares ``add_nested_sdfg`` its walk over the parent's interstate edges; a type
    it settled differently would change the lifted body. The enclosing loop's iterator is the case the walk
    was run for in 145 of 400 CloudSC lifts."""
    from dace.sdfg.type_inference import infer_expr_type

    sdfg = carried_time_steps.to_sdfg(simplify=True)
    outer = next(r for r in candidate_loops(sdfg) if loop_order_key(r) == (0, 0)).loop_variable
    real_add = dace.SDFGState.add_nested_sdfg
    mismatches: list[str] = []
    checked: list[str] = []

    def checking_add(self: dace.SDFGState, inner: dace.SDFG, *args: Any, **kwargs: Any) -> Any:
        walk = self.defined_symbols()
        for name in sorted(inner.free_symbols & inner.symbols.keys()):
            want = infer_expr_type(dace.symbolic.pystr_to_symbolic(name), walk) or dace.dtypes.typeclass(int)
            checked.append(name)
            if inner.symbols[name] != want:
                mismatches.append(f"{name}: {inner.symbols[name]} vs {want}")
        return real_add(self, inner, *args, **kwargs)

    monkeypatch.setattr(dace.SDFGState, "add_nested_sdfg", checking_add)
    ParallelizeLoops().apply_pass(sdfg, {})
    assert outer in checked, f"the enclosing iterator {outer} was never declared, so nothing was exercised"
    assert not mismatches, mismatches


# Reproducer (never remove): the body declared n as the int32 of sizes[0], and validation rejected the map (ICON solve_nh)
def test_a_lifted_body_keeps_the_declared_type_of_an_assigned_symbol() -> None:
    sdfg = dace.SDFG("declared_assigned_type")
    sdfg.add_array("sizes", [1], dace.int32)
    sdfg.add_array("a", [20], dace.float64)
    sdfg.add_symbol("n", dace.int64)
    first = sdfg.add_state("first", is_start_block=True)
    loop = LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(first, loop, dace.InterstateEdge(assignments={"n": "sizes[0]"}))
    before = loop.add_state("before", is_start_block=True)
    body = loop.add_state("body")
    loop.add_edge(before, body, dace.InterstateEdge(assignments={"k": "i + n"}))
    tasklet = body.add_tasklet("w", {}, {"o": None}, "o = n")
    body.add_edge(tasklet, "o", body.add_write("a"), None, dace.Memlet("a[i]"))

    assert sdfg.apply_transformations_repeated(LoopToMap, validate=True) == 1

    (lifted,) = [nested for nested in sdfg.all_sdfgs_recursive() if nested is not sdfg]
    assert lifted.symbols["n"] == dace.int64


def test_a_lifted_body_declares_a_symbol_with_the_type_the_parent_declares() -> None:
    """An array extent's symbol carries its own type (``int32`` by default); the parent's declared ``int64`` wins."""
    n = dace.symbol("N")
    sdfg = dace.SDFG("declared_extent_type")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [n], dace.float64)
    loop = LoopRegion("l", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("s", is_start_block=True)
    tasklet = state.add_tasklet("t", {}, {"o"}, "o = N")
    state.add_edge(tasklet, "o", state.add_write("A"), None, dace.Memlet("A[i]"))
    assert n.declaration.dtype != dace.int64

    ParallelizeLoops().apply_pass(sdfg, {})

    body = next(node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.NestedSDFG))
    assert body.sdfg.symbols["N"] == dace.int64


NBLK = dace.symbol("NBLK", dace.int64, positive=True)


@dace.program
def unrolled_by_four(a: dace.float64[4 * NBLK], b: dace.float64[4 * NBLK]):
    for i in range(0, 4 * NBLK, 4):
        a[i] = a[i] + b[i]
        a[i + 1] = a[i + 1] + b[i + 1]
        a[i + 2] = a[i + 2] + b[i + 2]
        a[i + 3] = a[i + 3] + b[i + 3]


def test_a_strided_lift_ends_at_its_last_iterate():
    """``range(0, 4 * NBLK, 4)`` last runs ``i = 4 * NBLK - 4``: a map ending at the bound ``4 * NBLK - 1`` would
    propagate ``b[i + 3]`` past the array (tsvc s351)."""
    sdfg = unrolled_by_four.to_sdfg(simplify=True)
    ParallelizeLoops().apply_pass(sdfg, {})
    ranges = [
        n.map.range[0] for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry) and n.map.params == ["i"]
    ]
    assert ranges and all(dace.symbolic.evaluate(end, {"NBLK": 5}) == 16 for _, end, _ in ranges), ranges
    sdfg.validate()
    a, b = np.random.rand(20), np.random.rand(20)
    expected = a + b
    sdfg(a=a, b=b, NBLK=5)
    assert np.allclose(a, expected)


GATHER_LEN = dace.symbol("GATHER_LEN")


@dace.program
def gather_then_scale(A: dace.float64[GATHER_LEN], idx: dace.int64[GATHER_LEN], C: dace.float64[GATHER_LEN]):
    gathered = np.empty_like(A)
    for k in dace.map[0:GATHER_LEN]:
        gathered[k] = A[idx[k]]
    for k in dace.map[0:GATHER_LEN]:
        C[k] = gathered[k] * 2.0


def iota_loop(name: str, init: str, condition: str, update: str) -> tuple[dace.SDFG, dace.SDFGState]:
    """A loop over ``i`` storing 1 at ``a[i]``, and an empty state before it."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", (16,), dace.int64)
    sdfg.add_array("b", (16,), dace.int64)
    sdfg.add_symbol("N", dace.int64)
    first = sdfg.add_state("first", is_start_block=True)
    loop = LoopRegion("loop", condition, "i", init, update)
    sdfg.add_node(loop)
    sdfg.add_edge(first, loop, dace.InterstateEdge())
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("store", {}, {"o"}, "o = 1")
    body.add_edge(tasklet, "o", body.add_write("a"), None, dace.Memlet("a[i]"))
    return sdfg, first


def stored(sdfg: dace.SDFG, name: str = "a", N: int = 5) -> list[int]:
    arrays = {"a": np.zeros(16, dtype=np.int64), "b": np.zeros(16, dtype=np.int64)}
    sdfg(**arrays, N=N)
    return np.nonzero(arrays[name])[0].tolist()


def test_a_downward_strided_lift_visits_the_loops_iterates():
    sdfg, _ = iota_loop("downward_strided_lift", "i = 10", "i > -1", "i = i - 3")
    assert ParallelizeLoops().apply_pass(sdfg, {}) == 1
    assert stored(sdfg) == [1, 4, 7, 10]


def test_a_strided_lift_leaves_a_map_over_the_same_name_alone():
    sdfg, first = iota_loop("strided_lift_same_name_map", "i = 0", "i < N + 1", "i = i + 4")
    first.add_mapped_tasklet("other", {"i": "1:N+1:4"}, {}, "o = 1", {"o": dace.Memlet("b[i]")}, external_edges=True)
    assert ParallelizeLoops().apply_pass(sdfg, {}) == 1
    assert stored(sdfg, "b") == [1, 5]


def test_a_header_reading_another_iterations_store_stays_a_loop():
    sdfg, _ = iota_loop("header_reads_a_later_store", "i = 0", "i < 8", "i = i + 1")
    loop = next(r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion))
    guard = ConditionalBlock("guard")
    loop.add_node(guard)
    loop.add_edge(loop.start_block, guard, dace.InterstateEdge())
    branch = ControlFlowRegion("branch", sdfg=sdfg)
    guard.add_branch(CodeBlock("a[i + 1] > 0"), branch)
    branch.add_state("taken", is_start_block=True)
    assert ParallelizeLoops().apply_pass(sdfg, {}) is None


def test_a_gather_lifted_through_a_loop_fuses_into_its_consumer():
    """Canonicalize turns the gather map into a loop and back; the lifted body's nested SDFG must keep its
    per-iteration ``gathered[k]`` connector, or fusion sees all of it written and keeps two kernels."""
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = gather_then_scale.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate_all=False)
    top_maps = [
        n for s in sdfg.states() for n in s.nodes() if isinstance(n, nodes.MapEntry) and s.entry_node(n) is None
    ]
    assert len(top_maps) == 1, len(top_maps)
    A, idx, C = np.random.rand(20), np.random.randint(0, 20, 20).astype(np.int64), np.zeros(20)
    sdfg(A=A, idx=idx, C=C, GATHER_LEN=20)
    assert np.allclose(C, 2 * A[idx])
    test_a_lifted_gather_reduction_keeps_its_accumulator()


REFLECT_M = dace.symbol("REFLECT_M", dtype=dace.int64, positive=True)
REFLECT_N = dace.symbol("REFLECT_N", dtype=dace.int64, positive=True)


@dace.program
def apply_reflectors(
    Q: dace.float64[REFLECT_M, REFLECT_N], V: dace.float64[REFLECT_M, REFLECT_N], beta: dace.float64[REFLECT_N]
):
    for k in range(REFLECT_N - 1, -1, -1):
        w = beta[k] * (V[k:REFLECT_M, k] @ Q[k:REFLECT_M, :])
        Q[k:REFLECT_M, :] = Q[k:REFLECT_M, :] - V[k:REFLECT_M, k][:, None] * w[None, :]


def test_a_loop_writing_a_slab_that_starts_at_the_iterate_stays_a_loop():
    """householder_qr: iteration ``k`` rewrites ``Q[k:M, :]``, which overlaps every later iteration's rows.
    The lower bound is ``a*k+b``, but the slab is wider than the stride, so the loop is carried."""
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = apply_reflectors.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, target="cpu")
    loops = [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    assert any("REFLECT_N" in r.loop_condition.as_string for r in loops), [r.label for r in loops]

    rng = np.random.default_rng(0)
    m, n = 40, 30
    q, v = rng.random((m, n)), rng.random((m, n))
    beta = np.array([2.0 / (v[k:, k] @ v[k:, k]) for k in range(n)])
    ref = q.copy()
    for k in range(n - 1, -1, -1):
        ref[k:, :] -= v[k:, k][:, None] * (beta[k] * (v[k:, k] @ ref[k:, :]))[None, :]
    sdfg(Q=q, V=v, beta=beta, REFLECT_M=m, REFLECT_N=n)
    assert np.allclose(q, ref)


@dace.program
def shared_slot_per_row(arr: dace.float64[4], scale: dace.float64[N], out: dace.float64[N]):
    for i in range(N):
        arr[1] = 0.5 * scale[i]
        out[i] = 2.0 * arr[1]


def test_a_container_assumed_private_is_left_out_of_the_dependence_test():
    """The loop refuses on the shared slot ``arr[1]``; with ``arr`` assumed private it is accepted, also after the
    refusal is cached as the loop's witness. The probe changes nothing and restores the instance's assumption."""
    sdfg = shared_slot_per_row.to_sdfg(simplify=True)
    before = sdfg.hash_sdfg()
    (loop,) = candidate_loops(sdfg)
    xform = LoopToMap()
    xform.lift_context = build_lift_context(sdfg)

    assert not loop_parallelizes(loop, xform)
    assert xform.last_refusal.container == "arr"
    assert loop_facts_of(xform.lift_context.loop_facts, loop).refusal_witness == ("write", "arr")
    assert loop_parallelizes(loop, xform, frozenset({"arr"}))
    assert xform.assume_private == frozenset()
    assert not loop_parallelizes(loop, xform)
    assert sdfg.hash_sdfg() == before


def test_a_break_under_a_guarded_branch_does_not_stop_the_read_order_walk():
    sdfg = dace.SDFG("break_under_a_guard")
    sdfg.add_symbol("c", dace.int64)
    sdfg.add_transient("t", [1], dace.float64)
    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    filling = ConditionalBlock("filling")
    loop.add_node(filling, is_start_block=True)
    fill = ControlFlowRegion("fill", sdfg=sdfg)
    filling.add_branch(CodeBlock("c > 0"), fill)
    state = fill.add_state("write", is_start_block=True)
    state.add_edge(state.add_tasklet("put", {}, {"o"}, "o = 1"), "o", state.add_write("t"), None, dace.Memlet("t[0]"))
    leaving = ConditionalBlock("leaving")
    loop.add_node(leaving)
    loop.add_edge(filling, leaving, dace.InterstateEdge())
    leave = ControlFlowRegion("leave", sdfg=sdfg)
    leaving.add_branch(CodeBlock("c < 0"), leave)
    state = leave.add_state("read", is_start_block=True)
    sink = state.add_tasklet("take", {"v"}, {}, "pass", side_effects=True)
    state.add_edge(state.add_read("t"), None, sink, "v", dace.Memlet("t[0]"))
    stop = BreakBlock("stop")
    leave.add_node(stop)
    leave.add_edge(state, stop, dace.InterstateEdge())
    assert read_before_written(loop, {"t"}) == {"t"}


def test_a_local_array_read_at_an_element_this_iteration_did_not_write_stays_a_loop():
    """``t[0]`` is written first, yet ``t[1]`` comes from the iteration before: privatizing ``t`` loses that carry."""
    sdfg = dace.SDFG("carry_in_another_element")
    sdfg.add_array("X", [8], dace.float64)
    sdfg.add_array("O", [8], dace.float64)
    sdfg.add_transient("t", [2], dace.float64)
    loop = LoopRegion("carry", "i < 8", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    store = loop.add_state("store", is_start_block=True)
    store.add_nedge(store.add_read("X"), store.add_write("t"), dace.Memlet("X[i] -> [0]", data="t"))
    use = loop.add_state_after(store, "use")
    use.add_nedge(use.add_read("t"), use.add_write("O"), dace.Memlet("t[1] -> [i]"))
    shift = loop.add_state_after(use, "shift")
    tasklet = shift.add_tasklet("shift", {"v": None}, {"o": None}, "o = v")
    shift.add_edge(shift.add_read("t"), None, tasklet, "v", dace.Memlet("t[0]"))
    shift.add_edge(tasklet, "o", shift.add_write("t"), None, dace.Memlet("t[1]"))
    sdfg.validate()

    ParallelizeLoops().apply_pass(sdfg, {})

    assert loop in sdfg.nodes()


def test_a_local_scratch_rewritten_at_the_element_it_reads_lifts():
    sdfg = dace.SDFG("scratch_in_one_element")
    sdfg.add_array("X", [8], dace.float64)
    sdfg.add_array("O", [8], dace.float64)
    sdfg.add_transient("t", [2], dace.float64)
    loop = LoopRegion("scratch", "i < 8", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    store = loop.add_state("store", is_start_block=True)
    store.add_nedge(store.add_read("X"), store.add_write("t"), dace.Memlet("X[i] -> [1]", data="t"))
    use = loop.add_state_after(store, "use")
    use.add_nedge(use.add_read("t"), use.add_write("O"), dace.Memlet("t[1] -> [i]"))
    sdfg.validate()

    ParallelizeLoops().apply_pass(sdfg, {})

    assert loop not in sdfg.nodes()


def test_two_nested_writes_meeting_across_iterations_stay_a_loop():
    """Each of ``b[i]`` and ``b[i + 1]`` is one-to-one; iteration ``i + 1`` writes what iteration ``i`` wrote second."""
    inner = dace.SDFG("two_nested_writes_inner")
    inner.add_array("bo", [9], dace.float64)
    inner.add_symbol("i", dace.int32)
    first = inner.add_state("first", is_start_block=True)
    for state, slot in ((first, "i"), (inner.add_state_after(first, "second"), "i + 1")):
        tasklet = state.add_tasklet("store", {}, {"o": None}, "o = 1")
        state.add_edge(tasklet, "o", state.add_write("bo"), None, dace.Memlet(f"bo[{slot}]"))
    sdfg = dace.SDFG("two_nested_writes")
    sdfg.add_array("B", [9], dace.float64)
    loop = LoopRegion("writes", "i < 8", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    nest = state.add_nested_sdfg(inner, {}, {"bo": None}, symbol_mapping={"i": "i"})
    state.add_edge(nest, "bo", state.add_write("B"), None, dace.Memlet("B[0:9]"))
    sdfg.validate()

    ParallelizeLoops().apply_pass(sdfg, {})

    assert loop in sdfg.nodes()


def test_a_nested_read_on_its_own_connector_of_the_written_array_stays_a_loop():
    """``out[i] = in[i + 1] + 1`` with both connectors on ``B``: the write alone is one-to-one."""
    inner = dace.SDFG("own_connector_read_inner")
    inner.add_array("bi", [9], dace.float64)
    inner.add_array("bo", [9], dace.float64)
    inner.add_symbol("i", dace.int32)
    body = inner.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("store", {"q": None}, {"o": None}, "o = q + 1")
    body.add_edge(body.add_read("bi"), None, tasklet, "q", dace.Memlet("bi[i + 1]"))
    body.add_edge(tasklet, "o", body.add_write("bo"), None, dace.Memlet("bo[i]"))
    sdfg = dace.SDFG("own_connector_read")
    sdfg.add_array("B", [9], dace.float64)
    loop = LoopRegion("reads", "i < 8", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    nest = state.add_nested_sdfg(inner, {"bi": None}, {"bo": None}, symbol_mapping={"i": "i"})
    state.add_edge(state.add_read("B"), None, nest, "bi", dace.Memlet("B[0:9]"))
    state.add_edge(nest, "bo", state.add_write("B"), None, dace.Memlet("B[0:9]"))
    sdfg.validate()

    ParallelizeLoops().apply_pass(sdfg, {})

    assert loop in sdfg.nodes()


WN = dace.symbol("WN", dtype=dace.int64, positive=True)
WM = dace.symbol("WM", dtype=dace.int64, positive=True)


@dace.program
def rows_wider_than_the_stride(A: dace.float64[2 * WN + WM], B: dace.float64[WN, WM]):
    for i in range(WN):
        for j in range(WM):
            A[2 * i + j] = B[i, j]


@dace.program
def rows_of_a_flattened_array(A: dace.float64[20 * WN], B: dace.float64[WN, 20]):
    for i in range(WN):
        for j in range(20):
            A[20 * i + j] = B[i, j]


def outer_loop_lifts(program) -> bool:
    sdfg = program.to_sdfg(simplify=True)
    return loop_parallelizes(next(b for b in sdfg.nodes() if isinstance(b, LoopRegion)))


def test_a_write_offset_by_an_inner_iterator_lifts_only_if_its_sweep_fits_the_stride():
    """``A[2 * i + j]`` over ``j < WM`` meets the next iteration's row; ``A[20 * i + j]`` over ``j < 20`` does not."""
    assert not outer_loop_lifts(rows_wider_than_the_stride)
    assert outer_loop_lifts(rows_of_a_flattened_array)


@dace.program
def two_writes_a_diagonal_apart(A: dace.float64[WN + 1, WM + 1], B: dace.float64[WN, WM], C: dace.float64[WN, WM]):
    for i in range(WN):
        for j in range(WM):
            A[i, j] = B[i, j]
            A[i + 1, j + 1] = C[i, j]


def test_two_writes_kept_apart_only_by_an_inner_iterator_stay_a_loop():
    """``j`` and ``j + 1`` differ within one inner iteration, not across the outer loop's."""
    assert not outer_loop_lifts(two_writes_a_diagonal_apart)


@dace.program
def column_read_through_a_moving_row(A: dace.float64[WN + WM, WN], B: dace.float64[WN, WM]):
    for i in range(WN):
        for j in range(WM):
            A[i + j, i] = A[i + j, 5] + B[i, j]


def test_a_read_sharing_an_index_that_moves_inside_the_iteration_stays_a_loop():
    """Row ``i + j`` is the same expression in the read and the write, yet iteration 5 stores what the others read."""
    assert not outer_loop_lifts(column_read_through_a_moving_row)


@dace.program
def bitonic_merge_stages(key: dace.int64[WN, 16]):
    for r in dace.map[0:WN]:
        stride = 8
        while stride > 0:
            for idx in range(8):
                pos = 2 * idx - (idx % stride)
                left = key[r, pos]
                right = key[r, pos + stride]
                if left > right:
                    key[r, pos] = right
                    key[r, pos + stride] = left
            stride = stride // 2


def test_a_bitonic_stage_lifts_under_its_while_condition():
    """Within one ``stride`` the comparators ``(2i - i % stride, 2i - i % stride + stride)`` are disjoint; z3 proves it
    from ``0 < stride``, which only the enclosing ``while`` states."""
    sdfg = bitonic_merge_stages.to_sdfg(simplify=True)
    ParallelizeLoops().apply_pass(sdfg, {})
    sdfg.validate()
    assert not any(isinstance(r, LoopRegion) and r.loop_variable for r in sdfg.all_control_flow_regions(recursive=True))

    key = np.random.randint(0, 100, size=(5, 16)).astype(np.int64)
    key[:, :8].sort(axis=1)
    key[:, 8:] = -np.sort(-key[:, 8:], axis=1)
    expected = np.sort(key, axis=1)
    sdfg(key=key, WN=5)
    assert np.array_equal(key, expected)


def row_reduction_then_copy() -> dace.SDFG:
    n, m = dace.symbol("N"), dace.symbol("M")
    sdfg = dace.SDFG("nested_row_reduction")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("A", [n, m], dace.float64)
    sdfg.add_array("out", [n], dace.float64)
    sdfg.add_array("acc", [n, 1], dace.float64, transient=True)
    rows = LoopRegion("rows", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(rows, is_start_block=True)
    init = rows.add_state("init", is_start_block=True)
    zero = init.add_tasklet("zero", {}, {"__out"}, "__out = 0.0")
    init.add_edge(zero, "__out", init.add_write("acc"), None, dace.Memlet("acc[i, 0]"))
    cols = LoopRegion("cols", "k < M", "k", "k = 0", "k = k + 1")
    rows.add_node(cols)
    rows.add_edge(init, cols, dace.InterstateEdge())
    body = cols.add_state("body", is_start_block=True)
    add = body.add_tasklet("add", {"__old": None, "__val": None}, {"__out": None}, "__out = __old + __val")
    body.add_edge(body.add_read("acc"), None, add, "__old", dace.Memlet("acc[i, 0]"))
    body.add_edge(body.add_read("A"), None, add, "__val", dace.Memlet("A[i, k]"))
    body.add_edge(add, "__out", body.add_write("acc"), None, dace.Memlet("acc[i, 0]"))
    copy = LoopRegion("copy", "j < N", "j", "j = 0", "j = j + 1")
    sdfg.add_node(copy)
    sdfg.add_edge(rows, copy, dace.InterstateEdge())
    state = copy.add_state("copy", is_start_block=True)
    cp = state.add_tasklet("cp", {"__in": None}, {"__out": None}, "__out = __in")
    state.add_edge(state.add_read("acc"), None, cp, "__in", dace.Memlet("acc[j, 0]"))
    state.add_edge(cp, "__out", state.add_write("out"), None, dace.Memlet("out[j]"))
    sdfg.reset_cfg_list()
    return sdfg


def test_updates_reduced_inside_a_lifted_row_keep_every_row():
    """The WCR boundary rewrite must re-prove the connector it buffers is the single accumulator element."""
    sdfg = row_reduction_then_copy()
    assert ParallelizeLoops().apply_pass(sdfg, {}) == 3
    NormalizeWCR().apply_pass(sdfg, {})
    a = np.arange(12.0, dtype=np.float64).reshape(4, 3).copy()
    out = np.zeros(4)
    sdfg(A=a, out=out, N=4, M=3)
    assert np.allclose(out, a.sum(axis=1))


def nest_in_loop() -> tuple[dace.SDFG, LoopRegion, dace.SDFG, dace.SDFGState, nodes.NestedSDFG]:
    """``for i: A[i] = B[i]``, the copy done in a nested SDFG."""
    n = dace.symbol("n")
    inner = dace.SDFG("copy_nest")
    inner.add_array("a", [n], dace.float64)
    inner.add_array("b", [n], dace.float64)
    inner.add_symbol("i", dace.int64)
    state = inner.add_state("copy")
    tasklet = state.add_tasklet("copy", {"x"}, {"y"}, "y = x")
    state.add_edge(state.add_read("b"), None, tasklet, "x", dace.Memlet("b[i]"))
    state.add_edge(tasklet, "y", state.add_write("a"), None, dace.Memlet("a[i]"))
    outer = dace.SDFG("loop_around_nest")
    outer.add_symbol("n", dace.int64)
    outer.add_array("A", [n], dace.float64)
    outer.add_array("B", [n], dace.float64)
    outer.add_array("S", [1], dace.float64)
    loop = LoopRegion("around", "i < n", "i", "i = 0", "i = i + 1")
    outer.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    nest = body.add_nested_sdfg(inner, {"b"}, {"a"}, {"i": "i", "n": "n"})
    body.add_edge(body.add_read("B"), None, nest, "b", dace.Memlet("B[0:n]"))
    body.add_edge(nest, "a", body.add_write("A"), None, dace.Memlet("A[0:n]"))
    return outer, loop, inner, body, nest


def test_forgetting_a_nest_drops_the_body_facts_of_the_loop_around_it():
    # Reproducer: ``forget`` dropped the verdicts of the loops around a changed nest but kept their body facts, so the
    # re-probe rebuilt the loop's read/write sets from the old body and accepted a loop now storing to one scalar.
    outer, loop, inner, body, nest = nest_in_loop()
    session = ProbeSession()
    assert session.verdict(loop).accepted
    inner.add_array("s", [1], dace.float64)
    state = inner.start_state
    tasklet = state.add_tasklet("keep", {"x"}, {"y"}, "y = x")
    state.add_edge(state.add_read("b"), None, tasklet, "x", dace.Memlet("b[i]"))
    state.add_edge(tasklet, "y", state.add_write("s"), None, dace.Memlet("s[0]"))
    nest.add_out_connector("s")
    body.add_edge(nest, "s", body.add_write("S"), None, dace.Memlet("S[0]"))
    session.forget(inner)
    assert not ProbeSession().verdict(loop).accepted
    assert not session.verdict(loop).accepted


def test_the_record_of_a_sweep_that_lifted_reaches_the_next_refusal_unit():
    # Reproducer: the pipeline cleared every result after a sweep that lifted, so the record only reached the
    # contract passes when nothing lifted.
    seen: list[list[str]] = []

    class Spy(ScatterToGuardedMaps):
        def apply_pass(self, sdfg, pipeline_results):
            seen.append(list(pipeline_results))

    sdfg = three_independent_sweeps.to_sdfg(simplify=True)
    stages = [("lift", ParallelizeLoops(propagate=False)), ("spy", Spy())]
    with mock.patch.object(CanonicalizationPipeline, "build_stages", autospec=True, return_value=stages):
        CanonicalizationPipeline(target="cpu").apply_pass(sdfg, {})
    assert map_count(sdfg) > 0
    assert seen == [[REFUSALS]]


def test_a_guard_on_a_scalar_the_loop_rewrites_proves_no_unique_write():
    """``if key[j] == i`` holds for several ``i`` once an inner loop moves ``j``: they all write ``B[0]``."""
    sdfg = dace.SDFG("rewritten_guard")
    sdfg.add_array("key", [4], dace.int64)
    sdfg.add_array("B", [1], dace.int64)
    sdfg.add_scalar("k", dace.int64, transient=True)
    outer = LoopRegion("outer", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(outer, is_start_block=True)
    inner = LoopRegion("inner", "j < 4", "j", "j = 0", "j = j + 1")
    outer.add_node(inner, is_start_block=True)
    load = inner.add_state("load", is_start_block=True)
    load.add_edge(load.add_read("key"), None, load.add_write("k"), None, dace.Memlet("key[j] -> [0]"))
    branch = ConditionalBlock("branch")
    inner.add_node(branch)
    inner.add_edge(load, branch, dace.InterstateEdge())
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    branch.add_branch(CodeBlock("k == i"), arm)
    store = arm.add_state("store", is_start_block=True)
    write = store.add_tasklet("write", {}, {"o"}, "o = i")
    store.add_edge(write, "o", store.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg.validate()
    assert not parallelize_loops.loop_parallelizes(outer)


BANDS, CELLS, SLOTS = (dace.symbol(name) for name in ("BANDS", "CELLS", "SLOTS"))


@dace.program
def guarded_band_scatter(
    density: dace.float64[BANDS, SLOTS],
    slot: dace.int64[CELLS],
    values: dace.float64[BANDS, CELLS],
    flag: dace.int64,
):
    for band in range(BANDS):
        if flag != 0:
            for cell in range(CELLS):
                density[band, slot[cell]] = density[band, slot[cell]] + values[band, cell]


@dace.program
def guarded_band_sum(
    density: dace.float64[SLOTS], slot: dace.int64[CELLS], values: dace.float64[BANDS, CELLS], flag: dace.int64
):
    for band in range(BANDS):
        if flag != 0:
            for cell in range(CELLS):
                density[slot[cell]] = density[slot[cell]] + values[band, cell]


# Reproducer: the loop was versioned on ``flag == 0``, where it has nothing to do, and the arm for ``flag != 0`` kept
# the bands or the cells in order (QE vexx's band loop around ``addusxx_g``)
@pytest.mark.parametrize("program", [guarded_band_scatter, guarded_band_sum])
@pytest.mark.parametrize("flag", [0, 1])
def test_updates_under_an_invariant_guard_reduce_with_the_guard_in_place(program, flag):
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")

    assert not [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    (entry,) = [n for n, unused in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert {str(s) for s in entry.map.range.num_elements().free_symbols} == {"BANDS", "CELLS"}

    rng = np.random.default_rng(0)
    slot, values = rng.integers(0, 7, 50), rng.random((4, 50))
    density = np.zeros((4, 7) if program is guarded_band_scatter else 7)
    expected = density.copy()
    for band in range(4 if flag else 0):
        np.add.at(expected[band] if expected.ndim == 2 else expected, slot, values[band])
    sdfg(density=density, slot=slot, values=values, flag=flag, BANDS=4, CELLS=50, SLOTS=7)
    np.testing.assert_allclose(density, expected)


@pytest.mark.parametrize(("other", "works"), [("a and b", False), ("b", True), (None, True)])
def test_a_loop_works_without_a_branch_when_a_store_needs_no_part_of_its_test(other, works):
    """The loop stores under ``a`` and once more under ``other``; without ``a``, only a store that does not test it
    is left."""
    sdfg = dace.SDFG("without_a_branch")
    sdfg.add_array("x", [10], dace.float64)
    for name in ("a", "b"):
        sdfg.add_symbol(name, dace.bool_)
    loop = LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)

    def store(region: ControlFlowRegion, start: bool) -> dace.SDFGState:
        state = region.add_state(is_start_block=start)
        state.add_edge(
            state.add_tasklet("one", {}, {"o"}, "o = 1.0"), "o", state.add_write("x"), None, dace.Memlet("x[i]")
        )
        return state

    def guarded(test: str) -> ConditionalBlock:
        block = ConditionalBlock(f"if_{len(loop.nodes())}")
        arm = ControlFlowRegion("arm")
        block.add_branch(CodeBlock(test), arm)
        store(arm, True)
        loop.add_node(block, ensure_unique_name=True)
        return block

    branch = guarded("a")
    second = store(loop, False) if other is None else guarded(other)
    loop.add_edge(branch, second, dace.InterstateEdge())

    assert versioning.works_without(loop, branch) is works


if __name__ == "__main__":
    test_a_guard_on_a_scalar_the_loop_rewrites_proves_no_unique_write()
    test_the_record_of_a_sweep_that_lifted_reaches_the_next_refusal_unit()
    test_a_lifted_state_inside_another_lifted_state_is_propagated_once_through_it()
    test_a_lifted_state_whose_holder_is_not_pending_is_propagated_itself()
    test_lift_never_changes_a_surviving_blocks_free_symbols()
    test_reused_analysis_costs_no_maps_against_the_matcher()
    test_lifts_outermost_first()
    test_invariants_survive_the_per_lift_context_rebuild()
    test_a_running_max_with_a_conditional_update_stays_a_loop()
    test_numerics_survive_the_pass()
    test_a_lift_never_moves_the_sdfgs_own_free_symbols()
    test_a_loop_that_declares_a_body_symbol_still_gets_it_deregistered()
    test_a_lift_only_ever_removes_from_an_enclosing_regions_read_write_sets()
    test_a_lifted_gather_reduction_keeps_its_accumulator()
    test_a_mapping_the_callee_stopped_needing_is_pruned()
    test_lifting_one_loop_leaves_the_sdfg_the_sweep_leaves()
    test_a_loop_the_probe_refuses_is_left_untouched()
    test_a_proven_lift_is_taken_where_the_probe_refuses()
    test_a_lift_leaves_every_other_sdfgs_context_exact()
    test_a_refused_loop_is_probed_once()
    with pytest.MonkeyPatch.context() as mp:
        test_a_sweep_never_rebuilds_the_cfg_list(mp)
    with pytest.MonkeyPatch.context() as mp:
        test_a_sweep_patches_its_context_instead_of_rebuilding_it_per_lift(mp)
    with pytest.MonkeyPatch.context() as mp:
        test_a_patched_context_is_the_context_a_rebuild_builds(mp)
    with pytest.MonkeyPatch.context() as mp:
        test_a_sweep_derives_an_sdfgs_facts_once_per_lift_in_it(mp)
    with pytest.MonkeyPatch.context() as mp:
        test_the_probes_of_a_sweep_derive_each_scopes_facts_once_per_lift(mp)
    with pytest.MonkeyPatch.context() as mp:
        test_every_shared_scope_fact_of_a_sweep_is_the_derived_one(rows_with_a_scatter_then_four_independent, mp)
    with pytest.MonkeyPatch.context() as mp:
        test_every_shared_scope_fact_of_a_sweep_is_the_derived_one(many_sibling_sweeps, mp)
    with pytest.MonkeyPatch.context() as mp:
        test_every_memoized_fact_of_a_sweep_is_the_derived_one(mp)
    test_the_use_index_decides_as_the_walk_does(False)
    test_the_use_index_decides_as_the_walk_does(True)
    for place in ("next_outer_iteration", "behind_a_branch", "after_one_trip"):
        test_a_symbol_read_after_the_loop_on_any_path_refuses_the_lift(place, False)
        test_a_symbol_read_after_the_loop_on_any_path_refuses_the_lift(place, True)
    test_a_body_reassigning_the_iterator_refuses_the_lift()
    test_two_copies_into_one_array_are_compared_at_their_destinations()
    test_an_elif_arm_does_not_cover_a_later_branch_on_its_condition()
    test_a_condition_reading_a_loop_local_before_its_write_refuses_the_lift()
    test_every_lift_of_a_sweep_leaves_the_nested_references_exact()
    test_a_lift_never_changes_what_a_surviving_edge_or_header_reads()
    test_the_memoized_control_flow_reads_are_the_walked_ones()
    test_a_witnessed_refusal_decides_every_probe_as_the_full_analysis(carried_time_steps)
    test_a_witnessed_refusal_decides_every_probe_as_the_full_analysis(carried_rows)
    test_a_witnessed_refusal_decides_every_probe_as_the_full_analysis(carried_local_cover)
    with pytest.MonkeyPatch.context() as mp:
        test_a_disjoint_box_verdict_is_asked_of_z3_once("i, i:M", "i:M, i", mp)
    with pytest.MonkeyPatch.context() as mp:
        test_a_disjoint_box_verdict_is_asked_of_z3_once("i, 0:M", "i + 1, 0:M", mp)
    with pytest.MonkeyPatch.context() as mp:
        test_a_disjoint_box_verdict_is_asked_of_z3_once("i, 0:M", "0:M, i", mp)
    with pytest.MonkeyPatch.context() as mp:
        test_a_declared_body_symbol_has_the_type_the_parent_walk_gives(mp)
    test_a_strided_lift_ends_at_its_last_iterate()
    test_a_downward_strided_lift_visits_the_loops_iterates()
    test_a_strided_lift_leaves_a_map_over_the_same_name_alone()
    test_a_header_reading_another_iterations_store_stays_a_loop()
    test_a_gather_lifted_through_a_loop_fuses_into_its_consumer()
    test_a_loop_writing_a_slab_that_starts_at_the_iterate_stays_a_loop()
    test_a_container_assumed_private_is_left_out_of_the_dependence_test()
    test_a_break_under_a_guarded_branch_does_not_stop_the_read_order_walk()

    test_a_local_array_read_at_an_element_this_iteration_did_not_write_stays_a_loop()
    test_a_local_scratch_rewritten_at_the_element_it_reads_lifts()
    test_two_nested_writes_meeting_across_iterations_stay_a_loop()
    test_a_nested_read_on_its_own_connector_of_the_written_array_stays_a_loop()
    test_a_write_offset_by_an_inner_iterator_lifts_only_if_its_sweep_fits_the_stride()
    test_two_writes_kept_apart_only_by_an_inner_iterator_stay_a_loop()
    test_a_read_sharing_an_index_that_moves_inside_the_iteration_stays_a_loop()
    test_a_bitonic_stage_lifts_under_its_while_condition()
    test_updates_reduced_inside_a_lifted_row_keep_every_row()
    test_forgetting_a_nest_drops_the_body_facts_of_the_loop_around_it()
    test_an_extent_only_a_library_node_needs_stays_mapped()
    test_a_symbol_only_the_shape_of_a_view_names_stays_mapped()
    test_a_lifted_body_keeps_the_declared_type_of_an_assigned_symbol()
