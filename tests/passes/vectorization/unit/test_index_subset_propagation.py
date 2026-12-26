# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Index-subset propagation: undo frontend index-symbol promotion in memlet subsets.

The frontend promotes a computed index ``i + offset`` to a scalar (``i_plus_offset``,
written by a tasklet) then to a symbol (``__sym = i_plus_offset`` on an interstate edge)
used in a memlet subset ``A[__sym]``. ``SymbolPropagation`` folds the ``__sym`` layer to the
scalar ``A[i_plus_offset]`` but cannot reach ``A[i+offset]`` (the scalar depends on the map
parameter ``i``). :func:`propagate_subset` (resolver last hop) inlines it to the direct
``A[i+offset]`` so the access widens to a **dense load** — while leaving genuine
data-dependent gather indices (``A[idx[i]]``) untouched.

These tests build the exact pattern via the SDFG API (the `@dace.program` frontend does not
reliably reproduce the promotion) and pin both the contiguous-inline and gather-stop behaviors.
"""

import pytest

import dace
from dace import subsets
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.prune_symbols import RemoveUnusedSymbols
from dace.transformation.passes.scalar_to_symbol import ScalarToSymbolPromotion
from dace.transformation.passes.symbol_propagation import SymbolPropagation
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.propagate_index_subsets import PropagateIndexSubsets, may_rewrite
from dace.transformation.passes.vectorization.utils.tile_access import propagate_subset

N = dace.symbol("N")


def _build(gather: bool) -> dace.SDFG:
    """Inner-NSDFG promotion pattern. ``gather=False``: ``i_plus_offset = i + offset`` →
    ``A[__sym]``. ``gather=True``: ``g = idx[i]`` (data-dependent) → ``A[__sym]``."""
    sdfg = dace.SDFG("repro_gather" if gather else "repro")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_symbol("offset", dace.int64)
    inputs = {"A"}
    if gather:
        sdfg.add_array("idx", [N], dace.int64)
        inputs = {"A", "idx"}
    st = sdfg.add_state("main", is_start_block=True)
    me, mx = st.add_map("m", {"i": "0:N"})

    inner = dace.SDFG("inner_build")
    inner.add_array("A", [N], dace.float64)
    inner.add_array("out", [N], dace.float64)
    inner.add_scalar("idxval", dace.int64, transient=True)
    inner.add_symbol("i", dace.int64)
    inner.add_symbol("__sym", dace.int64)
    if gather:
        inner.add_array("idx", [N], dace.int64)
    else:
        inner.add_symbol("offset", dace.int64)
    s0 = inner.add_state("s0", is_start_block=True)
    if gather:
        rd_idx = s0.add_access("idx")
        t = s0.add_tasklet("gidx", {"a"}, {"o"}, "o = a")
        s0.add_edge(rd_idx, None, t, "a", dace.Memlet("idx[i]"))
        s0.add_edge(t, "o", s0.add_access("idxval"), None, dace.Memlet("idxval[0]"))
    else:
        t = s0.add_tasklet("cidx", {}, {"o"}, "o = i + offset")
        s0.add_edge(t, "o", s0.add_access("idxval"), None, dace.Memlet("idxval[0]"))
    s1 = inner.add_state("s1")
    inner.add_edge(s0, s1, dace.InterstateEdge(assignments={"__sym": "idxval"}))
    rd = s1.add_access("A")
    wr = s1.add_access("out")
    tt = s1.add_tasklet("copy", {"a"}, {"o"}, "o = a")
    s1.add_edge(rd, None, tt, "a", dace.Memlet("A[__sym]"))
    s1.add_edge(tt, "o", wr, None, dace.Memlet("out[i]"))

    symmap = {"i": "i", "N": "N"}
    if not gather:
        symmap["offset"] = "offset"
    nsdfg = st.add_nested_sdfg(inner, dict.fromkeys(sorted(inputs)), {"out": None}, symmap)
    for arr in inputs:
        st.add_edge(st.add_access(arr), None, me, f"IN_{arr}", dace.Memlet(f"{arr}[0:N]"))
        st.add_edge(me, f"OUT_{arr}", nsdfg, arr, dace.Memlet(f"{arr}[0:N]"))
        me.add_in_connector(f"IN_{arr}")
        me.add_out_connector(f"OUT_{arr}")
    st.add_edge(nsdfg, "out", mx, "IN_out", dace.Memlet("out[0:N]"))
    st.add_edge(mx, "OUT_out", st.add_access("out"), None, dace.Memlet("out[0:N]"))
    mx.add_in_connector("IN_out")
    mx.add_out_connector("OUT_out")
    sdfg.validate()
    return sdfg


def _a_subsets(sdfg):
    out = []
    for sd in sdfg.all_sdfgs_recursive():
        for s in sd.states():
            out.extend(
                str(e.data.subset) for e in s.edges() if e.data and e.data.data == "A" and e.data.subset is not None
            )
    return out


def _run_chain_and_rewrite(sdfg):
    Pipeline([ScalarToSymbolPromotion(), SymbolPropagation(), RemoveUnusedSymbols()]).apply_pass(sdfg, {})
    for sd in sdfg.all_sdfgs_recursive():
        for s in sd.states():
            for e in list(s.edges()):
                if e.data and e.data.data == "A" and e.data.subset is not None:
                    new = propagate_subset(e.data.subset, sd, s)
                    if new is not None:
                        e.data.subset = new


def test_contiguous_index_inlined_to_dense():
    sdfg = _build(gather=False)
    assert any("__sym" in s for s in _a_subsets(sdfg)), "fixture should start with A[__sym]"
    _run_chain_and_rewrite(sdfg)
    subs = _a_subsets(sdfg)
    # The point access is now the direct i+offset form; no __sym, no scalar index.
    assert any("i + offset" in s or "offset + i" in s for s in subs), subs
    assert not any("__sym" in s for s in subs), subs
    assert not any("idxval" in s for s in subs), subs


def test_gather_index_not_inlined():
    sdfg = _build(gather=True)
    _run_chain_and_rewrite(sdfg)
    subs = _a_subsets(sdfg)
    # Data-dependent index must be left as a gather (NOT inlined to an array read in the subset).
    assert not any("idx[" in s for s in subs), f"gather index wrongly inlined into subset: {subs}"


def test_pass_rewrites_exactly_the_promoted_index_subset():
    sdfg = _build(gather=False)
    Pipeline([ScalarToSymbolPromotion(), SymbolPropagation(), RemoveUnusedSymbols()]).apply_pass(sdfg, {})
    rewritten = PropagateIndexSubsets().apply_pass(sdfg, {})
    subs = _a_subsets(sdfg)
    assert rewritten == 1, subs
    assert any("i + offset" in s or "offset + i" in s for s in subs), subs
    assert not any("__sym" in s or "idxval" in s for s in subs), subs


def test_pass_leaves_a_gather_index_and_reports_no_rewrite():
    sdfg = _build(gather=True)
    Pipeline([ScalarToSymbolPromotion(), SymbolPropagation(), RemoveUnusedSymbols()]).apply_pass(sdfg, {})
    assert PropagateIndexSubsets().apply_pass(sdfg, {}) is None
    assert not any("idx[" in s for s in _a_subsets(sdfg))


def test_subset_naming_no_defined_symbol_is_refused_before_resolution():
    defs = {"__sym": dace.symbolic.pystr_to_symbolic("i + offset")}
    assert may_rewrite(subsets.Range.from_string("__sym"), defs, {})
    assert may_rewrite(subsets.Range.from_string("0:__sym"), defs, {})
    assert not may_rewrite(subsets.Range.from_string("i, 0:N"), defs, {})
    assert not may_rewrite(subsets.Range.from_string("0"), defs, {})


def test_iplusoffset_kernel_emits_no_gather():
    """End-to-end: the `a[i+offset1, j+offset2]` contiguous pattern must vectorize to a
    DENSE load — no gather. Asserts the multi-dim pipeline emits no TileGather/TileScatter
    with gather_dims and mints no per-lane index tile (`_idx_*`)."""
    import copy

    from tests.passes.vectorization.helpers.harness import S1, S2, S, _auto_tile_widths

    @dace.program
    def tasklet_in_nested_sdfg(a: dace.float64[S, S], b: dace.float64[S, S], offset1: dace.int64, offset2: dace.int64):
        # ``a[i+offset1, j+offset2]`` contiguous stencil in a nested map body -- the
        # dense-load-vs-gather test subject (was in the removed legacy ``test_nested.py``).
        for i, j in dace.map[S1:S2:1, S1:S2:1] @ dace.dtypes.ScheduleType.Sequential:
            a[i + offset1, j + offset2] = (
                (1.5 * b[i + offset1, j + offset2]) + (2.0 * a[i + offset1, j + offset2])
            ) / 3.5

    from dace.libraries.tileops import TileGather, TileScatter
    from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

    sdfg = tasklet_in_nested_sdfg.to_sdfg(simplify=True)
    widths = _auto_tile_widths(sdfg, 8)
    cs = copy.deepcopy(sdfg)
    cs.name = "iplusoffset_nogather"
    # The vectorizer's input contract: canonical form (it parallelizes nothing itself).
    canonicalize(cs, validate=True)
    VectorizeCPUMultiDim(VectorizeConfig(widths=widths, expand_tile_nodes=False)).apply_pass(cs, {})

    gather_nodes = []
    idx_tiles = []
    for sd in cs.all_sdfgs_recursive():
        idx_tiles += [n for n in sd.arrays if n.startswith("_idx_")]
        for st in sd.states():
            gather_nodes.extend(
                (type(n).__name__, n.gather_dims)
                for n in st.nodes()
                if isinstance(n, (TileGather, TileScatter)) and getattr(n, "gather_dims", ())
            )
    assert not gather_nodes, f"contiguous a[i+offset] emitted a gather: {gather_nodes}"
    assert not idx_tiles, f"contiguous a[i+offset] minted per-lane index tiles: {idx_tiles}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def clamped_read(clamp: bool) -> dace.SDFG:
    """``c = i - 1`` on an edge, optionally ``if c < 0: c = 0``, then ``out[i] = A[c]``: the border clamp of a
    stencil. The reassignment sits in a nested region, off the edges of the region holding the read."""
    sdfg = dace.SDFG("clamped_read" if clamp else "plain_read")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_symbol("i", dace.int64)
    sdfg.add_symbol("c", dace.int64)
    head = sdfg.add_state("head", is_start_block=True)
    read = sdfg.add_state("read")
    if clamp:
        conditional = ConditionalBlock("clamp")
        sdfg.add_node(conditional)
        branch = ControlFlowRegion("clamp_body")
        conditional.add_branch(CodeBlock("c < 0"), branch)
        first = branch.add_state("first", is_start_block=True)
        second = branch.add_state("second")
        branch.add_edge(first, second, dace.InterstateEdge(assignments={"c": "0"}))
        sdfg.add_edge(head, conditional, dace.InterstateEdge(assignments={"c": "i - 1"}))
        sdfg.add_edge(conditional, read, dace.InterstateEdge())
    else:
        sdfg.add_edge(head, read, dace.InterstateEdge(assignments={"c": "i - 1"}))
    tasklet = read.add_tasklet("copy", {"a"}, {"o"}, "o = a")
    read.add_edge(read.add_access("A"), None, tasklet, "a", dace.Memlet("A[c]"))
    read.add_edge(tasklet, "o", read.add_access("out"), None, dace.Memlet("out[i]"))
    sdfg.validate()
    return sdfg


def test_unconditional_definition_is_inlined():
    sdfg = clamped_read(clamp=False)
    assert PropagateIndexSubsets().apply_pass(sdfg, {}) == 1
    assert _a_subsets(sdfg) == ["i - 1"]


def test_definition_reassigned_in_a_conditional_is_not_inlined():
    # Inlining ``c = i - 1`` would read A[-1] where the program reads the clamped A[0] (mg_vcycle, NestForge#84).
    sdfg = clamped_read(clamp=True)
    assert PropagateIndexSubsets().apply_pass(sdfg, {}) is None
    assert _a_subsets(sdfg) == ["c"]
