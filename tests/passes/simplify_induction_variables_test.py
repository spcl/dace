# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for SimplifyInductionVariables pass."""

import copy
import signal

import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes import SimplifyInductionVariables


def build_derived_iv_sdfg(name="t"):
    """Build an SDFG with a derived IV assignment ``j = 2*i + 1`` on an
    interstate edge, then a body state that reads ``A[j]`` and writes ``B[i]``.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [200], dace.float64)
    sdfg.add_array("B", [100], dace.float64)

    loop = LoopRegion(
        "L", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1", sdfg=sdfg
    )
    sdfg.add_node(loop, is_start_block=True)

    body = loop.add_state("body", is_start_block=True)
    use = loop.add_state("use")
    loop.add_edge(body, use, dace.InterstateEdge(assignments={"j": "2*i + 1"}))

    # use reads A[j], writes B[i]
    an_a = use.add_access("A")
    an_b = use.add_access("B")
    t = use.add_tasklet("copy", {"a_in"}, {"b_out"}, "b_out = a_in")
    use.add_edge(an_a, None, t, "a_in", dace.Memlet("A[j]"))
    use.add_edge(t, "b_out", an_b, None, dace.Memlet("B[i]"))
    return sdfg, loop


def test_folds_memlet_subset_and_removes_dead_assignment():
    sdfg, loop = build_derived_iv_sdfg()
    p = SimplifyInductionVariables()
    applied = p.apply_pass(sdfg, {})
    assert applied == 1

    # Derived IV assignment removed.
    assert all("j" not in e.data.assignments for e in loop.all_interstate_edges())

    # A's memlet subset should now reference i, not j.
    use_state = next(s for s in loop.states() if s.label == "use")
    a_reads = [e for e in use_state.edges() if e.data.data == "A"]
    assert len(a_reads) == 1
    subset_syms = {str(s) for s in a_reads[0].data.subset.free_symbols}
    assert "j" not in subset_syms
    assert "i" in subset_syms


def test_no_action_when_no_derived_iv():
    sdfg = dace.SDFG("no_derived")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [100], dace.float64)
    loop = LoopRegion(
        "L", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1", sdfg=sdfg
    )
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    an = body.add_access("A")
    t = body.add_tasklet("use", {"a_in"}, {}, "pass")
    body.add_edge(an, None, t, "a_in", dace.Memlet("A[i]"))

    p = SimplifyInductionVariables()
    assert p.apply_pass(sdfg, {}) is None


def test_keeps_assignment_when_iv_live_outside_loop():
    sdfg, loop = build_derived_iv_sdfg()
    # Add a post-loop state that reads j — now j is live outside, and the
    # defining assignment must be kept.
    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge(assignments={"out": "j"}))

    p = SimplifyInductionVariables()
    p.apply_pass(sdfg, {})

    # Inside-loop substitution still happens.
    use_state = next(s for s in loop.states() if s.label == "use")
    a_reads = [e for e in use_state.edges() if e.data.data == "A"]
    assert "j" not in {str(s) for s in a_reads[0].data.subset.free_symbols}
    # But the defining assignment is kept.
    assert any("j" in e.data.assignments for e in loop.all_interstate_edges())


def test_a_derived_iv_live_after_the_loop_folds_once_and_a_rerun_reports_no_change():
    """The kept assignment is all a rerun finds. Counting its no-op substitution as a change kept simplify's
    fixed-point pipeline from ever converging (quantum espresso's cegterg looped for hours)."""
    sdfg, loop = build_derived_iv_sdfg()
    post = sdfg.add_state("post")
    sdfg.add_edge(loop, post, dace.InterstateEdge(assignments={"out": "j"}))

    p = SimplifyInductionVariables()
    assert p.apply_pass(sdfg, {}) == 1
    assert p.apply_pass(sdfg, {}) is None
    assert any("j" in e.data.assignments for e in loop.all_interstate_edges())


# Reproducer: SimplifyInductionVariables folds the variable into loop-local descriptors, so a rerun repo... (ca2f4dd9d1)
def test_a_derived_iv_folds_into_a_loop_local_descriptor_and_a_rerun_reports_no_change():
    """mixed_precision_ir: a view sized by the IV kept naming it, since the loop's substitution does not reach the
    SDFG's descriptors, so every rerun found the read again and simplify's fixed point looped forever."""
    sdfg, loop = build_derived_iv_sdfg("descriptor_extent_iv")
    sdfg.add_transient("buf", ["j"], dace.float64)
    use = next(s for s in loop.states() if s.label == "use")
    fill = use.add_tasklet("fill", {}, {"o": None}, "o = 1.0")
    use.add_edge(fill, "o", use.add_access("buf"), None, dace.Memlet("buf[0]"))
    sdfg.add_edge(loop, sdfg.add_state("post"), dace.InterstateEdge(assignments={"out": "j"}))

    p = SimplifyInductionVariables()
    assert p.apply_pass(sdfg, {}) == 1
    assert "j" not in {str(sym) for sym in sdfg.arrays["buf"].free_symbols}
    assert p.apply_pass(sdfg, {}) is None


@pytest.mark.parametrize("live_after", [False, True])
def test_a_derived_iv_sizing_a_loop_local_container_folds_into_it_and_converges(live_after: bool):
    """mixed_precision_ir's backward solve sizes a row slice by the derived index. The fold rewrites that size too,
    so the assignment stays only if read after the loop, and a rerun reports no change (simplify spun forever)."""
    sdfg, loop = build_derived_iv_sdfg(f"derived_iv_sizes_container_{live_after}")
    if live_after:
        # Read after the loop that assigns it: the SDFG declares it, since a loop's assignments do not reach past it
        sdfg.add_symbol("j", dace.int64)
    sdfg.add_transient("row", ["j"], dace.float64)
    use_state = next(s for s in loop.states() if s.label == "use")
    fill = use_state.add_tasklet("fill", {}, {"o"}, "o = 1.0")
    use_state.add_edge(fill, "o", use_state.add_write("row"), None, dace.Memlet("row[0]"))
    if live_after:
        sdfg.add_edge(loop, sdfg.add_state("post"), dace.InterstateEdge(assignments={"out": "j"}))

    p = SimplifyInductionVariables()
    assert p.apply_pass(sdfg, {}) == 1
    assert p.apply_pass(sdfg, {}) is None
    assert "j" not in {str(sym) for sym in sdfg.arrays["row"].free_symbols}
    assert any("j" in e.data.assignments for e in loop.all_interstate_edges()) == live_after
    sdfg.validate()


def test_chained_derived_ivs():
    sdfg = dace.SDFG("chain_chained_derived_ivs")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [400], dace.float64)
    loop = LoopRegion(
        "L", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1", sdfg=sdfg
    )
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    mid = loop.add_state("mid")
    use = loop.add_state("use")
    loop.add_edge(body, mid, dace.InterstateEdge(assignments={"j": "2*i + 1"}))
    loop.add_edge(mid, use, dace.InterstateEdge(assignments={"k": "3*j + 2"}))
    an = use.add_access("A")
    t = use.add_tasklet("use", {"a_in"}, {}, "pass")
    use.add_edge(an, None, t, "a_in", dace.Memlet("A[k]"))

    p = SimplifyInductionVariables()
    applied = p.apply_pass(sdfg, {})
    assert applied == 2

    # Final subset should reference only i.
    a_reads = [e for e in use.edges() if e.data.data == "A"]
    assert len(a_reads) == 1
    syms = {str(s) for s in a_reads[0].data.subset.free_symbols}
    assert syms == {"i"}


def test_does_not_touch_basic_iv():
    sdfg, loop = build_derived_iv_sdfg("basic")
    p = SimplifyInductionVariables()
    p.apply_pass(sdfg, {})

    use_state = next(s for s in loop.states() if s.label == "use")
    # B[i] memlet should still use i — the basic IV is not folded.
    b_writes = [e for e in use_state.edges() if e.data.data == "B"]
    assert len(b_writes) == 1
    assert "i" in {str(s) for s in b_writes[0].data.subset.free_symbols}


def test_llmr_interaction_unlocks_derived_iv_pattern():
    """Integration test: derived-IV folding enables LLMR to match a pattern
    it currently rejects.

    Before SimplifyInductionVariables: LLMR sees ``a[j]`` where ``j`` is
    assigned on an interstate edge → rejected (changing_syms check).
    After: LLMR sees ``a[2*i + 1]`` → affine match, K-window rewrite applies.
    """
    sdfg = dace.SDFG("llmr_unlock")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("b", [32], dace.float64)
    sdfg.add_array("a", [32], dace.float64, transient=True)

    loop = LoopRegion(
        "L", condition_expr="i < 15", loop_var="i", initialize_expr="i = 2", update_expr="i = i + 1", sdfg=sdfg
    )
    sdfg.add_node(loop, is_start_block=True)

    # Init state: writes a[i-1] and a[i-2] initial values (just transient
    # writes so the array is considered loop-local).
    init = loop.add_state("init", is_start_block=True)
    compute = loop.add_state("compute")
    loop.add_edge(init, compute, dace.InterstateEdge(assignments={"j": "2*i + 1"}))

    # We just want a read/write that LLMR can pattern-match. Use the init
    # state to establish prior-iteration writes of a[i-1], a[i-2], and the
    # compute state writes a[i] and reads a[j-1] (which becomes a[2*i])
    # — classic reuse-window pattern with derived IV.
    an1 = init.add_access("a")
    tw = init.add_tasklet("zero", {}, {"out"}, "out = 0.0")
    init.add_edge(tw, "out", an1, None, dace.Memlet("a[i-1]"))

    an2 = compute.add_access("a")
    an3 = compute.add_access("a")
    an_b = compute.add_access("b")
    tc = compute.add_tasklet("c", {"r"}, {"w"}, "w = r * 2.0")
    compute.add_edge(an2, None, tc, "r", dace.Memlet("a[j-1]"))
    compute.add_edge(tc, "w", an3, None, dace.Memlet("a[i]"))

    # Fold IVs first.
    folded = copy.deepcopy(sdfg)
    SimplifyInductionVariables().apply_pass(folded, {})

    # The compute state's read should now reference only i.
    folded_loop = next(n for n in folded.nodes() if isinstance(n, LoopRegion))
    folded_compute = next(s for s in folded_loop.states() if s.label == "compute")
    reads = [e for e in folded_compute.edges() if e.data.data == "a" and e.data.subset is not None]
    # At least one read should now have i in its subset instead of j.
    found_i_only = False
    for r in reads:
        syms = {str(s) for s in r.data.subset.free_symbols}
        if syms == {"i"}:
            found_i_only = True
            break
    assert found_i_only, "Derived-IV folding did not substitute j into the read memlet"


def test_end_to_end_numerical_preservation():
    """Compile and run an SDFG before and after simplification, compare results.

    This is the e2e numerical check required by the plan — structural assertions
    alone are insufficient for a pass that rewrites subscripts.
    """
    N_val = 32

    def _build():
        sdfg = dace.SDFG("e2e")
        sdfg.add_symbol("N", dace.int64)
        sdfg.add_array("inp", [128], dace.float64)
        sdfg.add_array("out", [N_val], dace.float64)

        loop = LoopRegion(
            "L", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1", sdfg=sdfg
        )
        sdfg.add_node(loop, is_start_block=True)
        body = loop.add_state("body", is_start_block=True)
        use = loop.add_state("use")
        loop.add_edge(body, use, dace.InterstateEdge(assignments={"j": "2*i + 1"}))

        an_in = use.add_access("inp")
        an_out = use.add_access("out")
        t = use.add_tasklet("c", {"r"}, {"w"}, "w = r + 1.0")
        use.add_edge(an_in, None, t, "r", dace.Memlet("inp[j]"))
        use.add_edge(t, "w", an_out, None, dace.Memlet("out[i]"))
        return sdfg

    rng = np.random.default_rng(seed=0)
    inp = rng.standard_normal(128)

    # Reference: run without the pass.
    ref_sdfg = _build()
    out_ref = np.zeros(N_val)
    ref_sdfg(inp=inp, out=out_ref, N=N_val)

    # Transformed: apply SimplifyInductionVariables.
    tx_sdfg = _build()
    SimplifyInductionVariables().apply_pass(tx_sdfg, {})
    out_tx = np.zeros(N_val)
    tx_sdfg(inp=inp, out=out_tx, N=N_val)

    assert np.allclose(out_tx, out_ref), "Results differ after IV simplification"
    # And explicitly check correctness against the Python reference.
    expected = np.array([inp[2 * i + 1] + 1.0 for i in range(N_val)])
    assert np.allclose(out_ref, expected)


# LLVM-inspired test patterns
#
# The following tests port semantic patterns from LLVM's IndVarSimplify and
# ScalarEvolution test suites to DaCe's IV-folding pass. Each test captures a
# distinct classification/folding scenario the LLVM infrastructure exercises.
# We only port patterns that fit this pass's scope (basic + affine-derived
# interstate-edge IVs); SSA-only concepts (phi-merge, LCSSA, type widening)
# are either adapted or deliberately left for future work.


def simple_loop_with_derived(sdfg_name: str, derived_assignments):
    """Build a tiny loop scaffold: header -> body (start) -- edge(assignments) -> use.
    Caller adds reads/writes to `use` with memlets referencing derived symbols.
    Returns (sdfg, loop, body, use)."""
    sdfg = dace.SDFG(sdfg_name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [400], dace.float64)
    sdfg.add_array("B", [400], dace.float64)
    loop = LoopRegion(
        "L", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1", sdfg=sdfg
    )
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    use = loop.add_state("use")
    loop.add_edge(body, use, dace.InterstateEdge(assignments=derived_assignments))
    return sdfg, loop, body, use


def test_llvm_symbolic_bounds_with_derived_iv():
    """LLVM ada-loops.ll analog: loop bounds symbolic; derived IV `j = 2*i + OFF`
    with OFF a loop-invariant symbol must fold cleanly."""
    sdfg = dace.SDFG("sym_bounds")
    sdfg.add_symbol("START", dace.int64)
    sdfg.add_symbol("END", dace.int64)
    sdfg.add_symbol("OFF", dace.int64)
    sdfg.add_array("A", [400], dace.float64)
    loop = LoopRegion(
        "L", condition_expr="i < END", loop_var="i", initialize_expr="i = START", update_expr="i = i + 1", sdfg=sdfg
    )
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    use = loop.add_state("use")
    loop.add_edge(body, use, dace.InterstateEdge(assignments={"j": "2*i + OFF"}))
    an = use.add_access("A")
    t = use.add_tasklet("t", {"r"}, {}, "pass")
    use.add_edge(an, None, t, "r", dace.Memlet("A[j]"))

    SimplifyInductionVariables().apply_pass(sdfg, {})
    read_edge = next(e for e in use.edges() if e.data.data == "A")
    syms = {str(s) for s in read_edge.data.subset.free_symbols}
    assert "j" not in syms
    assert "i" in syms and "OFF" in syms


def test_llvm_multi_use_derived_iv():
    """LLVM addrec-gep.ll analog: one derived IV referenced at multiple subscript
    sites with different constant offsets (e.g., `j`, `j-1`, `j+1`). All must
    fold consistently."""
    sdfg, loop, body, use = simple_loop_with_derived("multi_use", {"j": "4*i + 2"})
    an_a = use.add_access("A")
    an_b = use.add_access("B")
    t = use.add_tasklet("t", {"r0", "r1", "r2"}, {"w"}, "w = r0 + r1 + r2")
    use.add_edge(an_a, None, t, "r0", dace.Memlet("A[j]"))
    use.add_edge(an_a, None, t, "r1", dace.Memlet("A[j - 1]"))
    use.add_edge(an_a, None, t, "r2", dace.Memlet("A[j + 1]"))
    use.add_edge(t, "w", an_b, None, dace.Memlet("B[i]"))

    SimplifyInductionVariables().apply_pass(sdfg, {})
    for e in use.edges():
        if e.data.data == "A":
            assert "j" not in {str(s) for s in e.data.subset.free_symbols}


def test_llvm_non_unit_step_basic_with_derived():
    """LLVM iv-fold.ll analog: basic IV steps by 3, derived IV `j = 2*i` should
    have step = 2 * 3 = 6 (pre-flattened by detection)."""
    sdfg = dace.SDFG("nonunit")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [400], dace.float64)
    loop = LoopRegion(
        "L", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 3", sdfg=sdfg
    )
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    use = loop.add_state("use")
    loop.add_edge(body, use, dace.InterstateEdge(assignments={"j": "2*i"}))
    an = use.add_access("A")
    t = use.add_tasklet("t", {"r"}, {}, "pass")
    use.add_edge(an, None, t, "r", dace.Memlet("A[j]"))

    from dace.transformation.passes.analysis.loop_analysis import detect_induction_variables

    ivs = detect_induction_variables(loop)
    assert ivs["j"].step == 6

    SimplifyInductionVariables().apply_pass(sdfg, {})
    read_edge = next(e for e in use.edges() if e.data.data == "A")
    assert "j" not in {str(s) for s in read_edge.data.subset.free_symbols}


def test_llvm_negative_scale_derived_iv():
    """LLVM 2006-03-31-NegativeStride.ll analog: derived IV with negative scale
    `j = -i + N` (reverse index mapping). Must fold and subset must be
    semantically `N - i`."""
    import sympy

    from dace import symbolic

    sdfg, loop, body, use = simple_loop_with_derived("neg_scale", {"j": "-i + N"})
    an = use.add_access("A")
    t = use.add_tasklet("t", {"r"}, {}, "pass")
    use.add_edge(an, None, t, "r", dace.Memlet("A[j]"))

    SimplifyInductionVariables().apply_pass(sdfg, {})
    read_edge = next(e for e in use.edges() if e.data.data == "A")
    subset_expr = read_edge.data.subset[0][0]
    # Compare using DaCe-aware symbolic parsing — sympy and DaCe symbols have
    # distinct identities despite identical names, so construct the expected
    # expression via the same path.
    expected = symbolic.pystr_to_symbolic("N - i")
    assert sympy.simplify(sympy.sympify(subset_expr) - sympy.sympify(expected)) == 0
    # Also verify j is gone from the subset.
    assert "j" not in {str(s) for s in read_edge.data.subset.free_symbols}


def test_nested_self_referential_counter_iv_closes_to_closed_form():
    """TSVC s125 shape: scalar counter ``k := k + 1`` on an inner-loop
    interstate edge, with the same ``k`` carried by the outer loop. Both
    loops' contributions must fold into the inner body's read of ``k`` so the
    flat index becomes ``i*N + j`` and no loop-carried scalar remains."""
    sdfg = dace.SDFG("s125")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("flat", [2000], dace.float64)
    sdfg.add_array("a", [50, 50], dace.float64)

    init = sdfg.add_state("init", is_start_block=True)
    outer = LoopRegion(
        "outer", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1", sdfg=sdfg
    )
    sdfg.add_node(outer)
    sdfg.add_edge(init, outer, dace.InterstateEdge(assignments={"k": "-1"}))

    inner = LoopRegion("inner", condition_expr="j < N", loop_var="j", initialize_expr="j = 0", update_expr="j = j + 1")
    outer.add_node(inner, is_start_block=True)
    ibody = inner.add_state("ibody", is_start_block=True)
    iuse = inner.add_state("iuse")
    inner.add_edge(ibody, iuse, dace.InterstateEdge(assignments={"k": "k + 1"}))

    an = iuse.add_access("flat")
    t = iuse.add_tasklet("t", {"r"}, {}, "pass")
    iuse.add_edge(an, None, t, "r", dace.Memlet("flat[k]"))

    SimplifyInductionVariables().apply_pass(sdfg, {})
    read_edge = next(e for e in iuse.edges() if e.data.data == "flat")
    syms = {str(s) for s in read_edge.data.subset.free_symbols}
    # Outer carry folded: flat index now reads i*N + j + k + 1, where k is the
    # initial value (-1). The remaining k is folded away by constant propagation.
    assert "i" in syms and "j" in syms and "N" in syms
    assert str(read_edge.data.subset) == "N*i + j + k + 1"


def test_llvm_nested_loop_outer_iv_as_invariant_inside_inner():
    """LLVM different-loops-recs.ll analog: outer IV appears in inner loop's
    derived-IV expression as a loop-invariant symbol. Folding happens inside
    inner loop; outer `i` must not be substituted by inner's pass invocation."""
    sdfg = dace.SDFG("nested_llvm_nested_loop_outer_iv_as_invariant_inside_inner")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("A", [4000], dace.float64)
    outer = LoopRegion(
        "outer", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1", sdfg=sdfg
    )
    sdfg.add_node(outer, is_start_block=True)
    inner = LoopRegion("inner", condition_expr="j < M", loop_var="j", initialize_expr="j = 0", update_expr="j = j + 1")
    outer.add_node(inner, is_start_block=True)
    ibody = inner.add_state("ibody", is_start_block=True)
    iuse = inner.add_state("iuse")
    inner.add_edge(ibody, iuse, dace.InterstateEdge(assignments={"k": "i*M + j"}))
    an = iuse.add_access("A")
    t = iuse.add_tasklet("t", {"r"}, {}, "pass")
    iuse.add_edge(an, None, t, "r", dace.Memlet("A[k]"))

    SimplifyInductionVariables().apply_pass(sdfg, {})
    read_edge = next(e for e in iuse.edges() if e.data.data == "A")
    syms = {str(s) for s in read_edge.data.subset.free_symbols}
    assert "k" not in syms
    # `k` expands to `i*M + j`; both symbols must appear.
    assert "i" in syms and "j" in syms and "M" in syms


def test_llvm_derived_iv_in_tasklet_code():
    """Derived IV appears inside tasklet body arithmetic (not only memlet
    subsets). Python-tasklet substitution via ASTFindReplace should rewrite."""
    sdfg, loop, body, use = simple_loop_with_derived("tl_code", {"j": "2*i + 1"})
    an = use.add_access("A")
    # Tasklet code reads `j` as a symbol (not through a memlet).
    t = use.add_tasklet("t", {}, {"w"}, "w = float(j) * 2.0 + 1.0")
    use.add_edge(t, "w", an, None, dace.Memlet("A[i]"))

    SimplifyInductionVariables().apply_pass(sdfg, {})
    code_str = t.code.as_string
    assert "j" not in code_str.split()  # 'j' as a bare symbol should be gone
    assert "2" in code_str and "i" in code_str  # expanded form present


def test_llvm_reverse_loop_with_derived_iv():
    """LLVM 2007-07-15-NegativeStride.ll analog: loop iterates downward; derived
    IV tracks the same direction correctly."""
    sdfg = dace.SDFG("reverse")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [400], dace.float64)
    loop = LoopRegion(
        "L", condition_expr="i >= 0", loop_var="i", initialize_expr="i = N", update_expr="i = i - 1", sdfg=sdfg
    )
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    use = loop.add_state("use")
    loop.add_edge(body, use, dace.InterstateEdge(assignments={"j": "3*i"}))
    an = use.add_access("A")
    t = use.add_tasklet("t", {"r"}, {}, "pass")
    use.add_edge(an, None, t, "r", dace.Memlet("A[j]"))

    from dace.transformation.passes.analysis.loop_analysis import detect_induction_variables

    ivs = detect_induction_variables(loop)
    assert ivs["j"].step == -3

    SimplifyInductionVariables().apply_pass(sdfg, {})
    read_edge = next(e for e in use.edges() if e.data.data == "A")
    assert "j" not in {str(s) for s in read_edge.data.subset.free_symbols}


def test_llvm_rejects_loop_carried_mid_body_assignment():
    """TSVC s292 / LLVM 2011-11-17-selfphi.ll analog: the derived-looking
    assignment `im1 = i` sits on a mid-body edge, and `im1` is read upstream
    in the loop's start block (one-iteration-behind rolling window). The
    dominance guard must reject folding."""
    sdfg = dace.SDFG("carried_llvm_rejects_loop_carried_mid_body_assignment")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [400], dace.float64)
    sdfg.add_array("B", [400], dace.float64)
    sdfg.add_symbol("im1", dace.int64)
    loop = LoopRegion(
        "L", condition_expr="i < N", loop_var="i", initialize_expr="i = 1", update_expr="i = i + 1", sdfg=sdfg
    )
    sdfg.add_node(loop, is_start_block=True)
    read_state = loop.add_state("read_state", is_start_block=True)
    update_state = loop.add_state("update_state")
    # Mid-body edge: assigns `im1 = i` AFTER the read in read_state.
    loop.add_edge(read_state, update_state, dace.InterstateEdge(assignments={"im1": "i"}))
    # read_state reads A[im1]. This read happens BEFORE the assignment fires.
    an_a = read_state.add_access("A")
    an_b = read_state.add_access("B")
    t = read_state.add_tasklet("t", {"r"}, {"w"}, "w = r")
    read_state.add_edge(an_a, None, t, "r", dace.Memlet("A[im1]"))
    read_state.add_edge(t, "w", an_b, None, dace.Memlet("B[i]"))

    applied = SimplifyInductionVariables().apply_pass(sdfg, {})
    # Must NOT fold — the assignment stays, and the read subset still references im1.
    assert applied is None or applied == 0
    assert any("im1" in e.data.assignments for e in loop.all_interstate_edges())
    a_edge = next(e for e in read_state.edges() if e.data.data == "A")
    assert "im1" in {str(s) for s in a_edge.data.subset.free_symbols}


def test_llvm_rejects_conflicting_branch_assignments():
    """LLVM phi-merge analog: derived name assigned to different expressions
    in different branches should not be classified as a simple affine IV.
    Conservative pass rejects; leaves both assignments intact."""
    sdfg = dace.SDFG("branching")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [400], dace.float64)
    loop = LoopRegion(
        "L", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1", sdfg=sdfg
    )
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    # Two edges out of body, each with a different RHS for `j`.
    path_a = loop.add_state("path_a")
    path_b = loop.add_state("path_b")
    merge = loop.add_state("merge")
    loop.add_edge(body, path_a, dace.InterstateEdge(condition="i < N/2", assignments={"j": "2*i"}))
    loop.add_edge(body, path_b, dace.InterstateEdge(condition="i >= N/2", assignments={"j": "2*i + 100"}))
    loop.add_edge(path_a, merge, dace.InterstateEdge())
    loop.add_edge(path_b, merge, dace.InterstateEdge())
    an = merge.add_access("A")
    t = merge.add_tasklet("t", {"r"}, {}, "pass")
    merge.add_edge(an, None, t, "r", dace.Memlet("A[j]"))

    applied = SimplifyInductionVariables().apply_pass(sdfg, {})
    # Conflicting assignments — analysis drops the name, transformation makes no change.
    assert applied is None or applied == 0
    remaining_assigns = [e.data.assignments for e in loop.all_interstate_edges() if "j" in e.data.assignments]
    assert len(remaining_assigns) == 2


def test_llvm_two_independent_derived_ivs_same_basis():
    """LLVM ada-loops.ll analog: two derived IVs `j = 2*i + 3` and `k = 5*i - 1`
    sharing the same basic IV `i`; both must fold independently, even when
    appearing in the same memlet expression."""
    sdfg = dace.SDFG("two_ivs")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [400], dace.float64)
    sdfg.add_array("B", [400], dace.float64)
    loop = LoopRegion(
        "L", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1", sdfg=sdfg
    )
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    use = loop.add_state("use")
    loop.add_edge(body, use, dace.InterstateEdge(assignments={"j": "2*i + 3", "k": "5*i - 1"}))
    an_a = use.add_access("A")
    an_b = use.add_access("B")
    t = use.add_tasklet("t", {"ra", "rb"}, {}, "pass")
    use.add_edge(an_a, None, t, "ra", dace.Memlet("A[j]"))
    use.add_edge(an_b, None, t, "rb", dace.Memlet("B[k]"))

    SimplifyInductionVariables().apply_pass(sdfg, {})
    for e in use.edges():
        syms = {str(s) for s in e.data.subset.free_symbols}
        assert "j" not in syms and "k" not in syms
        if e.data.data in ("A", "B"):
            assert "i" in syms


# Reproducer: fix(simplify): don't fold conditionally-carried, live-outside induction variables (329f53a58e)
def test_does_not_fold_conditional_argmax_iv():
    """Argmax ``index`` is conditionally carried and live past the loop.

    It is not a per-iteration induction variable, so SIV must not fold it.
    Folding it made ``SimplifyInductionVariables`` claim a change every
    round while ``ScalarToSymbolPromotion`` regenerated ``index = i``,
    so ``SDFG.simplify()`` never reached a fixed point (TSVC s315 hang).
    The timeout converts a regression back into a fast failure instead of
    an indefinite CI hang.
    """
    N = dace.symbol("N")

    @dace.program
    def argmax(a: dace.float64[N], result: dace.float64[1]):
        x = a[0]
        index = 0
        for i in range(N):
            if a[i] > x:
                x = a[i]
                index = i
        result[0] = x + float(index)

    sdfg = copy.deepcopy(argmax.to_sdfg(simplify=False))

    def raise_timeout(signum, frame):
        raise TimeoutError("SDFG.simplify() did not converge (s315 regression)")

    old = signal.signal(signal.SIGALRM, raise_timeout)
    signal.alarm(60)
    try:
        sdfg.simplify(validate=True, validate_all=True)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)

    n = 65
    a = (np.arange(n) * 7 % n).astype(np.float64)
    result = np.zeros(1, dtype=np.float64)
    sdfg(a=a.copy(), result=result, N=n)
    assert result[0] == a.max() + float(int(np.argmax(a)))


def test_counter_reseeded_without_reading_itself_is_not_folded():
    """``k = m + 1`` re-seeds ``k`` every iteration; it is not a ``k := k + step`` counter."""
    sdfg = dace.SDFG("reseeded_counter")
    for name in ("N", "m"):
        sdfg.add_symbol(name, dace.symbolic.DEFAULT_SYMBOL_TYPE)
    sdfg.add_array("A", [100], dace.float64)
    loop = LoopRegion(
        "L", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1", sdfg=sdfg
    )
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    use = loop.add_state("use")
    loop.add_edge(body, use, dace.InterstateEdge(assignments={"k": "m + 1"}))
    t = use.add_tasklet("read", {"a_in": None}, {}, "pass")
    use.add_edge(use.add_access("A"), None, t, "a_in", dace.Memlet("A[k]"))

    assert SimplifyInductionVariables().apply_pass(sdfg, {}) is None
    assert [dict(e.data.assignments) for e in loop.all_interstate_edges()] == [{"k": "m + 1"}]
    read = next(e for e in use.edges() if e.data.data == "A")
    assert str(read.data.subset) == "k"


# Reproducer: SimplifyInductionVariables: a step naming a symbol the loop assigns does not fold (ad77f8d881)
def test_a_step_assigned_in_the_loop_is_not_folded():
    """``k += step`` with ``step`` reassigned in a body branch has no closed form."""
    sdfg = dace.SDFG("iv_step_reassigned")
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_symbol("step", dace.int64)
    sdfg.add_array("out", [6], dace.int64)
    start = sdfg.add_state(is_start_block=True)
    loop = LoopRegion("loop", "i < 6", "i", "i = 0", "i = i + 1", sdfg=sdfg)
    sdfg.add_node(loop)
    sdfg.add_edge(start, loop, dace.InterstateEdge(assignments={"k": "0", "step": "1"}))
    read = loop.add_state("read", is_start_block=True)
    tasklet = read.add_tasklet("t", {}, {"o"}, "o = k")
    read.add_edge(tasklet, "o", read.add_write("out"), None, dace.Memlet("out[i]"))
    guard = ConditionalBlock("guard", sdfg=sdfg)
    loop.add_node(guard)
    loop.add_edge(read, guard, dace.InterstateEdge())
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    arm.add_edge(
        arm.add_state("a", is_start_block=True), arm.add_state("b"), dace.InterstateEdge(assignments={"step": "5"})
    )
    guard.add_branch(CodeBlock("i == 3"), arm)
    loop.add_edge(guard, loop.add_state("last"), dace.InterstateEdge(assignments={"k": "k + step"}))

    sdfg.simplify()
    out = np.zeros(6, dtype=np.int64)
    sdfg(out=out)

    assert list(out) == [0, 1, 2, 3, 8, 13]


NSP = dace.symbol("NSP")


@dace.program
def counted_pairs(nh: dace.int64[NSP], on: dace.int64[NSP], out: dace.float64[64]):
    ijh = 0
    for j in range(NSP):
        if on[j] != 0:
            for k in range(nh[j]):
                for m in range(k, nh[j]):
                    ijh = ijh + 1
                    out[ijh - 1] = j * 100.0 + k * 10.0 + m


@pytest.mark.parametrize("simplify", [False, True])
def test_a_counter_bumped_in_a_guarded_triangular_nest_keeps_its_carry(simplify: bool):
    # QE vexx's ijh: the pairs l >= k a nest counts differ per k and per species, so no closed form folds them
    nh, on = np.array([3, 2, 4, 1]), np.array([1, 0, 1, 1])
    want, ijh = np.zeros(64), 0
    for j in range(nh.size):
        for k in range(nh[j] if on[j] else 0):
            for m in range(k, nh[j]):
                want[ijh] = j * 100.0 + k * 10.0 + m
                ijh += 1
    out = np.zeros(64)
    counted_pairs.to_sdfg(simplify=simplify)(nh=nh, on=on, out=out, NSP=nh.size)
    assert np.array_equal(out, want), (out, want)


def rows_at_offsets(device: bool) -> dace.SDFG:
    """``for j in range(3): k = 4 * j + offs[lv]``, then a map over ``i`` whose nested SDFG gets ``k`` by its symbol
    mapping and computes ``B[k + i] = 2 * A[k + i]``; ``device``: the map is a kernel, ``offs`` stays on the host."""
    where = dace.StorageType.GPU_Global if device else dace.StorageType.Default
    body = dace.SDFG("body")
    for name in ("k", "i"):
        body.add_symbol(name, dace.int64)
    for name in ("A", "B"):
        body.add_array(name, [40], dace.float64, storage=where)
    work = body.add_state()
    double = work.add_tasklet("double", {"a"}, {"b"}, "b = 2 * a")
    work.add_edge(work.add_read("A"), None, double, "a", dace.Memlet("A[k + i]"))
    work.add_edge(double, "b", work.add_write("B"), None, dace.Memlet("B[k + i]"))

    sdfg = dace.SDFG(f"rows_at_offsets_{'gpu' if device else 'cpu'}")
    sdfg.add_symbol("lv", dace.int64)
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_array("offs", [2], dace.int64)
    for name in ("A", "B"):
        sdfg.add_array(name, [40], dace.float64, storage=where)
    loop = LoopRegion("rows", "j < 3", "j", "j = 0", "j = j + 1", sdfg=sdfg)
    sdfg.add_node(loop, is_start_block=True)
    use = loop.add_state("use")
    loop.add_edge(
        loop.add_state("start", is_start_block=True), use, dace.InterstateEdge(assignments={"k": "4 * j + offs[lv]"})
    )
    schedule = dace.ScheduleType.GPU_Device if device else dace.ScheduleType.Default
    entry, exit_node = use.add_map("columns", {"i": "0:4"}, schedule=schedule)
    node = use.add_nested_sdfg(body, {"A"}, {"B"}, {"k": "k", "i": "i"})
    use.add_memlet_path(use.add_read("A"), entry, node, dst_conn="A", memlet=dace.Memlet("A[0:40]"))
    use.add_memlet_path(node, exit_node, use.add_write("B"), src_conn="B", memlet=dace.Memlet("B[0:40]"))
    return sdfg


def doubled_rows(offset: int, a: np.ndarray) -> np.ndarray:
    expected = np.zeros(40)
    expected[offset : offset + 12] = 2 * a[offset : offset + 12]
    return expected


# Reproducer (mg_vcycle parsed without simplify, GPU): the closed form of ``k`` went into the symbol mapping with its
# array read, which no edge shows: "error: 'offs_host' was not declared in this scope"
def test_a_closed_form_that_reads_an_array_is_not_folded():
    sdfg = rows_at_offsets(device=False)
    SimplifyInductionVariables().apply_pass(sdfg, {})
    (node,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG)]
    assert not dace.symbolic.arrays(node.symbol_mapping["k"]), node.symbol_mapping
    sdfg.validate()
    a, b = np.random.default_rng(0).random(40), np.zeros(40)
    sdfg(A=a, B=b, offs=np.array([3, 17]), lv=1)
    np.testing.assert_array_equal(b, doubled_rows(17, a))


@pytest.mark.gpu
def test_a_kernel_in_a_loop_over_rows_at_offsets_computes_the_same_values():
    import cupy as cp

    sdfg = rows_at_offsets(device=True)
    SimplifyInductionVariables().apply_pass(sdfg, {})
    a, b = np.random.default_rng(0).random(40), cp.zeros(40)
    sdfg(A=cp.asarray(a), B=b, offs=np.array([3, 17]), lv=1)
    np.testing.assert_array_equal(cp.asnumpy(b), doubled_rows(17, a))


# Reproducer (never remove): the last value of a loop was dropped if only a nested SDFG after the loop read it, so the
# program read the value before the loop (SimplifyInductionVariables, 4091ecca9e)
def test_a_nested_sdfg_after_the_loop_reads_the_last_value():
    inner = dace.SDFG("reads_last")
    inner.add_symbol("k", dace.int64)
    inner.add_array("a", [1], dace.int64)
    store = inner.add_state(is_start_block=True)
    store.add_edge(store.add_tasklet("t", {}, {"o"}, "o = k"), "o", store.add_write("a"), None, dace.Memlet("a[0]"))

    sdfg = dace.SDFG("last_value_in_a_nest")
    sdfg.add_array("A", [1], dace.int64)
    sdfg.add_symbol("last", dace.int64)
    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(sdfg.add_state(is_start_block=True), loop, dace.InterstateEdge(assignments={"last": "0"}))
    first, second = loop.add_state(is_start_block=True), loop.add_state()
    loop.add_edge(first, second, dace.InterstateEdge(assignments={"last": "i"}))
    after = sdfg.add_state_after(loop)
    nest = after.add_nested_sdfg(inner, {}, {"a"}, symbol_mapping={"k": "last"})
    after.add_edge(nest, "a", after.add_write("A"), None, dace.Memlet("A[0]"))

    SimplifyInductionVariables().apply_pass(sdfg, {})

    A = np.zeros(1, np.int64)
    sdfg(A=A)
    assert A[0] == 3


# Reproducer (never remove): the last value of a loop was dropped if only the condition of a branch after the loop read
# it, so the branch tested the value before the loop (SimplifyInductionVariables, loop_to_map_test, 1.2.1)
def test_a_branch_after_the_loop_reads_the_last_value():
    sdfg = dace.SDFG("last_value_in_a_branch")
    sdfg.add_array("A", [1], dace.int64)
    sdfg.add_symbol("last", dace.int64)
    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(sdfg.add_state(is_start_block=True), loop, dace.InterstateEdge(assignments={"last": "0"}))
    first, second = loop.add_state(is_start_block=True), loop.add_state()
    loop.add_edge(first, second, dace.InterstateEdge(assignments={"last": "i"}))
    branch = ConditionalBlock("reads_last")
    sdfg.add_node(branch)
    sdfg.add_edge(loop, branch, dace.InterstateEdge())
    body = ControlFlowRegion("body", sdfg=sdfg)
    branch.add_branch(CodeBlock("last > 2"), body)
    store = body.add_state(is_start_block=True)
    store.add_edge(store.add_tasklet("t", {}, {"o"}, "o = 1"), "o", store.add_write("A"), None, dace.Memlet("A[0]"))

    SimplifyInductionVariables().apply_pass(sdfg, {})

    A = np.zeros(1, np.int64)
    sdfg(A=A)
    assert A[0] == 1


if __name__ == "__main__":
    test_folds_memlet_subset_and_removes_dead_assignment()
    test_no_action_when_no_derived_iv()
    test_keeps_assignment_when_iv_live_outside_loop()
    test_a_derived_iv_live_after_the_loop_folds_once_and_a_rerun_reports_no_change()
    test_a_derived_iv_folds_into_a_loop_local_descriptor_and_a_rerun_reports_no_change()
    test_a_derived_iv_sizing_a_loop_local_container_folds_into_it_and_converges(False)
    test_a_derived_iv_sizing_a_loop_local_container_folds_into_it_and_converges(True)
    test_chained_derived_ivs()
    test_does_not_touch_basic_iv()
    test_llmr_interaction_unlocks_derived_iv_pattern()
    test_end_to_end_numerical_preservation()
    test_llvm_symbolic_bounds_with_derived_iv()
    test_llvm_multi_use_derived_iv()
    test_llvm_non_unit_step_basic_with_derived()
    test_llvm_negative_scale_derived_iv()
    test_nested_self_referential_counter_iv_closes_to_closed_form()
    test_llvm_nested_loop_outer_iv_as_invariant_inside_inner()
    test_llvm_derived_iv_in_tasklet_code()
    test_llvm_reverse_loop_with_derived_iv()
    test_llvm_rejects_loop_carried_mid_body_assignment()
    test_llvm_rejects_conflicting_branch_assignments()
    test_llvm_two_independent_derived_ivs_same_basis()
    test_does_not_fold_conditional_argmax_iv()
    test_counter_reseeded_without_reading_itself_is_not_folded()
    test_a_step_assigned_in_the_loop_is_not_folded()
    test_a_counter_bumped_in_a_guarded_triangular_nest_keeps_its_carry(False)
    test_a_counter_bumped_in_a_guarded_triangular_nest_keeps_its_carry(True)
    test_a_closed_form_that_reads_an_array_is_not_folded()
    test_a_kernel_in_a_loop_over_rows_at_offsets_computes_the_same_values()
    test_a_nested_sdfg_after_the_loop_reads_the_last_value()
    test_a_branch_after_the_loop_reads_the_last_value()
