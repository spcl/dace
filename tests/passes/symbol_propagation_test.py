# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy

import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.dealias import windowed_connectors
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.interstate import LoopToMap
from dace.transformation.passes import ConstantPropagation, ScalarToSymbolPromotion, SymbolPropagation
from dace.transformation.passes.symbol_propagation import consistent_bindings, resolve_bindings


def _count_loops(sdfg: dace.SDFG):
    loops = 0
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, LoopRegion):
            loops += 1
    return loops


def test_loop_carried_symbol():
    """
    Tests SymbolPropagation respects loop carried dependencies.
    """
    sdfg = dace.SDFG("tester")
    sdfg.add_array("A", [64], dace.float32)
    sdfg.add_symbol("LB", dace.int32)
    sdfg.add_symbol("UB", dace.int32)
    sdfg.add_symbol("idx", dace.int32)
    sdfg.add_symbol("cnt", dace.int32)
    sdfg.add_symbol("a", dace.int32)
    sdfg.add_symbol("b", dace.int32)

    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion("loop", "i < UB", "i", "i = LB", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge(assignments={"cnt": "0"}))

    s = loop.add_state(is_start_block=True)
    s1 = loop.add_state()
    s2 = loop.add_state()
    e = loop.add_state()
    loop.add_edge(s, s1, dace.InterstateEdge(assignments={"a": "i", "c": "cnt + 1"}))
    loop.add_edge(s1, s2, dace.InterstateEdge(assignments={"b": "a+1"}))
    loop.add_edge(s2, e, dace.InterstateEdge(assignments={"idx": "b - 1 - LB", "cnt": "c"}))
    task = e.add_tasklet("init", {}, {"out"}, "out = 0")
    access = e.add_access("A")
    e.add_edge(task, "out", access, None, dace.Memlet("A[idx]"))

    e = sdfg.add_state()
    sdfg.add_edge(loop, e, dace.InterstateEdge(assignments={"cnt": "cnt+1"}))
    sdfg.validate()

    # Count loops before transformation
    assert _count_loops(sdfg) == 1

    # Apply SymbolPropagation, and LoopToMap
    SymbolPropagation().apply_pass(sdfg, {})
    sdfg.apply_transformations_repeated(LoopToMap)
    sdfg.validate()

    # Should not have transformed the loop if the loop-carried dependency is respected as the
    assert _count_loops(sdfg) == 1

    # Validate correctness
    A = dace.ndarray([64], dtype=dace.float32)
    A[:] = np.random.rand(64).astype(dace.float32.type)
    sdfg(A=A, LB=0, UB=64)

    assert np.allclose(A[:], 0)


def test_nested_loop_carried_symbol():
    """
    Tests SymbolPropagation respects loop carried dependencies in nested loops.
    """
    sdfg = dace.SDFG("tester")
    sdfg.add_array("A", [64], dace.float32)
    sdfg.add_symbol("cnt", dace.int32)

    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion("loop", "i < 64", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge(assignments={"cnt": "0"}))

    loop2 = LoopRegion("loop2", "j < 64", "j", "j = 0", "j = j + 1")
    loop.add_node(loop2)
    s1 = loop2.add_state(is_start_block=True)
    s2 = loop2.add_state()
    loop2.add_edge(s1, s2, dace.InterstateEdge(assignments={"cnt": "cnt+1"}))

    e = sdfg.add_state()
    task = e.add_tasklet("init", {}, {"out"}, "out = cnt")
    access = e.add_access("A")
    e.add_edge(task, "out", access, None, dace.Memlet("A[0]"))
    sdfg.add_edge(loop, e, dace.InterstateEdge())
    sdfg.validate()

    # Apply SymbolPropagation, and LoopToMap
    SymbolPropagation().apply_pass(sdfg, {})
    sdfg.validate()

    # Validate correctness
    A = dace.ndarray([64], dtype=dace.float32)
    A[:] = np.random.rand(64).astype(dace.float32.type)
    sdfg(A=A)
    assert np.allclose(A[0], 64 * 64)


def test_loop_condition_symbol_reassigned_in_body_not_folded():
    """A symbol read by a ``LoopRegion`` condition and REASSIGNED inside the loop
    body must not have its pre-loop value folded into the condition.

    Mirrors npbench ``channel_flow``'s ``while udiff > 0.001`` convergence loop:
    ``udiff = 1.0`` is set on the edge entering the loop and recomputed every
    iteration inside the body. The condition is re-evaluated each iteration, so
    substituting the incoming ``1.0`` (correct only for the first check) collapses
    it to ``1.0 > 0.001`` -- always true -- and the loop never terminates.
    """
    sdfg = dace.SDFG("conv")
    sdfg.add_array("cnt", [1], dace.int64)
    sdfg.add_symbol("udiff", dace.float64)

    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion("conv_loop", "udiff > 0.001")  # while-loop: no init / update
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge(assignments={"udiff": "1.0"}))

    body = loop.add_state("body", is_start_block=True)
    tail = loop.add_state("tail")
    r = body.add_access("cnt")
    t = body.add_tasklet("inc", {"i"}, {"o"}, "o = i + 1")
    w = body.add_access("cnt")
    body.add_edge(r, None, t, "i", dace.Memlet("cnt[0]"))
    body.add_edge(t, "o", w, None, dace.Memlet("cnt[0]"))
    # udiff is loop-carried: reassigned on a body edge (1.0 -> <=0.001 after 10 halvings).
    loop.add_edge(body, tail, dace.InterstateEdge(assignments={"udiff": "udiff * 0.5"}))
    sdfg.validate()

    SymbolPropagation().apply_pass(sdfg, {})
    sdfg.validate()

    cond = loop.loop_condition.as_string
    assert "udiff" in cond, f"loop-carried udiff was folded out of the condition: {cond!r}"
    assert "1.0>0.001" not in cond.replace(" ", ""), f"condition folded to a constant: {cond!r}"

    # A folded constant condition spins forever; the correct loop runs a
    # data-dependent number of iterations and terminates.
    cnt = np.zeros([1], dtype=np.int64)
    sdfg(cnt=cnt)
    assert cnt[0] == 10, f"expected 10 iterations (0.5**10 <= 0.001 < 0.5**9), got {cnt[0]}"


def test_nested_symbol():
    """
    Tests that SymbolPropagation does not overwrite nested symbols.
    """
    sdfg = dace.SDFG("tester")
    sdfg.add_symbol("v", dace.int32)

    s = sdfg.add_state(is_start_block=True)
    cond = ConditionalBlock("cond", sdfg)
    edge1 = sdfg.add_edge(s, cond, dace.InterstateEdge(assignments={"v": "0"}))
    b1 = ControlFlowRegion("b1", sdfg)
    b1s = b1.add_state()
    b1e = b1.add_state()
    edge2 = b1.add_edge(b1s, b1e, dace.InterstateEdge(assignments={"v": "5"}))
    cond.add_branch(CodeBlock("v == 0"), b1)

    b2 = ControlFlowRegion("b2", sdfg)
    b2s = b2.add_state()
    b2e = b2.add_state()
    edge3 = b2.add_edge(b2s, b2e, dace.InterstateEdge(assignments={"v": "8"}))
    cond.add_branch(CodeBlock("v == 3"), b2)

    e = sdfg.add_state()
    edge4 = sdfg.add_edge(cond, e, dace.InterstateEdge(assignments={"v": "v+1"}))
    sdfg.validate()

    # Apply SymbolPropagation
    SymbolPropagation().apply_pass(sdfg, {})
    sdfg.validate()

    # No assignment should have been changed
    assert edge1.data.assignments["v"] == "0"
    assert edge2.data.assignments["v"] == "5"
    assert edge3.data.assignments["v"] == "8"
    assert edge4.data.assignments["v"] == "v+1"


def test_multiple_sources():
    """
    Tests that SymbolPropagation handles multiple sources correctly.
    """
    sdfg = dace.SDFG("tester")
    sdfg.add_symbol("v", dace.int32)
    sdfg.add_symbol("a", dace.int32)

    s1 = sdfg.add_state(is_start_block=True)
    s2 = sdfg.add_state()
    s3 = sdfg.add_state()
    c = sdfg.add_state()
    e = sdfg.add_state()

    edge1 = sdfg.add_edge(s1, c, dace.InterstateEdge(assignments={"v": "0"}))
    edge2 = sdfg.add_edge(s2, c, dace.InterstateEdge(assignments={"a": "5"}))
    edge3 = sdfg.add_edge(s3, c, dace.InterstateEdge(assignments={"v": "8"}))
    edge4 = sdfg.add_edge(c, e, dace.InterstateEdge(assignments={"v": "v+a"}))

    # Apply SymbolPropagation
    SymbolPropagation().apply_pass(sdfg, {})
    sdfg.validate()

    # No assignment should have been changed
    assert edge1.data.assignments["v"] == "0"
    assert edge2.data.assignments["a"] == "5"
    assert edge3.data.assignments["v"] == "8"
    assert edge4.data.assignments["v"] == "v+a"


def test_multiple_edge_assignments():
    """
    Tests that SymbolPropagation handles multiple edge assignments using views correctly.
    """
    sdfg = dace.SDFG("tester")
    sdfg.add_array("A", [64], dace.int32)
    sdfg.add_view("A_view", [1], dace.int32)
    sdfg.add_symbol("v1", dace.int32)
    sdfg.add_symbol("v2", dace.int32)

    s1 = sdfg.add_state()
    access_A = s1.add_access("A")
    access_view = s1.add_access("A_view")
    access_view.add_in_connector("views")
    s1.add_edge(access_A, None, access_view, "views", dace.Memlet("A[0]"))

    s2 = sdfg.add_state()
    s3 = sdfg.add_state()
    sdfg.add_edge(s1, s2, dace.InterstateEdge(assignments={"v1": "A_view"}))
    sdfg.add_edge(s2, s3, dace.InterstateEdge(assignments={"v2": "A[v1]"}))

    # Apply SymbolPropagation
    SymbolPropagation().apply_pass(sdfg, {})
    sdfg.validate()
    sdfg.compile()


def test_deeply_nested_sdfg():
    """
    Tests that SymbolPropagation handles deeply nested SDFGs correctly.
    """
    sdfg1 = dace.SDFG("nested1")
    sdfg1.add_symbol("v", dace.int32)
    sdfg1.add_symbol("a", dace.int32)

    s11 = sdfg1.add_state(is_start_block=True)
    s12 = sdfg1.add_state()
    edge1 = sdfg1.add_edge(s11, s12, dace.InterstateEdge(assignments={"v": "a"}))

    sdfg2 = dace.SDFG("nested2")
    s12.add_node(nodes.NestedSDFG("n2", sdfg2, {}, {}, symbol_mapping={"v": "v"}))
    sdfg2.add_symbol("v", dace.int32)
    s21 = sdfg2.add_state(is_start_block=True)

    sdfg3 = dace.SDFG("nested3")
    s21.add_node(nodes.NestedSDFG("n3", sdfg3, {}, {}, symbol_mapping={"v": "v"}))
    sdfg3.add_symbol("v", dace.int32)
    s31 = sdfg3.add_state(is_start_block=True)

    sdfg4 = dace.SDFG("nested4")
    s31.add_node(nodes.NestedSDFG("n4", sdfg4, {}, {}, symbol_mapping={"v": "v"}))
    sdfg4.add_symbol("c", dace.int32)
    sdfg4.add_symbol("v", dace.int32)
    s41 = sdfg4.add_state(is_start_block=True)
    s42 = sdfg4.add_state()
    edge4 = sdfg4.add_edge(s41, s42, dace.InterstateEdge(assignments={"c": "v+1"}))
    sdfg1.validate()

    # Apply SymbolPropagation
    SymbolPropagation().apply_pass(sdfg1, {})
    sdfg1.validate()

    # The outer iedge ``v = a`` was the only binding of ``v``; with propagation reaching
    # the NSDFG ``symbol_mapping`` (``{"v": "v"}`` -> ``{"v": "a"}``) the binding is
    # dead and gets swept, taking the now-unused ``v`` declaration with it so the
    # nested chain remains self-consistent. Same fate for the inner ``c = v+1``: its
    # destination state has no readers of ``c``, so the binding + the ``c`` declaration
    # both drop.
    assert "v" not in edge1.data.assignments, (
        f"propagation should have substituted v->a everywhere and dropped the dead binding; "
        f"got {dict(edge1.data.assignments)}"
    )
    assert "v" not in sdfg1.symbols, "declaration of v should be removed with its binding"
    assert "c" not in edge4.data.assignments, (
        f"unused c=v+1 binding should be swept; got {dict(edge4.data.assignments)}"
    )
    assert "c" not in sdfg4.symbols, "declaration of c should be removed with its binding"


def test_scalars():
    """
    Tests that SymbolPropagation handles scalars correctly.
    """
    sdfg = dace.SDFG("tester")
    sdfg.add_symbol("num", dace.int32)
    sdfg.add_array("A", [64], dace.int32)
    sdfg.add_scalar("B", dace.int32)

    s1 = sdfg.add_state(is_start_block=True)
    s2 = sdfg.add_state()
    sdfg.add_edge(s1, s2, dace.InterstateEdge(assignments={"num": "B"}))

    task1 = s2.add_tasklet("init", {}, {"out"}, "out = -1")
    access1 = s2.add_access("B")
    s2.add_edge(task1, "out", access1, None, dace.Memlet("B[0]"))

    task2 = s2.add_tasklet("init", {}, {"out"}, "out = num")
    access2 = s2.add_access("A")
    s2.add_edge(task2, "out", access2, None, dace.Memlet("A[0]"))

    # Apply SymbolPropagation
    sdfg.validate()
    SymbolPropagation().apply_pass(sdfg, {})
    sdfg.validate()

    # Validate correctness
    A = dace.ndarray([10], dtype=dace.int32)
    A[:] = np.random.randint(0, 100, size=10).astype(dace.int32.type)
    sdfg(A=A, B=5)
    assert A[0] == 5


def test_read_only_scalar_safe_to_propagate():
    """A read-only ``Scalar`` argument (no AccessNode in-edges anywhere) is semantically a fixed
    parameter, so a loop bound built from it folds. Pair with ``test_scalars`` for the
    mutated-scalar refusal path (``B`` is written from a Tasklet there) and with
    ``test_a_container_value_does_not_reach_a_state`` for the one place the value may not go."""
    sdfg = dace.SDFG("readonly_scalar_test")
    sdfg.add_symbol("aliased", dace.int32)
    sdfg.add_scalar("param", dace.int32)
    sdfg.add_array("out", [8], dace.int32)

    s_entry = sdfg.add_state("entry", is_start_block=True)
    loop = LoopRegion("loop", "i < aliased", "i", "i = 0", "i = i + 1", sdfg=sdfg)
    sdfg.add_node(loop)
    sdfg.add_edge(s_entry, loop, dace.InterstateEdge(assignments={"aliased": "(param + 1)"}))
    body = loop.add_state("body", is_start_block=True)
    t = body.add_tasklet("w", {}, {"__o"}, "__o = 1")
    w = body.add_write("out")
    body.add_edge(t, "__o", w, None, dace.Memlet("out[i]"))
    sdfg.validate()

    propagated = SymbolPropagation().apply_pass(sdfg, {})
    sdfg.validate()
    assert propagated and "aliased" in propagated, (
        f"symprop should propagate aliased=(param + 1) when param is a read-only Scalar; got {propagated}"
    )
    assert "param" in loop.loop_condition.as_string, loop.loop_condition.as_string
    assert all("aliased" not in e.data.assignments for e in sdfg.all_interstate_edges()), (
        "dead-iedge sweep must drop the aliased assignment after substitution"
    )

    out = np.zeros(8, dtype=np.int32)
    sdfg(param=np.int32(5), out=out)
    assert np.array_equal(out, np.array([1, 1, 1, 1, 1, 1, 0, 0], dtype=np.int32)), out


def test_a_container_value_does_not_reach_a_state():
    """A state reads data through connectors only, so a value naming a container may not be folded
    into one: the name would be a bare identifier no connector supplies, ``used_symbols`` would
    report it as a free symbol and ``arglist`` would fail on it, and inlining renames the container
    out from under the expression. The defining assignment therefore stays alive."""
    sdfg = dace.SDFG("container_value_state_test")
    sdfg.add_symbol("aliased", dace.int32)
    sdfg.add_scalar("param", dace.int32)
    sdfg.add_array("out", [4], dace.int32)

    s_entry = sdfg.add_state("entry", is_start_block=True)
    s_use = sdfg.add_state("use")
    sdfg.add_edge(s_entry, s_use, dace.InterstateEdge(assignments={"aliased": "(param + 1)"}))
    t = s_use.add_tasklet("w", {}, {"__o"}, "__o = aliased")
    w = s_use.add_write("out")
    s_use.add_edge(t, "__o", w, None, dace.Memlet("out[0]"))
    sdfg.validate()

    SymbolPropagation().apply_pass(sdfg, {})
    sdfg.validate()
    assert any("aliased" in e.data.assignments for e in sdfg.all_interstate_edges()), (
        "a value reading a container must stay on its interstate edge, not move into the state"
    )
    assert "param" not in t.code.as_string, t.code.as_string

    out = np.zeros(4, dtype=np.int32)
    sdfg(param=np.int32(41), out=out)
    assert out[0] == 42, out


@pytest.mark.parametrize("pass_type", [SymbolPropagation, ConstantPropagation])
def test_a_data_bound_symbol_does_not_reach_a_nested_state(pass_type):
    """A nested SDFG symbol that the parent binds to a container (``{'n': 'idx'}``) is that container once the nested
    SDFG is inlined. A value naming it may not be folded into a state, or the inlined subset would name the container."""
    inner = dace.SDFG("data_bound_inner")
    inner.add_symbol("n", dace.int32)
    inner.add_symbol("t", dace.int32)
    inner.add_array("a", [20], dace.float64)
    inner.add_array("b", [1], dace.float64)
    init = inner.add_state("init", is_start_block=True)
    use = inner.add_state_after(init, "use", assignments={"t": "n"})
    tasklet = use.add_tasklet("copy", {"inp"}, {"out"}, "out = inp")
    read_edge = use.add_edge(use.add_read("a"), None, tasklet, "inp", dace.Memlet("a[t]"))
    use.add_edge(tasklet, "out", use.add_write("b"), None, dace.Memlet("b[0]"))

    sdfg = dace.SDFG("data_bound_outer")
    sdfg.add_scalar("idx", dace.int32)
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state()
    call = state.add_nested_sdfg(inner, {"a"}, {"b"}, {"n": "idx"})
    state.add_edge(state.add_read("A"), None, call, "a", dace.Memlet("A[0:20]"))
    state.add_edge(call, "b", state.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg.validate()

    pass_type().apply_pass(sdfg, {})
    sdfg.validate()
    assert {str(s) for s in read_edge.data.subset.free_symbols} == {"t"}, read_edge.data
    assert any("t" in e.data.assignments for e in inner.all_interstate_edges())

    A = np.arange(20, dtype=np.float64)
    B = np.zeros(1, dtype=np.float64)
    sdfg(A=A, B=B, idx=np.int32(5))
    assert B[0] == 5.0, B


def test_cloudsc_kidia_kfdia_promote_then_propagate():
    """CloudSC subset: scalar arguments ``kidia`` / ``kfdia`` used as the
    inclusive horizontal loop bound ``range(kidia, kfdia + 1)`` across several
    level nests (the ``DO JK=1,KLEV; DO JL=KIDIA,KFDIA`` shape). ``simplify``
    promotes ``kfdia + 1`` to per-nest symbols ``kfdia_plus_1_N = kfdia + 1``.

    ``SymbolPropagation`` runs in ``simplify`` right after the promotion that makes them, and
    folds them straight back into the loop bounds: ``kfdia`` is a non-transient ``Scalar``
    descriptor but is a Fortran ``intent(in)`` argument -- never written anywhere in the SDFG --
    so it is semantically a read-only parameter. The scalar filter only refuses propagation when
    the RHS reads a *mutated* scalar (a scalar with an in-edge into one of its AccessNodes); see
    ``test_scalars`` for the refusal case. This matters for cloudsc, where hundreds of
    ``kfdia_plus_1_N`` aliases survive state fusion and unrolling and every alias pins its iedge
    alive. ``ScalarToSymbolPromotion`` is then an optimisation rather than a correctness
    prerequisite. Value-preserving throughout."""
    klev, klon = dace.symbol("klev"), dace.symbol("klon")

    @dace.program
    def cloudsc_kidia_kfdia(
        pt: dace.float64[klev, klon], ptend: dace.float64[klev, klon], kidia: dace.int32, kfdia: dace.int32
    ):
        for jk in range(klev):
            for jl in range(kidia, kfdia + 1):
                ptend[jk, jl] = pt[jk, jl] * 2.0
        for jk in range(klev):
            for jl in range(kidia, kfdia + 1):
                ptend[jk, jl] = ptend[jk, jl] + 3.0

    def kfdia_plus1_syms(g):
        return {k for e in g.all_interstate_edges() for k in e.data.assignments if k.startswith("kfdia_plus_1")}

    nlev, nlon = 5, 8
    rng = np.random.default_rng(0)
    pt = rng.standard_normal((nlev, nlon))

    def loop_conditions(g):
        return [n.loop_condition.as_string for n, _ in g.all_nodes_recursive() if isinstance(n, LoopRegion)]

    # Reference: no simplification at all, so no promotion and nothing to fold.
    ref = cloudsc_kidia_kfdia.to_sdfg(simplify=False)
    ref_out = np.zeros((nlev, nlon))
    ref(pt=pt.copy(), ptend=ref_out, kidia=0, kfdia=nlon - 1, klev=nlev, klon=nlon)

    # (1) kfdia is a read-only Scalar argument, so the promotion simplify makes is folded back by
    #     the SymbolPropagation that follows it and the dead iedge assignments go with it.
    sdfg = cloudsc_kidia_kfdia.to_sdfg(simplify=True)
    assert isinstance(sdfg.arrays.get("kfdia"), dace.data.Scalar)
    assert not kfdia_plus1_syms(sdfg), "simplify should leave no kfdia_plus_1 alias behind"
    assert any("kfdia" in c for c in loop_conditions(sdfg)), (
        f"the folded bound should read kfdia itself; got {loop_conditions(sdfg)}"
    )
    sdfg.validate()
    out1 = np.zeros((nlev, nlon))
    sdfg(pt=pt.copy(), ptend=out1, kidia=0, kfdia=nlon - 1, klev=nlev, klon=nlon)
    assert np.allclose(out1, ref_out)

    # (2) Promoting the scalar arguments to symbols afterwards leaves the folded bound reading the
    #     symbol, and a second SymbolPropagation keeps it that way.
    sdfg2 = cloudsc_kidia_kfdia.to_sdfg(simplify=True)
    s2s = ScalarToSymbolPromotion()
    s2s.transients_only = False
    promoted = s2s.apply_pass(sdfg2, {})
    assert promoted and {"kidia", "kfdia"} <= promoted, f"expected kidia/kfdia promoted, got {promoted}"
    assert "kfdia" in sdfg2.symbols and "kfdia" not in sdfg2.arrays

    SymbolPropagation().apply_pass(sdfg2, {})
    assert not kfdia_plus1_syms(sdfg2), "promotion must not resurrect the aliases"
    assert any("kfdia" in c for c in loop_conditions(sdfg2)), loop_conditions(sdfg2)
    sdfg2.validate()

    # Value-preserving (kidia/kfdia are now symbols).
    out2 = np.zeros((nlev, nlon))
    sdfg2(pt=pt.copy(), ptend=out2, kidia=0, kfdia=nlon - 1, klev=nlev, klon=nlon)
    assert np.allclose(out2, ref_out)
    assert np.allclose(out2, pt * 2.0 + 3.0)


SP_N = dace.symbol("SP_N")


@dace.program
def carried_index_kernel(a: dace.float64[SP_N], b: dace.float64[SP_N], c: dace.float64[SP_N], d: dace.float64[SP_N]):
    j = -1
    for i in range(SP_N // 2):
        k = j + 1
        a[i] = b[k] - d[i]
        j = k + 1
        b[k] = a[i] + c[k]


def test_carried_index_symbol_not_propagated_stale():
    """Reproducer (TSVC s128): a loop-carried index ``k = j + 1`` must not be
    propagated into a downstream block as ``j + 1`` once the loop has reassigned
    ``j = k + 1``. There the live ``j`` is two ahead, so the stale expression is an
    off-by-two on ``b[k]`` / ``c[k]``. SymbolPropagation must keep ``k`` live; this
    checks the propagated SDFG still matches the un-propagated reference."""
    import copy

    n = 64
    rng = np.random.default_rng(0)
    base = {name: rng.random(n) for name in "abcd"}

    ref = carried_index_kernel.to_sdfg(simplify=True)
    cand = copy.deepcopy(ref)
    SymbolPropagation().apply_pass(cand, {})
    cand.validate()

    ra = {name: arr.copy() for name, arr in base.items()}
    ref(**ra, SP_N=n)
    ca = {name: arr.copy() for name, arr in base.items()}
    cand(**ca, SP_N=n)
    for name in "abcd":
        assert np.allclose(ra[name], ca[name]), f"{name}: SymbolPropagation changed the result"


def test_dead_iedge_assignment_eliminated_after_substitution():
    """A bound-symbol shorthand iedge assignment (``k_plus_1 = klev + 1``) survived
    symbol_propagation: its uses got substituted to ``klev + 1`` but the defining
    assignment was left in place. The fix sweeps such dead assignments to a fixed
    point at the end of the pass; nothing references ``k_plus_1`` after the
    substitution, so the iedge ends with an empty ``assignments`` dict.
    """
    sdfg = dace.SDFG("dead_iedge_repro")
    sdfg.add_array("out", [16], dace.float64)
    sdfg.add_symbol("klev", dace.int32)
    s1 = sdfg.add_state("s1", is_start_block=True)
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s1, s2, dace.InterstateEdge(assignments={"k_plus_1": "(klev + 1)"}))

    t = s2.add_tasklet("t", {}, {"_o"}, "_o = 1.0")
    w = s2.add_write("out")
    s2.add_edge(t, "_o", w, None, dace.Memlet(data="out", subset="k_plus_1"))
    sdfg.validate()

    res = SymbolPropagation().apply_pass(sdfg, {})
    assert res == {"k_plus_1"}, f"expected k_plus_1 to be reported propagated; got {res}"

    surviving = [(lhs, rhs) for e in sdfg.all_interstate_edges() for lhs, rhs in e.data.assignments.items()]
    assert surviving == [], f"dead k_plus_1 assignment must be eliminated; got {surviving}"

    # The substitution must reach the memlet: the write to s2's ``out`` now indexes
    # ``klev + 1`` directly, not via the shorthand symbol.
    seen = []
    for st in sdfg.states():
        seen.extend(str(e.data.subset) for e in st.edges() if e.data is not None and e.data.data == "out")
    assert "klev + 1" in seen, f"expected memlet subset to be substituted to klev+1; got {seen}"


def test_dead_iedge_chain_unravels_to_fixed_point():
    """Chained shorthands (``a = klev + 1; b = a; c = b``) must all be eliminated
    once their uses are substituted -- the cleanup sweep iterates to a fixed point."""
    sdfg = dace.SDFG("chain_repro")
    sdfg.add_array("out", [16], dace.float64)
    sdfg.add_symbol("klev", dace.int32)
    s1 = sdfg.add_state("s1", is_start_block=True)
    s2 = sdfg.add_state("s2")
    s3 = sdfg.add_state("s3")
    s4 = sdfg.add_state("s4")
    sdfg.add_edge(s1, s2, dace.InterstateEdge(assignments={"a": "(klev + 1)"}))
    sdfg.add_edge(s2, s3, dace.InterstateEdge(assignments={"b": "a"}))
    sdfg.add_edge(s3, s4, dace.InterstateEdge(assignments={"c": "b"}))

    t = s4.add_tasklet("t", {}, {"_o"}, "_o = 2.0")
    w = s4.add_write("out")
    s4.add_edge(t, "_o", w, None, dace.Memlet(data="out", subset="c"))
    sdfg.validate()

    SymbolPropagation().apply_pass(sdfg, {})

    surviving = [(lhs, rhs) for e in sdfg.all_interstate_edges() for lhs, rhs in e.data.assignments.items()]
    assert surviving == [], f"every link of the dead chain must be eliminated; got {surviving}"


def test_dead_iedge_with_array_shape_substituted_into_descriptor():
    """A symbol referenced *only* by an array descriptor's shape (cloudsc's
    ``[0:kfdia_plus_1, 0:klon]`` pattern) used to keep the defining iedge alive
    because the IR-level ``replace_dict`` does not reach into descriptors. The
    fix substitutes the symbol into descriptors as a final step before
    elimination, so the array shape becomes ``kfdia + 1`` directly and the
    iedge drops."""
    sdfg = dace.SDFG("array_shape_repro")
    sdfg.add_symbol("klev", dace.int32)
    sdfg.add_symbol("k_plus_1", dace.int32)
    sdfg.add_array("out", ["k_plus_1"], dace.float64)
    s1 = sdfg.add_state("s1", is_start_block=True)
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s1, s2, dace.InterstateEdge(assignments={"k_plus_1": "(klev + 1)"}))

    t = s2.add_tasklet("t", {}, {"_o"}, "_o = 3.0")
    w = s2.add_write("out")
    s2.add_edge(t, "_o", w, None, dace.Memlet(data="out", subset="0"))
    sdfg.validate()

    SymbolPropagation().apply_pass(sdfg, {})

    surviving = [(lhs, rhs) for e in sdfg.all_interstate_edges() for lhs, rhs in e.data.assignments.items()]
    assert surviving == [], (
        f"k_plus_1 should have been substituted into the array shape and the binding dropped; got {surviving}"
    )
    shape_str = ", ".join(str(s) for s in sdfg.arrays["out"].shape)
    assert "klev" in shape_str and "k_plus_1" not in shape_str, (
        f"array shape must read klev + 1 directly; got {shape_str}"
    )
    assert "k_plus_1" not in sdfg.symbols, "declaration of k_plus_1 should be removed with its binding"


def test_resolve_renders_operator_functions():
    """A propagated value must be rendered with the DaCe printer, not sympy ``str``.

    The operator-backed functions (``a & b`` parses to ``__bitwise_and(a, b)`` etc.)
    print as their sympy class name under ``str`` -- ``__right_shift(__bitwise_and(
    255, b), 1)`` -- which is neither valid Python (the codeblock language) nor valid
    C++, and crashes codegen when such a value is substituted into a branch condition
    (the crc16 canon failure). ``resolve_value`` must emit the operator spelling instead.
    """
    from dace.transformation.passes.symbol_propagation import resolve_value

    out = resolve_value("y >> 1", {"y": "255 & b"})
    assert "__right_shift" not in out and "__bitwise_and" not in out, (
        f"operator functions leaked their sympy class names: {out}"
    )
    assert ">>" in out and "&" in out, f"expected operator spelling, got {out}"
    # Round-trips back through the symbolic parser (valid Python/C++ expression).
    assert {str(s) for s in dace.symbolic.pystr_to_symbolic(out).free_symbols} == {"b"}


def test_a_loop_varying_binding_does_not_reach_descriptor_shapes():
    """``replace_dict`` rewrites descriptor shapes too, and those live at SDFG scope: propagating
    ``K = i + 1`` would size a transient by the loop variable and allocate it outside the loop."""
    sdfg = dace.SDFG("symprop_loop_varying_shape")
    sdfg.add_array("a", (32,), dace.float64)
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_transient("tmp", ("K",), dace.float64)

    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1", sdfg=sdfg)
    sdfg.add_node(loop, is_start_block=True)
    first = loop.add_state("first", is_start_block=True)
    second = loop.add_state("second")
    loop.add_edge(first, second, dace.InterstateEdge(assignments={"K": "i + 1"}))
    second.add_mapped_tasklet("write", {"j": "0:K"}, {}, "o = 1.0", {"o": dace.Memlet("tmp[j]")}, external_edges=True)
    sdfg.validate()

    SymbolPropagation().apply_pass(sdfg, {})
    assert [str(s) for s in sdfg.arrays["tmp"].shape] == ["K"]


def test_loop_variable_is_never_substituted_into_its_own_meta_code():
    """``replace_meta_accesses`` rewrites the init and update statements whole, LHS included, so a
    value carried in for the iteration variable spells the update ``(- 1) = ((- 1) + 1)``."""
    sdfg = dace.SDFG("symprop_loop_variable")
    sdfg.add_array("a", (8,), dace.float64)

    entry = sdfg.add_state("entry", is_start_block=True)
    loop = LoopRegion("loop", "i < 8", "i", "i = 0", "i = i + 1", sdfg=sdfg)
    sdfg.add_node(loop)
    sdfg.add_edge(entry, loop, dace.InterstateEdge(assignments={"i": "-1"}))
    body = loop.add_state("body", is_start_block=True)
    body.add_mapped_tasklet("w", {"j": "0:8"}, {}, "o = 1.0", {"o": dace.Memlet("a[j]")}, external_edges=True)
    sdfg.validate()

    SymbolPropagation().apply_pass(sdfg, {})

    assert loop.loop_variable == "i", f"the iteration variable was renamed to {loop.loop_variable}"
    assert loop.init_statement.as_string == "i = 0", loop.init_statement.as_string
    assert loop.update_statement.as_string == "i = (i + 1)", loop.update_statement.as_string
    sdfg.validate()


def test_propagated_value_keeps_its_python_call_spelling():
    """A value resolved through sympy comes back with sympy's names -- ``abs(z)`` as ``Abs(z)`` --
    which neither the codeblock language nor C++ has."""
    sdfg = dace.SDFG("symprop_call_spelling")
    sdfg.add_array("a", (8,), dace.float64)
    sdfg.add_symbol("z", dace.float64)
    sdfg.add_symbol("mag", dace.float64)

    entry = sdfg.add_state("entry", is_start_block=True)
    branch = ConditionalBlock("branch", sdfg=sdfg)
    sdfg.add_node(branch)
    sdfg.add_edge(entry, branch, dace.InterstateEdge(assignments={"mag": "abs(z)"}))
    body = ControlFlowRegion("body", sdfg=sdfg)
    branch.add_branch(CodeBlock("mag < 1.0"), body)
    taken = body.add_state("taken", is_start_block=True)
    taken.add_mapped_tasklet("w", {"j": "0:8"}, {}, "o = 1.0", {"o": dace.Memlet("a[j]")}, external_edges=True)
    sdfg.validate()

    SymbolPropagation().apply_pass(sdfg, {})

    condition = branch.branches[0][0].as_string
    assert "Abs" not in condition, f"sympy name leaked into the branch condition: {condition}"
    assert "abs(z)" in condition, condition
    sdfg.validate()


def test_resolve_bindings_recovers_a_loop_variable_relation_without_touching_the_sdfg():
    """``SymbolPropagation`` deliberately leaves ``__sym = i * inc`` in the graph -- substituting a
    loop-variable RHS through ``replace_dict`` would size descriptors by it. A structural matcher
    asking ``coeff(i)`` about the opaque symbol therefore reads 0, i.e. "loop-invariant", which is
    how a scatter gets mistaken for one. :func:`resolve_bindings` answers the relation as a QUERY:
    the expression comes back related to ``i``, and the SDFG is byte-identical afterwards."""
    N = dace.symbol("N")
    sdfg = dace.SDFG("resolve_bindings")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_symbol("inc", dace.int64)
    sdfg.add_symbol("__sym_idx", dace.int64)

    loop = LoopRegion("L", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    first = loop.add_state("first", is_start_block=True)
    body = loop.add_state("body")
    loop.add_edge(first, body, dace.InterstateEdge(assignments={"__sym_idx": "i * inc"}))
    tasklet = body.add_tasklet("w", {}, {"o"}, "o = 1.0")
    body.add_edge(tasklet, "o", body.add_write("a"), None, dace.Memlet("a[__sym_idx]"))
    sdfg.validate()

    before = sdfg.to_json()
    i, inc = dace.symbolic.symbol("i"), dace.symbolic.symbol("inc")
    opaque = dace.symbolic.pystr_to_symbolic("__sym_idx")
    assert opaque.coeff(i) == 0, 'the opaque symbol must be the "loop-invariant"-looking case'

    assert consistent_bindings(sdfg)["__sym_idx"] == "i * inc"
    resolved = resolve_bindings(opaque, sdfg)
    assert resolved.coeff(i) == inc, resolved
    assert sdfg.to_json() == before, "resolve_bindings must not mutate the SDFG"


def test_resolve_bindings_leaves_a_data_dependent_index_opaque():
    """A binding that is a bare data read (``bsym = b_scal``) has no compile-time value; expanding
    it would put a container name in the answer. It must stay opaque, so a caller sees an
    unresolved symbol and can fail closed instead of reading it as loop-invariant."""
    sdfg = dace.SDFG("resolve_bindings_data")
    sdfg.add_array("hist", [16], dace.float64)
    sdfg.add_scalar("b_scal", dace.int64, transient=True)
    sdfg.add_symbol("bsym", dace.int64)

    first = sdfg.add_state("first", is_start_block=True)
    body = sdfg.add_state("body")
    sdfg.add_edge(first, body, dace.InterstateEdge(assignments={"bsym": "b_scal"}))

    opaque = dace.symbolic.pystr_to_symbolic("bsym")
    assert resolve_bindings(opaque, sdfg) == opaque


def test_resolve_bindings_expands_data_reads_only_when_asked():
    """The frontend mints a FRESH symbol per use of the same read: a branch condition on
    ``idx[i] * idx[i - 1]`` and the subscript it guards get four names for two values. A solver
    handed those four sees four unrelated variables and can prove nothing about the guard, so
    ``expand_data_reads`` puts both back in terms of the container -- and, in doing so, back in
    terms of the loop variable, which is what makes the two iterations distinguishable.

    Default-off is the other half of the contract: a structural matcher that expanded a bare data
    read would only swap a symbol for a container name and then read it as loop-invariant."""
    N = dace.symbol("N")
    sdfg = dace.SDFG("resolve_bindings_expand")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("idx", [N], dace.int64)
    for name in ("p_cond", "q_cond", "p_read", "q_read"):
        sdfg.add_symbol(name, dace.int64)

    loop = LoopRegion("L", "i < N", "i", "i = 1", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    first = loop.add_state("first", is_start_block=True)
    mid = loop.add_state("mid")
    body = loop.add_state("body")
    loop.add_edge(first, mid, dace.InterstateEdge(assignments={"p_cond": "idx[i]", "q_cond": "idx[i - 1]"}))
    loop.add_edge(mid, body, dace.InterstateEdge(assignments={"p_read": "idx[i]", "q_read": "idx[i - 1]"}))
    tasklet = body.add_tasklet("w", {}, {"o"}, "o = 1.0")
    body.add_edge(tasklet, "o", body.add_write("a"), None, dace.Memlet("a[p_read * q_read]"))
    sdfg.validate()

    before = sdfg.to_json()
    guard = dace.symbolic.pystr_to_symbolic("p_cond * q_cond > i")
    read = dace.symbolic.pystr_to_symbolic("p_read * q_read")
    assert not (read.free_symbols & guard.free_symbols), "the premise: nothing links the two spellings"

    assert resolve_bindings(read, sdfg) == read, "a bare data read must stay opaque by default"

    expanded_read = resolve_bindings(read, sdfg, expand_data_reads=True)
    expanded_guard = resolve_bindings(guard, sdfg, expand_data_reads=True)
    assert expanded_read != read, "expansion must actually replace the promoted symbols"
    assert {str(s) for s in expanded_read.free_symbols} == {"i"}, expanded_read
    assert expanded_guard.args[0] == expanded_read, (expanded_guard, expanded_read)
    assert sdfg.to_json() == before, "resolve_bindings must not mutate the SDFG"


def test_an_assignment_read_only_through_an_attribute_inside_a_loop_is_kept():
    """``x.real`` on a loop-body edge is the only read of ``x``, and the RHS parser does not model it.
    Disagreeing branches keep ``x`` from being substituted, so dropping its bindings would leave the
    read naming nothing."""
    sdfg = dace.SDFG("symprop_attribute_read_in_loop")
    sdfg.add_symbol("flag", dace.int32)
    sdfg.add_symbol("x", dace.int32)
    sdfg.add_symbol("y", dace.int32)

    entry = sdfg.add_state("entry", is_start_block=True)
    pick = ConditionalBlock("pick", sdfg=sdfg)
    sdfg.add_node(pick)
    sdfg.add_edge(entry, pick, dace.InterstateEdge())
    for label, value, condition in (("then", "1", CodeBlock("flag > 0")), ("otherwise", "2", None)):
        region = ControlFlowRegion(label, sdfg=sdfg)
        pick.add_branch(condition, region)
        first = region.add_state(f"{label}_first", is_start_block=True)
        second = region.add_state(f"{label}_second")
        region.add_edge(first, second, dace.InterstateEdge(assignments={"x": value}))

    loop = LoopRegion("loop", "i < y", "i", "i = 0", "i = i + 1", sdfg=sdfg)
    sdfg.add_node(loop)
    sdfg.add_edge(pick, loop, dace.InterstateEdge())
    body_first = loop.add_state("body_first", is_start_block=True)
    body_second = loop.add_state("body_second")
    loop.add_edge(body_first, body_second, dace.InterstateEdge(assignments={"y": "x.real"}))

    SymbolPropagation().apply_pass(sdfg, {})

    bound = sorted((lhs, rhs) for e in sdfg.all_interstate_edges() for lhs, rhs in e.data.assignments.items())
    assert bound == [("x", "1"), ("x", "2"), ("y", "x.real")], bound
    assert "x" in sdfg.symbols


def test_propagation_keeps_a_uint32_symbol_at_one_dtype_in_every_memlet():
    """SpMV's ``start``/``stop`` are uint32 scalars used as slice bounds. Propagating the alias chain
    ``start = start_0`` into the memlets must reuse the declared uint32 symbol, not parse the name again as a
    default-int one (a memlet holding both fails validation)."""
    M, nnz = dace.symbol("M", dace.int64), dace.symbol("nnz", dace.int64)

    @dace.program
    def spmv_like(A_indices: dace.uint32[nnz], A_indptr: dace.uint32[M + 1], out: dace.int64[M]):
        for i in range(M):
            start = dace.define_local_scalar(dace.uint32)
            stop = dace.define_local_scalar(dace.uint32)
            start = A_indptr[i]
            stop = A_indptr[i + 1]
            out[i] = np.sum(A_indices[start:stop])

    sdfg = spmv_like.to_sdfg(simplify=True)
    declared = {name: dtype for nested in sdfg.all_sdfgs_recursive() for name, dtype in nested.symbols.items()}
    bounds = [name for name in declared if name.startswith(("start", "stop"))]
    assert bounds, "simplify no longer promotes the scalars, so this test asserts nothing"
    seen = 0
    for nested in sdfg.all_sdfgs_recursive():
        for state in nested.states():
            for edge in state.edges():
                if edge.data.subset is None:
                    continue
                for rng in edge.data.subset.ranges:
                    for sym in {a for bound in rng for a in bound.atoms(dace.symbol)}:
                        if sym.name in bounds:
                            seen += 1
                            # A symbol is its name; its type is the declaration the memlet's SDFG holds
                            assert declared[sym.name] in dace.dtypes.INTEGER_TYPES, (edge.data, sym.name)
    assert seen, "no memlet mentions a promoted symbol, so this test asserts nothing"


def test_nested_sdfg_mapping_keeps_matching_the_connected_shape():
    """``m`` takes a different value before each call, so the shape of ``A`` keeps ``m``; each call's
    symbol mapping must keep it too, or the nested descriptor no longer equals the connected one."""
    inner = dace.SDFG("inner")
    inner.add_symbol("m", dace.int64)
    inner.add_array("a", ["m"], dace.float64)
    inner.add_array("b", [1], dace.float64)
    body = inner.add_state()
    t = body.add_tasklet("t", {"x"}, {"y"}, "y = x")
    body.add_edge(body.add_read("a"), None, t, "x", dace.Memlet("a[0]"))
    body.add_edge(t, "y", body.add_write("b"), None, dace.Memlet("b[0]"))

    sdfg = dace.SDFG("nested_mapping_keeps_shape")
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_symbol("m", dace.int64)
    sdfg.add_array("A", ["m"], dace.float64, transient=True)
    sdfg.add_array("B", [1], dace.float64)
    prev = sdfg.add_state("init")
    calls = []
    for i, size in enumerate(["n", "n + 1"]):
        state = sdfg.add_state_after(prev, f"call{i}", assignments={"m": size})
        call = state.add_nested_sdfg(copy.deepcopy(inner), {"a"}, {"b"}, {"m": "m"})
        state.add_edge(state.add_read("A"), None, call, "a", dace.Memlet("A[0:m]"))
        state.add_edge(call, "b", state.add_write("B"), None, dace.Memlet("B[0]"))
        calls.append(call)
        prev = state
    sdfg.validate()

    SymbolPropagation().apply_pass(sdfg, {})

    assert [str(c.symbol_mapping["m"]) for c in calls] == ["m", "m"]
    sdfg.validate()


def test_a_value_folded_into_a_shape_reaches_the_mapping_of_the_nested_sdfg():
    """huffman_decode: the shape took the value of the block count, and the nested SDFG that is given the array kept the
    symbol."""
    inner = dace.SDFG("inner")
    inner.add_symbol("m", dace.int64)
    inner.add_array("a", ["m"], dace.float64)
    body = inner.add_state()
    body.add_mapped_tasklet("t", {"i": "0:m"}, {}, "y = i", {"y": dace.Memlet("a[i]")}, external_edges=True)

    sdfg = dace.SDFG("value_in_shape_and_mapping")
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_symbol("m", dace.int64)
    sdfg.add_array("A", ["m"], dace.float64, transient=True)
    sdfg.add_array("B", ["n"], dace.float64)
    call_state = sdfg.add_state_after(sdfg.add_state("init"), "call", assignments={"m": "(n if (n >= 4) else 1)"})
    call = call_state.add_nested_sdfg(inner, {}, {"a"}, {"m": "m"})
    whole = call_state.add_access("A")
    call_state.add_edge(call, "a", whole, None, dace.Memlet("A[0:m]"))
    call_state.add_edge(whole, None, call_state.add_write("B"), None, dace.Memlet("A[0:m] -> [0:m]"))
    sdfg.validate()

    SymbolPropagation().apply_pass(sdfg, {})

    assert "m" not in {str(s) for s in sdfg.arrays["A"].free_symbols}
    sdfg.validate()


def test_a_value_naming_a_symbol_the_loop_rebinds_does_not_cross_the_loop():
    sdfg = dace.SDFG("value_across_rebinding_loop")
    sdfg.add_array("out", [2], dace.int64)
    sdfg.add_symbol("s", dace.int64)
    sdfg.add_symbol("j", dace.int64)
    start = sdfg.add_state("start", is_start_block=True)
    loop = LoopRegion("loop", "i < 3", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    head = loop.add_state("head", is_start_block=True)
    body = loop.add_state("body")
    loop.add_edge(head, body, dace.InterstateEdge(assignments={"j": "j + 1"}))
    after = sdfg.add_state("after")
    tasklet = after.add_tasklet("read", {}, {"o"}, "o = s")
    after.add_edge(tasklet, "o", after.add_write("out"), None, dace.Memlet("out[0]"))
    sdfg.add_edge(start, loop, dace.InterstateEdge(assignments={"s": "j"}))
    sdfg.add_edge(loop, after, dace.InterstateEdge())

    for propagate in (SymbolPropagation, ConstantPropagation):
        propagate().apply_pass(sdfg, {})
        assert tasklet.code.as_string.strip() == "o = s"


def test_a_descriptor_never_takes_a_value_naming_a_rebound_symbol():
    sdfg = dace.SDFG("descriptor_of_rebound_value")
    sdfg.add_array("out", [2], dace.int64)
    sdfg.add_symbol("s", dace.int64)
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_transient("tmp", ["s"], dace.int64)
    first = sdfg.add_state("first", is_start_block=True)
    second = sdfg.add_state("second")
    third = sdfg.add_state("third")
    tasklet = third.add_tasklet("read", {}, {"o"}, "o = s")
    third.add_edge(tasklet, "o", third.add_write("out"), None, dace.Memlet("out[0]"))
    sdfg.add_edge(first, second, dace.InterstateEdge(assignments={"s": "k"}))
    sdfg.add_edge(second, third, dace.InterstateEdge(assignments={"k": "k + 1"}))

    SymbolPropagation().apply_pass(sdfg, {})

    assert str(sdfg.arrays["tmp"].shape[0]) == "s"


def test_a_value_naming_a_map_parameter_stays_out_of_that_map():
    for propagate in (SymbolPropagation, ConstantPropagation):
        sdfg = dace.SDFG(f"value_captured_by_map_{propagate.__name__}")
        sdfg.add_array("A", [8], dace.int64)
        sdfg.add_array("B", [8], dace.int64)
        sdfg.add_symbol("s", dace.int64)
        sdfg.add_symbol("k", dace.int64)
        start = sdfg.add_state("start", is_start_block=True)
        body = sdfg.add_state("body")
        sdfg.add_edge(start, body, dace.InterstateEdge(assignments={"s": "k"}))
        entry, exit_node = body.add_map("map", {"k": "0:4"})
        tasklet = body.add_tasklet("copy", {"i"}, {"o"}, "o = i")
        body.add_memlet_path(body.add_read("A"), entry, tasklet, dst_conn="i", memlet=dace.Memlet("A[s]"))
        body.add_memlet_path(tasklet, exit_node, body.add_write("B"), src_conn="o", memlet=dace.Memlet("B[k]"))

        propagate().apply_pass(sdfg, {})

        assert body.in_edges(tasklet)[0].data.subset == dace.subsets.Range.from_string("s")


def test_a_substitution_into_a_descriptor_is_reported():
    sdfg = dace.SDFG("descriptor_substitution_reported")
    sdfg.add_symbol("klev", dace.int32)
    sdfg.add_symbol("n", dace.int32)
    sdfg.add_array("out", ["n"], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    second = sdfg.add_state("second")
    second.add_edge(
        second.add_tasklet("t", {}, {"o"}, "o = n"), "o", second.add_write("out"), None, dace.Memlet("out[0]")
    )
    sdfg.add_edge(first, second, dace.InterstateEdge(assignments={"n": "klev + 1"}))
    sdfg.arrays["out"].transient = True

    assert SymbolPropagation().apply_pass(sdfg, {}) is not None


@pytest.mark.parametrize("propagation, value", [(SymbolPropagation, "n + 1"), (ConstantPropagation, "4")])
def test_a_connector_shape_keeps_the_symbol_the_nested_body_binds(propagation, value):
    """The body binds ``ext`` to a value and the parent's container is sized by its own ``ext``, so the connector must
    keep describing that container: substituting the binding would leave a window of it."""
    inner = dace.SDFG("inner_binds_extent")
    inner.add_symbol("n", dace.int64)
    inner.add_symbol("ext", dace.int64)
    inner.add_array("a", ["ext"], dace.float64)
    inner.add_array("b", [1], dace.float64)
    first = inner.add_state("first", is_start_block=True)
    body = inner.add_state("body")
    inner.add_edge(first, body, dace.InterstateEdge(assignments={"ext": value}))
    t = body.add_tasklet("t", {"x"}, {"y"}, "y = x")
    body.add_edge(body.add_read("a"), None, t, "x", dace.Memlet("a[0]"))
    body.add_edge(t, "y", body.add_write("b"), None, dace.Memlet("b[0]"))

    sdfg = dace.SDFG("parent_sized_by_its_own_extent")
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_symbol("ext", dace.int64)
    sdfg.add_array("A", ["ext"], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state()
    call = state.add_nested_sdfg(inner, {"a"}, {"b"}, {"n": "n", "ext": "ext"})
    state.add_edge(state.add_read("A"), None, call, "a", dace.Memlet("A[0:ext]"))
    state.add_edge(call, "b", state.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg.validate()
    assert windowed_connectors(inner) == {}

    propagation().apply_pass(sdfg, {})

    assert windowed_connectors(inner) == {}, "the connector no longer describes the container it is wired to"
    assert inner.arrays["a"].shape == sdfg.arrays["A"].shape
    sdfg.validate()


def lane_alias_sdfg(local: bool = False) -> dace.SDFG:
    """``map p { nested { q = p; B[q] = 2 * A[q] } }``: the alias an inlined one-iteration map leaves (velocity's lane
    maps), propagated while it stands, so the nest's connector memlets cover all of ``A`` and ``B``. ``local`` makes it
    ``k = idx[p]; q = k`` with the connector memlets written by hand: the alias then names a value only the nest
    knows (scatter_reduction_wcr_refuse_test's view self-reference)."""
    body = dace.SDFG("lane_body")
    for name in ("p", "q", "k", "N"):
        body.add_symbol(name, dace.int64)
    for name in ("A", "B", "idx"):
        body.add_array(name, ["N"], dace.int64 if name == "idx" else dace.float64)
    head = body.add_state("head", is_start_block=True)
    alias = body.add_state_after(head, "alias", assignments={"k": "idx[p]"})
    work = body.add_state_after(alias, "work", assignments={"q": "k" if local else "p"})
    double = work.add_tasklet("double", {"a"}, {"b"}, "b = 2 * a")
    work.add_edge(work.add_read("A"), None, double, "a", dace.Memlet("A[q]"))
    work.add_edge(double, "b", work.add_write("B"), None, dace.Memlet("B[q]"))

    sdfg = dace.SDFG("lane_alias")
    sdfg.add_symbol("N", dace.int64)
    for name in ("A", "B", "idx"):
        sdfg.add_array(name, ["N"], dace.int64 if name == "idx" else dace.float64)
    state = sdfg.add_state("main")
    entry, exit_node = state.add_map("lanes", {"p": "0:N"})
    nest = state.add_nested_sdfg(body, {"A", "idx"}, {"B"}, symbol_mapping={"p": "p", "N": "N"})
    for name in ("A", "idx"):
        state.add_memlet_path(state.add_read(name), entry, nest, dst_conn=name, memlet=dace.Memlet(f"{name}[0:N]"))
    state.add_memlet_path(nest, exit_node, state.add_write("B"), src_conn="B", memlet=dace.Memlet("B[0:N]"))
    if not local:
        dace.sdfg.propagation.propagate_memlets_sdfg(sdfg)
    return sdfg


def nest_memlets(sdfg: dace.SDFG) -> dict[str, str]:
    ((nest, state),) = [(n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG)]
    return {e.data.data: str(e.data) for e in state.all_edges(nest)}


def test_a_nest_rewritten_off_its_own_alias_narrows_its_connector_memlets():
    """Once the nest reads ``A[p]`` and writes ``B[p]``, its connector memlets say so: left whole, every consumer
    reading them saw a lane writing all of ``B`` (velocity_tendencies GPU: four level maps were refused the
    demotion that launches their planes, and ran ``nlev`` threads over whole planes, 97% of its device time)."""
    sdfg = lane_alias_sdfg()
    assert nest_memlets(sdfg) == {"A": "A(dyn) [0:N]", "idx": "idx[p]", "B": "B(dyn) [0:N]"}

    SymbolPropagation().apply_pass(sdfg, {})

    assert nest_memlets(sdfg) == {"A": "A[p]", "idx": "idx[p]", "B": "B[p]"}
    A = np.random.default_rng(0).random(8)
    B = np.zeros(8)
    sdfg(A=A, B=B, idx=np.zeros(8, dtype=np.int64), N=8)
    assert np.array_equal(B, 2 * A)


def test_a_nest_rewritten_onto_a_name_of_its_own_keeps_its_connector_memlets():
    """``q = k`` with ``k`` read from data inside the nest: the subsets still name a symbol only the nest knows, so its
    connector memlets stay as written; a propagation would widen them to dynamic whole-container memlets."""
    sdfg = lane_alias_sdfg(local=True)
    before = nest_memlets(sdfg)

    SymbolPropagation().apply_pass(sdfg, {})

    assert nest_memlets(sdfg) == before


def test_loop_variable_with_post_loop_assignment_keeps_descriptor_shape():
    """A LoopRegion binds its loop variable over every iteration; a post-loop interstate edge recording the exit value
    (``k = N``) does not make ``k`` single-valued, so ``SymbolPropagation`` must not rewrite a descriptor shaped
    ``(M - k,)`` to ``(M - N,)`` (householder_qr heap overflow)."""
    M, N, k = dace.symbol("M"), dace.symbol("N"), dace.symbol("k")
    sdfg = dace.SDFG("loop_var_post_exit_symprop")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [M, N], dace.float64)
    sdfg.add_array("out", [M], dace.float64)
    sdfg.add_transient("col", [M - k], dace.float64)

    loop = LoopRegion("L", "k < N", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    body.add_mapped_tasklet(
        "copy_col",
        {"i": "0:M - k"},
        {"inp": dace.Memlet("A[i + k, k]")},
        "res = inp",
        {"res": dace.Memlet("col[i]")},
        external_edges=True,
    )
    body.add_mapped_tasklet(
        "use_col",
        {"i": "0:M - k"},
        {"inp": dace.Memlet("col[i]")},
        "res = inp",
        {"res": dace.Memlet("out[i + k]")},
        external_edges=True,
    )
    after = sdfg.add_state("after")
    sdfg.add_edge(loop, after, dace.InterstateEdge(assignments={"k": "(N)"}))
    sdfg.validate()

    assert consistent_bindings(sdfg).get("k") is None
    SymbolPropagation().apply_pass(sdfg, {})
    assert sdfg.arrays["col"].shape == (M - k,)
    sdfg.validate()


def test_loop_variable_with_constant_post_loop_assignment_keeps_descriptor_shape():
    """Companion check for ``ConstantPropagation``: a constant post-loop assignment ``k = 4`` after a ``LoopRegion``
    with loop variable ``k`` must not rewrite a descriptor shaped ``(M - k,)`` to ``(M - 4,)``."""
    M, k = dace.symbol("M"), dace.symbol("k")
    sdfg = dace.SDFG("loop_var_post_exit_constprop")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("A", [M, 4], dace.float64)
    sdfg.add_array("out", [M], dace.float64)
    sdfg.add_transient("col", [M - k], dace.float64)

    loop = LoopRegion("L", "k < 4", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    body.add_mapped_tasklet(
        "copy_col",
        {"i": "0:M - k"},
        {"inp": dace.Memlet("A[i + k, k]")},
        "res = inp",
        {"res": dace.Memlet("col[i]")},
        external_edges=True,
    )
    body.add_mapped_tasklet(
        "use_col",
        {"i": "0:M - k"},
        {"inp": dace.Memlet("col[i]")},
        "res = inp",
        {"res": dace.Memlet("out[i + k]")},
        external_edges=True,
    )
    after = sdfg.add_state("after")
    sdfg.add_edge(loop, after, dace.InterstateEdge(assignments={"k": "4"}))
    sdfg.validate()

    ConstantPropagation().apply_pass(sdfg, {})
    assert sdfg.arrays["col"].shape == (M - k,)
    sdfg.validate()


def test_an_element_of_a_constant_table_is_propagated():
    """An unrolled loop over an index table (ICON graupel) stores and reads ``buf[k]`` with ``k`` from the table: only
    the numbers show that each iteration reads what it stored."""
    sdfg = dace.SDFG("constant_table_element")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_transient("buf", [3], dace.float64)
    sdfg.add_constant("table", np.array([2, 0, 1], dtype=np.int32))
    sdfg.add_symbol("k", dace.int32)
    loop = LoopRegion("loop", "i < 8", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    before = loop.add_state(is_start_block=True)
    for position in range(3):
        store = loop.add_state(f"store_{position}")
        loop.add_edge(before, store, dace.InterstateEdge(assignments={"k": f"table[{position}]"}))
        fill = store.add_tasklet("fill", {}, {"o": None}, f"o = {position + 1}")
        store.add_edge(fill, "o", store.add_write("buf"), None, dace.Memlet("buf[k]"))
        before = store
    total = loop.add_state_after(before, "total")
    add = total.add_tasklet("add", {"a": None, "b": None, "c": None}, {"o": None}, "o = a + 10 * b + 100 * c")
    buf = total.add_read("buf")
    for index, connector in enumerate(("a", "b", "c")):
        total.add_edge(buf, None, add, connector, dace.Memlet(f"buf[{index}]"))
    total.add_edge(add, "o", total.add_write("A"), None, dace.Memlet("A[i]"))

    assert SymbolPropagation().apply_pass(sdfg, {}) is not None
    ConstantPropagation().apply_pass(sdfg, {})
    assert sdfg.apply_transformations_repeated(LoopToMap) == 1

    result = np.zeros(8)
    sdfg(A=result)
    np.testing.assert_array_equal(result, 2 + 10 * 3 + 100 * 1)


# Reproducer (never remove): propagation replaced a converting assignment by its right-hand side (canonicalize review)
@pytest.mark.parametrize("propagation", [SymbolPropagation, ConstantPropagation])
@pytest.mark.parametrize(
    "dtype, value, expected", [(dace.int32, "h", 2.0), (dace.int32, "2.5", 2.0), (dace.int8, "300", 44.0)]
)
def test_a_converting_assignment_is_not_propagated(propagation, dtype, value, expected):
    sdfg = dace.SDFG("converting_assignment")
    sdfg.add_symbol("h", dace.float64)
    sdfg.add_symbol("k", dtype)
    sdfg.add_array("res", [1], dace.float64)
    state = sdfg.add_state_after(sdfg.add_state(is_start_block=True), assignments={"k": value})
    task = state.add_tasklet("t", {}, {"y"}, "y = k")
    state.add_edge(task, "y", state.add_write("res"), None, dace.Memlet("res[0]"))
    propagation().apply_pass(sdfg, {})
    res = np.zeros(1)
    sdfg(res=res, h=2.5)
    np.testing.assert_array_equal(res, [expected])


if __name__ == "__main__":
    test_loop_carried_symbol()
    test_nested_loop_carried_symbol()
    test_loop_condition_symbol_reassigned_in_body_not_folded()
    test_nested_symbol()
    test_multiple_sources()
    test_multiple_edge_assignments()
    test_deeply_nested_sdfg()
    test_scalars()
    test_a_data_bound_symbol_does_not_reach_a_nested_state(SymbolPropagation)
    test_a_data_bound_symbol_does_not_reach_a_nested_state(ConstantPropagation)
    test_read_only_scalar_safe_to_propagate()
    test_a_container_value_does_not_reach_a_state()
    test_cloudsc_kidia_kfdia_promote_then_propagate()
    test_a_connector_shape_keeps_the_symbol_the_nested_body_binds()
    test_carried_index_symbol_not_propagated_stale()
    test_dead_iedge_assignment_eliminated_after_substitution()
    test_dead_iedge_chain_unravels_to_fixed_point()
    test_dead_iedge_with_array_shape_substituted_into_descriptor()
    test_resolve_renders_operator_functions()
    test_a_loop_varying_binding_does_not_reach_descriptor_shapes()
    test_loop_variable_is_never_substituted_into_its_own_meta_code()
    test_propagated_value_keeps_its_python_call_spelling()
    test_resolve_bindings_recovers_a_loop_variable_relation_without_touching_the_sdfg()
    test_resolve_bindings_leaves_a_data_dependent_index_opaque()
    test_resolve_bindings_expands_data_reads_only_when_asked()
    test_an_assignment_read_only_through_an_attribute_inside_a_loop_is_kept()
    test_propagation_keeps_a_uint32_symbol_at_one_dtype_in_every_memlet()
    test_nested_sdfg_mapping_keeps_matching_the_connected_shape()
    test_a_value_naming_a_symbol_the_loop_rebinds_does_not_cross_the_loop()
    test_a_descriptor_never_takes_a_value_naming_a_rebound_symbol()
    test_a_value_naming_a_map_parameter_stays_out_of_that_map()
    test_a_substitution_into_a_descriptor_is_reported()
    test_a_nest_rewritten_off_its_own_alias_narrows_its_connector_memlets()
    test_a_nest_rewritten_onto_a_name_of_its_own_keeps_its_connector_memlets()
    test_loop_variable_with_post_loop_assignment_keeps_descriptor_shape()
    test_loop_variable_with_constant_post_loop_assignment_keeps_descriptor_shape()
    test_an_element_of_a_constant_table_is_propagated()
    test_a_converting_assignment_is_not_propagated(SymbolPropagation, dace.int32, "h", 2.0)
    test_a_converting_assignment_is_not_propagated(SymbolPropagation, dace.int32, "2.5", 2.0)
    test_a_converting_assignment_is_not_propagated(SymbolPropagation, dace.int8, "300", 44.0)
    test_a_converting_assignment_is_not_propagated(ConstantPropagation, dace.int32, "h", 2.0)
    test_a_converting_assignment_is_not_propagated(ConstantPropagation, dace.int32, "2.5", 2.0)
    test_a_converting_assignment_is_not_propagated(ConstantPropagation, dace.int8, "300", 44.0)
