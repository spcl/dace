# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for LoopInvariantCodeMotion.

Every test builds an SDFG, applies LICM, compiles and runs the transformed
SDFG, and compares the result against a pure-Python reference implementing
the same computation. This catches both structural regressions and
semantics-breaking hoists.
"""

import math

import numpy as np
import pytest

import dace
from dace import graphlib as nx
from dace import memlet as mm
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.cpu_specialization.split_invariant_map_nests import SplitInvariantMapNests
from dace.transformation.passes.loop_invariant_code_motion import (
    LoopInvariantCodeMotion,
    hoist_loop_region,
    hoist_map_scope,
    loop_has_invariant_code,
    map_has_invariant_code,
)

N = dace.symbol("N")
K = dace.symbol("K")

# Helpers


def _build_loop(sdfg: dace.SDFG, loop_var: str, end_sym: str, label: str = "loop") -> LoopRegion:
    loop = LoopRegion(
        label,
        condition_expr=f"{loop_var} < {end_sym}",
        loop_var=loop_var,
        initialize_expr=f"{loop_var} = 0",
        update_expr=f"{loop_var} = {loop_var} + 1",
    )
    sdfg.add_node(loop, is_start_block=True)
    return loop


def _state_tasklets(state):
    return [n for n in state.nodes() if isinstance(n, nodes.Tasklet)]


def _preheaders(sdfg: dace.SDFG, loop: LoopRegion):
    parent = loop.parent_graph
    return [
        e.src
        for e in parent.in_edges(loop)
        if hasattr(e.src, "label") and e.src.label.startswith(f"{loop.label}_licm_preheader")
    ]


def _run_and_check(sdfg: dace.SDFG, reference_fn, **inputs):
    """Run the SDFG in-place on copies of ``inputs`` and compare each mutable
    buffer against the result of running ``reference_fn`` on its own copies.
    """
    sdfg_inputs = {k: np.array(v, copy=True) for k, v in inputs.items()}
    ref_inputs = {k: np.array(v, copy=True) for k, v in inputs.items()}
    sdfg(**sdfg_inputs)
    reference_fn(**ref_inputs)
    for k in inputs:
        a = sdfg_inputs[k]
        b = ref_inputs[k]
        if isinstance(a, np.ndarray):
            assert np.allclose(a, b), f"mismatch in `{k}`: sdfg={a} ref={b}"


# 1. Pure scalar tasklet with outer inputs is hoisted to the preheader.


def test_pure_tasklet_hoisted_from_loop_region():
    sdfg = dace.SDFG("licm_pure_hoist")
    sdfg.add_array("a", [1], dace.float64)
    sdfg.add_array("b", [1], dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)

    loop = _build_loop(sdfg, "i", "N")
    body = loop.add_state("body", is_start_block=True)
    ar = body.add_read("a")
    br = body.add_read("b")
    tw = body.add_tasklet("add", {"in_a", "in_b"}, {"res"}, "res = in_a + in_b")
    tnode = body.add_access("t")
    body.add_edge(ar, None, tw, "in_a", mm.Memlet("a[0]"))
    body.add_edge(br, None, tw, "in_b", mm.Memlet("b[0]"))
    body.add_edge(tw, "res", tnode, None, mm.Memlet("t[0]"))

    ow = body.add_write("outp")
    cpy = body.add_tasklet("cpy", {"ti"}, {"o"}, "o = ti")
    body.add_edge(tnode, None, cpy, "ti", mm.Memlet("t[0]"))
    body.add_edge(cpy, "o", ow, None, mm.Memlet("outp[i]"))
    sdfg.validate()

    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()

    assert hoisted == 1
    assert "add" not in {t.label for t in _state_tasklets(body)}
    assert len(_preheaders(sdfg, loop)) == 1

    def py_ref(a, b, outp, N):
        for i in range(N):
            outp[i] = a[0] + b[0]

    _run_and_check(sdfg, py_ref, a=np.array([2.5]), b=np.array([1.5]), outp=np.zeros(7), N=7)


# 2. Memory read with no in-body writer: hoisted.


def test_invariant_load_without_inloop_writer_is_hoisted():
    sdfg = dace.SDFG("licm_invariant_load")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)

    loop = _build_loop(sdfg, "i", "N")
    body = loop.add_state("body", is_start_block=True)
    ar = body.add_read("A")
    tw = body.add_tasklet("id", {"x"}, {"y"}, "y = x")
    tnode = body.add_access("t")
    body.add_edge(ar, None, tw, "x", mm.Memlet("A[0]"))
    body.add_edge(tw, "y", tnode, None, mm.Memlet("t[0]"))

    ow = body.add_write("outp")
    cpy = body.add_tasklet("cpy", {"ti"}, {"o"}, "o = ti")
    body.add_edge(tnode, None, cpy, "ti", mm.Memlet("t[0]"))
    body.add_edge(cpy, "o", ow, None, mm.Memlet("outp[i]"))

    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()
    assert hoisted == 1
    assert "id" not in {t.label for t in _state_tasklets(body)}
    preheaders = _preheaders(sdfg, loop)
    assert len(preheaders) == 1
    assert any(isinstance(n, nodes.Tasklet) and n.label.startswith("id") for n in preheaders[0].nodes())

    def py_ref(A, outp, N):
        for i in range(N):
            outp[i] = A[0]

    _run_and_check(sdfg, py_ref, A=np.array([4.0]), outp=np.zeros(5), N=5)


# 3. Memory read with an in-body writer: NOT hoisted (alias).


def test_load_with_inloop_writer_is_not_hoisted():
    sdfg = dace.SDFG("licm_aliased_load")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)

    loop = _build_loop(sdfg, "i", "N")
    body = loop.add_state("body", is_start_block=True)
    ar = body.add_read("A")
    tw = body.add_tasklet("ld", {"x"}, {"y"}, "y = x")
    tnode = body.add_access("t")
    body.add_edge(ar, None, tw, "x", mm.Memlet("A[0]"))
    body.add_edge(tw, "y", tnode, None, mm.Memlet("t[0]"))

    aw = body.add_write("A")
    one = body.add_tasklet("one", set(), {"z"}, "z = 1.0")
    body.add_edge(one, "z", aw, None, mm.Memlet("A[i]"))

    ow = body.add_write("outp")
    cpy = body.add_tasklet("cpy", {"ti"}, {"o"}, "o = ti")
    body.add_edge(tnode, None, cpy, "ti", mm.Memlet("t[0]"))
    body.add_edge(cpy, "o", ow, None, mm.Memlet("outp[i]"))

    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()

    assert not hoisted
    assert any(t.label == "ld" for t in _state_tasklets(body))


# 4. Transitive invariance chain: two dependent tasklets both hoisted.


def test_transitive_chain_is_hoisted():
    sdfg = dace.SDFG("licm_chain")
    sdfg.add_array("a", [1], dace.float64)
    sdfg.add_array("b", [1], dace.float64)
    sdfg.add_array("c", [1], dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    sdfg.add_transient("u", [1], dace.float64)
    sdfg.add_transient("v", [1], dace.float64)

    loop = _build_loop(sdfg, "i", "N")
    body = loop.add_state("body", is_start_block=True)
    ar = body.add_read("a")
    br = body.add_read("b")
    cr = body.add_read("c")
    t1 = body.add_tasklet("add_u", {"x", "y"}, {"r"}, "r = x + y")
    u = body.add_access("u")
    body.add_edge(ar, None, t1, "x", mm.Memlet("a[0]"))
    body.add_edge(br, None, t1, "y", mm.Memlet("b[0]"))
    body.add_edge(t1, "r", u, None, mm.Memlet("u[0]"))

    t2 = body.add_tasklet("mul_v", {"x", "y"}, {"r"}, "r = x * y")
    v = body.add_access("v")
    body.add_edge(u, None, t2, "x", mm.Memlet("u[0]"))
    body.add_edge(cr, None, t2, "y", mm.Memlet("c[0]"))
    body.add_edge(t2, "r", v, None, mm.Memlet("v[0]"))

    ow = body.add_write("outp")
    cpy = body.add_tasklet("cpy", {"ti"}, {"o"}, "o = ti")
    body.add_edge(v, None, cpy, "ti", mm.Memlet("v[0]"))
    body.add_edge(cpy, "o", ow, None, mm.Memlet("outp[i]"))

    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()

    body_labels = {t.label for t in _state_tasklets(body)}
    assert "add_u" not in body_labels
    assert "mul_v" not in body_labels
    assert hoisted >= 2
    pre = _preheaders(sdfg, loop)
    assert len(pre) == 1
    pre_labels = {n.label for n in pre[0].nodes() if isinstance(n, nodes.Tasklet)}
    assert any(lbl.startswith("add_u") for lbl in pre_labels)
    assert any(lbl.startswith("mul_v") for lbl in pre_labels)

    def py_ref(a, b, c, outp, N):
        u = a[0] + b[0]
        v = u * c[0]
        for i in range(N):
            outp[i] = v

    _run_and_check(sdfg, py_ref, a=np.array([2.0]), b=np.array([3.0]), c=np.array([4.0]), outp=np.zeros(6), N=6)


# Reproducer: fix(licm): reuse hoisted producer node in preheader instead of a fresh read (c4779bce98)
def test_hoisted_chain_producer_and_consumer_stay_connected():
    """A hoisted producer/consumer chain must share ONE transient node in the
    preheader, not a disconnected write node and read node.

    The chain ``u = a + b; v = u * c`` is hoisted across two fixpoint passes:
    the producer ``add_u`` lands in the preheader first, then the consumer
    ``mul_v`` follows. If the consumer reads a *fresh* ``u`` node instead of the
    producer's output node, the two are disconnected -- and a subsequent
    ``SimplifyPass`` deletes the producer's now-consumerless write as dead code,
    leaving the consumer reading an uninitialized ``u`` (npbench channel_flow's
    ``__t0_split_N`` preheader corruption). Running SimplifyPass here is what
    exposes the break.
    """
    from dace.transformation.passes.simplify import SimplifyPass

    sdfg = dace.SDFG("licm_chain_connected")
    sdfg.add_array("a", [1], dace.float64)
    sdfg.add_array("b", [1], dace.float64)
    sdfg.add_array("c", [1], dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    sdfg.add_transient("u", [1], dace.float64)
    sdfg.add_transient("v", [1], dace.float64)

    loop = _build_loop(sdfg, "i", "N")
    body = loop.add_state("body", is_start_block=True)
    ar, br, cr = body.add_read("a"), body.add_read("b"), body.add_read("c")
    t1 = body.add_tasklet("add_u", {"x", "y"}, {"r"}, "r = x + y")
    u = body.add_access("u")
    body.add_edge(ar, None, t1, "x", mm.Memlet("a[0]"))
    body.add_edge(br, None, t1, "y", mm.Memlet("b[0]"))
    body.add_edge(t1, "r", u, None, mm.Memlet("u[0]"))
    t2 = body.add_tasklet("mul_v", {"x", "y"}, {"r"}, "r = x * y")
    v = body.add_access("v")
    body.add_edge(u, None, t2, "x", mm.Memlet("u[0]"))
    body.add_edge(cr, None, t2, "y", mm.Memlet("c[0]"))
    body.add_edge(t2, "r", v, None, mm.Memlet("v[0]"))
    ow = body.add_write("outp")
    cpy = body.add_tasklet("cpy", {"ti"}, {"o"}, "o = ti")
    body.add_edge(v, None, cpy, "ti", mm.Memlet("v[0]"))
    body.add_edge(cpy, "o", ow, None, mm.Memlet("outp[i]"))

    LoopInvariantCodeMotion().apply_pass(sdfg, {})

    # After the hoist, ``u`` must appear as a single connected node in the
    # preheader (written by the producer, read by the consumer), never as two
    # disconnected nodes.
    pre = _preheaders(sdfg, loop)
    assert len(pre) == 1
    u_nodes = [n for n in pre[0].nodes() if isinstance(n, nodes.AccessNode) and n.data == "u"]
    assert len(u_nodes) == 1, f"transient u split into {len(u_nodes)} disconnected preheader nodes"
    assert pre[0].in_degree(u_nodes[0]) == 1 and pre[0].out_degree(u_nodes[0]) >= 1, (
        "preheader u must be both written (producer) and read (consumer)"
    )

    # DCE must not be able to strand the read: the value is correct after simplify.
    SimplifyPass().apply_pass(sdfg, {})
    sdfg.validate()

    def py_ref(a, b, c, outp, N):
        u = a[0] + b[0]
        v = u * c[0]
        for i in range(N):
            outp[i] = v

    _run_and_check(sdfg, py_ref, a=np.array([2.0]), b=np.array([3.0]), c=np.array([4.0]), outp=np.zeros(6), N=6)


# 5. Map scope: pure tasklet on outer data is hoisted through MapEntry.


def test_map_scope_pure_tasklet_hoisted():
    sdfg = dace.SDFG("licm_map_hoist")
    sdfg.add_array("a", [1], dace.float64)
    sdfg.add_array("b", [1], dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)

    state = sdfg.add_state("st", is_start_block=True)
    me, mx = state.add_map("m", {"i": "0:N"})
    ar = state.add_read("a")
    br = state.add_read("b")
    tw = state.add_tasklet("add", {"in_a", "in_b"}, {"res"}, "res = in_a + in_b")
    tnode = state.add_access("t")
    cpy = state.add_tasklet("cpy", {"ti"}, {"o"}, "o = ti")
    ow = state.add_write("outp")
    state.add_memlet_path(ar, me, tw, dst_conn="in_a", memlet=mm.Memlet("a[0]"))
    state.add_memlet_path(br, me, tw, dst_conn="in_b", memlet=mm.Memlet("b[0]"))
    state.add_edge(tw, "res", tnode, None, mm.Memlet("t[0]"))
    state.add_edge(tnode, None, cpy, "ti", mm.Memlet("t[0]"))
    state.add_memlet_path(cpy, mx, ow, src_conn="o", memlet=mm.Memlet("outp[i]"))
    sdfg.validate()

    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()

    assert hoisted == 1
    sdict = state.scope_dict()
    assert not any(t.label == "add" for t in state.nodes() if isinstance(t, nodes.Tasklet) and sdict.get(t) is me)
    assert any(
        t.label.startswith("add") for t in state.nodes() if isinstance(t, nodes.Tasklet) and sdict.get(t) is None
    )

    def py_ref(a, b, outp, N):
        for i in range(N):
            outp[i] = a[0] + b[0]

    _run_and_check(sdfg, py_ref, a=np.array([1.0]), b=np.array([7.0]), outp=np.zeros(4), N=4)


def build_map_with_invariant_tasklets(count: int, junk_per_node: int, keep_alive: list):
    sdfg = dace.SDFG(f"licm_map_order_{junk_per_node}")
    state = sdfg.add_state("st", is_start_block=True)
    me, mx = state.add_map("m", {"i": "0:N"})
    for index in range(count):
        sdfg.add_array(f"a{index}", [1], dace.float64)
        sdfg.add_array(f"outp{index}", [N], dace.float64)
        sdfg.add_transient(f"t{index}", [1], dace.float64)
        # Same-class objects between node creations move where the next nodes land in memory.
        keep_alive.append([nodes.AccessNode("junk") for junk in range(junk_per_node)])
        read = state.add_read(f"a{index}")
        invariant = state.add_tasklet(f"inv{index}", {"x": None}, {"y": None}, "y = x * 2.0")
        value = state.add_access(f"t{index}")
        keep = state.add_tasklet(f"keep{index}", {"x": None}, {"y": None}, "y = x")
        write = state.add_write(f"outp{index}")
        state.add_memlet_path(read, me, invariant, dst_conn="x", memlet=mm.Memlet(f"a{index}[0]"))
        state.add_edge(invariant, "y", value, None, mm.Memlet(f"t{index}[0]"))
        state.add_edge(value, None, keep, "x", mm.Memlet(f"t{index}[0]"))
        state.add_memlet_path(keep, mx, write, src_conn="y", memlet=mm.Memlet(f"outp{index}[i]"))
    sdfg.validate()
    return sdfg, state


def test_map_scope_hoists_invariant_tasklets_in_node_order_not_address_order():
    """Which map-invariant tasklet is hoisted first must follow the state's node order."""
    keep_alive = []
    orders = {}
    for junk_per_node in (0, 1, 3, 7, 31, 127):
        sdfg, state = build_map_with_invariant_tasklets(4, junk_per_node, keep_alive)
        assert LoopInvariantCodeMotion().apply_pass(sdfg, {}) == 4
        sdfg.validate()
        sdict = state.scope_dict()
        orders[junk_per_node] = [
            n.label for n in state.nodes() if isinstance(n, nodes.Tasklet) and sdict.get(n) is None
        ]
    expected = [f"inv{index}_licm" for index in range(4)]
    assert all(order == expected for order in orders.values()), orders


# 6. Nested loop `for nl: for i: a[i] = b[i] + 1.0` — inner loop hoisted,
#    outer body collapses to an empty hull. TSVC2 s000-family.


def test_tsvc2_s000_inner_loop_hoisted_leaves_hull():
    sdfg = dace.SDFG("licm_tsvc_s000")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)

    outer = LoopRegion("outer", "nl < 3", "nl", "nl = 0", "nl = nl + 1")
    sdfg.add_node(outer, is_start_block=True)
    inner = LoopRegion("inner", "i < N", "i", "i = 0", "i = i + 1")
    outer.add_node(inner, is_start_block=True)
    body = inner.add_state("ib", is_start_block=True)
    br = body.add_read("b")
    aw = body.add_write("a")
    t = body.add_tasklet("add1", {"xb"}, {"y"}, "y = xb + 1.0")
    body.add_edge(br, None, t, "xb", mm.Memlet("b[i]"))
    body.add_edge(t, "y", aw, None, mm.Memlet("a[i]"))
    sdfg.validate()

    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()

    assert hoisted == 1
    assert sdfg.start_block is inner
    hulls = [n for n in outer.nodes() if n.label.endswith("_licm_hull")]
    assert len(hulls) == 1 and len(hulls[0].nodes()) == 0

    def py_ref(a, b, N, K):
        for nl in range(K):
            for i in range(N):
                a[i] = b[i] + 1.0

    _run_and_check(sdfg, py_ref, a=np.zeros(4), b=np.arange(4, dtype=np.float64), N=4, K=3)


# 6b. Hoisting from the MIDDLE of a body chain must splice, not cut.


def test_middle_child_hoist_keeps_body_chain_connected():
    """A child lifted out of the middle of a loop body leaves its neighbours connected.

    CloudSC hit this: the lifted region's edges were dropped without reconnecting its predecessor
    to its successor, so the whole tail of the body became unreachable -- silently dropped from
    codegen, and a ``KeyError`` out of ``block_parent_tree``, which indexes a dominator map that
    only covers blocks reachable from the region's start block.
    """
    sdfg = dace.SDFG("licm_middle_child")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_array("c", [K], dace.float64)
    sdfg.add_array("d", [K], dace.float64)

    outer = LoopRegion("outer", "nl < 3", "nl", "nl = 0", "nl = nl + 1")
    sdfg.add_node(outer, is_start_block=True)

    pre = outer.add_state("pre", is_start_block=True)
    tc = pre.add_tasklet("setc", {}, {"y"}, "y = 1.0")
    pre.add_edge(tc, "y", pre.add_write("c"), None, mm.Memlet("c[nl]"))

    # Invariant of ``outer``: nothing in it mentions ``nl``, and it neither reads nor writes
    # anything ``pre`` or ``post`` touch.
    inner = LoopRegion("inner", "i < N", "i", "i = 0", "i = i + 1")
    outer.add_node(inner)
    body = inner.add_state("ib", is_start_block=True)
    t = body.add_tasklet("add1", {"xb"}, {"y"}, "y = xb + 1.0")
    body.add_edge(body.add_read("b"), None, t, "xb", mm.Memlet("b[i]"))
    body.add_edge(t, "y", body.add_write("a"), None, mm.Memlet("a[i]"))

    post = outer.add_state("post")
    td = post.add_tasklet("setd", {}, {"y"}, "y = 2.0")
    post.add_edge(td, "y", post.add_write("d"), None, mm.Memlet("d[nl]"))

    outer.add_edge(pre, inner, dace.InterstateEdge())
    outer.add_edge(inner, post, dace.InterstateEdge())
    sdfg.validate()

    assert LoopInvariantCodeMotion().apply_pass(sdfg, {}) == 1
    sdfg.validate()

    assert set(outer.nodes()) == {pre, post}
    assert [e.dst for e in outer.out_edges(pre)] == [post]
    assert outer.start_block is pre
    assert [e.dst for e in sdfg.out_edges(inner)] == [outer]

    def py_ref(a, b, c, d, N, K):
        for nl in range(K):
            c[nl] = 1.0
            for i in range(N):
                a[i] = b[i] + 1.0
            d[nl] = 2.0

    _run_and_check(
        sdfg, py_ref, a=np.zeros(4), b=np.arange(4, dtype=np.float64), c=np.zeros(3), d=np.zeros(3), N=4, K=3
    )


# 7. WCR output: never hoisted (observable side effect).


def test_wcr_output_is_not_hoisted():
    sdfg = dace.SDFG("licm_wcr")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [1], dace.float64)
    sdfg.add_array("acc", [1], dace.float64)

    loop = _build_loop(sdfg, "i", "N")
    body = loop.add_state("body", is_start_block=True)
    ar = body.add_read("a")
    aw = body.add_write("acc")
    t = body.add_tasklet("inc", {"x"}, {"y"}, "y = x")
    body.add_edge(ar, None, t, "x", mm.Memlet("a[0]"))
    body.add_edge(t, "y", aw, None, mm.Memlet("acc[0]", wcr="lambda a,b: a+b"))

    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()
    assert not hoisted
    # WCR tasklet stays in the body, no preheader was created.
    assert any(tt.label == "inc" for tt in _state_tasklets(body))
    assert len(_preheaders(sdfg, loop)) == 0


# 8. Loop-index-dependent memlet subset is not hoisted.


def test_loop_index_dependent_load_not_hoisted():
    sdfg = dace.SDFG("licm_idx_load")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)

    loop = _build_loop(sdfg, "i", "N")
    body = loop.add_state("body", is_start_block=True)
    ar = body.add_read("A")
    tw = body.add_tasklet("id", {"x"}, {"y"}, "y = x")
    tnode = body.add_access("t")
    body.add_edge(ar, None, tw, "x", mm.Memlet("A[i]"))
    body.add_edge(tw, "y", tnode, None, mm.Memlet("t[0]"))
    ow = body.add_write("outp")
    cpy = body.add_tasklet("cpy", {"ti"}, {"o"}, "o = ti")
    body.add_edge(tnode, None, cpy, "ti", mm.Memlet("t[0]"))
    body.add_edge(cpy, "o", ow, None, mm.Memlet("outp[i]"))

    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()
    assert not hoisted
    assert any(tt.label == "id" for tt in _state_tasklets(body))
    assert len(_preheaders(sdfg, loop)) == 0


# 9. Hull is not re-hoisted (regression against an earlier infinite-loop bug).


def test_hull_is_not_rehoisted():
    sdfg = dace.SDFG("licm_hull_fp")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)

    outer = LoopRegion("outer", "nl < 3", "nl", "nl = 0", "nl = nl + 1")
    sdfg.add_node(outer, is_start_block=True)
    inner = LoopRegion("inner", "i < N", "i", "i = 0", "i = i + 1")
    outer.add_node(inner, is_start_block=True)
    body = inner.add_state("ib", is_start_block=True)
    br = body.add_read("b")
    aw = body.add_write("a")
    t = body.add_tasklet("add1", {"xb"}, {"y"}, "y = xb + 1.0")
    body.add_edge(br, None, t, "xb", mm.Memlet("b[i]"))
    body.add_edge(t, "y", aw, None, mm.Memlet("a[i]"))

    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()
    assert hoisted == 1
    hulls = [n for n in outer.nodes() if n.label.endswith("_licm_hull")]
    assert len(hulls) == 1


# TSVC2-derived LICM tests
# Three additional tests extracted from TSVC2 kernels whose outer `nl` wrapper
# makes the entire inner computation loop-invariant under `nl`. Each pattern is
# built directly with the SDFG API (no @dace.program) so the test is hermetic.


def test_tsvc2_s451_like_inner_loop_with_sin_cos_hoisted():
    """TSVC2 s451: `for nl: for i: a[i] = sin(b[i]) + cos(c[i])`.

    Inner loop reads b, c and writes a; no cross-iteration dep on nl — lift it.
    """
    sdfg = dace.SDFG("licm_tsvc_s451")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_array("c", [N], dace.float64)

    outer = LoopRegion("outer", "nl < 3", "nl", "nl = 0", "nl = nl + 1")
    sdfg.add_node(outer, is_start_block=True)
    inner = LoopRegion("inner", "i < N", "i", "i = 0", "i = i + 1")
    outer.add_node(inner, is_start_block=True)
    body = inner.add_state("ib", is_start_block=True)
    br = body.add_read("b")
    cr = body.add_read("c")
    aw = body.add_write("a")
    t = body.add_tasklet("sc", {"xb", "xc"}, {"y"}, "y = math.sin(xb) + math.cos(xc)")
    body.add_edge(br, None, t, "xb", mm.Memlet("b[i]"))
    body.add_edge(cr, None, t, "xc", mm.Memlet("c[i]"))
    body.add_edge(t, "y", aw, None, mm.Memlet("a[i]"))

    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()
    assert hoisted == 1
    assert sdfg.start_block is inner

    def py_ref(a, b, c, N, K):
        for nl in range(K):
            for i in range(N):
                a[i] = math.sin(b[i]) + math.cos(c[i])

    rng = np.random.default_rng(0)
    _run_and_check(sdfg, py_ref, a=np.zeros(5), b=rng.normal(size=5), c=rng.normal(size=5), N=5, K=3)


def test_tsvc2_s431_like_inner_loop_aw_read_blocks_hoist():
    """TSVC2 s431: `for nl: for i: a[i] = a[i] + b[i]`.

    Inner reads AND writes ``a``. Across outer iterations the result accumulates
    — hoisting inner would collapse K iterations into 1 and break semantics.
    LICM must leave this alone.
    """
    sdfg = dace.SDFG("licm_tsvc_s431")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)

    sdfg.add_symbol("K", dace.int64)
    outer = LoopRegion("outer", "nl < K", "nl", "nl = 0", "nl = nl + 1")
    sdfg.add_node(outer, is_start_block=True)
    inner = LoopRegion("inner", "i < N", "i", "i = 0", "i = i + 1")
    outer.add_node(inner, is_start_block=True)
    body = inner.add_state("ib", is_start_block=True)
    ar = body.add_read("a")
    br = body.add_read("b")
    aw = body.add_write("a")
    t = body.add_tasklet("acc", {"xa", "xb"}, {"y"}, "y = xa + xb")
    body.add_edge(ar, None, t, "xa", mm.Memlet("a[i]"))
    body.add_edge(br, None, t, "xb", mm.Memlet("b[i]"))
    body.add_edge(t, "y", aw, None, mm.Memlet("a[i]"))

    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()

    # The inner loop is NOT invariant w.r.t. nl (through its self-read on a).
    # LICM must produce no change here.
    assert not hoisted
    assert any(n is inner for n in outer.nodes())

    def py_ref(a, b, N, K):
        for nl in range(K):
            for i in range(N):
                a[i] = a[i] + b[i]

    _run_and_check(sdfg, py_ref, a=np.array([1.0, 2.0, 3.0, 4.0]), b=np.array([0.5, 0.5, 0.5, 0.5]), N=4, K=3)


def test_an_inner_loop_reading_a_body_array_only_on_an_interstate_edge_is_not_hoisted():
    """ls3df_scf's argmax loop reads ``abs(U)`` only in interstate assignments. With those reads uncounted the loop
    looked invariant, was hoisted above the state that computes the array, and scanned uninitialized memory."""
    sdfg = dace.SDFG("licm_interstate_edge_read")
    sdfg.add_array("t", [1], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_symbol("K", dace.int64)
    outer = LoopRegion("outer", "nl < K", "nl", "nl = 0", "nl = nl + 1")
    sdfg.add_node(outer, is_start_block=True)
    compute = outer.add_state("compute", is_start_block=True)
    make = compute.add_tasklet("make", {}, {"y"}, "y = nl + 1.0")
    compute.add_edge(make, "y", compute.add_write("t"), None, mm.Memlet("t[0]"))
    inner = LoopRegion("inner", "i < N", "i", "i = 0", "i = i + 1")
    outer.add_node(inner)
    outer.add_edge(compute, inner, dace.InterstateEdge())
    read = inner.add_state("read", is_start_block=True)
    store = inner.add_state("store")
    inner.add_edge(read, store, dace.InterstateEdge(assignments={"best": "t[0]"}))
    put = store.add_tasklet("put", {}, {"y"}, "y = best")
    store.add_edge(put, "y", store.add_write("out"), None, mm.Memlet("out[i]"))

    LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()

    assert any(n is inner for n in outer.nodes()), "the inner loop was hoisted out of the loop that computes t"

    def py_ref(t, out, N, K):
        for nl in range(K):
            t[0] = nl + 1.0
            for i in range(N):
                out[i] = t[0]

    _run_and_check(sdfg, py_ref, t=np.zeros(1), out=np.zeros(4), N=4, K=3)


def test_a_guard_reading_a_body_scalar_only_in_its_condition_is_not_hoisted():
    """velocity_tendencies' ``if cfl_clip_1_0_index`` reads the scalar the loop body computes only in its branch
    condition. With that read uncounted the guard looked invariant and was hoisted above the loop."""
    sdfg = dace.SDFG("licm_condition_read")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    compute = loop.add_state("compute", is_start_block=True)
    copy_a = compute.add_tasklet("copy_a", {"a"}, {"y"}, "y = a")
    compute.add_edge(compute.add_read("A"), None, copy_a, "a", mm.Memlet("A[i]"))
    compute.add_edge(copy_a, "y", compute.add_write("s"), None, mm.Memlet("s"))
    guard = ConditionalBlock("guard")
    loop.add_node(guard)
    loop.add_edge(compute, guard, dace.InterstateEdge())
    branch = ControlFlowRegion("guard_body")
    guard.add_branch(CodeBlock("s > 0.5"), branch)
    store = branch.add_state("store", is_start_block=True)
    put = store.add_tasklet("put", {}, {"y"}, "y = 7.0")
    store.add_edge(put, "y", store.add_write("B"), None, mm.Memlet("B[0]"))

    LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()

    assert any(n is guard for n in loop.nodes()), "the guard was hoisted out of the loop that computes s"

    def py_ref(A, B, N):
        for i in range(N):
            if A[i] > 0.5:
                B[0] = 7.0

    _run_and_check(sdfg, py_ref, A=np.array([0.0, 0.0, 1.0, 0.0]), B=np.zeros(4), N=4)


def guarded_invariant_product(
    name: str, read_after: bool, a_shape: tuple = (1,), a_index: str = "0"
) -> tuple[dace.SDFG, LoopRegion]:
    """``for i: if c[i] > 0: t = a[a_index] * b; out[i] = t``, with ``t`` a transient scalar (read after the loop
    too, or not)."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", list(a_shape), dace.float64)
    sdfg.add_array("b", [1], dace.float64)
    sdfg.add_array("c", [N], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_array("last", [1], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    head = loop.add_state("head", is_start_block=True)
    guard = ConditionalBlock("guard")
    loop.add_node(guard)
    loop.add_edge(head, guard, dace.InterstateEdge())
    branch = ControlFlowRegion("guard_body")
    guard.add_branch(CodeBlock("c[i] > 0"), branch)
    body = branch.add_state("product", is_start_block=True)
    mul = body.add_tasklet("mul", {"x", "y"}, {"z"}, "z = x * y")
    body.add_edge(body.add_read("a"), None, mul, "x", mm.Memlet(f"a[{a_index}]"))
    body.add_edge(body.add_read("b"), None, mul, "y", mm.Memlet("b[0]"))
    t = body.add_access("t")
    body.add_edge(mul, "z", t, None, mm.Memlet("t"))
    put = body.add_tasklet("put", {"v"}, {"o"}, "o = v")
    body.add_edge(t, None, put, "v", mm.Memlet("t"))
    body.add_edge(put, "o", body.add_write("out"), None, mm.Memlet("out[i]"))
    if read_after:
        after = sdfg.add_state_after(loop, "after")
        keep = after.add_tasklet("keep", {"v"}, {"o"}, "o = v")
        after.add_edge(after.add_read("t"), None, keep, "v", mm.Memlet("t"))
        after.add_edge(keep, "o", after.add_write("last"), None, mm.Memlet("last[0]"))
    sdfg.validate()
    return sdfg, loop


def test_an_invariant_scalar_under_a_guard_is_hoisted():
    """warpx's ``xmin * dinvx`` under ``if rz_modes``: a pure product into a scalar only the loop touches runs once
    before the loop, so the particle loop holds no carried scalar."""
    sdfg, loop = guarded_invariant_product("licm_guarded_scalar", read_after=False)
    assert LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()
    assert "mul" not in {n.label for n, _ in loop.all_nodes_recursive() if isinstance(n, nodes.Tasklet)}

    def py_ref(a, b, c, out, last, N):
        for i in range(N):
            if c[i] > 0:
                out[i] = a[0] * b[0]

    c = np.array([1.0, -1.0, 2.0, -3.0, 4.0])
    _run_and_check(sdfg, py_ref, a=np.array([1.5]), b=np.array([2.0]), c=c, out=np.zeros(5), last=np.zeros(1), N=5)


def test_a_guarded_scalar_read_after_the_loop_stays():
    """Read after the loop, the scalar keeps its value from before the loop when no branch is taken: not hoisted."""
    sdfg, loop = guarded_invariant_product("licm_guarded_scalar_read_after", read_after=True)
    LoopInvariantCodeMotion().apply_pass(sdfg, {})
    assert "mul" in {n.label for n, _ in loop.all_nodes_recursive() if isinstance(n, nodes.Tasklet)}


def test_a_guarded_read_not_provably_in_bounds_stays():
    """``if c[i] > 0: t = a[K - 1] * b``: with ``K == 0`` the branch may be what keeps the read inside ``a``, so the
    product is not run speculatively before the loop."""
    sdfg, loop = guarded_invariant_product("licm_guarded_oob", read_after=False, a_shape=(K,), a_index="K - 1")
    LoopInvariantCodeMotion().apply_pass(sdfg, {})
    assert "mul" in {n.label for n, _ in loop.all_nodes_recursive() if isinstance(n, nodes.Tasklet)}


def test_a_state_reading_what_a_sibling_guard_writes_is_not_hoisted():
    """A conditional's writes conflict with a sibling's reads. Counting the guard's states only for a
    ``ControlFlowRegion`` (``ConditionalBlock`` is not one) left its write set empty, so the state reading ``t``
    looked invariant and was hoisted above the loop: CloudSC CPU then read values from before the loop."""
    sdfg = dace.SDFG("licm_guard_write_conflict")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_array("t", [1], dace.float64)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    guard = ConditionalBlock("guard")
    loop.add_node(guard, is_start_block=True)
    branch = ControlFlowRegion("guard_body")
    guard.add_branch(CodeBlock("i % 2 == 1"), branch)
    store = branch.add_state("store", is_start_block=True)
    copy_a = store.add_tasklet("copy_a", {"a"}, {"y"}, "y = a")
    store.add_edge(store.add_read("A"), None, copy_a, "a", mm.Memlet("A[i]"))
    store.add_edge(copy_a, "y", store.add_write("t"), None, mm.Memlet("t[0]"))
    use = loop.add_state("use")
    loop.add_edge(guard, use, dace.InterstateEdge())
    inc = use.add_tasklet("inc", {"x"}, {"y"}, "y = x + 1.0")
    use.add_edge(use.add_read("t"), None, inc, "x", mm.Memlet("t[0]"))
    use.add_edge(inc, "y", use.add_write("B"), None, mm.Memlet("B[0]"))

    LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()

    assert any(n is use for n in loop.nodes()), "the state reading t was hoisted out of the loop whose guard writes t"

    def py_ref(A, B, t, N):
        for i in range(N):
            if i % 2 == 1:
                t[0] = A[i]
            B[0] = t[0] + 1.0

    _run_and_check(sdfg, py_ref, A=np.array([1.0, 2.0, 3.0, 4.0]), B=np.zeros(1), t=np.zeros(1), N=4)


def test_tsvc2_s452_like_loop_body_uses_index_blocks_hoist():
    """TSVC2 s452: `for nl: for i: a[i] = b[i] + c[i] * (i + 1)`.

    Body uses the inner index directly; the inner loop is still invariant
    w.r.t. the outer `nl` (does not use it), so the inner loop is hoisted
    but the body stays intact.
    """
    sdfg = dace.SDFG("licm_tsvc_s452")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_array("c", [N], dace.float64)

    outer = LoopRegion("outer", "nl < 3", "nl", "nl = 0", "nl = nl + 1")
    sdfg.add_node(outer, is_start_block=True)
    inner = LoopRegion("inner", "i < N", "i", "i = 0", "i = i + 1")
    outer.add_node(inner, is_start_block=True)
    body = inner.add_state("ib", is_start_block=True)
    br = body.add_read("b")
    cr = body.add_read("c")
    aw = body.add_write("a")
    t = body.add_tasklet("indx", {"xb", "xc"}, {"y"}, "y = xb + xc * (i + 1)")
    body.add_edge(br, None, t, "xb", mm.Memlet("b[i]"))
    body.add_edge(cr, None, t, "xc", mm.Memlet("c[i]"))
    body.add_edge(t, "y", aw, None, mm.Memlet("a[i]"))

    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()

    # Inner loop lifts because it never references `nl`; the tasklet stays
    # inside inner because it depends on `i`.
    assert hoisted == 1
    assert sdfg.start_block is inner
    # Body tasklet survives inside inner.
    inner_body = list(inner.nodes())[0]
    assert any(isinstance(n, nodes.Tasklet) for n in inner_body.nodes())

    def py_ref(a, b, c, N, K):
        for nl in range(K):
            for i in range(N):
                a[i] = b[i] + c[i] * (i + 1)

    rng = np.random.default_rng(1)
    _run_and_check(sdfg, py_ref, a=np.zeros(5), b=rng.normal(size=5), c=rng.normal(size=5), N=5, K=2)


# Numpy ports of canonical LLVM `llvm/test/Transforms/LICM/*.ll` tests.
# (LLVM aliasing-focused tests are deliberately omitted — DaCe assumes
# non-aliasing inputs.)


def test_llvm_basictest_scalar_times_literal_hoisted():
    """Port of ``llvm/test/Transforms/LICM/basictest.ll``:
    ``for j in range(N): out[j] = c * 17`` — ``c * 17`` is loop-invariant
    (depends only on a scalar argument) and must be hoisted to the preheader.
    """
    sdfg = dace.SDFG("licm_llvm_basictest")
    sdfg.add_array("c", [1], dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)

    loop = _build_loop(sdfg, "j", "N")
    body = loop.add_state("body", is_start_block=True)
    cr = body.add_read("c")
    tw = body.add_tasklet("mul17", {"x"}, {"y"}, "y = x * 17.0")
    tnode = body.add_access("t")
    body.add_edge(cr, None, tw, "x", mm.Memlet("c[0]"))
    body.add_edge(tw, "y", tnode, None, mm.Memlet("t[0]"))

    ow = body.add_write("outp")
    cpy = body.add_tasklet("cpy", {"ti"}, {"o"}, "o = ti")
    body.add_edge(tnode, None, cpy, "ti", mm.Memlet("t[0]"))
    body.add_edge(cpy, "o", ow, None, mm.Memlet("outp[j]"))

    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()
    assert hoisted == 1
    assert "mul17" not in {t.label for t in _state_tasklets(body)}
    assert len(_preheaders(sdfg, loop)) == 1

    def py_ref(c, outp, N):
        for j in range(N):
            outp[j] = c[0] * 17.0

    _run_and_check(sdfg, py_ref, c=np.array([3.5]), outp=np.zeros(6), N=6)


def test_llvm_hoist_binop_chain_both_hoisted():
    """Port of ``llvm/test/Transforms/LICM/hoist-binop.ll``:
    two chained binary ops whose operands are all loop-invariant should both
    be hoisted. Body: ``u = a * b; v = u + c; out[j] = v``.
    """
    sdfg = dace.SDFG("licm_llvm_hoist_binop")
    sdfg.add_array("a", [1], dace.float64)
    sdfg.add_array("b", [1], dace.float64)
    sdfg.add_array("c", [1], dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    sdfg.add_transient("u", [1], dace.float64)
    sdfg.add_transient("v", [1], dace.float64)

    loop = _build_loop(sdfg, "j", "N")
    body = loop.add_state("body", is_start_block=True)
    ar = body.add_read("a")
    br = body.add_read("b")
    cr = body.add_read("c")
    mul = body.add_tasklet("mul_u", {"x", "y"}, {"r"}, "r = x * y")
    u = body.add_access("u")
    body.add_edge(ar, None, mul, "x", mm.Memlet("a[0]"))
    body.add_edge(br, None, mul, "y", mm.Memlet("b[0]"))
    body.add_edge(mul, "r", u, None, mm.Memlet("u[0]"))

    add = body.add_tasklet("add_v", {"x", "y"}, {"r"}, "r = x + y")
    v = body.add_access("v")
    body.add_edge(u, None, add, "x", mm.Memlet("u[0]"))
    body.add_edge(cr, None, add, "y", mm.Memlet("c[0]"))
    body.add_edge(add, "r", v, None, mm.Memlet("v[0]"))

    ow = body.add_write("outp")
    cpy = body.add_tasklet("cpy", {"ti"}, {"o"}, "o = ti")
    body.add_edge(v, None, cpy, "ti", mm.Memlet("v[0]"))
    body.add_edge(cpy, "o", ow, None, mm.Memlet("outp[j]"))

    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()
    body_labels = {t.label for t in _state_tasklets(body)}
    assert "mul_u" not in body_labels
    assert "add_v" not in body_labels
    assert hoisted >= 2
    pre = _preheaders(sdfg, loop)
    assert len(pre) == 1
    pre_labels = {n.label for n in pre[0].nodes() if isinstance(n, nodes.Tasklet)}
    assert any(lbl.startswith("mul_u") for lbl in pre_labels)
    assert any(lbl.startswith("add_v") for lbl in pre_labels)

    def py_ref(a, b, c, outp, N):
        u = a[0] * b[0]
        v = u + c[0]
        for j in range(N):
            outp[j] = v

    _run_and_check(sdfg, py_ref, a=np.array([2.0]), b=np.array([3.0]), c=np.array([1.5]), outp=np.zeros(5), N=5)


def test_llvm_mustexec_unconditional_load_hoisted():
    """Port of ``llvm/test/Transforms/LICM/hoist-mustexec.ll``:
    an invariant load in the loop's unconditionally-executed start block is
    hoisted. The key property is execution guarantee, not just value
    invariance.
    """
    sdfg = dace.SDFG("licm_llvm_mustexec")
    sdfg.add_array("p", [1], dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    sdfg.add_transient("loaded", [1], dace.float64)

    loop = _build_loop(sdfg, "k", "N")
    body = loop.add_state("body", is_start_block=True)
    pr = body.add_read("p")
    ld = body.add_tasklet("load", {"x"}, {"y"}, "y = x")
    lnode = body.add_access("loaded")
    body.add_edge(pr, None, ld, "x", mm.Memlet("p[0]"))
    body.add_edge(ld, "y", lnode, None, mm.Memlet("loaded[0]"))

    ow = body.add_write("outp")
    use = body.add_tasklet("use", {"v"}, {"o"}, "o = v + 1.0")
    body.add_edge(lnode, None, use, "v", mm.Memlet("loaded[0]"))
    body.add_edge(use, "o", ow, None, mm.Memlet("outp[k]"))

    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()
    assert hoisted == 1
    assert "load" not in {t.label for t in _state_tasklets(body)}
    pre = _preheaders(sdfg, loop)
    assert len(pre) == 1
    assert any(isinstance(n, nodes.Tasklet) and n.label.startswith("load") for n in pre[0].nodes())

    def py_ref(p, outp, N):
        loaded = p[0]
        for k in range(N):
            outp[k] = loaded + 1.0

    _run_and_check(sdfg, py_ref, p=np.array([2.25]), outp=np.zeros(4), N=4)


def test_llvm_hoist_add_sub_chain_hoisted():
    """Port of ``llvm/test/Transforms/LICM/hoist-add-sub.ll``:
    ``for j: out[j] = a + b - c`` — the add-then-sub chain is hoisted.
    """
    sdfg = dace.SDFG("licm_llvm_add_sub")
    sdfg.add_array("a", [1], dace.float64)
    sdfg.add_array("b", [1], dace.float64)
    sdfg.add_array("c", [1], dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    sdfg.add_transient("u", [1], dace.float64)
    sdfg.add_transient("v", [1], dace.float64)

    loop = _build_loop(sdfg, "j", "N")
    body = loop.add_state("body", is_start_block=True)
    ar = body.add_read("a")
    br = body.add_read("b")
    cr = body.add_read("c")
    add = body.add_tasklet("add", {"x", "y"}, {"r"}, "r = x + y")
    u = body.add_access("u")
    body.add_edge(ar, None, add, "x", mm.Memlet("a[0]"))
    body.add_edge(br, None, add, "y", mm.Memlet("b[0]"))
    body.add_edge(add, "r", u, None, mm.Memlet("u[0]"))

    sub = body.add_tasklet("sub", {"x", "y"}, {"r"}, "r = x - y")
    v = body.add_access("v")
    body.add_edge(u, None, sub, "x", mm.Memlet("u[0]"))
    body.add_edge(cr, None, sub, "y", mm.Memlet("c[0]"))
    body.add_edge(sub, "r", v, None, mm.Memlet("v[0]"))

    ow = body.add_write("outp")
    cpy = body.add_tasklet("cpy", {"ti"}, {"o"}, "o = ti")
    body.add_edge(v, None, cpy, "ti", mm.Memlet("v[0]"))
    body.add_edge(cpy, "o", ow, None, mm.Memlet("outp[j]"))

    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()
    assert hoisted >= 2
    body_labels = {t.label for t in _state_tasklets(body)}
    assert "add" not in body_labels and "sub" not in body_labels
    pre = _preheaders(sdfg, loop)
    assert len(pre) == 1
    pre_labels = {n.label for n in pre[0].nodes() if isinstance(n, nodes.Tasklet)}
    assert any(lbl.startswith("add") for lbl in pre_labels)
    assert any(lbl.startswith("sub") for lbl in pre_labels)

    def py_ref(a, b, c, outp, N):
        v = a[0] + b[0] - c[0]
        for j in range(N):
            outp[j] = v

    _run_and_check(sdfg, py_ref, a=np.array([5.0]), b=np.array([2.0]), c=np.array([1.5]), outp=np.zeros(5), N=5)


def test_llvm_hoist_fast_fdiv_hoisted():
    """Port of ``llvm/test/Transforms/LICM/hoist-fast-fdiv.ll``:
    invariant floating-point division ``a / b`` in the loop body is hoisted.
    (Non-trapping fp is an agreed assumption of this pass.)
    """
    sdfg = dace.SDFG("licm_llvm_fdiv")
    sdfg.add_array("a", [1], dace.float64)
    sdfg.add_array("b", [1], dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    sdfg.add_transient("q", [1], dace.float64)

    loop = _build_loop(sdfg, "j", "N")
    body = loop.add_state("body", is_start_block=True)
    ar = body.add_read("a")
    br = body.add_read("b")
    div = body.add_tasklet("fdiv", {"x", "y"}, {"r"}, "r = x / y")
    q = body.add_access("q")
    body.add_edge(ar, None, div, "x", mm.Memlet("a[0]"))
    body.add_edge(br, None, div, "y", mm.Memlet("b[0]"))
    body.add_edge(div, "r", q, None, mm.Memlet("q[0]"))

    ow = body.add_write("outp")
    cpy = body.add_tasklet("cpy", {"ti"}, {"o"}, "o = ti")
    body.add_edge(q, None, cpy, "ti", mm.Memlet("q[0]"))
    body.add_edge(cpy, "o", ow, None, mm.Memlet("outp[j]"))

    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()
    assert hoisted == 1
    assert "fdiv" not in {t.label for t in _state_tasklets(body)}
    pre = _preheaders(sdfg, loop)
    assert len(pre) == 1
    assert any(isinstance(n, nodes.Tasklet) and n.label.startswith("fdiv") for n in pre[0].nodes())

    def py_ref(a, b, outp, N):
        q = a[0] / b[0]
        for j in range(N):
            outp[j] = q

    _run_and_check(sdfg, py_ref, a=np.array([7.0]), b=np.array([2.0]), outp=np.zeros(5), N=5)


def test_llvm_call_hoisting_pure_math_call_hoisted():
    """Port of ``llvm/test/Transforms/LICM/call-hoisting.ll``:
    an invariant pure call such as ``math.sin(x)`` is hoisted.
    """
    sdfg = dace.SDFG("licm_llvm_call")
    sdfg.add_array("x", [1], dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    sdfg.add_transient("s", [1], dace.float64)

    loop = _build_loop(sdfg, "j", "N")
    body = loop.add_state("body", is_start_block=True)
    xr = body.add_read("x")
    t = body.add_tasklet("sine", {"v"}, {"r"}, "r = math.sin(v)")
    s = body.add_access("s")
    body.add_edge(xr, None, t, "v", mm.Memlet("x[0]"))
    body.add_edge(t, "r", s, None, mm.Memlet("s[0]"))

    ow = body.add_write("outp")
    cpy = body.add_tasklet("cpy", {"ti"}, {"o"}, "o = ti")
    body.add_edge(s, None, cpy, "ti", mm.Memlet("s[0]"))
    body.add_edge(cpy, "o", ow, None, mm.Memlet("outp[j]"))

    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()
    assert hoisted == 1
    assert "sine" not in {t.label for t in _state_tasklets(body)}
    pre = _preheaders(sdfg, loop)
    assert len(pre) == 1
    assert any(isinstance(n, nodes.Tasklet) and n.label.startswith("sine") for n in pre[0].nodes())

    def py_ref(x, outp, N):
        s = math.sin(x[0])
        for j in range(N):
            outp[j] = s

    _run_and_check(sdfg, py_ref, x=np.array([0.75]), outp=np.zeros(5), N=5)


def test_llvm_expr_reassociate_four_operand_chain_hoisted():
    """Port of ``llvm/test/Transforms/LICM/expr-reassociate.ll``:
    a four-operand invariant chain ``((a + b) + c) + d`` hoists in full
    when invariance is exposed explicitly in the dataflow.
    """
    sdfg = dace.SDFG("licm_llvm_reassoc")
    sdfg.add_array("a", [1], dace.float64)
    sdfg.add_array("b", [1], dace.float64)
    sdfg.add_array("c", [1], dace.float64)
    sdfg.add_array("d", [1], dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    sdfg.add_transient("ab", [1], dace.float64)
    sdfg.add_transient("abc", [1], dace.float64)
    sdfg.add_transient("abcd", [1], dace.float64)

    loop = _build_loop(sdfg, "j", "N")
    body = loop.add_state("body", is_start_block=True)
    ar = body.add_read("a")
    br = body.add_read("b")
    cr = body.add_read("c")
    dr = body.add_read("d")

    t1 = body.add_tasklet("add_ab", {"x", "y"}, {"r"}, "r = x + y")
    ab = body.add_access("ab")
    body.add_edge(ar, None, t1, "x", mm.Memlet("a[0]"))
    body.add_edge(br, None, t1, "y", mm.Memlet("b[0]"))
    body.add_edge(t1, "r", ab, None, mm.Memlet("ab[0]"))

    t2 = body.add_tasklet("add_abc", {"x", "y"}, {"r"}, "r = x + y")
    abc = body.add_access("abc")
    body.add_edge(ab, None, t2, "x", mm.Memlet("ab[0]"))
    body.add_edge(cr, None, t2, "y", mm.Memlet("c[0]"))
    body.add_edge(t2, "r", abc, None, mm.Memlet("abc[0]"))

    t3 = body.add_tasklet("add_abcd", {"x", "y"}, {"r"}, "r = x + y")
    abcd = body.add_access("abcd")
    body.add_edge(abc, None, t3, "x", mm.Memlet("abc[0]"))
    body.add_edge(dr, None, t3, "y", mm.Memlet("d[0]"))
    body.add_edge(t3, "r", abcd, None, mm.Memlet("abcd[0]"))

    ow = body.add_write("outp")
    cpy = body.add_tasklet("cpy", {"ti"}, {"o"}, "o = ti")
    body.add_edge(abcd, None, cpy, "ti", mm.Memlet("abcd[0]"))
    body.add_edge(cpy, "o", ow, None, mm.Memlet("outp[j]"))

    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()
    assert hoisted >= 3
    body_labels = {t.label for t in _state_tasklets(body)}
    for lbl in ("add_ab", "add_abc", "add_abcd"):
        assert lbl not in body_labels
    pre = _preheaders(sdfg, loop)
    assert len(pre) == 1
    pre_labels = {n.label for n in pre[0].nodes() if isinstance(n, nodes.Tasklet)}
    for lbl in ("add_ab", "add_abc", "add_abcd"):
        assert any(p.startswith(lbl) for p in pre_labels)

    def py_ref(a, b, c, d, outp, N):
        s = ((a[0] + b[0]) + c[0]) + d[0]
        for j in range(N):
            outp[j] = s

    _run_and_check(
        sdfg, py_ref, a=np.array([1.0]), b=np.array([2.0]), c=np.array([3.0]), d=np.array([4.0]), outp=np.zeros(5), N=5
    )


def test_llvm_infinite_loops_style_while_loop_hoisted():
    """Port of ``llvm/test/Transforms/LICM/infinite_loops.ll``:
    a bounded-via-condition-only loop (no init/update) with an invariant
    body tasklet still hoists the invariant. Here we express it as a
    ``LoopRegion`` whose ``loop_condition`` is a plain symbol comparison
    with an external counter managed outside the region.
    """
    sdfg = dace.SDFG("licm_llvm_while")
    sdfg.add_array("a", [1], dace.float64)
    sdfg.add_array("b", [1], dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)

    # Plain loop region with symbolic counter ``i`` initialized outside the
    # loop; update is done inside by an interstate edge (while-style).
    loop = LoopRegion(
        "while_loop", condition_expr="i < N", loop_var="i", initialize_expr="i = 0", update_expr="i = i + 1"
    )
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    ar = body.add_read("a")
    br = body.add_read("b")
    tw = body.add_tasklet("mul", {"x", "y"}, {"r"}, "r = x * y")
    tnode = body.add_access("t")
    body.add_edge(ar, None, tw, "x", mm.Memlet("a[0]"))
    body.add_edge(br, None, tw, "y", mm.Memlet("b[0]"))
    body.add_edge(tw, "r", tnode, None, mm.Memlet("t[0]"))
    ow = body.add_write("outp")
    cpy = body.add_tasklet("cpy", {"ti"}, {"o"}, "o = ti")
    body.add_edge(tnode, None, cpy, "ti", mm.Memlet("t[0]"))
    body.add_edge(cpy, "o", ow, None, mm.Memlet("outp[i]"))

    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()
    assert hoisted == 1
    assert "mul" not in {t.label for t in _state_tasklets(body)}
    pre = _preheaders(sdfg, loop)
    assert len(pre) == 1
    assert any(isinstance(n, nodes.Tasklet) and n.label.startswith("mul") for n in pre[0].nodes())

    def py_ref(a, b, outp, N):
        t = a[0] * b[0]
        i = 0
        while i < N:
            outp[i] = t
            i += 1

    _run_and_check(sdfg, py_ref, a=np.array([3.0]), b=np.array([2.5]), outp=np.zeros(6), N=6)


def test_llvm_hoist_invariant_load_multi_consumer():
    """Port of ``llvm/test/Transforms/LICM/hoist-invariant-load.ll``:
    one invariant load, two in-loop consumers. After LICM the load lives in
    the preheader and both consumers read from the same transient.
    """
    sdfg = dace.SDFG("licm_llvm_invload")
    sdfg.add_array("p", [1], dace.float64)
    sdfg.add_array("outp1", [N], dace.float64)
    sdfg.add_array("outp2", [N], dace.float64)
    sdfg.add_transient("loaded", [1], dace.float64)

    loop = _build_loop(sdfg, "k", "N")
    body = loop.add_state("body", is_start_block=True)
    pr = body.add_read("p")
    ld = body.add_tasklet("load", {"x"}, {"y"}, "y = x")
    lnode = body.add_access("loaded")
    body.add_edge(pr, None, ld, "x", mm.Memlet("p[0]"))
    body.add_edge(ld, "y", lnode, None, mm.Memlet("loaded[0]"))

    o1 = body.add_write("outp1")
    u1 = body.add_tasklet("u1", {"v"}, {"o"}, "o = v + 1.0")
    body.add_edge(lnode, None, u1, "v", mm.Memlet("loaded[0]"))
    body.add_edge(u1, "o", o1, None, mm.Memlet("outp1[k]"))

    o2 = body.add_write("outp2")
    u2 = body.add_tasklet("u2", {"v"}, {"o"}, "o = v * 2.0")
    body.add_edge(lnode, None, u2, "v", mm.Memlet("loaded[0]"))
    body.add_edge(u2, "o", o2, None, mm.Memlet("outp2[k]"))

    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()
    assert hoisted == 1
    assert "load" not in {t.label for t in _state_tasklets(body)}
    pre = _preheaders(sdfg, loop)
    assert len(pre) == 1
    assert any(isinstance(n, nodes.Tasklet) and n.label.startswith("load") for n in pre[0].nodes())

    def py_ref(p, outp1, outp2, N):
        v = p[0]
        for k in range(N):
            outp1[k] = v + 1.0
            outp2[k] = v * 2.0

    _run_and_check(sdfg, py_ref, p=np.array([1.5]), outp1=np.zeros(4), outp2=np.zeros(4), N=4)


def test_llvm_gep_reassociate_map_scope_invariant_load():
    """Port spirit of ``llvm/test/Transforms/LICM/gep-reassociate.ll``:
    inside a Map scope, an address-invariant load (subset uses no map param)
    is pulled outside the map. Maps in DaCe play the role of the loop.
    """
    sdfg = dace.SDFG("licm_llvm_gep_map")
    sdfg.add_array("base", [1], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    sdfg.add_transient("scalar_b", [1], dace.float64)

    state = sdfg.add_state("st", is_start_block=True)
    me, mx = state.add_map("m", {"i": "0:N"})
    basep = state.add_read("base")
    br = state.add_read("b")
    ow = state.add_write("outp")

    ld = state.add_tasklet("load_base", {"x"}, {"y"}, "y = x")
    lnode = state.add_access("scalar_b")
    use = state.add_tasklet("use", {"xb", "xl"}, {"o"}, "o = xb + xl")

    state.add_memlet_path(basep, me, ld, dst_conn="x", memlet=mm.Memlet("base[0]"))
    state.add_edge(ld, "y", lnode, None, mm.Memlet("scalar_b[0]"))
    state.add_edge(lnode, None, use, "xl", mm.Memlet("scalar_b[0]"))
    state.add_memlet_path(br, me, use, dst_conn="xb", memlet=mm.Memlet("b[i]"))
    state.add_memlet_path(use, mx, ow, src_conn="o", memlet=mm.Memlet("outp[i]"))

    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()
    assert hoisted == 1
    sdict = state.scope_dict()
    # load_base must end up outside the map scope.
    assert not any(t.label == "load_base" for t in state.nodes() if isinstance(t, nodes.Tasklet) and sdict.get(t) is me)

    def py_ref(base, b, outp, N):
        bv = base[0]
        for i in range(N):
            outp[i] = b[i] + bv

    _run_and_check(sdfg, py_ref, base=np.array([10.0]), b=np.arange(6, dtype=np.float64), outp=np.zeros(6), N=6)


_LICM_N = dace.symbol("_LICM_N")


@dace.program
def _map_invariant_scalar_kernel(a: dace.float64[_LICM_N], b: dace.float64[_LICM_N], c: dace.float64[_LICM_N]):
    m = _LICM_N // 2
    for j in range(_LICM_N // 2):
        for i in range(m):
            a[i] = a[i] + b[i + m - j - 1] * c[j]


# Reproducer: fix(canonicalize): correctness fixes in LICM, move-if, symbol-prop, split-tasklets (aaed2278a9)
def test_map_invariant_scalar_read_hoist_uses_inner_memlet():
    """Reproducer (TSVC s176): hoisting a map-invariant scalar read (``c[j]``) out
    of a map must use the inner edge's single-element memlet, not the MapEntry's
    whole-array memlet -- the latter fed the scalar-copy tasklet a pointer and
    produced a malformed ``_out = _in`` that failed to compile."""
    from dace.transformation.interstate import LoopToMap

    n = 64
    rng = np.random.default_rng(0)
    base = {name: rng.random(n) for name in "abc"}

    sdfg = _map_invariant_scalar_kernel.to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(LoopToMap)  # inner i-loop -> map, enabling the map-scope hoist
    LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()

    a_ref = base["a"].copy()
    b, c, m = base["b"], base["c"], n // 2
    for j in range(n // 2):
        for i in range(m):
            a_ref[i] = a_ref[i] + b[i + m - j - 1] * c[j]

    got = {name: arr.copy() for name, arr in base.items()}
    sdfg(**got, _LICM_N=n)  # must compile (the bug was a compile failure) and match
    assert np.allclose(got["a"], a_ref)


_N, _M, _K = (dace.symbol(s) for s in "NMK")


@dace.program
def _scatter_rows(idx: dace.int64[_N], b: dace.float64[_N, _M], a: dace.float64[_K, _M]):
    for i in range(_N):
        for j in range(_M):
            a[idx[i], j] = a[idx[i], j] + b[i, j]


def test_a_data_indexed_row_accumulation_canonicalizes_correctly():
    """A scatter through an index array read on an interstate edge keeps its result through canonicalization."""
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = _scatter_rows.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    rng = np.random.default_rng(1)
    idx, b, a = rng.integers(0, 4, 6), rng.random((6, 5)), rng.random((4, 5))
    expected = a.copy()
    for i in range(6):
        expected[idx[i]] += b[i]
    sdfg(idx=idx, b=b, a=a, N=6, M=5, K=4)
    assert np.allclose(a, expected)


def test_an_assignment_the_loop_condition_reads_stays_in_the_loop():
    """``done = 0; while done == 0: A[0] += 1; done = 1``: ``done = 1`` reads nothing the loop changes, but the
    condition reads ``done``; moved before the loop, the body would never run (cp2k's convergence loop)."""
    sdfg = dace.SDFG("licm_condition_flag")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_symbol("done", dace.int64)
    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion("converge", condition_expr="done == 0")
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge(assignments={"done": "0"}))
    body = loop.add_state("body", is_start_block=True)
    t = body.add_tasklet("inc", {"a"}, {"b"}, "b = a + 1.0")
    body.add_edge(body.add_read("A"), None, t, "a", mm.Memlet("A[0]"))
    body.add_edge(t, "b", body.add_write("A"), None, mm.Memlet("A[0]"))
    loop.add_edge(body, loop.add_state("tail"), dace.InterstateEdge(assignments={"done": "1"}))
    sdfg.add_edge(loop, sdfg.add_state("after"), dace.InterstateEdge())
    LoopInvariantCodeMotion().apply_pass(sdfg, {})
    a = np.zeros(1)
    sdfg(A=a)
    assert a[0] == 1.0


def test_an_ordering_edge_into_an_input_is_not_a_write():
    """State fusion orders two reads of an input scalar with an empty-memlet edge; that edge writes nothing, so
    the tasklet reading the scalar is still invariant (channel_flow's ``dx * dy`` stayed in its while loop)."""
    sdfg = dace.SDFG("licm_ordering_edge")
    sdfg.add_scalar("a", dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)
    loop = _build_loop(sdfg, "i", "N")
    body = loop.add_state("body", is_start_block=True)
    first = body.add_read("a")
    second = body.add_access("a")
    body.add_nedge(first, second, mm.Memlet())
    tw = body.add_tasklet("twice", {"x"}, {"y"}, "y = 2.0 * x")
    tnode = body.add_access("t")
    body.add_edge(second, None, tw, "x", mm.Memlet("a"))
    body.add_edge(tw, "y", tnode, None, mm.Memlet("t[0]"))
    cpy = body.add_tasklet("cpy", {"ti"}, {"o"}, "o = ti")
    body.add_edge(tnode, None, cpy, "ti", mm.Memlet("t[0]"))
    body.add_edge(cpy, "o", body.add_write("outp"), None, mm.Memlet("outp[i]"))
    sdfg.validate()

    assert LoopInvariantCodeMotion().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert "twice" not in {t.label for t in _state_tasklets(body)}

    def py_ref(a, outp, N):
        for i in range(N):
            outp[i] = 2.0 * a

    _run_and_check(sdfg, py_ref, a=np.float64(1.25), outp=np.zeros(5), N=5)


def nested_map_with_inner_invariant(outer: str, invariant_in: str):
    """``map i { map j { t = a[i] (or c[0]) * 2; out[i, j] = t + b[j] } }``: ``t`` is invariant in ``j`` only, or in
    the whole nest when it reads ``c[0]``."""
    sdfg = dace.SDFG(f"licm_nest_{invariant_in}_{outer.replace(':', '_')}")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [K], dace.float64)
    sdfg.add_array("c", [1], dace.float64)
    sdfg.add_array("outp", [N, K], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    state = sdfg.add_state("st", is_start_block=True)
    mi, xi = state.add_map("mi", {"i": outer})
    mj, xj = state.add_map("mj", {"j": "0:K"})
    src, subset = ("a", "a[i]") if invariant_in == "j" else ("c", "c[0]")
    tw = state.add_tasklet("twice", {"x"}, {"y"}, "y = 2.0 * x")
    tnode = state.add_access("t")
    add = state.add_tasklet("add", {"ti", "bj"}, {"o"}, "o = ti + bj")
    state.add_memlet_path(state.add_read(src), mi, mj, tw, dst_conn="x", memlet=mm.Memlet(subset))
    state.add_edge(tw, "y", tnode, None, mm.Memlet("t"))
    state.add_edge(tnode, None, add, "ti", mm.Memlet("t"))
    state.add_memlet_path(state.add_read("b"), mi, mj, add, dst_conn="bj", memlet=mm.Memlet("b[j]"))
    state.add_memlet_path(add, xj, xi, state.add_write("outp"), src_conn="o", memlet=mm.Memlet("outp[i, j]"))
    sdfg.validate()
    return sdfg, state, mi, mj


def nest_reference(a, b, c, outp, N, K):
    for i in range(N):
        for j in range(K):
            outp[i, j] = 2.0 * a[i] + b[j]


def run_nest(sdfg, reference=nest_reference):
    n, k = 6, 5
    _run_and_check(sdfg, reference, a=np.arange(n, dtype=np.float64), b=np.arange(k, dtype=np.float64) + 0.5,
                   c=np.array([3.0]), outp=np.zeros((n, k)), N=n, K=k)  # fmt: skip


def test_a_tasklet_invariant_in_the_inner_map_only_keeps_the_nest_whole():
    """Canonical LICM never lands a tasklet between ``map i`` and ``map j``: the nest stays one 2-D kernel on GPU."""
    sdfg, state, mi, mj = nested_map_with_inner_invariant("0:N", "j")
    assert LoopInvariantCodeMotion().apply_pass(sdfg, {}) is None
    sdfg.validate()
    twice = next(n for n in state.nodes() if isinstance(n, nodes.Tasklet) and n.label == "twice")
    assert state.scope_dict()[twice] is mj
    assert state.scope_dict()[mj] is mi
    run_nest(sdfg)


def test_a_tasklet_invariant_in_the_whole_nest_leaves_both_maps():
    sdfg, state, mi, mj = nested_map_with_inner_invariant("0:N", "nest")
    assert LoopInvariantCodeMotion().apply_pass(sdfg, {}) == 2
    sdfg.validate()
    twice = next(n for n in state.nodes() if isinstance(n, nodes.Tasklet) and n.label.startswith("twice"))
    assert state.scope_dict()[twice] is None
    assert state.scope_dict()[mj] is mi

    def reference(a, b, c, outp, N, K):
        for i in range(N):
            for j in range(K):
                outp[i, j] = 2.0 * c[0] + b[j]

    run_nest(sdfg, reference)


def test_the_cpu_specialization_splits_a_nest_whose_outer_map_feeds_the_team():
    """On CPU ``map i`` alone opens the OpenMP team, so with enough ``i`` trips ``t`` is computed once per ``i``."""
    sdfg, state, mi, mj = nested_map_with_inner_invariant("0:N", "j")
    mi.map.schedule = dace.ScheduleType.CPU_Multicore
    assert SplitInvariantMapNests().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    twice = next(n for n in state.nodes() if isinstance(n, nodes.Tasklet) and n.label.startswith("twice"))
    assert state.scope_dict()[twice] is mi
    run_nest(sdfg)


def test_the_cpu_specialization_keeps_a_nest_whose_outer_map_has_few_trips():
    """Two ``i`` trips leave most threads idle: the nest stays whole so the team can share out ``(i, j)``."""
    sdfg, state, mi, mj = nested_map_with_inner_invariant("0:2", "j")
    mi.map.schedule = dace.ScheduleType.CPU_Multicore
    assert SplitInvariantMapNests().apply_pass(sdfg, {}) is None
    twice = next(n for n in state.nodes() if isinstance(n, nodes.Tasklet) and n.label == "twice")
    assert state.scope_dict()[twice] is mj


def test_an_ordering_edge_into_an_invariant_tasklet_does_not_pin_it():
    """An empty-memlet edge from an array the loop writes orders the tasklet after that write; its value does not
    depend on it, so the tasklet is still hoisted and the edge stays behind (channel_flow's ``rho * dx`` after ``u``)."""
    sdfg = dace.SDFG("licm_ordering_into_tasklet")
    sdfg.add_scalar("a", dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)
    loop = _build_loop(sdfg, "i", "N")
    body = loop.add_state("body", is_start_block=True)
    fill = body.add_tasklet("fill", {}, {"o"}, "o = 1.0")
    written = body.add_write("outp")
    body.add_edge(fill, "o", written, None, mm.Memlet("outp[i]"))
    tw = body.add_tasklet("twice", {"x"}, {"y"}, "y = 2.0 * x")
    body.add_nedge(written, tw, mm.Memlet())
    tnode = body.add_access("t")
    body.add_edge(body.add_read("a"), None, tw, "x", mm.Memlet("a"))
    body.add_edge(tw, "y", tnode, None, mm.Memlet("t[0]"))
    add = body.add_tasklet("add", {"ti", "oi"}, {"o"}, "o = ti + oi")
    body.add_edge(tnode, None, add, "ti", mm.Memlet("t[0]"))
    body.add_edge(written, None, add, "oi", mm.Memlet("outp[i]"))
    body.add_edge(add, "o", body.add_write("outp"), None, mm.Memlet("outp[i]"))
    sdfg.validate()

    assert LoopInvariantCodeMotion().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert "twice" not in {t.label for t in _state_tasklets(body)}

    def py_ref(a, outp, N):
        for i in range(N):
            outp[i] = 2.0 * a + 1.0

    _run_and_check(sdfg, py_ref, a=np.float64(0.75), outp=np.zeros(5), N=5)


def test_an_ordering_tasklet_stays_between_the_writes_it_orders():
    """``for i: outp[i] = 1; outp[i] = d[i]``, the second write ordered after the first by an empty tasklet between
    them (an inlined nest's ``aa_order``). The tasklet has no value inputs, but it writes nothing either: hoisted,
    the two writes lost their order and the fill overwrote the diagonal (tsvc_2_s2102). It stays."""
    sdfg = dace.SDFG("licm_ordering_tasklet_stays")
    sdfg.add_array("d", [N], dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)
    loop = _build_loop(sdfg, "i", "N")
    body = loop.add_state("body", is_start_block=True)
    fill = body.add_tasklet("fill", {}, {"o"}, "o = 1.0")
    filled = body.add_write("outp")
    body.add_edge(fill, "o", filled, None, mm.Memlet("outp[i]"))
    order = body.add_tasklet("outp_order", {}, {}, "")
    body.add_nedge(filled, order, mm.Memlet())
    load = body.add_tasklet("load", {"x"}, {"y"}, "y = x")
    tnode = body.add_access("t")
    body.add_edge(body.add_read("d"), None, load, "x", mm.Memlet("d[i]"))
    body.add_edge(load, "y", tnode, None, mm.Memlet("t[0]"))
    body.add_nedge(order, tnode, mm.Memlet())
    store = body.add_tasklet("store", {"x"}, {"y"}, "y = x")
    body.add_edge(tnode, None, store, "x", mm.Memlet("t[0]"))
    body.add_edge(store, "y", body.add_write("outp"), None, mm.Memlet("outp[i]"))
    sdfg.validate()

    assert not LoopInvariantCodeMotion().apply_pass(sdfg, {})
    assert "outp_order" in {t.label for t in _state_tasklets(body)}

    def py_ref(d, outp, N):
        for i in range(N):
            outp[i] = d[i]

    _run_and_check(sdfg, py_ref, d=np.arange(5, dtype=np.float64) + 2.0, outp=np.zeros(5), N=5)


def test_an_ordering_tasklet_writing_a_token_stays_in_the_loop():
    """# Reproducer: tactics replay conv2d_gn_scale_maxpool_clamp. An ordering tasklet after the fill orders the store
    through a token pair: its out-edge carries the token, not a value. Hoisted, it wrote the token in the preheader
    while the store still read it in the body, one token across two states ("Token is reused"). It stays."""
    sdfg = dace.SDFG("licm_ordering_tasklet_token_stays")
    sdfg.add_array("d", [N], dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    loop = _build_loop(sdfg, "i", "N")
    body = loop.add_state("body", is_start_block=True)
    fill = body.add_tasklet("fill", {}, {"o"}, "o = 1.0")
    filled = body.add_write("outp")
    body.add_edge(fill, "o", filled, None, mm.Memlet("outp[i]"))
    order = body.add_tasklet("outp_order", {}, {}, "")
    body.add_nedge(filled, order, mm.Memlet())
    store = body.add_tasklet("store", {"x"}, {"y"}, "y = x")
    body.add_edge(body.add_read("d"), None, store, "x", mm.Memlet("d[i]"))
    body.add_edge(store, "y", body.add_write("outp"), None, mm.Memlet("outp[i]"))
    body.add_order(order, store)
    sdfg.validate()

    LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()
    assert "outp_order" in {t.label for t in _state_tasklets(body)}

    def py_ref(d, outp, N):
        for i in range(N):
            outp[i] = d[i]

    _run_and_check(sdfg, py_ref, d=np.arange(5, dtype=np.float64) + 2.0, outp=np.zeros(5), N=5)


def test_a_constant_inside_a_map_in_a_loop_leaves_through_the_map():
    """``for k: map i: t = 2; outp[i] = a[i] * t + k``: the constant tasklet sits inside the map. Moved straight to the
    loop's preheader it would leave ``t`` inside the map without a producer; it leaves the map first instead."""
    sdfg = dace.SDFG("licm_constant_in_a_map")
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)
    loop = _build_loop(sdfg, "k", "K")
    body = loop.add_state("body", is_start_block=True)
    entry, exit_node = body.add_map("m", {"i": "0:N"})
    const = body.add_tasklet("const", {}, {"o"}, "o = 2.0")
    use = body.add_tasklet("use", {"x", "s"}, {"y"}, "y = x * s + k")
    tnode = body.add_access("t")
    body.add_nedge(entry, const, mm.Memlet())
    body.add_edge(const, "o", tnode, None, mm.Memlet("t[0]"))
    body.add_edge(tnode, None, use, "s", mm.Memlet("t[0]"))
    body.add_memlet_path(body.add_read("a"), entry, use, dst_conn="x", memlet=mm.Memlet("a[i]"))
    body.add_memlet_path(use, exit_node, body.add_write("outp"), src_conn="y", memlet=mm.Memlet("outp[i]"))
    sdfg.validate()

    LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()

    def py_ref(a, outp, N, K):
        for k in range(K):
            outp[:] = a * 2.0 + k

    _run_and_check(sdfg, py_ref, a=np.arange(5.0), outp=np.zeros(5), N=5, K=3)


def loop_reading(name: str, written_in_loop: bool) -> tuple[dace.SDFG, LoopRegion]:
    """``for i: t = A[0]; outp[i] = t``, and ``A[i] = 1`` in the loop too when ``written_in_loop``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)
    loop = _build_loop(sdfg, "i", "4")
    body = loop.add_state("body", is_start_block=True)
    load = body.add_tasklet("ld", {"x": None}, {"y": None}, "y = x")
    t = body.add_access("t")
    body.add_edge(body.add_read("A"), None, load, "x", mm.Memlet("A[0]"))
    body.add_edge(load, "y", t, None, mm.Memlet("t[0]"))
    if written_in_loop:
        one = body.add_tasklet("one", {}, {"z": None}, "z = 1.0")
        body.add_edge(one, "z", body.add_write("A"), None, mm.Memlet("A[i]"))
    copy = body.add_tasklet("cpy", {"ti": None}, {"o": None}, "o = ti")
    body.add_edge(t, None, copy, "ti", mm.Memlet("t[0]"))
    body.add_edge(copy, "o", body.add_write("outp"), None, mm.Memlet("outp[i]"))
    sdfg.validate()
    return sdfg, loop


def test_the_loop_query_answers_as_the_hoist_does_and_changes_nothing():
    invariant, loop = loop_reading("licm_query_invariant", written_in_loop=False)
    aliased, aliased_loop = loop_reading("licm_query_aliased", written_in_loop=True)
    before = (invariant.to_json(), aliased.to_json())

    answers = (loop_has_invariant_code(loop), loop_has_invariant_code(aliased_loop))

    assert answers == (True, False)
    assert (invariant.to_json(), aliased.to_json()) == before, "the query must not change the program"
    assert (hoist_loop_region(loop), hoist_loop_region(aliased_loop)) == (1, 0)


def test_the_map_query_answers_as_the_hoist_does_and_changes_nothing():
    sdfg = dace.SDFG("licm_map_query")
    sdfg.add_array("a", [1], dace.float64)
    sdfg.add_array("outp", [N], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)
    state = sdfg.add_state("st", is_start_block=True)
    me, mx = state.add_map("m", {"i": "0:N"})
    double = state.add_tasklet("dbl", {"x": None}, {"y": None}, "y = 2.0 * x")
    t = state.add_access("t")
    copy = state.add_tasklet("cpy", {"ti": None}, {"o": None}, "o = ti")
    state.add_memlet_path(state.add_read("a"), me, double, dst_conn="x", memlet=mm.Memlet("a[0]"))
    state.add_edge(double, "y", t, None, mm.Memlet("t[0]"))
    state.add_edge(t, None, copy, "ti", mm.Memlet("t[0]"))
    state.add_memlet_path(copy, mx, state.add_write("outp"), src_conn="o", memlet=mm.Memlet("outp[i]"))
    sdfg.validate()
    before = sdfg.to_json()

    found = map_has_invariant_code(state, me, me)

    assert found and sdfg.to_json() == before, "the query must not change the program"
    assert hoist_map_scope(state, me, me) == 1
    assert not map_has_invariant_code(state, me, me), "after the hoist nothing invariant is left"
    sdfg.validate()


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_a_tasklet_reading_a_value_the_enclosing_map_writes_keeps_its_producer():
    """On CPU the inner map's invariant ``y = s * 2`` leaves ``map j`` for ``map i``, whose body writes ``s`` per ``i``.
    The hoisted tasklet reads that ``s`` node itself: a fresh read of ``s`` outside both maps would read it before the
    write and pull ``map j`` out of ``map i`` (xsbench, ``Illegal memlet between disjoint scopes``)."""
    sdfg = dace.SDFG("licm_scoped_source")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [K], dace.float64)
    sdfg.add_array("outp", [N, K], dace.float64)
    sdfg.add_transient("s", [1], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)
    state = sdfg.add_state("st", is_start_block=True)
    mi, xi = state.add_map("mi", {"i": "0:N"})
    mj, xj = state.add_map("mj", {"j": "0:K"})
    produce = state.add_tasklet("produce", {"x": None}, {"y": None}, "y = x + 1.0")
    value = state.add_access("s")
    twice = state.add_tasklet("twice", {"x": None}, {"y": None}, "y = x * 2.0")
    doubled = state.add_access("t")
    keep = state.add_tasklet("keep", {"x": None, "z": None}, {"y": None}, "y = x + z")
    state.add_memlet_path(state.add_read("a"), mi, produce, dst_conn="x", memlet=mm.Memlet("a[i]"))
    state.add_edge(produce, "y", value, None, mm.Memlet("s[0]"))
    state.add_memlet_path(value, mj, twice, dst_conn="x", memlet=mm.Memlet("s[0]"))
    state.add_edge(twice, "y", doubled, None, mm.Memlet("t[0]"))
    state.add_edge(doubled, None, keep, "x", mm.Memlet("t[0]"))
    state.add_memlet_path(state.add_read("b"), mi, mj, keep, dst_conn="z", memlet=mm.Memlet("b[j]"))
    state.add_memlet_path(keep, xj, xi, state.add_write("outp"), src_conn="y", memlet=mm.Memlet("outp[i, j]"))
    mi.map.schedule = dace.ScheduleType.CPU_Multicore
    sdfg.validate()

    assert SplitInvariantMapNests().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    hoisted = next(n for n in state.nodes() if isinstance(n, nodes.Tasklet) and n.label.startswith("twice"))
    assert state.scope_dict()[hoisted] is mi
    assert state.scope_dict()[mj] is mi

    def reference(a, b, outp, N, K):
        for i in range(N):
            for j in range(K):
                outp[i, j] = 2.0 * (a[i] + 1.0) + b[j]

    n, k = 6, 5
    _run_and_check(sdfg, reference, a=np.arange(n, dtype=np.float64), b=np.arange(k, dtype=np.float64) + 0.5,
                   outp=np.zeros((n, k)), N=n, K=k)  # fmt: skip


def test_a_hoisted_read_stays_after_the_write_of_its_data():
    """Reproducer (bdf_newton_krylov): ``c[i] = a[i] + 1``, then ``b[i] = a[i] / c[0]`` in one state. The hoisted read
    of ``c[0]`` got an access node of its own, with no order after the write of ``c``."""
    sdfg = dace.SDFG("hoisted_read_after_write")
    for name in "abc":
        sdfg.add_array(name, [8], dace.float64)
    sdfg.add_scalar("first", dace.float64, transient=True)
    state = sdfg.add_state()
    written = state.add_access("c")
    state.add_mapped_tasklet(
        "write",
        {"i": "0:8"},
        {"x": dace.Memlet("a[i]")},
        "y = x + 1.0",
        {"y": dace.Memlet("c[i]")},
        external_edges=True,
        output_nodes={"c": written},
    )
    entry, exit_ = state.add_map("divide", {"i": "0:8"})
    read = state.add_tasklet("read", {"x"}, {"y"}, "y = x")
    divide = state.add_tasklet("divide", {"x", "z"}, {"y"}, "y = x / z")
    first = state.add_access("first")
    state.add_memlet_path(written, entry, read, dst_conn="x", memlet=dace.Memlet("c[0]"))
    state.add_edge(read, "y", first, None, dace.Memlet("first[0]"))
    state.add_edge(first, None, divide, "z", dace.Memlet("first[0]"))
    state.add_memlet_path(state.add_read("a"), entry, divide, dst_conn="x", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(divide, exit_, state.add_write("b"), src_conn="y", memlet=dace.Memlet("b[i]"))
    sdfg.validate()

    assert hoist_map_scope(state, entry, entry) == 1
    sdfg.validate()
    hoisted = next(n for n in state.nodes() if isinstance(n, nodes.Tasklet) and n.label == "read_licm")
    assert nx.has_path(state.nx, written, hoisted)
    a, b, c = np.arange(1.0, 9.0), np.zeros(8), np.full(8, 100.0)
    sdfg(a=a, b=b, c=c)
    np.testing.assert_array_equal(b, a / 2.0)


# Reproducer (never remove): LICM stored ahead of a loop that makes no trip, changing what its own condition reads
def test_a_visible_store_stays_in_a_loop_that_may_make_no_trip():
    @dace.program
    def no_trip(s: dace.float64[1], b: dace.float64[1], out: dace.float64[N], n: dace.int32):
        while s[0] < 1.0:
            s[0] = 2.0
            b[0] = b[0] + 1.0
        for i in range(n):
            for k in range(N):
                out[k] = 3.0

    sdfg = no_trip.to_sdfg(simplify=True)
    LoopInvariantCodeMotion().apply_pass(sdfg, {})
    s, b, out = np.full(1, 5.0), np.zeros(1), np.zeros(4)
    sdfg(s=s, b=b, out=out, n=0, N=4)
    assert s[0] == 5.0 and b[0] == 0.0 and not out.any()


# Reproducer (never remove): LICM moved a loop nest from behind a ``break`` to before the loop
def test_a_block_behind_a_break_stays_behind_it():
    @dace.program
    def behind_break(a: dace.float64[N], out: dace.float64[N]):
        for i in range(8):
            if a[i] > 0:
                break
            for k in range(N):
                out[k] = 1.0

    sdfg = behind_break.to_sdfg(simplify=True)
    LoopInvariantCodeMotion().apply_pass(sdfg, {})
    out = np.full(8, -7.0)
    sdfg(a=np.ones(8), out=out, N=8)
    assert np.array_equal(out, np.full(8, -7.0))


@pytest.mark.parametrize("read_first", [True, False])
def test_an_element_read_ahead_of_a_loop_that_may_make_no_trip_is_in_bounds(read_first):
    sdfg = dace.SDFG(f"licm_read_before_{read_first}")
    for name in ("n", "k"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("a", [4], dace.float64)
    sdfg.add_array("out", [3], dace.float64)
    for name in ("seen", "t"):
        sdfg.add_scalar(name, dace.float64, transient=True)
    first = sdfg.add_state(is_start_block=True)
    look = first.add_tasklet("look", {"x"}, {"y"}, "y = x")
    source = first.add_read("a" if read_first else "out")
    first.add_edge(source, None, look, "x", mm.Memlet("a[k]" if read_first else "out[0]"))
    first.add_edge(look, "y", first.add_write("seen"), None, mm.Memlet("seen[0]"))
    loop = _build_loop(sdfg, "j", "n")
    sdfg.add_edge(first, loop, dace.InterstateEdge())
    body = loop.add_state("body", is_start_block=True)
    load = body.add_tasklet("load", {"x"}, {"y"}, "y = x")
    value = body.add_access("t")
    body.add_edge(body.add_read("a"), None, load, "x", mm.Memlet("a[k]"))
    body.add_edge(load, "y", value, None, mm.Memlet("t[0]"))
    body.add_edge(value, None, body.add_write("out"), None, mm.Memlet("out[j]"))

    assert bool(LoopInvariantCodeMotion().apply_pass(sdfg, {})) == read_first
    out = np.zeros(3)
    sdfg(a=np.arange(4.0), out=out, n=3, k=2)
    assert np.array_equal(out, np.full(3, 2.0))


def _load_in_a_loop_that_may_make_no_trip(loop: LoopRegion) -> None:
    body = loop.add_state("body", is_start_block=True)
    load = body.add_tasklet("load", {"x"}, {"y"}, "y = x")
    value = body.add_access("t")
    body.add_edge(body.add_read("a"), None, load, "x", mm.Memlet("a[k]"))
    body.add_edge(load, "y", value, None, mm.Memlet("t[0]"))
    body.add_edge(value, None, body.add_write("out"), None, mm.Memlet("out[j]"))


def _sdfg_reading_at_k(name: str) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    for symbol in ("n", "k"):
        sdfg.add_symbol(symbol, dace.int64)
    sdfg.add_array("a", [4], dace.float64)
    sdfg.add_array("out", [3], dace.float64)
    for scalar in ("seen", "t"):
        sdfg.add_scalar(scalar, dace.float64, transient=True)
    return sdfg


def _read_at_k(sdfg: dace.SDFG) -> dace.SDFGState:
    state = sdfg.add_state(is_start_block=True)
    look = state.add_tasklet("look", {"x"}, {"y"}, "y = x")
    state.add_edge(state.add_read("a"), None, look, "x", mm.Memlet("a[k]"))
    state.add_edge(look, "y", state.add_write("seen"), None, mm.Memlet("seen[0]"))
    return state


def test_a_read_an_enclosing_loop_moves_the_index_of_proves_nothing():
    sdfg = _sdfg_reading_at_k("licm_index_moves")
    first = _read_at_k(sdfg)
    outer = _build_loop(sdfg, "i", "2", "outer")
    sdfg.add_edge(first, outer, dace.InterstateEdge())
    inner = LoopRegion("inner", "j < n", "j", "j = 0", "j = j + 1")
    outer.add_node(inner, is_start_block=True)
    _load_in_a_loop_that_may_make_no_trip(inner)
    outer.add_edge(inner, outer.add_state("step"), dace.InterstateEdge(assignments={"k": "k + 1"}))

    assert not LoopInvariantCodeMotion().apply_pass(sdfg, {})


def test_a_read_that_short_circuiting_may_skip_proves_nothing():
    sdfg = _sdfg_reading_at_k("licm_short_circuit")
    first = sdfg.add_state(is_start_block=True)
    loop = LoopRegion("loop", "j < n", "j", "j = 0", "j = j + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(first, loop, dace.InterstateEdge(assignments={"positive": "k < 4 and a[k] > 0"}))
    _load_in_a_loop_that_may_make_no_trip(loop)

    assert not LoopInvariantCodeMotion().apply_pass(sdfg, {})


def _loads_ahead_of_an_empty_map(earlier: str) -> tuple[dace.SDFG, nodes.Tasklet, dace.SDFGState]:
    """``nodes[0:n]`` filled, then per ``col`` a map over ``0:r`` reading ``nodes[col]`` at an extent nothing bounds."""
    sdfg = dace.SDFG(f"licm_covered_{earlier}")
    for name in ("n", "m", "r"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("nodes", ["m"], dace.float64)
    sdfg.add_array("out", ["m"], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    fill = sdfg.add_state(is_start_block=True)
    if earlier != "none":
        end = "n - 1" if earlier == "short" else "n"
        fill.add_mapped_tasklet("fill", {"j": f"0:{end}"}, {}, "y = 2.0", {"y": mm.Memlet("nodes[j]")},
                                external_edges=True)  # fmt: skip
    loop = LoopRegion("cols", "col < n", "col", "col = 0", "col = col + 1")
    sdfg.add_node(loop)
    # A branch between the fill and the loop is passed by every path, unless it moves the extent the fill had
    branch = ConditionalBlock("maybe")
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    first, last = arm.add_state("first", is_start_block=True), arm.add_state("last")
    arm.add_edge(first, last, dace.InterstateEdge(assignments={"n": "n + 1"} if earlier == "moved" else {}))
    branch.add_branch(CodeBlock("r > 1"), arm)
    sdfg.add_node(branch)
    sdfg.add_edge(fill, branch, dace.InterstateEdge())
    sdfg.add_edge(branch, loop, dace.InterstateEdge())
    body = loop.add_state("body", is_start_block=True)
    entry, exit_node = body.add_map("rows", {"i": "0:r"})
    load = body.add_tasklet("load", {"x"}, {"y"}, "y = x")
    value = body.add_access("t")
    body.add_memlet_path(body.add_read("nodes"), entry, load, dst_conn="x", memlet=mm.Memlet("nodes[col]"))
    body.add_edge(load, "y", value, None, mm.Memlet("t[0]"))
    body.add_memlet_path(value, exit_node, body.add_write("out"), memlet=mm.Memlet("t[0] -> out[col]"))
    return sdfg, load, body


@pytest.mark.parametrize("earlier", ["covering", "short", "none", "moved"])
def test_a_read_an_earlier_fill_covers_leaves_a_map_that_may_be_empty(earlier):
    sdfg, load, body = _loads_ahead_of_an_empty_map(earlier)

    LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()

    stayed = load in body.nodes() and body.entry_node(load) is not None
    assert stayed == (earlier != "covering")


def _scope_of_load(state: dace.SDFGState) -> nodes.MapEntry | None:
    """The map around the load, which a hoist rebuilds."""
    (load,) = [n for n in state.nodes() if isinstance(n, nodes.Tasklet) and n.label.startswith("load")]
    return state.entry_node(load)


@pytest.mark.parametrize("filled, stays", [("0:n", False), ("0:n - 1", True)])
def test_a_read_a_fill_in_the_same_state_covers_leaves_a_map_that_may_be_empty(filled, stays):
    sdfg = dace.SDFG(f"licm_covered_in_state_{int(stays)}")
    for name in ("n", "m", "r"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("nodes", ["m"], dace.float64)
    sdfg.add_array("out", ["m"], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    state = sdfg.add_state()
    filled_nodes = state.add_access("nodes")
    state.add_mapped_tasklet("fill", {"j": filled}, {}, "y = 2.0", {"y": mm.Memlet("nodes[j]")},
                             output_nodes={"nodes": filled_nodes}, external_edges=True)  # fmt: skip
    cols, cols_exit = state.add_map("cols", {"col": "0:n"})
    rows, rows_exit = state.add_map("rows", {"i": "0:r"})
    load = state.add_tasklet("load", {"x"}, {"y"}, "y = x")
    value = state.add_access("t")
    state.add_memlet_path(filled_nodes, cols, rows, load, dst_conn="x", memlet=mm.Memlet("nodes[col]"))
    state.add_edge(load, "y", value, None, mm.Memlet("t[0]"))
    state.add_memlet_path(value, rows_exit, cols_exit, state.add_write("out"), memlet=mm.Memlet("t[0] -> out[col]"))
    sdfg.validate()

    hoist_map_scope(state, rows, rows)
    sdfg.validate()

    assert (_scope_of_load(state) is rows) == stays


def test_a_single_store_and_a_shifted_fill_beside_it_cover_one_range():
    sdfg = dace.SDFG("licm_covered_by_two_stores")
    for name in ("k", "m", "r"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("nodes", ["m"], dace.float64)
    sdfg.add_array("out", ["m"], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    state = sdfg.add_state()
    filled = state.add_access("nodes")
    first = state.add_tasklet("first", {}, {"y"}, "y = 0.0")
    state.add_edge(first, "y", filled, None, mm.Memlet("nodes[0]"))
    state.add_mapped_tasklet("fill", {"j": "0:k"}, {}, "y = 2.0", {"y": mm.Memlet("nodes[j + 1]")},
                             output_nodes={"nodes": filled}, external_edges=True)  # fmt: skip
    cols, cols_exit = state.add_map("cols", {"col": "0:k + 1"})
    rows, rows_exit = state.add_map("rows", {"i": "0:r"})
    load = state.add_tasklet("load", {"x"}, {"y"}, "y = x")
    value = state.add_access("t")
    state.add_memlet_path(filled, cols, rows, load, dst_conn="x", memlet=mm.Memlet("nodes[col]"))
    state.add_edge(load, "y", value, None, mm.Memlet("t[0]"))
    state.add_memlet_path(value, rows_exit, cols_exit, state.add_write("out"), memlet=mm.Memlet("t[0] -> out[col]"))
    sdfg.validate()

    hoist_map_scope(state, rows, rows)
    sdfg.validate()

    assert _scope_of_load(state) is cols


def test_a_loop_in_a_nested_sdfg_reads_ahead_at_an_index_the_outer_map_bounds():
    inner = dace.SDFG("steps")
    for name in ("N", "lane", "steps"):
        inner.add_symbol(name, dace.int64)
    inner.add_array("c", ["N"], dace.float64)
    inner.add_array("total", ["N"], dace.float64)
    inner.add_scalar("t", dace.float64, transient=True)
    loop = LoopRegion("loop", "s < steps", "s", "s = 0", "s = s + 1")
    inner.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    load = body.add_tasklet("load", {"x"}, {"y"}, "y = x")
    value = body.add_access("t")
    body.add_edge(body.add_read("c"), None, load, "x", mm.Memlet("c[lane]"))
    body.add_edge(load, "y", value, None, mm.Memlet("t[0]"))
    body.add_edge(value, None, body.add_write("total"), None, mm.Memlet("total[lane]"))

    sdfg = dace.SDFG("licm_lanes")
    for name in ("N", "steps"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("c", ["N"], dace.float64)
    sdfg.add_array("total", ["N"], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("lanes", {"i": "0:N"})
    nest = state.add_nested_sdfg(inner, {"c"}, {"total"}, {"N": "N", "lane": "i", "steps": "steps"})
    state.add_memlet_path(state.add_read("c"), entry, nest, dst_conn="c", memlet=mm.Memlet("c[0:N]"))
    state.add_memlet_path(nest, exit_node, state.add_write("total"), src_conn="total", memlet=mm.Memlet("total[0:N]"))
    sdfg.validate()

    assert LoopInvariantCodeMotion().apply_pass(sdfg, {})
    assert body.in_degree(value) == 0
    sdfg.validate()


# Reproducer (never remove): LICM hoisted a store out of a map over an empty range
@pytest.mark.parametrize("transient", [False, True])
def test_a_visible_store_stays_in_a_map_that_may_be_empty(transient):
    sdfg = dace.SDFG(f"licm_empty_map_{transient}")
    sdfg.add_symbol("n", dace.int64)
    for name in ("a", "b", "c"):
        sdfg.add_array(name, [1], dace.float64)
    sdfg.add_array("t", [1], dace.float64, transient=transient)
    first = sdfg.add_state(is_start_block=True)
    seed = first.add_tasklet("seed", {}, {"y"}, "y = -7.0")
    first.add_edge(seed, "y", first.add_write("t"), None, mm.Memlet("t[0]"))
    state = sdfg.add_state_after(first)
    entry, exit_node = state.add_map("m", {"i": "0:n"})
    double = state.add_tasklet("double", {"x"}, {"y"}, "y = 2 * x")
    t = state.add_access("t")
    state.add_memlet_path(state.add_read("a"), entry, double, dst_conn="x", memlet=mm.Memlet("a[0]"))
    state.add_edge(double, "y", t, None, mm.Memlet("t[0]"))
    state.add_memlet_path(t, exit_node, state.add_write("b"), memlet=mm.Memlet("t[0] -> b[0]"))
    later = sdfg.add_state_after(state)
    later.add_nedge(later.add_read("t"), later.add_write("c"), mm.Memlet("t[0]"))

    LoopInvariantCodeMotion().apply_pass(sdfg, {})
    sdfg.validate()
    b, c = np.full(1, -7.0), np.zeros(1)
    values = {} if transient else {"t": np.zeros(1)}
    sdfg(a=np.ones(1), b=b, c=c, n=0, **values)
    assert b[0] == -7.0 and c[0] == -7.0


# Reproducer (never remove): LICM read ahead of a map over an empty range, at an index only the map kept inside
@pytest.mark.parametrize("read, extent, hoisted", [("a[0]", 1, 1), ("a[0]", "n", 0), ("a[k]", 4, 0)])
def test_a_read_leaves_a_map_that_may_be_empty_only_in_bounds(read, extent, hoisted):
    sdfg = dace.SDFG("licm_read_ahead_of_a_map")
    for name in ("n", "k"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("a", [dace.symbolic.pystr_to_symbolic(extent)], dace.float64)
    sdfg.add_array("b", [dace.symbolic.pystr_to_symbolic("n")], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:n"})
    load = state.add_tasklet("load", {"x"}, {"y"}, "y = 2 * x")
    use = state.add_tasklet("use", {"v"}, {"o"}, "o = v")
    t = state.add_access("t")
    state.add_memlet_path(state.add_read("a"), entry, load, dst_conn="x", memlet=mm.Memlet(read))
    state.add_edge(load, "y", t, None, mm.Memlet("t[0]"))
    state.add_edge(t, None, use, "v", mm.Memlet("t[0]"))
    state.add_memlet_path(use, exit_node, state.add_write("b"), src_conn="o", memlet=mm.Memlet("b[i]"))
    sdfg.validate()

    assert (LoopInvariantCodeMotion().apply_pass(sdfg, {}) or 0) == hoisted
    sdfg.validate()
    a, b = np.arange(1.0, 2.0 if extent == 1 else 5.0), np.zeros(4)
    sdfg(a=a, b=b, n=4, **({"k": 2} if read == "a[k]" else {}))
    assert np.array_equal(b, np.full(4, 6.0 if read == "a[k]" else 2.0))


# Reproducer (never remove): LICM wrote ahead of a map over an empty range, in front of an array without elements
def test_a_write_out_of_bounds_ahead_of_a_map_that_may_be_empty_stays():
    sdfg = dace.SDFG("licm_write_ahead_of_a_map")
    sdfg.add_symbol("n", dace.int64)
    extent = dace.symbolic.pystr_to_symbolic("n")
    sdfg.add_array("a", [1], dace.float64)
    sdfg.add_array("b", [extent], dace.float64)
    sdfg.add_transient("t", [extent], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:n"})
    load = state.add_tasklet("load", {"x"}, {"y"}, "y = 2 * x")
    use = state.add_tasklet("use", {"v"}, {"o"}, "o = v")
    t = state.add_access("t")
    state.add_memlet_path(state.add_read("a"), entry, load, dst_conn="x", memlet=mm.Memlet("a[0]"))
    state.add_edge(load, "y", t, None, mm.Memlet("t[n - 1]"))
    state.add_edge(t, None, use, "v", mm.Memlet("t[n - 1]"))
    state.add_memlet_path(use, exit_node, state.add_write("b"), src_conn="o", memlet=mm.Memlet("b[i]"))
    sdfg.validate()

    assert LoopInvariantCodeMotion().apply_pass(sdfg, {}) is None
    assert state.entry_node(load) is entry


if __name__ == "__main__":
    test_the_loop_query_answers_as_the_hoist_does_and_changes_nothing()
    test_the_map_query_answers_as_the_hoist_does_and_changes_nothing()
    test_pure_tasklet_hoisted_from_loop_region()
    test_invariant_load_without_inloop_writer_is_hoisted()
    test_load_with_inloop_writer_is_not_hoisted()
    test_transitive_chain_is_hoisted()
    test_hoisted_chain_producer_and_consumer_stay_connected()
    test_map_scope_pure_tasklet_hoisted()
    test_map_scope_hoists_invariant_tasklets_in_node_order_not_address_order()
    test_tsvc2_s000_inner_loop_hoisted_leaves_hull()
    test_middle_child_hoist_keeps_body_chain_connected()
    test_wcr_output_is_not_hoisted()
    test_loop_index_dependent_load_not_hoisted()
    test_hull_is_not_rehoisted()
    test_tsvc2_s451_like_inner_loop_with_sin_cos_hoisted()
    test_tsvc2_s431_like_inner_loop_aw_read_blocks_hoist()
    test_an_inner_loop_reading_a_body_array_only_on_an_interstate_edge_is_not_hoisted()
    test_a_guard_reading_a_body_scalar_only_in_its_condition_is_not_hoisted()
    test_a_state_reading_what_a_sibling_guard_writes_is_not_hoisted()
    test_tsvc2_s452_like_loop_body_uses_index_blocks_hoist()
    test_llvm_basictest_scalar_times_literal_hoisted()
    test_llvm_hoist_binop_chain_both_hoisted()
    test_llvm_mustexec_unconditional_load_hoisted()
    test_llvm_hoist_add_sub_chain_hoisted()
    test_llvm_hoist_fast_fdiv_hoisted()
    test_llvm_call_hoisting_pure_math_call_hoisted()
    test_llvm_expr_reassociate_four_operand_chain_hoisted()
    test_llvm_infinite_loops_style_while_loop_hoisted()
    test_llvm_hoist_invariant_load_multi_consumer()
    test_llvm_gep_reassociate_map_scope_invariant_load()
    test_map_invariant_scalar_read_hoist_uses_inner_memlet()
    test_an_invariant_scalar_under_a_guard_is_hoisted()
    test_a_guarded_scalar_read_after_the_loop_stays()
    test_a_guarded_read_not_provably_in_bounds_stays()
    test_an_assignment_the_loop_condition_reads_stays_in_the_loop()
    test_a_data_indexed_row_accumulation_canonicalizes_correctly()
    test_an_ordering_edge_into_an_input_is_not_a_write()
    test_a_tasklet_invariant_in_the_inner_map_only_keeps_the_nest_whole()
    test_a_tasklet_invariant_in_the_whole_nest_leaves_both_maps()
    test_the_cpu_specialization_splits_a_nest_whose_outer_map_feeds_the_team()
    test_the_cpu_specialization_keeps_a_nest_whose_outer_map_has_few_trips()
    test_an_ordering_edge_into_an_invariant_tasklet_does_not_pin_it()
    test_an_ordering_tasklet_stays_between_the_writes_it_orders()
    test_an_ordering_tasklet_writing_a_token_stays_in_the_loop()
    test_a_constant_inside_a_map_in_a_loop_leaves_through_the_map()
    test_a_tasklet_reading_a_value_the_enclosing_map_writes_keeps_its_producer()
    test_a_hoisted_read_stays_after_the_write_of_its_data()
    test_a_visible_store_stays_in_a_loop_that_may_make_no_trip()
    test_a_block_behind_a_break_stays_behind_it()
    test_a_visible_store_stays_in_a_map_that_may_be_empty(False)
    test_a_visible_store_stays_in_a_map_that_may_be_empty(True)
    for case in (("a[0]", 1, 1), ("a[0]", "n", 0), ("a[k]", 4, 0)):
        test_a_read_leaves_a_map_that_may_be_empty_only_in_bounds(*case)
    test_a_write_out_of_bounds_ahead_of_a_map_that_may_be_empty_stays()
