# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the chained-accumulation pre-step of :class:`LiftReductions`."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")


import numpy as np
import pytest

import dace
from dace.sdfg import SDFGState, nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.idiom_recognition.carried import LiftReductions, binop_op

N = dace.symbol("N")


@dace.program
def s319(
    a: dace.float64[N],
    b: dace.float64[N],
    c: dace.float64[N],
    d: dace.float64[N],
    e: dace.float64[N],
    out: dace.float64[1],
):
    s = 0.0
    for i in range(N):
        a[i] = c[i] + d[i]
        s = s + a[i]
        b[i] = c[i] + e[i]
        s = s + b[i]
    out[0] = s


def chain_state(sdfg: dace.SDFG) -> tuple[SDFGState, list[nodes.Tasklet]] | None:
    """The loop-body state holding the chained accumulations, with its foldable binops."""
    for state in sdfg.states():
        binops = [n for n in state.nodes() if isinstance(n, nodes.Tasklet) and binop_op(n) is not None]
        if len(binops) >= 2:
            return state, binops
    return None


def reference(c: np.ndarray, d: np.ndarray, e: np.ndarray) -> float:
    return float((c + d).sum() + (c + e).sum())


def run(sdfg: dace.SDFG, n: int) -> float:
    rng = np.random.default_rng(319)
    c, d, e = rng.random(n), rng.random(n), rng.random(n)
    out = np.zeros(1)
    sdfg(a=np.zeros(n), b=np.zeros(n), c=c, d=d, e=e, out=out, N=n)
    assert np.allclose(out[0], reference(c, d, e)), f"got {out[0]}, want {reference(c, d, e)}"
    return out[0]


# Reproducer: Fix ordering-edge, WCR and View handling across the simplify and canonicalize passes (4d46aa8edf)
def test_chained_accumulations_fold():
    sdfg = s319.to_sdfg(simplify=True)
    assert chain_state(sdfg) is not None, "fixture must produce the chained-accumulator shape"
    # Family semantics: the chained fold runs inside the full row lift, so the total exceeds one; values decide.
    assert LiftReductions().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    run(sdfg, 24)


def nest_inner_sdfg(inner_sdfg: dace.SDFG) -> dace.SDFG:
    """Wrap inner_sdfg as a NestedSDFG in a fresh outer host (seissol_tensor_contraction shape)."""
    outer_sdfg = dace.SDFG("outer_scalar_reduction_host")
    for name, desc in inner_sdfg.arrays.items():
        outer_sdfg.add_datadesc(name, desc.clone())

    outer_state = outer_sdfg.add_state("call_inner", is_start_block=True)
    non_transient = [name for name, desc in inner_sdfg.arrays.items() if not desc.transient]
    read_write = [name for name in non_transient if name in ("a", "b")]
    inputs = dict.fromkeys(name for name in non_transient if name != "out")
    outputs = dict.fromkeys(name for name in non_transient if name in ("a", "b", "out"))
    nsdfg_node = outer_state.add_nested_sdfg(inner_sdfg, inputs, outputs, symbol_mapping={"N": N})

    for name in non_transient:
        if name in read_write:
            outer_state.add_edge(
                outer_state.add_access(name),
                None,
                nsdfg_node,
                name,
                dace.Memlet.from_array(name, outer_sdfg.arrays[name]),
            )
            outer_state.add_edge(
                nsdfg_node,
                name,
                outer_state.add_access(name),
                None,
                dace.Memlet.from_array(name, outer_sdfg.arrays[name]),
            )
        elif name == "out":
            outer_state.add_edge(
                nsdfg_node,
                name,
                outer_state.add_access(name),
                None,
                dace.Memlet.from_array(name, outer_sdfg.arrays[name]),
            )
        else:
            outer_state.add_edge(
                outer_state.add_access(name),
                None,
                nsdfg_node,
                name,
                dace.Memlet.from_array(name, outer_sdfg.arrays[name]),
            )
    return outer_sdfg


def test_fold_inside_nested_sdfg_scopes_descriptor_to_the_inner_sdfg():
    """The fold inside a NestedSDFG must register its new descriptor on the inner SDFG, not the outer host."""
    inner_sdfg = s319.to_sdfg(simplify=True)
    found = chain_state(inner_sdfg)
    assert found is not None, "fixture must produce the chained-accumulator shape"
    inner_state, _ = found

    outer_sdfg = nest_inner_sdfg(inner_sdfg)
    outer_sdfg.validate()

    fused = LiftReductions().apply_pass(outer_sdfg, {})
    # Family semantics: the chained fold runs inside the full row lift, so the total exceeds one; values decide.
    assert fused is not None, "the chain must fold, inside the nested SDFG state"
    outer_sdfg.validate()

    fused_nodes = [n for n in inner_state.data_nodes() if n.data.startswith("_fused_inc")]
    assert len(fused_nodes) == 1, "the fold must run exactly once on the nested loop body"
    fused_name = fused_nodes[0].data
    assert fused_name in inner_sdfg.arrays, f"{fused_name} must be declared on the SDFG owning its access node"
    assert fused_name not in outer_sdfg.arrays, "the fold must not register its descriptor on the outer host SDFG"

    run(outer_sdfg, 24)


# Reproducer: Fix ordering-edge, WCR and View handling across the simplify and canonicalize passes (4d46aa8edf)
def test_ordering_memlet_on_a_chain_node_refuses_the_fold():
    """The fold deletes the downstream chain nodes; an ordering memlet on one of them would go
    with it, so the fold must decline."""
    sdfg = s319.to_sdfg(simplify=True)
    found = chain_state(sdfg)
    assert found is not None
    state, binops = found
    anchor = next(iter(state.data_nodes()))
    state.add_edge(anchor, None, binops[-1], None, dace.Memlet())
    sdfg.validate()

    # Family semantics: the chained fold declines (its nodes would take the ordering memlet with them) while
    # the row lift still runs; the memlet must survive and values must match.
    LiftReductions().apply_pass(sdfg, {})
    assert any(e.data.is_empty() for e in state.edges()), "the ordering memlet must survive"
    sdfg.validate()
    run(sdfg, 24)


def test_a_step_whose_increment_is_an_expression_keeps_its_value():
    """``s = s + v; s = s + 3.0 * v``: the fold rewires raw increment inputs, so it must leave the scaled step alone."""
    sdfg = dace.SDFG("scaled_chain")
    sdfg.add_array("s", [1], dace.float64)
    sdfg.add_array("x", [10], dace.float64)
    loop = LoopRegion("L", "i < 10", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state(is_start_block=True)
    acc = state.add_read("s")
    for code in ("o = acc + v", "o = acc + 3.0 * v"):
        step = state.add_tasklet("step", {"acc", "v"}, {"o"}, code)
        state.add_edge(acc, None, step, "acc", dace.Memlet("s[0]"))
        state.add_edge(state.add_read("x"), None, step, "v", dace.Memlet("x[i]"))
        acc = state.add_access("s")
        state.add_edge(step, "o", acc, None, dace.Memlet("s[0]"))
    x = np.arange(10, dtype=np.float64)
    s = np.zeros(1)

    LiftReductions().apply_pass(sdfg, {})
    sdfg(s=s, x=x)

    assert s[0] == 4 * x.sum()


def test_a_wcr_write_in_the_chain_refuses_the_fold():
    """Deleting a WCR chain step would drop its extra read-modify-write update."""
    sdfg = dace.SDFG("wcr_chain")
    sdfg.add_array("s", [1], dace.int64)
    sdfg.add_array("x", [1], dace.int64)
    loop = LoopRegion("L", "i < 1", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state(is_start_block=True)
    acc = state.add_read("s")
    writes = []
    for step_index in range(2):
        step = state.add_tasklet(f"step{step_index}", dict.fromkeys(["acc", "v"]), {"o": None}, "o = acc + v")
        state.add_edge(acc, None, step, "acc", dace.Memlet("s[0]"))
        state.add_edge(state.add_read("x"), None, step, "v", dace.Memlet("x[i]"))
        acc = state.add_access("s")
        writes.append(state.add_edge(step, "o", acc, None, dace.Memlet("s[0]")))
    writes[-1].data.wcr = "lambda a, b: a + b"
    sdfg.validate()

    # Family semantics: the chained fold declines (deleting the WCR step would drop its update) while the row
    # lift still runs. LiftPreprocess restructures the WCR edge into an augassign tasklet, so the pre-pass
    # handle is stale; s[0] == 29 below (which needs the WCR update) plus validate() carry the test.
    LiftReductions().apply_pass(sdfg, {})
    s = np.array([10], dtype=np.int64)
    sdfg(s=s, x=np.array([3], dtype=np.int64))
    assert s[0] == 29


def test_narrow_increments_widen_before_they_combine():
    """``s: int64``, ``s = s + x[i]; s = s + x[i]`` with ``x: int32`` near its maximum: the fused increment
    ``x[i] + x[i]`` must not wrap in 32 bits."""
    sdfg = dace.SDFG("widening_chain")
    sdfg.add_array("s", [1], dace.int64)
    sdfg.add_array("x", [4], dace.int32)
    loop = LoopRegion("L", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state(is_start_block=True)
    acc = state.add_read("s")
    for _ in range(2):
        step = state.add_tasklet("step", {"acc", "v"}, {"o"}, "o = acc + v")
        state.add_edge(acc, None, step, "acc", dace.Memlet("s[0]"))
        state.add_edge(state.add_read("x"), None, step, "v", dace.Memlet("x[i]"))
        acc = state.add_access("s")
        state.add_edge(step, "o", acc, None, dace.Memlet("s[0]"))
    x = np.full(4, 2**31 - 1, dtype=np.int32)
    s = np.zeros(1, dtype=np.int64)

    assert LiftReductions().apply_pass(sdfg, {}) == 1
    sdfg(s=s, x=x)

    assert s[0] == 2 * int(x.astype(np.int64).sum())


# Reproducer: cloudsc_canonicalize_test::test_the_loop_centric_stages_expose_parallelism_in_cloudsc failed with
# "State should be acyclic" after IdiomRecognition fed an increment ordered after the first step into that step.
def test_an_increment_computed_after_the_first_step_refuses_the_fold():
    """``s = s + x[i]`` orders a read of ``y``; ``s = s + 2 * y[i]`` then adds what that read produced."""
    sdfg = dace.SDFG("increment_after_first_step")
    sdfg.add_array("s", [1], dace.float64)
    sdfg.add_array("x", [4], dace.float64)
    sdfg.add_array("y", [4], dace.float64)
    sdfg.add_scalar("v", dace.float64, transient=True)
    loop = LoopRegion("L", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state(is_start_block=True)
    first = state.add_tasklet("first", {"acc", "inc"}, {"o"}, "o = acc + inc")
    state.add_edge(state.add_read("s"), None, first, "acc", dace.Memlet("s[0]"))
    state.add_edge(state.add_read("x"), None, first, "inc", dace.Memlet("x[i]"))
    mid = state.add_access("s")
    state.add_edge(first, "o", mid, None, dace.Memlet("s[0]"))
    y = state.add_read("y")
    state.add_nedge(first, y, dace.Memlet())
    double = state.add_tasklet("double", {"a"}, {"b"}, "b = 2.0 * a")
    state.add_edge(y, None, double, "a", dace.Memlet("y[i]"))
    v = state.add_access("v")
    state.add_edge(double, "b", v, None, dace.Memlet("v[0]"))
    second = state.add_tasklet("second", {"acc", "inc"}, {"o"}, "o = acc + inc")
    state.add_edge(mid, None, second, "acc", dace.Memlet("s[0]"))
    state.add_edge(v, None, second, "inc", dace.Memlet("v[0]"))
    state.add_edge(second, "o", state.add_write("s"), None, dace.Memlet("s[0]"))
    sdfg.validate()
    x, yv, s = np.arange(4.0), np.arange(4.0) + 1.0, np.zeros(1)

    LiftReductions().apply_pass(sdfg, {})
    sdfg.validate()
    sdfg(s=s, x=x, y=yv)

    assert s[0] == x.sum() + 2.0 * yv.sum()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
