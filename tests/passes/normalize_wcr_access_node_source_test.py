# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the access-node sourcing of :class:`~dace.transformation.passes.canonicalize.normalization.normalize_wcr.NormalizeWCR`.

Every WCR edge a Tasklet writes into a map exit, or a NestedSDFG writes anywhere, is sourced
from an :class:`~dace.nodes.AccessNode` (the canonical reduction shape DaCe codegen
recognises): a freshly inserted private transient sits between producer and consumer.
"""

import copy
import functools

import numpy as np
import pytest

import dace
from dace.sdfg.dealias import convert_legacy_nested_sdfgs
from dace.sdfg.propagation import propagate_memlets_sdfg
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR


def _wcr_source_classes(sdfg: dace.SDFG):
    return [
        type(e.src).__name__
        for sd in sdfg.all_sdfgs_recursive()
        for st in sd.states()
        for e in st.edges()
        if e.data is not None and e.data.wcr is not None
    ]


def _build_nsdfg_wcr_sum(n: int) -> dace.SDFG:
    """``acc[0] = sum(src)`` with the per-iteration body wrapped in a NestedSDFG (the
    vectorization-pipeline shape) and the WCR placed directly on the NSDFG output edge.

    Codegen drops the reduction on this shape; the pass normalises it.
    """
    sdfg = dace.SDFG(f"nsdfg_wcr_sum_n{n}")
    sdfg.add_array("src", [n], dace.float64)
    sdfg.add_array("acc", [1], dace.float64)
    state = sdfg.add_state("m")
    src_read = state.add_read("src")
    acc_write = state.add_write("acc")

    body = dace.SDFG("body_build_nsdfg_wcr_sum")
    body.add_array("_in", [1], dace.float64)
    body.add_array("_out", [1], dace.float64)
    bstate = body.add_state("b")
    bin = bstate.add_read("_in")
    bout = bstate.add_write("_out")
    bstate.add_nedge(bin, bout, dace.Memlet(data="_in", subset="0", other_subset="0"))

    me, mx = state.add_map("m", {"i": f"0:{n}"})
    nnode = state.add_nested_sdfg(body, {"_in"}, {"_out"})
    state.add_memlet_path(src_read, me, nnode, dst_conn="_in", memlet=dace.Memlet(data="src", subset="i"))
    state.add_memlet_path(
        nnode, mx, acc_write, src_conn="_out", memlet=dace.Memlet(data="acc", subset="0", wcr="lambda a, b: a + b")
    )
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    return sdfg


def test_pass_rewrites_nsdfg_source_to_access_node():
    """After the pass, no WCR-bearing edge has a NestedSDFG source; the producer-to-
    private-AN edge is plain (no WCR), and the new AN-to-consumer edge carries the
    reduction.
    """
    sdfg = _build_nsdfg_wcr_sum(64)
    pre = _wcr_source_classes(sdfg)
    assert "NestedSDFG" in pre, f"fixture should have NSDFG-source WCR; got {pre}"

    NormalizeWCR().apply_pass(sdfg, {})

    post = _wcr_source_classes(sdfg)
    assert "NestedSDFG" not in post, f"pass should remove all NSDFG-source WCR edges; got {post}"
    assert post, "pass should preserve at least one WCR edge per reduction"
    bad = [c for c in post if c not in ("AccessNode", "MapExit")]
    assert not bad, f"WCR sources must be AccessNode/MapExit only; got {bad}"


def test_pass_rewrite_is_numerically_correct():
    """The post-pass SDFG produces the correct sum (the bug manifests as roughly the
    last thread's value, orders of magnitude off)."""
    n = 64
    sdfg = _build_nsdfg_wcr_sum(n)
    NormalizeWCR().apply_pass(sdfg, {})

    rng = np.random.default_rng(0)
    src = rng.uniform(-1.0, 1.0, size=n)
    acc = np.zeros(1, dtype=np.float64)
    sdfg(src=src, acc=acc)
    assert np.isclose(acc[0], src.sum()), f"got {acc[0]}, expected {src.sum()}"


def test_pass_preserves_initial_accumulator_value():
    """The pre-Map value of ``acc[0]`` is preserved (WCR accumulates into it)."""
    n = 32
    sdfg = _build_nsdfg_wcr_sum(n)
    NormalizeWCR().apply_pass(sdfg, {})

    rng = np.random.default_rng(1)
    src = rng.uniform(-1.0, 1.0, size=n)
    acc = np.array([10.0])
    sdfg(src=src, acc=acc)
    assert np.isclose(acc[0], 10.0 + src.sum())


@pytest.mark.parametrize(
    "wcr_str,binop,init,domain",
    [
        ("lambda a, b: a + b", lambda a, b: a + b, 0.0, (-1.0, 1.0)),
        ("lambda a, b: a * b", lambda a, b: a * b, 1.0, (0.95, 1.05)),
        ("lambda a, b: max(a, b)", max, 0.0, (-1.0, 1.0)),
        ("lambda a, b: min(a, b)", min, 0.0, (-1.0, 1.0)),
    ],
    ids=["sum", "product", "max", "min"],
)
def test_pass_handles_every_associative_wcr(wcr_str, binop, init, domain):
    """The rewrite preserves the WCR string verbatim; sum / product / max / min all
    produce the correct sequential-reduction result."""
    n = 32
    sdfg = _build_nsdfg_wcr_sum(n)
    # Swap the WCR on every WCR-bearing edge before normalisation.
    for st in sdfg.states():
        for e in st.edges():
            if e.data is not None and e.data.wcr is not None:
                e.data.wcr = wcr_str
    NormalizeWCR().apply_pass(sdfg, {})

    rng = np.random.default_rng(hash(wcr_str) & 0xFFFFFFFF)
    src = rng.uniform(*domain, size=n)
    expected = functools.reduce(binop, src.tolist(), init)
    acc = np.array([init])
    sdfg(src=src, acc=acc)
    assert np.isclose(acc[0], expected), f"WCR ``{wcr_str}`` returned {acc[0]}, expected {expected}"


def test_pass_is_idempotent():
    """Re-running the pass finds no WCR edges sourced from a CodeNode -- it is a no-op
    on already-normalised SDFGs."""
    sdfg = _build_nsdfg_wcr_sum(16)
    first = NormalizeWCR().apply_pass(sdfg, {})
    assert first is not None, "first apply should report a rewrite"
    second = NormalizeWCR().apply_pass(sdfg, {})
    assert second is None, f"second apply should be a no-op; got {second}"


def test_pass_rewrites_tasklet_source_wcr_too():
    """The pass also rewrites Tasklet-source WCR (the existing Tasklet path already
    works because the codegen handles scalar-typed CodeNode outputs, but the
    normalisation invariant must apply uniformly)."""
    n = 32
    sdfg = dace.SDFG(f"tasklet_wcr_n{n}")
    sdfg.add_array("src", [n], dace.float64)
    sdfg.add_array("acc", [1], dace.float64)
    st = sdfg.add_state("m")
    src_read = st.add_read("src")
    acc_write = st.add_write("acc")
    me, mx = st.add_map("m", {"i": f"0:{n}"})
    t = st.add_tasklet("id", {"_in"}, {"_out"}, "_out = _in")
    st.add_memlet_path(src_read, me, t, dst_conn="_in", memlet=dace.Memlet(data="src", subset="i"))
    st.add_memlet_path(
        t, mx, acc_write, src_conn="_out", memlet=dace.Memlet(data="acc", subset="0", wcr="lambda a, b: a + b")
    )
    sdfg.validate()

    NormalizeWCR().apply_pass(sdfg, {})

    post = _wcr_source_classes(sdfg)
    assert "Tasklet" not in post, f"pass should remove Tasklet-source WCR; got {post}"

    rng = np.random.default_rng(7)
    src = rng.uniform(-1.0, 1.0, size=n)
    acc = np.zeros(1, dtype=np.float64)
    sdfg(src=src, acc=acc)
    assert np.isclose(acc[0], src.sum())


def test_a_conditional_tasklet_wcr_keeps_its_tasklet_source():
    """Reproducer (the HERMITIAN premise check, ``if violated: b = 1``): a private scalar for a tasklet whose WCR
    write is dynamic was added to the target on every iteration, unset where the tasklet wrote nothing."""
    n = 32
    sdfg = dace.SDFG("conditional_tasklet_wcr")
    sdfg.add_array("src", [n], dace.float64)
    sdfg.add_array("acc", [1], dace.int64)
    st = sdfg.add_state("m")
    me, mx = st.add_map("m", {"i": f"0:{n}"})
    t = st.add_tasklet("count", {"_in"}, {"_out"}, "if _in > 0:\n    _out = 1")
    st.add_memlet_path(st.add_read("src"), me, t, dst_conn="_in", memlet=dace.Memlet(data="src", subset="i"))
    st.add_memlet_path(
        t,
        mx,
        st.add_write("acc"),
        src_conn="_out",
        memlet=dace.Memlet(data="acc", subset="0", wcr="lambda a, b: a + b", dynamic=True),
    )
    sdfg.validate()

    NormalizeWCR().apply_pass(sdfg, {})

    assert "Tasklet" in _wcr_source_classes(sdfg)
    src = np.random.default_rng(3).uniform(-1.0, 1.0, size=n)
    acc = np.zeros(1, dtype=np.int64)
    sdfg(src=src, acc=acc)
    assert acc[0] == np.count_nonzero(src > 0)


def test_pass_no_op_on_canonical_access_node_source_wcr():
    """An SDFG that already places WCR on AccessNode -> MapExit edges is left
    unchanged (the pass only rewrites CodeNode-source WCR)."""
    n = 16
    sdfg = dace.SDFG(f"canonical_wcr_n{n}")
    sdfg.add_array("src", [n], dace.float64)
    sdfg.add_array("acc", [1], dace.float64)
    sdfg.add_scalar("_priv", dace.float64, transient=True)
    st = sdfg.add_state("m")
    src_read = st.add_read("src")
    acc_write = st.add_write("acc")
    priv = st.add_access("_priv")
    me, mx = st.add_map("m", {"i": f"0:{n}"})
    t = st.add_tasklet("id", {"_in"}, {"_out"}, "_out = _in")
    st.add_memlet_path(src_read, me, t, dst_conn="_in", memlet=dace.Memlet(data="src", subset="i"))
    st.add_edge(t, "_out", priv, None, dace.Memlet(data="_priv", subset="0"))
    st.add_memlet_path(priv, mx, acc_write, memlet=dace.Memlet(data="acc", subset="0", wcr="lambda a, b: a + b"))
    sdfg.validate()

    before = copy.deepcopy(sdfg.to_json())
    res = NormalizeWCR().apply_pass(sdfg, {})
    assert res is None, "canonical-shape SDFG should be left alone"

    rng = np.random.default_rng(4)
    src = rng.uniform(-1.0, 1.0, size=n)
    acc = np.zeros(1, dtype=np.float64)
    sdfg(src=src, acc=acc)
    assert np.isclose(acc[0], src.sum())


def test_pass_leaves_a_map_free_tasklet_wcr_alone():
    """A WCR a tasklet writes outside every map is resolved on its scalar connector; a private
    access node would only turn it into an accumulating copy."""
    sdfg = dace.SDFG("map_free_tasklet_wcr")
    sdfg.add_array("src", [1], dace.float64)
    sdfg.add_array("acc", [1], dace.float64)
    st = sdfg.add_state("m")
    t = st.add_tasklet("id", {"_in"}, {"_out"}, "_out = _in")
    st.add_edge(st.add_read("src"), None, t, "_in", dace.Memlet("src[0]"))
    st.add_edge(t, "_out", st.add_write("acc"), None, dace.Memlet(data="acc", subset="0", wcr="lambda a, b: a + b"))
    sdfg.validate()

    assert NormalizeWCR().apply_pass(sdfg, {}) is None
    assert _wcr_source_classes(sdfg) == ["Tasklet"]


def _build_nsdfg_inout_wcr_sdfg() -> dace.SDFG:
    """Hand-crafted outer SDFG whose body has a NestedSDFG with an InOut
    connector ``out`` and a WCR-bearing edge leaving on that same connector.

    The shape is the post-canonicalize residue of a per-iteration RMW
    (``out[i] += src[i]``) under a per-iteration guard: the body becomes a
    NestedSDFG, the accumulator ``out`` is read in on one connector AND
    written out on the SAME connector (InOut), and AugAssignToWCR has tagged
    the outgoing edge with WCR. The shape stands on its own without depending
    on any other pass producing it.
    """
    sdfg = dace.SDFG("nsdfg_inout_wcr")
    sdfg.add_array("out", [4], dace.float64)
    sdfg.add_array("src", [4], dace.float64)

    inner = dace.SDFG("loop_body_build_nsdfg_inout_wcr_sdfg")
    inner.add_array("out", [1], dace.float64)
    inner.add_array("src", [1], dace.float64)
    istate = inner.add_state("s", is_start_block=True)
    t = istate.add_tasklet("add", {"_o", "_s"}, {"_r"}, "_r = _o + _s")
    or_in = istate.add_read("out")
    sr = istate.add_read("src")
    ow = istate.add_write("out")
    istate.add_edge(or_in, None, t, "_o", dace.Memlet("out[0]"))
    istate.add_edge(sr, None, t, "_s", dace.Memlet("src[0]"))
    istate.add_edge(t, "_r", ow, None, dace.Memlet("out[0]"))

    state = sdfg.add_state("s", is_start_block=True)
    me, mx = state.add_map("m", dict(i="0:4"))
    n = state.add_nested_sdfg(inner, {"out", "src"}, {"out"})
    out_in = state.add_read("out")
    out_out = state.add_write("out")
    src_in = state.add_read("src")
    state.add_memlet_path(out_in, me, n, dst_conn="out", memlet=dace.Memlet("out[i]"))
    state.add_memlet_path(src_in, me, n, dst_conn="src", memlet=dace.Memlet("src[i]"))
    state.add_memlet_path(n, mx, out_out, src_conn="out", memlet=dace.Memlet("out[i]", wcr="lambda a, b: a + b"))
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    return sdfg


def test_skips_rewrite_when_nsdfg_output_is_also_inout_connector():
    """``NormalizeWCR`` must not rewrite a WCR-bearing edge whose source
    is a ``NestedSDFG`` and whose ``src_conn`` is ALSO an in-connector on that
    NestedSDFG (i.e. the connector is InOut).

    Pre-fix the pass inserted ``_wcr_priv_<nsdfg>_<conn>`` only on the OUT side
    of the connector, leaving the IN side feeding the original AccessNode. That
    broke the InOut invariant (validation: ``Inout connector X is connected to
    different input ({X}) and output ({_wcr_priv_..._X}) arrays``) and made the
    surrounding pipeline crash.

    With the skip predicate the WCR stays on the direct
    ``NestedSDFG -> AccessNode`` edge; codegen falls back to its atomic-add
    path. The SDFG validates, compiles, and computes the right value."""
    from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR

    sdfg = _build_nsdfg_inout_wcr_sdfg()

    # Sanity: the input really has a NestedSDFG with an InOut connector on a
    # WCR-bearing outgoing edge. If the SDFG-API stopped producing this shape
    # the test would silently degenerate to a no-op without this guard.
    inout_pairs = []
    for n_node, _ in sdfg.all_nodes_recursive():
        if isinstance(n_node, dace.nodes.NestedSDFG):
            shared = set(n_node.in_connectors) & set(n_node.out_connectors)
            if shared:
                inout_pairs.append(shared)
    assert inout_pairs, "expected at least one NestedSDFG with InOut connectors"

    # Pre-fix this raises InvalidSDFGNodeError("Inout connector out is
    # connected to different input ({'out'}) and output
    # ({'_wcr_priv_loop_body_out'}) arrays"). Post-fix the pass leaves the
    # InOut edge intact.
    NormalizeWCR().apply_pass(sdfg, {})
    sdfg.validate()

    rng = np.random.default_rng(42)
    src = rng.standard_normal(4)
    out_buf = np.zeros(4)
    sdfg(out=out_buf, src=src)
    assert np.allclose(out_buf, src), f"got {out_buf}, expected {src}"


def _seed_states(sdfg: dace.SDFG):
    return [st.label for sd in sdfg.all_sdfgs_recursive() for st in sd.states() if "_wcr_seed" in st.label]


# Reproducer (never remove): the seed of a fresh minimum was the largest finite value, which won against an infinite
# input (review finding normalization-5)
@pytest.mark.parametrize("op, value", [("min", np.inf), ("max", -np.inf)])
def test_the_seed_of_an_extreme_leaves_an_infinite_input(op: str, value: float):
    sdfg = dace.SDFG(f"seed_{op}_infinite")
    sdfg.add_array("src", [4], dace.float64)
    sdfg.add_array("out", [4], dace.float64)
    sdfg.add_transient("acc", [4], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:4"})
    tasklet = state.add_tasklet("id", {"_in"}, {"_out"}, "_out = _in")
    state.add_memlet_path(state.add_read("src"), entry, tasklet, dst_conn="_in", memlet=dace.Memlet("src[i]"))
    acc = state.add_access("acc")
    fold = dace.Memlet(data="acc", subset="i", wcr=f"lambda a, b: {op}(a, b)")
    state.add_memlet_path(tasklet, exit_node, acc, src_conn="_out", memlet=fold)
    state.add_nedge(acc, state.add_write("out"), dace.Memlet("acc[0:4]"))
    NormalizeWCR().apply_pass(sdfg, {})
    assert _seed_states(sdfg)
    out = np.zeros(4)
    sdfg(src=np.full(4, value), out=out)
    assert np.array_equal(out, np.full(4, value))


def test_seed_fresh_write_once_accumulator():
    """A write-once WCR (a distinct accumulator slot per map iteration -- a spurious
    per-element assignment expressed as a WCR) into a *fresh transient* with no plain
    initializer is identity-seeded, so codegen's ``acc = acc OP val`` read-back
    (``0 + val``) starts defined instead of reading uninitialized memory."""
    n = 16
    sdfg = dace.SDFG("seed_write_once")
    sdfg.add_array("src", [n], dace.float64)
    sdfg.add_array("out", [n], dace.float64)
    sdfg.add_transient("acc", [n], dace.float64)
    st = sdfg.add_state("m")
    sr = st.add_read("src")
    aw = st.add_access("acc")
    me, mx = st.add_map("m", {"i": f"0:{n}"})
    t = st.add_tasklet("id", {"_in"}, {"_out"}, "_out = _in")
    st.add_memlet_path(sr, me, t, dst_conn="_in", memlet=dace.Memlet("src[i]"))
    st.add_memlet_path(t, mx, aw, src_conn="_out", memlet=dace.Memlet(data="acc", subset="i", wcr="lambda a, b: a + b"))
    st2 = sdfg.add_state_after(st, "c")
    st2.add_nedge(st2.add_read("acc"), st2.add_write("out"), dace.Memlet(f"acc[0:{n}]"))
    sdfg.validate()

    assert not _seed_states(sdfg)
    NormalizeWCR().apply_pass(sdfg, {})
    assert _seed_states(sdfg), "fresh write-once WCR accumulator must be identity-seeded"

    rng = np.random.default_rng(0)
    src = rng.uniform(-1.0, 1.0, size=n)
    out = np.empty(n)
    sdfg(src=src, out=out)
    assert np.allclose(out, src), f"write-once acc[i] = 0 + src[i]; got {out}"


def test_seed_covers_only_the_window_the_reduction_writes():
    """A fresh accumulator reduced over a per-iteration window was seeded over its whole shape, so a
    two-slot reduction inside an ``i`` loop paid a full-array fill every iteration (the compound nest
    after PR #2586 inlined its loop body)."""
    n = 16
    sdfg = dace.SDFG("seed_window")
    sdfg.add_symbol("b", dace.int64)
    sdfg.add_array("src", [n], dace.float64)
    sdfg.add_array("out", [2], dace.float64)
    sdfg.add_transient("acc", [n], dace.float64)
    st = sdfg.add_state("m")
    me, mx = st.add_map("m", {"i": "b:b + 2"})
    t = st.add_tasklet("id", {"_in"}, {"_out"}, "_out = _in")
    st.add_memlet_path(st.add_read("src"), me, t, dst_conn="_in", memlet=dace.Memlet("src[i]"))
    st.add_memlet_path(
        t,
        mx,
        st.add_access("acc"),
        src_conn="_out",
        memlet=dace.Memlet(data="acc", subset="i", wcr="lambda a, b: a + b"),
    )
    st2 = sdfg.add_state_after(st, "c")
    st2.add_nedge(st2.add_read("acc"), st2.add_write("out"), dace.Memlet("acc[b:b + 2]"))
    propagate_memlets_sdfg(sdfg)
    sdfg.validate()

    NormalizeWCR().apply_pass(sdfg, {})
    sdfg.validate()

    seed_maps = [
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and n.map.params[0].startswith("_wcrseed")
    ]
    assert [str(m.map.range) for m in seed_maps] == ["b:b + 2"], [str(m.map.range) for m in seed_maps]

    src = np.random.default_rng(1).uniform(-1.0, 1.0, size=n)
    out = np.empty(2)
    sdfg(src=src, out=out, b=5)
    assert np.allclose(out, src[5:7]), f"acc[b:b + 2] = 0 + src[b:b + 2]; got {out}"


def test_seed_spares_top_level_argument():
    """An in-place write-once WCR onto a top-level (non-transient) argument -- e.g.
    gramschmidt's ``A[:,j] -= ...`` -- must NOT be seeded: the argument carries the
    caller's value, which an identity fill would destroy."""
    n = 16
    sdfg = dace.SDFG("inplace_arg")
    sdfg.add_array("src", [n], dace.float64)
    sdfg.add_array("acc", [n], dace.float64)  # non-transient argument, updated in place
    st = sdfg.add_state("m")
    sr = st.add_read("src")
    aw = st.add_write("acc")
    me, mx = st.add_map("m", {"i": f"0:{n}"})
    t = st.add_tasklet("id", {"_in"}, {"_out"}, "_out = _in")
    st.add_memlet_path(sr, me, t, dst_conn="_in", memlet=dace.Memlet("src[i]"))
    st.add_memlet_path(t, mx, aw, src_conn="_out", memlet=dace.Memlet(data="acc", subset="i", wcr="lambda a, b: a + b"))
    sdfg.validate()

    NormalizeWCR().apply_pass(sdfg, {})
    assert not _seed_states(sdfg), "in-place WCR onto a top-level argument must not be seeded"

    rng = np.random.default_rng(3)
    src = rng.uniform(-1.0, 1.0, size=n)
    acc = np.full(n, 5.0)
    sdfg(src=src, acc=acc)
    assert np.allclose(acc, 5.0 + src), "the caller-supplied prior must be preserved"


def test_seed_spares_same_slot_fold():
    """A same-slot fold (a constant, non-map-indexed subset -- a genuine reduction that
    continues a prior value, like nussinov's ``_priv_table`` seeded through a separate
    ``table`` input) must NOT be blindly reset. The pass leaves it unseeded so the prior
    is preserved."""
    n = 16
    sdfg = dace.SDFG("fold_prior")
    sdfg.add_array("src", [n], dace.float64)
    sdfg.add_array("acc", [1], dace.float64)  # non-transient: caller supplies the prior
    st = sdfg.add_state("m")
    sr = st.add_read("src")
    aw = st.add_write("acc")
    me, mx = st.add_map("m", {"i": f"0:{n}"})
    t = st.add_tasklet("id", {"_in"}, {"_out"}, "_out = _in")
    st.add_memlet_path(sr, me, t, dst_conn="_in", memlet=dace.Memlet("src[i]"))
    st.add_memlet_path(t, mx, aw, src_conn="_out", memlet=dace.Memlet(data="acc", subset="0", wcr="lambda a, b: a + b"))
    sdfg.validate()

    NormalizeWCR().apply_pass(sdfg, {})
    assert not _seed_states(sdfg), "same-slot fold onto a live accumulator must not be seeded"

    src = np.ones(n)
    acc = np.array([10.0])
    sdfg(src=src, acc=acc)
    assert np.isclose(acc[0], 10.0 + n), f"prior + sum(src); got {acc[0]}"


def test_seed_spares_nested_out_only_aliasing_live_array():
    """A nested-SDFG out-only connector bound (plain outer edge) to a LIVE non-transient array
    is not fresh storage: the in-place reduction accumulates onto the caller's data, so seeding
    it to identity would erase the live value. The pass must leave it unseeded."""
    n = 8
    sdfg = dace.SDFG("inplace_nested")
    sdfg.add_array("A", [n], dace.float64)
    sdfg.add_array("val", [n], dace.float64)
    st = sdfg.add_state("s")
    body = dace.SDFG("body_seed_spares_nested_out_only_aliasing_live_array")
    body.add_array("out", [n], dace.float64)
    body.add_array("bval", [n], dace.float64)
    bst = body.add_state("b")
    me, mx = bst.add_map("m", {"i": f"0:{n}"})
    t = bst.add_tasklet("f", {"__v"}, {"__o"}, "__o = __v")
    bst.add_memlet_path(bst.add_read("bval"), me, t, dst_conn="__v", memlet=dace.Memlet("bval[i]"))
    bst.add_memlet_path(
        t,
        mx,
        bst.add_write("out"),
        src_conn="__o",
        memlet=dace.Memlet(data="out", subset="i", wcr="lambda a, b: a + b"),
    )
    nsdfg = st.add_nested_sdfg(body, {"bval"}, {"out"})
    st.add_edge(st.add_read("val"), None, nsdfg, "bval", dace.Memlet(f"val[0:{n}]"))
    st.add_edge(nsdfg, "out", st.add_write("A"), None, dace.Memlet(f"A[0:{n}]"))  # plain outer edge: out -> live A
    sdfg.validate()

    NormalizeWCR().apply_pass(sdfg, {})
    assert not _seed_states(sdfg), "an out-only connector aliasing a live array must not be seeded"

    A = np.full(n, 10.0)
    val = np.arange(1, n + 1, dtype=np.float64)
    sdfg(A=A, val=val)
    assert np.allclose(A, 10.0 + val), f"A must be accumulated in place (10 + val), not overwritten; got {A}"


def test_seed_spares_a_scatter_called_once_per_map_iteration():
    """cp2k's ``np.add.at`` after LoopToMap: a parallel map calls a body that accumulates a row through a data index
    into a transient the caller filled first. The row map writes each slot once per call, but each call is one
    iteration of the shared accumulation; seeding it per call zeroed every earlier contribution and the fill."""
    n, k, m = 6, 4, 3
    sdfg = dace.SDFG("scatter_per_iteration")
    sdfg.add_array("idx", [n], dace.int64)
    sdfg.add_array("b", [n, m], dace.float64)
    sdfg.add_array("init", [k, m], dace.float64)
    sdfg.add_array("out", [k, m], dace.float64)
    sdfg.add_transient("acc", [k, m], dace.float64)
    body = dace.SDFG("scatter_per_iteration_body")
    body.add_symbol("i", dace.int64)
    body.add_symbol("t", dace.int64)
    body.add_array("bidx", [n], dace.int64)
    body.add_array("bb", [n, m], dace.float64)
    body.add_array("bacc", [k, m], dace.float64)
    first = body.add_state("first", is_start_block=True)
    bst = body.add_state("add")
    body.add_edge(first, bst, dace.InterstateEdge(assignments={"t": "bidx[i]"}))
    bst.add_mapped_tasklet(
        "row",
        {"j": f"0:{m}"},
        {"__v": dace.Memlet("bb[i, j]")},
        "__o = __v",
        {"__o": dace.Memlet(data="bacc", subset="t, j", wcr="lambda x, y: x + y")},
        external_edges=True,
    )
    st = sdfg.add_state("s")
    st.add_nedge(st.add_read("init"), st.add_access("acc"), dace.Memlet(f"init[0:{k}, 0:{m}]"))
    st2 = sdfg.add_state_after(st, "scatter")
    me, mx = st2.add_map("m", {"i": f"0:{n}"})
    nsdfg = st2.add_nested_sdfg(body, {"bidx", "bb"}, {"bacc"}, symbol_mapping={"i": "i"})
    st2.add_memlet_path(st2.add_read("idx"), me, nsdfg, dst_conn="bidx", memlet=dace.Memlet(f"idx[0:{n}]"))
    st2.add_memlet_path(st2.add_read("b"), me, nsdfg, dst_conn="bb", memlet=dace.Memlet(f"b[0:{n}, 0:{m}]"))
    st2.add_memlet_path(
        nsdfg,
        mx,
        st2.add_access("acc"),
        src_conn="bacc",
        memlet=dace.Memlet(data="acc", subset=f"0:{k}, 0:{m}", wcr="lambda x, y: x + y"),
    )
    st3 = sdfg.add_state_after(st2, "out")
    st3.add_nedge(st3.add_read("acc"), st3.add_write("out"), dace.Memlet(f"acc[0:{k}, 0:{m}]"))
    sdfg.validate()

    NormalizeWCR().apply_pass(sdfg, {})
    assert not _seed_states(sdfg), "a per-iteration call into a filled accumulator must not be seeded"

    rng = np.random.default_rng(0)
    idx, b, init = rng.integers(0, k, n), rng.random((n, m)), rng.random((k, m))
    out = np.zeros((k, m))
    sdfg(idx=idx, b=b, init=init, out=out)
    expected = init.copy()
    np.add.at(expected, idx, b)
    assert np.allclose(out, expected)


def test_seed_spares_source_oriented_plain_init():
    """A plain initializer written SOURCE-oriented -- a ``read(bias) -> write(acc)`` copy whose
    memlet data is ``bias`` -- still initializes ``acc``. The pass must detect it (keying the
    plain-writer scan on the edge DESTINATION, not the memlet data) and leave the accumulator
    unseeded, so the init survives."""
    n = 8
    sdfg = dace.SDFG("src_oriented_init")
    sdfg.add_array("bias", [n], dace.float64)
    sdfg.add_array("src", [n], dace.float64)
    sdfg.add_array("out", [n], dace.float64)
    sdfg.add_transient("acc", [n], dace.float64)
    s1 = sdfg.add_state("init")  # acc <- bias, source-oriented (memlet.data == 'bias')
    s1.add_edge(s1.add_read("bias"), None, s1.add_write("acc"), None, dace.Memlet(f"bias[0:{n}]"))
    s2 = sdfg.add_state_after(s1, "accum")  # acc[i] (wcr+)= src[i]
    me, mx = s2.add_map("m", {"i": f"0:{n}"})
    t = s2.add_tasklet("f", {"__s"}, {"__o"}, "__o = __s")
    s2.add_memlet_path(s2.add_read("src"), me, t, dst_conn="__s", memlet=dace.Memlet("src[i]"))
    s2.add_memlet_path(
        t,
        mx,
        s2.add_access("acc"),
        src_conn="__o",
        memlet=dace.Memlet(data="acc", subset="i", wcr="lambda a, b: a + b"),
    )
    s3 = sdfg.add_state_after(s2, "copyout")
    s3.add_edge(s3.add_read("acc"), None, s3.add_write("out"), None, dace.Memlet(f"acc[0:{n}]"))
    sdfg.validate()

    NormalizeWCR().apply_pass(sdfg, {})
    assert not _seed_states(sdfg), "acc already has a (source-oriented) plain init; must not be re-seeded"

    rng = np.random.default_rng(2)
    bias = rng.uniform(-1.0, 1.0, size=n)
    src = rng.uniform(-1.0, 1.0, size=n)
    out = np.empty(n)
    sdfg(bias=bias, src=src, out=out)
    assert np.allclose(out, bias + src), f"seeding would have dropped bias; got {out}"


def _build_nsdfg_accumulating_connector_sdfg(n: int) -> dace.SDFG:
    """Hand-crafted outer SDFG whose NestedSDFG body WCR-*accumulates* into its own
    write-only output connector over a per-iteration DYNAMIC subrange.

    The shape is the post-canonicalize residue of the ICON-style
    ``for i: for k in range(beg, end): out[i, k] += 1.0`` (a nest whose inner bounds
    derive from the outer iterator): the ``i`` map body becomes a NestedSDFG whose
    ``acc`` output connector is an ``[n]`` array bound to ``out[i, 0:n]``, and the
    inner per-element ``acc[k] (+)= 1.0`` only ever touches ``k in [i, i+2)``.

    The shape stands on its own without depending on any other pass producing it.
    """
    inner = dace.SDFG("acc_body")
    inner.add_array("acc", [n], dace.float64)
    istate = inner.add_state("s", is_start_block=True)
    ime, imx = istate.add_map("k", dict(k="i:i+2"))
    t = istate.add_tasklet("one", {}, {"_r"}, "_r = 1.0")
    aw = istate.add_write("acc")
    istate.add_edge(ime, None, t, None, dace.Memlet())
    istate.add_memlet_path(
        t, imx, aw, src_conn="_r", memlet=dace.Memlet(data="acc", subset="k", wcr="lambda a, b: a + b")
    )

    sdfg = dace.SDFG(f"nsdfg_accumulating_connector_n{n}")
    sdfg.add_array("out", [n, n], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    me, mx = state.add_map("m", dict(i=f"0:{n - 1}"))
    nnode = state.add_nested_sdfg(inner, {}, {"acc"}, symbol_mapping=dict(i="i"))
    out_w = state.add_write("out")
    state.add_edge(me, None, nnode, None, dace.Memlet())
    state.add_memlet_path(
        nnode, mx, out_w, src_conn="acc", memlet=dace.Memlet(data="out", subset=f"i, 0:{n}", wcr="lambda a, b: a + b")
    )
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    return sdfg


def _accumulating_connector_oracle(n: int) -> np.ndarray:
    exp = np.zeros((n, n))
    for i in range(n - 1):
        for k in range(i, i + 2):
            exp[i, k] += 1.0
    return exp


def test_skips_rewrite_when_nsdfg_wcr_accumulates_into_its_output_connector():
    """``NormalizeWCR`` must not re-home an output connector that the body
    WCR-*accumulates* into onto a whole-array ``_wcr_priv`` buffer.

    The rewrite copies the WHOLE private buffer out to the consumer, which is only
    sound when the producer PLAIN-writes every element of it. Here the body instead
    folds into the connector (``acc[k] (+)= 1.0``) over a per-iteration dynamic
    subrange, so the buffer IS an accumulator -- and the pass seeds only the WCR
    *destination*, never the private buffer. Codegen emits it as a bare per-iteration
    ``new double[...]`` (uninitialized), so the body accumulates into garbage and the
    whole-buffer copy folds every slot -- including the ones no iteration wrote --
    into the target.

    In the ICON compound nest this silently miscompiled ``for k in range(beg, end):
    out[i, k, 0] += 1.0`` into an ``out[i] += sum(out[:i])`` prefix sum, because
    ``delete[]``/``new[]`` of the same size hands the same block back with the previous
    iteration's total still in it. That numeric symptom is allocator-dependent, so this
    test pins the deterministic *structural* contract instead (the end-to-end value gate
    is ``tests/canonicalize/canonicalize_compound_nest_test.py``): the accumulating
    connector keeps its direct ``NestedSDFG -> MapExit`` WCR edge, so the inner
    per-element WCR accumulates straight onto the target -- which is already correct.
    """
    from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR

    n = 4
    sdfg = _build_nsdfg_accumulating_connector_sdfg(n)
    assert "NestedSDFG" in _wcr_source_classes(sdfg), "fixture should have NSDFG-source WCR"

    NormalizeWCR().apply_pass(sdfg, {})
    sdfg.validate()

    # Structural: the accumulating connector must keep its direct NestedSDFG-sourced WCR
    # edge, and no WHOLE-ARRAY private buffer may be minted for it -- that buffer is
    # precisely the miscompile. The body's own inner ``acc[k] (+)= 1.0`` tasklet edge is
    # still normalized onto a scalar ``_wcr_priv`` (the rewrite this pass exists for), so
    # only multi-element buffers are disqualifying.
    assert "NestedSDFG" in _wcr_source_classes(sdfg), "accumulating connector must keep its direct WCR edge"
    wide = [
        nm
        for sd in sdfg.all_sdfgs_recursive()
        for nm, d in sd.arrays.items()
        if nm.startswith("_wcr_priv") and d.total_size != 1
    ]
    assert not wide, f"accumulating output connector must not be re-homed onto a whole-array buffer; got {wide}"

    # Value-preservation: the refused shape still computes the right answer, bit-exact.
    out = np.zeros((n, n))
    sdfg(out=out)
    exp = _accumulating_connector_oracle(n)
    assert np.array_equal(out, exp), f"refused shape must stay value-preserving; got\n{out}\nwant\n{exp}"


def test_a_seed_inside_a_loop_indexing_the_accumulator_resets_only_its_column():
    """``for j: map i: acc[i, j] += x[i, j]``: the seed runs every ``j``, so it resets column ``j`` alone."""
    sdfg = dace.SDFG("column_seed")
    sdfg.add_array("x", [4, 4], dace.float64)
    sdfg.add_array("out", [4, 4], dace.float64)
    sdfg.add_transient("acc", [4, 4], dace.float64)
    loop = LoopRegion("L", "j < 4", "j", "j = 0", "j = j + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state(is_start_block=True)
    state.add_mapped_tasklet(
        "m",
        {"i": "0:4"},
        {"v": dace.Memlet("x[i, j]")},
        "o = v",
        {"o": dace.Memlet("acc[i, j]", wcr="lambda a, b: a + b")},
        external_edges=True,
    )
    after = sdfg.add_state_after(loop)
    after.add_nedge(after.add_read("acc"), after.add_write("out"), dace.Memlet("acc[0:4, 0:4]"))
    x = np.arange(16, dtype=np.float64).reshape(4, 4)
    out = np.zeros((4, 4))
    normalize = NormalizeWCR()
    normalize.validate = False

    normalize.source_from_access_nodes(sdfg)
    sdfg(x=x, out=out)

    assert np.array_equal(out, x)


def test_body_folding_into_a_scalar_connector_it_reads_again_keeps_the_product():
    """The body folds ``_out *= src[i]`` and reads ``_out`` back in that state: its private must start at one."""
    n = 16
    sdfg = dace.SDFG("nsdfg_wcr_fold_read_again")
    sdfg.add_array("src", [n], dace.float64)
    sdfg.add_array("acc", [1], dace.float64)
    state = sdfg.add_state("m")
    body = dace.SDFG("body_fold_read_again")
    body.add_array("_in", [1], dace.float64)
    body.add_array("_out", [1], dace.float64)
    body.add_scalar("_seen", dace.float64, transient=True)
    bstate = body.add_state("b")
    fold = bstate.add_tasklet("fold", {"x"}, {"o"}, "o = x")
    out = bstate.add_access("_out")
    bstate.add_edge(bstate.add_read("_in"), None, fold, "x", dace.Memlet("_in[0]"))
    bstate.add_edge(fold, "o", out, None, dace.Memlet("_out[0]", wcr="lambda a, b: a * b"))
    look = bstate.add_tasklet("look", {"y"}, {"z"}, "z = y")
    bstate.add_edge(out, None, look, "y", dace.Memlet("_out[0]"))
    bstate.add_edge(look, "z", bstate.add_write("_seen"), None, dace.Memlet("_seen[0]"))
    me, mx = state.add_map("m", {"i": f"0:{n}"})
    nnode = state.add_nested_sdfg(body, {"_in": None}, {"_out": None})
    state.add_memlet_path(state.add_read("src"), me, nnode, dst_conn="_in", memlet=dace.Memlet("src[i]"))
    state.add_memlet_path(
        nnode, mx, state.add_write("acc"), src_conn="_out", memlet=dace.Memlet("acc[0]", wcr="lambda a, b: a * b")
    )
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    NormalizeWCR().apply_pass(sdfg, {})

    src = np.random.default_rng(2).uniform(0.95, 1.05, size=n)
    acc = np.array([2.0])
    sdfg(src=src, acc=acc)
    assert np.isclose(acc[0], 2.0 * np.prod(src)), f"got {acc[0]}, expected {2.0 * np.prod(src)}"


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
    test_a_seed_inside_a_loop_indexing_the_accumulator_resets_only_its_column()
