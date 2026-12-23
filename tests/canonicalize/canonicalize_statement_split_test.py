# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Python-frontend (numpy-style) value-preservation tests for the statement /
loop-nesting scenarios the redesign targets.

The hard invariant for EVERY case is that canonicalization preserves the value:
the canonicalized SDFG must compute exactly what the un-canonicalized (direct
frontend) SDFG does. Parallelization (maps) is best-effort on top; where the
current pipeline already achieves it we also assert it, otherwise we only require
correctness (and note the aspiration for DistributeLoops / DistributeLoops).

Scenarios (grouped):
* Independent / dependent-but-splittable statements (A=B+C; V=2*A, etc.).
* Anti-dependence by value -- a later statement reads the ORIGINAL (pre-write)
  value of an array the loop also writes (s1244 / s1213 shapes; a recurrence
  whose neighbour read sees the un-updated element).
* Genuinely loop-carried statements that must stay sequential (prefix sum).
* Perfect vs. imperfect 2-D nests.
"""

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.break_anti_dependence import BreakAntiDependence
from dace.transformation.passes.canonicalize.loop_distribution import DistributeLoops
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")


def _nmaps(sdfg):
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))


def _canon_vs_raw(prog, inputs, **symbols):
    """Compile the un-canonicalized SDFG (ground truth) and the canonicalized SDFG
    on identical inputs; assert they agree. Returns the canonicalized SDFG so
    callers can additionally probe structure (maps / loops)."""
    raw = prog.to_sdfg(simplify=True)
    ref = {k: v.copy() for k, v in inputs.items()}
    raw.compile()(**ref, **symbols)

    cand = prog.to_sdfg(simplify=True)
    canonicalize(cand, validate=True)
    got = {k: v.copy() for k, v in inputs.items()}
    cand.compile()(**got, **symbols)

    for k in inputs:
        assert np.allclose(ref[k], got[k], equal_nan=True), f"{prog.name}: '{k}' diverged after canonicalize"
    return cand


def _rand(*shape, seed=0):
    return np.random.default_rng(seed).random(shape)


@dace.program
def two_output_map(x: dace.float64[N], A: dace.float64[N], B: dace.float64[N]):
    for i in dace.map[0:N]:
        t = x[i] * 2.0
        A[i] = t + 1.0
        B[i] = t * t


def test_distribute_loops_leaves_a_multi_output_map_untouched():
    sdfg = two_output_map.to_sdfg(simplify=True)
    assert DistributeLoops().apply_pass(sdfg, {}) is None
    assert _nmaps(sdfg) == 1


LEN_2D = dace.symbol("LEN_2D")


@dace.program
def _forward_read_big_array(a: dace.float64[N], flat: dace.float64[LEN_2D * LEN_2D]):
    for i in range(N):
        flat[4 + i] = flat[8 + i] + a[i]


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_forward_read_anti_dependence_snapshots_and_stays_bit_exact():
    """s422 shape: a forward-read anti-dependence (``flat[4 + i]`` written, ``flat[8 + i]``
    read-ahead). Anti-dependence is allowed by default -- the array is snapshotted before
    the loop and the read-ahead is redirected to the snapshot -- and the result stays
    value-preserving regardless of how the read window relates to the container size."""
    n, l2 = 500, 64  # flat has l2*l2 = 4096 >= n + 8, so flat[8 + i] stays in bounds
    ins = {"a": _rand(n, seed=3), "flat": _rand(l2 * l2, seed=4)}
    cand = _canon_vs_raw(_forward_read_big_array, ins, N=n, LEN_2D=l2)
    assert any("snap" in nm for nm in cand.arrays), "forward-read anti-dependence should snapshot the array"


# The per-edge forward-read break -- one fixture per shape. These live with
# ``BreakAntiDependence(forward_reads=True)``, which owns the rewrite; ``DistributeLoops``
# distributes and breaks nothing. Hand-built single-compute-state loops -- the frontend
# leaves slice states, which yield no single compute state.
def _mixed_loop(name):
    """A ``for i in range(N - 1)`` loop with one (empty) body state."""
    sdfg = dace.SDFG(name)
    loop = LoopRegion("loop", "i < N - 1", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    return sdfg, loop, body


def _pre_state(sdfg, loop):
    """The pre-loop snapshot state ``DistributeLoops`` inserts before ``loop`` (or None)."""
    for e in loop.parent_graph.in_edges(loop):
        if isinstance(e.src, dace.SDFGState):
            return e.src
    return None


def _split_snaps(sdfg):
    return [nm for nm in sdfg.arrays if "_split_snap" in nm]


def test_forward_reads_mixed_forward_read_redirected_to_snapshot():
    """s1244 ``d[i] = a[i] + a[i+1]``: only the read-ahead ``a[i+1]`` moves to the
    snapshot; the same-index ``a[i]`` keeps its live-array (RAW) value.

    Regression pin: the write node ``A`` carries both the write and the forward read, so a
    guard that skipped nodes with ``in_degree > 0`` would miss the anti-dependence entirely.
    """
    sdfg, loop, body = _mixed_loop("split_mixed_s1244")
    for nm in ("A", "B", "D"):
        sdfg.add_array(nm, [N], dace.float64)
    tw = body.add_tasklet("w", {"b"}, {"a"}, "a = b + 1.0")
    wA = body.add_access("A")
    body.add_edge(body.add_read("B"), None, tw, "b", dace.Memlet("B[i]"))
    body.add_edge(tw, "a", wA, None, dace.Memlet("A[i]"))
    tr = body.add_tasklet("r", {"a0", "a1"}, {"d"}, "d = a0 + a1")
    body.add_edge(wA, None, tr, "a0", dace.Memlet("A[i]"))
    body.add_edge(wA, None, tr, "a1", dace.Memlet("A[i + 1]"))
    body.add_edge(tr, "d", body.add_write("D"), None, dace.Memlet("D[i]"))

    assert BreakAntiDependence(forward_reads=True).apply_pass(sdfg, {}) == 1
    (snap,) = _split_snaps(sdfg)
    assert sdfg.arrays[snap].transient
    pre = _pre_state(sdfg, loop)
    assert pre is not None and any(n.data == snap for n in pre.data_nodes())
    assert next(e for e in body.in_edges(tr) if e.dst_conn == "a1").src.data == snap
    assert next(e for e in body.in_edges(tr) if e.dst_conn == "a0").src.data == "A"


def test_forward_reads_copy_forward_read_preserves_destination_subset():
    """``Bout[i] = a[i+1]`` is an access-node copy: redirecting its source to the snapshot
    must keep the destination subset ``Bout[i]``, or the sink is written at ``None``."""
    sdfg, loop, body = _mixed_loop("split_mixed_copy")
    for nm in ("A", "Bout"):
        sdfg.add_array(nm, [N], dace.float64)
    rAb = body.add_read("A")
    th = body.add_tasklet("h", {"x"}, {"y"}, "y = x * 0.5")
    wA = body.add_access("A")
    body.add_edge(rAb, None, th, "x", dace.Memlet("A[i - 1]"))
    body.add_edge(th, "y", wA, None, dace.Memlet("A[i]"))
    wBout = body.add_write("Bout")
    body.add_edge(wA, None, wBout, None, dace.Memlet(data="A", subset="i + 1", other_subset="i"))

    assert BreakAntiDependence(forward_reads=True).apply_pass(sdfg, {}) == 1
    (snap,) = _split_snaps(sdfg)
    in_e = next(e for e in body.in_edges(wBout) if e.data is not None)
    assert in_e.src.data == snap
    dst = in_e.data.get_dst_subset(in_e, body)
    assert dst is not None and str(dst) in ("i", "i:i + 1")
    # The read-behind recurrence a[i-1] is RAW and stays on the live array.
    assert next(e for e in body.out_edges(rAb) if e.data is not None).data.data == "A"


def test_forward_reads_symbolic_forward_offset_is_versioned_strictly():
    """``d[i] = a[i] + a[i + K]`` with symbolic ``K``: the read-ahead is snapshotted only under ``K >= 1``.

    STRICT, not ``>= 0``: a sibling statement writes ``A[i]`` earlier in the SAME iteration, so ``K == 0`` makes
    ``A[i + K]`` alias that just-written value, and reading the stale pre-loop snapshot would be a silent
    miscompile. The loop is versioned on exactly that condition, with the original loop as the fallback; no
    runtime trap remains."""
    from dace.sdfg.state import ConditionalBlock

    sdfg, loop, body = _mixed_loop("split_mixed_symK")
    for nm in ("A", "B", "D"):
        sdfg.add_array(nm, [N], dace.float64)
    sdfg.add_symbol("K", dace.int64)
    tw = body.add_tasklet("w", {"b"}, {"a"}, "a = b + 1.0")
    wA = body.add_access("A")
    body.add_edge(body.add_read("B"), None, tw, "b", dace.Memlet("B[i]"))
    body.add_edge(tw, "a", wA, None, dace.Memlet("A[i]"))
    tr = body.add_tasklet("r", {"a0", "a1"}, {"d"}, "d = a0 + a1")
    body.add_edge(wA, None, tr, "a0", dace.Memlet("A[i]"))
    body.add_edge(wA, None, tr, "a1", dace.Memlet("A[i + K]"))
    body.add_edge(tr, "d", body.add_write("D"), None, dace.Memlet("D[i]"))

    BreakAntiDependence(forward_reads=True).apply_pass(sdfg, {})
    BreakAntiDependence().apply_pass(sdfg, {})
    conditions = [
        c.as_string
        for r in sdfg.all_control_flow_regions()
        if isinstance(r, ConditionalBlock)
        for c, branch in r.branches
        if c is not None
    ]
    assert conditions == ["(1 <= K)"], conditions
    assert not [
        n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.Tasklet) and "abort()" in n.code.as_string
    ]
    sdfg.validate()


def test_forward_reads_symbolic_behind_offset_is_recurrence_noop():
    """``a[i - K]`` is a read-behind RAW recurrence, not an anti-dependence -> no snapshot."""
    sdfg, _loop, body = _mixed_loop("split_mixed_symK_behind")
    sdfg.add_array("A", [N], dace.float64)
    th = body.add_tasklet("h", {"x"}, {"y"}, "y = x * 0.5")
    body.add_edge(body.add_read("A"), None, th, "x", dace.Memlet("A[i - K]"))
    body.add_edge(th, "y", body.add_access("A"), None, dace.Memlet("A[i]"))
    assert BreakAntiDependence(forward_reads=True).apply_pass(sdfg, {}) is None
    assert not _split_snaps(sdfg)


def test_forward_reads_same_index_only_is_noop():
    """``c[i] = a[i]`` (offset 0) reads the value a sibling just wrote this iteration;
    redirecting it to the stale snapshot would be a silent miscompile."""
    sdfg, _loop, body = _mixed_loop("split_mixed_same")
    for nm in ("A", "B", "C"):
        sdfg.add_array(nm, [N], dace.float64)
    tw = body.add_tasklet("w", {"b"}, {"a"}, "a = b + 1.0")
    wA = body.add_access("A")
    body.add_edge(body.add_read("B"), None, tw, "b", dace.Memlet("B[i]"))
    body.add_edge(tw, "a", wA, None, dace.Memlet("A[i]"))
    body.add_edge(wA, None, body.add_write("C"), None, dace.Memlet(data="A", subset="i", other_subset="i"))
    assert BreakAntiDependence(forward_reads=True).apply_pass(sdfg, {}) is None
    assert not _split_snaps(sdfg)


def test_forward_reads_reverse_stride_forward_read_is_not_snapshotted():
    """Reverse stride flips what ``a[i + 1]`` means: with ``i`` decreasing it is the value
    the PREVIOUS iteration wrote (RAW), not a read-ahead. Snapshotting it silently computes
    the wrong ``D`` -- so the split must run the writer of ``A`` first, and the values must match
    the un-split run."""

    def build(name):
        sdfg = dace.SDFG(name)
        loop = LoopRegion("loop", "i > 0", "i", "i = N - 2", "i = i - 1")
        sdfg.add_node(loop, is_start_block=True)
        body = loop.add_state("body", is_start_block=True)
        for nm in ("A", "B", "D"):
            sdfg.add_array(nm, [N], dace.float64)
        tw = body.add_tasklet("w", {"b"}, {"a"}, "a = b + 1.0")
        wA = body.add_access("A")
        body.add_edge(body.add_read("B"), None, tw, "b", dace.Memlet("B[i]"))
        body.add_edge(tw, "a", wA, None, dace.Memlet("A[i]"))
        tr = body.add_tasklet("r", {"a0", "a1"}, {"d"}, "d = a0 + a1")
        body.add_edge(wA, None, tr, "a0", dace.Memlet("A[i]"))
        body.add_edge(wA, None, tr, "a1", dace.Memlet("A[i + 1]"))
        body.add_edge(tr, "d", body.add_write("D"), None, dace.Memlet("D[i]"))
        return sdfg

    n = 16
    a0, b0 = _rand(n, seed=31), _rand(n, seed=32)
    ref = {"A": a0.copy(), "B": b0.copy(), "D": np.zeros(n)}
    build("rev_stride_ref").compile()(**ref, N=n)

    cand_sdfg = build("rev_stride_cand")
    assert DistributeLoops().apply_pass(cand_sdfg, {}) == 1
    loops = [r for r in cand_sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]
    stored = [sorted({n.data for st in lp.states() for n in st.data_nodes() if st.in_degree(n) > 0}) for lp in loops]
    assert stored == [["A"], ["D"]], f"the writer of A must run first, got {stored}"
    got = {"A": a0.copy(), "B": b0.copy(), "D": np.zeros(n)}
    cand_sdfg.compile()(**got, N=n)
    for k in ref:
        assert np.allclose(ref[k], got[k]), f"reverse-stride split diverged on '{k}'"


def test_forward_reads_transient_write_not_snapshotted():
    """Only non-transient (global) arrays are snapshot candidates."""
    sdfg, _loop, body = _mixed_loop("split_mixed_transient")
    sdfg.add_array("A", [N], dace.float64, transient=True)
    sdfg.add_array("D", [N], dace.float64)
    tw = body.add_tasklet("w", {}, {"a"}, "a = 1.0")
    wA = body.add_access("A")
    body.add_edge(tw, "a", wA, None, dace.Memlet("A[i]"))
    tr = body.add_tasklet("r", {"a1"}, {"d"}, "d = a1")
    body.add_edge(wA, None, tr, "a1", dace.Memlet("A[i + 1]"))
    body.add_edge(tr, "d", body.add_write("D"), None, dace.Memlet("D[i]"))
    assert BreakAntiDependence(forward_reads=True).apply_pass(sdfg, {}) is None
    assert not _split_snaps(sdfg)


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
