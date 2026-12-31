# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for ``sift_imperfect_nests``: sink outer-level statements into the
inner loop under boundary guards to make an imperfect nest perfect (GPU-only).

Each test builds a small SDFG (Python frontend or hand-built LoopRegions), applies the pass
with ``target='gpu'``, and asserts both the resulting CFG structure and bit-exact numerics
against a deep copy of the pre-sift SDFG. Refusal tests assert the pass is a no-op and that
the (unchanged) SDFG still matches its sequential oracle.
"""

import copy
import os

# dace lazily ``from mpi4py import MPI`` during ``to_sdfg``; steer Open MPI off UCX before
# that import so MPI_Init does not stall. ``setdefault`` defers to external configuration.
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")
os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.passes.canonicalize.loop_distribution import DistributeLoops
from dace.transformation.passes.canonicalize.sift_statements_into_perfect_nest import (
    reloadable,
    sift_imperfect_nests,
)
from tests.cfg_tree import assert_tree_matches_a_reset, spy_on_resets

N = dace.symbol("N")
M = dace.symbol("M")


def _loops(sdfg):
    return [c for c in sdfg.all_control_flow_regions(recursive=True) if isinstance(c, LoopRegion)]


def _conds(sdfg):
    return [c for c in sdfg.all_control_flow_regions(recursive=True) if isinstance(c, ConditionalBlock)]


def _inner_loop(sdfg, var="j"):
    return next(l for l in _loops(sdfg) if l.loop_variable == var)


def _outer_loop(sdfg, var="i"):
    return next(l for l in _loops(sdfg) if l.loop_variable == var)


def _cond_string(cb: ConditionalBlock) -> str:
    return cb.branches[0][0].as_string


def _region_writes(region, name: str) -> bool:
    """True iff ``name`` is written by any state inside ``region`` (a ConditionalBlock branch)."""
    for st in region.states():
        for n in st.nodes():
            if isinstance(n, nodes.AccessNode) and n.data == name and st.in_degree(n) > 0:
                return True
    return False


# Frontend kernels (concrete inner bound => inner loop provably non-empty, so S1 passes).
@dace.program
def _pre_only(a: dace.float64[N, 5], b: dace.float64[N, 5], s: dace.float64[N]):
    for i in range(N):
        s[i] = a[i, 0]
        for j in range(5):
            b[i, j] = a[i, j] + s[i]


@dace.program
def _pre_unread(a: dace.float64[N, 5], b: dace.float64[N, 5], s: dace.float64[N]):
    # The pre statement writes ``s[i]``, which the inner loop does not read: sifted, nothing is carried across ``j``.
    for i in range(N):
        s[i] = a[i, 0] * 2.0
        for j in range(5):
            b[i, j] = a[i, j] + 1.0


@dace.program
def _post_only(a: dace.float64[N, 5], b: dace.float64[N, 5], c: dace.float64[N]):
    # Post block reads the inner loop's last-column output; element-wise (no reduction) so the
    # result is bit-exact and deterministic regardless of how the compiler vectorizes the body.
    for i in range(N):
        for j in range(5):
            b[i, j] = a[i, j] + 1.0
        c[i] = b[i, 4] * 2.0


@dace.program
def _pre_and_post(a: dace.float64[N, 5], c: dace.float64[N]):
    for i in range(N):
        acc = 0.0
        for j in range(5):
            acc += a[i, j]
        c[i] = acc


@dace.program
def _pre_and_post_shared(a: dace.float64[N, 5], b: dace.float64[N, 5], c: dace.float64[N]):
    # A per-row scalar only the post statement reads: nothing is carried across ``j``, so the sift applies.
    for i in range(N):
        t = a[i, 0] * 2.0
        for j in range(5):
            b[i, j] = a[i, j] + 1.0
        c[i] = b[i, 4] + t


LEN = dace.symbol("LEN", dtype=dace.int64, positive=True)


@dace.program
def _row_gather(a: dace.float64[LEN, LEN], idx: dace.int32[LEN], b: dace.float64[LEN, LEN]):
    # srad's directional derivative: a per-row neighbour index every inner iteration reads.
    for i in range(LEN):
        n = idx[i]
        for j in range(LEN):
            b[i, j] = a[n, j] - a[i, j]


@dace.program
def _row_sums(a: dace.float64[LEN, LEN], out: dace.float64[LEN]):
    for i in range(LEN):
        s = 0.0
        for j in range(LEN):
            s = s + a[i, j]
        out[i] = s


@dace.program
def _maybe_empty(a: dace.float64[N, M], c: dace.float64[N]):
    # M is a free symbol: range(M) is NOT provably non-empty, so the pass must refuse (S1).
    for i in range(N):
        acc = 0.0
        for j in range(M):
            acc += a[i, j]
        c[i] = acc


@dace.program
def _outer_carry(a: dace.float64[N, 5], y: dace.float64[N], z: dace.float64[N, 5]):
    # y written at i (post) and read at i-1 (pre): an outer-axis loop-carried dependence (S7).
    for i in range(1, N):
        pv = y[i - 1]
        for j in range(5):
            z[i, j] = a[i, j] + pv
        y[i] = z[i, 4]


@dace.program
def _neighbour_accumulate(w: dace.float64[9], idx: dace.int64[4, 9], c: dace.float64[4, 9], acc: dace.float64[9]):
    # velocity_tendencies' gathers: every neighbour n adds into the same acc, a carry on the outer axis.
    for n in range(4):
        g = np.empty((9,), dace.float64)
        for b in range(9):
            g[b] = w[idx[n, b]]
        acc[:] = acc + c[n] * g


def _build_interstate_sdfg() -> dace.SDFG:
    """Hand-built imperfect nest whose pre state is fed by an interstate-edge assignment.

    ``for i: { pre_head --(t = 2*i)--> [s[i] = a[i,0] + t] ; for j in 5: b[i,j] = a[i,j] + 1 }``.
    The ``t = 2*i`` assignment lives on the internal pre edge; the sift must carry it into the
    ``j == 0`` guard together with the state that reads it.
    """
    sdfg = dace.SDFG("istate_kern")
    sdfg.add_array("a", [N, 5], dace.float64)
    sdfg.add_array("b", [N, 5], dace.float64)
    sdfg.add_array("s", [N], dace.float64)
    sdfg.add_symbol("t", dace.float64)

    outer = LoopRegion("i_loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(outer, is_start_block=True)

    pre_head = outer.add_state("pre_head", is_start_block=True)
    pre_state = outer.add_state("pre_state")
    ar = pre_state.add_read("a")
    sw = pre_state.add_write("s")
    ptk = pre_state.add_tasklet("pre", {"inp"}, {"out"}, "out = inp + t")
    pre_state.add_edge(ar, None, ptk, "inp", dace.Memlet("a[i, 0]"))
    pre_state.add_edge(ptk, "out", sw, None, dace.Memlet("s[i]"))

    inner = LoopRegion("j_loop", "j < 5", "j", "j = 0", "j = j + 1")
    body = inner.add_state("body", is_start_block=True)
    ba = body.add_read("a")
    bw = body.add_write("b")
    btk = body.add_tasklet("body", {"ina"}, {"out"}, "out = ina + 1.0")
    body.add_edge(ba, None, btk, "ina", dace.Memlet("a[i, j]"))
    body.add_edge(btk, "out", bw, None, dace.Memlet("b[i, j]"))

    outer.add_node(inner)
    outer.add_edge(pre_head, pre_state, dace.InterstateEdge(assignments={"t": "2*i"}))
    outer.add_edge(pre_state, inner, dace.InterstateEdge())
    return sdfg


# Tests
def test_pre_only_sift():
    """``for i: { s[i]=2*a[i,0]; for j: b=a+1 }`` -> the pre state moves into a ``j == 0`` guard
    that is the first inner block; outer body left with one child; bit-exact."""
    rng = np.random.default_rng(42)
    n = 7
    a = rng.random((n, 5))
    base = _pre_unread.to_sdfg(simplify=True)
    ref_b, ref_s = np.zeros((n, 5)), np.zeros(n)
    copy.deepcopy(base)(a=a.copy(), b=ref_b, s=ref_s, N=n)

    sdfg = _pre_unread.to_sdfg(simplify=True)
    assert sift_imperfect_nests(sdfg) == 1
    sdfg.validate()

    outer, inner = _outer_loop(sdfg), _inner_loop(sdfg)
    assert list(outer.nodes()) == [inner]  # exactly one child
    assert isinstance(inner.start_block, ConditionalBlock)  # pre-guard is the first inner block
    assert _cond_string(inner.start_block) == "(j == 0)"
    assert _region_writes(inner.start_block.branches[0][1], "s")  # the s[i]=... statement sifted in
    assert len(_conds(sdfg)) == 1

    out_b, out_s = np.zeros((n, 5)), np.zeros(n)
    sdfg(a=a.copy(), b=out_b, s=out_s, N=n)
    assert np.array_equal(out_b, ref_b)
    assert np.array_equal(out_s, ref_s)


def test_post_only_sift():
    """``for i: { for j: b=a+1; c[i]=b[i,4]*2 }`` -> the post state moves into a ``j == 4`` guard
    that is the last inner block; bit-exact vs the pre-sift SDFG."""
    rng = np.random.default_rng(42)
    n = 7
    a = rng.random((n, 5))
    base = _post_only.to_sdfg(simplify=True)
    ref_b, ref_c = np.zeros((n, 5)), np.zeros(n)
    copy.deepcopy(base)(a=a.copy(), b=ref_b, c=ref_c, N=n)

    sdfg = _post_only.to_sdfg(simplify=True)
    assert sift_imperfect_nests(sdfg) == 1
    sdfg.validate()

    inner = _inner_loop(sdfg)
    sinks = inner.sink_nodes()
    assert len(sinks) == 1 and isinstance(sinks[0], ConditionalBlock)  # post-guard is the last block
    assert _cond_string(sinks[0]) == "(j == 4)"
    assert _region_writes(sinks[0].branches[0][1], "c")
    assert not isinstance(inner.start_block, ConditionalBlock)  # no pre-guard
    assert len(_conds(sdfg)) == 1

    out_b, out_c = np.zeros((n, 5)), np.zeros(n)
    sdfg(a=a.copy(), b=out_b, c=out_c, N=n)
    assert np.array_equal(out_c, ref_c)
    assert np.array_equal(out_b, ref_b)


def test_pre_and_post_sift():
    """``for i: { t=2*a[i,0]; for j: b[i,j]=a[i,j]+1; c[i]=b[i,4]+t }`` -> two guards: ``j == 0``
    first (the pre) and ``j == 4`` last (the post)."""
    rng = np.random.default_rng(42)
    n = 8
    a = rng.random((n, 5))
    ref_b, ref_c = np.zeros((n, 5)), np.zeros(n)
    _pre_and_post_shared.to_sdfg(simplify=True)(a=a.copy(), b=ref_b, c=ref_c, N=n)

    sdfg = _pre_and_post_shared.to_sdfg(simplify=True)
    assert sift_imperfect_nests(sdfg) == 1
    sdfg.validate()

    inner = _inner_loop(sdfg)
    assert isinstance(inner.start_block, ConditionalBlock) and _cond_string(inner.start_block) == "(j == 0)"
    sinks = inner.sink_nodes()
    assert len(sinks) == 1 and isinstance(sinks[0], ConditionalBlock) and _cond_string(sinks[0]) == "(j == 4)"
    assert len(_conds(sdfg)) == 2

    out_b, out_c = np.zeros((n, 5)), np.zeros(n)
    sdfg(a=a.copy(), b=out_b, c=out_c, N=n)
    assert np.array_equal(out_b, ref_b) and np.array_equal(out_c, ref_c)


def test_refuses_a_reduction_the_inner_loop_carries():
    """``for i: { acc=0; for j: acc+=a[i,j]; c[i]=acc }`` stays as it is: ``LoopToReduce`` lifts it,
    while the sifted form keeps an accumulator ``LoopToMap`` cannot privatize."""
    sdfg = _pre_and_post.to_sdfg(simplify=True)
    assert sift_imperfect_nests(sdfg) == 0


def test_refuses_a_pre_value_the_inner_body_reads():
    """``for i: { s[i]=a[i,0]; for j: b=a+s }`` stays as it is: guarded at ``j == 0``, ``s[i]`` would be written
    by the first inner iteration and read by every later one, a carry that keeps the inner loop sequential."""
    sdfg = _pre_only.to_sdfg(simplify=True)
    assert sift_imperfect_nests(sdfg) == 0


def test_row_gather_parallelizes_on_gpu():
    """The per-row index ``n = idx[i]`` the inner body reads stays outside it: sifted under ``j == 0``, it left
    both loops on the host and the GPU launched one kernel per row. Both axes must become maps."""
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = _row_gather.to_sdfg(simplify=False)
    canonicalize(sdfg, target="gpu", validate_all=False)
    assert not _loops(sdfg)
    rng = np.random.default_rng(3)
    n = 6
    a, idx = rng.random((n, n)), rng.integers(0, n, n).astype(np.int32)
    b = np.zeros((n, n))
    sdfg(a=a, idx=idx, b=b, LEN=n)
    assert np.array_equal(b, a[idx] - a)


def test_row_sums_parallelize_on_gpu():
    """With a positive bound the inner loop is provably non-empty, which let the sift bury the row
    reduction and leave both loops sequential on the GPU: the outer axis must become a map."""
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = _row_sums.to_sdfg(simplify=False)
    canonicalize(sdfg, target="gpu", validate_all=False)
    maps = [n.map for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert [str(m.range) for m in maps] == ["0:LEN"]
    assert not _loops(sdfg)


def test_interstate_assignment_sifts_with_statement():
    """The interstate assignment ``t = 2*i`` feeding the pre state must sift down WITH the state
    into the ``j == 0`` guard; nothing is left assigning ``t`` in the outer body; bit-exact."""
    rng = np.random.default_rng(42)
    n = 6
    a = rng.random((n, 5))
    base = _build_interstate_sdfg()
    base.validate()
    ref = np.zeros((n, 5))
    copy.deepcopy(base)(a=a.copy(), b=ref, s=np.zeros(n), N=n)

    sdfg = _build_interstate_sdfg()
    assert sift_imperfect_nests(sdfg) == 1
    sdfg.validate()

    # No stray interstate assignment left in the outer body.
    outer = _outer_loop(sdfg)
    assert all(not e.data.assignments for e in outer.edges())

    # Both the assignment and the writing state live inside the j == 0 guard.
    guard = _inner_loop(sdfg).start_block
    assert isinstance(guard, ConditionalBlock) and _cond_string(guard) == "(j == 0)"
    region = guard.branches[0][1]
    assert any("t" in e.data.assignments for e in region.edges())
    assert _region_writes(region, "s")

    out, out_s = np.zeros((n, 5)), np.zeros(n)
    sdfg(a=a.copy(), b=out, s=out_s, N=n)
    assert np.array_equal(out, ref)
    assert np.array_equal(out_s, a[:, 0] + 2.0 * np.arange(n))


def test_refuses_possibly_empty_inner_loop():
    """A free-symbol inner bound ``range(M)`` is not provably >= 1: sifting the post store would
    drop it when M == 0, so the pass refuses (S1). Verified correct at M == 0."""
    sdfg = _maybe_empty.to_sdfg(simplify=True)
    assert sift_imperfect_nests(sdfg) == 0
    sdfg.validate()

    c = np.full(4, 9.0)
    sdfg(a=np.zeros((4, 0)), c=c, N=4, M=0)
    assert np.array_equal(c, np.zeros(4))  # post store ran even though the inner loop did not


def test_cpu_target_noop():
    """The sink is GPU-only. The matcher itself is target-agnostic, so the policy lives in
    ``DistributeLoops``: under ``target='cpu'`` no boundary guard is ever introduced."""
    rng = np.random.default_rng(42)
    n = 6
    a = rng.random((n, 5))
    base = _pre_and_post_shared.to_sdfg(simplify=True)
    ref_b, ref = np.zeros((n, 5)), np.zeros(n)
    copy.deepcopy(base)(a=a.copy(), b=ref_b, c=ref, N=n)

    sdfg = _pre_and_post_shared.to_sdfg(simplify=True)
    conds_before = len(_conds(sdfg))
    DistributeLoops(target="cpu").apply_pass(sdfg, {})
    sdfg.validate()
    assert len(_conds(sdfg)) == conds_before  # no boundary guard was introduced

    out_b, out = np.zeros((n, 5)), np.zeros(n)
    sdfg(a=a.copy(), b=out_b, c=out, N=n)
    assert np.array_equal(out_b, ref_b) and np.array_equal(out, ref)


def test_refuses_outer_axis_carry():
    """An outer-i loop-carried dependence (pre reads row i-1 that post wrote at i-1) is refused
    (S7): interchange after perfect nesting would break it. No-op, bit-exact vs sequential oracle."""
    rng = np.random.default_rng(42)
    n = 6
    a = rng.random((n, 5))
    y0 = rng.random(n)
    z0 = np.zeros((n, 5))

    sdfg = _outer_carry.to_sdfg(simplify=True)
    assert sift_imperfect_nests(sdfg) == 0
    sdfg.validate()

    out_y, out_z = y0.copy(), z0.copy()
    sdfg(a=a.copy(), y=out_y, z=out_z, N=n)

    # Sequential oracle honouring the i -> i-1 carry.
    exp_y, exp_z = y0.copy(), z0.copy()
    for i in range(1, n):
        pv = exp_y[i - 1]
        for j in range(5):
            exp_z[i, j] = a[i, j] + pv
        exp_y[i] = exp_z[i, 4]
    assert np.array_equal(out_y, exp_y)
    assert np.array_equal(out_z, exp_z)


def test_refuses_an_accumulation_across_the_outer_axis():
    """A post statement reading and writing ``acc`` at elements free of ``n`` is refused: the outer axis stays
    sequential either way, and the guarded statement would serialize the gather loop it reads."""
    rng = np.random.default_rng(7)
    n = 9
    w, c, acc = rng.random(n), rng.random((4, n)), rng.random(n)
    idx = rng.integers(0, n, (4, n))

    sdfg = _neighbour_accumulate.to_sdfg(simplify=True)
    assert sift_imperfect_nests(sdfg) == 0
    out = acc.copy()
    sdfg(w=w, idx=idx, c=c, acc=out)
    expected = acc + sum(c[k] * w[idx[k]] for k in range(4))
    assert np.allclose(out, expected)


def test_an_ordering_edge_into_the_accumulator_read_does_not_hide_it():
    sdfg = _neighbour_accumulate.to_sdfg(simplify=True)
    ordered = 0
    for state in sdfg.states():
        for read in [n for n in state.data_nodes() if n.data == "acc" and state.in_degree(n) == 0]:
            state.add_nedge(state.add_access("w"), read, dace.Memlet())
            ordered += 1
    assert ordered
    assert sift_imperfect_nests(sdfg) == 0


def test_new_start_block_set_correctly():
    """After a pre-sift the inner loop's start block must BE the pre-guard ConditionalBlock, so
    dominator-based analysis stays correct: simplify() runs without KeyError and stays bit-exact."""
    rng = np.random.default_rng(42)
    n = 6
    a = rng.random((n, 5))

    sdfg = _pre_unread.to_sdfg(simplify=True)
    assert sift_imperfect_nests(sdfg) == 1

    inner = _inner_loop(sdfg)
    start = inner.start_block
    assert isinstance(start, ConditionalBlock) and _cond_string(start) == "(j == 0)"

    sdfg.simplify()  # dominator / dead-state analysis: must not raise on a mis-set start block
    sdfg.validate()

    out_b, out_s = np.zeros((n, 5)), np.zeros(n)
    sdfg(a=a.copy(), b=out_b, s=out_s, N=n)
    assert np.array_equal(out_b, a + 1.0) and np.array_equal(out_s, a[:, 0] * 2.0)


@pytest.mark.parametrize("target", ["cpu", "gpu"])
def test_aligned_pre_shape_is_distributed_not_sunk(target):
    """When the pre statement and the inner body meet at the SAME parent index -- ``s[i]`` written
    then ``s[i]`` read -- the distribution separates them into two perfect nests on either target,
    and no boundary guard is needed. The sink runs last in the round precisely so it only has to
    handle what distribution could not separate."""
    rng = np.random.default_rng(42)
    n = 6
    a = rng.random((n, 5))
    ref_b, ref_s = np.zeros((n, 5)), np.zeros(n)
    _pre_only.to_sdfg(simplify=True)(a=a.copy(), b=ref_b, s=ref_s, N=n)

    sdfg = _pre_only.to_sdfg(simplify=True)
    guards_before = len(_conds(sdfg))
    assert DistributeLoops(target=target).apply_pass(sdfg, {})
    sdfg.validate()
    assert len(_conds(sdfg)) == guards_before, "a distributed nest needs no boundary guard"
    assert len(_loops(sdfg)) == 3, "one bare-statement nest plus the two levels of the inner nest"

    out_b, out_s = np.zeros((n, 5)), np.zeros(n)
    sdfg(a=a.copy(), b=out_b, s=out_s, N=n)
    assert np.allclose(out_b, ref_b) and np.allclose(out_s, ref_s)


def test_sift_is_idempotent():
    """Re-running must be a no-op -- the pass sits in the canonicalize fixpoint."""
    sdfg = _pre_unread.to_sdfg(simplify=True)
    assert sift_imperfect_nests(sdfg) == 1
    assert sift_imperfect_nests(sdfg) == 0


# Reproducer: Passes that move blocks through add_node no longer run set_nested_sdfg_parent_references (bdf3ecd50e)
def test_sifting_keeps_the_cfg_list_of_a_fresh_reset(monkeypatch):
    """A sift deep-copies statements into guards inside the inner loop; ``add_node`` lists every copy."""
    sdfg = _pre_and_post_shared.to_sdfg(simplify=True)
    resets = spy_on_resets(monkeypatch)
    assert sift_imperfect_nests(sdfg) == 1
    monkeypatch.undo()
    assert resets == []
    assert len(_conds(sdfg)) == 2
    assert_tree_matches_a_reset(sdfg)
    sdfg.validate()


def test_inner_loop_whose_body_moves_its_bound_is_refused():
    """``for j <= M`` with ``M = M - 1`` in the body: the guard ``j == M`` would never meet the last iteration."""
    sdfg = dace.SDFG("sift_moving_inner_bound")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("b", [64], dace.int64)
    sdfg.add_array("c", [2], dace.int64)
    outer = LoopRegion("outer", "i < 2", "i", "i = 0", "i = i + 1")
    sdfg.add_node(outer, is_start_block=True)
    inner = LoopRegion("inner", "j <= M", "j", "j = M - 2", "j = j + 1")
    outer.add_node(inner, is_start_block=True)
    body = inner.add_state("body", is_start_block=True)
    body.add_edge(body.add_tasklet("t", {}, {"o"}, "o = 1"), "o", body.add_write("b"), None, dace.Memlet("b[j]"))
    inner.add_edge(body, inner.add_state("bump"), dace.InterstateEdge(assignments={"M": "M - 1"}))
    post = outer.add_state_after(inner, "post")
    post.add_edge(post.add_tasklet("t", {}, {"o"}, "o = 1"), "o", post.add_write("c"), None, dace.Memlet("c[i]"))

    assert sift_imperfect_nests(sdfg) == 0
    b, c = np.zeros(64, dtype=np.int64), np.zeros(2, dtype=np.int64)
    sdfg(b=b, c=c, M=20)
    assert c.tolist() == [1, 1] and b.sum() == 4


@dace.program
def reload_after_write(a: dace.float64[N], b: dace.float64[N, 4], c: dace.float64[N, 4]):
    for i in range(N):
        t = a[i]
        for j in range(4):
            a[i] = b[i, j]
            c[i, j] = t


@pytest.mark.parametrize("loads_only", [True, False])
def test_a_load_whose_source_the_inner_loop_writes_is_not_repeated(loads_only):
    """Reproducer: the sift ran ``t = a[i]`` again in every ``j`` iteration, after ``a[i] = b[i, j]``."""
    sdfg = reload_after_write.to_sdfg(simplify=True)
    sdfg.name = f"reload_after_write_{loads_only}"
    sift_imperfect_nests(sdfg, loads_only=loads_only)
    rng = np.random.default_rng(0)
    a, b, c = rng.random(5), rng.random((5, 4)), np.zeros((5, 4))
    expected = np.repeat(a[:, None], 4, axis=1)
    sdfg(a=a, b=b, c=c, N=5)
    assert np.array_equal(c, expected)


@pytest.mark.parametrize("shifted", [True, False])
def test_a_load_repeats_only_when_no_other_load_moves_its_source(shifted):
    """``t = u; u = a[i]`` run twice gives ``t = a[i]``. ``t = a[i]; u = a[i]`` gives the same scalars."""
    sdfg = dace.SDFG(f"repeated_loads_{shifted}")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    sdfg.add_scalar("u", dace.float64, transient=True)
    outer = LoopRegion("outer", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(outer, is_start_block=True)
    pre = [outer.add_state("first", is_start_block=True), outer.add_state("second")]
    inner = LoopRegion("inner", "j < 4", "j", "j = 0", "j = j + 1")
    outer.add_node(inner)
    outer.add_edge(pre[0], pre[1], dace.InterstateEdge())
    outer.add_edge(pre[1], inner, dace.InterstateEdge())
    inner.add_state("body", is_start_block=True)
    source = dace.Memlet("u[0]") if shifted else dace.Memlet("a[i]")
    pre[0].add_nedge(pre[0].add_read(source.data), pre[0].add_write("t"), source)
    pre[1].add_nedge(pre[1].add_read("a"), pre[1].add_write("u"), dace.Memlet("a[i]"))
    assert reloadable(outer, inner, pre) == (not shifted)


# Reproducer (never remove): a statement behind the inner loop read its iterator, and sifted under ``j == last`` got the
# last iterate where the loop leaves the first value past the end.
def test_a_statement_reading_the_inner_iterator_is_not_sunk():
    sdfg = dace.SDFG("iterator_read_behind")
    sdfg.add_array("a", [4, 5], dace.float64)
    sdfg.add_array("b", [4], dace.float64)
    outer = LoopRegion("outer", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(outer, is_start_block=True)
    inner = LoopRegion("inner", "j < 5", "j", "j = 0", "j = j + 1")
    outer.add_node(inner, is_start_block=True)
    body = inner.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("one", {}, {"o"}, "o = 1")
    body.add_edge(tasklet, "o", body.add_write("a"), None, dace.Memlet("a[i, j]"))
    behind = outer.add_state_after(inner, "behind")
    tasklet = behind.add_tasklet("past", {}, {"o"}, "o = j")
    behind.add_edge(tasklet, "o", behind.add_write("b"), None, dace.Memlet("b[i]"))

    assert not sift_imperfect_nests(sdfg)
    a, b = np.zeros((4, 5)), np.zeros(4)
    sdfg(a=a, b=b)
    np.testing.assert_array_equal(b, np.full(4, 5.0))


if __name__ == "__main__":
    test_pre_only_sift()
    test_post_only_sift()
    test_pre_and_post_sift()
    test_refuses_a_reduction_the_inner_loop_carries()
    test_refuses_a_pre_value_the_inner_body_reads()
    test_row_gather_parallelizes_on_gpu()
    test_row_sums_parallelize_on_gpu()
    test_interstate_assignment_sifts_with_statement()
    test_refuses_possibly_empty_inner_loop()
    test_cpu_target_noop()
    test_refuses_outer_axis_carry()
    test_refuses_an_accumulation_across_the_outer_axis()
    test_an_ordering_edge_into_the_accumulator_read_does_not_hide_it()
    test_new_start_block_set_correctly()
    for target in ("cpu", "gpu"):
        test_aligned_pre_shape_is_distributed_not_sunk(target)
    test_sift_is_idempotent()
    with pytest.MonkeyPatch.context() as patch:
        test_sifting_keeps_the_cfg_list_of_a_fresh_reset(patch)
    test_inner_loop_whose_body_moves_its_bound_is_refused()
    for only in (True, False):
        test_a_load_whose_source_the_inner_loop_writes_is_not_repeated(only)
    for shifted in (True, False):
        test_a_load_repeats_only_when_no_other_load_moves_its_source(shifted)
    test_a_statement_reading_the_inner_iterator_is_not_sunk()
