# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for ``FuseLoops`` on loops over adjacent index ranges.

Two directly-consecutive, identical-bodied, unit-stride loops over adjacent ranges (``[A, B)`` then ``[B, C)``) are the
main-body / remainder split of a hand-tiled loop: joined, a tiled reduction lifts to a single ``Reduce`` (exact)
instead of two un-chained ``Reduce`` nodes writing the same accumulator (half-sum). ``FuseLoops`` (``LoopFusion``) joins
them, and folds the split accumulator ``tail = 0; loop; acc + tail``.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate.state_fusion_with_happens_before import StateFusionExtended
from dace.transformation.passes.canonicalize.fuse_scopes import FuseScopes
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.pattern_matching import PatternMatchAndApplyRepeated

N = dace.symbol("N")


@dace.program
def _two_adjacent_sums(a: dace.float64[N], out: dace.float64[1]):
    s = 0.0
    for i in range(0, 10):
        s = s + a[i]
    for i in range(10, N):
        s = s + a[i]
    out[0] = s


@dace.program
def _two_diff_accum(a: dace.float64[N], out: dace.float64[2]):
    s = 0.0
    t = 0.0
    for i in range(0, 10):
        s = s + a[i]
    for i in range(10, N):
        t = t + a[i]
    out[0] = s
    out[1] = t


@dace.program
def _non_adjacent_sums(a: dace.float64[N], out: dace.float64[1]):
    s = 0.0
    for i in range(0, 5):
        s = s + a[i]
    for i in range(10, N):  # gap [5, 10) -- ranges are not adjacent
        s = s + a[i]
    out[0] = s


@dace.program
def _lu_view_and_copy_tie(A: dace.float64[N, N]):
    # PolyBench lu's row/col-view matmul shape (A[i, :j] @ A[:j, j]): canonicalizing this
    # ties a View's boundary edge (connector 'views') against a plain AccessNode copy
    # edge (connector None) on otherwise-identical tile/remainder loop bodies.
    for i in range(N):
        for j in range(i):
            A[i, j] -= A[i, :j] @ A[:j, j]
            A[i, j] /= A[j, j]
        for j in range(i, N):
            A[i, j] -= A[i, :i] @ A[:i, j]


def _nloops(sdfg):
    return sum(
        1 for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion) and r.loop_variable
    )


def _nreduces(sdfg):
    return sum(
        1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.LibraryNode) and "Reduce" in type(n).__name__
    )


def _prep(prog):
    """Lower a program to single-state-bodied LoopRegions (simplify + state
    fusion) so the pass -- which matches single-state bodies -- can be exercised
    in isolation on the frontend shape."""
    sdfg = prog.to_sdfg(simplify=True)
    sdfg.simplify()
    PatternMatchAndApplyRepeated([StateFusionExtended()]).apply_pass(sdfg, {})
    return sdfg


def test_fuses_two_adjacent_reduction_loops():
    """Two adjacent identical reduction loops fuse into one; value exact."""
    sdfg = _prep(_two_adjacent_sums)
    assert _nloops(sdfg) == 2
    fused = FuseScopes(perform_map_fusion=False).apply_pass(sdfg, {})
    assert fused == 1, "the two adjacent identical loops must fuse into one"
    assert _nloops(sdfg) == 1
    sdfg.validate()

    n = 25
    rng = np.random.default_rng(0)
    a = rng.standard_normal(n)
    out = np.zeros(1)
    sdfg(a=a.copy(), out=out, N=n)
    assert np.isclose(out[0], np.sum(a)), f"got {out[0]} expected {np.sum(a)}"


def test_end_to_end_single_reduce_and_exact():
    """Full canonicalize collapses the two adjacent reduction loops to one loop
    that lifts to a SINGLE Reduce -- not two un-chained reduces (the half-sum)."""
    sdfg = _two_adjacent_sums.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    sdfg.validate()
    assert _nloops(sdfg) == 0, "the fused reduction must fully lift"
    assert _nreduces(sdfg) == 1, "exactly one Reduce over the whole range"

    n = 25
    rng = np.random.default_rng(1)
    a = rng.standard_normal(n)
    out = np.zeros(1)
    sdfg(a=a.copy(), out=out, N=n)
    assert np.isclose(out[0], np.sum(a)), f"got {out[0]} expected {np.sum(a)}"


def test_different_accumulators_not_fused():
    """Adjacent loops that reduce into DIFFERENT accumulators are not fused
    (their bodies differ) and stay value-correct."""
    sdfg = _prep(_two_diff_accum)
    assert _nloops(sdfg) == 2
    assert FuseScopes(perform_map_fusion=False).apply_pass(sdfg, {}) is None, "different bodies must not fuse"
    assert _nloops(sdfg) == 2
    sdfg.validate()

    n = 25
    rng = np.random.default_rng(2)
    a = rng.standard_normal(n)
    out = np.zeros(2)
    sdfg(a=a.copy(), out=out, N=n)
    assert np.isclose(out[0], np.sum(a[:10]))
    assert np.isclose(out[1], np.sum(a[10:]))


def test_non_adjacent_ranges_not_fused():
    """Adjacent-in-CFG loops whose index ranges leave a gap are not fused."""
    sdfg = _prep(_non_adjacent_sums)
    assert _nloops(sdfg) == 2
    assert FuseScopes(perform_map_fusion=False).apply_pass(sdfg, {}) is None, "non-adjacent ranges must not fuse"
    assert _nloops(sdfg) == 2
    sdfg.validate()

    n = 25
    rng = np.random.default_rng(3)
    a = rng.standard_normal(n)
    out = np.zeros(1)
    sdfg(a=a.copy(), out=out, N=n)
    assert np.isclose(out[0], np.sum(a[:5]) + np.sum(a[10:]))


def test_view_and_plain_copy_edge_tie_does_not_raise_typeerror():
    """PolyBench ``lu``'s row/col-view matmul body, run through the FULL canonicalize
    pipeline (this is where the tying shape actually arises -- not at the frontend/simplify
    level): ``_state_signature`` must not crash comparing a View edge's 'views' connector
    against a plain copy edge's None. Before the fix this raised
    ``TypeError: '<' not supported between instances of 'NoneType' and 'str'``."""
    sdfg = _lu_view_and_copy_tie.to_sdfg(simplify=True)
    sdfg.validate()
    canonicalize(sdfg, target="cpu")
    sdfg.validate()


# Reproducer: Fix ordering-edge, WCR and View handling across the simplify and canonicalize passes (4d46aa8edf)
def test_bodies_differing_only_in_a_copy_memlets_destination_are_not_fused():
    """`other_subset` is the destination side of a copy memlet: two bodies differing only there are
    two different statements, and fusing deletes one of them."""
    import copy

    from dace.sdfg.sdfg import InterstateEdge
    from dace.sdfg.state import LoopRegion

    def make_loop(label, lo, hi, dst):
        loop = LoopRegion(
            label, condition_expr=f"i < {hi}", loop_var="i", initialize_expr=f"i = {lo}", update_expr="i = i + 1"
        )
        st = loop.add_state("body", is_start_block=True)
        st.add_edge(
            st.add_access("A"), None, st.add_access("B"), None, dace.Memlet(data="A", subset="i, 0:2", other_subset=dst)
        )
        return loop

    sdfg = dace.SDFG("fuse_other_subset")
    sdfg.add_array("A", [8, 2], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    first, second = make_loop("loop1", 0, 4, "0:2"), make_loop("loop2", 4, 8, "2:4")
    sdfg.add_node(first, is_start_block=True)
    sdfg.add_node(second)
    sdfg.add_edge(first, second, InterstateEdge())
    sdfg.validate()

    def run(g):
        args = {"A": np.arange(16, dtype=np.float64).reshape(8, 2), "B": np.zeros(4)}
        g(**args)
        return args["B"]

    oracle = run(copy.deepcopy(sdfg))
    assert np.array_equal(oracle, np.array([6.0, 7.0, 14.0, 15.0]))

    assert FuseScopes(perform_map_fusion=False).apply_pass(sdfg, {}) is None
    assert [b.label for b in sdfg.nodes()] == ["loop1", "loop2"]
    assert np.array_equal(run(sdfg), oracle)


@dace.program
def _empty_second_side(a: dace.float64[10], x: dace.float64[10], m: dace.int64, n: dace.int64):
    for i in range(0, m):
        a[i] = x[i] + 100.0
    for j in range(m, n):
        a[j] = x[j] + 100.0


def test_fused_range_keeps_the_iterations_of_an_empty_side():
    """With ``m > n`` the second loop is empty, and the union is ``[0, m)``, not ``[0, n)``."""
    sdfg = _empty_second_side.to_sdfg(simplify=True)
    assert FuseScopes(perform_map_fusion=False).apply_pass(sdfg, {}) == 1
    a = np.zeros(10)
    sdfg(a=a, x=np.arange(10.0), m=5, n=3)
    assert np.array_equal(a[:6], [100.0, 101.0, 102.0, 103.0, 104.0, 0.0])


@dace.program
def _swapped_scratches(c: dace.float64[6], x: dace.float64[6], y: dace.float64[6]):
    for i in range(0, 3):
        s1 = x[i] + 1.0
        s2 = y[i] + 1.0
        c[i] = s1 - s2
    for j in range(3, 6):
        s3 = y[j] + 1.0
        s4 = x[j] + 1.0
        c[j] = s3 - s4


@dace.program
def _different_reductions(c: dace.float64[6], x: dace.float64[6, 3]):
    for i in range(0, 3):
        c[i] = np.sum(x[i, :])
    for j in range(3, 6):
        c[j] = np.max(x[j, :])


@dace.program
def _iterators_read_after(a: dace.float64[6], x: dace.float64[6], o: dace.int64[2]):
    for i in range(0, 3):
        a[i] = x[i]
    for j in range(3, 6):
        a[j] = x[j]
    o[0] = i
    o[1] = j


@pytest.mark.parametrize("program", [_swapped_scratches, _different_reductions, _iterators_read_after])
def test_bodies_that_only_look_alike_are_not_fused(program):
    """Scratches wired differently, library nodes of different kind, and a copy of each iterator on a body edge."""
    sdfg = program.to_sdfg(simplify=True)
    assert FuseScopes(perform_map_fusion=False).apply_pass(sdfg, {}) is None


@dace.program
def _two_ranges_two_outputs(a: dace.float64[N], out: dace.float64[N]):
    first = np.zeros((N,), dtype=np.float64)
    second = np.zeros((N,), dtype=np.float64)
    for i in range(0, N // 2):
        first[i] = a[i] * 2.0
    for i in range(N // 2, N):
        second[i] = a[i] * 2.0
    out[:] = first - second


def test_scratch_of_a_nested_sdfg_is_judged_in_its_own_sdfg():
    """Two loops of a nested SDFG write two arrays read after them; the parent holds the same names in one state."""
    inner = _two_ranges_two_outputs.to_sdfg(simplify=True)
    sdfg = dace.SDFG("scratch_of_a_nested_sdfg")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("O", [N], dace.float64)
    state = sdfg.add_state()
    node = state.add_nested_sdfg(inner, {"a": None}, {"out": None}, symbol_mapping={"N": "N"})
    state.add_edge(state.add_access("A"), None, node, "a", dace.Memlet("A[0:N]"))
    state.add_edge(node, "out", state.add_access("O"), None, dace.Memlet("O[0:N]"))
    other = sdfg.add_state_after(state)
    for name in [name for name, desc in inner.arrays.items() if desc.transient]:
        sdfg.add_transient(name, [1], dace.float64)
        tasklet = other.add_tasklet("zero", {}, {"o"}, "o = 0.0")
        other.add_edge(tasklet, "o", other.add_access(name), None, dace.Memlet(f"{name}[0]"))
    sdfg.validate()

    assert FuseScopes(perform_map_fusion=False).apply_pass(sdfg, {}) is None
    a = np.random.default_rng(0).random(8)
    out = np.zeros(8)
    sdfg(A=a, O=out, N=8)
    assert np.allclose(out, np.concatenate([2.0 * a[:4], -2.0 * a[4:]]))


@dace.program
def damped_split_sum(x: dace.float64[N], out: dace.float64[1]):
    acc = 0.0
    for i in range(0, 1):
        acc = 0.5 * (acc + x[i])
    tail = 0.0
    for i in range(1, N):
        tail = 0.5 * (tail + x[i])
    out[0] = acc + tail


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_a_damped_accumulator_is_no_split_reduction():
    """``acc = 0.5 * (acc + x[i])`` is not ``acc + x[i]``: redirecting ``tail`` into ``acc`` changes the sum."""
    sdfg = _prep(damped_split_sum)
    assert FuseScopes(perform_map_fusion=False).apply_pass(sdfg, {}) is None
    x = np.random.default_rng(2).standard_normal(7)
    tail = 0.0
    for value in x[1:]:
        tail = 0.5 * (tail + value)
    out = np.zeros(1)
    sdfg(x=x.copy(), out=out, N=7)
    assert np.isclose(out[0], 0.5 * x[0] + tail)


if __name__ == "__main__":
    test_fuses_two_adjacent_reduction_loops()
    test_end_to_end_single_reduce_and_exact()
    test_different_accumulators_not_fused()
    test_non_adjacent_ranges_not_fused()
    test_view_and_plain_copy_edge_tie_does_not_raise_typeerror()
    test_bodies_differing_only_in_a_copy_memlets_destination_are_not_fused()
    test_fused_range_keeps_the_iterations_of_an_empty_side()
    test_bodies_that_only_look_alike_are_not_fused(_swapped_scratches)
    test_bodies_that_only_look_alike_are_not_fused(_different_reductions)
    test_bodies_that_only_look_alike_are_not_fused(_iterators_read_after)
    test_scratch_of_a_nested_sdfg_is_judged_in_its_own_sdfg()
    test_a_damped_accumulator_is_no_split_reduction()
