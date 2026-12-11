# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Map fusion across guarded computations.

Branch-replicated fission produces several identical-condition guarded
maps. ``ConditionFusion`` merges the ConditionalBlocks but emits the full
cartesian product of branch combinations; ``LiftTrivialIf`` drops the
provably-unsatisfiable combinations (``c and not c``), after which the
co-located maps fuse. Each test pins the post-recipe map and conditional
counts and checks numerical equivalence (guard taken and not-taken)
against a deep-copied pre-pass run.
"""

import copy

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock
from dace.transformation.dataflow.map_fusion_horizontal import MapFusionHorizontal
from dace.transformation.dataflow.map_fusion_vertical import MapFusionVertical
from dace.transformation.interstate.condition_fusion import ConditionFusion
from dace.transformation.interstate.sdfg_nesting import InlineSDFG
from dace.transformation.interstate.state_fusion_with_happens_before import StateFusionExtended
from dace.transformation.passes.canonicalize.guards import NormalizeGuards
from dace.transformation.passes.pattern_matching import PatternMatchAndApplyRepeated

N = dace.symbol("N")
M = dace.symbol("M")


@dace.program
def two_guarded(a: dace.float64[N], A: dace.float64[N], B: dace.float64[N]):
    if M > 0:
        for i in dace.map[0:N]:
            A[i] = a[i] + 1.0
    if M > 0:
        for i in dace.map[0:N]:
            B[i] = a[i] * 2.0


@dace.program
def if_two_maps_inside(a: dace.float64[N], A: dace.float64[N], B: dace.float64[N]):
    if M > 0:
        for i in dace.map[0:N]:
            A[i] = a[i] + 1.0
        for i in dace.map[0:N]:
            B[i] = a[i] * 2.0


@dace.program
def two_guarded_diff(a: dace.float64[N], A: dace.float64[N], B: dace.float64[N]):
    if M > 0:
        for i in dace.map[0:N]:
            A[i] = a[i] + 1.0
    if M > 5:
        for i in dace.map[0:N]:
            B[i] = a[i] * 2.0


@dace.program
def three_guarded(a: dace.float64[N], A: dace.float64[N], B: dace.float64[N], C: dace.float64[N]):
    if M > 0:
        for i in dace.map[0:N]:
            A[i] = a[i] + 1.0
    if M > 0:
        for i in dace.map[0:N]:
            B[i] = a[i] * 2.0
    if M > 0:
        for i in dace.map[0:N]:
            C[i] = a[i] - 1.0


def _with_M(sdfg):
    """A condition-only symbol is not auto-registered in ``sdfg.symbols``
    (frontend quirk); add it so the SDFG is callable."""
    if "M" not in sdfg.symbols:
        sdfg.add_symbol("M", dace.int64)
    return sdfg


def _conds(sdfg):
    return [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, ConditionalBlock)]


def _maps(sdfg):
    return [n for st in sdfg.states() for n in st.nodes() if isinstance(n, nodes.MapEntry)]


def _nonelse_conditions(sdfg):
    return [cond.as_string for cb in _conds(sdfg) for cond, _ in cb.branches if cond is not None]


def _fuse_recipe(sdfg):
    """The fuse-stage recipe for guarded maps: merge guards, drop the
    cartesian product's unsatisfiable branches, structural-clean, fuse."""
    PatternMatchAndApplyRepeated([ConditionFusion()]).apply_pass(sdfg, {})
    NormalizeGuards().apply_pass(sdfg, {})
    PatternMatchAndApplyRepeated([StateFusionExtended()]).apply_pass(sdfg, {})
    PatternMatchAndApplyRepeated([InlineSDFG()]).apply_pass(sdfg, {})
    PatternMatchAndApplyRepeated([MapFusionVertical(), MapFusionHorizontal()]).apply_pass(sdfg, {})
    sdfg.validate()


def test_two_identical_guards_fuse_to_one_map():
    """`if c: A` ; `if c: B` (the branch-replicated-fission shape) recombine
    into one guard whose two maps fuse: 1 map, 1 conditional."""
    rng = np.random.default_rng(42)
    n = 16
    a = rng.random(n)
    base = _with_M(two_guarded.to_sdfg(simplify=True))
    assert len(_conds(base)) == 2 and len(_maps(base)) == 2

    for mval in (1, 0):
        ref_A, ref_B = np.full(n, 9.0), np.full(n, 9.0)
        copy.deepcopy(base)(a=a.copy(), A=ref_A, B=ref_B, N=n, M=mval)

        sdfg = _with_M(two_guarded.to_sdfg(simplify=True))
        _fuse_recipe(sdfg)
        assert len(_maps(sdfg)) == 1, f"maps not fused: {len(_maps(sdfg))}"
        assert len(_conds(sdfg)) == 1, f"guards not merged: {len(_conds(sdfg))}"
        # Identical guards must merge to the minimal predicate, not a
        # redundant ``(c) and (c)``.
        assert all("and" not in c for c in _nonelse_conditions(sdfg)), _nonelse_conditions(sdfg)

        out_A, out_B = np.full(n, 9.0), np.full(n, 9.0)
        sdfg(a=a.copy(), A=out_A, B=out_B, N=n, M=mval)
        assert np.allclose(out_A, ref_A) and np.allclose(out_B, ref_B), f"mismatch M={mval}"
        if mval > 0:
            assert np.allclose(out_A, a + 1.0) and np.allclose(out_B, a * 2.0)
        else:
            assert np.allclose(out_A, 9.0) and np.allclose(out_B, 9.0)


def test_two_maps_in_one_guard_fuse_to_one_map():
    """`if c: { A ; B }` -> the two guarded maps fuse: 1 map, 1 conditional."""
    rng = np.random.default_rng(42)
    n = 16
    a = rng.random(n)
    base = _with_M(if_two_maps_inside.to_sdfg(simplify=True))

    for mval in (1, 0):
        ref_A, ref_B = np.full(n, 9.0), np.full(n, 9.0)
        copy.deepcopy(base)(a=a.copy(), A=ref_A, B=ref_B, N=n, M=mval)

        sdfg = _with_M(if_two_maps_inside.to_sdfg(simplify=True))
        _fuse_recipe(sdfg)
        assert len(_maps(sdfg)) == 1 and len(_conds(sdfg)) == 1
        assert all("and" not in c for c in _nonelse_conditions(sdfg)), _nonelse_conditions(sdfg)

        out_A, out_B = np.full(n, 9.0), np.full(n, 9.0)
        sdfg(a=a.copy(), A=out_A, B=out_B, N=n, M=mval)
        assert np.allclose(out_A, ref_A) and np.allclose(out_B, ref_B), f"mismatch M={mval}"


def test_distinct_guards_merge_to_one_conditional_three_maps():
    """Distinct guards (`if c1: A` ; `if c2: B`) merge into one
    ConditionalBlock but the maps cannot share a guard: the feasible
    cartesian combinations leave 3 maps, 1 conditional. Value-preserving
    across all (c1, c2) truth combinations."""
    rng = np.random.default_rng(42)
    n = 16
    a = rng.random(n)
    base = _with_M(two_guarded_diff.to_sdfg(simplify=True))

    for mval in (6, 1, 0):  # (c1&c2), (c1&!c2), (!c1&!c2)
        ref_A, ref_B = np.full(n, 9.0), np.full(n, 9.0)
        copy.deepcopy(base)(a=a.copy(), A=ref_A, B=ref_B, N=n, M=mval)

        sdfg = _with_M(two_guarded_diff.to_sdfg(simplify=True))
        _fuse_recipe(sdfg)
        assert len(_conds(sdfg)) == 1, f"guards not merged: {len(_conds(sdfg))}"
        assert len(_maps(sdfg)) == 3, f"unexpected map count: {len(_maps(sdfg))}"

        out_A, out_B = np.full(n, 9.0), np.full(n, 9.0)
        sdfg(a=a.copy(), A=out_A, B=out_B, N=n, M=mval)
        assert np.allclose(out_A, ref_A) and np.allclose(out_B, ref_B), f"mismatch M={mval}"
        assert np.allclose(out_A, a + 1.0 if mval > 0 else 9.0)
        assert np.allclose(out_B, a * 2.0 if mval > 5 else 9.0)


def test_three_identical_guards_fuse_to_one_map():
    """Three `if c: <map>` blocks collapse to 1 map, 1 conditional with a
    minimal predicate; value-preserving for c taken and not-taken."""
    rng = np.random.default_rng(42)
    n = 16
    a = rng.random(n)
    base = _with_M(three_guarded.to_sdfg(simplify=True))

    for mval in (1, 0):
        ref_A, ref_B, ref_C = np.full(n, 9.0), np.full(n, 9.0), np.full(n, 9.0)
        copy.deepcopy(base)(a=a.copy(), A=ref_A, B=ref_B, C=ref_C, N=n, M=mval)

        sdfg = _with_M(three_guarded.to_sdfg(simplify=True))
        _fuse_recipe(sdfg)
        assert len(_maps(sdfg)) == 1, f"maps not fused: {len(_maps(sdfg))}"
        assert len(_conds(sdfg)) == 1, f"guards not merged: {len(_conds(sdfg))}"
        assert all("and" not in c for c in _nonelse_conditions(sdfg)), _nonelse_conditions(sdfg)

        out_A, out_B, out_C = np.full(n, 9.0), np.full(n, 9.0), np.full(n, 9.0)
        sdfg(a=a.copy(), A=out_A, B=out_B, C=out_C, N=n, M=mval)
        assert np.allclose(out_A, ref_A) and np.allclose(out_B, ref_B) and np.allclose(out_C, ref_C)
        if mval > 0:
            assert np.allclose(out_A, a + 1.0) and np.allclose(out_B, a * 2.0) and np.allclose(out_C, a - 1.0)
        else:
            assert np.allclose(out_A, 9.0) and np.allclose(out_B, 9.0) and np.allclose(out_C, 9.0)


def copy_out_marked_dynamic() -> dace.SDFG:
    """``tmp[i] = a[i] + 1`` then ``b[i] = tmp[i] * 2``, the first map copying out of an inner access node of ``tmp``
    through a memlet marked dynamic, as inlining a nest leaves it."""
    sdfg = dace.SDFG("copy_out_marked_dynamic")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_array("tmp", [N], dace.float64, transient=True)
    state = sdfg.add_state()
    a, tmp, b = state.add_read("a"), state.add_access("tmp"), state.add_write("b")
    entry, exit = state.add_map("produce", {"i": "0:N"})
    tasklet = state.add_tasklet("inc", {"x"}, {"y"}, "y = x + 1.0")
    inner = state.add_access("tmp")
    state.add_memlet_path(a, entry, tasklet, dst_conn="x", memlet=dace.Memlet("a[i]"))
    state.add_edge(tasklet, "y", inner, None, dace.Memlet("tmp[i]"))
    state.add_memlet_path(inner, exit, tmp, memlet=dace.Memlet("tmp[i] -> [i]", dynamic=True))
    state.add_mapped_tasklet(
        "consume",
        {"j": "0:N"},
        {"x": dace.Memlet("tmp[j]")},
        "y = x * 2.0",
        {"y": dace.Memlet("b[j]")},
        input_nodes={"tmp": tmp},
        output_nodes={"b": b},
        external_edges=True,
    )
    return sdfg


# Reproducer: warpx kept 312 per-particle intermediates, every copy-out an inlined nest left marked dynamic
def test_a_copy_out_of_an_unconditionally_written_node_fuses():
    sdfg = copy_out_marked_dynamic()
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(MapFusionVertical) == 1

    a = np.random.default_rng(3).random(20)
    b = np.zeros(20)
    sdfg(a=a, b=b, N=20)
    assert np.allclose(b, (a + 1.0) * 2.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
