# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Closing the guard on a near-boundary index-set split (tsvc_2_5 ``ext_peel_multi_back``).

A back-conflict loop whose two tail iterations write conflicting elements is split at
``x = LEN_1D - 2`` (carving the last iterations into a disjoint-write remainder that maps).
:meth:`LoopPeelingPass._split_loop_at` regroups the loop's own iterations only while
``start <= x <= end``; the end side ``x <= end`` is ``LEN_1D - 2 <= LEN_1D - 1`` (trivially true),
and the start side ``start <= x`` is ``0 <= LEN_1D - 2``.

Symbol nonnegativity cannot decide ``LEN_1D - 2 >= 0``, and it is false for a short loop: at ``LEN_1D = 0`` a bare
``after`` segment would begin at ``i = -1`` and run an iteration the loop never had. So the ``after`` side is
clamped, ``i = max(x + 1, start)``: the split is total, needs no runtime guard, and the
guard the split exists for still folds, because ``LiftTrivialIf`` reads a range through the clamp. Historically this
was a runtime ``if (0 <= LEN_1D - 2) { map } else { sequential loop }``, later dropped by assuming a long loop.

The two guard-preserving companions (a free ``K`` split point, an out-of-range one) live in
``strengthen2_parallelization_prep_test.py``; this file pins the newly-CLOSED case.
"""

import numpy as np

import dace
from dace.sdfg import nodes as nd
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.parallelization_prep import LoopPeelingPass

LEN_1D = dace.symbol("LEN_1D", nonnegative=True)


@dace.program
def back_peel_multi(a: dace.float64[LEN_1D], b: dace.float64[LEN_1D]):
    for i in range(LEN_1D):
        a[i] = b[i] * 2.0
        if i == LEN_1D - 1:
            a[LEN_1D - 2] = a[LEN_1D - 2] + 1.0
        elif i == LEN_1D - 2:
            a[LEN_1D - 3] = a[LEN_1D - 3] + 1.0


def _reference(a, b, n):
    for i in range(n):
        a[i] = b[i] * 2.0
        if i == n - 1:
            a[n - 2] = a[n - 2] + 1.0
        elif i == n - 2:
            a[n - 3] = a[n - 3] + 1.0
    return a


def _loops(sdfg):
    return [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable]


def _guarded_fallback_loops(sdfg) -> int:
    """LoopRegions that are the sequential fallback of an ``if cond: map else: seq`` guard
    (a Map-less branch of a ConditionalBlock whose sibling holds a Map)."""
    n = 0
    for cfr in sdfg.all_control_flow_regions():
        if not isinstance(cfr, ConditionalBlock):
            continue
        has_map = [any(isinstance(x, nd.MapEntry) for x, _ in br.all_nodes_recursive()) for _, br in cfr.branches]
        if not any(has_map):
            continue
        for hm, (_, br) in zip(has_map, cfr.branches):
            if not hm:
                n += sum(1 for s in br.all_control_flow_regions(recursive=True) if isinstance(s, LoopRegion))
    return n


def test_the_near_end_split_clamps_its_unproven_side_and_emits_no_runtime_guard():
    """``0 <= LEN_1D - 2`` is unproven, not assumed: the search picks the clamped split, never the guarded one."""
    sdfg = back_peel_multi.to_sdfg(simplify=True)
    loops = _loops(sdfg)
    assert len(loops) == 1
    loop = loops[0]
    peel = LoopPeelingPass(peel_limit=4)
    found = peel._best_split_for(loop, sdfg)
    assert found is not None, "expected an index-set split point for the back-conflict loop"
    x, middle_singleton, guarded = found
    # An `i == end` / `i == end - 1` equality guard is one iteration wide, so this is the
    # carve-a-singleton family, not the two-way range-guard split (715dfeb83).
    assert middle_singleton is True, "back-conflict split must carve the single conflicting iteration"
    # The split point is the second-to-last iteration: x == end - 1 (compared against the loop's
    # own bound symbols so the assumption-tagged copies cancel).
    end = loop_analysis.get_loop_end(loop)
    assert dace.symbolic.simplify(x - (end - 1)) == 0, f"split point should be end - 1, got {x}"
    assert peel._split_sides_needing_clamp(loop, x) == frozenset({"after"})
    assert guarded is False, "the clamped segments must map as well as bare ones, so no guard is worth its fallback"


# Reproducer: Fix five canonicalization miscompiles and close guarded-parallel fallbacks (ce6403bce4)
def test_back_peel_split_drops_the_pinned_sequential_fallback():
    """After the split the loop is UNCONDITIONALLY parallelized: no guarded sequential fallback
    remains (g: 1 -> 0) and a Map is present."""
    sdfg = back_peel_multi.to_sdfg(simplify=True)
    assert len(_loops(sdfg)) == 1
    LoopPeelingPass(peel_limit=4).apply_pass(sdfg, {})
    sdfg.validate()
    assert _guarded_fallback_loops(sdfg) == 0, "the pinned sequential fallback must be dropped"
    # No pinned-sequential loop should survive (the split has no fallback branch at all).
    assert not any(r.pinned_by for r in _loops(sdfg))


# Reproducer: Fix five canonicalization miscompiles and close guarded-parallel fallbacks (ce6403bce4)
def test_back_peel_split_is_bit_exact_against_the_sequential_reference():
    """The unconditionally-split form reproduces the sequential result exactly."""
    sdfg = back_peel_multi.to_sdfg(simplify=True)
    LoopPeelingPass(peel_limit=4).apply_pass(sdfg, {})
    sdfg.validate()

    n = 128
    rng = np.random.default_rng(1234)
    a0 = rng.random(n)
    b = rng.random(n)
    ref = _reference(a0.copy(), b.copy(), n)

    got = a0.copy()
    sdfg.compile()(a=got, b=b.copy(), LEN_1D=n)
    assert np.array_equal(got, ref), "split form must match the sequential meaning bit-exactly"


if __name__ == "__main__":
    test_the_near_end_split_clamps_its_unproven_side_and_emits_no_runtime_guard()
    test_back_peel_split_drops_the_pinned_sequential_fallback()
    test_back_peel_split_is_bit_exact_against_the_sequential_reference()
    print("OK")
