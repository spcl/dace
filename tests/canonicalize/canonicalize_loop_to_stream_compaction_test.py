# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for :class:`~dace.transformation.passes.canonicalize.idiom_recognition.lift_scans.LiftScans`.

Covers the TSVC conditional-append kernels ``s341`` / ``s342`` / ``s343``, two synthetic
compactions (cursor bumped AFTER the writes, and a stride-2 cursor), the whole-nest claim
(``s343``'s cursor is carried across both levels, so the phases leave the sequential outer
loop) and its refusal on a triangular nest, the numerical contract against an executable
numpy oracle -- including the live-out cursor value and the zero-trip loop -- and one test
per refusal in the pass's contract.

The pass runs inside the canonicalize pipeline's ``loop_to_x`` stage, so every test drives the
full pipeline: a refusal that only holds when the pass is run in isolation is not a refusal.
"""

import copy

import numpy as np
import pytest

import dace
from dace import PremiseKind as P
from dace import subsets, symbolic
from dace.properties import CodeBlock
from dace.sdfg import nodes as nd
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.analysis import scopes
from dace.transformation.passes.canonicalize.idiom_recognition.lift_scans import (
    IDX_PREFIX,
    INCREMENT_PREFIX,
    MASK_PREFIX,
    TOTAL_PREFIX,
    LiftScans,
    NestLevel,
)
from dace.transformation.passes.canonicalize.idiom_recognition.recognize import IdiomRecognition
from dace.transformation.passes.canonicalize.pipeline import build_stages, canonicalize
from dace.transformation.passes.cpu_specialization.pipeline import cpu_specialize
from tests.sdfg.cfg_list_in_place_test import assert_tree_consistent


def assert_cfg_list_matches_reset(sdfg: dace.SDFG) -> None:
    """The kept CFG list and ids equal a fresh copy's after ``reset_cfg_list``, and every parent pointer holds."""
    fresh = copy.deepcopy(sdfg)
    fresh.reset_cfg_list()
    kept = [(type(r).__name__, r.label, r.cfg_id) for r in sdfg.cfg_list]
    assert kept == [(type(r).__name__, r.label, r.cfg_id) for r in fresh.cfg_list]
    assert_tree_consistent(sdfg)


N = dace.symbol("N", dtype=dace.int64)
M = dace.symbol("M", dtype=dace.int64)


def lifted(sdfg: dace.SDFG) -> bool:
    """True iff the compaction lift fired -- it is the only source of these transients. The rank is the one that
    survives CPU specialization when FuseScanChains folds the mask map into the scan."""
    return any(name.startswith((MASK_PREFIX, IDX_PREFIX)) for name in sdfg.arrays)


def num_maps(sdfg: dace.SDFG) -> int:
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nd.MapEntry))


def num_loops(sdfg: dace.SDFG) -> int:
    return sum(1 for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable)


def omp_parallel_for(sdfg: dace.SDFG) -> int:
    return sum(part.clean_code.count("#pragma omp parallel for") for part in sdfg.generate_code())


def omp_parallel_regions(sdfg: dace.SDFG) -> int:
    return sum(part.clean_code.count("#pragma omp parallel") for part in sdfg.generate_code())


def nest_claimed(sdfg: dace.SDFG, levels: int) -> bool:
    """True iff ``mask`` carries one dimension per outer level of the nest and no phase re-enters under a loop --
    the whole-nest claim; the innermost level is walked in order per outer iteration."""
    dims = max(1, levels - 1)
    shaped = any(len(sdfg.arrays[name].shape) == dims for name in sdfg.arrays if name.startswith(MASK_PREFIX))
    return shaped and not phases_under_a_loop(sdfg)


def phases_under_a_loop(sdfg: dace.SDFG) -> bool:
    """True if a loop re-enters a phase -- one fork/join pair per phase per outer iteration."""
    buffers = [name for name in sdfg.arrays if name.startswith((MASK_PREFIX, IDX_PREFIX))]
    for state in sdfg.states():
        if not any(node.data in buffers for node in state.data_nodes()):
            continue
        region = state.parent_graph
        while region is not None and region is not sdfg:
            if isinstance(region, LoopRegion) and region.loop_variable:
                return True
            region = region.parent_graph
    return False


def build(program) -> dace.SDFG:
    """Canonicalize, then specialize for the CPU -- the assertions below read emitted schedules.

    The two are separate stages: ``canonicalize`` takes parallel wherever the choice is open and
    ``cpu_specialize`` is what gives parallelism back for a scope that cannot pay for a region. A
    test that counts ``#pragma omp parallel for`` is asking the second question, so it has to run
    the second stage.
    """
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    cpu_specialize(sdfg)
    sdfg.validate()
    return sdfg


# Executable numpy oracles -- the reference is the sequential loop itself.


def oracle_s341(a, b):
    j = -1
    for i in range(b.shape[0]):
        if b[i] > 0.0:
            j = j + 1
            a[j] = b[i]
    return j


def oracle_s342(a, b):
    j = -1
    for i in range(a.shape[0]):
        if a[i] > 0.0:
            j = j + 1
            a[i] = b[j]
    return j


def oracle_s343(aa, bb, flat):
    k = -1
    for i in range(aa.shape[0]):
        for j in range(aa.shape[0]):
            if bb[j, i] > 0.0:
                k = k + 1
                flat[k] = aa[j, i]
    return k


# Positive: the lift fires, parallelizes, and preserves values.


@dace.program
def s341_kernel(a: dace.float64[N], b: dace.float64[N], jout: dace.int64[1]):
    j = -1
    for i in range(N):
        if b[i] > 0.0:
            j = j + 1
            a[j] = b[i]
    jout[0] = j


@dace.program
def s342_kernel(a: dace.float64[N], b: dace.float64[N]):
    j = -1
    for i in range(N):
        if a[i] > 0.0:
            j = j + 1
            a[i] = b[j]


@dace.program
def s343_kernel(aa: dace.float64[M, M], bb: dace.float64[M, M], flat: dace.float64[M * M]):
    k = -1
    for i in range(M):
        for j in range(M):
            if bb[j, i] > 0.0:
                k = k + 1
                flat[k] = aa[j, i]


def up_to_stream_compaction(program) -> dace.SDFG:
    """``program`` through the canonicalize recipe, stopped just before the compaction recognizer."""
    sdfg = program.to_sdfg(simplify=True)
    # The recognizers run inside IdiomRecognition: expand it so the walk stops at its LiftScans itself. The
    # ingest-stage LiftScans is skipped (not applied): the direct apply below must see the recognizer-stage graph,
    # and the counter driver it would run there refuses these nests without mutating them.
    for label, unit in build_stages():
        for member in unit.units if isinstance(unit, IdiomRecognition) else [unit]:
            if isinstance(member, LiftScans):
                if isinstance(unit, IdiomRecognition):
                    return sdfg
                continue
            member.apply_pass(sdfg, {})
    return sdfg


def test_s341_lifts_and_parallelizes():
    """The textbook compaction: every loop becomes a Map, both phases emit an OMP parallel for."""
    sdfg = build(s341_kernel)
    assert lifted(sdfg)
    assert any(name.startswith(TOTAL_PREFIX) for name in sdfg.arrays)  # live-out published from a Reduce
    assert num_loops(sdfg) == 0
    assert num_maps(sdfg) >= 2  # phase 1 (mask) and phase 3 (scatter)
    assert omp_parallel_for(sdfg) >= 2


def test_s341_numerics_and_live_out():
    sdfg = build(s341_kernel)
    rng = np.random.default_rng(1341)
    for n in (1, 2, 31, 255):
        b = rng.standard_normal(n)
        want = np.zeros(n)
        want_j = oracle_s341(want, b)
        got = np.zeros(n)
        got_j = np.zeros(1, dtype=np.int64)
        sdfg(a=got, b=b.copy(), jout=got_j, N=n)
        assert np.array_equal(got, want)
        assert int(got_j[0]) == want_j


def test_s341_zero_trip_leaves_cursor_untouched():
    """``total`` comes from a Reduce over an empty range, so a zero-trip loop publishes ``c_in``."""
    sdfg = build(s341_kernel)
    got = np.zeros(1)
    got_j = np.zeros(1, dtype=np.int64)
    sdfg(a=got, b=np.zeros(0), jout=got_j, N=0)
    assert int(got_j[0]) == -1


def test_s342_cursor_on_the_read_side():
    """``a[i] = b[j]`` -- the cursor indexes the SOURCE; the guard read of ``a`` is hoisted safely."""
    sdfg = build(s342_kernel)
    assert lifted(sdfg)
    assert num_loops(sdfg) == 0
    # No live-out cursor leaves the mask one reader: FuseScanChains runs phase 1 inside the parallel scan region
    assert omp_parallel_regions(sdfg) >= 2

    rng = np.random.default_rng(1342)
    for n in (1, 17, 128):
        a = rng.standard_normal(n)
        b = rng.standard_normal(n)
        want = a.copy()
        oracle_s342(want, b)
        got = a.copy()
        sdfg(a=got, b=b.copy(), N=n)
        assert np.array_equal(got, want)


def test_s343_lifts_the_whole_nest():
    """The cursor is carried across BOTH levels, so the nest is claimed whole.

    ``mask`` / ``rank`` carry one dimension per outer level and nothing re-enters a phase, so the
    kernel costs three passes instead of three per outer iteration -- and the extents stay
    SYMBOLIC, which the per-level shape is what buys: a linearized ``mask[M*i + j]`` would
    leave ``LoopToMap`` unable to prove ``|M| >= 1`` and refuse both the probe and phase 1.
    The innermost level is walked in order per outer iteration, so no buffer spans the whole nest.
    """
    sdfg = build(s343_kernel)
    assert lifted(sdfg)
    assert nest_claimed(sdfg, 2)
    assert not phases_under_a_loop(sdfg)
    assert num_loops(sdfg) == 0  # no sequential residue: both phases are Maps
    assert num_maps(sdfg) >= 2
    assert omp_parallel_for(sdfg) >= 2

    rng = np.random.default_rng(1343)
    for m in (1, 5, 24):
        aa = rng.standard_normal((m, m))
        bb = rng.standard_normal((m, m))
        want = np.zeros(m * m)
        oracle_s343(aa, bb, want)
        got = np.zeros(m * m)
        sdfg(aa=aa.copy(), bb=bb.copy(), flat=got, M=m)
        assert np.array_equal(got, want)


MM = 24


@dace.program
def s343_static_kernel(
    aa: dace.float64[MM, MM], bb: dace.float64[MM, MM], flat: dace.float64[MM * MM], kout: dace.int64[1]
):
    k = -1
    for i in range(MM):
        for j in range(MM):
            if bb[j, i] > 0.0:
                k = k + 1
                flat[k] = aa[j, i]
    kout[0] = k


def test_s343_static_extents_lift_the_whole_nest():
    """Literal extents take the same whole-nest path, and publish the live-out cursor from it.

    ``total`` is a ``Reduce`` over the shaped mask, so the cursor the nest leaves behind counts
    every taken iteration of BOTH levels.

    A literal extent is also a size the CPU specialization reads: both phases map over the 24-iteration outer level
    (the innermost level runs in order inside each), below small, so neither keeps a parallel region.
    """
    sdfg = build(s343_static_kernel)
    assert lifted(sdfg)
    assert nest_claimed(sdfg, 2)
    assert not phases_under_a_loop(sdfg)
    assert num_maps(sdfg) >= 2
    assert omp_parallel_for(build(s343_static_kernel)) == 0

    rng = np.random.default_rng(3431)
    for scale in (1.0, -1.0, 0.25):
        aa = rng.standard_normal((MM, MM))
        bb = rng.standard_normal((MM, MM)) * scale
        want = np.zeros(MM * MM)
        want_k = oracle_s343(aa, bb, want)
        got = np.zeros(MM * MM)
        got_k = np.zeros(1, dtype=np.int64)
        sdfg(aa=aa.copy(), bb=bb.copy(), flat=got, kout=got_k)
        assert np.array_equal(got, want)
        assert int(got_k[0]) == want_k


def rank_dtypes(sdfg: dace.SDFG) -> set:
    return {desc.dtype for name, desc in sdfg.arrays.items() if name.startswith(IDX_PREFIX)}


def width_tests(sdfg: dace.SDFG) -> int:
    return sum(1 for node, unused in sdfg.all_nodes_recursive() if node.label.endswith("_count_width"))


def test_rank_is_int32_when_the_nest_provably_fits_it():
    """24x24 iterations cannot reach 2^31: one nest, whose scan writes and scatter reads a 32-bit rank."""
    sdfg = build(s343_static_kernel)
    assert rank_dtypes(sdfg) == {dace.int32} and width_tests(sdfg) == 0
    rng = np.random.default_rng(343)
    aa, bb = rng.standard_normal((MM, MM)), rng.standard_normal((MM, MM))
    want = np.zeros(MM * MM)
    want_k = oracle_s343(aa, bb, want)
    got, got_k = np.zeros(MM * MM), np.zeros(1, dtype=np.int64)
    sdfg(aa=aa.copy(), bb=bb.copy(), flat=got, kout=got_k)
    assert np.array_equal(got, want) and int(got_k[0]) == want_k


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_rank_is_int64_in_one_nest_when_the_extent_is_symbolic():
    """``N`` may be anything: no proof bounds it, so one nest takes a 64-bit rank, and no runtime test clones it."""
    sdfg = build(s341_kernel)
    assert rank_dtypes(sdfg) == {dace.int64} and width_tests(sdfg) == 0
    b = np.random.default_rng(341).standard_normal(77)
    want = np.zeros(77)
    want_j = oracle_s341(want, b)
    got, got_j = np.zeros(77), np.zeros(1, dtype=np.int64)
    sdfg(a=got, b=b.copy(), jout=got_j, N=77)
    assert np.array_equal(got, want) and int(got_j[0]) == want_j


@dace.program
def guard_on_two_fields(pairs: dace.int64[N, 2], out: dace.int64[N], cnt: dace.int64[1]):
    n = 0
    for i in range(N):
        lo = pairs[i, 0]
        hi = pairs[i, 1]
        if lo < hi:
            out[n] = i
            n = n + 1
    cnt[0] = n


def test_guard_reading_two_elements_of_an_array_the_body_never_writes():
    """Both guard reads hoist into phase 1: nothing in the body writes ``pairs``, at either element."""
    sdfg = build(guard_on_two_fields)
    assert lifted(sdfg)
    pairs = np.random.default_rng(2).integers(0, 9, (40, 2))
    out, cnt = np.zeros(40, np.int64), np.zeros(1, np.int64)
    sdfg(pairs=pairs, out=out, cnt=cnt, N=40)
    want = np.flatnonzero(pairs[:, 0] < pairs[:, 1])
    assert int(cnt[0]) == len(want) and out[: len(want)].tolist() == want.tolist()


@dace.program
def triangular_nest(bb: dace.float64[MM, MM], flat: dace.float64[MM * MM], kout: dace.int64[1]):
    k = -1
    for i in range(MM):
        for j in range(i + 1):
            if bb[j, i] > 0.0:
                k = k + 1
                flat[k] = bb[j, i]
    kout[0] = k


def oracle_triangular(bb, flat):
    k = -1
    for i in range(bb.shape[0]):
        for j in range(i + 1):
            if bb[j, i] > 0.0:
                k = k + 1
                flat[k] = bb[j, i]
    return k


def test_triangular_nest_is_not_claimed_whole():
    """A level whose extent moves with an outer iterator cannot be a ``mask`` dimension."""
    sdfg = build(triangular_nest)
    assert not nest_claimed(sdfg, 2)

    rng = np.random.default_rng(3432)
    bb = rng.standard_normal((MM, MM))
    want = np.zeros(MM * MM)
    want_k = oracle_triangular(bb, want)
    got = np.zeros(MM * MM)
    got_k = np.zeros(1, dtype=np.int64)
    sdfg(bb=bb.copy(), flat=got, kout=got_k)
    assert np.array_equal(got, want)
    assert int(got_k[0]) == want_k


@dace.program
def bump_after_writes(b: dace.float64[N], c: dace.float64[N], out: dace.float64[N]):
    cnt = 0
    for i in range(N):
        if b[i] > c[i]:
            out[cnt] = b[i] * 2.0 + c[i]
            cnt = cnt + 1


def test_bump_after_writes():
    """Rebinding the cursor at guard entry keeps the body verbatim, so bump position is irrelevant."""
    sdfg = build(bump_after_writes)
    assert lifted(sdfg)
    assert num_loops(sdfg) == 0

    rng = np.random.default_rng(7)
    n = 200
    b = rng.standard_normal(n)
    c = rng.standard_normal(n)
    want = np.zeros(n)
    cnt = 0
    for i in range(n):
        if b[i] > c[i]:
            want[cnt] = b[i] * 2.0 + c[i]
            cnt = cnt + 1
    got = np.zeros(n)
    sdfg(b=b.copy(), c=c.copy(), out=got, N=n)
    assert np.array_equal(got, want)


@dace.program
def stride_two_cursor(b: dace.float64[N], out: dace.float64[2 * N]):
    cnt = 0
    for i in range(N):
        if b[i] > 0.0:
            out[cnt] = b[i]
            out[cnt + 1] = -b[i]
            cnt = cnt + 2


def test_loop_invariant_step_of_two():
    """``cnt += 2`` is still a closed form ``c_in + 2 * rank[i]``; only a VARYING step breaks it."""
    sdfg = build(stride_two_cursor)
    assert lifted(sdfg)
    assert num_loops(sdfg) == 0

    rng = np.random.default_rng(9)
    n = 128
    b = rng.standard_normal(n)
    want = np.zeros(2 * n)
    cnt = 0
    for i in range(n):
        if b[i] > 0.0:
            want[cnt] = b[i]
            want[cnt + 1] = -b[i]
            cnt = cnt + 2
    got = np.zeros(2 * n)
    sdfg(b=b.copy(), out=got, N=n)
    assert np.array_equal(got, want)


FLAG = dace.symbol("FLAG", dtype=dace.int64)


@dace.program
def guard_without_preamble(a: dace.float64[N], b: dace.float64[N]):
    j = -1
    for i in range(N):
        if FLAG > 0:
            j = j + 1
            a[j] = b[i]


def test_guard_as_body_start_block():
    """A symbol-only guard leaves no preamble state, so there is no in-edge to rebind the cursor on.

    The rewrite has to add one. Without it the phase-3 copy keeps the carried cursor, ``LoopToMap``
    refuses it, and the scatter stays a sequential loop -- correct, but the lift bought nothing.
    """
    sdfg = up_to_stream_compaction(guard_without_preamble)
    loop = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable][0]
    assert isinstance(loop.start_block, dace.sdfg.state.ConditionalBlock)  # no preamble to bind on

    assert LiftScans().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert_cfg_list_matches_reset(sdfg)
    assert num_loops(sdfg) == 0
    assert num_maps(sdfg) >= 2

    rng = np.random.default_rng(4242)
    n = 40
    b = rng.standard_normal(n)
    for flag in (1, 0):
        want = np.zeros(n)
        j = -1
        for i in range(n):
            if flag > 0:
                j = j + 1
                want[j] = b[i]
        got = np.zeros(n)
        sdfg(a=got, b=b.copy(), N=n, FLAG=flag)
        assert np.array_equal(got, want)


@pytest.mark.parametrize("pattern", ["all-taken", "none-taken", "alternating"])
def test_degenerate_masks(pattern):
    """An all-true, all-false or alternating guard must still match the sequential loop exactly."""
    sdfg = build(s341_kernel)
    n = 64
    b = {"all-taken": np.ones(n), "none-taken": -np.ones(n), "alternating": np.array([1.0, -1.0] * (n // 2))}[pattern]
    want = np.zeros(n)
    want_j = oracle_s341(want, b)
    got = np.zeros(n)
    got_j = np.zeros(1, dtype=np.int64)
    sdfg(a=got, b=b.copy(), jout=got_j, N=n)
    assert np.array_equal(got, want)
    assert int(got_j[0]) == want_j


# Refusals -- firing on any of these is a silent miscompile.


@dace.program
def bump_outside_guard(a: dace.float64[N], b: dace.float64[N]):
    j = -1
    for i in range(N):
        j = j + 1
        if b[i] > 0.0:
            a[j] = b[i]


def test_refuse_bump_outside_guard():
    """An unconditional bump advances on non-taken iterations, so ``rank`` is not the cursor."""
    assert not lifted(build(bump_outside_guard))


@dace.program
def data_dependent_step(a: dace.float64[N], b: dace.float64[N], c: dace.int64[N]):
    j = -1
    for i in range(N):
        if b[i] > 0.0:
            j = j + c[i]
            a[j] = b[i]


def test_refuse_data_dependent_step():
    """``c_in + K * rank[i]`` needs a loop-invariant ``K``; a per-iteration step is not a scan."""
    assert not lifted(build(data_dependent_step))


@dace.program
def cond_uses_cursor(a: dace.float64[N], b: dace.float64[N]):
    j = -1
    for i in range(N):
        if b[i] > 0.0 and j < 10:
            j = j + 1
            a[j] = b[i]


def test_refuse_cond_depends_on_cursor():
    """Phase 1 computes the mask before any cursor exists; a cursor-dependent guard is unavailable."""
    assert not lifted(build(cond_uses_cursor))


@dace.program
def inplace_compaction(Z: dace.float64[N], I: dace.int64[N]):
    c = 0
    for i in range(N):
        if I[i] > 0:
            Z[c] = Z[i]
            c = c + 1


def test_refuse_in_place_compaction():
    """The npbench ``mandelbrot2`` shape: the target is also the source, so the scatter would race it.

    Sequentially ``c <= i`` makes the overwrite safe; in parallel the iteration writing ``Z[4]``
    runs concurrently with the one reading ``Z[4]``.
    """
    assert not lifted(build(inplace_compaction))


@dace.program
def inplace_via_symbol(Z: dace.float64[N], I: dace.int64[N]):
    c = 0
    for i in range(N):
        if I[i] > 0:
            t = Z[i] * 1.0
            Z[c] = t
            c = c + 1


def test_refuse_in_place_compaction_through_a_scalar():
    """Same alias, routed through a temporary -- the read must be found wherever it is expressed."""
    assert not lifted(build(inplace_via_symbol))


@dace.program
def inplace_via_noop_cast(Z: dace.float64[N], I: dace.int64[N]):
    c = 0
    for i in range(N):
        if I[i] > 0:
            t = dace.float64(Z[i])
            Z[c] = t
            c = c + 1


# Reproducer: LiftScans's in-place alias check reads a copy between two access nodes on bot... (53601cf943)
def test_refuse_in_place_compaction_through_an_array_to_array_copy():
    """The no-op cast leaves ``Z[i] -> Z[c]``, one copy edge whose memlet names only the read side."""
    assert not lifted(build(inplace_via_noop_cast))


@dace.program
def two_cursors(a: dace.float64[N], b: dace.float64[N], d: dace.float64[N], e: dace.float64[N]):
    j = -1
    k = -1
    for i in range(N):
        if b[i] > 0.0:
            j = j + 1
            a[j] = b[i]
        if e[i] > 0.0:
            k = k + 1
            d[k] = e[i]


def test_refuse_multiple_cursors():
    """One mask counts one guard; two appends in one loop need two ranks."""
    sdfg = two_cursors.to_sdfg(simplify=True)
    (loop,) = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable]
    assert LiftScans().match_loop(loop, sdfg) is None


def test_two_cursors_fission_into_two_compactions():
    """Loop fission gives each append its own loop, and each lifts with its own rank."""
    sdfg = build(two_cursors)
    assert num_loops(sdfg) == 0
    assert sum(1 for name in sdfg.arrays if name.startswith((MASK_PREFIX, IDX_PREFIX))) >= 2
    rng = np.random.default_rng(631)
    for n in (1, 17, 128):
        b, e = rng.standard_normal(n), rng.standard_normal(n)
        want_a, want_d = np.zeros(n), np.zeros(n)
        oracle_s341(want_a, b)
        oracle_s341(want_d, e)
        got_a, got_d = np.zeros(n), np.zeros(n)
        sdfg(a=got_a, b=b.copy(), d=got_d, e=e.copy(), N=n)
        assert np.array_equal(got_a, want_a) and np.array_equal(got_d, want_d)


@dace.program
def cond_reads_target(a: dace.float64[N], b: dace.float64[N]):
    j = -1
    for i in range(N):
        if a[i] > 0.0:
            j = j + 1
            a[j] = b[i]


def test_refuse_cond_depends_on_earlier_writes_to_target():
    """The guard reads the array the append writes, so hoisting the guard reads changes them."""
    assert not lifted(build(cond_reads_target))


@dace.program
def guard_read_offset_write(a: dace.float64[N], b: dace.float64[N]):
    j = -1
    for i in range(N - 1):
        if a[i] > 0.0:
            j = j + 1
            a[i + 1] = b[j]


def test_refuse_guard_read_against_offset_body_write():
    """Guard reads ``a[i]``, body writes ``a[i+1]``: iteration i+1's guard sees iteration i's write."""
    assert not lifted(build(guard_read_offset_write))


@dace.program
def body_carried_dependence(a: dace.float64[N], b: dace.float64[N], d: dace.float64[N]):
    j = -1
    for i in range(1, N):
        if b[i] > 0.0:
            j = j + 1
            a[j] = d[i - 1]
            d[i] = b[i]


def test_refuse_body_carried_dependence():
    """A carry the cursor knows nothing about: delegated to ``LoopToMap`` on the affine-cursor model."""
    assert not lifted(build(body_carried_dependence))


@dace.program
def has_else_arm(a: dace.float64[N], b: dace.float64[N]):
    j = -1
    for i in range(N):
        if b[i] > 0.0:
            j = j + 1
            a[j] = b[i]
        else:
            a[0] = 0.0


def test_refuse_else_arm():
    """A two-armed guard appends on a path the single mask does not model."""
    assert not lifted(build(has_else_arm))


@dace.program
def guard_read_disjoint_write(a: dace.float64[N], b: dace.float64[N], X: dace.float64[2 * N]):
    j = -1
    for i in range(N):
        if X[i] > 0.0:
            j = j + 1
            a[j] = b[i]
            X[i + N] = 1.0


def test_refuse_guard_read_array_written_anywhere_by_the_body():
    """Deliberately conservative: the halves are disjoint, so the loop itself is parallelizable.

    The phase split is what this refuses. Phase 1 evaluates every guard before phase 3 runs any
    body write, and this pass licenses that only for a guard-read array the body touches at the
    identical injective point. A disjoint write happens to be harmless; proving that in general
    is a dependence test this pass does not do, so it refuses instead of guessing.
    """
    assert not lifted(build(guard_read_disjoint_write))


@dace.program
def continue_in_guard(a: dace.float64[N], b: dace.float64[N]):
    j = -1
    for i in range(N):
        if b[i] > 0.0:
            j = j + 1
            a[j] = b[i]
            continue


@dace.program
def filter_a_bumped_copy(x: dace.float64[N], out: dace.float64[N], count: dace.int64[1]):
    t = dace.define_local([N], dace.float64)
    for i in range(N):
        t[i] = x[i]
    c = 0
    for i in range(N):
        t[i] = t[i] + 1.0
        if t[i] > 5.0:
            out[c] = t[i]
            c += 1
    count[0] = c


# Reproducer (never remove): the mask phase and the scatter phase both ran the increment (review of LiftScans)
def test_refuse_a_preamble_that_updates_what_it_reads():
    sdfg = build(filter_a_bumped_copy)
    assert not lifted(sdfg)
    x = np.arange(10, dtype=np.float64)
    out, count = np.zeros(10), np.zeros(1, dtype=np.int64)
    sdfg(x=x, out=out, count=count, N=10)
    assert count[0] == 5
    np.testing.assert_array_equal(out[:5], np.arange(6, 11, dtype=np.float64))


def test_refuse_continue_in_guard():
    """Phase 1 re-executes the preamble and phase 3 the body; a control-flow escape breaks both."""
    assert not lifted(build(continue_in_guard))


@dace.program
def has_break(a: dace.float64[N], b: dace.float64[N]):
    j = -1
    for i in range(N):
        if b[i] > 0.0:
            j = j + 1
            a[j] = b[i]
        if b[i] > 100.0:
            break


def test_refuse_break():
    """Phase 1 runs the whole range; an early exit makes the mask cover iterations that never ran."""
    assert not lifted(build(has_break))


# Reproducer: counting the accesses required both sides of a copy, "TypeError" where its memlet names one
def test_a_copy_naming_one_side_only_does_not_stop_the_compaction():
    """``w -(v[0:4])-> v`` in the guarded body reads all of ``w``."""
    sdfg = s341_kernel.to_sdfg(simplify=True)
    sdfg.add_array("w", [4], dace.float64)
    sdfg.add_transient("v", [4], dace.float64)
    (guard,) = [b for b in sdfg.all_control_flow_blocks(recursive=True) if isinstance(b, ConditionalBlock)]
    state = next(b for b in guard.branches[0][1].all_control_flow_blocks() if isinstance(b, dace.SDFGState))
    state.add_edge(state.add_read("w"), None, state.add_write("v"), None, dace.Memlet("v[0:4]"))
    (loop,) = [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    cursor_written, cursor_read, plain_written, read = LiftScans().cursor_accesses(loop, "j", sdfg)
    assert read["w"] == 1 and plain_written["v"] == 1
    assert "w" not in cursor_read and "v" not in cursor_written


def test_refuse_non_unit_stride():
    """``rank`` is indexed by ``i - start`` in unit steps, so a strided loop mis-indexes the mask."""

    @dace.program
    def strided(a: dace.float64[N], b: dace.float64[N]):
        j = -1
        for i in range(0, N, 2):
            if b[i] > 0.0:
                j = j + 1
                a[j] = b[i]

    sdfg = strided.to_sdfg(simplify=True)
    loops = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable]
    assert loops
    assert LiftScans().loop_extent(loops[0]) == (None, None)
    # The extent helper declining is the mechanism; the refusal itself is the contract.
    assert not lifted(build(strided))


def test_refuse_side_effecting_body():
    """Phase 1 re-executes the preamble, so a side effect in the loop would run twice.

    ``LoopToMap`` cannot rule on this -- it judges whether the loop's iterations are independent,
    not whether the loop may be evaluated twice -- so the purity gate is the only check. Same
    SDFG, same pipeline prefix, ``side_effects`` the only difference.
    """
    clean = up_to_stream_compaction(bump_after_writes)
    assert LiftScans().apply_pass(clean, {}) == 1

    marked = up_to_stream_compaction(bump_after_writes)
    loop = [r for r in marked.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable][0]
    tasklets = [n for state in loop.states() for n in state.nodes() if isinstance(n, nd.Tasklet)]
    assert tasklets
    for tasklet in tasklets:
        tasklet.side_effects = True
    assert LiftScans().apply_pass(marked, {}) is None


def guarded_count() -> dace.SDFG:
    """``c = 0; for i: clip[i] = b[i] > 0.5; f = clip[i] != 0; if f: c = c + 1``, as the Fortran frontend writes ICON's
    ``clip_count``: the guard a symbol the edge into it assigns from data."""
    sdfg = dace.SDFG("guarded_count")
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_array("clip", [N], dace.int32, transient=True)
    sdfg.add_array("cout", [1], dace.int64)
    sdfg.add_symbol("c", dace.int64)
    sdfg.add_symbol("f", dace.bool)
    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion("count", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge(assignments={"c": "0"}))
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("test", {"x"}, {"y"}, "y = x > 0.5")
    body.add_edge(body.add_read("b"), None, tasklet, "x", dace.Memlet("b[i]"))
    body.add_edge(tasklet, "y", body.add_write("clip"), None, dace.Memlet("clip[i]"))
    guard = ConditionalBlock("guard")
    loop.add_node(guard)
    loop.add_edge(body, guard, dace.InterstateEdge(assignments={"f": "clip[i] != 0"}))
    taken = ControlFlowRegion("taken", sdfg=sdfg)
    first = taken.add_state("bump", is_start_block=True)
    taken.add_edge(first, taken.add_state("bumped"), dace.InterstateEdge(assignments={"c": "c + 1"}))
    guard.add_branch(CodeBlock("f"), taken)
    publish = sdfg.add_state("publish")
    sdfg.add_edge(loop, publish, dace.InterstateEdge())
    store = publish.add_tasklet("store", {}, {"y"}, "y = c")
    publish.add_edge(store, "y", publish.add_write("cout"), None, dace.Memlet("cout[0]"))
    sdfg.validate()
    return sdfg


# Reproducer: VT's clip_count became a mask, a scan and a Reduce library node no GPU kernel tiles
def test_refuse_a_count_the_cursor_indexes_nothing_with():
    """Nothing is appended: the count is a guarded sum, which the reduction lifts take without a mask."""
    sdfg = guarded_count()
    assert LiftScans().apply_pass(sdfg, {}) is None
    canonicalize(sdfg, validate=True)
    assert not lifted(sdfg)
    b, cout = np.random.default_rng(5).random(97), np.zeros(1, np.int64)
    sdfg(b=b, cout=cout, N=97)
    assert int(cout[0]) == int((b > 0.5).sum())


def test_refuse_pinned_sequential_loop():
    """A pin (``pinned_by``) is a directive from an earlier pass, not an obstacle to work around."""
    sdfg = s341_kernel.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert lifted(sdfg)

    pinned = s341_kernel.to_sdfg(simplify=True)
    for region in pinned.all_control_flow_regions():
        if isinstance(region, LoopRegion) and region.loop_variable:
            region.pinned_by = "a test pin"
    assert LiftScans().apply_pass(pinned, {}) is None


def test_pass_is_a_no_op_when_it_refuses():
    """A pass that does not apply must not mutate: refusal leaves the SDFG byte-identical."""
    sdfg = build(inplace_compaction)
    before = sdfg.to_json()
    assert LiftScans().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before


# Renaming an axis must not retype it.
#
# Each phase copy gets its own iterator so ``LoopToMap`` does not see a counter another block
# still names. That rename is a pure rename: the copy has the ORIGINAL loop's init, step and
# bounds, so it has the original's width, and the width has to be read rather than assumed --
# ``dtype`` is part of symbol identity on this branch, so one axis declared at two widths is two
# symbols across the three phases.
#
# The two cases differ, and that is the whole point. ``LoopRegion.new_symbols`` types the
# iterator as ``result_type_of`` over its init, step and end: a unit stride puts the integer
# literal 1 in that list, and an integer literal infers as int64 whatever the bounds are. A
# symbolic stride over int32 bounds infers int32. Only the first shape can reach this pass today
# -- ``loop_extent`` refuses any stride but 1 -- which is exactly why an assumed int64 looks
# right here and would still be an assumption.


def stride_loop_sdfg(stride: str) -> tuple[dace.SDFG, LoopRegion]:
    """A loop between two int32 bounds whose update step is ``stride``."""
    sdfg = dace.SDFG("stride_loop_stride_loop_sdfg")
    for name in ("M32", "N32", "S32"):
        sdfg.add_symbol(name, dace.int32)
    sdfg.add_array("A", (64,), dace.float64)
    loop = LoopRegion(
        "L", condition_expr="it <= N32", loop_var="it", initialize_expr="it = M32", update_expr=f"it = it + {stride}"
    )
    sdfg.add_node(loop)
    loop.add_state("body")
    return sdfg, loop


def iterator_width(sdfg: dace.SDFG, name: str) -> dace.typeclass:
    """The width of the iterator ``name``: the loop that binds it types it, no symbol table declares it."""
    loop = next(region for region in sdfg.all_control_flow_regions() if getattr(region, "loop_variable", None) == name)
    return loop.new_symbols(sdfg.symbols)[name]


def test_a_symbolic_stride_axis_is_renamed_at_its_own_32_bit_width():
    sdfg, loop = stride_loop_sdfg("S32")
    sut = LiftScans()

    dtype = sut.iterator_dtype(loop, sdfg, scopes.ScopedSymbolResolver())
    new_name = sut.rename_iterator(loop, sdfg, "probe")

    assert dtype == dace.int32
    assert iterator_width(sdfg, new_name) == dace.int32
    assert loop.loop_variable == new_name
    # The property an assumed width breaks: the renamed condition is read back by parsing its
    # text, and a symbol parsed from text carries the default width. Declared at any other width
    # the axis is two symbols of one name, and a difference over them does not cancel.
    parsed = next(
        sym for sym in symbolic.pystr_to_symbolic(loop.loop_condition.as_string).free_symbols if sym.name == new_name
    )
    assert symbolic.simplify(parsed - symbolic.symbol(new_name, iterator_width(sdfg, new_name))) == 0


def test_a_unit_stride_axis_is_renamed_at_the_width_of_its_bounds():
    """The only shape this pass can match: the literal 1 in the update adds no width to an axis between two int32
    bounds, so the phase copies are int32 by inference."""
    sdfg, loop = stride_loop_sdfg("1")
    sut = LiftScans()

    dtype = sut.iterator_dtype(loop, sdfg, scopes.ScopedSymbolResolver())
    new_name = sut.rename_iterator(loop, sdfg, "probe")

    assert dtype == dace.int32
    assert iterator_width(sdfg, new_name) == dace.int32


# ... and the width has to reach the SUBSET, not only the declaration.
#
# The renamed axis indexes ``mask`` and ``rank`` at one point per level. Formatting that point
# to text and letting ``Range`` re-parse it re-mints the axis at ``DEFAULT_SYMBOL_TYPE``, so the
# subset names a SECOND symbol of the same name at another width -- and no choice of declaration
# repairs that, only never spelling the component out. The declared width is what the two tests
# above pin; what these pin is that the subset carries the same symbol, which is observable as
# FOLDING: over a re-minted axis ``it - it`` does not cancel. Not every consumer splits -- ``subs``
# keyed on the declared symbol still hits the re-minted one, because ``_eval_subs`` matches on the
# NAME -- so the fold is the property to assert, and the width is the cause to assert beside it.


def probe_point_subset(stride: str) -> tuple[dace.SDFG, str, subsets.Range]:
    """Rename one unit-level axis and hand back the point subset the mask store would carry."""
    sdfg, loop = stride_loop_sdfg(stride)
    sut = LiftScans()
    start, trip = sut.loop_extent(loop)
    levels = (NestLevel(loop=loop, start=start, trip=trip, preamble=[], child=loop),)
    dtype = sut.iterator_dtype(loop, sdfg, scopes.ScopedSymbolResolver())
    new_name = sut.rename_iterator(loop, sdfg, "probe")
    return sdfg, new_name, sut.point_subset(sut.nest_index(levels, [loop], [dtype]))


def test_the_mask_point_subset_names_the_axis_at_its_declared_width():
    sdfg, new_name, subset = probe_point_subset("1")

    axis = subset.symbols[new_name]

    assert iterator_width(sdfg, new_name) == dace.int32
    assert axis == symbolic.symbol(new_name)


def test_a_difference_over_the_mask_point_subset_axis_cancels():
    """The property a re-minted axis breaks: two symbols of one name never cancel."""
    sdfg, new_name, subset = probe_point_subset("1")
    declared = symbolic.symbol(new_name, iterator_width(sdfg, new_name))

    residue = symbolic.simplify(subset.ranges[0][0] - (declared - symbolic.pystr_to_symbolic("M32")))

    assert residue == 0


N_MIX = dace.symbol("N_MIX", dtype=dace.int64)


@dace.program
def cursor_and_iterator_append(x: dace.float64[N_MIX], b: dace.float64[2 * N_MIX]):
    j = -1
    for i in range(N_MIX):
        if x[i] > 0.0:
            j = j + 1
            b[2 * j - i + N_MIX] = x[i]


def test_a_write_mixing_cursor_and_iterator_is_not_lifted():
    """``b[2*j - i]`` is injective under the probe's ``j = i`` model and repeats under the real cursor.

    With ``x = [1, -1, 2, 3, -1, 4]`` iterations 3 and 5 both write ``b[7]``, and the sequential loop
    keeps the later value."""
    sdfg = build(cursor_and_iterator_append)
    assert not lifted(sdfg)

    rng = np.random.default_rng(5)
    for n in (6, 64, 1024):
        x = rng.choice([-1.0, 1.0], n) * rng.random(n)
        if n == 6:
            x = np.array([1.0, -1.0, 2.0, 3.0, -1.0, 4.0])
        want = np.zeros(2 * n)
        j = -1
        for i in range(n):
            if x[i] > 0.0:
                j = j + 1
                want[2 * j - i + n] = x[i]
        got = np.zeros(2 * n)
        sdfg(x=x.copy(), b=got, N_MIX=n)
        assert np.array_equal(got, want)


def source_named_cursor_copy() -> dace.SDFG:
    """``cursor_and_iterator_append`` with the store a copy named after its source: ``x[i] -> b[2*j - i + N_MIX]``."""
    sdfg = dace.SDFG("source_named_cursor_copy")
    sdfg.add_symbol("N_MIX", dace.int64)
    sdfg.add_symbol("j", dace.int64)
    sdfg.add_symbol("t", dace.float64)
    sdfg.add_array("x", ["N_MIX"], dace.float64)
    sdfg.add_array("b", ["2 * N_MIX"], dace.float64)
    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion("append", "i < N_MIX", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge(assignments={"j": "-1"}))
    head = loop.add_state("head", is_start_block=True)
    guard = ConditionalBlock("guard")
    loop.add_node(guard)
    loop.add_edge(head, guard, dace.InterstateEdge(assignments={"t": "x[i]"}))
    arm = ControlFlowRegion("taken", sdfg=sdfg)
    guard.add_branch(CodeBlock("t > 0.0"), arm)
    bump = arm.add_state("bump", is_start_block=True)
    store = arm.add_state_after(bump, "store", assignments={"j": "j + 1"})
    copy_memlet = dace.Memlet(data="x", subset="i", other_subset="2 * j - i + N_MIX")
    store.add_nedge(store.add_read("x"), store.add_write("b"), copy_memlet)
    return sdfg


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_a_source_named_copy_mixing_cursor_and_iterator_is_not_lifted():
    """The cursor check read only memlets named after the written array, so this copy's ``b[2*j - i + N_MIX]``
    passed as a plain cursor write and the scatter raced on ``b[7]`` (iterations 3 and 5)."""
    sdfg = source_named_cursor_copy()
    assert LiftScans().apply_pass(sdfg, {}) is None
    x = np.array([1.0, -1.0, 2.0, 3.0, -1.0, 4.0])
    want = np.zeros(12)
    j = -1
    for i in range(6):
        if x[i] > 0.0:
            j = j + 1
            want[2 * j - i + 6] = x[i]
    got = np.zeros(12)
    sdfg(x=x.copy(), b=got, N_MIX=6)
    assert np.array_equal(got, want)


N_GUARD = dace.symbol("N_GUARD", dtype=dace.int64)


@dace.program
def nested_guard_append(a: dace.float64[N_GUARD], out: dace.int64[N_GUARD], cnt: dace.int64[1]):
    pos = 0
    for k in range(N_GUARD):
        if k != 3:
            if a[k] > 0.5:
                out[pos] = k
                pos = pos + 1
    cnt[0] = pos


# Reproducer: pytest tests/canonicalize/canonicalize_loop_to_stream_compaction_test.py::test_a_cursor_bump_under_a_nested_guard_lifts_with_both_guards_in_its_mask (conjunctive guard refused)
def test_a_cursor_bump_under_a_nested_guard_lifts_with_both_guards_in_its_mask():
    """amg_setup's strength graph bumped its cursor under a second ``if``: a mask holding the inner guard alone
    counted every off-diagonal entry and ``level_n`` came out wrong. Canonicalization joins the two guards into one,
    so the lift fires and its mask holds both."""
    sdfg = build(nested_guard_append)
    assert lifted(sdfg)

    rng = np.random.default_rng(3)
    for n in (1, 4, 16, 64):
        a = rng.random(n)
        want = np.zeros(n, dtype=np.int64)
        want_cnt = 0
        for k in range(n):
            if k != 3 and a[k] > 0.5:
                want[want_cnt] = k
                want_cnt += 1
        got = np.zeros(n, dtype=np.int64)
        got_cnt = np.zeros(1, dtype=np.int64)
        sdfg(a=a.copy(), out=got, cnt=got_cnt, N_GUARD=n)
        assert int(got_cnt[0]) == want_cnt
        assert np.array_equal(got[:want_cnt], want[:want_cnt])


@dace.program
def tail_guard_append(a: dace.float64[N_GUARD], out: dace.int64[N_GUARD + 1], cnt: dace.int64[1]):
    pos = 0
    for k in range(N_GUARD + 1):
        if k < N_GUARD:
            if a[k] > 0.5:
                out[pos] = k
                pos = pos + 1
    cnt[0] = pos


def test_an_inner_guard_load_the_outer_guard_keeps_in_bounds_is_not_hoisted():
    """``a[k]`` is out of bounds at ``k == N``: the load stays under ``k < N`` and the two guards stay nested."""
    sdfg = up_to_stream_compaction(tail_guard_append)
    assert any(
        isinstance(block, ConditionalBlock) and isinstance(block.parent_graph.parent_graph, ConditionalBlock)
        for block in sdfg.all_control_flow_blocks(recursive=True)
    )


N_ITER = dace.symbol("N_ITER", dtype=dace.int64)


@dace.program
def iterator_guard_append(a: dace.float64[N_ITER], out: dace.float64[N_ITER], cnt: dace.int64[1]):
    pos = 0
    for k in range(N_ITER):
        if k != 3:
            out[pos] = a[k]
            pos = pos + 1
    cnt[0] = pos


def test_a_guard_on_the_compacted_iterator_names_the_renamed_iterator_in_its_mask():
    """Each phase copy renames the iterator, so a mask built from the matched guard text read the original
    iterator, which no longer exists in the mask loop: the SDFG failed to build with a KeyError."""
    sdfg = build(iterator_guard_append)
    assert lifted(sdfg)

    rng = np.random.default_rng(4)
    for n in (1, 4, 16, 64):
        a = rng.random(n)
        want = np.delete(a, 3) if n > 3 else a
        got = np.zeros(n)
        got_cnt = np.zeros(1, dtype=np.int64)
        sdfg(a=a.copy(), out=got, cnt=got_cnt, N_ITER=n)
        assert int(got_cnt[0]) == want.size
        assert np.array_equal(got[: want.size], want)


# Reproducer: LiftScans: a range past its end does not size the mask negative (48a8da8cb6)
def test_a_range_past_its_end_compacts_nothing():
    """``range(LO, HI)`` with ``LO > HI``: the mask and rank arrays are not sized by the negative count."""
    LO, HI = dace.symbol("LO"), dace.symbol("HI")

    @dace.program
    def compact_window(a: dace.float64[8], out: dace.float64[8], cnt: dace.int64[1]):
        c = 0
        for i in range(LO, HI):
            if a[i] > 0.5:
                out[c] = a[i]
                c = c + 1
        cnt[0] = c

    sdfg = compact_window.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert not any(isinstance(r, LoopRegion) for r in sdfg.all_control_flow_regions(recursive=True))
    a = np.random.default_rng(2).random(8)
    out, cnt = np.zeros(8), np.full(1, -1, dtype=np.int64)
    sdfg(a=a, out=out, cnt=cnt, LO=5, HI=2)
    assert cnt[0] == 0 and np.array_equal(out, np.zeros(8))


M_ = dace.symbol("M_")
N_ = dace.symbol("N_")


@dace.program
def compact_per_row_bound(b: dace.float64[N_, M_], ns: dace.int64[N_], a: dace.float64[N_ * M_]):
    j = -1
    for i in range(N_):
        n = ns[i]
        for k in range(n):
            if b[i, k] > 0.5:
                j = j + 1
                a[j] = b[i, k]


def test_a_per_row_bound_is_no_rectangular_mask():
    sdfg = compact_per_row_bound.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=True)
    b = np.array([[0.9, 0.1, 0.8], [0.7, 0.9, 0.9]])
    ns = np.array([1, 3], dtype=np.int64)
    a = np.zeros(6)
    sdfg(b=b, ns=ns, a=a, N_=2, M_=3)
    assert a.tolist() == [0.9, 0.7, 0.9, 0.9, 0.0, 0.0]


# Side effects next to the append: a reduction, a scatter-add and a tail write are accepted when the
# probe proves their iterations independent; a write it cannot prove disjoint keeps the loop sequential.

NF = dace.symbol("NF", dtype=dace.int64)
NV = dace.symbol("NV", dtype=dace.int64)
NE = dace.symbol("NE", dtype=dace.int64)


def oracle_filter_side_effects(front, keep, base, hist, flag, out):
    """The worklist filter of nfa_frontier's step 1: append, count, scatter-add, and clear a flag."""
    n, total = 0, 0
    for k in range(front.shape[0]):
        s = front[k]
        if keep[s] != 0:
            out[base + n] = s
            n += 1
            hist[s] += 1
            total += 2
        flag[k] = 0
    return n, total


@dace.program
def filter_with_base(front: dace.int64[NF], keep: dace.int64[NV], out: dace.int64[NF + 4], cnt: dace.int64[1]):
    base = 4
    n = 0
    for k in range(NF):
        s = front[k]
        if keep[s] != 0:
            out[base + n] = s
            n = n + 1
    cnt[0] = n


def test_filter_into_an_offset_worklist():
    """``out[base + n]`` with a data-dependent guard ``keep[front[k]]``: the plain compaction, numerics against numpy."""
    sdfg = build(filter_with_base)
    assert lifted(sdfg)
    assert num_loops(sdfg) == 0

    rng = np.random.default_rng(11)
    for nf in (1, 7, 64):
        front = rng.integers(0, 16, nf)
        keep = rng.integers(0, 2, 16)
        want = np.zeros(nf + 4, dtype=np.int64)
        n = oracle_filter_side_effects(front, keep, 4, np.zeros(16, np.int64), np.zeros(nf, np.int64), want)[0]
        got, cnt = np.zeros(nf + 4, dtype=np.int64), np.zeros(1, dtype=np.int64)
        sdfg(front=front, keep=keep, out=got, cnt=cnt, NF=nf, NV=16)
        assert int(cnt[0]) == n
        assert np.array_equal(got, want)


@dace.program
def filter_with_reduction(front: dace.int64[NF], keep: dace.int64[NV], out: dace.int64[NF], tot: dace.int64[1]):
    n = 0
    for k in range(NF):
        s = front[k]
        if keep[s] != 0:
            out[n] = s
            n = n + 1
            with dace.tasklet:
                t >> tot(1, lambda a, b: a + b)[0]
                t = 2


def test_append_with_a_reduction_side_effect():
    """A WCR accumulation behind the guard runs only in the scatter phase, as a reduction of its map."""
    sdfg = build(filter_with_reduction)
    assert lifted(sdfg)
    assert num_loops(sdfg) == 0

    rng = np.random.default_rng(12)
    for nf in (1, 9, 100):
        front = rng.integers(0, 16, nf)
        keep = rng.integers(0, 2, 16)
        want = np.zeros(nf, dtype=np.int64)
        n, total = oracle_filter_side_effects(front, keep, 0, np.zeros(16, np.int64), np.zeros(nf, np.int64), want)
        got, tot = np.zeros(nf, dtype=np.int64), np.zeros(1, dtype=np.int64)
        sdfg(front=front, keep=keep, out=got, tot=tot, NF=nf, NV=16)
        assert int(tot[0]) == total
        assert np.array_equal(got[:n], want[:n])


@dace.program
def filter_with_scatter_add_and_tail(
    front: dace.int64[NF], keep: dace.int64[NV], out: dace.int64[NF], hist: dace.int64[NV], flag: dace.int64[NF]
):
    n = 0
    for k in range(NF):
        s = front[k]
        if keep[s] != 0:
            out[n] = s
            n = n + 1
            hist[s] += 1
        flag[k] = 0


def test_append_with_a_wcr_scatter_and_a_tail_write():
    """``hist[front[k]] += 1`` collides across iterations, as WCR it does not; ``flag[k] = 0`` after the guard is
    disjoint. The tail runs on every iteration, so only the scatter phase keeps it; the mask phase drops it with the
    guard."""
    sdfg = build(filter_with_scatter_add_and_tail)
    assert lifted(sdfg)
    assert num_loops(sdfg) == 0

    rng = np.random.default_rng(13)
    for nf in (1, 9, 100):
        front = rng.integers(0, 16, nf)  # repeated states: the scatter-add collides
        keep = rng.integers(0, 2, 16)
        want, want_hist, want_flag = np.zeros(nf, np.int64), np.full(16, 3, np.int64), np.zeros(nf, np.int64)
        n = oracle_filter_side_effects(front, keep, 0, want_hist, want_flag, want)[0]
        got, hist, flag = np.zeros(nf, np.int64), np.full(16, 3, np.int64), np.ones(nf, np.int64)
        sdfg(front=front, keep=keep, out=got, hist=hist, flag=flag, NF=nf, NV=16)
        assert np.array_equal(got[:n], want[:n])
        assert np.array_equal(hist, want_hist)
        assert np.array_equal(flag, want_flag)


@dace.program
def filter_clearing_through_the_state(
    front: dace.int64[NF], keep: dace.int64[NV], out: dace.int64[NF], enabled: dace.int64[NV]
):
    n = 0
    for k in range(NF):
        s = front[k]
        if keep[s] != 0:
            out[n] = s
            n = n + 1
        enabled[s] = 0


@dace.program(premises={"front": [P.INJECTIVE(low=0, high="NV - 1")]})
def filter_clearing_through_a_permutation(
    front: dace.int64[NF], keep: dace.int64[NV], out: dace.int64[NF], enabled: dace.int64[NV]
):
    n = 0
    for k in range(NF):
        s = front[k]
        if keep[s] != 0:
            out[n] = s
            n = n + 1
        enabled[s] = 0


def run_clearing(sdfg: dace.SDFG, front: np.ndarray) -> None:
    keep = np.arange(16) % 2
    want, want_enabled = np.zeros(front.size, np.int64), np.ones(16, np.int64)
    n = 0
    for s in front:
        if keep[s] != 0:
            want[n] = s
            n += 1
        want_enabled[s] = 0
    got, enabled = np.zeros(front.size, np.int64), np.ones(16, np.int64)
    sdfg(front=front, keep=keep, out=got, enabled=enabled, NF=front.size, NV=16)
    assert np.array_equal(got[:n], want[:n])
    assert np.array_equal(enabled, want_enabled)


def test_refuse_a_tail_write_through_an_unproven_index():
    """``enabled[front[k]] = 0``: two iterations may clear one element, and nothing says ``front`` is distinct.

    The step 1 shape of nfa_frontier without a fact on its worklist; the loop stays sequential and correct.
    """
    sdfg = build(filter_clearing_through_the_state)
    assert not lifted(sdfg)
    run_clearing(sdfg, np.array([3, 3, 5, 0, 5, 9], dtype=np.int64))


def test_a_tail_write_through_a_permutation_lifts():
    """The same loop with ``front`` declared a permutation: the probe proves the clears disjoint."""
    sdfg = build(filter_clearing_through_a_permutation)
    assert lifted(sdfg)
    run_clearing(sdfg, np.random.default_rng(14).permutation(16).astype(np.int64))


@dace.program
def filter_with_cursor_in_tail(b: dace.float64[N], out: dace.float64[N], last: dace.float64[N]):
    n = 0
    for i in range(N):
        if b[i] > 0.0:
            out[n] = b[i]
            n = n + 1
        last[i] = n


def test_refuse_cursor_read_in_the_tail():
    """On a non-taken iteration the rebound cursor names the next taken iteration's slot; a tail must not use it."""
    sdfg = build(filter_with_cursor_in_tail)
    assert not lifted(sdfg)
    b = np.random.default_rng(15).standard_normal(32)
    want_out, want_last, n = np.zeros(32), np.zeros(32), 0
    for i in range(32):
        if b[i] > 0.0:
            want_out[n] = b[i]
            n += 1
        want_last[i] = n
    out, last = np.zeros(32), np.zeros(32)
    sdfg(b=b, out=out, last=last, N=32)
    assert np.array_equal(out, want_out) and np.array_equal(last, want_last)


@dace.program(premises={"row_ptr": [P.NONDECREASING], "col_idx": [P.SEGMENT_INJECTIVE(segments="row_ptr")]})
def csr_children_append(
    rows: dace.int64[NF],
    row_ptr: dace.int64[NV + 1],
    col_idx: dace.int64[NE],
    keep: dace.int64[NV],
    out: dace.int64[N],
    cnt: dace.int64[1],
):
    n = 0
    for k in range(NF):
        r = rows[k]
        for e in range(row_ptr[r], row_ptr[r + 1]):
            child = col_idx[e]
            if keep[child] != 0:
                out[n] = child
                n = n + 1
    cnt[0] = n


def test_csr_children_append_scans_the_rows_and_compacts_each_row():
    """Step 2 of nfa_frontier without the dedup: the inner range moves with ``rows[k]``, so the nest has no
    rectangular mask. The counter scan takes the loop over ``k`` (each row's offset is the scan of its kept children),
    and each row, in the nested SDFG of that parallel loop, lifts to a compaction of its own."""
    sdfg = build(csr_children_append)
    names = [name for sd in sdfg.all_sdfgs_recursive() for name in sd.arrays]
    assert any(name.startswith(INCREMENT_PREFIX) for name in sdfg.arrays)
    assert any(name.startswith(MASK_PREFIX) for name in names)
    assert not nest_claimed(sdfg, 2)
    row_ptr = np.array([0, 2, 2, 5, 6], dtype=np.int64)
    col_idx = np.array([1, 3, 0, 2, 3, 1], dtype=np.int64)
    keep = np.array([1, 0, 1, 1], dtype=np.int64)
    rows = np.array([2, 0, 3, 1, 0], dtype=np.int64)
    want = [c for r in rows for c in col_idx[row_ptr[r] : row_ptr[r + 1]] if keep[c]]
    out, cnt = np.zeros(6 * 5, np.int64), np.zeros(1, np.int64)
    sdfg(rows=rows, row_ptr=row_ptr, col_idx=col_idx, keep=keep, out=out, cnt=cnt, NF=5, NV=4, NE=6, N=30)
    assert int(cnt[0]) == len(want)
    assert out[: len(want)].tolist() == want


@dace.program
def dedup_append(front: dace.int64[NF], enabled: dace.int64[NV], out: dace.int64[NF], cnt: dace.int64[1]):
    n = 0
    for k in range(NF):
        s = front[k]
        if enabled[s] == 0:
            enabled[s] = 1
            out[n] = s
            n = n + 1
    cnt[0] = n


def test_refuse_test_and_set_dedup_append():
    """``if enabled[s] == 0: enabled[s] = 1; append s``: the guard reads what an earlier iteration's body wrote
    whenever ``front`` repeats a state, so hoisting every guard ahead of every body would append duplicates."""
    sdfg = build(dedup_append)
    assert not lifted(sdfg)
    front = np.array([4, 1, 4, 7, 1, 1, 2], dtype=np.int64)
    enabled = np.zeros(8, np.int64)
    enabled[2] = 1
    out, cnt = np.zeros(7, np.int64), np.zeros(1, np.int64)
    sdfg(front=front, enabled=enabled, out=out, cnt=cnt, NF=7, NV=8)
    assert int(cnt[0]) == 3
    assert out[:3].tolist() == [4, 1, 7]
    assert enabled.tolist() == [0, 1, 1, 0, 1, 0, 0, 1]


def iteration_invariant_writes(sdfg: dace.SDFG) -> list[str]:
    """``map: container`` for each parallel map that writes a one-element transient declared outside it, without a
    WCR: every iteration writes the same element, so the threads race on it."""
    found = []
    for node, state in sdfg.all_nodes_recursive():
        if not isinstance(node, nd.MapEntry) or node.map.schedule != dace.ScheduleType.CPU_Multicore:
            continue
        params = set(node.map.params)
        for edge in state.out_edges(state.exit_node(node)):
            memlet = edge.data
            if memlet.is_empty() or memlet.wcr is not None:
                continue
            desc = state.sdfg.arrays[memlet.data]
            if desc.transient and desc.total_size == 1 and not params & {str(s) for s in memlet.subset.free_symbols}:
                found.append(f"{node.map.label}: {memlet.data}")
    return found


def test_the_scatter_phase_waives_only_the_compaction_target():
    """The scatter's disjointness proof covers the arrays written through the cursor. A value the body stages
    through scratch still meets the dependence test, so
    each iteration of the parallel scatter gets its own copy instead of all threads writing one shared element.
    Unsimplified, the frontend stages ``aa[j, i]`` through such a scalar."""
    sdfg = s343_kernel.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=True)
    cpu_specialize(sdfg)
    sdfg.validate()
    assert lifted(sdfg)
    assert omp_parallel_for(sdfg) >= 2
    assert iteration_invariant_writes(sdfg) == []
    rng = np.random.default_rng(343)
    for m in (1, 5, 24):
        aa = rng.standard_normal((m, m))
        bb = rng.standard_normal((m, m))
        want = np.zeros(m * m)
        oracle_s343(aa, bb, want)
        got = np.zeros(m * m)
        sdfg(aa=aa.copy(), bb=bb.copy(), flat=got, M=m)
        assert np.array_equal(got, want)


if __name__ == "__main__":
    test_s341_lifts_and_parallelizes()
    test_s341_numerics_and_live_out()
    test_s341_zero_trip_leaves_cursor_untouched()
    test_s342_cursor_on_the_read_side()
    test_s343_lifts_the_whole_nest()
    test_s343_static_extents_lift_the_whole_nest()
    test_rank_is_int32_when_the_nest_provably_fits_it()
    test_rank_is_int64_in_one_nest_when_the_extent_is_symbolic()
    test_guard_reading_two_elements_of_an_array_the_body_never_writes()
    test_triangular_nest_is_not_claimed_whole()
    test_bump_after_writes()
    test_loop_invariant_step_of_two()
    test_guard_as_body_start_block()
    for pattern in ("all-taken", "none-taken", "alternating"):
        test_degenerate_masks(pattern)
    test_refuse_bump_outside_guard()
    test_refuse_data_dependent_step()
    test_refuse_cond_depends_on_cursor()
    test_refuse_in_place_compaction()
    test_refuse_in_place_compaction_through_a_scalar()
    test_refuse_in_place_compaction_through_an_array_to_array_copy()
    test_refuse_multiple_cursors()
    test_two_cursors_fission_into_two_compactions()
    test_refuse_cond_depends_on_earlier_writes_to_target()
    test_refuse_guard_read_against_offset_body_write()
    test_refuse_body_carried_dependence()
    test_refuse_else_arm()
    test_refuse_guard_read_array_written_anywhere_by_the_body()
    test_refuse_a_preamble_that_updates_what_it_reads()
    test_refuse_continue_in_guard()
    test_refuse_break()
    test_a_copy_naming_one_side_only_does_not_stop_the_compaction()
    test_refuse_non_unit_stride()
    test_refuse_side_effecting_body()
    test_refuse_a_count_the_cursor_indexes_nothing_with()
    test_refuse_pinned_sequential_loop()
    test_pass_is_a_no_op_when_it_refuses()
    test_a_symbolic_stride_axis_is_renamed_at_its_own_32_bit_width()
    test_a_unit_stride_axis_is_renamed_at_the_width_of_its_bounds()
    test_the_mask_point_subset_names_the_axis_at_its_declared_width()
    test_a_difference_over_the_mask_point_subset_axis_cancels()
    test_a_write_mixing_cursor_and_iterator_is_not_lifted()
    test_a_source_named_copy_mixing_cursor_and_iterator_is_not_lifted()
    test_a_cursor_bump_under_a_nested_guard_lifts_with_both_guards_in_its_mask()
    test_a_guard_on_the_compacted_iterator_names_the_renamed_iterator_in_its_mask()
    test_a_range_past_its_end_compacts_nothing()
    test_a_per_row_bound_is_no_rectangular_mask()
    test_filter_into_an_offset_worklist()
    test_append_with_a_reduction_side_effect()
    test_append_with_a_wcr_scatter_and_a_tail_write()
    test_refuse_a_tail_write_through_an_unproven_index()
    test_a_tail_write_through_a_permutation_lifts()
    test_refuse_cursor_read_in_the_tail()
    test_csr_children_append_scans_the_rows_and_compacts_each_row()
    test_refuse_test_and_set_dedup_append()
    test_the_scatter_phase_waives_only_the_compaction_target()
