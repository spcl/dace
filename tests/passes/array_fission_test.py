# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``ArrayFission`` / ``PrivatizeScalarsAndArrays`` may only version an array it can PROVE is fully overwritten.

A transient array reused as a per-iteration scratch buffer is written before it is read on every
iteration, so its iterations share only its *name*. Giving each dominating write its own container
removes that false write-after-write, which is what otherwise makes the shared buffer look
loop-carried and blocks ``LoopToMap``. That is the scalar-privatization argument, and it transfers
to arrays only under one extra premise: the dominating write must be a must-def of the WHOLE array.

The write-shadow analysis decides shadowing by graph dominance alone and never inspects a subset.
For a scalar that is exact -- any write to a scalar writes all of it. For an array it is false: a
dominating write of ``tmp[0:M//2]`` does not shadow a read of ``tmp[M-1]``. Versioning on the back
of it would hand the new container an element the previous iteration wrote, which is a silent
miscompile with no structural symptom. ``ArrayWriteShadowScopes`` therefore reports only arrays for
which every write provably covers the full extent, and the pass refuses everything else.

The negative tests below matter as much as the positive one: both refusals are the difference
between a missed optimization and a wrong answer.
"""

import copy

import numpy as np
import pytest

import dace
from dace import data as dt
from dace.properties import CodeBlock
from dace.sdfg import nodes as nd
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.interstate import LoopToMap
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes import ArrayFission, PrivatizeScalarsAndArrays, ScalarFission
from dace.transformation.passes.analysis import ArrayWriteShadowScopes, fully_overwritten_arrays
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.scalar_fission import AccessIndex, DefiniteWrites, MustDefinition

N = 16
M = 8


@dace.program
def refilled_by_loops(A: dace.float64[N, M], out1: dace.float64[N, M], out2: dace.float64[N, M]):
    """CloudSC's ``zdqs``: a loop fills ``tmp`` one element at a time, loops read it, a second loop fills it again."""
    tmp = np.empty((M,), dtype=np.float64)
    for i in range(N):
        for j in range(M):
            tmp[j] = A[i, j] * 2.0
        for j in range(M):
            out1[i, j] = tmp[j] + 1.0
        for j in range(M):
            tmp[j] = A[i, j] - 3.0
        for j in range(M):
            out2[i, j] = tmp[j] * tmp[j]


@dace.program
def refilled_in_part(A: dace.float64[N, M], out1: dace.float64[N, M], out2: dace.float64[N, M]):
    """The second fill leaves the last element of the first."""
    tmp = np.empty((M,), dtype=np.float64)
    for i in range(N):
        for j in range(M):
            tmp[j] = A[i, j] * 2.0
        for j in range(M):
            out1[i, j] = tmp[j] + 1.0
        for j in range(M - 1):
            tmp[j] = A[i, j] - 3.0
        for j in range(M):
            out2[i, j] = tmp[j] * tmp[j]


@dace.program
def refilled_from_itself(A: dace.float64[N, M], out1: dace.float64[N, M], out2: dace.float64[N, M]):
    """The second fill reads what the first stored."""
    tmp = np.empty((M,), dtype=np.float64)
    for i in range(N):
        for j in range(M):
            tmp[j] = A[i, j] * 2.0
        for j in range(M):
            out1[i, j] = tmp[j] + 1.0
        for j in range(M):
            tmp[j] = tmp[j] - 3.0
        for j in range(M):
            out2[i, j] = tmp[j] * tmp[j]


@dace.program
def refilled_for_the_next_iteration(A: dace.float64[N, M], out1: dace.float64[N, M], out2: dace.float64[N, M]):
    """The last fill of an iteration is read at the top of the next."""
    tmp = np.zeros((M,), dtype=np.float64)
    for i in range(N):
        for j in range(M):
            out1[i, j] = tmp[j] + 1.0
        for j in range(M):
            tmp[j] = A[i, j] * 2.0
        for j in range(M):
            out2[i, j] = tmp[j]
        for j in range(M):
            tmp[j] = A[i, j] - 3.0


@dace.program
def full_overwrite(A: dace.float64[N, M], out1: dace.float64[N], out2: dace.float64[N]):
    """``tmp`` is shared by both loops but fully redefined at the top of every iteration."""
    tmp = np.zeros((M,), dtype=np.float64)
    for i in range(N):
        tmp[:] = A[i] * 2.0
        out1[i] = tmp[0] + tmp[M - 1]
    for i in range(N):
        tmp[:] = A[i] * 3.0
        out2[i] = tmp[0] + tmp[M - 1]


@dace.program
def fanout_reads(A: dace.float64[N, M], out1: dace.float64[N, M], out2: dace.float64[N, M]):
    """Each loop reads ``tmp`` at two offsets, so one map connector fans out to two consumers."""
    tmp = np.zeros((N, M), dtype=np.float64)
    for i in range(4):
        tmp[:] = A * 2.0
        out1[1 : N - 1, 1 : M - 1] = tmp[0 : N - 2, 1 : M - 1] + tmp[2:N, 1 : M - 1]
    for i in range(4):
        tmp[:] = A * 3.0
        out2[1 : N - 1, 1 : M - 1] = tmp[1 : N - 1, 0 : M - 2] + tmp[1 : N - 1, 2:M]


@dace.program
def partial_overwrite(A: dace.float64[N, M], out1: dace.float64[N], out2: dace.float64[N]):
    """Only the first half of ``tmp`` is written; ``tmp[M - 1]`` is genuinely loop-carried."""
    tmp = np.zeros((M,), dtype=np.float64)
    for i in range(N):
        tmp[0 : M // 2] = A[i, 0 : M // 2] * 2.0
        out1[i] = tmp[0] + tmp[M - 1]
    for i in range(N):
        tmp[0 : M // 2] = A[i, 0 : M // 2] * 3.0
        out2[i] = tmp[0] + tmp[M - 1]


@dace.program
def carried_between_loops(A: dace.float64[N, M], out: dace.float64[N, M]):
    """``tmp`` is produced by the first loop and consumed by the second before it redefines it.

    Every write covers all of ``tmp`` and every top-level block is a ``LoopRegion``, which is the
    npbench ``vadv`` shape (``data_col``: written by the first step of the backward substitution,
    read by the rest of it). Both trip counts are concrete, so the producer loop IS a dominating
    write and the whole chain now sits in ONE write scope; nothing may be versioned out of it.
    """
    tmp = np.ndarray((N, M), dtype=np.float64)
    for i in range(1):
        tmp[:] = A * 2.0
    for i in range(3):
        out[:] = tmp * 3.0
        tmp[:] = out + 1.0


K = dace.symbol("K")


@dace.program
def region_write_then_consumers(A: dace.float64[N, M], out1: dace.float64[N], out2: dace.float64[N]):
    """Each producer loop writes ``tmp`` in full and a LATER loop consumes it.

    Every top-level block is a ``LoopRegion``, so the only way ``tmp`` gets a dominating write at
    all is to accept a region as one -- and that is sound here because both producers have a
    concrete trip count of 1. With the two producers rooted, the four loops fall into two
    independent versions of ``tmp``.
    """
    tmp = np.ndarray((M,), dtype=np.float64)
    for _ in range(1):
        tmp[:] = A[0] * 2.0
    for i in range(N):
        out1[i] = tmp[0] + tmp[M - 1]
    for _ in range(1):
        tmp[:] = A[0] * 3.0
    for i in range(N):
        out2[i] = tmp[0] + tmp[M - 1]


@dace.program
def symbolic_producer(A: dace.float64[N, M], out1: dace.float64[N]):
    """The same shape with a SYMBOLIC producer trip count, which may be zero."""
    tmp = np.zeros((M,), dtype=np.float64)
    for _ in range(K):
        tmp[:] = A[0] * 2.0
    for i in range(N):
        out1[i] = tmp[0] + tmp[M - 1]


@dace.program
def conditional_overwrite(A: dace.float64[N, M], out1: dace.float64[N]):
    """The full write is under a non-exhaustive ``if``, so no iteration is guaranteed to define it."""
    tmp = np.zeros((M,), dtype=np.float64)
    for i in range(N):
        if A[i, 0] > 0.5:
            tmp[:] = A[i] * 2.0
        out1[i] = tmp[0] + tmp[M - 1]


def loop_count(sdfg: dace.SDFG) -> int:
    return len([c for c in sdfg.all_control_flow_regions() if isinstance(c, LoopRegion)])


def map_count(sdfg: dace.SDFG) -> int:
    return len([n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nd.MapEntry)])


def test_full_overwrite_is_privatized_and_parallelizes():
    """Positive: both loops fully redefine ``tmp``, so each may have its own copy and become a Map."""
    sdfg = full_overwrite.to_sdfg(simplify=True)
    assert "tmp" in fully_overwritten_arrays(sdfg)
    assert loop_count(sdfg) == 2
    # The shared name is the only thing tying the two loops together: without fission the
    # whole-array write is not indexed by the iteration variable, so LoopToMap refuses.
    assert sdfg.apply_transformations_repeated([LoopToMap]) == 0

    renamed = (PrivatizeScalarsAndArrays().apply_pass(sdfg, {}) or {}).get("ArrayFission", {})
    sdfg.validate()
    assert len(renamed["tmp"]) >= 2, f"expected one container per dominating write, got {dict(renamed)}"

    assert sdfg.apply_transformations_repeated([LoopToMap]) == 2
    assert loop_count(sdfg) == 0
    assert map_count(sdfg) > 0


def test_full_overwrite_value_preserving():
    rng = np.random.default_rng(7)
    A = rng.random((N, M))
    want1 = A[:, 0] * 2.0 + A[:, M - 1] * 2.0
    want2 = A[:, 0] * 3.0 + A[:, M - 1] * 3.0

    sdfg = full_overwrite.to_sdfg(simplify=True)
    sdfg.name = "array_fission_full_value"
    PrivatizeScalarsAndArrays().apply_pass(sdfg, {})
    sdfg.apply_transformations_repeated([LoopToMap])
    got1, got2 = np.zeros(N), np.zeros(N)
    sdfg.compile()(A=A, out1=got1, out2=got2)
    assert np.allclose(got1, want1, rtol=1e-12, atol=1e-12)
    assert np.allclose(got2, want2, rtol=1e-12, atol=1e-12)


def test_fanout_reads_rename_every_branch():
    """The rename must follow the memlet TREE, not one path through it.

    An array read is routed into a map through a single ``OUT_tmp`` connector and then fans out to
    several consumers (``tmp[i - 1, j]`` and ``tmp[i + 1, j]``). ``memlet_path`` is one linear route
    and renames only one branch; the siblings keep naming a container their access node no longer
    references, which validation rejects with "Memlet data does not match source or destination data
    nodes". npbench ``channel_flow`` is the shape (``pn`` in the pressure-poisson stencil).
    """
    sdfg = fanout_reads.to_sdfg(simplify=True)
    fanned = [
        (state.label, conn)
        for state in sdfg.states()
        for node in state.nodes()
        if isinstance(node, nd.MapEntry)
        for conn in node.out_connectors
        if len([e for e in state.out_edges(node) if e.src_conn == conn]) > 1
    ]
    assert fanned, "fixture no longer produces a fanned-out map connector"

    renamed = (PrivatizeScalarsAndArrays().apply_pass(sdfg, {}) or {}).get("ArrayFission", {})
    assert len(renamed["tmp"]) >= 2
    sdfg.validate()


def test_fanout_reads_value_preserving():
    rng = np.random.default_rng(17)
    A = rng.random((N, M))
    want1, want2 = np.zeros((N, M)), np.zeros((N, M))
    ref = A * 2.0
    want1[1 : N - 1, 1 : M - 1] = ref[0 : N - 2, 1 : M - 1] + ref[2:N, 1 : M - 1]
    ref = A * 3.0
    want2[1 : N - 1, 1 : M - 1] = ref[1 : N - 1, 0 : M - 2] + ref[1 : N - 1, 2:M]

    sdfg = fanout_reads.to_sdfg(simplify=True)
    sdfg.name = "array_fission_fanout_value"
    PrivatizeScalarsAndArrays().apply_pass(sdfg, {})
    got1, got2 = np.zeros((N, M)), np.zeros((N, M))
    sdfg.compile()(A=A, out1=got1, out2=got2)
    assert np.allclose(got1, want1, rtol=1e-12, atol=1e-12)
    assert np.allclose(got2, want2, rtol=1e-12, atol=1e-12)


def test_partial_overwrite_is_refused():
    """Negative: a partially written array is never reported, so nothing is versioned."""
    sdfg = partial_overwrite.to_sdfg(simplify=True)
    assert "tmp" not in fully_overwritten_arrays(sdfg)

    before = sdfg.to_json()
    renamed = (PrivatizeScalarsAndArrays().apply_pass(sdfg, {}) or {}).get("ArrayFission", {})
    assert not renamed, f"partially overwritten array was versioned: {dict(renamed)}"
    # A pass that does not apply must not mutate the SDFG.
    assert sdfg.to_json() == before
    assert loop_count(sdfg) == 2
    assert sdfg.apply_transformations_repeated([LoopToMap]) == 0


def test_partial_overwrite_value_preserving():
    rng = np.random.default_rng(11)
    A = rng.random((N, M))
    want1, want2 = np.zeros(N), np.zeros(N)
    ref = np.zeros(M)
    for i in range(N):
        ref[0 : M // 2] = A[i, 0 : M // 2] * 2.0
        want1[i] = ref[0] + ref[M - 1]
    for i in range(N):
        ref[0 : M // 2] = A[i, 0 : M // 2] * 3.0
        want2[i] = ref[0] + ref[M - 1]

    sdfg = partial_overwrite.to_sdfg(simplify=True)
    sdfg.name = "array_fission_partial_value"
    PrivatizeScalarsAndArrays().apply_pass(sdfg, {})
    got1, got2 = np.zeros(N), np.zeros(N)
    sdfg.compile()(A=A, out1=got1, out2=got2)
    assert np.allclose(got1, want1, rtol=1e-12, atol=1e-12)
    assert np.allclose(got2, want2, rtol=1e-12, atol=1e-12)


def test_conditional_overwrite_is_refused():
    """Negative: every write covers the array, but none is guaranteed to run, so ``tmp`` is carried."""
    sdfg = conditional_overwrite.to_sdfg(simplify=True)
    # The analysis does report it -- every write is a full write -- and the must-def gate in the
    # pass is what refuses: a non-exhaustive ``if`` establishes no definition.
    assert "tmp" in fully_overwritten_arrays(sdfg)

    before = sdfg.to_json()
    renamed = (PrivatizeScalarsAndArrays().apply_pass(sdfg, {}) or {}).get("ArrayFission", {})
    assert not renamed, f"conditionally written array was versioned: {dict(renamed)}"
    assert sdfg.to_json() == before
    assert loop_count(sdfg) == 1
    assert sdfg.apply_transformations_repeated([LoopToMap]) == 0


def test_conditional_overwrite_value_preserving():
    rng = np.random.default_rng(13)
    A = rng.random((N, M))
    want = np.zeros(N)
    ref = np.zeros(M)
    for i in range(N):
        if A[i, 0] > 0.5:
            ref[:] = A[i] * 2.0
        want[i] = ref[0] + ref[M - 1]

    sdfg = conditional_overwrite.to_sdfg(simplify=True)
    sdfg.name = "array_fission_conditional_value"
    PrivatizeScalarsAndArrays().apply_pass(sdfg, {})
    got = np.zeros(N)
    sdfg.compile()(A=A, out1=got)
    assert np.allclose(got, want, rtol=1e-12, atol=1e-12)


def carried_reference(A: np.ndarray) -> np.ndarray:
    """Numpy evaluation of ``carried_between_loops``."""
    tmp = np.ndarray((N, M), dtype=np.float64)
    out = np.zeros((N, M))
    for _ in range(1):
        tmp[:] = A * 2.0
    for _ in range(3):
        out[:] = tmp * 3.0
        tmp[:] = out + 1.0
    return out


def test_carried_between_loops_is_refused():
    """Negative: a value handed from one loop to the next may not be privatized per loop.

    The undominated (``None``) write scope is ONE equivalence class of accesses, not a bag of
    independent per-loop temporaries. Here it holds every access of ``tmp``: the producing write in
    the first loop, and the read plus the redefinition in the second. The first loop has no
    upward-exposed use of ``tmp`` on its own, so privatizing it in isolation looks legal and
    validates -- while the second loop is left reading a container nothing writes any more. Nothing
    structural flags it; only the value is wrong.

    Two independent things now stop it. The analysis attributes every access to the producer's
    write (both trip counts are concrete), leaving a single root and so nothing to split; and
    ``_carrier_free`` would refuse the ``None``-scope split anyway, because the SECOND loop reads
    ``tmp`` before defining it. The assertion below pins the first, which is the root fix.
    """
    sdfg = carried_between_loops.to_sdfg(simplify=True)
    # The full-overwrite proof holds -- every write covers all of ``tmp`` -- so the refusal cannot
    # come from that proof.
    assert "tmp" in fully_overwritten_arrays(sdfg)
    scopes = Pipeline([ArrayWriteShadowScopes()]).apply_pass(sdfg, {})["ArrayWriteShadowScopes"][0]["tmp"]
    assert len([w for w in scopes if w is not None]) == 1, f"the carried chain must be one scope, got {scopes}"
    assert None not in scopes, "no access of a fully attributed chain may stay undominated"
    assert loop_count(sdfg) == 2
    assert all(isinstance(block, LoopRegion) for block in sdfg.nodes()), "fixture lost the vadv shape"

    before = sdfg.to_json()
    renamed = (PrivatizeScalarsAndArrays().apply_pass(sdfg, {}) or {}).get("ArrayFission", {})
    assert not renamed, f"a loop-carried array was versioned: {dict(renamed)}"
    # A pass that does not apply must not mutate the SDFG.
    assert sdfg.to_json() == before


def test_carried_between_loops_value_preserving():
    rng = np.random.default_rng(3)
    A = rng.random((N, M))
    want = carried_reference(A)

    sdfg = carried_between_loops.to_sdfg(simplify=True)
    sdfg.name = "array_fission_carried_value"
    PrivatizeScalarsAndArrays().apply_pass(sdfg, {})
    got = np.zeros((N, M))
    sdfg.compile()(A=A, out=got)
    assert np.allclose(got, want, rtol=1e-12, atol=1e-12)


def test_region_write_is_a_dominating_write():
    """Positive: a write inside a provably nonempty ``LoopRegion`` roots the reads after the loop.

    Accepting only an ``SDFGState`` as a dominating write block leaves this shape -- the npbench
    ``vadv`` shape -- with no root at all, so every access lands in the undominated (``None``)
    scope and the pass has nothing to version.
    """
    sdfg = region_write_then_consumers.to_sdfg(simplify=True)
    assert "tmp" in fully_overwritten_arrays(sdfg)
    assert all(isinstance(block, LoopRegion) for block in sdfg.nodes()), "fixture lost the vadv shape"

    scopes = Pipeline([ArrayWriteShadowScopes()]).apply_pass(sdfg, {})["ArrayWriteShadowScopes"][0]["tmp"]
    assert len([w for w in scopes if w is not None]) == 2, f"expected one root per producer loop, got {scopes}"

    renamed = (PrivatizeScalarsAndArrays().apply_pass(sdfg, {}) or {}).get("ArrayFission", {})
    sdfg.validate()
    assert len(renamed["tmp"]) >= 2, f"expected one container per dominating write, got {dict(renamed)}"


def test_region_write_value_preserving():
    rng = np.random.default_rng(23)
    A = rng.random((N, M))
    want1 = np.full(N, A[0, 0] * 2.0 + A[0, M - 1] * 2.0)
    want2 = np.full(N, A[0, 0] * 3.0 + A[0, M - 1] * 3.0)

    sdfg = region_write_then_consumers.to_sdfg(simplify=True)
    sdfg.name = "array_fission_region_write_value"
    PrivatizeScalarsAndArrays().apply_pass(sdfg, {})
    got1, got2 = np.zeros(N), np.zeros(N)
    sdfg.compile()(A=A, out1=got1, out2=got2)
    assert np.allclose(got1, want1, rtol=1e-12, atol=1e-12)
    assert np.allclose(got2, want2, rtol=1e-12, atol=1e-12)


def test_symbolic_trip_count_producer_is_refused():
    """Refusal: ``for _ in range(K)`` may run zero times, so its write defines nothing after it.

    The nonnegative-symbol assumption gives ``K >= 0``, not ``K >= 1``. Were the write accepted
    anyway, the consumer loop would be versioned onto a container that is never written when
    ``K == 0`` -- the read would silently see the zero-initialised original instead.
    """
    sdfg = symbolic_producer.to_sdfg(simplify=True)
    assert "tmp" in fully_overwritten_arrays(sdfg)

    scopes = Pipeline([ArrayWriteShadowScopes()]).apply_pass(sdfg, {})["ArrayWriteShadowScopes"][0]["tmp"]
    roots = [w for w in scopes if w is not None]
    # The ``np.zeros`` initialiser is a top-level state and a perfectly good dominating write; the
    # point is that the loop body's write must NOT displace it as the root for the consumer, which
    # is what a wrongly accepted zero-trip loop would do (and would then split into two versions).
    assert len(roots) == 1, f"expected only the initialiser to root tmp, got {scopes}"
    assert not isinstance(roots[0][0].parent_graph, LoopRegion), "a zero-trip loop was accepted as a must-def"

    before = sdfg.to_json()
    renamed = (PrivatizeScalarsAndArrays().apply_pass(sdfg, {}) or {}).get("ArrayFission", {})
    assert not renamed, f"an array behind a symbolic trip count was versioned: {dict(renamed)}"
    # A pass that does not apply must not mutate the SDFG.
    assert sdfg.to_json() == before


@pytest.mark.parametrize("k", (0, 3))
def test_symbolic_trip_count_producer_value_preserving(k):
    rng = np.random.default_rng(29)
    A = rng.random((N, M))
    ref = np.zeros(M)
    for _ in range(k):
        ref[:] = A[0] * 2.0
    want = np.full(N, ref[0] + ref[M - 1])

    sdfg = symbolic_producer.to_sdfg(simplify=True)
    sdfg.name = f"array_fission_symbolic_producer_value_{k}"
    PrivatizeScalarsAndArrays().apply_pass(sdfg, {})
    got = np.zeros(N)
    sdfg.compile()(A=A, out1=got, K=k)
    assert np.allclose(got, want, rtol=1e-12, atol=1e-12)


def test_length_one_arrays_are_handled_as_scalars():
    """A size-1 array is a SCALAR for fission purposes, and belongs to exactly one path.

    ``dace.float64[1]``, ``[1, 1]`` and a true ``Scalar`` are all containers where any write is
    a full write, so the dominance-only shadow analysis is already exact for them and the
    array path's full-extent proof would be redundant work at best. The two ``accepts``
    predicates must therefore PARTITION transients on ``total_size == 1`` -- a container
    claimed by both would be versioned twice under two different analyses, and one claimed by
    neither would silently stop being privatized at all.
    """
    scalar_side, array_side = ScalarFission(), ArrayFission()
    size_one = (
        dt.Scalar(dace.float64, transient=True),
        dt.Array(dace.float64, (1,), transient=True),
        dt.Array(dace.float64, (1, 1), transient=True),
    )
    for desc in size_one:
        assert scalar_side.accepts(desc), f"size-1 {type(desc).__name__} must take the scalar path"
        assert not array_side.accepts(desc), f"size-1 {type(desc).__name__} must not take the array path"

    larger = dt.Array(dace.float64, (8,), transient=True)
    assert array_side.accepts(larger)
    assert not scalar_side.accepts(larger)


def test_length_one_arrays_are_not_array_fission_candidates():
    """The analysis side of the same partition: a fully-overwritten size-1 array is not reported.

    ``fully_overwritten_arrays`` would prove full coverage for it trivially; excluding it keeps
    the proof obligation where it belongs and stops the array pass from shadowing the scalar one.
    """
    sdfg = dace.SDFG("len_one_not_array_candidate")
    sdfg.add_array("inp", (4,), dace.float64)
    sdfg.add_array("out", (4,), dace.float64)
    sdfg.add_array("one", (1,), dace.float64, transient=True)
    state = sdfg.add_state()
    src, tmp, dst = state.add_access("inp"), state.add_access("one"), state.add_access("out")
    state.add_nedge(src, tmp, dace.Memlet("inp[0:1] -> [0:1]"))
    state.add_nedge(tmp, dst, dace.Memlet("one[0:1] -> [0:1]"))
    sdfg.validate()
    assert "one" not in fully_overwritten_arrays(sdfg)


def test_wcr_accumulator_is_refused():
    """Negative: an accumulator whose value must survive the loop is a read-modify-write, not an
    overwrite, and privatizing it would drop the accumulation."""
    sdfg = full_overwrite.to_sdfg(simplify=True)
    accum = copy.deepcopy(sdfg)
    for state in accum.states():
        for node in state.data_nodes():
            if node.data != "tmp":
                continue
            for edge in state.in_edges(node):
                if not edge.data.is_empty():
                    edge.data.wcr = "lambda a, b: a + b"
    assert "tmp" not in fully_overwritten_arrays(accum)


def _beta_libnode_sdfg(beta):
    """A minimal SDFG: a BLAS-style ``LibraryNode`` (``Einsum``, standing in for the whole
    Gemm/Gemv/Symm/... family that carries the same ``beta`` property) writes the full extent of
    a transient with the given ``beta``. No incoming edge represents the fold -- exactly what
    ``LiftContractions`` emits: the node's own expansion reads-then-writes the output buffer in place.
    """
    import dace.libraries.blas as blas

    sdfg = dace.SDFG("array_fission_beta_libnode")
    sdfg.add_array("a", (M,), dace.float64)
    sdfg.add_array("tmp", (M,), dace.float64, transient=True)
    state = sdfg.add_state()
    a = state.add_read("a")
    out = state.add_access("tmp")
    node = blas.Einsum("einsum")
    node.beta = beta
    node.einsum_str = "i->i"
    node.add_in_connector("_in")
    node.add_out_connector("_out")
    state.add_edge(a, None, node, "_in", dace.Memlet(f"a[0:{M}]"))
    state.add_edge(node, "_out", out, None, dace.Memlet(f"tmp[0:{M}]"))
    sdfg.validate()
    return sdfg


# Reproducer: fix: refuse ArrayFission on a transient a beta!=0 LibraryNode write folds onto, explanatio... (958bc276f7)
def test_beta_accumulate_libnode_is_refused():
    """Negative: a ``LibraryNode`` that folds onto its output's PRIOR value through a non-zero
    ``beta`` property (the whole BLAS accumulate family -- Gemm/Gemv/Symm/Syrk/Einsum) is a
    read-modify-write with NO explicit read edge to show it, unlike a WCR memlet. Missing this
    let ``ArrayFission`` version a ``LiftContractions``-produced accumulator (k2mm's chained-matmul
    intermediate) into two unrelated containers -- the zero-init writer and the accumulate
    writer -- so the accumulate read uninitialized memory instead of the zeroed value."""
    sdfg = _beta_libnode_sdfg(beta=1.0)
    assert "tmp" not in fully_overwritten_arrays(sdfg)
    before = sdfg.to_json()
    renamed = (PrivatizeScalarsAndArrays().apply_pass(sdfg, {}) or {}).get("ArrayFission", {})
    assert not renamed, f"a beta-accumulate libnode write was versioned: {dict(renamed)}"
    assert sdfg.to_json() == before


# Reproducer: fix: refuse ArrayFission on a transient a beta!=0 LibraryNode write folds onto, explanatio... (958bc276f7)
def test_zero_beta_libnode_is_still_a_full_overwrite():
    """Positive control: ``beta=0`` (the overwrite case, e.g. ``gemm_ovr``/``gemv``) is a genuine
    full write with no implicit read, so the fix above must not over-refuse it."""
    sdfg = _beta_libnode_sdfg(beta=0.0)
    assert "tmp" in fully_overwritten_arrays(sdfg)


@dace.program
def interstate_masked_read(A: dace.float64[M], out: dace.float64[M]):
    """``tmp`` is written by one loop and read by a data-dependent ``if`` in the next.

    ``if tmp[i]:`` does not lower to an access node -- it lowers to an interstate-edge assignment
    ``tmp_index = tmp[i]`` plus a conditional on that symbol. The producer's trip count is
    symbolic, so it may run zero times and is not a dominating write; every access of ``tmp``
    therefore lands in the undominated write scope, which is where per-loop privatization decides
    whether the groups are independent.
    """
    for _ in range(K):
        tmp = A > 0.5
        for i in range(M):
            if tmp[i]:
                out[i] = 1.0
    for _ in range(K):
        for i in range(M):
            if tmp[i]:
                out[i] = 2.0


def tmp_family_reads_and_writes(sdfg: dace.SDFG, base: str):
    """``(names read, names written)`` over the ``base`` version family, counting interstate reads.

    An interstate-edge assignment is a read of every container it names, and it is the only kind
    of read this shape has -- an access-node-only survey would report the readers as unused.
    """
    family = {n for n in sdfg.arrays if n == base or n.startswith(base + "_")}
    read, written = set(), set()
    for state in sdfg.states():
        for node in state.data_nodes():
            if node.data in family:
                (written if state.in_degree(node) else read).add(node.data)
    for edge in sdfg.all_interstate_edges():
        read |= {str(sym) for sym in edge.data.free_symbols} & family
    return read, written


def test_interstate_read_blocks_per_loop_privatization():
    """Negative: a reader that reads only through an interstate edge is still a reader.

    The per-loop privatization of the undominated scope groups accesses by enclosing loop and gives
    each group its own container, which is value-preserving only when no group observes another's
    value. The legality test for that walked BLOCKS, so a region whose only read of ``tmp`` sits on
    an interstate edge reported no upward-exposed use -- and the two readers were then versioned
    into ``tmp_0`` / ``tmp_1`` while the writer became ``tmp_2``. npbench's ``mandelbrot1`` emitted
    exactly that: C++ referencing an ``I_0`` no scope declares.
    """
    sdfg = interstate_masked_read.to_sdfg(simplify=True)
    sdfg.reset_cfg_list()
    renamed = (PrivatizeScalarsAndArrays().apply_pass(sdfg, {}) or {}).get("ArrayFission", {})
    assert not renamed, f"an interstate-edge-read array was versioned per loop: {dict(renamed)}"

    read, written = tmp_family_reads_and_writes(sdfg, "tmp")
    assert read and written, "the probe found no accesses of tmp at all"
    assert read <= written, f"containers read but never written: {sorted(read - written)}"


def test_interstate_masked_read_value_preserving():
    rng = np.random.default_rng(21)
    A = rng.random(M)
    want = np.zeros(M)
    want[A > 0.5] = 2.0

    sdfg = interstate_masked_read.to_sdfg(simplify=True)
    sdfg.name = "array_fission_interstate_masked_value"
    sdfg.reset_cfg_list()
    PrivatizeScalarsAndArrays().apply_pass(sdfg, {})
    got = np.zeros(M)
    sdfg.compile()(A=A, out=got, K=1)
    assert np.allclose(got, want, rtol=1e-12, atol=1e-12)


def nested_write_sdfg(branch: bool) -> dace.SDFG:
    """``tmp[i]`` stored by a nested SDFG in each iteration of a map over ``i``, then summed into ``out``; with
    ``branch``, the store sits under a condition in the nested SDFG."""
    inner = dace.SDFG("nested_store")
    inner.add_array("tmp", [M], dace.float64)
    inner.add_symbol("i", dace.int64)
    if branch:
        inner.add_symbol("c", dace.int64)
    start = inner.add_state("start", is_start_block=True)
    store = inner.add_state("store")
    tasklet = store.add_tasklet("put", {}, {"o"}, "o = 2.0 * i")
    store.add_edge(tasklet, "o", store.add_write("tmp"), None, dace.Memlet("tmp[i]"))
    inner.add_edge(start, store, dace.InterstateEdge("c > 0" if branch else None))
    if branch:
        inner.add_edge(start, inner.add_state("skip"), dace.InterstateEdge("c <= 0"))

    sdfg = dace.SDFG("nested_write_" + ("branch" if branch else "plain"))
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_transient("tmp", [M], dace.float64)
    if branch:
        sdfg.add_symbol("c", dace.int64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("fill", dict(i=f"0:{M}"))
    mapping = {"i": "i", "c": "c"} if branch else {"i": "i"}
    nested = state.add_nested_sdfg(inner, {}, {"tmp"}, symbol_mapping=mapping)
    state.add_edge(entry, None, nested, None, dace.Memlet())
    tmp = state.add_access("tmp")
    state.add_memlet_path(nested, exit_, tmp, src_conn="tmp", memlet=dace.Memlet("tmp[i]"))
    total = state.add_tasklet("total", {"t"}, {"o"}, f"o = t[0] + t[{M - 1}]")
    state.add_edge(tmp, None, total, "t", dace.Memlet(f"tmp[0:{M}]"))
    state.add_edge(total, "o", state.add_write("out"), None, dace.Memlet("out[0]"))
    return sdfg


# Reproducer: QE init_us_2's ``sk(ig)`` is stored once per map iteration by a nested SDFG, which made the array look
# partly written, so ``sk`` was never privatized and the atom loop stayed in order on its counter ``jkb``
def test_a_nested_sdfg_storing_its_map_element_overwrites_the_whole_array():
    assert "tmp" in fully_overwritten_arrays(nested_write_sdfg(branch=False))


def test_a_nested_sdfg_storing_under_a_condition_is_not_a_full_overwrite():
    assert "tmp" not in fully_overwritten_arrays(nested_write_sdfg(branch=True))


def scratch_then_zeroed_sdfg(read_after: bool) -> dace.SDFG:
    """``for k: for i: if i % 2 == 0: tmp[:] = A[i] + k; out[k, i] = tmp[0] + tmp[M-1]`` then ``tmp[:] = 0`` in each
    ``k`` (QE init_us_2's ``if (ityp(na) == nt)``); with ``read_after``, ``last[0] = tmp[0]`` reads the zeroed value
    after the outer loop."""
    sdfg = dace.SDFG("scratch_then_zeroed" + ("_read" if read_after else ""))
    sdfg.add_array("A", [N, M], dace.float64)
    sdfg.add_array("out", [4, N], dace.float64)
    sdfg.add_array("last", [1], dace.float64)
    sdfg.add_transient("tmp", [M], dace.float64)
    outer = LoopRegion("outer", "k < 4", "k", "k = 0", "k = k + 1")
    sdfg.add_node(outer, is_start_block=True)
    inner = LoopRegion("inner", f"i < {N}", "i", "i = 0", "i = i + 1")
    outer.add_node(inner, is_start_block=True)
    guard = ConditionalBlock("guard")
    inner.add_node(guard, is_start_block=True)
    taken = ControlFlowRegion("taken", sdfg=sdfg)
    guard.add_branch(CodeBlock("i % 2 == 0"), taken)
    body = taken.add_state("body", is_start_block=True)
    tmp = body.add_access("tmp")
    body.add_mapped_tasklet(
        "fill",
        dict(j=f"0:{M}"),
        dict(a=dace.Memlet("A[i, j]")),
        "t = a + k",
        dict(t=dace.Memlet("tmp[j]")),
        external_edges=True,
        output_nodes={"tmp": tmp},
    )
    use = body.add_tasklet("use", {"t"}, {"o"}, f"o = t[0] + t[{M - 1}]")
    body.add_edge(tmp, None, use, "t", dace.Memlet(f"tmp[0:{M}]"))
    body.add_edge(use, "o", body.add_write("out"), None, dace.Memlet("out[k, i]"))
    zero = outer.add_state("zero")
    zero.add_mapped_tasklet(
        "clear", dict(j=f"0:{M}"), {}, "t = 0.0", dict(t=dace.Memlet("tmp[j]")), external_edges=True
    )
    outer.add_edge(inner, zero, dace.InterstateEdge())
    if read_after:
        after = sdfg.add_state("after")
        copy_ = after.add_tasklet("keep", {"t"}, {"o"}, "o = t")
        after.add_edge(after.add_read("tmp"), None, copy_, "t", dace.Memlet("tmp[0]"))
        after.add_edge(copy_, "o", after.add_write("last"), None, dace.Memlet("last[0]"))
        sdfg.add_edge(outer, after, dace.InterstateEdge())
    return sdfg


# Reproducer: QE init_us_2 zeroes ``sk`` after the atom loop inside the exchange loop; that unread overwrite tied the
# loop's ``sk`` to the exchange loop, so ``sk`` stayed shared and the atom loop in order
def test_an_unread_overwrite_outside_the_loop_does_not_block_privatization():
    sdfg = scratch_then_zeroed_sdfg(read_after=False)
    A = np.random.default_rng(3).random((N, M))
    want = np.zeros((4, N))
    sdfg.compile()(A=A, out=want, last=np.zeros(1))
    sdfg.reset_cfg_list()
    renamed = (PrivatizeScalarsAndArrays().apply_pass(sdfg, {}) or {}).get("ArrayFission", {})
    assert "tmp" in renamed, f"the inner loop's scratch kept the shared name: {dict(renamed)}"
    sdfg.name = "scratch_then_zeroed_privatized"
    got = np.zeros((4, N))
    sdfg.compile()(A=A, out=got, last=np.zeros(1))
    assert np.array_equal(got, want)


def test_an_overwrite_read_after_the_loops_keeps_its_reader():
    """The zeroed ``tmp`` is read after the loops: the zeroing is no unread overwrite, and its reader keeps its value."""
    sdfg = scratch_then_zeroed_sdfg(read_after=True)
    A = np.random.default_rng(4).random((N, M))
    want, want_last = np.zeros((4, N)), np.full(1, 7.0)
    sdfg.compile()(A=A, out=want, last=want_last)
    sdfg.reset_cfg_list()
    PrivatizeScalarsAndArrays().apply_pass(sdfg, {})
    sdfg.name = "scratch_then_zeroed_read_privatized"
    got, got_last = np.zeros((4, N)), np.full(1, 7.0)
    sdfg.compile()(A=A, out=got, last=got_last)
    assert np.array_equal(got, want) and np.array_equal(got_last, want_last)


def tmp_versions(sdfg: dace.SDFG) -> set[str]:
    names = {node.data for state in sdfg.states() for node in state.data_nodes()}
    return {name for name in names if name.startswith("tmp") and sdfg.arrays[name].shape == (M,)}


REFILLS = {
    "whole": (refilled_by_loops, 2),
    "in_part": (refilled_in_part, 1),
    "from_itself": (refilled_from_itself, 1),
    "for_the_next_iteration": (refilled_for_the_next_iteration, 1),
}


@pytest.mark.parametrize("shape", REFILLS)
def test_an_array_a_loop_overwrites_element_by_element_gets_a_version_there(shape: str):
    program, versions = REFILLS[shape]
    A = np.random.default_rng(0).uniform(size=(N, M))
    expected = [np.zeros((N, M)), np.zeros((N, M))]
    program.f(A, *expected)
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = f"refill_{shape}"
    PrivatizeScalarsAndArrays().apply_pass(sdfg, {})
    sdfg.validate()
    assert len(tmp_versions(sdfg)) == versions
    got = [np.zeros((N, M)), np.zeros((N, M))]
    sdfg(A=A, out1=got[0], out2=got[1])
    assert np.array_equal(got, expected)


@dace.program
def stored_through_an_index(A: dace.float64[N, M], idx: dace.int64[2], out1: dace.float64[N, M]):
    for i in range(N):
        tmp = np.zeros(M)
        tmp[idx] = A[i, 0:2]
        out1[i, :] = tmp


@dace.program
def stored_under_a_condition(A: dace.float64[N, M], idx: dace.int64[2], out1: dace.float64[N, M]):
    for i in range(N):
        tmp = np.zeros(M)
        for j in dace.map[0:M]:
            with dace.tasklet:
                a << A[i, j]
                o >> tmp(-1)[j]
                if a > 0.5:
                    o = a
        out1[i, :] = tmp


@dace.program
def added_to(A: dace.float64[N, M], idx: dace.int64[2], out1: dace.float64[N, M]):
    for i in range(N):
        tmp = np.ones(M)
        for j in dace.map[0:M]:
            with dace.tasklet:
                a << A[i, j]
                o >> tmp(1, lambda x, y: x + y)[j]
                o = a
        out1[i, :] = tmp


def through_an_index(A: np.ndarray, idx: np.ndarray) -> np.ndarray:
    expected = np.zeros((N, M))
    expected[:, idx] = A[:, 0:2]
    return expected


PARTIAL_STORES = {
    "index": (stored_through_an_index, through_an_index),
    "dynamic": (stored_under_a_condition, lambda A, idx: np.where(A > 0.5, A, 0.0)),
    "wcr": (added_to, lambda A, idx: 1.0 + A),
}


@pytest.mark.parametrize("whole_pipeline", [False, True])
@pytest.mark.parametrize("store", PARTIAL_STORES)
def test_a_store_that_leaves_old_values_starts_no_version(store: str, whole_pipeline: bool):
    """The fill before the store is still read: both stay in one container, and the values hold."""
    program, reference = PARTIAL_STORES[store]
    A = np.random.default_rng(0).uniform(size=(N, M))
    idx = np.array([M - 1, 1])
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = f"partial_store_{store}_{whole_pipeline}"
    if whole_pipeline:
        canonicalize(sdfg, target="cpu")
    else:
        PrivatizeScalarsAndArrays().apply_pass(sdfg, {})
        [tmp] = tmp_versions(sdfg)
        stores = [state.in_degree(node) for state in sdfg.states() for node in state.data_nodes() if node.data == tmp]
        assert sum(stores) >= 2
    got = np.full((N, M), 7.0)
    sdfg(A=A, idx=idx, out1=got)
    assert np.allclose(got, reference(A, idx), rtol=1e-14, atol=0), got


@dace.program
def scratch_of_two_loops(
    A: dace.float64[N, M], out1: dace.float64[N, M], out2: dace.float64[N, M], low: dace.int64, high: dace.int64
):
    """Two loops fill a part of ``tmp`` in each iteration and read that part."""
    tmp = np.empty((M,), dtype=np.float64)
    for i in range(N):
        for j in range(low, high):
            tmp[j] = A[i, j] * 2.0
        for j in range(low, high):
            out1[i, j] = tmp[j] + 1.0
    for i in range(N):
        for j in range(low, high):
            tmp[j] = A[i, j] - 3.0
        for j in range(low, high):
            out2[i, j] = tmp[j] * tmp[j]


@dace.program
def scratch_left_to_the_next_loop(
    A: dace.float64[N, M], out1: dace.float64[N, M], out2: dace.float64[N, M], low: dace.int64, high: dace.int64
):
    """The second loop also reads the columns ahead of ``low``, where the first one left its values."""
    tmp = np.empty((M,), dtype=np.float64)
    for i in range(N):
        for j in range(high):
            tmp[j] = A[i, j] * 2.0
        for j in range(high):
            out1[i, j] = tmp[j] + 1.0
    for i in range(N):
        for j in range(low, high):
            tmp[j] = A[i, j] - 3.0
        for j in range(high):
            out2[i, j] = tmp[j] * tmp[j]


# Reproducer (never remove): block loops that fill part of one scratch array shared its name, so it was live after each
# of them and none became a map (ICON solve_nh, z_vn_avg and z_theta_v_pr_ic)
@pytest.mark.parametrize("program, versions", [(scratch_of_two_loops, 2), (scratch_left_to_the_next_loop, 1)])
def test_a_scratch_array_is_split_where_no_later_loop_reads_what_an_earlier_one_left(program, versions: int):
    sdfg = program.to_sdfg(simplify=True)
    PrivatizeScalarsAndArrays().apply_pass(sdfg, {})
    assert len(tmp_versions(sdfg)) == versions
    sdfg.apply_transformations_repeated(LoopToMap)
    loops = [region for region in sdfg.all_control_flow_regions(recursive=True) if isinstance(region, LoopRegion)]
    assert len(loops) == (0 if versions == 2 else 2)
    A = np.random.default_rng(0).uniform(size=(N, M))
    got, expected = ([np.zeros((N, M)), np.zeros((N, M))] for unused in range(2))
    program.f(A, *expected, 2, M - 1)
    sdfg(A=A, out1=got[0], out2=got[1], low=2, high=M - 1)
    assert np.array_equal(got, expected)


# Reproducer (never remove): the memlet of a copy may name its target alone. Such a read of the source counted as no read,
# so an array filled part by part looked unread, and its first parts were dropped (raman_fitting's start values)
def test_a_copy_that_names_only_its_target_reads_the_source():
    sdfg = dace.SDFG("copy_names_its_target")
    sdfg.add_transient("start", [4], dace.float64)
    sdfg.add_array("p", [4], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    start = state.add_access("start")
    last = state.add_tasklet("last", {}, {"o"}, "o = 1")
    state.add_edge(last, "o", start, None, dace.Memlet("start[3]"))
    state.add_nedge(start, state.add_write("p"), dace.Memlet("p[0:4]"))

    assert MustDefinition(DefiniteWrites("start", sdfg.facts()), AccessIndex(sdfg)).exposed(sdfg)


def test_an_array_filled_part_by_part_and_copied_keeps_every_part():
    N = dace.symbol("N")

    @dace.program
    def filled_by_parts(y: dace.float64[N], out: dace.float64[3 * N + 1]):
        guess = np.empty(3 * N + 1, dtype=np.float64)
        guess[0 : 3 * N : 3] = 5.0
        guess[1 : 3 * N : 3] = 10.0
        guess[2 : 3 * N : 3] = np.max(y)
        guess[3 * N] = np.min(y)
        p = guess.copy()
        for _ in range(3):
            halves = p * 0.5
            if np.sum(halves) > 1.0:
                p[:] = halves
        out[:] = p

    sdfg = filled_by_parts.to_sdfg(simplify=True)
    canonicalize(sdfg)
    out = np.zeros(16)
    sdfg(y=np.arange(1.0, 6.0), out=out, N=5)
    # The three steps halve the start values each time: their sum stays above one
    np.testing.assert_allclose(out, np.array([5.0, 10.0, 5.0] * 5 + [1.0]) / 8)


# Reproducer (never remove): the read named only the other side of the copy and counted as covered by any partial store
def test_a_scratch_array_a_loop_stores_partly_and_copies_whole_stays() -> None:
    sdfg = dace.SDFG("partly_stored")
    sdfg.add_array("x", [10], dace.float64)
    sdfg.add_array("y", [3, 10], dace.float64)
    sdfg.add_transient("tmp", [10], dace.float64)
    fill = sdfg.add_state("fill", is_start_block=True)
    fill.add_nedge(fill.add_read("x"), fill.add_write("tmp"), dace.Memlet("x[0:10]"))
    loop = LoopRegion("loop", "k < 3", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(fill, loop, dace.InterstateEdge())
    body = loop.add_state("body", is_start_block=True)
    stored = body.add_access("tmp")
    body.add_edge(body.add_tasklet("t", {}, {"o": None}, "o = 100.0"), "o", stored, None, dace.Memlet("tmp[0]"))
    body.add_nedge(stored, body.add_write("y"), dace.Memlet(data="y", subset="k, 0:10"))
    sdfg.validate()

    PrivatizeScalarsAndArrays().apply_pass(sdfg, {})

    x, y = np.arange(1.0, 11.0), np.zeros((3, 10))
    sdfg(x=x, y=y)
    np.testing.assert_array_equal(y, np.tile(np.concatenate([[100.0], x[1:]]), (3, 1)))


# Reproducer (never remove): a write inside a map counted for the read behind it, also when the map runs no iteration
def test_a_write_in_a_map_without_iterations_covers_no_later_read() -> None:
    sdfg = dace.SDFG("write_in_empty_map")
    sdfg.add_symbol("M", dace.int32)
    for name in ("x", "z", "y"):
        sdfg.add_array(name, [10], dace.float64)
    sdfg.add_transient("tmp", [10], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    first.add_nedge(first.add_read("x"), first.add_write("tmp"), dace.Memlet("tmp[0:10]"))
    second = sdfg.add_state_after(first, "second")
    entry, exit_node = second.add_map("m", {"j": "0:M"})
    inner, outer = second.add_access("tmp"), second.add_access("tmp")
    copy = dace.Memlet(data="tmp", subset="0:10", other_subset="0:10")
    second.add_memlet_path(second.add_read("z"), entry, inner, memlet=copy)
    second.add_memlet_path(inner, exit_node, outer, memlet=dace.Memlet("tmp[0:10]"))
    second.add_nedge(outer, second.add_write("y"), dace.Memlet(data="y", subset="0:10", other_subset="0:10"))
    sdfg.validate()

    PrivatizeScalarsAndArrays().apply_pass(sdfg, {})

    x, y = np.arange(1.0, 11.0), np.zeros(10)
    sdfg(x=x, z=10 * x, y=y, M=0)
    np.testing.assert_array_equal(y, x)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
    for refill in REFILLS:
        test_an_array_a_loop_overwrites_element_by_element_gets_a_version_there(refill)
    for partial in PARTIAL_STORES:
        for pipeline in (False, True):
            test_a_store_that_leaves_old_values_starts_no_version(partial, pipeline)
    test_a_scratch_array_is_split_where_no_later_loop_reads_what_an_earlier_one_left(scratch_of_two_loops, 2)
    test_a_scratch_array_is_split_where_no_later_loop_reads_what_an_earlier_one_left(scratch_left_to_the_next_loop, 1)
    test_a_copy_that_names_only_its_target_reads_the_source()
    test_an_array_filled_part_by_part_and_copied_keeps_every_part()
    test_a_scratch_array_a_loop_stores_partly_and_copies_whole_stays()
    test_a_write_in_a_map_without_iterations_covers_no_later_read()
