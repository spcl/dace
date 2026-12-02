# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for :class:`~dace.transformation.passes.parallelization_prep.ShortLoopUnroll`.
SDFGs are produced through the DaCe Python frontend."""

import numpy as np
import pytest

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize import canonicalize
from dace.transformation.passes.canonicalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.parallelization_prep import ShortLoopUnroll

M = dace.symbol("M")


def _num_loops(sdfg: dace.SDFG) -> int:
    """Loops with an iterator anywhere in ``sdfg``, nested SDFGs included (a lifted map's body keeps its inner loops)."""
    return len(
        [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion) and r.loop_variable]
    )


def test_short_loop_unroll_gate_on_trip_count():
    """A short constant-trip loop is fully unrolled at/below the limit and left alone above it or when
    disabled; the unrolled SDFG stays value-preserving."""

    @dace.program
    def short_reduce(A: dace.float64[5], B: dace.float64[1]):
        acc = 0.0
        for j in range(5):
            acc += A[j]
        B[0] = acc

    below = short_reduce.to_sdfg(simplify=True)
    assert _num_loops(below) == 1
    ShortLoopUnroll(unroll_limit=8).apply_pass(below, {})
    assert _num_loops(below) == 0  # trip 5 <= 8 -> unrolled

    above = short_reduce.to_sdfg(simplify=True)
    ShortLoopUnroll(unroll_limit=4).apply_pass(above, {})
    assert _num_loops(above) == 1  # trip 5 > 4 -> left alone

    off = short_reduce.to_sdfg(simplify=True)
    ShortLoopUnroll(unroll_limit=0).apply_pass(off, {})
    assert _num_loops(off) == 1  # disabled

    A = np.random.default_rng(4).random(5)
    B = np.zeros(1)
    below(A=A, B=B)
    assert np.allclose(B[0], A.sum())


def test_short_loop_unroll_branchy_and_straightline_value_preserving() -> None:
    """Constant-trip branchy / straight-line short loops unroll and stay value-preserving.

    ShortLoopUnroll only unrolls what ``LoopUnroll.can_be_applied_to`` accepts; whether a branchy
    recurrence (loop variable unused in the body) is accepted depends on the SDFG shape the frontend
    produces (on the extended branch that shape declined; here it is accepted). Either outcome is
    correct, so this asserts the invariant that holds regardless -- the result computes the reference
    -- plus the unconditional unroll of the two shapes ``LoopUnroll`` always takes.
    """

    @dace.program
    def bit_mix(seed: dace.int64[1], out: dace.int64[1]):
        c = seed[0]
        for _ in range(4):
            if c & 1:
                c = (c >> 1) ^ 7
            else:
                c = c >> 1
        out[0] = c

    @dace.program
    def branchy_indexed(A: dace.float64[4], B: dace.float64[1]):
        for m in range(4):
            if A[m] > 0.0:
                B[0] = B[0] + A[m]
            else:
                B[0] = B[0] - A[m]

    @dace.program
    def straight_line(x: dace.float64[1]):
        for _ in range(4):
            x[0] = x[0] * 0.5

    # Branchy but the iterate INDEXES the body: unrolling pins it, which folds the guards downstream
    # (the CloudSC species loop). Unrolled.
    indexed = branchy_indexed.to_sdfg(simplify=True)
    ShortLoopUnroll(unroll_limit=8).apply_pass(indexed, {})
    assert _num_loops(indexed) == 0

    # Straight-line: the clones fuse back down, which is the pass's whole point.
    flat = straight_line.to_sdfg(simplify=True)
    ShortLoopUnroll(unroll_limit=8).apply_pass(flat, {})
    assert _num_loops(flat) == 0

    # Branchy recurrence with an unused iterate: unroll it (allowed here) and check it still computes
    # the reference -- correctness holds whether or not the shape is unrolled.
    recur = bit_mix.to_sdfg(simplify=True)
    ShortLoopUnroll(unroll_limit=8).apply_pass(recur, {})
    seed = np.array([12345], dtype=np.int64)
    out = np.zeros(1, dtype=np.int64)
    recur(seed=seed, out=out)
    expected = 12345
    for _ in range(4):
        expected = ((expected >> 1) ^ 7) if expected & 1 else expected >> 1
    assert out[0] == expected


@dace.program
def short_recurrence(A: dace.float64[M, 3]):
    for i in range(M):
        for k in range(1, 3):
            A[i, k] = np.sin(A[i, k - 1])


def test_the_canonical_form_keeps_a_short_loop_and_the_cpu_finalize_unrolls_it():
    """Unrolling is a target's choice: canonicalization keeps the two-trip recurrence, the CPU finalize unrolls it."""
    sdfg = canonicalize(short_recurrence.to_sdfg(simplify=True))
    assert _num_loops(sdfg) >= 1
    finalize_for_target(sdfg, "cpu")
    assert _num_loops(sdfg) == 0
    A = np.random.default_rng(1).random((4, 3))
    want = A.copy()
    for k in range(1, 3):
        want[:, k] = np.sin(want[:, k - 1])
    sdfg(A=A, M=4)
    assert np.allclose(A, want)


@dace.program
def two_short_loops(A: dace.float64[3], B: dace.float64[3], C: dace.float64[3]):
    for i in range(3):
        A[i] = A[i] + 1.0
        B[i] = B[i] * 2.0
        C[i] = C[i] - 1.0
    for j in range(3):
        A[j] = A[j] * 3.0
        B[j] = B[j] - 2.0
        C[j] = C[j] + 4.0


def test_short_loop_unroll_at_most_doubles_the_program() -> None:
    """Each loop clones 2 x 6 tasklets into a 12-tasklet program: the first spends the whole allowance, the second
    stays rolled, and the result still matches."""
    sdfg = two_short_loops.to_sdfg(simplify=True)
    assert ShortLoopUnroll(10, 6).apply_pass(sdfg, {}) == 1
    assert _num_loops(sdfg) == 1
    rng = np.random.default_rng(2)
    A, B, C = (rng.random(3) for count in range(3))
    want = [A * 3.0 + 3.0, B * 2.0 - 2.0, C + 3.0]
    sdfg(A=A, B=B, C=C)
    assert all(np.allclose(got, ref) for got, ref in zip((A, B, C), want))


KLON = dace.symbol("KLON", dtype=dace.int64, positive=True)


@dace.program
def species_sum(
    zlcust: dace.float64[5, KLON],
    zdqs: dace.float64[KLON],
    zevaplimmix: dace.float64[KLON],
    zlfinalsum: dace.float64[KLON],
    zsolqa: dace.float64[5, 5, KLON],
    llfall: dace.int32[5],
    iphase: dace.int32[5],
):
    """CloudSC's subsidence-forcing species loop: one accumulation into zlfinalsum per iteration."""
    for jm in range(5):
        if llfall[jm] == 0:
            if iphase[jm] > 0:
                zlfinal = np.maximum(0.0, zlcust[jm, :] - zdqs)
                zevap = np.minimum(zlcust[jm, :] - zlfinal, zevaplimmix)
                zlfinal_left = zlcust[jm, :] - zevap
                zlfinalsum[:] = zlfinalsum + zlfinal_left
                zsolqa[jm, jm, :] = zsolqa[jm, jm, :] + zlcust[jm, :]
                zsolqa[jm, 4, :] = zsolqa[jm, 4, :] + zevap
                zsolqa[4, jm, :] = zsolqa[4, jm, :] - zevap


def species_inputs(n: int) -> dict:
    rng = np.random.default_rng(0)
    return dict(
        zlcust=rng.random((5, n)),
        zdqs=rng.random(n) * 0.3,
        zevaplimmix=rng.random(n),
        zlfinalsum=rng.random(n),
        zsolqa=rng.random((5, 5, n)),
        llfall=np.zeros(5, np.int32),
        iphase=np.ones(5, np.int32),
        KLON=n,
    )


def offloaded_species_sdfg() -> dace.SDFG:
    sdfg = species_sum.to_sdfg(simplify=True)
    sdfg.name = "species_sum_gpu"
    canonicalize(sdfg, target="gpu", validate=True, nonnegative_symbols=[])
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, target="gpu")
    return sdfg


def test_unrolled_copies_own_their_map_private_transients() -> None:
    """The five unrolled species kernels each get their own per-thread accumulator. They used to share one, which
    the offload then placed in global memory, one slot written by every thread of five kernels."""
    sdfg = offloaded_species_sdfg()
    for name, desc in sdfg.arrays.items():
        if "_wcr_priv" not in name:
            continue
        assert desc.storage is not dace.StorageType.GPU_Global, f"{name} is thread-private yet in global memory"


@pytest.mark.gpu
def test_unrolled_species_loop_runs_on_the_gpu() -> None:
    import cupy

    n = 1000
    ins = species_inputs(n)
    ref = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in ins.items()}
    base = species_sum.to_sdfg(simplify=True)
    base.name = "species_sum_ref"
    base(**ref)
    got = {k: cupy.asarray(v) if isinstance(v, np.ndarray) else v for k, v in ins.items()}
    offloaded_species_sdfg()(**got)
    for name in ("zlfinalsum", "zsolqa"):
        assert np.allclose(cupy.asnumpy(got[name]), ref[name], rtol=1e-12)


if __name__ == "__main__":
    test_short_loop_unroll_gate_on_trip_count()
    test_short_loop_unroll_branchy_and_straightline_value_preserving()
    test_the_canonical_form_keeps_a_short_loop_and_the_cpu_finalize_unrolls_it()
    test_short_loop_unroll_at_most_doubles_the_program()
    test_unrolled_copies_own_their_map_private_transients()
    test_unrolled_species_loop_runs_on_the_gpu()
