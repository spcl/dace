# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A loop whose iterations all add a multiple of a weight stops at the first zero of a weight that ends in zeros (QE's
exact exchange over bands with occupation zero past the last occupied one), the stop found once by binary search.

Every test makes the skipped iterations visible: the rows of ``x`` past the tail hold NaN, which ``0 * NaN`` would
carry into the output if the loop ran over them."""

import numpy as np

import dace
from dace import symbolic
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize, ingest
from dace.transformation.passes.parallelization.contracts.versioning import (
    LiftDeclaredSymmetric,
    LiftDeclaredTails,
    VersionUnderSymmetricPremises,
    VersionUnderTailPremises,
)

NB = dace.symbol("NB")
L = dace.symbol("L")
R = dace.symbol("R")

TAIL = {
    "occ": [
        symbolic.Premise(
            symbolic.PremiseKind.ZERO_TAIL, symbolic.pystr_to_symbolic(0), symbolic.pystr_to_symbolic("NB - 1")
        )
    ]
}


@dace.program(facts=TAIL)
def weighted_sum(occ: dace.float64[NB], x: dace.float64[NB, L], y: dace.float64[L], out: dace.float64[L]):
    for j in range(NB):
        out[:] = out + occ[j] * (x[j, :] * y)


@dace.program
def weighted_sum_undeclared(occ: dace.float64[NB], x: dace.float64[NB, L], y: dace.float64[L], out: dace.float64[L]):
    for j in range(NB):
        out[:] = out + occ[j] * (x[j, :] * y)


@dace.program(facts={"occ": TAIL["occ"]})
def weighted_rows(occ: dace.float64[R + 2, NB], x: dace.float64[NB, L], y: dace.float64[L], out: dace.float64[L]):
    for j in range(NB):
        out[:] = out + occ[R, j] * (x[j, :] * y)


@dace.program(facts=TAIL)
def weighted_overwrite(occ: dace.float64[NB], x: dace.float64[NB, L], y: dace.float64[L], out: dace.float64[L]):
    for j in range(NB):
        out[:] = occ[j] * (x[j, :] * y)


@dace.program(facts=TAIL)
def weighted_shifted(occ: dace.float64[NB], x: dace.float64[NB, L], y: dace.float64[L], out: dace.float64[L]):
    for j in range(1, NB):
        out[:] = out + occ[j - 1] * (x[j, :] * y)


@dace.program(facts=TAIL)
def offset_weight(occ: dace.float64[NB], x: dace.float64[NB, L], y: dace.float64[L], out: dace.float64[L]):
    for j in range(NB):
        out[:] = out + (occ[j] + 1.0) * (x[j, :] * y)


@dace.program(facts=TAIL)
def weighted_scalar(occ: dace.float64[NB], v: dace.float64[NB], out: dace.float64[1]):
    for j in range(NB):
        out[0] = out[0] + occ[j] * v[j]


@dace.program(facts=TAIL)
def stale_prefix(occ: dace.float64[NB], x: dace.float64[NB, L], y: dace.float64[L], out: dace.float64[L]):
    tmp = np.empty([L], dtype=np.float64)
    for j in range(NB):
        tmp[j] = occ[j] * x[j, 0]
        out[0 : j + 1] = out[0 : j + 1] + tmp[0 : j + 1] * y[0 : j + 1]


@dace.program(facts=TAIL)
def stale_branch(occ: dace.float64[NB], x: dace.float64[NB, L], y: dace.float64[L], out: dace.float64[L]):
    tmp = np.empty([L], dtype=np.float64)
    for j in range(NB):
        if j % 2 == 0:
            tmp[:] = occ[j] * (x[j, :] * y)
        out[:] = out + tmp


TAIL_UNITS = (LiftDeclaredTails, LiftDeclaredSymmetric, VersionUnderTailPremises, VersionUnderSymmetricPremises)


def tail_units(check: bool):
    """The ingest passes that cut a declared zero tail: behind a check, or in place when checks are off."""
    if check:
        return [VersionUnderTailPremises(), VersionUnderSymmetricPremises()]
    return [LiftDeclaredTails(), LiftDeclaredSymmetric()]


def ingested(program, check: bool) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=False)
    for stage, unit in ingest("cpu"):
        if not isinstance(unit, TAIL_UNITS):
            unit.apply_pass(sdfg, {})
    for unit in tail_units(check):
        unit.apply_pass(sdfg, {})
    return sdfg


def cut_loops(sdfg: dace.SDFG) -> list[LoopRegion]:
    return [
        r
        for r in sdfg.all_control_flow_regions(recursive=True)
        if isinstance(r, LoopRegion) and (r.specialization_hint or "").startswith("loop bound from a zero tail")
    ]


def bands(occupied: int, total: int = 6, length: int = 5, seed: int = 0, poison: bool = True):
    """Weights ``occupied`` positive then zero, and rows of ``x`` that are NaN past the tail when ``poison``."""
    rng = np.random.default_rng(seed)
    occ = np.zeros(total)
    occ[:occupied] = np.sort(rng.random(occupied) + 0.1)[::-1]
    x = rng.random((total, length))
    if poison:
        x[occupied:] = np.nan
    return occ, x, rng.random(length)


def reference(occ: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return sum((occ[j] * (x[j] * y) for j in range(len(occ))), np.zeros_like(y))


def run(sdfg: dace.SDFG, occ: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    out = np.zeros_like(y)
    sdfg(occ=occ, x=x, y=y, out=out, NB=len(occ), L=len(y))
    return out


# Reproducer: zero tail loop bound, scifix2-qe-tail
def test_a_trusted_declared_tail_stops_the_loop_at_the_first_zero():
    sdfg = ingested(weighted_sum, check=False)
    loops = cut_loops(sdfg)
    assert len(loops) == 1 and "(declared)" in loops[0].specialization_hint
    occ, x, y = bands(3)
    out = run(sdfg, occ, x, y)
    assert np.isfinite(out).all() and np.allclose(out, reference(occ[:3], x[:3], y))


# Reproducer: zero tail loop bound, scifix2-qe-tail
def test_a_checked_tail_versions_the_loop_on_a_hoisted_count_and_falls_back_on_a_broken_tail():
    sdfg = ingested(weighted_sum, check=True)
    guards = [
        b
        for b in sdfg.all_control_flow_blocks()
        if isinstance(b, ConditionalBlock)
        and b.branches[0][0] is not None
        and "_tail_breaks == 0" in b.branches[0][0].as_string
    ]
    assert len(guards) == 1 and len(cut_loops(sdfg)) == 1
    assert len([s for s in sdfg.states() if s.label.endswith("_tail_breaks_check")]) == 1
    occ, x, y = bands(4, seed=1)
    out = run(sdfg, occ, x, y)
    assert np.isfinite(out).all() and np.allclose(out, reference(occ[:4], x[:4], y))
    # A zero followed by a nonzero fails the check: the original loop runs over the NaN row and returns NaN
    broken, x, y = bands(2, seed=2, poison=False)
    broken[4] = 0.5
    x[1] = np.nan
    assert np.isnan(run(sdfg, broken, x, y)).all()


# Reproducer: zero tail loop bound, scifix2-qe-tail
def test_without_a_declared_tail_the_loop_stays_unwrapped_with_or_without_check():
    for check in (True, False):
        sdfg = ingested(weighted_sum_undeclared, check=True)
        before = sdfg.to_json()
        assert all(unit.apply_pass(sdfg, {}) is None for unit in tail_units(check))
        assert not cut_loops(sdfg) and sdfg.to_json() == before
    occ, x, y = bands(3, seed=3, poison=False)
    assert np.allclose(run(sdfg, occ, x, y), reference(occ, x, y))


# Reproducer: zero tail loop bound, scifix2-qe-tail
def test_a_row_of_a_two_dimensional_weight_is_cut_by_its_own_tail():
    sdfg = ingested(weighted_rows, check=True)
    assert len(cut_loops(sdfg)) == 1
    occ0, x, y = bands(3, seed=4)
    occ1 = np.sort(np.random.default_rng(5).random(len(occ0)) + 0.1)[::-1]
    occ = np.stack([occ1, occ0, occ1])
    out = np.zeros_like(y)
    sdfg(occ=occ, x=x, y=y, out=out, NB=len(occ0), L=len(y), R=1)
    assert np.allclose(out, reference(occ0[:3], x[:3], y))
    # Row 0 has no tail and meets finite rows only
    x = np.random.default_rng(6).random(x.shape)
    out = np.zeros_like(y)
    sdfg(occ=occ, x=x, y=y, out=out, NB=len(occ0), L=len(y), R=0)
    assert np.allclose(out, reference(occ1, x, y))


# Reproducer: zero tail loop bound, scifix2-qe-tail
def test_a_weight_read_at_a_shifted_index_is_found_at_the_shifted_position():
    sdfg = ingested(weighted_shifted, check=False)
    assert len(cut_loops(sdfg)) == 1
    occ, x, y = bands(3, seed=7, poison=False)
    x[4:] = np.nan
    out = run(sdfg, occ, x, y)
    assert np.isfinite(out).all() and np.allclose(out, sum(occ[j - 1] * (x[j] * y) for j in range(1, 4)))


# Reproducer: zero tail loop bound, scifix2-qe-tail (an overwrite of the output is not a no-op at weight zero)
def test_a_loop_that_overwrites_its_output_keeps_every_iteration():
    sdfg = ingested(weighted_overwrite, check=False)
    assert not cut_loops(sdfg)
    occ, x, y = bands(3, seed=8, poison=False)
    assert np.allclose(run(sdfg, occ, x, y), 0.0)


# Reproducer: zero tail loop bound, scifix2-qe-tail (a body that is not zero at weight zero is kept)
def test_a_body_that_is_not_a_multiple_of_the_weight_keeps_every_iteration():
    sdfg = ingested(offset_weight, check=True)
    assert not cut_loops(sdfg)
    occ, x, y = bands(3, seed=9, poison=False)
    assert np.allclose(run(sdfg, occ, x, y), reference(occ + 1.0, x, y))


# Reproducer: zero tail loop bound, scifix2-qe-tail (a leaf loop saves less than its check costs)
def test_a_leaf_loop_is_not_cut():
    assert not cut_loops(ingested(weighted_scalar, check=True))


# Reproducer: zero tail loop bound, scifix2-qe-tail (a partial write of a temporary read in full: the tail iterations
# still add what earlier iterations left in the rest of it)
def test_a_partial_write_of_a_temporary_that_is_read_wider_keeps_every_iteration():
    sdfg = ingested(stale_prefix, check=False)
    assert not cut_loops(sdfg)
    occ, x, y = bands(3, total=6, length=6, seed=12, poison=False)
    tmp, want = np.zeros(6), np.zeros(6)
    for j in range(6):
        tmp[j] = occ[j] * x[j, 0]
        want[: j + 1] += tmp[: j + 1] * y[: j + 1]
    assert np.allclose(run(sdfg, occ, x, y), want)


# Reproducer: zero tail loop bound, scifix2-qe-tail (a write in one branch does not dominate the read: odd iterations
# past the tail still add the temporary an earlier even one left)
def test_a_write_in_one_branch_of_a_temporary_read_after_it_keeps_every_iteration():
    sdfg = ingested(stale_branch, check=False)
    assert not cut_loops(sdfg)
    occ, x, y = bands(3, total=6, length=5, seed=13, poison=False)
    tmp, want = np.zeros(5), np.zeros(5)
    for j in range(6):
        if j % 2 == 0:
            tmp = occ[j] * (x[j] * y)
        want += tmp
    assert np.allclose(run(sdfg, occ, x, y), want)


# Reproducer: zero tail loop bound, scifix2-qe-tail
def test_the_whole_canonicalization_keeps_the_weighted_sum():
    sdfg = weighted_sum.to_sdfg(simplify=False)
    canonicalize(sdfg, target="cpu")
    occ, x, y = bands(3, seed=10)
    out = run(sdfg, occ, x, y)
    assert np.isfinite(out).all() and np.allclose(out, reference(occ[:3], x[:3], y))


if __name__ == "__main__":
    test_a_trusted_declared_tail_stops_the_loop_at_the_first_zero()
    test_a_checked_tail_versions_the_loop_on_a_hoisted_count_and_falls_back_on_a_broken_tail()
    test_without_a_declared_tail_the_loop_stays_unwrapped_with_or_without_check()
    test_a_row_of_a_two_dimensional_weight_is_cut_by_its_own_tail()
    test_a_weight_read_at_a_shifted_index_is_found_at_the_shifted_position()
    test_a_loop_that_overwrites_its_output_keeps_every_iteration()
    test_a_body_that_is_not_a_multiple_of_the_weight_keeps_every_iteration()
    test_a_leaf_loop_is_not_cut()
    test_a_partial_write_of_a_temporary_that_is_read_wider_keeps_every_iteration()
    test_a_write_in_one_branch_of_a_temporary_read_after_it_keeps_every_iteration()
    test_the_whole_canonicalization_keeps_the_weighted_sum()
