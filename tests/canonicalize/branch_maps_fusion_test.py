# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Maps under map-invariant branches fuse with the producer before them: the branches move into the maps first, so
the producer's level-sized temporaries become per-element values (velocity_tendencies' ``ldeepatmo`` and
``ddt_vn_cor_associated`` arms)."""

import itertools

import numpy as np
import pytest

import dace
from dace.transformation.passes.canonicalize.pipeline import canonicalize

NB, K, NP = (dace.symbol(name) for name in ("NB", "K", "NP"))


@dace.program
def tendency_arms(
    a: dace.float64[NB, K, NP],
    b: dace.float64[NB, K, NP],
    apc: dace.float64[NB, K, NP],
    cor: dace.float64[NB, K, NP],
    deep: dace.int64,
    cor_associated: dace.int64,
):
    for jk in range(K):
        zv1 = a[:, jk, :] * 2.0
        clin = a[:, jk, :] + b[:, jk, :]
        if deep == 0:
            apc[:, jk, :] = zv1 + clin
            if cor_associated != 0:
                cor[:, jk, :] = zv1 * b[:, jk, :]
        else:
            apc[:, jk, :] = zv1 - clin
            if cor_associated != 0:
                cor[:, jk, :] = clin * b[:, jk, :]


def reference(a, b, apc, cor, deep, cor_associated):
    zv1, clin = a * 2.0, a + b
    apc[:] = zv1 + clin if deep == 0 else zv1 - clin
    if cor_associated:
        cor[:] = zv1 * b if deep == 0 else clin * b


@pytest.mark.parametrize("deep, cor_associated", list(itertools.product((0, 1), (0, 1))))
def test_branch_arms_fuse_with_their_producer(deep: int, cor_associated: int):
    """Reproducer: the arms' maps stayed apart from the producer of ``zv1`` and ``clin``, which kept one
    level-sized temporary each."""
    sdfg = tendency_arms.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    level_sized = [
        name
        for sd in sdfg.all_sdfgs_recursive()
        for name, desc in sd.arrays.items()
        if desc.transient and NP in desc.free_symbols
    ]
    assert not level_sized, level_sized
    rng = np.random.default_rng(deep * 2 + cor_associated)
    a, b = rng.random((2, 3, 5)), rng.random((2, 3, 5))
    apc, cor = np.zeros((2, 3, 5)), np.full((2, 3, 5), -1.0)
    ref_apc, ref_cor = apc.copy(), cor.copy()
    reference(a, b, ref_apc, ref_cor, deep, cor_associated)
    sdfg(a=a, b=b, apc=apc, cor=cor, deep=deep, cor_associated=cor_associated, NB=2, K=3, NP=5)
    assert np.allclose(apc, ref_apc) and np.allclose(cor, ref_cor)


@dace.program
def nested_arm_alone(
    a: dace.float64[NB, K, NP],
    b: dace.float64[NB, K, NP],
    apc: dace.float64[NB, K, NP],
    deep: dace.int64,
    cor_associated: dace.int64,
):
    for jk in range(K):
        zv1 = a[:, jk, :] * 2.0
        clin = a[:, jk, :] + b[:, jk, :]
        if deep == 0:
            if cor_associated != 0:
                apc[:, jk, :] = zv1 * clin
            else:
                apc[:, jk, :] = zv1 + clin
        else:
            apc[:, jk, :] = zv1 - clin


@pytest.mark.parametrize("deep, cor_associated", list(itertools.product((0, 1), (0, 1))))
def test_a_conditional_alone_in_its_branch_fuses_with_the_producer_beside_the_outer_one(deep: int, cor_associated: int):
    """Reproducer (velocity_tendencies): ``if cor_associated`` is the whole ``deep == 0`` branch, so no map sat beside
    it; it stayed a conditional, the outer one with it, and on the GPU each level launched every arm apart."""
    sdfg = nested_arm_alone.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    level_sized = [
        name
        for sd in sdfg.all_sdfgs_recursive()
        for name, desc in sd.arrays.items()
        if desc.transient and NP in desc.free_symbols
    ]
    assert not level_sized, level_sized
    rng = np.random.default_rng(10 + deep * 2 + cor_associated)
    a, b = rng.random((2, 3, 5)), rng.random((2, 3, 5))
    apc = np.zeros((2, 3, 5))
    zv1, clin = a * 2.0, a + b
    ref = (zv1 * clin if cor_associated else zv1 + clin) if deep == 0 else zv1 - clin
    sdfg(a=a, b=b, apc=apc, deep=deep, cor_associated=cor_associated, NB=2, K=3, NP=5)
    assert np.allclose(apc, ref)


@dace.program
def arm_writes_its_flag(a: dace.float64[K, NP], flag: dace.float64[NP], out: dace.float64[K, NP]):
    for jk in range(K):
        if flag[0] > 0.5:
            flag[:] = a[jk, :]
            out[jk, :] = flag * 2.0


def test_a_branch_writing_what_its_condition_reads_stays_a_conditional():
    """Each map would re-read the flag the branch wrote before it: refused, the conditional stays whole."""
    sdfg = arm_writes_its_flag.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    a = np.random.default_rng(3).random((4, 5))
    flag, out = np.ones(5), np.zeros((4, 5))
    ref_flag, ref_out = flag.copy(), out.copy()
    for jk in range(4):
        if ref_flag[0] > 0.5:
            ref_flag[:] = a[jk]
            ref_out[jk] = ref_flag * 2.0
    sdfg(a=a, flag=flag, out=out, K=4, NP=5)
    assert np.allclose(out, ref_out) and np.allclose(flag, ref_flag)


if __name__ == "__main__":
    test_a_branch_writing_what_its_condition_reads_stays_a_conditional()
    for deep, cor_associated in itertools.product((0, 1), (0, 1)):
        test_branch_arms_fuse_with_their_producer(deep, cor_associated)
        test_a_conditional_alone_in_its_branch_fuses_with_the_producer_beside_the_outer_one(deep, cor_associated)
