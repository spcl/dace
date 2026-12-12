# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A compaction over a loop nest keeps its mask and rank buffers to the outer levels: an iteration space-long mask
(dbcsr's block pairs, 1e11 of them) does not fit the device."""

import numpy as np
import pytest

import dace
from dace.transformation.passes.canonicalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.canonicalize.idiom_recognition.loop_to_stream_compaction import IDX_PREFIX, MASK_PREFIX
from dace.transformation.passes.canonicalize.pipeline import canonicalize

NA = dace.symbol("NA", dtype=dace.int64)
NB = dace.symbol("NB", dtype=dace.int64)
BS = dace.symbol("BS", dtype=dace.int64)
NR = dace.symbol("NR", dtype=dace.int64)


@dace.program
def gather_pairs(a: dace.float64[NA], b: dace.float64[NB], pi: dace.int64[NA * NB], pj: dace.int64[NA * NB]):
    k = -1
    for i in range(NA):
        for j in range(NB):
            if a[i] > b[j]:
                k = k + 1
                pi[k] = i
                pj[k] = j


@dace.program
def pair_products(
    a_k: dace.int32[NA],
    a_row: dace.int32[NA],
    b_k: dace.int32[NB],
    a_blocks: dace.float64[NA, BS, BS],
    b_blocks: dace.float64[NB, BS, BS],
    C: dace.float64[NR, BS, NB, BS],
):
    for ia in range(NA):
        for ib in range(NB):
            if a_k[ia] == b_k[ib]:
                product = a_blocks[ia] @ b_blocks[ib]
                for bi in range(BS):
                    for bj in range(BS):
                        C[a_row[ia], bi, ib, bj] = C[a_row[ia], bi, ib, bj] + product[bi, bj]


def compaction_buffers(sdfg: dace.SDFG) -> dict[str, tuple]:
    return {
        name: tuple(desc.shape)
        for nested in sdfg.all_sdfgs_recursive()
        for name, desc in nested.arrays.items()
        if name.startswith((MASK_PREFIX, IDX_PREFIX))
    }


def test_a_nest_compaction_buffers_span_the_outer_level_only():
    sdfg = gather_pairs.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    buffers = compaction_buffers(sdfg)
    assert buffers and all(shape == (NA,) for shape in buffers.values()), buffers
    finalize_for_target(sdfg, "cpu", validate=True)
    rng = np.random.default_rng(7)
    for na, nb in ((1, 1), (5, 9), (33, 17)):
        a, b = rng.standard_normal(na), rng.standard_normal(nb)
        pi, pj = np.full(na * nb, -1, np.int64), np.full(na * nb, -1, np.int64)
        sdfg(a=a, b=b, pi=pi, pj=pj, NA=na, NB=nb)
        want_i, want_j = np.nonzero(a[:, None] > b[None, :])
        np.testing.assert_array_equal(pi[: want_i.size], want_i)
        np.testing.assert_array_equal(pj[: want_j.size], want_j)
        assert (pi[want_i.size :] == -1).all() and (pj[want_j.size :] == -1).all()


@pytest.mark.gpu
def test_gpu_gathered_products_compact_over_the_outer_level_only():
    import cupy

    sdfg = pair_products.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu", validate=True)
    buffers = compaction_buffers(sdfg)
    assert buffers and all(shape == (NA,) for shape in buffers.values()), buffers
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu", validate=True)
    rng = np.random.default_rng(11)
    na, nb, bs, nr = 12, 10, 3, 4
    a_k, b_k = rng.integers(0, 3, na).astype(np.int32), rng.integers(0, 3, nb).astype(np.int32)
    a_row = rng.integers(0, nr, na).astype(np.int32)
    a_blocks, b_blocks = rng.standard_normal((na, bs, bs)), rng.standard_normal((nb, bs, bs))
    want = np.zeros((nr, bs, nb, bs))
    for ia in range(na):
        for ib in range(nb):
            if a_k[ia] == b_k[ib]:
                want[a_row[ia], :, ib, :] += a_blocks[ia] @ b_blocks[ib]
    got = cupy.zeros(want.shape)
    args = dict(a_k=a_k, a_row=a_row, b_k=b_k, a_blocks=a_blocks, b_blocks=b_blocks)
    sdfg(**{name: cupy.asarray(value) for name, value in args.items()}, C=got, NA=na, NB=nb, BS=bs, NR=nr)
    np.testing.assert_allclose(cupy.asnumpy(got), want, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    test_a_nest_compaction_buffers_span_the_outer_level_only()
    test_gpu_gathered_products_compact_over_the_outer_level_only()
