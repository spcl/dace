# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A guarded product of gathered blocks in a loop nest becomes ONE gathered ``BatchedMatMul`` on the GPU target."""

import os

os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")
os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")

import numpy as np
import pytest

import dace
from dace.libraries.blas.nodes.batched_matmul import BATCH_INDEX, BatchedMatMul
from dace.libraries.blas.nodes.matmul import MatMul
from dace.transformation.passes.canonicalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.canonicalize.pipeline import canonicalize

NA, NB, BS, R = (dace.symbol(s) for s in ("NA", "NB", "BS", "R"))


@dace.program
def gathered_block_products(
    a_index: dace.int64[NA, 3],
    b_index: dace.int64[NB, 3],
    a_blocks: dace.float64[NA, BS, BS],
    b_blocks: dace.float64[NB, BS, BS],
    C: dace.float64[R * BS, R * BS],
):
    for ia in range(NA):
        a_bid = a_index[ia, 2]
        if a_bid < 0:
            continue
        a_row = a_index[ia, 0]
        a_k = a_index[ia, 1]
        for ib in range(NB):
            b_bid = b_index[ib, 2]
            if b_bid < 0:
                continue
            b_k = b_index[ib, 0]
            if a_k != b_k:
                continue
            b_col = b_index[ib, 1]
            product = a_blocks[a_bid] @ b_blocks[b_bid]
            for bi in range(BS):
                for bj in range(BS):
                    C[a_row * BS + bi, b_col * BS + bj] += product[bi, bj]


def blocks(seed: int, n: int, r: int, bs: int):
    """Block coordinates ``(row or k, k or col, id)`` with some slots unused (``id`` -1), and their payloads."""
    rng = np.random.default_rng(seed)
    a_index = np.stack([rng.integers(0, r, n), rng.integers(0, r, n), rng.permutation(n)], axis=1)
    b_index = np.stack([rng.integers(0, r, n), rng.integers(0, r, n), rng.permutation(n)], axis=1)
    a_index[rng.random(n) < 0.3, 2] = -1
    b_index[rng.random(n) < 0.3, 2] = -1
    return a_index, b_index, rng.random((n, bs, bs)), rng.random((n, bs, bs))


def reference(a_index, b_index, a_blocks, b_blocks, r, bs):
    C = np.zeros((r * bs, r * bs))
    for row, k, a in a_index:
        for k2, col, b in b_index:
            if a >= 0 and b >= 0 and k == k2:
                C[row * bs : (row + 1) * bs, col * bs : (col + 1) * bs] += a_blocks[a] @ b_blocks[b]
    return C


def batched_sdfg(name: str):
    sdfg = gathered_block_products.to_sdfg(simplify=True)
    sdfg.name = name
    canonicalize(sdfg, target="gpu")
    return sdfg


def test_the_guarded_block_products_become_one_gathered_batched_product():
    """Every product the guard lets through runs in one ``BatchedMatMul`` reading both pools through an index."""
    sdfg = batched_sdfg("gathered_block_products_structure")
    libs = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, (MatMul, BatchedMatMul))]
    assert len(libs) == 1 and isinstance(libs[0], BatchedMatMul), libs
    assert set(BATCH_INDEX.values()) <= set(libs[0].in_connectors)
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    sdfg.validate()


@dace.program
def guard_cleared_by_the_nest(
    flag: dace.int64[NA + 1],
    a_index: dace.int64[NA],
    a_blocks: dace.float64[NA, BS, BS],
    W: dace.float64[BS, BS],
    C: dace.float64[NA * BS, BS],
):
    for ia in range(NA):
        f = flag[ia]
        if f <= 0:
            continue
        a_bid = a_index[ia]
        product = a_blocks[a_bid] @ W
        for bi in range(BS):
            for bj in range(BS):
                C[ia * BS + bi, bj] = product[bi, bj]
        flag[ia + 1] = 0


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_a_guard_the_nest_writes_is_not_batched():
    """The nest clears ``flag[ia + 1]``, so the count and fill copies, which read ``flag`` before any of those
    writes, would select iterations the nest skips."""
    sdfg = guard_cleared_by_the_nest.to_sdfg(simplify=True)
    with pytest.warns(UserWarning, match="MoveIfIntoLoop.*refusing"):
        canonicalize(sdfg, target="gpu")
    libs = [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, BatchedMatMul)]
    assert not libs, libs
    sdfg.validate()
    canonicalize(sdfg, target="gpu")
    libs = [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, BatchedMatMul)]
    assert not libs, libs
    sdfg.validate()


@dace.program
def tail_bound_guard_products(
    a_index: dace.int64[NA, 2],
    a_blocks: dace.float64[NA, BS, BS],
    W: dace.float64[BS, BS],
    C: dace.float64[NA * BS, BS],
):
    k = 0
    for ia in range(NA):
        if k != 0:
            continue
        a_bid = a_index[ia, 0]
        product = a_blocks[a_bid] @ W
        for bi in range(BS):
            for bj in range(BS):
                C[ia * BS + bi, bj] = product[bi, bj]
        k = a_index[ia, 1]


@dace.program
def rebound_rhs_guard_products(
    a_index: dace.int64[NA, 2],
    a_blocks: dace.float64[NA, BS, BS],
    W: dace.float64[BS, BS],
    C: dace.float64[NA * BS, BS],
):
    t = 0
    for ia in range(NA):
        x = t + 1
        if x <= 0:
            continue
        a_bid = a_index[ia, 1]
        product = a_blocks[a_bid] @ W
        for bi in range(BS):
            for bj in range(BS):
                C[ia * BS + bi, bj] = product[bi, bj]
        t = a_index[ia, 0]


@dace.program
def chained_tail_bound_guard_products(
    a_index: dace.int64[NA, 2],
    a_blocks: dace.float64[NA, BS, BS],
    W: dace.float64[BS, BS],
    C: dace.float64[NA * BS, BS],
):
    z = 0
    for ia in range(NA):
        y = z + 1
        x = y + 1
        if x <= 0:
            continue
        a_bid = a_index[ia, 1]
        product = a_blocks[a_bid] @ W
        for bi in range(BS):
            for bj in range(BS):
                C[ia * BS + bi, bj] = product[bi, bj]
        z = a_index[ia, 0]


@dace.program
def chained_dominating_guard_products(
    a_index: dace.int64[NA, 2],
    a_blocks: dace.float64[NA, BS, BS],
    W: dace.float64[BS, BS],
    C: dace.float64[NA * BS, BS],
):
    for ia in range(NA):
        y = a_index[ia, 0]
        x = y + 1
        if x <= 0:
            continue
        a_bid = a_index[ia, 1]
        product = a_blocks[a_bid] @ W
        for bi in range(BS):
            for bj in range(BS):
                C[ia * BS + bi, bj] = product[bi, bj]


@dace.program
def carry_in_guard_products(
    a_index: dace.int64[NA, 2],
    a_blocks: dace.float64[NA, BS, BS],
    W: dace.float64[BS, BS],
    C: dace.float64[NA * BS, BS],
):
    u = 0
    for ia in range(NA):
        a_bid = a_index[ia, 1]
        if a_bid < 0:
            continue
        product = a_blocks[a_bid] @ W
        for bi in range(BS):
            for bj in range(BS):
                C[ia * BS + bi, bj] = product[bi, bj] + u
        u = a_index[ia, 0]


def declined_sdfg(name: str, prog) -> object:
    """The GPU-canonicalized SDFG of ``prog``, asserted not batched and valid."""
    sdfg = prog.to_sdfg(simplify=True)
    sdfg.name = name
    sdfg.validate()
    with pytest.warns(UserWarning, match="MoveIfIntoLoop.*refusing"):
        canonicalize(sdfg, target="gpu")
    libs = [n for n, parent_state in sdfg.all_nodes_recursive() if isinstance(n, BatchedMatMul)]
    assert not libs, libs
    sdfg.validate()
    canonicalize(sdfg, target="gpu")
    libs = [n for n, parent_state in sdfg.all_nodes_recursive() if isinstance(n, BatchedMatMul)]
    assert not libs, libs
    sdfg.validate()
    return sdfg


def check_declined_numerics(name: str, prog, a_index: np.ndarray, rows: list) -> None:
    """Run the declined SDFG on CPU and compare whole rows against the program's own loop."""
    sdfg = declined_sdfg(name, prog)
    rng = np.random.default_rng(7)
    na, bs = a_index.shape[0], 3
    a_blocks, W = rng.random((na, bs, bs)), rng.random((bs, bs))
    C = np.zeros((na * bs, bs))
    sdfg(a_index=a_index, a_blocks=a_blocks, W=W, C=C, NA=na, BS=bs)
    ref = np.zeros((na * bs, bs))
    for ia, row in enumerate(rows):
        if row is not None:
            ref[ia * bs : (ia + 1) * bs] = row(a_blocks, W)
    assert np.allclose(C, ref, rtol=1e-12), (C, ref)


def test_a_tail_bound_guard_is_not_batched_and_keeps_its_numerics():
    """The guard reads ``k`` from the previous iteration; its only in-nest binding sits in the tail."""
    a_index = np.array([[0, 0], [1, 5], [2, 0], [3, 7]], dtype=np.int64)
    rows = [lambda a, w: a[0] @ w, lambda a, w: a[1] @ w, None, None]
    check_declined_numerics("tail_bound_guard", tail_bound_guard_products, a_index, rows)


def test_a_rebound_rhs_guard_is_not_batched_and_keeps_its_numerics():
    """The guard's ``x = t + 1`` reads ``t`` as rebound by the tail assignment, not by a dominating one."""
    a_index = np.array([[2, 0], [0, 1], [1, 2], [3, 3]], dtype=np.int64)
    rows = [lambda a, w, i=i: a[a_index[i, 1]] @ w for i in range(4)]
    check_declined_numerics("rebound_rhs_guard", rebound_rhs_guard_products, a_index, rows)


def test_a_chained_tail_bound_guard_is_not_batched_and_keeps_its_numerics():
    """The guard resolves through ``x = y + 1``, ``y = z + 1`` to a ``z`` only the tail binds."""
    a_index = np.array([[1, 0], [2, 1], [0, 2], [3, 3]], dtype=np.int64)
    rows = [lambda a, w, i=i: a[a_index[i, 1]] @ w for i in range(4)]
    check_declined_numerics("chained_tail_bound_guard", chained_tail_bound_guard_products, a_index, rows)


# Reproducer: ault gate 940285. Early demotion of fresh symbols (2007bb83fe) makes ``u`` a container, so the product,
# which never reads ``u``, batches; the carried ``u`` still reaches each row.
def test_a_carry_in_read_in_the_work_batches_the_product_and_keeps_its_numerics():
    """``u`` is read in the work and assigned only in the tail; the product does not read it."""
    sdfg = carry_in_guard_products.to_sdfg(simplify=True)
    sdfg.name = "carry_in_guard"
    canonicalize(sdfg, target="gpu")
    assert [n for n, parent_state in sdfg.all_nodes_recursive() if isinstance(n, BatchedMatMul)]
    sdfg.validate()
    a_index = np.array([[1, 0], [2, 1], [0, 2], [3, 3]], dtype=np.int64)
    rng = np.random.default_rng(7)
    a_blocks, W = rng.random((4, 3, 3)), rng.random((3, 3))
    C = np.zeros((12, 3))
    sdfg(a_index=a_index, a_blocks=a_blocks, W=W, C=C, NA=4, BS=3)
    ref = np.concatenate([a_blocks[ia] @ W + u for ia, u in enumerate([0, 1, 2, 0])])
    assert np.allclose(C, ref, rtol=1e-12), (C, ref)


def test_chained_dominating_guard_bindings_are_batched():
    """``x = y + 1`` with ``y`` bound dominatingly inlines to the guard and the product is batched."""
    sdfg = chained_dominating_guard_products.to_sdfg(simplify=True)
    sdfg.name = "chained_dominating_guard"
    canonicalize(sdfg, target="gpu")
    libs = [n for n, parent_state in sdfg.all_nodes_recursive() if isinstance(n, (MatMul, BatchedMatMul))]
    assert len(libs) == 1 and isinstance(libs[0], BatchedMatMul), libs
    # Only ``_a`` is gathered here; ``W`` is shared.
    assert BATCH_INDEX["_a"] in libs[0].in_connectors
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    sdfg.validate()


@pytest.mark.gpu
def test_the_gathered_batched_product_matches_numpy():
    """The device run sums each guarded pair's product into its block, as the nest does."""
    import cupy as cp

    sdfg = batched_sdfg("gathered_block_products_gpu")
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    n, r, bs = 24, 4, 5
    a_index, b_index, a_blocks, b_blocks = blocks(0, n, r, bs)
    C = cp.zeros((r * bs, r * bs))
    sdfg(
        a_index=cp.asarray(a_index),
        b_index=cp.asarray(b_index),
        a_blocks=cp.asarray(a_blocks),
        b_blocks=cp.asarray(b_blocks),
        C=C,
        NA=n,
        NB=n,
        BS=bs,
        R=r,
    )
    assert np.allclose(C.get(), reference(a_index, b_index, a_blocks, b_blocks, r, bs), rtol=1e-12)


if __name__ == "__main__":
    test_the_guarded_block_products_become_one_gathered_batched_product()
    test_the_gathered_batched_product_matches_numpy()
    test_a_guard_the_nest_writes_is_not_batched()
    test_a_tail_bound_guard_is_not_batched_and_keeps_its_numerics()
    test_a_rebound_rhs_guard_is_not_batched_and_keeps_its_numerics()
    test_a_chained_tail_bound_guard_is_not_batched_and_keeps_its_numerics()
    test_a_carry_in_read_in_the_work_batches_the_product_and_keeps_its_numerics()
    test_chained_dominating_guard_bindings_are_batched()
