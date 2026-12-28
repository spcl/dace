# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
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
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.blas.nodes.matmul import MatMul
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize.idiom_recognition.lift_contractions import batch_gathered_products
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu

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


def scaled_products(name: str, wired: str, coefficient=1, kind=Gemm) -> dace.SDFG:
    """``if index[i] >= 0: C[i] = coefficient * wired * (pool[index[i]] @ W)`` with ``wired`` on ``_alpha``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("index", [5], dace.int64)
    sdfg.add_array("pool", [5, 3, 3], dace.float64)
    sdfg.add_array("W", [3, 3], dace.float64)
    sdfg.add_array("C", [5, 3, 3], dace.float64)
    sdfg.add_array("scales", [5], dace.float64)
    sdfg.add_scalar("moving", dace.float64, transient=True)
    sdfg.add_transient("product", [3, 3], dace.float64)
    loop = LoopRegion("loop", "i < 5", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    guard = ConditionalBlock("guard")
    loop.add_node(guard, is_start_block=True)
    branch = ControlFlowRegion("then", sdfg=sdfg)
    guard.add_branch(CodeBlock("index[i] >= 0"), branch)
    bind = branch.add_state("bind", is_start_block=True)
    sdfg.add_symbol("at", dace.int64)
    work = branch.add_state("work")
    branch.add_edge(bind, work, dace.InterstateEdge(assignments={"at": "index[i]"}))
    node = kind("scaled", alpha=dace.symbolic.pystr_to_symbolic(coefficient), beta=0)
    node.add_coefficient_connector("_alpha")
    work.add_edge(work.add_read("pool"), None, node, "_a", dace.Memlet("pool[at, 0:3, 0:3]"))
    work.add_edge(work.add_read("W"), None, node, "_b", dace.Memlet("W[0:3, 0:3]"))
    scale = work.add_access(wired.split("[")[0])
    if scale.data == "moving":
        work.add_nedge(work.add_read("scales"), scale, dace.Memlet("scales[i]"))
    work.add_edge(scale, None, node, "_alpha", dace.Memlet(wired))
    product = work.add_access("product")
    work.add_edge(node, "_c", product, None, dace.Memlet("product[0:3, 0:3]"))
    work.add_nedge(product, work.add_write("C"), dace.Memlet("product[0:3, 0:3] -> [i, 0:3, 0:3]"))
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize(
    "case, wired, coefficient, factor, batched",
    [
        ("shared", "scales[2]", 1, lambda s, i: s[2], True),
        ("shared_times_property", "scales[2]", 3, lambda s, i: 3 * s[2], True),
        ("indexed_by_the_loop", "scales[i]", 1, lambda s, i: s[i], False),
        ("loaded_in_the_loop", "moving[0]", 1, lambda s, i: s[i], False),
        ("property_of_the_loop", "scales[2]", "i + 1", lambda s, i: (i + 1) * s[2], False),
    ],
)
def test_a_wired_coefficient_scales_every_product(case, wired, coefficient, factor, batched):
    sdfg = scaled_products(f"gathered_scaled_{case}", wired, coefficient)
    batch_gathered_products(sdfg, {})
    sdfg.validate()
    assert any(isinstance(n, BatchedMatMul) for n, state in sdfg.all_nodes_recursive()) == batched
    rng = np.random.default_rng(11)
    index = np.array([3, -1, 0, 4, 3], dtype=np.int64)
    pool, W, scales, C = rng.random((5, 3, 3)), rng.random((3, 3)), rng.random(5) + 2.0, np.zeros((5, 3, 3))
    sdfg(index=index, pool=pool, W=W, scales=scales, C=C)
    expected = np.zeros_like(C)
    for i, at in enumerate(index):
        if at >= 0:
            expected[i] = factor(scales, i) * (pool[at] @ W)
    np.testing.assert_allclose(C, expected, rtol=1e-12)


# Reproducer (never remove): a gathered MatMul lost its alpha and its transposes in the batched product
# (canonicalize review argmax-contraction-2)
def test_a_gathered_matmul_keeps_its_coefficient_and_transpose():
    sdfg = scaled_products("gathered_matmul", "scales[2]", coefficient=3, kind=MatMul)
    next(n for n, unused in sdfg.all_nodes_recursive() if isinstance(n, MatMul)).transA = True
    batch_gathered_products(sdfg, {})
    sdfg.validate()
    assert any(isinstance(n, BatchedMatMul) for n, unused in sdfg.all_nodes_recursive())
    rng = np.random.default_rng(11)
    index = np.array([3, -1, 0, 4, 3], dtype=np.int64)
    pool, W, scales, C = rng.random((5, 3, 3)), rng.random((3, 3)), rng.random(5) + 2.0, np.zeros((5, 3, 3))
    sdfg(index=index, pool=pool, W=W, scales=scales, C=C)
    expected = np.zeros_like(C)
    for i, at in enumerate(index):
        if at >= 0:
            expected[i] = 3 * scales[2] * (pool[at].T @ W)
    np.testing.assert_allclose(C, expected, rtol=1e-12)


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
    test_a_gathered_matmul_keeps_its_coefficient_and_transpose()
    test_a_wired_coefficient_scales_every_product("shared", "scales[2]", 1, lambda s, i: s[2], True)
    test_a_wired_coefficient_scales_every_product("shared_times_property", "scales[2]", 3, lambda s, i: 3 * s[2], True)
    test_a_wired_coefficient_scales_every_product("indexed_by_the_loop", "scales[i]", 1, lambda s, i: s[i], False)
    test_a_wired_coefficient_scales_every_product("loaded_in_the_loop", "moving[0]", 1, lambda s, i: s[i], False)
    test_a_wired_coefficient_scales_every_product(
        "property_of_the_loop", "scales[2]", "i + 1", lambda s, i: (i + 1) * s[2], False
    )
