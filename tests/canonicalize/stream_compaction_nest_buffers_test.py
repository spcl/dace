# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A compaction over a loop nest keeps its mask and rank buffers to the outer levels: an iteration space-long mask
(dbcsr's block pairs, 1e11 of them) does not fit the device."""

import numpy as np
import pytest

import dace
from dace.libraries.blas.nodes.batched_matmul import BatchedMatMul
from dace.sdfg.facts_analysis import FactsAnalysis
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.analysis.scopes import UndeterminedSymbolDType
from dace.transformation.passes.canonicalize.idiom_recognition.lift_contractions import batch_gathered_products
from dace.transformation.passes.canonicalize.idiom_recognition.lift_scans import IDX_PREFIX, MASK_PREFIX
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu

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


@dace.program
def backedge_products(
    a_k: dace.int32[NA],
    a_row: dace.int32[NA],
    b_k: dace.int32[NB],
    a_blocks: dace.float64[NA, BS, BS],
    b_blocks: dace.float64[NB, BS, BS],
    C: dace.float64[NR, BS, NB, BS],
):
    x = 7
    for ia in range(NA):
        for ib in range(NB):
            if a_k[ia] == b_k[ib]:
                product = a_blocks[ia] @ b_blocks[ib]
                for bi in range(BS):
                    C[a_row[ia], bi, ib, 0] = C[a_row[ia], bi, ib, 0] + x
                    for bj in range(BS):
                        C[a_row[ia], bi, ib, bj] = C[a_row[ia], bi, ib, bj] + product[bi, bj]
                    x = 0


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


def test_a_backedge_does_not_bind_the_first_execution_of_a_region_start():
    """A start state's implicit parent entry exists beside its internal backedges: cloning must keep that first read
    on its outer value instead of renaming it to an uninitialized clone-local symbol."""
    sdfg = backedge_products.to_sdfg(simplify=True)
    loop = next(
        region
        for region in sdfg.all_control_flow_regions()
        if isinstance(region, LoopRegion) and region.loop_variable == "bi"
    )
    x_edge = next(edge for edge in loop.edges() if "x" in edge.data.assignments)
    old_start = loop.start_block
    (binding_edge,) = loop.out_edges(old_start)
    read_state = binding_edge.dst

    # Put the read at the region start and its rebinding on the internal backedge. The parent edge enters without x.
    loop.add_edge(
        x_edge.dst,
        read_state,
        dace.InterstateEdge(assignments={"x": "0", **binding_edge.data.assignments}),
    )
    loop.remove_node(old_start)
    loop.start_block = loop.node_id(read_state)
    x_edge.data.assignments.pop("x")
    assert FactsAnalysis.starts(loop, read_state)
    assert all("x" not in edge.data.assignments for edge in loop.parent_graph.in_edges(loop))

    before = sdfg.to_json()
    rewritten = batch_gathered_products(sdfg, {})
    assert rewritten is None
    assert sdfg.to_json() == before
    assert not any(isinstance(node, BatchedMatMul) for node, parent_state in sdfg.all_nodes_recursive())


def test_gathered_products_compact_over_the_outer_level_only():
    """The count and the fill copy of the nest each load their own guard scalars, so both compact. Runs on the host."""
    sdfg = pair_products.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu", validate=True)
    buffers = compaction_buffers(sdfg)
    assert buffers and all(shape == (NA,) for shape in buffers.values()), buffers
    rng = np.random.default_rng(11)
    na, nb, bs, nr = 12, 10, 3, 4
    a_k, b_k = rng.integers(0, 3, na).astype(np.int32), rng.integers(0, 3, nb).astype(np.int32)
    a_row = rng.integers(0, nr, na).astype(np.int32)
    a_blocks, b_blocks = rng.standard_normal((na, bs, bs)), rng.standard_normal((nb, bs, bs))
    want, got = np.zeros((nr, bs, nb, bs)), np.zeros((nr, bs, nb, bs))
    for ia, ib in zip(*np.nonzero(a_k[:, None] == b_k[None, :])):
        want[a_row[ia], :, ib, :] += a_blocks[ia] @ b_blocks[ib]
    args = dict(a_k=a_k, a_row=a_row, b_k=b_k, a_blocks=a_blocks, b_blocks=b_blocks)
    sdfg(**args, C=got, NA=na, NB=nb, BS=bs, NR=nr)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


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


def test_a_bound_symbol_declared_nowhere_refuses_rather_than_guessing_int64():
    """A bound symbol no rung declares must refuse with ``UndeterminedSymbolDType`` instead of an int64 guess."""
    sdfg = pair_products.to_sdfg(simplify=True)
    # a_k_index is bound on an interstate inside the gathered nest; dropping its declaration models a
    # scoped symbol nothing can type, the case the int64 fallback used to miscompile silently
    sdfg.remove_symbol("a_k_index")
    with pytest.raises(UndeterminedSymbolDType):
        batch_gathered_products(sdfg, {})


def test_the_count_and_fill_clones_inherit_their_bound_symbols_declared_dtypes():
    """The fresh clone symbols carry the original bound symbols' declared dtype, not a hardcoded one."""
    sdfg = pair_products.to_sdfg(simplify=True)
    original = sdfg.symbols["a_k_index"]
    assert batch_gathered_products(sdfg, {})
    for role in ("count", "fill"):
        assert sdfg.symbols[f"a_k_index_batched_{role}"] == original


if __name__ == "__main__":
    test_a_nest_compaction_buffers_span_the_outer_level_only()
    test_a_backedge_does_not_bind_the_first_execution_of_a_region_start()
    test_a_bound_symbol_declared_nowhere_refuses_rather_than_guessing_int64()
    test_the_count_and_fill_clones_inherit_their_bound_symbols_declared_dtypes()
    test_gathered_products_compact_over_the_outer_level_only()
    test_gpu_gathered_products_compact_over_the_outer_level_only()
