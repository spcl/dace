# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A parallel map whose body holds vector products beside other work is one kernel, not a host loop of BLAS calls."""

import numpy as np
import pytest

import dace
from dace.libraries.blas.nodes.dot import Dot
from dace.libraries.blas.nodes.matmul import MatMul
from dace.transformation.helpers import get_parent_map_and_loop_scopes
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu

N = dace.symbol("N", dtype=dace.int64, positive=True)


@dace.program
def sum_of_row_products(a: dace.float64[N, N], b: dace.float64[N, N], out: dace.float64[1]):
    total = 0.0
    for i in range(N):
        total = total + a[i, :] @ b[i, :] + b[i, :] @ b[i, :]
    out[0] = total


@dace.program
def products_of_slices(a: dace.float64[N, N, N], c: dace.float64[N, N]):
    for r in range(N):
        a[r, :, :] = a[r] @ c


def offloaded(program) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=False, validate_all=False, target="gpu")
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu", validate=False)
    return sdfg


def maps_around(sdfg: dace.SDFG, kinds: tuple[type, ...]) -> list[list[dace.nodes.Map]]:
    """The maps around each library node of ``kinds``."""
    return [
        [s.map for s in get_parent_map_and_loop_scopes(state.sdfg, node, state) if isinstance(s, dace.nodes.MapEntry)]
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, kinds)
    ]


# Reproducer: bdf_newton_krylov issued one cublasDdot per row from a host loop, 195 s at size L
def test_two_dots_per_row_run_in_one_kernel():
    sdfg = offloaded(sum_of_row_products)

    assert not maps_around(sdfg, (MatMul,))
    for maps in maps_around(sdfg, (Dot,)):
        assert any(m.schedule in dace.dtypes.GPU_SCHEDULES for m in maps)
    host = [
        node
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dace.ScheduleType.Sequential
    ]
    assert not [node for node in host if str(node.map.range) == "0:N"]


def test_a_matrix_product_per_slice_stays_a_host_call():
    """The product writes ``N x N`` elements in each of ``N`` iterations: a thread block is too small for it."""
    sdfg = offloaded(products_of_slices)

    products = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.LibraryNode)]
    assert products and {n.implementation for n in products} <= {"cuBLAS", "hipBLAS"}


@pytest.mark.gpu
def test_two_dots_per_row_match_numpy():
    import cupy

    a, b = np.random.default_rng(3).random((2, 300, 300))
    out = cupy.zeros(1)

    offloaded(sum_of_row_products)(a=cupy.asarray(a), b=cupy.asarray(b), out=out, N=300)

    np.testing.assert_allclose(out.get()[0], (a * b + b * b).sum(), rtol=1e-12)


if __name__ == "__main__":
    test_two_dots_per_row_run_in_one_kernel()
    test_a_matrix_product_per_slice_stays_a_host_call()
    test_two_dots_per_row_match_numpy()
