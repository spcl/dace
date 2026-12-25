# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A reduction map whose product is folded into the accumulator by a nested SDFG."""

import numpy as np
import pytest

import dace
from dace.transformation.passes.vectorization.config import ISA, VectorizeConfig
from dace.transformation.passes.vectorization.lift_map_reduction import LiftMapReductionToReduce
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

SUM = "lambda a, b: a + b"


def matvec_with_nested_product() -> dace.SDFG:
    """``y[i] = A[i, :] @ x``: every step of the inner map is a nested SDFG that adds into ``y[i]``, through a
    connector describing the whole of ``y``."""
    sdfg = dace.SDFG("matvec_with_nested_product")
    body = dace.SDFG("row")
    product = dace.SDFG("product")
    for owner in (sdfg, body, product):
        owner.add_array("A", ["M", "N"], dace.float64)
        owner.add_array("x", ["N"], dace.float64)
        owner.add_array("y", ["M"], dace.float64)

    inner = product.add_state()
    mult = inner.add_tasklet("mult", {"a", "v"}, {"out"}, "out = a * v")
    inner.add_edge(inner.add_read("A"), None, mult, "a", dace.Memlet("A[i, k]"))
    inner.add_edge(inner.add_read("x"), None, mult, "v", dace.Memlet("x[k]"))
    inner.add_edge(mult, "out", inner.add_write("y"), None, dace.Memlet("y[i]", wcr=SUM))

    init = body.add_state()
    zero = init.add_tasklet("zero", {}, {"out"}, "out = 0.0")
    init.add_edge(zero, "out", init.add_write("y"), None, dace.Memlet("y[i]"))
    fold = body.add_state_after(init)
    entry, exit = fold.add_map("cols", dict(k="0:N"))
    nest = fold.add_nested_sdfg(product, {"A", "x"}, {"y"}, {s: s for s in ("M", "N", "i", "k")})
    for name in ("A", "x"):
        fold.add_memlet_path(
            fold.add_read(name), entry, nest, dst_conn=name, memlet=dace.Memlet.from_array(name, body.arrays[name])
        )
    fold.add_memlet_path(nest, exit, fold.add_write("y"), src_conn="y", memlet=dace.Memlet("y[i]", wcr=SUM))

    state = sdfg.add_state()
    rows, rows_exit = state.add_map("rows", dict(i="0:M"))
    row = state.add_nested_sdfg(body, {"A", "x"}, {"y"}, {s: s for s in ("M", "N", "i")})
    for name in ("A", "x"):
        state.add_memlet_path(
            state.add_read(name), rows, row, dst_conn=name, memlet=dace.Memlet.from_array(name, sdfg.arrays[name])
        )
    state.add_memlet_path(row, rows_exit, state.add_write("y"), src_conn="y", memlet=dace.Memlet("y[0:M]"))
    sdfg.validate()
    return sdfg


def run(sdfg: dace.SDFG) -> None:
    m, n = 5, 29
    rng = np.random.default_rng(0)
    A, x = rng.random((m, n)), rng.random(n)
    y = np.full(m, np.nan)
    sdfg(A=A, x=x, y=y, M=m, N=n)
    np.testing.assert_allclose(y, A @ x, rtol=1e-12)


def test_the_lifted_reduction_gives_the_nested_producer_a_partial():
    """The buffer holds one product per step, so the producer's connector is restated as one element of it."""
    # Reproducer: gmres, "Connector __mm1 ... not the container _red_buf___mm1" in VectorizeCPUMultiDim
    sdfg = matvec_with_nested_product()
    assert LiftMapReductionToReduce().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    run(sdfg)


@pytest.mark.parametrize("isa", [ISA.SCALAR, ISA.AUTO])
def test_vectorized_matvec_with_a_nested_product_matches_numpy(isa):
    sdfg = matvec_with_nested_product()
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=isa)).apply_pass(sdfg, {})
    run(sdfg)
