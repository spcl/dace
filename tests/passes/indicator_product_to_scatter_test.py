# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``onehot.T @ X`` over a label one-hot matrix lowers to a scatter of the rows of ``X`` by label."""

import numpy as np

import dace
from dace.libraries.blas.nodes.matmul import MatMul
from dace.transformation.passes.canonicalize.finalize import finalize_for_target
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N, D, K = (dace.symbol(name, dace.int64, positive=True) for name in ("N", "D", "K"))


@dace.program
def label_sums(labels: dace.int64[N], X: dace.float64[N, D], out: dace.float64[K, D]):
    ids = np.arange(K)
    onehot = (labels[:, None] == ids[None, :]).astype(np.float64)
    out[:] = onehot.T @ X


@dace.program
def even_label_sums(labels: dace.int64[N], X: dace.float64[N, D], out: dace.float64[K, D]):
    ids = 2 * np.arange(K)
    onehot = (labels[:, None] == ids[None, :]).astype(np.float64)
    out[:] = onehot.T @ X


def products(sdfg: dace.SDFG) -> list:
    return [node for node, owner in sdfg.all_nodes_recursive() if isinstance(node, MatMul)]


def run(program: dace.frontend.python.parser.DaceProgram, ids: np.ndarray) -> tuple[dace.SDFG, np.ndarray, np.ndarray]:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    lowered = products(sdfg)
    finalize_for_target(sdfg, "cpu")
    rng = np.random.default_rng(29)
    # -1 and K select no column: their rows add nothing
    labels = rng.integers(-1, 8, 500).astype(np.int64)
    X = rng.random((500, 7))
    out = np.full((7, 7), np.nan)
    sdfg(labels=labels, X=X, out=out, N=500, D=7, K=7)
    want = (labels[:, None] == ids[None, :]).astype(np.float64).T @ X
    return lowered, out, want


# Reproducer: kmeans' onehot.T @ X read a 5.7M x 100 one-hot matrix the map materialized, 0.28x numba (kmeans, XL
# sweep Lkm1ng 927265)
def test_a_one_hot_product_becomes_a_scatter_by_label():
    lowered, out, want = run(label_sums, np.arange(7))
    assert not lowered, "the one-hot product is still a matrix product"
    np.testing.assert_allclose(out, want, rtol=1e-12)


def test_a_one_hot_against_other_ids_keeps_its_product():
    lowered, out, want = run(even_label_sums, 2 * np.arange(7))
    assert lowered, "ids that are not arange(K) select other columns than the label"
    np.testing.assert_allclose(out, want, rtol=1e-12)


if __name__ == "__main__":
    test_a_one_hot_product_becomes_a_scatter_by_label()
    test_a_one_hot_against_other_ids_keeps_its_product()
