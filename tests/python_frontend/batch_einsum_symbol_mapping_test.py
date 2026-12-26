# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Batch-GEMM symbol mapping keeps only used names (unbatched literal + symbolic)."""

import numpy as np

import dace
from dace.frontend.common.einsum import create_batch_gemm_sdfg, create_einsum_sdfg


def test_unbatched_symbolic_mapping_excludes_batch():
    """Unbatched GEMM maps only its extents, not BATCH or unused strides."""
    M, K, N = (dace.symbol(s, dtype=dace.int64) for s in "MKN")
    sdfg = dace.SDFG("unbatched_symbolic_map")
    for s in "MKN":
        sdfg.add_symbol(s, dace.int64)
    sdfg.add_array("A", (M, K), dace.float64)
    sdfg.add_array("B", (K, N), dace.float64)
    sdfg.add_array("C", (M, N), dace.float64)
    state = sdfg.add_state()
    create_einsum_sdfg(sdfg, state, "ik,kj->ij", "A", "B", output="C")
    node = next(n for s in sdfg.states() for n in s.nodes() if hasattr(n, "symbol_mapping") and n.symbol_mapping)
    assert "BATCH" not in node.symbol_mapping, sorted(node.symbol_mapping)
    assert {"M", "K", "N"} <= set(node.symbol_mapping), sorted(node.symbol_mapping)
    sdfg.validate()


def test_coefficient_symbol_survives_filtering():
    """A symbolic alpha stays mapped even though the nest does not free it yet."""
    M, K, N = (dace.symbol(s, dtype=dace.int64) for s in "MKN")
    alpha = dace.symbol("alpha", dace.float64)
    sdfg = dace.SDFG("coeff_symbol_map")
    for s in "MKN":
        sdfg.add_symbol(s, dace.int64)
    sdfg.add_symbol("alpha", dace.float64)
    sdfg.add_array("A", (M, K), dace.float64)
    sdfg.add_array("B", (K, N), dace.float64)
    sdfg.add_array("C", (M, N), dace.float64)
    state = sdfg.add_state()
    create_einsum_sdfg(sdfg, state, "ik,kj->ij", "A", "B", output="C", alpha=alpha)
    node = next(n for s in sdfg.states() for n in s.nodes() if hasattr(n, "symbol_mapping") and n.symbol_mapping)
    assert "alpha" in node.symbol_mapping, sorted(node.symbol_mapping)
    assert "BATCH" not in node.symbol_mapping, sorted(node.symbol_mapping)


def test_literal_gemm_computes():
    """Original literal dims (30,4,15 from 6,5,4) multiply correctly."""
    strides = {
        "BATCH": 1,
        "M": 30,
        "K": 4,
        "N": 15,
        "sAM": 4,
        "sAK": 1,
        "sAB": 1,
        "sBK": 15,
        "sBN": 1,
        "sBB": 1,
        "sCM": 15,
        "sCN": 1,
        "sCB": 1,
    }
    sdfg = create_batch_gemm_sdfg(dace.float64, strides, 1.0, 0.0)
    sdfg.validate()
    rng = np.random.default_rng(0)
    X, Y = rng.random((30, 4)), rng.random((4, 15))
    Z = np.zeros((30, 15))
    sdfg(X=X, Y=Y, Z=Z, M=30, K=4, N=15)
    assert np.allclose(Z, X @ Y)


def test_batched_symbolic_gemm_computes():
    """Batched GEMM keeps its batch mapping and multiplies correctly."""
    B = dace.symbol("B", dtype=dace.int64)
    strides = {
        "BATCH": B,
        "M": 4,
        "K": 3,
        "N": 5,
        "sAM": 3,
        "sAK": 1,
        "sAB": 12,
        "sBK": 5,
        "sBN": 1,
        "sBB": 15,
        "sCM": 5,
        "sCN": 1,
        "sCB": 20,
    }
    sdfg = create_batch_gemm_sdfg(dace.float64, strides, 1.0, 0.0)
    sdfg.validate()
    rng = np.random.default_rng(1)
    X, Y = rng.random((2, 4, 3)), rng.random((2, 3, 5))
    Z = np.zeros((2, 4, 5))
    sdfg(X=X, Y=Y, Z=Z, B=2, M=4, K=3, N=5)
    assert np.allclose(Z, X @ Y)


if __name__ == "__main__":
    test_unbatched_symbolic_mapping_excludes_batch()
    test_coefficient_symbol_survives_filtering()
    test_literal_gemm_computes()
    test_batched_symbolic_gemm_computes()
