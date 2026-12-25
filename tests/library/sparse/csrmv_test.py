# Copyright 2019-2023 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import dace
from dace.libraries.sparse import CSRMV

N = dace.symbol("N")
M = dace.symbol("M")
NNZ = dace.symbol("NNZ")


def make_sdfg(alpha: float, beta: float, implementation: str, dtype) -> dace.SDFG:
    sdfg = dace.SDFG(name=f"CSRMV_{implementation}_{alpha:g}_{beta:g}_{dtype.to_string()}")
    sdfg.add_array("A_val", shape=(NNZ,), dtype=dtype, transient=False)
    sdfg.add_array("A_row", shape=(N + 1,), dtype=dace.int32, transient=False)
    sdfg.add_array("A_col", shape=(NNZ,), dtype=dace.int32, transient=False)
    sdfg.add_array("C", shape=(N,), dtype=dtype, transient=False)
    sdfg.add_array("B", shape=(M,), dtype=dtype, transient=False)

    state = sdfg.add_state("state", is_start_block=True)
    a_row_node = state.add_access("A_row")
    a_col_node = state.add_access("A_col")
    a_val_node = state.add_access("A_val")
    B_node = state.add_access("B")
    C_node = state.add_access("C")

    library_node = CSRMV("csrmv", alpha=alpha, beta=beta)
    library_node.implementation = implementation

    state.add_node(library_node)

    state.add_edge(a_val_node, None, library_node, "_a_vals", dace.Memlet.from_array("A_val", sdfg.arrays["A_val"]))
    state.add_edge(a_row_node, None, library_node, "_a_rows", dace.Memlet.from_array("A_row", sdfg.arrays["A_row"]))
    state.add_edge(a_col_node, None, library_node, "_a_cols", dace.Memlet.from_array("A_col", sdfg.arrays["A_col"]))
    state.add_edge(B_node, None, library_node, "_b", dace.Memlet.from_array("B", sdfg.arrays["B"]))

    state.add_edge(library_node, "_c", C_node, None, dace.Memlet.from_array("C", sdfg.arrays["C"]))

    if beta != 0:
        cin_node = state.add_access("C")
        state.add_edge(cin_node, None, library_node, "_cin", dace.Memlet.from_array("C", sdfg.arrays["C"]))

    sdfg.expand_library_nodes()
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize(
    "alpha, beta, implementation, dtype",
    [
        pytest.param(1.0, 0.0, "pure", dace.float64),
        pytest.param(1.0, 1.0, "pure", dace.float32),
        pytest.param(1.0, 0.0, "pure", dace.float32),
        pytest.param(1.0, 1.0, "pure", dace.float64),
        pytest.param(2.0, 2.0, "pure", dace.float32),
        pytest.param(2.0, 2.0, "pure", dace.float64),
        pytest.param(1.0, 0.0, "MKL", dace.float32, marks=pytest.mark.mkl),
        pytest.param(1.0, 0.0, "MKL", dace.float64, marks=pytest.mark.mkl),
        pytest.param(1.0, 1.0, "MKL", dace.float32, marks=pytest.mark.mkl),
        pytest.param(1.0, 1.0, "MKL", dace.float64, marks=pytest.mark.mkl),
        pytest.param(2.0, 1.0, "MKL", dace.float32, marks=pytest.mark.mkl),
        pytest.param(2.0, 1.0, "MKL", dace.float64, marks=pytest.mark.mkl),
        pytest.param(1.0, 0.0, "MKL", dace.complex128, marks=pytest.mark.mkl),
        pytest.param(2.0, 1.0, "MKL", dace.complex64, marks=pytest.mark.mkl),
        pytest.param(1.0, 0.0, "cuSPARSE", dace.float32, marks=pytest.mark.gpu),
        pytest.param(1.0, 0.0, "cuSPARSE", dace.float64, marks=pytest.mark.gpu),
        pytest.param(1.0, 1.0, "cuSPARSE", dace.float32, marks=pytest.mark.gpu),
        pytest.param(1.0, 1.0, "cuSPARSE", dace.float64, marks=pytest.mark.gpu),
        pytest.param(2.0, 1.0, "cuSPARSE", dace.float32, marks=pytest.mark.gpu),
        pytest.param(2.0, 1.0, "cuSPARSE", dace.float64, marks=pytest.mark.gpu),
    ],
)
def test_csrmv(alpha, beta, implementation, dtype):
    sdfg = make_sdfg(alpha, beta, implementation, dtype)

    n = 16
    m = 8

    A = np.random.random((n, m)).astype(dtype.as_numpy_dtype())
    B = np.random.random(m).astype(dtype.as_numpy_dtype())
    C = np.random.random(n).astype(dtype.as_numpy_dtype())
    C_ = copy.deepcopy(C)

    A_csr = csr_matrix(A)
    nnz = A_csr.nnz
    A_val = np.copy(A_csr.data)
    A_row = np.copy(A_csr.indptr)
    A_col = np.copy(A_csr.indices)

    sdfg.compile()

    sdfg(A_row=A_row, A_val=A_val, A_col=A_col, B=B, C=C, N=n, M=m, NNZ=nnz)

    ref = alpha * (A_csr @ B) + beta * C_

    assert np.allclose(ref, C)


if __name__ == "__main__":
    # make_sdfg(1.0, 0.0, "cuSPARSE", dace.float32).view()
    test_csrmv(1.0, 0.0, "pure", dace.float64)
    test_csrmv(1.0, 1.0, "pure", dace.float32)
    test_csrmv(1.0, 1.0, "pure", dace.float64)
    test_csrmv(2.0, 2.0, "pure", dace.float32)
    test_csrmv(2.0, 2.0, "pure", dace.float64)
    test_csrmv(1.0, 0.0, "pure", dace.float32)
    test_csrmv(1.0, 0.0, "MKL", dace.float32)
    test_csrmv(1.0, 0.0, "MKL", dace.float64)
    test_csrmv(1.0, 1.0, "MKL", dace.float32)
    test_csrmv(1.0, 1.0, "MKL", dace.float64)
    test_csrmv(2.0, 2.0, "MKL", dace.float32)
    test_csrmv(2.0, 2.0, "MKL", dace.float64)
    test_csrmv(1.0, 0.0, "cuSPARSE", dace.float32)
    test_csrmv(1.0, 0.0, "cuSPARSE", dace.float64)
    test_csrmv(1.0, 1.0, "cuSPARSE", dace.float32)
    test_csrmv(1.0, 1.0, "cuSPARSE", dace.float64)
    test_csrmv(2.0, 2.0, "cuSPARSE", dace.float32)
    test_csrmv(2.0, 2.0, "cuSPARSE", dace.float64)
