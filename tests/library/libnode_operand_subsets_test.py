# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A library node that reads a slice of an array through its memlet needs no View in front of it.

Each case wires the node to Views of a plane (``X[1, :, :]``) or a strided column (``X[:, 1]``) of a larger array,
runs ``RemoveViews`` and checks that no View is left and that the program computes what the same program with the
Views kept computes.
"""

import copy

import numpy as np
import pytest

import dace
from dace import data
from dace import nodes as nd
from dace.libraries import blas, fft, lapack, sparse, standard
from dace.libraries.linalg.nodes import lu, triangular_solve
from dace.libraries.standard.nodes import scan as scan_module
from dace.transformation.passes.remove_views import RemoveViews

CPY_IN = standard.CopyLibraryNode.INPUT_CONNECTOR_NAME
CPY_OUT = standard.CopyLibraryNode.OUTPUT_CONNECTOR_NAME
FILL_OUT = standard.FillLibraryNode.OUTPUT_CONNECTOR_NAME

N, M, NNZ = 6, 5, 7

#: A CSR matrix of ``M`` rows and ``N`` columns with ``NNZ`` entries: its row pointers and column indices
CSR_ROWS, CSR_COLS = [0, 1, 3, 3, 5, 7], [0, 2, 3, 1, 5, 0, 4]


def einsum(subscripts: str) -> blas.Einsum:
    node = blas.Einsum("op")
    node.einsum_str = subscripts
    node.add_in_connector("_a")
    node.add_in_connector("_b")
    node.add_out_connector("_c")
    return node


#: ``(label, factory, connectors, outputs)``; a connector is ``(shape, backing)``: ``"mat"`` reads the plane ``X[1]`` of
#: a 3-D array, ``"run"`` the elements ``X[1:1 + n]`` of a vector, ``"window"`` the rows ``X[:, 1:1 + n]`` of a 3-D array, ``"block"`` the rows ``X[1:1 + n]`` of a matrix, ``"vec"`` the column ``X[:, 1]`` of a matrix
CASES = {
    "gemm": (
        lambda: blas.Gemm("op"),
        {"_a": ((M, N), "mat"), "_b": ((N, M), "mat"), "_c": ((M, M), "mat")},
        {"_c"},
    ),
    "gemm_unit_row": (
        lambda: blas.Gemm("op"),
        {"_a": ((1, N), "block"), "_b": ((N, M), "mat"), "_c": ((1, M), "block")},
        {"_c"},
    ),
    "batched_matmul": (
        lambda: blas.BatchedMatMul("op"),
        {"_a": ((2, M, N), "window"), "_b": ((2, N, M), "window"), "_c": ((2, M, M), "window")},
        {"_c"},
    ),
    "einsum": (
        lambda: einsum("ij,jk->ik"),
        {"_a": ((M, N), "mat"), "_b": ((N, M), "mat"), "_c": ((M, M), "mat")},
        {"_c"},
    ),
    "einsum_unit_row": (
        lambda: einsum("ij,jk->ik"),
        {"_a": ((1, N), "block"), "_b": ((N, M), "mat"), "_c": ((1, M), "block")},
        {"_c"},
    ),
    "einsum_dot": (
        lambda: einsum("i,i->"),
        {"_a": ((N,), "vec"), "_b": ((N,), "vec"), "_c": ((1,), "vec")},
        {"_c"},
    ),
    "csrmv": (
        lambda: sparse.CSRMV("op"),
        {
            "_a_rows": ((M + 1,), "run"),
            "_a_cols": ((NNZ,), "run"),
            "_a_vals": ((NNZ,), "run"),
            "_b": ((N,), "run"),
            "_c": ((M,), "run"),
        },
        {"_c"},
    ),
    "csrmv_strided": (
        lambda: sparse.CSRMV("op"),
        {
            "_a_rows": ((M + 1,), "run"),
            "_a_cols": ((NNZ,), "run"),
            "_a_vals": ((NNZ,), "run"),
            "_b": ((N,), "vec"),
            "_c": ((M,), "vec"),
        },
        {"_c"},
    ),
    "csrmv_beta": (
        lambda: sparse.CSRMV("op", alpha=2, beta=3),
        {
            "_a_rows": ((M + 1,), "run"),
            "_a_cols": ((NNZ,), "run"),
            "_a_vals": ((NNZ,), "run"),
            "_b": ((N,), "run"),
            "_cin": ((M,), "run"),
            "_c": ((M,), "run"),
        },
        {"_c"},
    ),
    "csrmm": (
        lambda: sparse.CSRMM("op"),
        {
            "_a_rows": ((M + 1,), "run"),
            "_a_cols": ((NNZ,), "run"),
            "_a_vals": ((NNZ,), "run"),
            "_b": ((N, M), "mat"),
            "_c": ((M, M), "mat"),
        },
        {"_c"},
    ),
    "csrmm_beta": (
        lambda: sparse.CSRMM("op", alpha=2, beta=3),
        {
            "_a_rows": ((M + 1,), "run"),
            "_a_cols": ((NNZ,), "run"),
            "_a_vals": ((NNZ,), "run"),
            "_b": ((N, M), "mat"),
            "_cin": ((M, M), "mat"),
            "_c": ((M, M), "mat"),
        },
        {"_c"},
    ),
    "csrmm_transposed": (
        lambda: sparse.CSRMM("op", transB=True),
        {
            "_a_rows": ((M + 1,), "run"),
            "_a_cols": ((NNZ,), "run"),
            "_a_vals": ((NNZ,), "run"),
            "_b": ((M, N), "mat"),
            "_c": ((M, M), "mat"),
        },
        {"_c"},
    ),
    "scan": (
        lambda: standard.Scan("op"),
        {scan_module.INPUT_CONNECTOR_NAME: ((N,), "vec"), scan_module.OUTPUT_CONNECTOR_NAME: ((N,), "vec")},
        {scan_module.OUTPUT_CONNECTOR_NAME},
    ),
    "arg_reduce": (
        lambda: standard.ArgReduce("op"),
        {"_in": ((N,), "vec"), "_out_val": ((1,), "vec"), "_out_idx": ((1,), "vec")},
        {"_out_val", "_out_idx"},
    ),
    "cshift": (
        lambda: standard.CShift("op", dim=1, shift=1),
        {"_x": ((M, N), "block"), "_out": ((M, N), "block")},
        {"_out"},
    ),
    "broadcast": (
        lambda: standard.Broadcast("op", dim=1),
        {"_src": ((N,), "run"), "_dst": ((M, N), "block")},
        {"_dst"},
    ),
    "norm2": (
        lambda: standard.Norm2("op", dim=1),
        {"_x": ((M, N), "block"), "_out": ((N,), "run")},
        {"_out"},
    ),
    "all": (
        lambda: standard.AllNode("op", dim=1),
        {"_mask": ((M, N), "block"), "_out": ((N,), "run")},
        {"_out"},
    ),
    "argmin": (
        lambda: standard.ArgMin("op", dim=1),
        {"_x": ((M, N), "block"), "_idx": ((N,), "run")},
        {"_idx"},
    ),
    "merge": (
        lambda: standard.MergeLibraryNode("op"),
        {
            "_mrg_t": ((M, N), "block"),
            "_mrg_f": ((M, N), "block"),
            "_mrg_mask": ((M, N), "block"),
            "_mrg_out": ((M, N), "block"),
        },
        {"_mrg_out"},
    ),
    "copy": (
        lambda: standard.CopyLibraryNode("op"),
        {CPY_IN: ((M, N), "block"), CPY_OUT: ((M, N), "block")},
        {CPY_OUT},
    ),
    "copy_plane": (
        lambda: standard.CopyLibraryNode("op"),
        {CPY_IN: ((M, N), "mat"), CPY_OUT: ((M, N), "block")},
        {CPY_OUT},
    ),
    "fill": (lambda: standard.FillLibraryNode("op", value=3), {FILL_OUT: ((M, N), "mat")}, {FILL_OUT}),
    "getrf": (
        lambda: lapack.Getrf("op"),
        {
            "_xin": ((N, N), "block"),
            "_xout": ((N, N), "block"),
            "_ipiv": ((N,), "run"),
            "_res": ((1,), "run"),
        },
        {"_xout", "_ipiv", "_res"},
    ),
    "potrf": (
        lambda: lapack.Potrf("op"),
        {"_xin": ((N, N), "block"), "_xout": ((N, N), "block"), "_res": ((1,), "run")},
        {"_xout", "_res"},
    ),
    "syevd": (
        lambda: lapack.Syevd("op"),
        {"_xin": ((N, N), "block"), "_xout": ((N, N), "block"), "_evals": ((N,), "run"), "_res": ((1,), "run")},
        {"_xout", "_evals", "_res"},
    ),
    "getri": (
        lambda: lapack.Getri("op"),
        {"_xin": ((N, N), "block"), "_ipiv": ((N,), "run"), "_xout": ((N, N), "block"), "_res": ((1,), "run")},
        {"_xout", "_res"},
    ),
    "getrs": (
        lambda: lapack.Getrs("op"),
        {
            "_a": ((N, N), "block"),
            "_rhs_in": ((N, M), "block"),
            "_ipiv": ((N,), "run"),
            "_rhs_out": ((N, M), "block"),
            "_res": ((1,), "run"),
        },
        {"_rhs_out", "_res"},
    ),
    "fft": (lambda: fft.FFT("op"), {"_inp": ((M, N), "block"), "_out": ((M, N), "block")}, {"_out"}),
    "lu": (
        lambda: lu.LU("op"),
        {"_a": ((N, N), "block"), "_lu": ((N, N), "block"), "_piv": ((N,), "run")},
        {"_lu", "_piv"},
    ),
    "lu_solve": (
        lambda: lu.LUSolve("op"),
        {"_lu": ((N, N), "block"), "_piv": ((N,), "run"), "_b": ((N, M), "block"), "_x": ((N, M), "block")},
        {"_x"},
    ),
    "triangular_solve": (
        lambda: triangular_solve.TriangularSolve("op"),
        {"_a": ((N, N), "block"), "_b": ((N, M), "block"), "_x": ((N, M), "block")},
        {"_x"},
    ),
    "scal": (lambda: blas.Scal("op", a=2), {"_x": ((N,), "vec"), "_res": ((N,), "vec")}, {"_res"}),
    "axpy": (
        lambda: blas.Axpy("op", a=2, n=N),
        {"_x": ((N,), "vec"), "_y": ((N,), "vec"), "_res": ((N,), "vec")},
        {"_res"},
    ),
    "dot": (
        lambda: blas.Dot("op", n=N),
        {"_x": ((N,), "vec"), "_y": ((N,), "vec"), "_result": ((1,), "vec")},
        {"_result"},
    ),
    "gemv": (
        lambda: blas.Gemv("op"),
        {"_A": ((M, N), "mat"), "_x": ((N,), "vec"), "_y": ((M,), "vec")},
        {"_y"},
    ),
    "ger": (
        lambda: blas.Ger("op", n=N, m=M),
        {"_x": ((M,), "vec"), "_y": ((N,), "vec"), "_A": ((M, N), "mat"), "_res": ((M, N), "mat")},
        {"_res"},
    ),
    "symv": (
        lambda: blas.Symv("op", beta=1),
        {"_A": ((N, N), "mat"), "_x": ((N,), "vec"), "_yin": ((N,), "vec"), "_yout": ((N,), "vec")},
        {"_yout"},
    ),
    "symm": (
        lambda: blas.Symm("op", beta=1),
        {"_A": ((M, M), "mat"), "_B": ((M, N), "mat"), "_Cin": ((M, N), "mat"), "_Cout": ((M, N), "mat")},
        {"_Cout"},
    ),
    "syrk": (
        lambda: blas.Syrk("op", beta=1),
        {"_A": ((M, N), "mat"), "_Cin": ((M, M), "mat"), "_Cout": ((M, M), "mat")},
        {"_Cout"},
    ),
    "syr2k": (
        lambda: blas.Syr2k("op", beta=1),
        {"_A": ((M, N), "mat"), "_B": ((M, N), "mat"), "_Cin": ((M, M), "mat"), "_Cout": ((M, M), "mat")},
        {"_Cout"},
    ),
}


#: The output connectors that write the array of an input connector in place
IN_PLACE = {"_xout": "_xin", "_rhs_out": "_rhs_in"}

#: The backing array of an output that starts from its ``_cin``
BETA_OUTPUT = {"_c": "_cin"}

#: The connectors that are no ``float64``
DTYPES = {
    "_out_idx": dace.int64,
    "_idx": dace.int32,
    "_mask": dace.bool_,
    "_mrg_mask": dace.bool_,
    "_ipiv": dace.int32,
    "_piv": dace.int32,
    "_a_rows": dace.int32,
    "_a_cols": dace.int32,
}

#: The LAPACK cases, whose ``_res`` is the integer status of the routine
#: The cases on complex data
COMPLEX_CASES = {"fft"}
LAPACK_CASES = {"getrf", "potrf", "syevd", "getri", "getrs"}


def build(case: str, implementation: str) -> dace.SDFG:
    factory, connectors, outputs = CASES[case]
    sdfg = dace.SDFG(f"operand_subsets_{case}_{implementation.replace(' ', '_').replace('(', '').replace(')', '')}")
    state = sdfg.add_state()
    node = factory()
    node.implementation = implementation
    state.add_node(node)
    for conn, (shape, kind) in connectors.items():
        if kind == "mat":
            backing, subset = (3, *shape), "1, " + ", ".join(f"0:{n}" for n in shape)
            strides = [int(np.prod(shape[i + 1 :])) for i in range(len(shape))]
        elif kind == "window":
            backing, subset = (shape[0], shape[1] + 2, shape[2]), f"0:{shape[0]}, 1:{1 + shape[1]}, 0:{shape[2]}"
            strides = [(shape[1] + 2) * shape[2], shape[2], 1]
        elif kind == "run":
            backing, subset, strides = (shape[0] + 2,), f"1:{1 + shape[0]}", [1]
        elif kind == "block":
            backing, subset, strides = (shape[0] + 2, shape[1]), f"1:{1 + shape[0]}, 0:{shape[1]}", [shape[1], 1]
        else:
            backing, subset, strides = (shape[0], 2), f"0:{shape[0]}, 1", [2]
        dtype = (
            dace.complex128
            if case in COMPLEX_CASES
            else dace.int32
            if conn == "_res" and case in LAPACK_CASES
            else DTYPES.get(conn, dace.float64)
        )
        in_place = {**IN_PLACE, **(BETA_OUTPUT if "_cin" in connectors else {})}
        array = f"X{in_place.get(conn, conn)}"
        if array not in sdfg.arrays:
            sdfg.add_array(array, backing, dtype)
        sdfg.add_view(f"V{conn}", list(shape), dtype, strides=strides)
        view = state.add_access(f"V{conn}")
        whole = dace.Memlet.from_array(f"V{conn}", sdfg.arrays[f"V{conn}"])
        if conn in outputs:
            state.add_edge(node, conn, view, None, whole)
            state.add_edge(view, "views", state.add_write(array), None, dace.Memlet(f"{array}[{subset}]"))
        else:
            state.add_edge(state.add_read(array), None, view, "views", dace.Memlet(f"{array}[{subset}]"))
            state.add_edge(view, None, node, conn, whole)
    sdfg.validate()
    return sdfg


def view_names(sdfg: dace.SDFG) -> list[str]:
    return [
        n.data
        for n, s in sdfg.all_nodes_recursive()
        if isinstance(n, nd.AccessNode) and isinstance(n.desc(s.sdfg), data.View)
    ]


#: The short circuit of ``AllNode`` reduces a whole rank-1 mask only, which no slice of a matrix is. MKL reads a
#: vector as one run and does not transpose ``B``.
UNSUPPORTED = {("all", "sequential"), ("csrmv_strided", "MKL"), ("csrmm_transposed", "MKL")}


#: The vendor libraries a case needs installed, as the markers the suites select on.
LIBRARY_MARKS = {"MKL": pytest.mark.mkl, "OpenBLAS": pytest.mark.openblas, "FFTW3": pytest.mark.fftw}


def cases() -> list:
    return [
        pytest.param(case, implementation, id=f"{case}-{implementation}", marks=LIBRARY_MARKS.get(implementation, ()))
        for case, spec in CASES.items()
        for implementation in (
            "pure",
            "OpenBLAS",
            "CPU",
            "sequential",
            "reduction",
            "MappedTasklet",
            "MemcpyCPU",
            "FFTW3",
            "specialize",
            "MKL",
        )
        if implementation in spec[0]().implementations and (case, implementation) not in UNSUPPORTED
    ]


# Reproducer: the OpenBLAS LU and LUSolve expansions named their pivot scratch like the connector `_ipiv` of Getrf/Getrs
@pytest.mark.parametrize("case,implementation", cases())
def test_a_node_reads_a_slice_in_place_of_its_view(case, implementation):
    kept = build(case, implementation)
    removed = copy.deepcopy(kept)
    removed.name += "_removed"
    RemoveViews().apply_pass(removed, {})
    assert not view_names(removed)
    assert view_names(kept)
    rng = np.random.default_rng(0)
    args = {name: (2 * rng.random(desc.shape)).astype(desc.dtype.type) for name, desc in kept.arglist().items()}
    # A pivot is a row of the matrix: LAPACK counts from 1 (``_ipiv``), scipy from 0 (``_piv``)
    for pivots, first in (("X_ipiv", 1), ("X_piv", 0)):
        if pivots in args:
            args[pivots] = np.minimum(np.arange(first, len(args[pivots]) + first), N - 1 + first).astype(np.int32)
    # The index arrays of a CSR matrix sit one element into their backing run
    for index, values in (("X_a_rows", CSR_ROWS), ("X_a_cols", CSR_COLS)):
        if index in args:
            args[index][1 : 1 + len(values)] = values
    expected = {k: v.copy() for k, v in args.items()}
    got = {k: v.copy() for k, v in args.items()}
    kept(**expected)
    removed(**got)
    for name in args:
        assert np.allclose(got[name], expected[name], equal_nan=True), name
