# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy

from ordered_set import OrderedSet

import dace.library
import dace.properties
import dace.sdfg.nodes
from dace import dtypes
from dace.libraries import hip_dialect
from dace.libraries.blas import blas_helpers
from dace.libraries.blas import environments as blas_environments
from dace.libraries.lapack import block as lapack_block
from dace.libraries.lapack import environments
from dace.libraries.lapack.block import BLOCK_LAPACK, ExpandLapackBlock
from dace.transformation.transformation import ExpandTransformation


@dace.library.expansion
class ExpandGetrsPure(ExpandTransformation):
    """
    Naive backend-agnostic expansion of LAPACK GETRS.
    """

    environments = []

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, n=None, **kwargs):
        raise (NotImplementedError)


@dace.library.expansion
class ExpandGetrsOpenBLAS(ExpandTransformation):
    environments = [blas_environments.openblas.OpenBLAS, blas_environments.openblas.OpenBLASLapack]

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, n=None, **kwargs):
        (desc_a, stride_a, rows_a, cols_a), (desc_rhs, stride_rhs, rows_rhs, cols_rhs), desc_ipiv, desc_res = (
            node.validate(parent_sdfg, parent_state)
        )
        blas_helpers.require_rows(node, parent_state, parent_sdfg, "_a", "_rhs_in", "_ipiv")
        dtype = desc_a.dtype.base_type
        lapack_dtype = blas_helpers.to_blastype(dtype.type).lower()
        cast = ""
        if lapack_dtype == "c":
            cast = "(lapack_complex_float*)"
        elif lapack_dtype == "z":
            cast = "(lapack_complex_double*)"
        if desc_a.dtype.veclen > 1:
            raise (NotImplementedError)

        n = n or node.n
        code = f"_res = LAPACKE_{lapack_dtype}getrs(LAPACK_ROW_MAJOR, '{node.trans}', {rows_a}, {cols_rhs}, {cast}_a, {stride_a}, _ipiv, {cast}_rhs_in, {stride_rhs});"
        tasklet = dace.sdfg.nodes.Tasklet(
            node.name, node.in_connectors, node.out_connectors, code, language=dace.dtypes.Language.CPP
        )
        return tasklet


@dace.library.expansion
class ExpandGetrsMKL(ExpandTransformation):
    environments = [blas_environments.intel_mkl.IntelMKL]

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, n=None, **kwargs):
        (desc_a, stride_a, rows_a, cols_a), (desc_rhs, stride_rhs, rows_rhs, cols_rhs), desc_ipiv, desc_res = (
            node.validate(parent_sdfg, parent_state)
        )
        blas_helpers.require_rows(node, parent_state, parent_sdfg, "_a", "_rhs_in", "_ipiv")
        dtype = desc_a.dtype.base_type
        lapack_dtype = blas_helpers.to_blastype(dtype.type).lower()
        cast = ""
        if lapack_dtype == "c":
            cast = "(MKL_Complex8*)"
        elif lapack_dtype == "z":
            cast = "(MKL_Complex16*)"
        if desc_a.dtype.veclen > 1:
            raise (NotImplementedError)

        n = n or node.n
        code = f"_res = LAPACKE_{lapack_dtype}getrs(LAPACK_ROW_MAJOR, '{node.trans}', {rows_a}, {cols_rhs}, {cast}_a, {stride_a}, _ipiv, {cast}_rhs_in, {stride_rhs});"
        tasklet = dace.sdfg.nodes.Tasklet(
            node.name, node.in_connectors, node.out_connectors, code, language=dace.dtypes.Language.CPP
        )
        return tasklet


@dace.library.expansion
class ExpandGetrsGPUSolver(ExpandTransformation):
    """LU solve on a vendor GPU solver; the two differ only in the vocabulary below."""

    environments = []

    @classmethod
    def expansion(cls, node, parent_state, parent_sdfg, n=None, **kwargs):
        (desc_a, stride_a, rows_a, cols_a), (desc_rhs, stride_rhs, rows_rhs, cols_rhs), desc_ipiv, desc_res = (
            node.validate(parent_sdfg, parent_state)
        )
        dtype = desc_a.dtype.base_type
        veclen = desc_a.dtype.veclen

        func, cuda_type, _ = blas_helpers.cublas_type_metadata(dtype)
        func = func + "getrs"

        n = n or node.n
        if veclen != 1:
            n /= veclen

        # NOTE: In the case where the RHS is only a single vector (1D array),
        # cuSOLVER still expects ldb to be the "number of rows"
        nrhs = rows_rhs
        if len(desc_rhs.shape) == 1:
            stride_rhs = rows_rhs
            rhs_count = 1
        else:
            # Callers stage column-major data (``Solve`` transposes B into ``[nrhs, n]``), so the
            # right-hand sides are the descriptor's ROWS; its columns are the solve's ``n``.
            rhs_count = rows_rhs

        code = cls.environments[0].handle_setup_code(node) + cls.call(
            func, cuda_type, rows_a, rhs_count, stride_a, stride_rhs, node.trans
        )

        tasklet = dace.sdfg.nodes.Tasklet(
            node.name, node.in_connectors, node.out_connectors, code, language=dace.dtypes.Language.CPP
        )
        conn = tasklet.out_connectors
        conn = {c: (dtypes.pointer(dace.int32) if c == "_res" else t) for c, t in conn.items()}
        tasklet.out_connectors = conn

        return tasklet


@dace.library.expansion
class ExpandGetrsCuSolverDn(ExpandGetrsGPUSolver):
    environments = [environments.cusolverdn.cuSolverDn]

    @classmethod
    def call(cls, func, ctype, rows_a, cols_rhs, stride_a, stride_rhs, trans: str = "N") -> str:
        return f"""
                cusolverDn{func}(
                    __dace_cusolverDn_handle, CUBLAS_OP_{trans}, {rows_a}, {cols_rhs},
                    ({ctype}*)_a, {stride_a}, _ipiv, ({ctype}*)_rhs_in, {stride_rhs}, _res);
                """


ExpandGetrsHipSolverDn = hip_dialect.hip_expansion(
    "ExpandGetrsHipSolverDn", ExpandGetrsCuSolverDn, environments.hipsolverdn.hipSolverDn, hip_dialect.SOLVER
)


@dace.library.expansion
class ExpandGetrsBlock(ExpandLapackBlock):
    """In-kernel LU solve by one thread block (``block_lapack::getrs``). Unlike the vendor GPU solvers, which read
    column-major ``[nrhs, n]`` right-hand sides, it reads them ``[n, nrhs]`` as the CPU expansions do."""

    matrix = "_a"

    @classmethod
    def body(cls, node, ops, uid):
        if node.trans != "N":
            raise NotImplementedError(f"{node.label}: the block getrs solves only op(A) = A")
        return (
            lapack_block.copy_code(ops, "_rhs_in", "_rhs_out")
            + f"dace::block_lapack::getrs({lapack_block.mat(ops, '_a', True)}, {lapack_block.order(ops, '_a')}, {lapack_block.pointer('_ipiv', True)}, "
            + f"{lapack_block.cpp(ops['_ipiv'].strides[0])}, {lapack_block.mat(ops, '_rhs_out')}, {lapack_block.columns(ops, '_rhs_in')});\n"
            + lapack_block.info_code(ops, "0")
        )


@dace.library.node
class Getrs(dace.sdfg.nodes.LibraryNode):
    # Global properties
    #: Its expansions read the operands from the memlet subsets
    operand_subsets = "squeeze"
    implementations = {
        "OpenBLAS": ExpandGetrsOpenBLAS,
        "MKL": ExpandGetrsMKL,
        "cuSolverDn": ExpandGetrsCuSolverDn,
        "hipSolverDn": ExpandGetrsHipSolverDn,
        BLOCK_LAPACK: ExpandGetrsBlock,
    }
    default_implementation = None

    # Object fields
    n = dace.properties.SymbolicProperty(allow_none=True, default=None, category="Semantics")
    trans = dace.properties.Property(dtype=str, default="N", category="Semantics", desc="op(A): 'N', 'T' or 'C'")

    def __init__(self, name, n=None, *args, trans: str = "N", **kwargs):
        super().__init__(
            name,
            *args,
            inputs=OrderedSet(("_a", "_rhs_in", "_ipiv")),
            outputs=OrderedSet(("_rhs_out", "_res")),
            **kwargs,
        )
        self.trans = trans

    def validate(self, sdfg, state):
        """
        :return: A four-tuple (a, rhs, ipiv, res) of the data descriptors in the
                 parent SDFG.
        """
        in_edges = blas_helpers.data_in_edges(self, state)
        if len(in_edges) != 3:
            raise ValueError("Expected exactly three inputs to getrs")
        in_memlets = [None] * 2
        for _, _, _, conn, data in in_edges:
            if conn == "_a":
                in_memlets[0] = data
            elif conn == "_rhs_in":
                in_memlets[1] = data
        out_edges = blas_helpers.data_out_edges(self, state)
        if len(out_edges) != 2:
            raise ValueError("Expected exactly two outputs from getrs")
        out_memlets = out_edges[0].data

        # Squeeze input memlets
        squeezed1 = copy.deepcopy(in_memlets[0].subset)
        squeezed1.squeeze()
        squeezed2 = copy.deepcopy(in_memlets[1].subset)
        squeezed2.squeeze()

        desc_a, desc_rhs_in, desc_rhs_out, desc_ipiv, desc_res = None, None, None, None, None
        for e in state.in_edges(self):
            if e.dst_conn == "_a":
                desc_a = sdfg.arrays[e.data.data]
            if e.dst_conn == "_rhs_in":
                desc_rhs_in = sdfg.arrays[e.data.data]
            if e.dst_conn == "_ipiv":
                desc_ipiv = sdfg.arrays[e.data.data]
        for e in state.out_edges(self):
            if e.src_conn == "_res":
                desc_res = sdfg.arrays[e.data.data]
            if e.src_conn == "_rhs_out":
                desc_rhs_out = sdfg.arrays[e.data.data]

        if desc_rhs_in != desc_rhs_out:
            raise ValueError("Input and output must be equal!")
        desc_rhs = desc_rhs_in
        if desc_ipiv.dtype.base_type != dace.dtypes.int32:
            raise ValueError("Pivot input must be an integer array!")

        stride_a = blas_helpers.operand(self, state, sdfg, "_a").strides[0]
        shape_a = squeezed1.size()
        rows_a = shape_a[0]
        cols_a = shape_a[1]

        stride_rhs = blas_helpers.operand(self, state, sdfg, "_rhs_in").strides[0]
        shape_rhs = squeezed2.size()
        rows_rhs = shape_rhs[0]
        if len(shape_rhs) < 2:
            cols_rhs = 1
        else:
            cols_rhs = shape_rhs[1]

        if rows_a != cols_a:
            raise ValueError("Matrix A must be square")

        return (desc_a, stride_a, rows_a, cols_a), (desc_rhs, stride_rhs, rows_rhs, cols_rhs), desc_ipiv, desc_res
