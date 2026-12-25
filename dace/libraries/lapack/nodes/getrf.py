# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
from ordered_set import OrderedSet

import dace.library
import dace.properties
import dace.sdfg.nodes
from dace import dtypes, symbolic
from dace.libraries import hip_dialect
from dace.libraries.blas import blas_helpers
from dace.libraries.blas import environments as blas_environments
from dace.libraries.lapack import block as lapack_block
from dace.libraries.lapack import environments
from dace.libraries.lapack.block import BLOCK_LAPACK, ExpandLapackBlock
from dace.transformation.transformation import ExpandTransformation


@dace.library.expansion
class ExpandGetrfPure(ExpandTransformation):
    """
    Naive backend-agnostic expansion of LAPACK GETRF.
    """

    environments = []

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, n=None, **kwargs):
        raise (NotImplementedError)


def check_vendor_getrf_operands(node: "Getrf", parent_state, parent_sdfg) -> blas_helpers.MatrixLayout:
    """Verify in-place ``_xin``/``_xout`` aliasing, contiguous ``_ipiv``, and matrix layout for vendor ``?getrf``."""
    if not blas_helpers.same_memory(node, parent_state, "_xin", "_xout"):
        raise ValueError(f"Getrf {node.label}: _xin and _xout must refer to the same array slice (in-place)")
    ipiv_op = blas_helpers.operand(node, parent_state, parent_sdfg, "_ipiv")
    if len(ipiv_op.shape) != 1 or symbolic.equal(ipiv_op.strides[0], 1) is not True:
        raise NotImplementedError(
            f"Getrf {node.label}: _ipiv has strides {ipiv_op.strides}, and the LAPACK call needs contiguous pivots. "
            "Copy it into an array of its own first."
        )
    layout = blas_helpers.matrix_layout(blas_helpers.operand(node, parent_state, parent_sdfg, "_xin"))
    if layout is None:
        raise ValueError(f"Getrf {node.label}: matrix must be contiguous along one dimension")
    return layout


@dace.library.expansion
class ExpandGetrfOpenBLAS(ExpandTransformation):
    environments = [blas_environments.openblas.OpenBLAS, blas_environments.openblas.OpenBLASLapack]

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, n=None, **kwargs):
        (desc_x, stride_x, rows_x, cols_x), desc_ipiv, desc_result = node.validate(parent_sdfg, parent_state)
        layout = check_vendor_getrf_operands(node, parent_state, parent_sdfg)
        dtype = desc_x.dtype.base_type
        lapack_dtype = blas_helpers.to_blastype(dtype.type).lower()
        cast = ""
        if lapack_dtype == "c":
            cast = "(lapack_complex_float*)"
        elif lapack_dtype == "z":
            cast = "(lapack_complex_double*)"
        if desc_x.dtype.veclen > 1:
            raise (NotImplementedError)

        n = n or node.n
        order = "LAPACK_ROW_MAJOR" if layout.row_major else "LAPACK_COL_MAJOR"
        code = f"_res = LAPACKE_{lapack_dtype}getrf({order}, {rows_x}, {cols_x}, {cast}_xin, {stride_x}, _ipiv);"
        tasklet = dace.sdfg.nodes.Tasklet(
            node.name, node.in_connectors, node.out_connectors, code, language=dace.dtypes.Language.CPP
        )
        return tasklet


@dace.library.expansion
class ExpandGetrfMKL(ExpandTransformation):
    environments = [blas_environments.intel_mkl.IntelMKL]

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, n=None, **kwargs):
        (desc_x, stride_x, rows_x, cols_x), desc_ipiv, desc_result = node.validate(parent_sdfg, parent_state)
        layout = check_vendor_getrf_operands(node, parent_state, parent_sdfg)
        dtype = desc_x.dtype.base_type
        lapack_dtype = blas_helpers.to_blastype(dtype.type).lower()
        cast = ""
        if lapack_dtype == "c":
            cast = "(MKL_Complex8*)"
        elif lapack_dtype == "z":
            cast = "(MKL_Complex16*)"
        if desc_x.dtype.veclen > 1:
            raise (NotImplementedError)

        n = n or node.n
        order = "LAPACK_ROW_MAJOR" if layout.row_major else "LAPACK_COL_MAJOR"
        code = f"_res = LAPACKE_{lapack_dtype}getrf({order}, {rows_x}, {cols_x}, {cast}_xin, {stride_x}, _ipiv);"
        tasklet = dace.sdfg.nodes.Tasklet(
            node.name, node.in_connectors, node.out_connectors, code, language=dace.dtypes.Language.CPP
        )
        return tasklet


@dace.library.expansion
class ExpandGetrfGPUSolver(ExpandTransformation):
    """LU factorization on a vendor GPU solver.

    cuSolverDn sizes and allocates a workspace first; hipSOLVER is the same call renamed.
    """

    environments = []

    @classmethod
    def expansion(cls, node, parent_state, parent_sdfg, n=None, **kwargs):
        (desc_x, stride_x, rows_x, cols_x), desc_ipiv, desc_result = node.validate(parent_sdfg, parent_state)
        layout = check_vendor_getrf_operands(node, parent_state, parent_sdfg)
        dtype = desc_x.dtype.base_type
        veclen = desc_x.dtype.veclen

        func, cuda_type, _ = blas_helpers.cublas_type_metadata(dtype)
        func = func + "getrf"

        n = n or node.n
        if veclen != 1:
            n /= veclen

        # The solver reads column-major: a row-major buffer holds the transpose of the matrix it factors, so the
        # matrix's rows are the buffer's columns (``LU`` stages a non-square A that way)
        if layout.row_major:
            rows_x, cols_x = cols_x, rows_x
        code = cls.environments[0].handle_setup_code(node) + cls.call(func, cuda_type, rows_x, cols_x, stride_x)

        tasklet = dace.sdfg.nodes.Tasklet(
            node.name, node.in_connectors, node.out_connectors, code, language=dace.dtypes.Language.CPP
        )
        conn = tasklet.out_connectors
        conn = {c: (dtypes.pointer(dace.int32) if c == "_res" else t) for c, t in conn.items()}
        tasklet.out_connectors = conn

        return tasklet


@dace.library.expansion
class ExpandGetrfCuSolverDn(ExpandGetrfGPUSolver):
    environments = [environments.cusolverdn.cuSolverDn]

    @classmethod
    def call(cls, func, ctype, rows, cols, stride) -> str:
        return f"""
                int __dace_workspace_size = 0;
                cusolverDn{func}_bufferSize(
                    __dace_cusolverDn_handle, {rows}, {cols}, ({ctype}*)_xin,
                    {stride}, &__dace_workspace_size);
                {ctype}* __dace_workspace = static_cast<{ctype}*>(
                    __state->cusolverDn_handle.Workspace(0, sizeof({ctype}) * __dace_workspace_size, __dace_current_stream));
                cusolverDn{func}(
                    __dace_cusolverDn_handle, {rows}, {cols}, ({ctype}*)_xin,
                    {stride}, __dace_workspace, _ipiv, _res);
                """


ExpandGetrfHipSolverDn = hip_dialect.hip_expansion(
    "ExpandGetrfHipSolverDn", ExpandGetrfCuSolverDn, environments.hipsolverdn.hipSolverDn, hip_dialect.SOLVER
)


@dace.library.expansion
class ExpandGetrfBlock(ExpandLapackBlock):
    """In-kernel LU with partial pivoting by one thread block (``block_lapack::getrf``)."""

    @classmethod
    def body(cls, node, ops, uid):
        return (
            lapack_block.copy_code(ops, "_xin", "_xout")
            + f"const int __info = dace::block_lapack::getrf({lapack_block.mat(ops, '_xout')}, {lapack_block.order(ops, '_xin')}, "
            + f"{lapack_block.columns(ops, '_xin')}, {lapack_block.pointer('_ipiv', False)}, {lapack_block.cpp(ops['_ipiv'].strides[0])});\n"
            + lapack_block.info_code(ops, "__info")
        )


@dace.library.node
class Getrf(dace.sdfg.nodes.LibraryNode):
    # Global properties
    implementations = {
        "OpenBLAS": ExpandGetrfOpenBLAS,
        "MKL": ExpandGetrfMKL,
        "cuSolverDn": ExpandGetrfCuSolverDn,
        "hipSolverDn": ExpandGetrfHipSolverDn,
        BLOCK_LAPACK: ExpandGetrfBlock,
    }
    default_implementation = None
    matrix_connectors = ("_xin",)

    #: Its expansions read the operands from the memlet subsets
    operand_subsets = "squeeze"

    # Object fields
    n = dace.properties.SymbolicProperty(allow_none=True, default=None, category="Semantics")

    def __init__(self, name, n=None, *args, **kwargs):
        super().__init__(name, *args, inputs={"_xin"}, outputs=OrderedSet(("_xout", "_ipiv", "_res")), **kwargs)

    def validate(self, sdfg, state):
        """
        :return: A three-tuple (x, ipiv, res) of the three data descriptors in the
                 parent SDFG.
        """
        in_edges = blas_helpers.data_in_edges(self, state)
        if len(in_edges) != 1:
            raise ValueError("Expected exactly one input to getrf")
        out_edges = blas_helpers.data_out_edges(self, state)
        if len(out_edges) != 3:
            raise ValueError("Expected exactly three outputs from getrf product")

        desc_xin, desc_xout, desc_ipiv, desc_res = None, None, None, None
        for e in state.in_edges(self):
            if e.dst_conn == "_xin":
                desc_xin = sdfg.arrays[e.data.data]
        for e in state.out_edges(self):
            if e.src_conn == "_xout":
                desc_xout = sdfg.arrays[e.data.data]
            if e.src_conn == "_ipiv":
                desc_ipiv = sdfg.arrays[e.data.data]
            if e.src_conn == "_res":
                desc_res = sdfg.arrays[e.data.data]

        if desc_xin.dtype.base_type != desc_xout.dtype.base_type:
            raise ValueError("Basetype of input and output must be equal!")
        if desc_ipiv.dtype.base_type != dace.dtypes.int32:
            raise ValueError("Pivot output must be an integer array!")

        op_xin = blas_helpers.operand(self, state, sdfg, "_xin")
        if len(op_xin.shape) != 2:
            raise ValueError("getrf only supported on 2-dimensional arrays")
        layout = blas_helpers.matrix_layout(op_xin)
        if layout is None:
            raise ValueError("Matrix must be contiguous along one dimension")
        stride_x = layout.leading[0]
        rows_x, cols_x = op_xin.shape

        return (desc_xin, stride_x, rows_x, cols_x), desc_ipiv, desc_res
