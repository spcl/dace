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
class ExpandGetrsPure(ExpandTransformation):
    """
    Naive backend-agnostic expansion of LAPACK GETRS.
    """

    environments = []

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, n=None, **kwargs):
        raise (NotImplementedError)


def check_common_vendor_getrs(node: "Getrs", parent_state, parent_sdfg):
    """Verify in-place ``_rhs_in``/``_rhs_out`` aliasing and contiguous ``_ipiv`` for vendor ``?getrs``."""
    if not blas_helpers.same_memory(node, parent_state, "_rhs_in", "_rhs_out"):
        raise ValueError(f"Getrs {node.label}: _rhs_in and _rhs_out must refer to the same array slice (in-place)")
    ipiv_op = blas_helpers.operand(node, parent_state, parent_sdfg, "_ipiv")
    if len(ipiv_op.shape) != 1 or symbolic.equal(ipiv_op.strides[0], 1) is not True:
        raise NotImplementedError(
            f"Getrs {node.label}: _ipiv has strides {ipiv_op.strides}, and the LAPACK call needs contiguous pivots. "
            "Copy it into an array of its own first."
        )


def prepare_host_getrs(node: "Getrs", parent_state, parent_sdfg):
    """Return ``(lapack_order, lda, ldb)`` for LAPACKE ``?getrs``, refusing unsupported layouts."""
    check_common_vendor_getrs(node, parent_state, parent_sdfg)
    op_a = blas_helpers.operand(node, parent_state, parent_sdfg, "_a")
    op_rhs = blas_helpers.operand(node, parent_state, parent_sdfg, "_rhs_in")
    layout_a = blas_helpers.matrix_layout(op_a)
    if layout_a is None:
        raise NotImplementedError(
            f"Getrs {node.label}: _a has strides {op_a.strides} and must be contiguous along one axis"
        )
    if symbolic.equal(op_rhs.shape[0], op_a.shape[0]) is False:
        raise ValueError(f"Getrs {node.label}: RHS rows {op_rhs.shape[0]} must match A order {op_a.shape[0]}")
    lda = layout_a.leading[0]
    if len(op_rhs.shape) == 1:
        if layout_a.row_major:
            return "LAPACK_ROW_MAJOR", lda, op_rhs.strides[0]
        if symbolic.equal(op_rhs.strides[0], 1) is not True:
            raise NotImplementedError(
                f"Getrs {node.label}: column-major LAPACK needs a contiguous 1-D _rhs_in, got strides {op_rhs.strides}"
            )
        return "LAPACK_COL_MAJOR", lda, op_a.shape[0]
    if layout_a.row_major and symbolic.equal_valued(1, op_rhs.shape[1]):
        return "LAPACK_ROW_MAJOR", lda, op_rhs.strides[0]
    layout_rhs = blas_helpers.matrix_layout(op_rhs)
    if layout_rhs is None or layout_rhs.row_major != layout_a.row_major:
        raise NotImplementedError(
            f"Getrs {node.label}: _a (strides {op_a.strides}) and _rhs_in (strides {op_rhs.strides}) "
            "must share one contiguous matrix layout for LAPACKE."
        )
    order = "LAPACK_ROW_MAJOR" if layout_a.row_major else "LAPACK_COL_MAJOR"
    return order, lda, layout_rhs.leading[0]


def prepare_gpu_getrs(node: "Getrs", parent_state, parent_sdfg):
    """Return ``(rhs_count, lda, ldb)`` for cuSolverDn / hipSolverDn ``?getrs``, refusing unsupported layouts."""
    check_common_vendor_getrs(node, parent_state, parent_sdfg)
    op_a = blas_helpers.operand(node, parent_state, parent_sdfg, "_a")
    op_rhs = blas_helpers.operand(node, parent_state, parent_sdfg, "_rhs_in")
    layout_a = blas_helpers.matrix_layout(op_a)
    if layout_a is None:
        raise NotImplementedError(
            f"Getrs {node.label}: _a has strides {op_a.strides} and must be contiguous along one axis"
        )
    lda = layout_a.leading[0]
    if len(op_rhs.shape) == 1:
        if symbolic.equal(op_rhs.strides[0], 1) is not True:
            raise NotImplementedError(
                f"Getrs {node.label}: GPU solver needs a contiguous 1-D _rhs_in, got strides {op_rhs.strides}. "
                "Copy it into an array of its own first."
            )
        if symbolic.equal(op_rhs.shape[0], op_a.shape[0]) is False:
            raise ValueError(f"Getrs {node.label}: RHS length {op_rhs.shape[0]} must match A order {op_a.shape[0]}")
        return 1, lda, op_rhs.shape[0]
    layout_rhs = blas_helpers.matrix_layout(op_rhs)
    if layout_rhs is None:
        raise NotImplementedError(
            f"Getrs {node.label}: _rhs_in has strides {op_rhs.strides} and must be contiguous along one axis"
        )
    if layout_rhs.row_major:
        # Callers stage column-major data (``Solve`` / ``LUSolve`` transpose B into ``[nrhs, n]``), so the
        # right-hand sides are the descriptor's rows and its columns are the solve's ``n``.
        if symbolic.equal(op_rhs.shape[1], op_a.shape[0]) is False:
            raise ValueError(
                f"Getrs {node.label}: row-major staged _rhs_in columns {op_rhs.shape[1]} must match A order {op_a.shape[0]}"
            )
        return op_rhs.shape[0], lda, layout_rhs.leading[0]
    # Fortran-order ``[n, nrhs]`` buffer is column-major directly.
    if symbolic.equal(op_rhs.shape[0], op_a.shape[0]) is False:
        raise ValueError(
            f"Getrs {node.label}: column-major _rhs_in rows {op_rhs.shape[0]} must match A order {op_a.shape[0]}"
        )
    return op_rhs.shape[1], lda, layout_rhs.leading[0]


@dace.library.expansion
class ExpandGetrsOpenBLAS(ExpandTransformation):
    environments = [blas_environments.openblas.OpenBLAS, blas_environments.openblas.OpenBLASLapack]

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, n=None, **kwargs):
        (desc_a, stride_a, rows_a, cols_a), (desc_rhs, stride_rhs, rows_rhs, cols_rhs), desc_ipiv, desc_res = (
            node.validate(parent_sdfg, parent_state)
        )
        order, stride_a, stride_rhs = prepare_host_getrs(node, parent_state, parent_sdfg)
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
        code = f"_res = LAPACKE_{lapack_dtype}getrs({order}, '{node.trans}', {rows_a}, {cols_rhs}, {cast}_a, {stride_a}, _ipiv, {cast}_rhs_in, {stride_rhs});"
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
        order, stride_a, stride_rhs = prepare_host_getrs(node, parent_state, parent_sdfg)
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
        code = f"_res = LAPACKE_{lapack_dtype}getrs({order}, '{node.trans}', {rows_a}, {cols_rhs}, {cast}_a, {stride_a}, _ipiv, {cast}_rhs_in, {stride_rhs});"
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
        rhs_count, stride_a, stride_rhs = prepare_gpu_getrs(node, parent_state, parent_sdfg)
        dtype = desc_a.dtype.base_type
        veclen = desc_a.dtype.veclen

        func, cuda_type, _ = blas_helpers.cublas_type_metadata(dtype)
        func = func + "getrs"

        n = n or node.n
        if veclen != 1:
            n /= veclen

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
    matrix_connectors = ("_a",)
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
        out_edges = blas_helpers.data_out_edges(self, state)
        if len(out_edges) != 2:
            raise ValueError("Expected exactly two outputs from getrs")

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
        # The factors come from Getrf in their own type; LUSolve and Solve convert above this node
        if desc_a.dtype.base_type != desc_rhs.dtype.base_type:
            raise ValueError(
                f"{self.label}: _a and _rhs_in need one element type, got {desc_a.dtype} and {desc_rhs.dtype}"
            )
        if desc_ipiv.dtype.base_type != dace.dtypes.int32:
            raise ValueError("Pivot input must be an integer array!")

        op_a = blas_helpers.operand(self, state, sdfg, "_a")
        if len(op_a.shape) != 2:
            raise ValueError("Matrix A must be 2-dimensional")
        rows_a, cols_a = op_a.shape
        if symbolic.equal(rows_a, cols_a) is False:
            raise ValueError("Matrix A must be square")
        layout_a = blas_helpers.matrix_layout(op_a)
        if layout_a is None:
            raise ValueError("Matrix A must be contiguous along one dimension")
        stride_a = layout_a.leading[0]

        op_rhs = blas_helpers.operand(self, state, sdfg, "_rhs_in")
        shape_rhs = op_rhs.shape
        if len(shape_rhs) == 1:
            rows_rhs = shape_rhs[0]
            cols_rhs = 1
            stride_rhs = op_rhs.strides[0]
        elif len(shape_rhs) == 2:
            rows_rhs, cols_rhs = shape_rhs
            layout_rhs = blas_helpers.matrix_layout(op_rhs)
            if layout_rhs is None and not symbolic.equal_valued(1, cols_rhs):
                raise ValueError("RHS matrix must be contiguous along one dimension")
            stride_rhs = layout_rhs.leading[0] if layout_rhs is not None else op_rhs.strides[0]
        else:
            raise ValueError("RHS must be 1-dimensional or 2-dimensional")

        return (desc_a, stride_a, rows_a, cols_a), (desc_rhs, stride_rhs, rows_rhs, cols_rhs), desc_ipiv, desc_res
