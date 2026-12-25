# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""LAPACK ``?SYEVD`` / ``?HEEVD`` library node: all eigenvalues and eigenvectors of a symmetric or
Hermitian matrix, by divide and conquer (the driver ``numpy.linalg.eigh`` calls).

In place, like :class:`~dace.libraries.lapack.nodes.potrf.Potrf`: ``_xin`` and ``_xout`` name one
buffer, which holds the matrix on entry and the eigenvectors (as columns) on exit. ``_evals`` receives
the eigenvalues in ascending order and ``_res`` the info code. The CPU expansions read the matrix
row-major (``LAPACK_ROW_MAJOR``) and the GPU solvers column-major, as for the other LAPACK nodes.

A nonzero info code -- an illegal argument, or a tridiagonal eigensolve that did not converge -- is
raised as ``std::runtime_error`` by the expansion itself (``abort()`` in a CPF C unit, which has no
exceptions), so no caller can read eigenvectors that were never computed. On the device that check
costs one stream synchronization.
"""

from typing import Any

from ordered_set import OrderedSet

import dace.library
import dace.properties
import dace.sdfg.nodes
from dace import SDFG, SDFGState, cpf_lowering, dtypes, symbolic
from dace.libraries import hip_dialect
from dace.libraries.blas import blas_helpers
from dace.libraries.blas import environments as blas_environments
from dace.libraries.lapack import block as lapack_block
from dace.libraries.lapack import environments
from dace.libraries.lapack.block import BLOCK_LAPACK, ExpandLapackBlock
from dace.transformation.transformation import ExpandTransformation

#: The eigenvalue type of each vendor matrix type: the real type underneath a complex one.
REAL_CTYPE = {"cuComplex": "float", "cuDoubleComplex": "double"}

#: The eigenvalue DaCe type of each complex matrix type.
REAL_DTYPE = {dtypes.complex64: dtypes.float32, dtypes.complex128: dtypes.float64}


def check_vendor_syevd_operands(node: "Syevd", parent_state: SDFGState, parent_sdfg: SDFG) -> blas_helpers.MatrixLayout:
    """Verify in-place ``_xin``/``_xout`` aliasing, contiguous ``_evals``, and matrix layout for vendor ``?syevd``."""
    if not blas_helpers.same_memory(node, parent_state, "_xin", "_xout"):
        raise ValueError(f"Syevd {node.label}: _xin and _xout must refer to the same array slice (in-place)")
    evals_op = blas_helpers.operand(node, parent_state, parent_sdfg, "_evals")
    if len(evals_op.shape) != 1 or symbolic.equal(evals_op.strides[0], 1) is not True:
        raise NotImplementedError(
            f"Syevd {node.label}: _evals has strides {evals_op.strides}, and the LAPACK call needs contiguous "
            "eigenvalues. Copy it into an array of its own first."
        )
    layout = blas_helpers.matrix_layout(blas_helpers.operand(node, parent_state, parent_sdfg, "_xin"))
    if layout is None:
        raise NotImplementedError(
            f"Syevd {node.label}: _xin must be contiguous along rows or columns for the LAPACK call."
        )
    return layout


def lapack_driver(dtype: dtypes.typeclass) -> str:
    """``syevd`` for a real ``dtype``, ``heevd`` for a complex one."""
    return "heevd" if dtype in (dtypes.complex64, dtypes.complex128) else "syevd"


def info_error(func: str, info: str) -> str:
    """Statement raising a nonzero info code ``info`` of solver call ``func``: a C++ exception, or ``abort()`` in C."""
    if cpf_lowering.standalone_c():
        return f"if ({info} != 0) {{ /* {func} failed */ abort(); }}\n"
    return (
        f'if ({info} != 0) throw std::runtime_error(std::string("{func} failed with info ") + '
        f"std::to_string({info}));\n"
    )


@dace.library.expansion
class ExpandSyevdOpenBLAS(ExpandTransformation):
    environments = [blas_environments.openblas.OpenBLAS, blas_environments.openblas.OpenBLASLapack]

    @staticmethod
    def expansion(node: "Syevd", parent_state: SDFGState, parent_sdfg: SDFG, **kwargs: Any) -> dace.sdfg.nodes.Tasklet:
        dtype, n, lda = node.validate(parent_sdfg, parent_state)
        layout = check_vendor_syevd_operands(node, parent_state, parent_sdfg)
        lapack_dtype = blas_helpers.to_blastype(dtype.type).lower()
        cast = {"c": "(lapack_complex_float*)", "z": "(lapack_complex_double*)"}.get(lapack_dtype, "")
        func = f"LAPACKE_{lapack_dtype}{lapack_driver(dtype)}"
        order = "LAPACK_ROW_MAJOR" if layout.row_major else "LAPACK_COL_MAJOR"
        uplo = "'L'" if node.lower else "'U'"
        code = f"_res = {func}({order}, 'V', {uplo}, {n}, {cast}_xin, {lda}, _evals);\n" + info_error(func, "_res")
        return dace.sdfg.nodes.Tasklet(
            node.name, node.in_connectors, node.out_connectors, code, language=dace.dtypes.Language.CPP
        )


@dace.library.expansion
class ExpandSyevdMKL(ExpandTransformation):
    environments = [blas_environments.intel_mkl.IntelMKL]

    @staticmethod
    def expansion(*args: Any, **kwargs: Any) -> dace.sdfg.nodes.Tasklet:
        return ExpandSyevdOpenBLAS.expansion(*args, **kwargs)


@dace.library.expansion
class ExpandSyevdGPUSolver(ExpandTransformation):
    """Eigendecomposition on a vendor GPU solver, column-major.

    cuSolverDn sizes a workspace through ``*_bufferSize``; hipSOLVER is the same call renamed. The info
    code lands in ``_res``, which the caller keeps in host-accessible memory, and is read once the
    stream has drained.
    """

    environments: list[type] = []

    @classmethod
    def expansion(
        cls, node: "Syevd", parent_state: SDFGState, parent_sdfg: SDFG, **kwargs: Any
    ) -> dace.sdfg.nodes.Tasklet:
        dtype, n, lda = node.validate(parent_sdfg, parent_state)
        check_vendor_syevd_operands(node, parent_state, parent_sdfg)
        letter, ctype, _ = blas_helpers.cublas_type_metadata(dtype)
        func = letter + lapack_driver(dtype)
        matrix = f"{cls.fill_enum(node.lower)}, {n}, ({cls.cast_ctype(ctype)}*)_xin, {lda}"
        code = (
            cls.environments[0].handle_setup_code(node)
            + cls.call(func, ctype, matrix, n)
            + "DACE_GPU_CHECK(gpuStreamSynchronize(__dace_current_stream));\n"
            + info_error(func, "*_res")
        )
        tasklet = dace.sdfg.nodes.Tasklet(
            node.name, node.in_connectors, node.out_connectors, code, language=dace.dtypes.Language.CPP
        )
        tasklet.out_connectors = {
            c: (dtypes.pointer(dtypes.int32) if c == "_res" else t) for c, t in tasklet.out_connectors.items()
        }
        return tasklet

    @classmethod
    def fill_enum(cls, lower: bool) -> str:
        raise NotImplementedError

    @classmethod
    def cast_ctype(cls, ctype: str) -> str:
        return ctype

    @classmethod
    def call(cls, func: str, ctype: str, matrix: str, n: symbolic.SymbolicType) -> str:
        """The solver call on the ``matrix`` arguments (fill mode, order, pointer, leading dimension)."""
        raise NotImplementedError


@dace.library.expansion
class ExpandSyevdCuSolverDn(ExpandSyevdGPUSolver):
    environments = [environments.cusolverdn.cuSolverDn]

    @classmethod
    def fill_enum(cls, lower: bool) -> str:
        return "CUBLAS_FILL_MODE_LOWER" if lower else "CUBLAS_FILL_MODE_UPPER"

    @classmethod
    def call(cls, func: str, ctype: str, matrix: str, n: symbolic.SymbolicType) -> str:
        args = f"__dace_cusolverDn_handle, CUSOLVER_EIG_MODE_VECTOR, {matrix}, ({REAL_CTYPE.get(ctype, ctype)}*)_evals"
        return f"""
            int __dace_workspace_size = 0;
            dace::lapack::CheckCusolverDnError(cusolverDn{func}_bufferSize({args}, &__dace_workspace_size));
            {ctype}* __dace_workspace = static_cast<{ctype}*>(
                __state->cusolverDn_handle.Workspace(0, sizeof({ctype}) * __dace_workspace_size, __dace_current_stream));
            dace::lapack::CheckCusolverDnError(
                cusolverDn{func}({args}, __dace_workspace, __dace_workspace_size, _res));
            """


ExpandSyevdHipSolverDn = hip_dialect.hip_expansion(
    "ExpandSyevdHipSolverDn", ExpandSyevdCuSolverDn, environments.hipsolverdn.hipSolverDn, hip_dialect.SOLVER
)


@dace.library.expansion
class ExpandSyevdBlock(ExpandLapackBlock):
    """In-kernel eigensolve by one thread block: cyclic Jacobi (``block_lapack::syevj``) on a shared copy of the
    matrix, ascending eigenvalues. Real matrices of a literal order only."""

    @classmethod
    def scratch_bytes(cls, node, ops, n):
        return n * n * ops["_xin"].desc.dtype.bytes

    @classmethod
    def body(cls, node, ops, uid):
        n = int(ops["_xin"].shape[0])
        work = f"__syevd_work_{uid}"
        return (
            lapack_block.scratch_code(ops["_xin"].ctype, work, n * n)
            + lapack_block.syevj_code(ops, "_xin", "_evals", "_xout", node.lower, work)
            + lapack_block.info_code(ops, "0")
        )


@dace.library.node
class Syevd(dace.sdfg.nodes.LibraryNode):
    """LAPACK ``?SYEVD`` / ``?HEEVD``, eigenvalues and eigenvectors (``jobz = 'V'``).

    Inputs: ``_xin``. Outputs: ``_xout`` (the eigenvectors, same buffer as ``_xin``), ``_evals``
    (eigenvalues, ascending, of the real type of the matrix), ``_res`` (info).
    """

    #: Its expansions read the operands from the memlet subsets
    operand_subsets = "squeeze"
    matrix_connectors = ("_xin", "_xout")
    implementations = {
        "OpenBLAS": ExpandSyevdOpenBLAS,
        "MKL": ExpandSyevdMKL,
        "cuSolverDn": ExpandSyevdCuSolverDn,
        "hipSolverDn": ExpandSyevdHipSolverDn,
        BLOCK_LAPACK: ExpandSyevdBlock,
    }
    default_implementation = None

    lower = dace.properties.Property(dtype=bool, default=True, desc="Read the lower triangle of the matrix")

    def __init__(self, name: str, lower: bool = True, **kwargs: Any) -> None:
        super().__init__(name, inputs={"_xin"}, outputs=OrderedSet(("_xout", "_evals", "_res")), **kwargs)
        self.lower = lower

    def validate(self, sdfg: SDFG, state: SDFGState) -> tuple[dtypes.typeclass, Any, Any]:
        """:return: ``(dtype, n, lda)`` of the matrix operand."""
        edges = [e for e in state.in_edges(self) if e.dst_conn == "_xin"]
        if len(edges) != 1:
            raise ValueError("syevd expects exactly one _xin input")
        op_xin = blas_helpers.operand(self, state, sdfg, "_xin")
        desc = op_xin.desc
        if len(op_xin.shape) != 2:
            raise ValueError("syevd only supports 2-dimensional matrices")
        n, cols = op_xin.shape
        if symbolic.equal(n, cols) is False:
            raise ValueError("syevd needs a square matrix")
        if desc.dtype.veclen > 1:
            raise NotImplementedError("syevd does not support vector types")
        base_type = desc.dtype.base_type
        out_conns = {e.src_conn for e in state.out_edges(self)}
        if "_xout" in out_conns:
            op_xout = blas_helpers.operand(self, state, sdfg, "_xout")
            if op_xout.desc.dtype.base_type != base_type:
                raise ValueError("syevd _xout must have the same base type as _xin")
            if (
                len(op_xout.shape) != 2
                or symbolic.equal(op_xout.shape[0], n) is False
                or symbolic.equal(op_xout.shape[1], n) is False
            ):
                raise ValueError("syevd _xout must have the same shape as _xin")
        if "_evals" in out_conns:
            op_evals = blas_helpers.operand(self, state, sdfg, "_evals")
            expected_eval_type = REAL_DTYPE.get(base_type, base_type)
            if op_evals.desc.dtype.base_type != expected_eval_type:
                raise ValueError(f"syevd _evals must be {expected_eval_type}, not {op_evals.desc.dtype.base_type}")
            if len(op_evals.shape) != 1 or symbolic.equal(op_evals.shape[0], n) is False:
                raise ValueError("syevd _evals must be a 1-dimensional vector of length n")
        layout = blas_helpers.matrix_layout(op_xin)
        if layout is None:
            raise NotImplementedError("syevd needs a matrix contiguous along rows or columns")
        return base_type, n, layout.leading[0]
