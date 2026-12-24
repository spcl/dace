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

import copy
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
from dace.optionals import required
from dace.subsets import as_range
from dace.transformation.transformation import ExpandTransformation

#: The eigenvalue type of each vendor matrix type: the real type underneath a complex one.
REAL_CTYPE = {"cuComplex": "float", "cuDoubleComplex": "double"}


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
        lapack_dtype = blas_helpers.to_blastype(dtype.type).lower()
        cast = {"c": "(lapack_complex_float*)", "z": "(lapack_complex_double*)"}.get(lapack_dtype, "")
        func = f"LAPACKE_{lapack_dtype}{lapack_driver(dtype)}"
        uplo = "'L'" if node.lower else "'U'"
        code = f"_res = {func}(LAPACK_ROW_MAJOR, 'V', {uplo}, {n}, {cast}_xin, {lda}, _evals);\n" + info_error(
            func, "_res"
        )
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
        subset = copy.deepcopy(edges[0].data.subset)
        dims = as_range(subset).squeeze()
        desc = sdfg.arrays[required(edges[0].data.data)]
        if len(as_range(subset).size()) != 2:
            raise ValueError("syevd only supports 2-dimensional matrices")
        n, cols = as_range(subset).size()
        if symbolic.equal(n, cols) is False:
            raise ValueError("syevd needs a square matrix")
        if desc.dtype.veclen > 1:
            raise NotImplementedError("syevd does not support vector types")
        strides = [blas_helpers.stepped_strides(desc, as_range(edges[0].data.subset))[d] for d in dims]
        if symbolic.equal(strides[1], 1) is not True:
            raise NotImplementedError("syevd needs a unit stride along the matrix rows")
        return desc.dtype.base_type, n, strides[0]
