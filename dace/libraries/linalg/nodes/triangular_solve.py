# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``TriangularSolve``: ``op(A) x = b`` for a triangular ``A``, as ``scipy.linalg.solve_triangular`` defines it.

``A`` is ``n x n``; ``b`` and ``x`` are a vector of ``n`` or an ``n x k`` matrix (``k`` right-hand sides). ``op`` is
``A`` (``trans=0``), ``A^T`` (1) or ``A^H`` (2); ``lower`` names the triangle of ``A`` that is read, and
``unit_diagonal`` takes its diagonal as ones. Indices are numpy's: a row-major operand is not read transposed.

The library expansions call ``?trsm`` (CBLAS: ``?trsv`` for a vector), a vector on the device as a one-column
matrix:

* CBLAS takes the layout (``CblasRowMajor`` / ``CblasColMajor``) and solves on the left as asked.
* cuBLAS and hipBLAS read column-major, where a row-major ``A`` is ``A^T`` and a row-major ``x`` is ``x^T``. The
  solve ``op(A) x = b`` is then ``x^T op(A)^T = b^T``: a solve on the RIGHT of the stored matrix with the other
  triangle and the same ``trans`` (``op(A)^T`` of the stored ``A^T`` is ``op`` itself), no copy of either operand.
"""

import numpy as np

import dace
import dace.library
import dace.properties
import dace.sdfg.nodes
from dace import SDFG, SDFGState, dtypes
from dace.codegen.common import sym2cpp
from dace.libraries import hip_dialect
from dace.libraries.blas import blas_helpers
from dace.libraries.blas import environments as blas_environments
from dace.libraries.lapack import block as lapack_block
from dace.libraries.lapack.block import BLOCK_LAPACK, ExpandLapackBlock
from dace.libraries.linalg.nodes.solve import restride
from dace.transformation.transformation import ExpandTransformation

#: ``trans`` -> the BLAS operation letter.
OPERATION = {0: "N", 1: "T", 2: "C"}


class Operands:
    """The squeezed operands of a ``TriangularSolve``: ``(desc, shape, strides)`` of ``_a``, ``_b`` and ``_x``."""

    def __init__(self, node: "TriangularSolve", state: SDFGState, sdfg: SDFG):
        self.a = blas_helpers.operand(node, state, sdfg, "_a")
        self.b = blas_helpers.operand(node, state, sdfg, "_b")
        self.x = blas_helpers.operand(node, state, sdfg, "_x")
        #: Right-hand sides: 1 for a vector
        self.columns = self.x.shape[1] if len(self.x.shape) == 2 else 1


@dace.library.expansion
class ExpandTriangularSolvePure(ExpandTransformation):
    """Forward or back substitution as loops: correct, not fast."""

    environments = []

    @staticmethod
    def expansion(node: "TriangularSolve", state: SDFGState, sdfg: SDFG, **kwargs) -> SDFG:
        ops = Operands(node, state, sdfg)
        dtype = ops.a.desc.dtype
        n, columns = ops.a.shape[0], ops.columns
        lower = node.lower != (node.trans != 0)  # the triangle of op(A)
        transposed, conjugated, unit = node.trans != 0, node.trans == 2, node.unit_diagonal

        @dace.program
        def substitute(_a: dtype[n, n], _b: dtype[n, columns], _x: dtype[n, columns]):
            # op(A), so the steps below read one triangle the same way for every flag
            m = dace.define_local([n, n], dtype)
            for r, c in dace.map[0:n, 0:n]:
                value = _a[c, r] if transposed else _a[r, c]
                m[r, c] = np.conj(value) if conjugated else value
            _x[:] = _b[:]
            if lower:
                for i in range(n):
                    for c in dace.map[0:columns]:
                        total = _x[i, c]
                        for t in range(i):
                            total = total - m[i, t] * _x[t, c]
                        _x[i, c] = total if unit else total / m[i, i]
            else:
                for step in range(n):
                    for c in dace.map[0:columns]:
                        total = _x[n - 1 - step, c]
                        for t in range(n - step, n):
                            total = total - m[n - 1 - step, t] * _x[t, c]
                        _x[n - 1 - step, c] = total if unit else total / m[n - 1 - step, n - 1 - step]

        nsdfg = substitute.to_sdfg(simplify=True)
        rhs_shape = [n, columns]
        restride(
            nsdfg,
            (
                ("_a", ops.a.shape, ops.a.strides),
                ("_b", rhs_shape, matrix_strides(ops.b)),
                ("_x", rhs_shape, matrix_strides(ops.x)),
            ),
            dtype,
        )
        return nsdfg


def matrix_strides(op: blas_helpers.Operand) -> list:
    """The strides of ``op`` read as a matrix: a vector is one column, its leading dimension its stride."""
    return list(op.strides) if len(op.shape) == 2 else [op.strides[0], 1]


def trsm_scalars(dtype: dtypes.typeclass) -> tuple[str, str, str]:
    """``(BLAS letter, C type, one)`` of ``dtype``; complex ``one`` is a two-element array the call takes by address."""
    letter = blas_helpers.to_blastype(dtype.type).lower()
    ctype = {"s": "float", "d": "double", "c": "float", "z": "double"}[letter]
    return letter, ctype, "{1, 0}" if letter in "cz" else "1"


def trsm_unsupported(node, state, sdfg, library: str) -> str | None:
    """Why ``library``'s ``?trsm`` cannot solve ``node``, or None: a type without routines, or operands in no common
    row- or column-major layout."""
    ops = Operands(node, state, sdfg)
    dtype = ops.a.desc.dtype
    if dtype.base_type not in (dace.float32, dace.float64, dace.complex64, dace.complex128):
        return f"{library} has no triangular solve for {dtype}"
    n, columns = ops.a.shape[0], ops.columns
    if blas_helpers.matrix_layout(ops.a, blas_helpers.Operand(ops.x.desc, [n, columns], matrix_strides(ops.x))) is None:
        return f"{library} needs the matrices in one row- or column-major layout"
    return None


@dace.library.expansion
class ExpandTriangularSolveOpenBLAS(ExpandTransformation):
    """``cblas_?trsv`` (one right-hand side) or ``cblas_?trsm`` on ``x`` after ``x = b``: the layout from the strides,
    the solve on the left."""

    environments = [blas_environments.openblas.OpenBLAS]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        return trsm_unsupported(node, state, sdfg, "cblas")

    @staticmethod
    def expansion(node: "TriangularSolve", state: SDFGState, sdfg: SDFG, **kwargs):
        ExpandTriangularSolveOpenBLAS.require_supported(node, state, sdfg)
        ops = Operands(node, state, sdfg)
        dtype = ops.a.desc.dtype
        n, columns = ops.a.shape[0], ops.columns
        layout = blas_helpers.matrix_layout(
            ops.a, blas_helpers.Operand(ops.x.desc, [n, columns], matrix_strides(ops.x))
        )
        letter, ctype, one = trsm_scalars(dtype)
        order = "CblasRowMajor" if layout.row_major else "CblasColMajor"
        uplo = "CblasLower" if node.lower else "CblasUpper"
        trans = {0: "CblasNoTrans", 1: "CblasTrans", 2: "CblasConjTrans"}[node.trans]
        diag = "CblasUnit" if node.unit_diagonal else "CblasNonUnit"
        lda, ldx = (sym2cpp(s) for s in layout.leading)
        scalar = f"const {ctype} __one[] = {one};\n" if letter in "cz" else ""
        alpha = "__one" if letter in "cz" else "1"
        if len(ops.x.shape) == 1:
            # One right-hand side: the vector solve, ``x`` at its own stride
            call = f"cblas_{letter}trsv({order}, {uplo}, {trans}, {diag}, {sym2cpp(n)}, _a, {lda}, _x, {sym2cpp(ops.x.strides[0])});"
            scalar = ""
        else:
            call = (
                f"cblas_{letter}trsm({order}, CblasLeft, {uplo}, {trans}, {diag}, {sym2cpp(n)}, {sym2cpp(columns)}, "
                f"{alpha}, _a, {lda}, _x, {ldx});"
            )
        code = copy_code(ops, n, columns) + scalar + call
        return dace.sdfg.nodes.Tasklet(
            node.name, node.in_connectors, node.out_connectors, code, language=dace.dtypes.Language.CPP
        )


def copy_code(ops: Operands, n, columns) -> str:
    """``x = b`` element by element (their strides may differ), skipped when they are one buffer."""
    b_strides, x_strides = matrix_strides(ops.b), matrix_strides(ops.x)
    b_at = f"__trs_r * {sym2cpp(b_strides[0])} + __trs_c * {sym2cpp(b_strides[1])}"
    x_at = f"__trs_r * {sym2cpp(x_strides[0])} + __trs_c * {sym2cpp(x_strides[1])}"
    return (
        f"if ((const void *)_x != (const void *)_b) {{\n"
        f"    for (long long __trs_r = 0; __trs_r < {sym2cpp(n)}; ++__trs_r)\n"
        f"        for (long long __trs_c = 0; __trs_c < {sym2cpp(columns)}; ++__trs_c) _x[{x_at}] = _b[{b_at}];\n"
        "}\n"
    )


@dace.library.expansion
class ExpandTriangularSolveCuBLAS(ExpandTransformation):
    """``cublas?trsm`` on the device: a row-major operand read as the column-major transpose, solved on the RIGHT
    with the other triangle (the module docstring); a column-major one solved as asked."""

    environments = [blas_environments.cublas.cuBLAS]
    handle = "__dace_cublas_handle"
    check_error = "dace::blas::CheckCublasError"
    prefix = "cublas"
    enum = "CUBLAS"

    @classmethod
    def unsupported(cls, node, state, sdfg):
        return trsm_unsupported(node, state, sdfg, "cuBLAS")

    @classmethod
    def expansion(cls, node: "TriangularSolve", state: SDFGState, sdfg: SDFG, **kwargs):
        cls.require_supported(node, state, sdfg)
        ops = Operands(node, state, sdfg)
        dtype = ops.a.desc.dtype
        n, columns = ops.a.shape[0], ops.columns
        layout = blas_helpers.matrix_layout(
            ops.a, blas_helpers.Operand(ops.x.desc, [n, columns], matrix_strides(ops.x))
        )
        func, cuda_type, _ = blas_helpers.cublas_type_metadata(dtype)
        one = "{1, 0}" if func in "CZ" else "1"
        lower = node.lower != layout.row_major
        side, rows, cols = ("RIGHT", columns, n) if layout.row_major else ("LEFT", n, columns)
        lda, ldx = (sym2cpp(s) for s in layout.leading)
        e = cls.enum
        code = (
            cls.environments[0].handle_setup_code(node)
            + device_copy_code(ops, n, columns)
            + f"{cls.check_error}({cls.prefix}SetPointerMode({cls.handle}, {e}_POINTER_MODE_HOST));\n"
            f"const {cuda_type} __one = {one};\n"
            f"{cls.check_error}({cls.prefix}{func}trsm({cls.handle}, {e}_SIDE_{side}, "
            f"{e}_FILL_MODE_{'LOWER' if lower else 'UPPER'}, {e}_OP_{OPERATION[node.trans]}, "
            f"{e}_DIAG_{'UNIT' if node.unit_diagonal else 'NON_UNIT'}, {sym2cpp(rows)}, {sym2cpp(cols)}, &__one, "
            f"({cuda_type} *)_a, {lda}, ({cuda_type} *)_x, {ldx}));\n"
            f"{cls.check_error}({cls.prefix}SetPointerMode({cls.handle}, {e}_POINTER_MODE_DEVICE));\n"
        )
        return dace.sdfg.nodes.Tasklet(
            node.name, node.in_connectors, node.out_connectors, code, language=dace.dtypes.Language.CPP
        )


def device_copy_code(ops: Operands, n, columns) -> str:
    """``x = b`` on the device stream, one 2-D copy, skipped when they are one buffer."""
    itemsize = ops.x.desc.dtype.bytes
    b_pitch, x_pitch = ops.b.strides[0], ops.x.strides[0]
    width = columns
    return (
        "if ((const void *)_x != (const void *)_b) {\n"
        f"    DACE_GPU_CHECK(cudaMemcpy2DAsync(_x, ({sym2cpp(x_pitch)}) * {itemsize}, _b, ({sym2cpp(b_pitch)}) * "
        f"{itemsize}, ({sym2cpp(width)}) * {itemsize}, {sym2cpp(n)}, cudaMemcpyDeviceToDevice, __dace_current_stream));\n"
        "}\n"
    )


ExpandTriangularSolveHipBLAS = hip_dialect.hip_expansion(
    "ExpandTriangularSolveHipBLAS", ExpandTriangularSolveCuBLAS, blas_environments.hipblas.hipBLAS, hip_dialect.BLAS
)


@dace.library.expansion
class ExpandTriangularSolveBlock(ExpandLapackBlock):
    """In-kernel ``op(A) x = b`` by one thread block (``block_lapack::trsm``): ``x = b``, then one substitution step per
    row of ``A``, whose update the lanes share across rows and right-hand sides. Real types only; it needs no scratch,
    so any order is taken."""

    matrix = "_a"

    @classmethod
    def body(cls, node, ops, uid):
        return (
            lapack_block.copy_code(ops, "_b", "_x")
            + f"dace::block_lapack::trsm({lapack_block.mat(ops, '_a', True)}, {lapack_block.order(ops, '_a')}, "
            + f"{str(node.lower).lower()}, {str(node.trans != 0).lower()}, {str(node.unit_diagonal).lower()}, {lapack_block.mat(ops, '_x')}, "
            + f"{lapack_block.columns(ops, '_b')});\n"
        )


@dace.library.node
class TriangularSolve(dace.sdfg.nodes.LibraryNode):
    """``x = op(A)^-1 b`` for a triangular ``A`` (the module docstring)."""

    #: Its expansions read the operands from the memlet subsets (``blas_helpers.operand``)
    operand_subsets = "squeeze"

    implementations = {
        "pure": ExpandTriangularSolvePure,
        "OpenBLAS": ExpandTriangularSolveOpenBLAS,
        "cuBLAS": ExpandTriangularSolveCuBLAS,
        "hipBLAS": ExpandTriangularSolveHipBLAS,
        BLOCK_LAPACK: ExpandTriangularSolveBlock,
    }
    default_implementation = "pure"

    lower = dace.properties.Property(dtype=bool, default=False, desc="read the lower triangle of A")
    trans = dace.properties.Property(dtype=int, default=0, desc="0: A x = b, 1: A^T x = b, 2: A^H x = b")
    unit_diagonal = dace.properties.Property(dtype=bool, default=False, desc="take the diagonal of A as ones")

    def __init__(self, name: str, lower: bool = False, trans: int = 0, unit_diagonal: bool = False, *args, **kwargs):
        super().__init__(name, *args, inputs={"_a", "_b"}, outputs={"_x"}, **kwargs)
        if trans not in OPERATION:
            raise ValueError(f"{name}: trans must be 0, 1 or 2, not {trans!r}")
        self.lower, self.trans, self.unit_diagonal = lower, trans, unit_diagonal

    def validate(self, sdfg: SDFG, state: SDFGState) -> None:
        a = blas_helpers.operand(self, state, sdfg, "_a")
        b = blas_helpers.operand(self, state, sdfg, "_b")
        x = blas_helpers.operand(self, state, sdfg, "_x")
        if len(a.shape) != 2 or a.shape[0] != a.shape[1]:
            raise ValueError(f"{self.label}: A must be a square matrix, not {a.shape}")
        if list(b.shape) != list(x.shape) or len(b.shape) not in (1, 2) or b.shape[0] != a.shape[0]:
            raise ValueError(f"{self.label}: b {b.shape} and x {x.shape} must be {a.shape[0]} rows of one shape")
        if len({a.desc.dtype, b.desc.dtype, x.desc.dtype}) != 1:
            raise ValueError(f"{self.label}: A, b and x need one element type")
