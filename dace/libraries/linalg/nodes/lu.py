# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``LU`` and ``LUSolve``: ``scipy.linalg.lu_factor`` and ``scipy.linalg.lu_solve``.

``LU`` factors an ``m x n`` matrix ``A`` with partial pivoting into one ``m x n`` array ``lu`` (``L`` below the
diagonal, its unit diagonal implied, ``U`` on and above it) and the ``min(m, n)`` row interchanges ``piv``, 0-based:
row ``i`` was swapped with row ``piv[i]``. ``LUSolve`` solves ``op(A) x = b`` from them, ``op`` per ``trans`` (0: ``A``,
1: ``A^T``, 2: ``A^H``). Both are scipy's results bit-for-bit in layout, for numpy's row-major indices.

The library expansions call ``?getrf`` / ``?getrs`` through the ``Getrf`` / ``Getrs`` nodes:

* LAPACKE takes ``LAPACK_ROW_MAJOR`` and factors (solves with) the row-major matrix as numpy indexes it.
* cuSOLVER and hipSOLVER read column-major, and an LU of the transpose is not the LU of ``A``, so a row-major
  operand is TRANSPOSED explicitly into a column-major buffer first (and ``lu`` back afterwards). No ``trans``
  flag can stand in for that copy in the factorization; in the solve ``trans`` is then passed as asked.

LAPACK's pivots are 1-based; a map converts them on either side.
"""

import numpy as np

import dace
import dace.library
import dace.properties
import dace.sdfg.nodes
from dace import SDFG, Memlet, SDFGState, dtypes, symbolic
from dace.libraries.blas import blas_helpers
from dace.libraries.lapack import Getrf, Getrs
from dace.libraries.lapack import block as lapack_block
from dace.libraries.lapack.block import BLOCK_LAPACK, ExpandLapackBlock
from dace.libraries.linalg.nodes.solve import GPU_SOLVERS, restride, transpose_implementation
from dace.libraries.linalg.nodes.transpose import Transpose
from dace.libraries.standard.helper import (
    GPU_RESIDENT_STORAGES,
    add_info_status,
    call_scratch_lifetime,
    free_parameters,
    host_accessible_info_storage,
    scratch_storage,
)
from dace.transformation.transformation import ExpandTransformation

#: ``trans`` -> the LAPACK operation letter.
OPERATION = {0: "N", 1: "T", 2: "C"}


def matrix_strides(op: blas_helpers.Operand) -> list:
    """The strides of ``op`` read as a matrix: a vector is one column."""
    return list(op.strides) if len(op.shape) == 2 else [op.strides[0], 1]


def shift_pivots(state: SDFGState, source: str, target: str, count, by: int, storage: dtypes.StorageType) -> None:
    """``target[i] = source[i] + by`` for ``i < count``: between LAPACK's 1-based pivots and scipy's 0-based ones."""
    schedule = dtypes.ScheduleType.GPU_Device if storage in GPU_RESIDENT_STORAGES else dtypes.ScheduleType.Default
    (i,) = free_parameters(["__i"], state.sdfg.arrays.values())
    state.add_mapped_tasklet(
        f"pivots_{target}",
        {i: f"0:{count}"},
        {"__p": Memlet(f"{source}[{i}]")},
        f"__q = __p + ({by})",
        {"__q": Memlet(f"{target}[{i}]")},
        schedule=schedule,
        external_edges=True,
    )


@dace.library.expansion
class ExpandLUPure(ExpandTransformation):
    """Partial-pivoting elimination as loops: correct, not fast."""

    environments = []

    @staticmethod
    def expansion(node: "LU", state: SDFGState, sdfg: SDFG, **kwargs) -> SDFG:
        a, lu = blas_helpers.operand(node, state, sdfg, "_a"), blas_helpers.operand(node, state, sdfg, "_lu")
        piv = blas_helpers.operand(node, state, sdfg, "_piv")
        dtype = a.desc.dtype
        m, n = a.shape
        k = piv.shape[0]  # min(m, n)

        @dace.program
        def lu_pure(_a: dtype[m, n], _lu: dtype[m, n], _piv: dace.int32[k]):
            _lu[:] = _a[:]
            for j in range(k):
                pivot = j
                for i in range(j + 1, m):
                    if abs(_lu[i, j]) > abs(_lu[pivot, j]):
                        pivot = i
                _piv[j] = pivot
                if pivot != j:
                    for c in dace.map[0:n]:
                        swap = _lu[j, c]
                        _lu[j, c] = _lu[pivot, c]
                        _lu[pivot, c] = swap
                for i in dace.map[j + 1 : m]:
                    _lu[i, j] = _lu[i, j] / _lu[j, j]
                for i, c in dace.map[j + 1 : m, j + 1 : n]:
                    _lu[i, c] = _lu[i, c] - _lu[i, j] * _lu[j, c]

        nsdfg = lu_pure.to_sdfg(simplify=True)
        restride(nsdfg, (("_a", a.shape, a.strides), ("_lu", lu.shape, lu.strides)), dtype)
        restride(nsdfg, (("_piv", piv.shape, piv.strides),), dace.int32)
        return nsdfg


def lu_sdfg(node: "LU", state: SDFGState, sdfg: SDFG, implementation: str) -> SDFG:
    """``_lu = _a``, ``Getrf`` on it (on a column-major copy for a GPU solver), ``_piv`` from its pivots."""
    a, lu = blas_helpers.operand(node, state, sdfg, "_a"), blas_helpers.operand(node, state, sdfg, "_lu")
    piv = blas_helpers.operand(node, state, sdfg, "_piv")
    dtype, storage = a.desc.dtype, a.desc.storage
    m, n = a.shape
    count = piv.shape[0]
    lifetime = call_scratch_lifetime(node, state, sdfg, m, n)
    nsdfg = SDFG(f"{node.label}_lu")
    a_arr = nsdfg.add_array("_a", a.shape, dtype, strides=a.strides, storage=storage)
    lu_arr = nsdfg.add_array("_lu", lu.shape, dtype, strides=lu.strides, storage=lu.desc.storage)
    nsdfg.add_array("_piv", piv.shape, dace.int32, strides=piv.strides, storage=piv.desc.storage)
    ipiv_arr = nsdfg.add_array(
        "_pivots", [count], dace.int32, transient=True, storage=scratch_storage(storage, lifetime), lifetime=lifetime
    )
    info_arr = add_info_status(nsdfg, host_accessible_info_storage(storage), lifetime, implementation)
    body = nsdfg.add_state(f"{node.label}_getrf")
    getrf = Getrf("getrf")
    getrf.implementation = implementation
    if implementation in GPU_SOLVERS:
        # The column-major A is the row-major transpose: factor that, then transpose the factors back
        work_arr = nsdfg.add_array(
            "_work", [n, m], dtype, transient=True, storage=scratch_storage(storage, lifetime), lifetime=lifetime
        )
        work_in, work_out = body.add_access("_work"), body.add_access("_work")
        into = Transpose("AT", dtype=dtype)
        into.implementation = transpose_implementation(implementation, a.strides, work_arr[1].strides)
        body.add_edge(body.add_read("_a"), None, into, "_inp", Memlet.from_array(*a_arr))
        body.add_edge(into, "_out", work_in, None, Memlet.from_array(*work_arr))
        back = Transpose("LUT", dtype=dtype)
        back.implementation = transpose_implementation(implementation, work_arr[1].strides, lu.strides)
        body.add_edge(work_out, None, back, "_inp", Memlet.from_array(*work_arr))
        body.add_edge(back, "_out", body.add_write("_lu"), None, Memlet.from_array(*lu_arr))
        factored = work_arr
    elif blas_helpers.matrix_layout(lu) is not None:
        work_in, work_out = body.add_access("_lu"), body.add_write("_lu")
        body.add_nedge(body.add_read("_a"), work_in, Memlet.from_array(*a_arr))
        factored = lu_arr
    else:
        work_arr = nsdfg.add_array(
            "_work", [m, n], dtype, transient=True, storage=scratch_storage(storage, lifetime), lifetime=lifetime
        )
        work_in, work_out = body.add_access("_work"), body.add_access("_work")
        body.add_nedge(body.add_read("_a"), work_in, Memlet.from_array(*a_arr))
        body.add_nedge(work_out, body.add_write("_lu"), Memlet.from_array(*work_arr))
        factored = work_arr
    body.add_edge(work_in, None, getrf, "_xin", Memlet.from_array(*factored))
    body.add_edge(getrf, "_xout", work_out, None, Memlet.from_array(*factored))
    ipiv = body.add_access("_pivots")
    body.add_edge(getrf, "_ipiv", ipiv, None, Memlet.from_array(*ipiv_arr))
    body.add_edge(getrf, "_res", body.add_write("_info"), None, Memlet.from_array(*info_arr))
    shift = nsdfg.add_state_after(body, f"{node.label}_pivots")
    shift_pivots(shift, "_pivots", "_piv", count, -1, storage)
    return nsdfg


class LibraryLU(ExpandTransformation):
    """An ``LU`` through ``Getrf`` of :attr:`implementation`."""

    implementation = ""

    @classmethod
    def expansion(cls, node: "LU", state: SDFGState, sdfg: SDFG, **kwargs) -> SDFG:
        return lu_sdfg(node, state, sdfg, cls.implementation)


def library_expansion(base: type, implementation: str, environments: list) -> type:
    """The ``implementation`` expansion of ``base`` (:class:`LibraryLU` or :class:`LibraryLUSolve`)."""
    name = f"Expand{base.__name__.removeprefix('Library')}{implementation}"
    attributes = {"implementation": implementation, "environments": environments}
    return dace.library.expansion(type(name, (base,), attributes))


@dace.library.expansion
class ExpandLUSolvePure(ExpandTransformation):
    """Row interchanges and two substitutions as loops: correct, not fast."""

    environments = []

    @staticmethod
    def expansion(node: "LUSolve", state: SDFGState, sdfg: SDFG, **kwargs) -> SDFG:
        lu = blas_helpers.operand(node, state, sdfg, "_lu")
        piv = blas_helpers.operand(node, state, sdfg, "_piv")
        b, x = blas_helpers.operand(node, state, sdfg, "_b"), blas_helpers.operand(node, state, sdfg, "_x")
        lu_type, b_type, dtype = lu.desc.dtype, b.desc.dtype, x.desc.dtype
        n = lu.shape[0]
        columns = x.shape[1] if len(x.shape) == 2 else 1
        transposed, conjugated = node.trans != 0, node.trans == 2

        @dace.program
        def lu_solve_pure(_lu: lu_type[n, n], _piv: dace.int32[n], _b: b_type[n, columns], _x: dtype[n, columns]):
            # op(L) and op(U) read through one matrix, so every flag runs the same substitutions
            m = dace.define_local([n, n], dtype)
            for r, c in dace.map[0:n, 0:n]:
                value = _lu[c, r] if transposed else _lu[r, c]
                m[r, c] = np.conj(value) if conjugated else value
            _x[:] = _b[:]
            if not transposed:
                for i in range(n):
                    if _piv[i] != i:
                        for c in dace.map[0:columns]:
                            swap = _x[i, c]
                            _x[i, c] = _x[_piv[i], c]
                            _x[_piv[i], c] = swap
                # L y = P b (unit lower), then U x = y
                for i in range(n):
                    for c in dace.map[0:columns]:
                        total = _x[i, c]
                        for t in range(i):
                            total = total - m[i, t] * _x[t, c]
                        _x[i, c] = total
                for step in range(n):
                    for c in dace.map[0:columns]:
                        total = _x[n - 1 - step, c]
                        for t in range(n - step, n):
                            total = total - m[n - 1 - step, t] * _x[t, c]
                        _x[n - 1 - step, c] = total / m[n - 1 - step, n - 1 - step]
            else:
                # op(U) z = b (lower, from U's upper triangle), then op(L) w = z (upper, unit), then P^T
                for i in range(n):
                    for c in dace.map[0:columns]:
                        total = _x[i, c]
                        for t in range(i):
                            total = total - m[i, t] * _x[t, c]
                        _x[i, c] = total / m[i, i]
                for step in range(n):
                    for c in dace.map[0:columns]:
                        total = _x[n - 1 - step, c]
                        for t in range(n - step, n):
                            total = total - m[n - 1 - step, t] * _x[t, c]
                        _x[n - 1 - step, c] = total
                for step in range(n):
                    if _piv[n - 1 - step] != n - 1 - step:
                        for c in dace.map[0:columns]:
                            swap = _x[n - 1 - step, c]
                            _x[n - 1 - step, c] = _x[_piv[n - 1 - step], c]
                            _x[_piv[n - 1 - step], c] = swap

        nsdfg = lu_solve_pure.to_sdfg(simplify=True)
        restride(nsdfg, (("_lu", lu.shape, lu.strides),), lu_type)
        restride(nsdfg, (("_b", [n, columns], matrix_strides(b)),), b_type)
        restride(nsdfg, (("_x", [n, columns], matrix_strides(x)),), dtype)
        restride(nsdfg, (("_piv", piv.shape, piv.strides),), dace.int32)
        return nsdfg


def lu_solve_sdfg(node: "LUSolve", state: SDFGState, sdfg: SDFG, implementation: str) -> SDFG:
    """``_x = _b``, then ``Getrs`` with 1-based pivots; a GPU solver reads ``lu`` (and a matrix ``b``) transposed into
    column-major copies."""
    lu = blas_helpers.operand(node, state, sdfg, "_lu")
    piv = blas_helpers.operand(node, state, sdfg, "_piv")
    b, x = blas_helpers.operand(node, state, sdfg, "_b"), blas_helpers.operand(node, state, sdfg, "_x")
    dtype, storage = lu.desc.dtype, lu.desc.storage
    n = lu.shape[0]
    vector = len(x.shape) == 1
    lifetime = call_scratch_lifetime(node, state, sdfg, *x.shape)
    gpu = implementation in GPU_SOLVERS
    nsdfg = SDFG(f"{node.label}_lu_solve")
    lu_arr = nsdfg.add_array("_lu", lu.shape, dtype, strides=lu.strides, storage=storage)
    nsdfg.add_array("_piv", piv.shape, dace.int32, strides=piv.strides, storage=piv.desc.storage)
    b_arr = nsdfg.add_array("_b", b.shape, dtype, strides=b.strides, storage=b.desc.storage)
    x_arr = nsdfg.add_array("_x", x.shape, dtype, strides=x.strides, storage=x.desc.storage)
    scratch = scratch_storage(storage, lifetime)
    ipiv_arr = nsdfg.add_array("_pivots", [n], dace.int32, transient=True, storage=scratch, lifetime=lifetime)
    info_arr = add_info_status(nsdfg, host_accessible_info_storage(storage), lifetime, implementation)
    shift = nsdfg.add_state(f"{node.label}_pivots")
    shift_pivots(shift, "_piv", "_pivots", n, 1, storage)
    body = nsdfg.add_state_after(shift, f"{node.label}_getrs")
    getrs = Getrs("getrs", trans=OPERATION[node.trans])
    getrs.implementation = implementation
    if gpu:
        factors_arr = nsdfg.add_array("_factors", [n, n], dtype, transient=True, storage=scratch, lifetime=lifetime)
        into = Transpose("LUT", dtype=dtype)
        into.implementation = transpose_implementation(implementation, lu.strides, factors_arr[1].strides)
        factors = body.add_access("_factors")
        body.add_edge(body.add_read("_lu"), None, into, "_inp", Memlet.from_array(*lu_arr))
        body.add_edge(into, "_out", factors, None, Memlet.from_array(*factors_arr))
    elif symbolic.equal(lu.strides[1], 1) is True:
        factors_arr, factors = lu_arr, body.add_read("_lu")
    else:
        factors_arr = nsdfg.add_array("_factors", [n, n], dtype, transient=True, storage=scratch, lifetime=lifetime)
        factors = body.add_access("_factors")
        body.add_nedge(body.add_read("_lu"), factors, Memlet.from_array(*lu_arr))
    if gpu and not vector:
        rhs_arr = nsdfg.add_array("_rhs", x.shape[::-1], dtype, transient=True, storage=scratch, lifetime=lifetime)
        rhs_in, rhs_out = body.add_access("_rhs"), body.add_access("_rhs")
        into_b = Transpose("BT", dtype=dtype)
        into_b.implementation = transpose_implementation(implementation, b.strides, rhs_arr[1].strides)
        body.add_edge(body.add_read("_b"), None, into_b, "_inp", Memlet.from_array(*b_arr))
        body.add_edge(into_b, "_out", rhs_in, None, Memlet.from_array(*rhs_arr))
        back = Transpose("XT", dtype=dtype)
        back.implementation = transpose_implementation(implementation, rhs_arr[1].strides, x.strides)
        body.add_edge(rhs_out, None, back, "_inp", Memlet.from_array(*rhs_arr))
        body.add_edge(back, "_out", body.add_write("_x"), None, Memlet.from_array(*x_arr))
    elif (vector and symbolic.equal(x.strides[0], 1) is True) or (
        not vector and symbolic.equal(x.strides[1], 1) is True
    ):
        rhs_arr = x_arr
        rhs_in, rhs_out = body.add_access("_x"), body.add_write("_x")
        body.add_nedge(body.add_read("_b"), rhs_in, Memlet.from_array(*b_arr))
    else:
        rhs_arr = nsdfg.add_array("_rhs", x.shape, dtype, transient=True, storage=scratch, lifetime=lifetime)
        rhs_in, rhs_out = body.add_access("_rhs"), body.add_access("_rhs")
        body.add_nedge(body.add_read("_b"), rhs_in, Memlet.from_array(*b_arr))
        body.add_nedge(rhs_out, body.add_write("_x"), Memlet.from_array(*rhs_arr))
    body.add_edge(factors, None, getrs, "_a", Memlet.from_array(*factors_arr))
    body.add_edge(rhs_in, None, getrs, "_rhs_in", Memlet.from_array(*rhs_arr))
    body.add_edge(body.add_read("_pivots"), None, getrs, "_ipiv", Memlet.from_array(*ipiv_arr))
    body.add_edge(getrs, "_rhs_out", rhs_out, None, Memlet.from_array(*rhs_arr))
    body.add_edge(getrs, "_res", body.add_write("_info"), None, Memlet.from_array(*info_arr))
    return nsdfg


class LibraryLUSolve(ExpandTransformation):
    """An ``LUSolve`` through ``Getrs`` of :attr:`implementation`."""

    implementation = ""

    @classmethod
    def expansion(cls, node: "LUSolve", state: SDFGState, sdfg: SDFG, **kwargs) -> SDFG:
        return lu_solve_sdfg(node, state, sdfg, cls.implementation)


@dace.library.expansion
class ExpandLUBlock(ExpandLapackBlock):
    """In-kernel ``lu_factor`` by one thread block: ``block_lapack::getrf`` on a copy of ``a`` writes LAPACK's 1-based
    pivots into ``piv``, which the lanes then shift to scipy's 0-based ones. It needs no scratch, so any size is taken."""

    matrix = "_a"

    @classmethod
    def body(cls, node, ops, uid):
        piv, stride = lapack_block.pointer("_piv", False), lapack_block.cpp(ops["_piv"].strides[0])
        count = lapack_block.cpp(ops["_piv"].shape[0])
        return (
            lapack_block.copy_code(ops, "_a", "_lu")
            + f"(void)dace::block_lapack::getrf({lapack_block.mat(ops, '_lu')}, {lapack_block.order(ops, '_a')}, "
            + f"{lapack_block.columns(ops, '_a')}, {piv}, {stride});\n"
            + f"for (long __lu_at = threadIdx.x; __lu_at < {count}; __lu_at += blockDim.x) {piv}[__lu_at * {stride}] -= 1;\n"
            + "__syncthreads();\n"
        )


@dace.library.expansion
class ExpandLUSolveBlock(ExpandLapackBlock):
    """In-kernel ``lu_solve`` for ``trans=0`` by one thread block: ``x = b``, then ``block_lapack::getrs`` on a shared
    copy of the pivots shifted to LAPACK's 1-based ones, so it needs a literal order."""

    matrix = "_lu"

    @classmethod
    def scratch_bytes(cls, node, ops, n):
        return 4 * n

    @classmethod
    def refusal(cls, node, state, sdfg):
        if node.trans != 0:
            return "the block getrs solves only op(A) = A"
        return super().refusal(node, state, sdfg)

    @classmethod
    def body(cls, node, ops, uid):
        n, size = lapack_block.order(ops, "_lu"), int(ops["_lu"].shape[0])
        pivots = f"__lu_pivots_{uid}"
        stride = lapack_block.cpp(ops["_piv"].strides[0])
        return (
            lapack_block.scratch_code("int", pivots, size)
            + lapack_block.copy_code(ops, "_b", "_x")
            + f"for (long __lu_at = threadIdx.x; __lu_at < {n}; __lu_at += blockDim.x) {pivots}[__lu_at] = {lapack_block.pointer('_piv', True)}[__lu_at * {stride}] + 1;\n"
            + "__syncthreads();\n"
            + f"dace::block_lapack::getrs({lapack_block.mat(ops, '_lu', True)}, {n}, {pivots}, 1L, "
            + f"{lapack_block.mat(ops, '_x')}, {lapack_block.columns(ops, '_b')});\n"
        )


#: The vendor implementations, as their ``Getrf`` / ``Getrs`` name them; the nested nodes link the libraries.
VENDORS = ("OpenBLAS", "MKL", "cuSolverDn", "hipSolverDn")


@dace.library.node
class LU(dace.sdfg.nodes.LibraryNode):
    """``lu, piv = scipy.linalg.lu_factor(a)`` (the module docstring)."""

    #: Its expansions read the operands from the memlet subsets (``blas_helpers.operand``)
    operand_subsets = "squeeze"

    implementations = {
        "pure": ExpandLUPure,
        **{v: library_expansion(LibraryLU, v, []) for v in VENDORS},
        BLOCK_LAPACK: ExpandLUBlock,
    }
    default_implementation = "pure"

    def __init__(self, name: str, *args, **kwargs):
        super().__init__(name, *args, inputs={"_a"}, outputs={"_lu", "_piv"}, **kwargs)

    def validate(self, sdfg: SDFG, state: SDFGState) -> None:
        a = blas_helpers.operand(self, state, sdfg, "_a")
        lu = blas_helpers.operand(self, state, sdfg, "_lu")
        piv = blas_helpers.operand(self, state, sdfg, "_piv")
        if len(a.shape) != 2 or list(a.shape) != list(lu.shape):
            raise ValueError(f"{self.label}: a {a.shape} and lu {lu.shape} must be one matrix shape")
        if piv.desc.dtype != dace.int32 or len(piv.shape) != 1:
            raise ValueError(f"{self.label}: piv must be an int32 vector")


@dace.library.node
class LUSolve(dace.sdfg.nodes.LibraryNode):
    """``x = scipy.linalg.lu_solve((lu, piv), b, trans)`` (the module docstring)."""

    #: Its expansions read the operands from the memlet subsets (``blas_helpers.operand``)
    operand_subsets = "squeeze"
    promoted_operands = ("_lu", "_b")

    implementations = {
        "pure": ExpandLUSolvePure,
        **{v: library_expansion(LibraryLUSolve, v, []) for v in VENDORS},
        BLOCK_LAPACK: ExpandLUSolveBlock,
    }
    default_implementation = "pure"

    trans = dace.properties.Property(dtype=int, default=0, desc="0: A x = b, 1: A^T x = b, 2: A^H x = b")

    def __init__(self, name: str, trans: int = 0, *args, **kwargs):
        super().__init__(name, *args, inputs={"_lu", "_piv", "_b"}, outputs={"_x"}, **kwargs)
        if trans not in OPERATION:
            raise ValueError(f"{name}: trans must be 0, 1 or 2, not {trans!r}")
        self.trans = trans

    def validate(self, sdfg: SDFG, state: SDFGState) -> None:
        lu = blas_helpers.operand(self, state, sdfg, "_lu")
        b, x = blas_helpers.operand(self, state, sdfg, "_b"), blas_helpers.operand(self, state, sdfg, "_x")
        if len(lu.shape) != 2 or lu.shape[0] != lu.shape[1]:
            raise ValueError(f"{self.label}: lu must be square, not {lu.shape}")
        if list(b.shape) != list(x.shape) or b.shape[0] != lu.shape[0]:
            raise ValueError(f"{self.label}: b {b.shape} and x {x.shape} must be {lu.shape[0]} rows of one shape")
        blas_helpers.require_complex_output(self, state, sdfg, "_x")
