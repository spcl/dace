# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import warnings
from copy import deepcopy as dc
from numbers import Real
from typing import Any, NamedTuple

import numpy as np

import dace
from dace import Memlet, data, dtypes, subsets, symbolic
from dace.codegen.common import sym2cpp
from dace.libraries.standard.helper import call_scratch_lifetime, free_parameters, scratch_storage
from dace.libraries.standard.nodes.fill import node as fill
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.symbol_scopes import declare_parent_symbols
from dace.symbolic import symstr
from dace.utils import prod


def matrix_view(subset) -> tuple[list[Any], list[int]]:
    """
    Returns an operand's matrix view: the raw subset if it is already 2D, otherwise the squeezed one.

    Squeezing unconditionally rejects a genuine ``(N, 1)`` column as "not a matrix"; not squeezing at
    all rejects an ``(NQ, 1, NP)`` reshape. Callers that read a size, a stride or a dimension index
    must all use this view, or they disagree about which dimensions the operand has.

    :param subset: The subset of the memlet accessing the operand.
    :return: The size in the matrix view, and the subset dimensions it kept.
    """
    size = subset.size()
    if len(size) == 2:
        return size, list(range(len(size)))
    squeezed = dc(subset)
    dims = squeezed.squeeze()
    return squeezed.size(), dims


def to_blastype(dtype):
    """Returns a BLAS character that corresponds to the input type.
    Used in MKL/CUBLAS calls."""

    if dtype == np.float16:
        return "H"
    elif dtype == np.float32:
        return "S"
    elif dtype == np.float64:
        return "D"
    elif dtype == np.complex64:
        return "C"
    elif dtype == np.complex128:
        return "Z"
    else:
        raise TypeError(f"Type {dtype.__name__} not supported in BLAS operations")


BLAS_TYPES = (dtypes.float16, dtypes.float32, dtypes.float64, dtypes.complex64, dtypes.complex128)


def blas_supports_type(dtype: dtypes.typeclass) -> bool:
    """Whether the BLAS wrappers (:func:`cublas_type_metadata`) know ``dtype``: the floating and complex types."""
    return dtype in BLAS_TYPES


def cublas_type_metadata(dtype: dtypes.typeclass) -> tuple[str, str, str]:
    """
    Returns type metadata on a given dace dtype.

    :return: A 3 tuple of (BLAS letter, CUDA C type, Name in dace runtime).
    """

    if dtype == dtypes.float16:
        return "H", "__half", "Half"
    elif dtype == dtypes.float32:
        return "S", "float", "Float"
    elif dtype == dtypes.float64:
        return "D", "double", "Double"
    elif dtype == dtypes.complex64:
        return "C", "cuComplex", "Complex64"
    elif dtype == dtypes.complex128:
        return "Z", "cuDoubleComplex", "Complex128"
    else:
        raise TypeError(f"Type {str(dtype)} not supported in BLAS operations")


def dtype_to_cudadatatype(dtype: dtypes.typeclass) -> str:
    types = {
        dtypes.float16: "CUDA_R_16F",
        dtypes.float32: "CUDA_R_32F",
        dtypes.complex64: "CUDA_C_32F",
        dtypes.float64: "CUDA_R_64F",
        dtypes.complex128: "CUDA_C_64F",
        dtypes.int8: "CUDA_R_8I",
        dtypes.uint8: "CUDA_R_8U",
        dtypes.int32: "CUDA_R_32I",
        # dtypes.complex32: 'CUDA_C_16F',
        # dtypes.bfloat16: 'CUDA_R_16BF',
        # dtypes.bcomplex32: 'CUDA_C_16BF',
        # dtypes.icomplex16: 'CUDA_C_8I',
        # dtypes.iucomplex16: 'CUDA_C_8U',
        # dtypes.icomplex64: 'CUDA_C_32I',
    }
    return types[dtype]


def to_cublas_computetype(dtype: dtypes.typeclass) -> str:
    types = {
        dtypes.float16: "16F",
        dtypes.float32: "32F",
        dtypes.float64: "64F",
        dtypes.complex64: "32F",
        dtypes.complex128: "64F",
        dtypes.int8: "32I",
        dtypes.int16: "32I",
        dtypes.int32: "32I",
        dtypes.int64: "32I",
        dtypes.uint8: "32I",
        dtypes.uint16: "32I",
        dtypes.uint32: "32I",
        dtypes.uint64: "32I",
    }
    return types[dtype]


def packed_unit_extent(shape, strides) -> list:
    """``strides`` with the free stride of a single row or column replaced by a packed matrix's.

    A dimension of extent 1 is never stepped over, so its stride is free, but BLAS still checks the
    leading dimension against the other extent: the ``(1, K)`` row an ``abij,ab->aij`` einsum lowers
    to reached ``cblas_zgemm`` with ``lda = 1 < K``, which OpenBLAS refuses without computing anything
    (npbench vexx_k's augmentation). Both strides 1 name a single row or column whose extents may be
    symbolic; the row-major form with the column count as the row stride is exact for either.
    """
    *batch, s_rows, s_cols = strides
    rows, cols = shape[-2:]
    if symbolic.equal_valued(1, cols) and symbolic.equal_valued(1, s_rows):
        s_cols = rows
    elif symbolic.equal_valued(1, s_cols) and (symbolic.equal_valued(1, rows) or symbolic.equal_valued(1, s_rows)):
        s_rows = cols
    return [*batch, s_rows, s_cols]


def get_gemm_opts(a_strides, b_strides, c_strides) -> dict[str, Any]:
    """
    Returns GEMM argument order, transposition, and leading dimensions
    based on column-major storage from dace arrays.

    :param a: Data descriptor for the first matrix.
    :param b: Data descriptor for the second matrix.
    :param c: Data descriptor for the output matrix.
    :return: A dictionary with the following keys: swap (if True, a and b
             should be swapped); lda, ldb, ldc (leading dimensions); ta, tb
             (whether GEMM should be called with OP_N or OP_T).
    """
    # possible order (C, row based) of dimensions in input array
    # and computed result based on
    # 1. N/T - transpose flag in cublas
    # 2. LR/RL - order in which A and B are passed into cublas
    #     k m, n k -> n m (LR, N, N)
    #     m k, n k -> n m (LR, T, N)
    #     k m, k n -> n m (LR, N, T)
    #     m k, k n -> n m (LR, T, T)
    #     m k, k n -> m n (RL, N, N)
    #     m k, n k -> m n (RL, N, T)
    #     k m, k n -> m n (RL, T, N)
    #     k m, n k -> m n (RL, T, T)
    #       |    |      |
    #     use these 3 to detect correct option

    sAM, sAK = a_strides[-2:]
    sBK, sBN = b_strides[-2:]
    sCM, sCN = c_strides[-2:]

    opts = {
        "mkm": {"swap": False, "lda": sAK, "ldb": sBN, "ldc": sCN, "ta": "N", "tb": "N"},
        "kkm": {"swap": False, "lda": sAM, "ldb": sBN, "ldc": sCN, "ta": "T", "tb": "N"},
        "mnm": {"swap": False, "lda": sAK, "ldb": sBK, "ldc": sCN, "ta": "N", "tb": "T"},
        "knm": {"swap": False, "lda": sAM, "ldb": sBK, "ldc": sCN, "ta": "T", "tb": "T"},
        "knn": {"swap": True, "lda": sAM, "ldb": sBK, "ldc": sCM, "ta": "N", "tb": "N"},
        "kkn": {"swap": True, "lda": sAM, "ldb": sBN, "ldc": sCM, "ta": "N", "tb": "T"},
        "mnn": {"swap": True, "lda": sAK, "ldb": sBK, "ldc": sCM, "ta": "T", "tb": "N"},
        "mkn": {"swap": True, "lda": sAK, "ldb": sBN, "ldc": sCM, "ta": "T", "tb": "T"},
    }

    if sAM == 1 and sAK != 1:
        optA = "m"
    elif sAK == 1:
        optA = "k"
    else:
        raise Exception("sAM or sAK should be 1")

    if sBN == 1:
        optB = "n"
    elif sBK == 1:
        optB = "k"
    else:
        raise Exception("sBK or sBN should be 1")

    if sCM == 1:
        optC = "m"
    elif sCN == 1:
        optC = "n"
    else:
        raise Exception("sCM or sCN should be 1")

    return opts[optA + optB + optC]


def check_one_device(*descs: data.Data):
    """Raise unless one device can access every operand: a register vector and a heap matrix both live on the
    host, although their storage types differ.

    :param descs: the operand descriptors.
    """
    if not any(
        all(dtypes.can_access(schedule, desc.storage) for desc in descs)
        for schedule in (dtypes.ScheduleType.Default, dtypes.ScheduleType.GPU_Device)
    ):
        raise ValueError("Input matrices must be accessible from one device")


def check_access(schedule: dtypes.ScheduleType, *descs: data.Data):
    """If schedule cannot access all passed descriptors, through an error.

    :param schedule: the schedule.
    :param descs: the descriptors to check.
    """
    for desc in descs:
        if not dtypes.can_access(schedule, desc.storage):
            raise ValueError(f"Schedule mismatch: {schedule} cannot access {desc.storage}")


def promote_operands(node, state, connectors, dtype: dtypes.typeclass) -> None:
    """Feed ``node`` a copy of every operand on ``connectors`` whose element type is not ``dtype``,
    cast to ``dtype``.

    A vendor BLAS routine takes ONE element type for all its matrices, and the expansions name it
    after one operand while casting every pointer to it. A real matrix times a complex one (npbench
    cegterg's ``deeq @ ps``) then reads the real buffer as complex numbers: the OpenBLAS build rejects
    the pointer, the cuBLAS C-style casts compile and return wrong numbers. NumPy promotes
    the operands to the result type, so the copy is exactly that promotion. The copy covers the
    memlet's subset only, with the same size, so every shape and matrix-view rule reading the
    connector sees what it saw before; it is contiguous, so the leading dimension is its own.

    :param node: The library node whose inputs are promoted.
    :param state: The state containing ``node``.
    :param connectors: The input connectors that carry matrix or vector operands.
    :param dtype: The element type the vendor call computes in.
    """
    sdfg = state.sdfg
    for edge in [e for e in state.in_edges(node) if e.dst_conn in connectors]:
        src_desc = sdfg.arrays[edge.data.data]
        if src_desc.dtype == dtype:
            continue
        subset = edge.data.subset
        shape = subset.size()
        lifetime = call_scratch_lifetime(node, state, sdfg, *shape)
        # A column-major matrix stays one: a routine needs all its matrices in one layout
        strides = stepped_strides(src_desc, subset)
        column_major = (
            len(shape) == 2 and symbolic.equal_valued(1, strides[0]) and not symbolic.equal_valued(1, strides[1])
        )
        name, desc = sdfg.add_transient(
            f"{node.label}{edge.dst_conn}_as_{dtype.to_string()}",
            shape,
            dtype,
            strides=[1, shape[0]] if column_major else None,
            storage=scratch_storage(src_desc.storage, lifetime),
            lifetime=lifetime,
            find_new_name=True,
        )
        _, promoted = add_copy(state, edge, name, subsets.Range.from_array(desc))
        state.add_edge(promoted, None, node, edge.dst_conn, Memlet.from_array(name, desc))
        state.remove_edge(edge)


#: The implementations that index the operands themselves, so each operand keeps its own element type.
LOOP_IMPLEMENTATIONS = ("pure", "pure_accumulate", "rowwise", "CUDA (block strided)", "CUDA (block)")


def promote_for_call(node, state, expansion: type) -> None:
    """:func:`promote_operands` of ``node.promoted_operands`` to the type of the output, unless ``expansion`` is one of
    the :data:`LOOP_IMPLEMENTATIONS`: those need no copy, and one inside a kernel could not allocate it.

    :param node: The library node about to be expanded.
    :param state: The state containing ``node``.
    :param expansion: The expansion transformation about to run.
    """
    if expansion in [node.implementations.get(name) for name in LOOP_IMPLEMENTATIONS]:
        return
    out_edge = data_out_edges(node, state)[0]
    before, after = list(state.predecessors(node)), list(state.successors(node))
    existing = set(state.nodes())
    promote_operands(node, state, node.promoted_operands, state.sdfg.arrays[out_edge.data.data].dtype)
    sdutil.order_inserted_nodes(state, node, before, after, existing)


def add_copy(
    state: "dace.SDFGState", edge, name: str, subset: subsets.Range
) -> tuple[nodes.MapEntry, nodes.AccessNode]:
    """Copies the elements ``edge`` reads into ``subset`` of ``name`` with a map, cast to its element type, and returns
    the map and the access node of ``name``. The two subsets pair up dimension by dimension, or without their unit dimensions.

    :raises ValueError: If the subsets do not pair up, or only one of the two containers is in GPU memory.
    """
    sdfg = state.sdfg
    source, target = sdfg.arrays[edge.data.data], sdfg.arrays[name]
    if on_device(source) != on_device(target):
        raise ValueError(
            f"{edge.dst.label}: {edge.data.data} on {edge.dst_conn} and {name} are not both in GPU memory; copy one"
        )
    reads, writes = edge.data.subset, subset
    dims = [(d, d) for d in range(reads.dims())]
    if reads.dims() != writes.dims():
        moving = [[d for d, n in enumerate(s.size()) if symbolic.equal(n, 1) is not True] for s in (reads, writes)]
        dims = list(zip(*moving)) if len(moving[0]) == len(moving[1]) else None
    if dims is None or any(symbolic.equal(reads.size()[r], writes.size()[w]) is False for r, w in dims):
        raise ValueError(f"{edge.dst.label}: {edge.data.data}[{reads}] does not have the shape of {name}[{writes}]")
    params = free_parameters([f"__promote{d}" for d in range(len(dims))], [source, target, reads, writes])

    def position(box: subsets.Range, walked: dict[int, str]) -> str:
        return ", ".join(
            f"{symstr(begin)} + ({symstr(step)}) * {walked[d]}" if d in walked else symstr(begin)
            for d, (begin, _, step) in enumerate(box.ranges)
        )

    # A device-resident operand is copied by a kernel: host code cannot read GPU_Global memory.
    launches = on_device(source) and not is_devicelevel_gpu(sdfg, state, edge.dst)
    entry, exit_ = state.add_map(
        f"{name}_copy",
        {p: f"0:{symstr(writes.size()[w])}" for p, (_, w) in zip(params, dims)} or {"__promote": "0:1"},
        schedule=dtypes.ScheduleType.GPU_Device if launches else dtypes.ScheduleType.Default,
    )
    copy = state.add_tasklet(f"{name}_copy", {"__inp"}, {"__out"}, "__out = __inp")
    copied = state.add_access(name)
    read_at = position(reads, {r: p for p, (r, _) in zip(params, dims)})
    write_at = position(writes, {w: p for p, (_, w) in zip(params, dims)})
    state.add_memlet_path(
        edge.src,
        entry,
        copy,
        src_conn=edge.src_conn,
        dst_conn="__inp",
        memlet=Memlet(data=edge.data.data, subset=read_at),
    )
    state.add_memlet_path(copy, exit_, copied, src_conn="__out", memlet=Memlet(data=name, subset=write_at))
    return entry, copied


class Operand(NamedTuple):
    """The data on a BLAS connector, in its matrix view on ``node.matrix_connectors``, otherwise squeezed."""

    desc: data.Data
    shape: list
    strides: list


def operand(node: nodes.LibraryNode, state: "dace.SDFGState", sdfg: "dace.SDFG", connector: str) -> Operand:
    """The data on ``connector``; a genuine ``(N, 1)`` matrix keeps both dimensions, a vector any of its forms.

    :param node: The node, whose ``matrix_connectors`` name its matrices.
    :param state: The state of the node.
    :param sdfg: The SDFG of the state.
    :param connector: The connector.
    :return: The descriptor, and the shape and strides the node reads it by.
    """
    if connector in node.in_connectors:
        edge = sdutil.in_edge_with_name(node, state, connector)
    else:
        edge = sdutil.out_edge_with_name(node, state, connector)
    desc = sdfg.arrays[edge.data.data]
    if connector in node.matrix_connectors:
        size, dims = matrix_view(edge.data.subset)
    else:
        subset = dc(edge.data.subset)
        dims = subset.squeeze()
        size = subset.size()
    # One element squeezes every dimension away and has no stride to walk
    strides = stepped_strides(desc, edge.data.subset)
    return Operand(desc, size, [strides[d] for d in dims] or [1])


def extents_agree(*shapes: list) -> bool:
    """Whether ``shapes`` can be one shape: an extent proved different cannot, an unproved one warns as Gemm does.

    :param shapes: The shapes.
    :return: False if a rank or an extent differs.
    """
    first, *others = shapes
    if any(len(other) != len(first) for other in others):
        return False
    results = [symbolic.equal(a, b) for other in others for a, b in zip(first, other)]
    if None in results:
        warnings.warn(f"Extents {shapes} may not match", UserWarning, stacklevel=2)
    return False not in results


def require_complex_output(node: nodes.LibraryNode, state: "dace.SDFGState", sdfg: "dace.SDFG", output: str) -> None:
    """Raise if an operand is complex and ``output``, whose element type the node computes in, is not."""
    if operand(node, state, sdfg, output).desc.dtype.is_complex():
        return
    for connector in node.promoted_operands:
        if connector not in node.in_connectors:
            continue
        dtype = operand(node, state, sdfg, connector).desc.dtype
        if dtype.is_complex():
            raise ValueError(f"{node.label}: {connector} is {dtype}, so {output} needs a complex element type")


class MatrixLayout(NamedTuple):
    """How BLAS reads matrices: all in row-major or all in column-major order, each with its leading dimension."""

    row_major: bool
    leading: list


def leading_dimension(matrix: Operand, axis: int) -> Any:
    """The stride of ``axis``. A single row or column never steps it, so its stride is free but BLAS still checks it
    against the other extent."""
    return matrix.shape[1 - axis] if symbolic.equal_valued(1, matrix.shape[axis]) else matrix.strides[axis]


def matrix_layout(*matrices: Operand) -> MatrixLayout | None:
    """The common layout of ``matrices``, or ``None`` if one has no contiguous dimension or they differ."""
    if all(m.strides[1] == 1 for m in matrices):
        return MatrixLayout(True, [leading_dimension(m, 0) for m in matrices])
    if all(m.strides[0] == 1 for m in matrices):
        return MatrixLayout(False, [leading_dimension(m, 1) for m in matrices])
    return None


def require_rows(node: nodes.LibraryNode, state: "dace.SDFGState", sdfg: "dace.SDFG", *connectors: str) -> None:
    """Raise unless the operands on ``connectors`` are what a row-major host LAPACK call reads through a pointer and a
    leading dimension: matrices with contiguous rows, one column of any stride, and contiguous pivots (``_ipiv``)."""
    for connector in connectors:
        found = operand(node, state, sdfg, connector)
        one_column = len(found.shape) == 1 or symbolic.equal_valued(1, found.shape[-1])
        if not symbolic.equal_valued(1, found.strides[-1]) and (connector == "_ipiv" or not one_column):
            raise NotImplementedError(
                f"{type(node).__name__} {node.label}: {connector} has strides {found.strides}, and the LAPACK call needs "
                "contiguous rows. Copy it into an array of its own first."
            )


def stepped_strides(desc: "dace.data.Array", subset: "dace.subsets.Range") -> list:
    """The strides ``subset`` walks ``desc`` by: a memlet step scales them."""
    return [stride * rng[2] for stride, rng in zip(desc.strides, subset.ranges)]


def collapsible(shape, strides, start: int, stop: int) -> bool:
    """Whether dimensions ``start:stop`` of a box of extents ``shape`` walked by ``strides`` lie in memory as one: each
    stride is the next dimension's extent times its stride, provably. A slice of a larger array
    (``a[:, 1:H + 1, 1:W + 1, :]``) does not."""
    return all(symbolic.equal(strides[i], shape[i + 1] * strides[i + 1]) is True for i in range(start, stop - 1))


def matrix_ready(shape, strides, split: int) -> bool:
    """Whether a box of extents ``shape`` walked by ``strides`` is the matrix of its dimensions before and from ``split``:
    each of the two groups lies in memory as one dimension."""
    return collapsible(shape, strides, 0, split) and collapsible(shape, strides, split, len(shape))


def collapsed_matrix(shape, strides, split: int) -> tuple[list, list]:
    """The extents and strides of the matrix whose rows are the dimensions of a box before ``split`` and whose columns
    are the dimensions from ``split`` (see :func:`matrix_ready`). A group with no dimension is one extent, which has
    no stride to walk.

    :raises ValueError: If the box is no such matrix in memory.
    """
    if not matrix_ready(shape, strides, split):
        raise ValueError(
            f"A box of extents {list(shape)} and strides {list(strides)} is no matrix of rows {list(shape[:split])} "
            f"and columns {list(shape[split:])}: each group of dimensions must lie in memory as one."
        )
    cols = prod(shape[split:])
    return [prod(shape[:split]), cols], [strides[split - 1] if split else cols * strides[-1], strides[-1]]


def stepped_descriptor(desc: "dace.data.Array", subset: "dace.subsets.Range") -> "dace.data.Array":
    """``desc`` in the strides ``subset`` walks it by, for an expansion that lays its connector out with them: the
    descriptor itself under a unit step, else a copy."""
    if all(step == 1 for _, _, step in subset.ranges):
        return desc
    stepped = dc(desc)
    stepped.strides = tuple(stepped_strides(desc, subset))
    return stepped


def operand_alignment(pointer: str) -> str:
    """C++ expression: the bytes ``pointer`` is aligned to, a power of two up to 256, the most a tensor descriptor may
    promise for it. An operand at an element offset into its array is only element-aligned. Plain C++, since standalone
    code has no DaCe runtime to call."""
    address = f"(reinterpret_cast<uintptr_t>({pointer}) | 256)"
    return f"static_cast<uint32_t>({address} & (~{address} + 1))"


def tensor_modes(
    desc: "dace.data.Array", subset: "dace.subsets.Range", dims: list[int] | None
) -> tuple["dace.data.Array", list]:
    """The tensor ``subset`` of ``desc`` selects, as its descriptor in the strides the subset walks and its extents.
    ``dims`` are the dimensions of the subset that are the tensor's modes (``None``: all of them); the others have
    extent 1."""
    stepped = stepped_descriptor(desc, subset)
    extents = list(subset.size())
    if dims is None:
        return stepped, extents
    modes = dc(stepped)
    modes.shape = tuple(extents[i] for i in dims)
    modes.strides = tuple(stepped.strides[i] for i in dims)
    modes.offset = tuple(stepped.offset[i] for i in dims)
    return modes, [extents[i] for i in dims]


def lapack_order(desc: "dace.data.Array") -> str:
    """The LAPACKE layout constant of the matrix ``desc``."""
    return "LAPACK_ROW_MAJOR" if desc.strides[-1] == 1 else "LAPACK_COL_MAJOR"


def blas_prefix(dtype: dtypes.typeclass) -> str | None:
    """The BLAS letter of ``dtype`` (``D`` for ``double``), or ``None`` if BLAS has no routines for it."""
    try:
        func, _, _ = cublas_type_metadata(dtype)
    except TypeError:
        return None
    return None if func == "H" else func


#: The optional scalar inputs of a BLAS node: a scale that is no real literal is data, and reaches the node here.
SCALE_CONNECTORS = ("_alpha", "_beta")


def real_scale(value: Any) -> Any:
    """``value`` for a symbolic scale property, which would read a complex number as a symbol named ``I``."""
    if isinstance(value, (complex, np.complexfloating)):
        raise ValueError(f"The complex scale {value} is data: wire it to a scale connector with connect_scale")
    return value


def connect_scale(sdfg: "dace.SDFG", state: "dace.SDFGState", node: nodes.LibraryNode, name: str, value: Any) -> Any:
    """Wires a scale that is no real literal to the connector ``_{name}`` of ``node``.

    :param sdfg: The SDFG of the state.
    :param state: The state of the node.
    :param node: The node.
    :param name: ``alpha`` or ``beta``.
    :param value: A real literal, a complex number, a symbolic expression, or the name of a scalar container.
    :return: The value of the node's property: ``value`` for a real literal, which needs no connector, otherwise 1.
    """
    if isinstance(value, Real):
        return value
    connector = f"_{name}"
    node.add_in_connector(connector)
    if isinstance(value, str) and value in sdfg.arrays:
        state.add_edge(state.add_read(value), None, node, connector, dace.Memlet(value))
        return 1
    complex_value = isinstance(value, (complex, np.complexfloating))
    dtype = dtypes.complex128 if complex_value else dtypes.float64
    code = f"__out = dace.complex128({value.real}, {value.imag})" if complex_value else f"__out = {value}"
    scalar, _ = sdfg.add_scalar(f"__scale_{name}", dtype, transient=True, find_new_name=True)
    tasklet = state.add_tasklet(f"{name}_value", {}, {"__out"}, code)
    access = state.add_access(scalar)
    state.add_edge(tasklet, "__out", access, None, dace.Memlet(scalar))
    state.add_edge(access, None, node, connector, dace.Memlet(scalar))
    return 1


def is_literal_scale(node: nodes.LibraryNode, name: str, value: Any, number: int) -> bool:
    """Whether the scale ``name`` is known to equal ``number``: a wired scale is known only at run time."""
    return f"_{name}" not in node.in_connectors and symbolic.equal_valued(number, value)


def scale_term(node: nodes.LibraryNode, name: str, value: Any) -> tuple[str, dict[str, "dace.Memlet"]]:
    """The scale ``name`` as a Python tasklet term, and the tasklet inputs the term needs."""
    if f"_{name}" in node.in_connectors:
        return f"__{name}", {f"__{name}": dace.Memlet(f"_{name}[0]")}
    return f"({value})", {}


def scale_text(node: nodes.LibraryNode, name: str, value: Any, pattern: str = "_{name}") -> Any:
    """The scale ``name`` for a vendor call: the tasklet connector ``pattern`` names if wired, otherwise ``value``."""
    return pattern.format(name=name) if f"_{name}" in node.in_connectors else value


def scales(node: nodes.LibraryNode, **values: Any) -> dict[str, Any]:
    """:func:`scale_text` of each of ``values``, as :func:`in_place_call` names the connectors."""
    return {name: scale_text(node, name, value, "_{name}_value") for name, value in values.items()}


def data_in_edges(node: nodes.LibraryNode, state: "dace.SDFGState") -> list:
    """The input edges of ``node`` that carry operands, not scales or ordering (empty memlets)."""
    return [edge for edge in state.in_edges(node) if edge.dst_conn not in SCALE_CONNECTORS and not edge.data.is_empty()]


def data_out_edges(node: nodes.LibraryNode, state: "dace.SDFGState") -> list:
    """The output edges of ``node`` that carry results, not ordering (empty memlets)."""
    return [edge for edge in state.out_edges(node) if not edge.data.is_empty()]


def check_output_holds(output: "dace.data.Data", *operands: "dace.data.Data") -> None:
    """A product is computed in the type of its output: refuse an integer one of real operands and a real one of complex
    operands, which would cut off every operand or term.

    :raises TypeError: If the output is of a lesser kind than an operand."""

    def kind(desc: "dace.data.Data") -> int:
        dtype = desc.dtype.base_type
        return 2 if dtype.is_complex() else 0 if dtype in dtypes.INTEGER_TYPES else 1

    for operand in operands:
        if kind(operand) > kind(output):
            raise TypeError(f"An output of type {output.dtype} cannot hold a product of {operand.dtype} operands")


def on_device(desc: "dace.data.Data") -> bool:
    return desc.storage == dtypes.StorageType.GPU_Global


def wired_scales(node: nodes.LibraryNode, state: "dace.SDFGState", sdfg: "dace.SDFG") -> dict[str, "dace.data.Data"]:
    """The container descriptor of each scale wired to ``node``, by connector."""
    return {
        connector: sdfg.arrays[sdutil.in_edge_with_name(node, state, connector).data.data]
        for connector in SCALE_CONNECTORS
        if connector in node.in_connectors
    }


def add_scale_scalars(nsdfg: "dace.SDFG", node: nodes.LibraryNode, state: "dace.SDFGState", sdfg: "dace.SDFG") -> None:
    """Declares each scale wired to ``node`` in ``nsdfg``, in the memory it lives in: a device scale as a one-element
    device array, which a kernel reads and a vendor call takes by pointer, a host scale as a scalar, passed by value."""
    for connector, desc in wired_scales(node, state, sdfg).items():
        if on_device(desc):
            nsdfg.add_array(connector, [1], desc.dtype, desc.storage)
        else:
            nsdfg.add_scalar(connector, desc.dtype)


def host_scale(nsdfg: "dace.SDFG", connector: str) -> str:
    """A host scalar of ``nsdfg`` holding the device scale ``connector``, copied before the first state."""
    name, _ = nsdfg.add_scalar(f"{connector}_host", nsdfg.arrays[connector].dtype, transient=True, find_new_name=True)
    copy = nsdfg.add_state_before(nsdfg.start_block, f"{connector}_read", is_start_block=True)
    copy.add_nedge(copy.add_read(connector), copy.add_write(name), dace.Memlet(f"{connector}[0]"))
    return name


def device_scales(scales: dict[str, "dace.data.Data"], **values: Any) -> bool:
    """Whether a vendor call takes its scales by device pointer, since its handle holds one pointer mode for all of
    them: at least one is wired from the device, and every other one is a 0 or 1 the handle holds there. Any other
    call takes host pointers, a device scale copied to the host first.

    :param scales: The wired scales (:func:`wired_scales`).
    :param values: The node's property of each scale the call takes, by name (``alpha``, ``beta``).
    """
    wired = False
    for name, value in values.items():
        desc = scales.get(f"_{name}")
        if desc is None:
            if symbolic.issymbolic(value) or value not in (0, 1):
                return False
        elif not on_device(desc) or not symbolic.equal_valued(1, value):
            return False
        else:
            wired = True
    return wired


def constant_pointer(dtype: dtypes.typeclass, value: Any) -> str:
    """The device address of the constant 0 or 1 the BLAS handle holds."""
    kind = {
        dtypes.float16: "Half",
        dtypes.float32: "Float",
        dtypes.float64: "Double",
        dtypes.complex64: "Complex64",
        dtypes.complex128: "Complex128",
    }[dtype]
    return f"__state->cublas_handle.Constants().{kind}{'Zero' if value == 0 else 'Pone'}()"


def scalar_arguments(dtype: dtypes.typeclass, **values: Any) -> tuple[str, dict[str, str]]:
    """Declares each of ``values`` as a scalar of ``dtype``; returns the declarations and, per name, the argument
    passing it to CBLAS: the value itself to a real routine, its address to a complex one."""
    declarations = "".join(
        f"{dtype.ctype} __{name} = {dtype.ctype}({sym2cpp(value)});\n" for name, value in values.items()
    )
    if dtype in (dtypes.complex64, dtypes.complex128):
        return declarations, {name: f"&__{name}" for name in values}
    return declarations, {name: f"__{name}" for name in values}


def reject_overlapping_output(
    node: nodes.LibraryNode, state: "dace.SDFGState", output: str, *accumulators: str
) -> None:
    """Raise if ``output`` provably overlaps an input: expansions write it before reading that input, and BLAS forbids
    the overlap. An overlap the subsets cannot prove stays allowed.

    :param node: The node.
    :param state: The state of the node.
    :param output: The output connector.
    :param accumulators: The inputs the node updates in place, legal on exactly the output's subset.
    """
    write = sdutil.out_edge_with_name(node, state, output).data
    facts = state.facts_at(node)
    for edge in state.in_edges(node):
        read = edge.data
        if read.data != write.data or (edge.dst_conn in accumulators and read.subset == write.subset):
            continue
        if subsets.intersects(read.subset, write.subset, facts) is symbolic.Truth.TRUE:
            raise ValueError(f"{node.label}: {output} overlaps {edge.dst_conn} on {read.data}")


def connector_sdfg(node: nodes.LibraryNode, state: "dace.SDFGState", sdfg: "dace.SDFG") -> "dace.SDFG":
    """A nested SDFG with one array per connector of ``node``, in the shape and strides of its :func:`operand`."""
    nsdfg = dace.SDFG(f"{node.label}_sdfg")
    operands = []
    for connector in dict.fromkeys([*node.in_connectors, *node.out_connectors]):
        if connector in SCALE_CONNECTORS:
            continue
        desc, shape, strides = operand(node, state, sdfg, connector)
        operands.append((connector, desc, shape, strides))
    declare_parent_symbols(nsdfg, sdfg, [(shape, strides) for _, _, shape, strides in operands], state, node)
    for connector, desc, shape, strides in operands:
        nsdfg.add_array(connector, shape, desc.dtype, desc.storage, strides=strides)
    add_scale_scalars(nsdfg, node, state, sdfg)
    return nsdfg


def resolved_memory(state: "dace.SDFGState", edge, is_input: bool) -> tuple[str | None, Any]:
    """The backing ``(data, subset)`` of ``edge``, stepping past whole-view ``View`` access nodes."""
    sdfg = state.sdfg
    cur_edge = edge
    seen: set[nodes.AccessNode] = set()
    while True:
        mem = cur_edge.data
        if mem.data is None or mem.data not in sdfg.arrays:
            return mem.data, mem.subset
        desc = sdfg.arrays[mem.data]
        if not isinstance(desc, data.View):
            return mem.data, mem.subset
        if mem.subset != subsets.Range.from_array(desc):
            return mem.data, mem.subset
        path = state.memlet_path(cur_edge)
        access = path[0].src if is_input else path[-1].dst
        if not isinstance(access, nodes.AccessNode) or access.data != mem.data or access in seen:
            return mem.data, mem.subset
        seen.add(access)
        view_edge = sdutil.get_view_edge(state, access)
        if view_edge is None or view_edge.data.data == mem.data:
            return mem.data, mem.subset
        cur_edge = view_edge


def same_memory(node: nodes.LibraryNode, state: "dace.SDFGState", source: str, target: str) -> bool:
    """Whether connectors ``source`` and ``target`` of ``node`` carry the same data and subset."""
    read_edge = sdutil.in_edge_with_name(node, state, source)
    write_edge = sdutil.out_edge_with_name(node, state, target)
    return resolved_memory(state, read_edge, True) == resolved_memory(state, write_edge, False)


def place_prior_operand(node: nodes.LibraryNode, state: "dace.SDFGState", in_output: bool = True) -> None:
    """Makes the value ``beta`` scales, on ``node.prior_operand``, the one an in-place update reads.

    ``beta`` scales the value that comes in on that connector, and the old value of the output only without an edge
    there. The expansions and the BLAS update the output in place, so a value from anywhere else, another subset of the
    same array included, is copied into the output first. As in BLAS, a ``beta`` of 0 does not read it.

    :param in_output: Whether the expansion needs the value in the output; otherwise it reads the edge itself.
    """
    connector, sdfg = node.prior_operand, state.sdfg
    edge = sdutil.in_edge_with_name(node, state, connector)
    if is_literal_scale(node, "beta", node.beta, 0):
        sdutil.drop_operand(state, node, connector)
        return
    write = sdutil.out_edge_with_name(node, state, connector)
    if not in_output or (
        same_memory(node, state, connector, connector) and walked_strides(sdfg, edge) == walked_strides(sdfg, write)
    ):
        return
    if base_container(state, edge, True) == base_container(state, write, False) and (
        subsets.intersects(edge.data.subset, write.data.subset, sdfg.facts()) is not symbolic.Truth.FALSE
        or edge.data.data != write.data.data
    ):
        # The two may share elements: read all of them before the first is written
        shape = edge.data.subset.size()
        lifetime = call_scratch_lifetime(node, state, sdfg, *shape)
        desc = sdfg.arrays[write.data.data]
        name, scratch = sdfg.add_transient(
            f"{node.label}{connector}_prior",
            shape,
            desc.dtype,
            storage=scratch_storage(desc.storage, lifetime),
            lifetime=lifetime,
            find_new_name=True,
        )
        _, held = add_copy(state, edge, name, subsets.Range.from_array(scratch))
        state.remove_edge(edge)
        edge = state.add_edge(held, None, node, connector, Memlet.from_array(name, scratch))
    # The copy overwrites what the output holds, which the other inputs may still have to be computed from:
    # ``ExpandTransformation.apply`` orders it behind them
    _, copied = add_copy(state, edge, write.data.data, write.data.subset)
    state.remove_edge(edge)
    state.add_edge(copied, None, node, connector, Memlet(data=write.data.data, subset=dc(write.data.subset)))


def walked_strides(sdfg: "dace.SDFG", edge) -> list:
    """The strides ``edge`` walks its container with, but those of its unit dimensions."""
    strides = stepped_strides(sdfg.arrays[edge.data.data], edge.data.subset)
    return [s for s, n in zip(strides, edge.data.subset.size()) if symbolic.equal(n, 1) is not True]


def base_container(state: "dace.SDFGState", edge, is_input: bool) -> str:
    """The container behind ``edge``, past every ``View``."""
    path = state.memlet_path(edge)
    access = path[0].src if is_input else path[-1].dst
    if not isinstance(access, nodes.AccessNode) or not isinstance(access.desc(state.sdfg), data.View):
        return edge.data.data
    viewed = sdutil.get_last_view_node(state, access)
    return edge.data.data if viewed is None else viewed.data


def in_place_call(
    node: nodes.LibraryNode,
    state: "dace.SDFGState",
    sdfg: "dace.SDFG",
    source: str,
    target: str,
    code: str,
    overwrites: bool = False,
    device_scales: bool = False,
) -> "dace.SDFG":
    """A nested SDFG for a BLAS routine that updates an operand in place: copies connector ``source`` to ``target``,
    then runs ``code``, which reads the other inputs and updates ``target``, each by its connector's name with one
    more leading underscore (``__A`` for ``_A``): a tasklet connector named as the array would shadow it.

    The copy is skipped when ``source`` and ``target`` already share memory, or when the routine ``overwrites``
    ``target`` without reading it (``beta == 0``). A wired scale reaches ``code`` as ``<name>_value``: its value
    read on the host, or with ``device_scales`` the device pointer to it.
    """
    nsdfg = connector_sdfg(node, state, sdfg)
    # The source stays a tasklet input even when unused, so the outer graph keeps its read
    reads = {f"{c}_value" if c in SCALE_CONNECTORS else f"_{c}": c for c in node.in_connectors}
    if source == target and f"_{source}" in reads:  # one connector both read and written (Gemv's ``_y``)
        reads[f"_{source}_in"] = reads.pop(f"_{source}")
    if overwrites or source == target or same_memory(node, state, source, target):
        call_state = nsdfg.add_state(f"{node.label}_call")
    else:
        copy_state = nsdfg.add_state(f"{node.label}_copy")
        copy_state.add_nedge(
            copy_state.add_read(source),
            copy_state.add_write(target),
            dace.Memlet.from_array(source, nsdfg.arrays[source]),
        )
        call_state = nsdfg.add_state_after(copy_state, f"{node.label}_call")
        # The call reads ``target`` too, so the copy into it is not dead
        reads[f"_{target}_before"] = target
    # Pointers even for one element, whose memlet would bind a value
    pointers = {
        connector: nsdfg.arrays[name].dtype
        if name in SCALE_CONNECTORS and not device_scales
        else dtypes.pointer(nsdfg.arrays[name].dtype)
        for connector, name in reads.items()
    }
    written = {f"_{target}": dtypes.pointer(nsdfg.arrays[target].dtype)}
    tasklet = call_state.add_tasklet(node.label, pointers, written, code, language=dtypes.Language.CPP)
    for connector, name in reads.items():
        call_state.add_edge(
            call_state.add_read(name), None, tasklet, connector, dace.Memlet.from_array(name, nsdfg.arrays[name])
        )
    call_state.add_edge(
        tasklet, f"_{target}", call_state.add_write(target), None, dace.Memlet.from_array(target, nsdfg.arrays[target])
    )
    if not device_scales:
        for name in SCALE_CONNECTORS:
            if name in nsdfg.arrays and on_device(nsdfg.arrays[name]):
                copy = host_scale(nsdfg, name)
                (read,) = [n for n in call_state.data_nodes() if n.data == name]
                read.data = copy
                call_state.out_edges(read)[0].data = dace.Memlet.from_array(copy, nsdfg.arrays[copy])
    return nsdfg


def add_nested_mapped_tasklet(
    state: "dace.SDFGState",
    label: str,
    outer: dict[str, subsets.Range],
    inner: dict[str, subsets.Range],
    inputs: dict[str, "dace.Memlet"],
    code: str,
    outputs: dict[str, "dace.Memlet"],
    schedule: dtypes.ScheduleType = dtypes.ScheduleType.Default,
) -> None:
    """``add_mapped_tasklet`` over ``inner`` nested in a map over ``outer``, whose parameters ``inner``'s ranges may
    name: a map over a triangle. The inner map is sequential: on a GPU, a thread-block map cannot take a range that
    depends on the outer parameter. ``schedule`` is the outer map's."""
    outer_entry, outer_exit = state.add_map(label, outer, schedule=schedule)
    inner_entry, inner_exit = state.add_map(f"{label}_inner", inner, schedule=dtypes.ScheduleType.Sequential)
    tasklet = state.add_tasklet(label, list(inputs), list(outputs), code)
    if not inputs:
        state.add_nedge(outer_entry, inner_entry, dace.Memlet())
        state.add_nedge(inner_entry, tasklet, dace.Memlet())
    # Copies: callers share one scale memlet across the tasklets they add, and validation rejects a shared memlet
    for connector, memlet in inputs.items():
        state.add_memlet_path(
            state.add_read(memlet.data), outer_entry, inner_entry, tasklet, dst_conn=connector, memlet=dc(memlet)
        )
    for connector, memlet in outputs.items():
        state.add_memlet_path(
            tasklet, inner_exit, outer_exit, state.add_write(memlet.data), src_conn=connector, memlet=dc(memlet)
        )


def add_fill(state: "dace.SDFGState", name: str, value=0) -> None:
    """Writes ``value`` to all of ``name`` with a Fill library node."""
    sdfg = state.sdfg
    state.add_edge(
        fill.FillLibraryNode(f"fill_{name}", value=value),
        fill.FillLibraryNode.OUTPUT_CONNECTOR_NAME,
        state.add_write(name),
        None,
        dace.Memlet.from_array(name, sdfg.arrays[name]),
    )


# cuBLAS calls: the hipBLAS expansions are the same calls renamed (dace.libraries.hip_dialect)

#: The handle variable the environment's ``handle_setup_code`` puts in scope.
CUBLAS_HANDLE = "__dace_cublas_handle"


def cublas_op(trans: bool) -> str:
    return "CUBLAS_OP_T" if trans else "CUBLAS_OP_N"


def cublas_fill(upper: bool) -> str:
    return "CUBLAS_FILL_MODE_UPPER" if upper else "CUBLAS_FILL_MODE_LOWER"


def cublas_side(right: bool) -> str:
    return "CUBLAS_SIDE_RIGHT" if right else "CUBLAS_SIDE_LEFT"


class CublasDtype(NamedTuple):
    """How a cuBLAS call spells one data type: the routine letter and the pointer cast."""

    #: The BLAS letter of the data type (``D`` for ``double``).
    letter: str
    #: Cast for a pointer operand, empty for a real type.
    cast: str

    def routine(self, name: str) -> str:
        return f"cublas{self.letter}{name}"

    def pointer(self, connector: str) -> str:
        return f"{self.cast}{connector}"


def cublas_dtype(dtype: dtypes.typeclass) -> CublasDtype | None:
    """The cuBLAS spelling of ``dtype``, or None if cuBLAS has no routines for it."""
    letter = blas_prefix(dtype)
    if letter is None:
        return None
    cuda_type = cublas_type_metadata(dtype)[1]
    cast = f"({cuda_type}*)" if dtype.is_complex() else ""
    return CublasDtype(letter, cast)


class CublasScales(NamedTuple):
    """The scale arguments of one vendor call."""

    #: Host declarations preceding the call
    declarations: str
    #: The pointer argument of each scale, by name
    args: dict[str, str]
    #: Whether the pointers are device pointers
    device: bool


def cublas_scales(
    node: nodes.LibraryNode,
    state: "dace.SDFGState",
    sdfg: "dace.SDFG",
    call: CublasDtype,
    dtype: dtypes.typeclass,
    **values: Any,
) -> CublasScales:
    """The arguments passing the node's scales to the vendor routine, which takes every scalar by address.

    :param values: The node's property of each scale the routine takes, by name (``alpha``, ``beta``).
    """
    texts = scales(node, **values)
    if not device_scales(wired_scales(node, state, sdfg), **values):
        declarations, _ = scalar_arguments(dtype, **texts)
        return CublasScales(declarations, {name: call.pointer(f"&__{name}") for name in values}, False)
    args = {
        name: call.pointer(texts[name]) if f"_{name}" in node.in_connectors else constant_pointer(dtype, value)
        for name, value in values.items()
    }
    return CublasScales("", args, True)


def require_layout(node, *matrices: Operand) -> MatrixLayout:
    """The common row- or column-major layout of ``matrices``. The vendor libraries take nothing else, so any other
    layout is an error rather than a silent fallback."""
    layout = matrix_layout(*matrices)
    if layout is None:
        strides = [list(m.strides) for m in matrices]
        raise ValueError(
            f"{node.label}: cuBLAS/hipBLAS need every matrix in one row- or column-major layout, got strides {strides}"
        )
    return layout


def vendor_unsupported(
    node, state, sdfg, gpu_environment: type | None, dtype_connector: str, matrix_connectors: tuple[str, ...]
) -> str | None:
    """Why a CBLAS (``gpu_environment`` None) or cuBLAS call cannot run ``node``, or None: the data type of
    ``dtype_connector`` has no routine, or ``matrix_connectors`` are not in one row- or column-major layout."""
    library = "cblas" if gpu_environment is None else "cuBLAS"
    dtype = operand(node, state, sdfg, dtype_connector).desc.dtype
    if blas_prefix(dtype) is None:
        return f"{library} has no routine for {dtype}"
    matrices = [operand(node, state, sdfg, c) for c in matrix_connectors]
    if matrices and matrix_layout(*matrices) is None:
        return f"{library} needs every matrix in one row- or column-major layout, got strides {[list(m.strides) for m in matrices]}"
    return None


def cublas_call_code(environment: type, node, scales: CublasScales, routine_call: str) -> str:
    """The tasklet body running ``routine_call``: handle setup, then the call in the pointer mode of ``scales``.

    The handle is created in device pointer mode (``dace_cublas.h``), so a call passing a host address would have the
    GPU dereference it.
    """
    body = f"{scales.declarations}dace::blas::CheckCublasError({routine_call});"
    return environment.handle_setup_code(node) + (f"{body}\n" if scales.device else cublas_host_scalar_mode(body))


def cublas_host_scalar_mode(body: str) -> str:
    """``body`` with the vendor reading its scalar arguments from the host: the handle is created in device pointer
    mode (``dace_cublas.h``), so a call passing a host address would have the GPU dereference it."""
    check = "dace::blas::CheckCublasError"
    return (
        f"{check}(cublasSetPointerMode({CUBLAS_HANDLE}, CUBLAS_POINTER_MODE_HOST));\n"
        f"{body}\n"
        f"{check}(cublasSetPointerMode({CUBLAS_HANDLE}, CUBLAS_POINTER_MODE_DEVICE));\n"
    )


def folds_by_beta(beta: Any) -> bool:
    """Whether a node scaling its prior output by ``beta`` folds its result onto that output (``folds_onto_output``)."""
    return beta is not None and not symbolic.equal_valued(0, beta)
