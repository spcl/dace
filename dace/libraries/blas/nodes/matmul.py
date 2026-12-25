# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import warnings
from copy import deepcopy as dc
from math import prod
from typing import Any

import dace
from dace import properties, symbolic
from dace.libraries.blas.blas_helpers import (
    collapsed_matrix,
    collapsible,
    folds_by_beta,
    is_literal_scale,
    matrix_view,
    stepped_strides,
)


def _matrix_subset_size(subset):
    """
    Returns an operand's size in the matrix view ``SpecializeMatMul`` matched on.

    :param subset: The subset of the memlet accessing the operand.
    :return: The size in the matrix view.
    """
    return matrix_view(subset)[0]


def collapsed_operand(node, connector, size, strides):
    """The matrix a ``Gemm`` reads an N-D operand as, from the split its node declares for ``connector``, else ``None``."""
    from dace.libraries.blas.nodes.gemm import Gemm  # Avoid import loop

    if not isinstance(node, Gemm) or len(size) == 2:
        return None
    split = node.split_of(connector)
    return collapsed_matrix(size, strides, split) if split else None


def _matrix_operand(operand):
    """
    Returns a GEMM operand as ``(edge, descriptor, shape, strides)`` in its matrix view, applying
    the rule of :func:`_matrix_subset_size` so shape and strides come from the same view.

    :param operand: One of the three tuples returned by :func:`_get_matmul_operands`.
    :return: The edge, outer descriptor, and 2D shape and strides.
    """
    edge, desc, size, strides, squeezed_size, squeezed_strides = operand
    if len(size) == 2:
        return edge, desc, size, strides
    return edge, desc, squeezed_size, squeezed_strides


def compile_time_extent(extent, sdfg) -> int | None:
    """``extent`` as an integer when it is a literal or names only compile-time constants of ``sdfg``
    (``SDFG.specialize``), else ``None``.

    :param extent: A symbolic or literal extent.
    :param sdfg: The SDFG whose constants may resolve the extent's symbols.
    """
    try:
        return int(symbolic.evaluate(extent, sdfg.constants))
    except (TypeError, ValueError, KeyError, AttributeError):
        return None


def one_matrix(operand) -> bool:
    """Whether an operand :func:`_get_matmul_operands` returned has no batch dimension of an extent other than 1."""
    return all(symbolic.equal_valued(1, extent) for extent in operand[2][:-2])


def matrices_last(a, b, c) -> bool:
    """Whether the last two dimensions of every operand :func:`_get_matmul_operands` returned are its matrix, as in
    ``numpy.matmul``. Not so for a slice such as ``w[:, :, y, x]``, whose memlet has the indices as last dimensions."""
    if min(len(a[2]), len(b[2])) < 2 or len(c[2]) != max(len(a[2]), len(b[2])):
        return False
    (a_rows, a_columns), (b_rows, b_columns), wanted = a[2][-2:], b[2][-2:], c[2][-2:]
    return any(
        all(map(symbolic.provably_equal, (rows, inner, columns), (wanted[0], other_inner, wanted[1])))
        for rows, inner in ((a_rows, a_columns), (a_columns, a_rows))
        for other_inner, columns in ((b_rows, b_columns), (b_columns, b_rows))
    )


def is_gemm_shape(a, b, c) -> bool:
    """Whether the operands :func:`_get_matmul_operands` returned make a matrix-matrix product, which
    ``SpecializeMatMul`` lowers to a ``Gemm``."""
    size_a, size_b, size_c = a[4], b[4], c[4]
    if len(a[2]) == 2 and len(b[2]) == 2:
        return len(size_c) == 2
    # One matrix ``B`` for all of ``A``, whose batch, if it has one, counts its rows: ``(NQ, 1, K) @ (K, N)``
    rows_only = one_matrix(b) and (one_matrix(a) or symbolic.equal_valued(1, a[2][-2]))
    return len(size_a) == len(size_b) == len(size_c) == 2 and (rows_only or not matrices_last(a, b, c))


def _get_matmul_operands(node, state, sdfg, name_lhs="_a", name_rhs="_b", name_out="_c"):
    """Returns the matrix multiplication input edges, arrays, and shape."""
    res_lhs = None
    res_rhs = None
    res_out = None
    for edge in state.all_edges(node):
        if edge.dst_conn in [name_lhs, name_rhs]:
            size = edge.data.subset.size()
            squeezed = dc(edge.data.subset)
            squeezed_dims = squeezed.squeeze()
            squeezed_size = squeezed.size()
            outer_array = sdfg.data(dace.sdfg.find_input_arraynode(state, edge).data)
            strides = stepped_strides(outer_array, edge.data.subset)
            squeezed_strides = [s for i, s in enumerate(strides) if i in squeezed_dims] or [1]
            collapsed = collapsed_operand(node, edge.dst_conn, size, strides)
            if collapsed:
                squeezed_size, squeezed_strides = collapsed
            res = edge, outer_array, size, strides, squeezed_size, squeezed_strides
            if edge.dst_conn == name_lhs:
                res_lhs = res
            else:
                res_rhs = res
        elif edge.src_conn == name_out:
            size = edge.data.subset.size()
            squeezed = dc(edge.data.subset)
            squeezed_dims = squeezed.squeeze()
            squeezed_size = squeezed.size()
            outer_array = sdfg.data(dace.sdfg.find_output_arraynode(state, edge).data)
            strides = stepped_strides(outer_array, edge.data.subset)
            squeezed_strides = [s for i, s in enumerate(strides) if i in squeezed_dims] or [1]
            collapsed = collapsed_operand(node, name_out, size, strides)
            if collapsed:
                squeezed_size, squeezed_strides = collapsed
            res_out = edge, outer_array, size, strides, squeezed_size, squeezed_strides
    for res, name in ((res_lhs, name_lhs), (res_rhs, name_rhs), (res_out, name_out)):
        if res is None:
            raise ValueError(f'Matrix multiplication connector "{name}" not found.')
    from dace.libraries.blas.nodes.batched_matmul import BatchedMatMul  # Avoid import loop

    # A node multiplying stacks of vectors reads each vector as the matrix it multiplies as
    if isinstance(node, BatchedMatMul):
        return node.as_matrices(state, res_lhs, res_rhs, res_out)
    return res_lhs, res_rhs, res_out


def batch_stride(shape, strides, batch_dims):
    """The one stride from each matrix of a batched operand to the next, over the flattened ``batch_dims`` of the
    product: 0 for a single matrix every element reads, ``None`` when no single stride visits them all, be it a slice
    of a larger array (``a[:, 1:H + 1, 1:W + 1, :]``) or a batch stretched in some dimensions only."""
    missing = len(batch_dims) - (len(shape) - 2)
    extents, steps = [1] * missing + list(shape[:-2]), [0] * missing + list(strides[:-2])
    walked = [i for i, extent in enumerate(batch_dims) if not symbolic.equal_valued(1, extent)]
    extents, steps = [extents[i] for i in walked], [steps[i] for i in walked]
    stretched = [symbolic.equal_valued(1, extent) for extent in extents]
    if all(stretched):
        return 0
    return steps[-1] if not any(stretched) and collapsible(extents, steps, 0, len(steps)) else None


def _get_batchmm_opts(a_shape, a_strides, b_shape, b_strides, c_shape, c_strides) -> dict[str, Any]:
    """
    Detects whether a matrix multiplication is a batched matrix multiplication
    and returns its parameters (strides, batch size), or an empty dictionary if
    batched multiplication is not detected.

    Supports N-dimensional tensors where all leading dimensions (except last 2) are treated
    as batch dimensions. For example:
    - [b, m, k] @ [b, k, n] -> [b, m, n]
    - [b1, b2, m, k] @ [b1, b2, k, n] -> [b1, b2, m, n]  (flattened to [b1*b2, m, k])
    - [b, m, k] @ [k, n] -> [b, m, n]
    - [m, k] @ [b, k, n] -> [b, m, n]

    :param a_shape: Shape of the first tensor.
    :param a_strides: Strides of the first tensor.
    :param b_shape: Shape of the second tensor.
    :param b_strides: Strides of the second tensor.
    :param c_shape: Shape of the output tensor (optional).
    :param c_strides: Strides of the output tensor (optional).
    :return: A dictionary with the following keys: sa,sb,sc (strides for a, b,
             and c, see :func:`batch_stride`); and b (batch size). Empty dict if not batched.
    """
    # Both inputs must be at least 2D, and at least one must have batch dimensions
    if len(a_shape) <= 2 and len(b_shape) <= 2:
        return {}

    # Calculate batch dimensions (all dimensions except last 2)
    a_batch_dims = a_shape[:-2] if len(a_shape) > 2 else ()
    b_batch_dims = b_shape[:-2] if len(b_shape) > 2 else ()
    c_batch_dims = c_shape[:-2] if (c_shape and len(c_shape) > 2) else ()

    # Determine the output batch shape using broadcasting rules
    # Start with the longer batch shape and validate compatibility
    if len(a_batch_dims) >= len(b_batch_dims):
        result_batch_dims = list(a_batch_dims)
        shorter_dims = b_batch_dims
        longer_dims = a_batch_dims
    else:
        result_batch_dims = list(b_batch_dims)
        shorter_dims = a_batch_dims
        longer_dims = b_batch_dims

    # Validate broadcasting compatibility for batch dimensions
    if shorter_dims:
        offset = len(longer_dims) - len(shorter_dims)
        for i, (s_dim, l_dim) in enumerate(zip(shorter_dims, longer_dims[offset:])):
            res = symbolic.equal(s_dim, l_dim)
            if res is False and s_dim != 1 and l_dim != 1:
                raise ValueError(f"Batch dimension mismatch: {s_dim} vs {l_dim} at position {i}")
            if res is None:
                warnings.warn(f"Batch dimension {s_dim} may not match {l_dim} at position {i}", UserWarning)
            # Use the non-1 dimension for broadcasting
            if s_dim == 1 and l_dim != 1:
                result_batch_dims[offset + i] = l_dim
            elif l_dim == 1 and s_dim != 1:
                result_batch_dims[offset + i] = s_dim

    # Calculate total flattened batch size
    batch_size = prod(result_batch_dims) if result_batch_dims else 1

    if c_shape and len(c_shape) > 2:
        # Validate output batch dimensions
        for i, (c_dim, r_dim) in enumerate(zip(c_batch_dims, result_batch_dims)):
            res = symbolic.equal(c_dim, r_dim)
            if res is False:
                raise ValueError(f"Output batch dimension mismatch: {c_dim} vs {r_dim} at position {i}")

    if batch_size == 1 and not result_batch_dims:
        return {}

    return {
        "sa": batch_stride(a_shape, a_strides, result_batch_dims),
        "sb": batch_stride(b_shape, b_strides, result_batch_dims),
        "sc": batch_stride(c_shape, c_strides, result_batch_dims) if c_shape else None,
        "b": batch_size,
        "batch_dims": result_batch_dims,
    }


def densify_matrix_operands(node: dace.nodes.LibraryNode, state: dace.SDFGState, sdfg: dace.SDFG) -> None:
    """Copy every input whose matrix view has no unit stride, or whose matrices no single stride visits
    (:func:`batch_stride`), into a dense transient read by ``node`` instead. BLAS needs both, and a copy made before
    lowering does not survive: simplify turns a copy of a slice such as ``w[:, :, 1, 2]`` back into a view of it."""
    from dace.libraries.blas.blas_helpers import packed_unit_extent
    from dace.libraries.blas.nodes.batched_matmul import BatchedMatMul

    lhs, rhs, out = _get_matmul_operands(node, state, sdfg)
    batched = isinstance(node, BatchedMatMul)
    view = (lambda operand: operand[:4]) if batched else _matrix_operand
    batch = _get_batchmm_opts(*lhs[2:4], *rhs[2:4], *out[2:4]) if batched else {}
    for operand, walk in ((lhs, "sa"), (rhs, "sb")):
        edge, desc, shape, strides = view(operand)
        one_stride = not batch or batch[walk] is not None
        if one_stride and any(stride == 1 for stride in packed_unit_extent(shape, strides)[-2:]):
            continue
        name, dense = sdfg.add_transient(
            f"{edge.data.data}_dense", shape, desc.dtype, storage=desc.storage, find_new_name=True
        )
        copy = state.add_access(name)
        whole = dace.subsets.Range.from_array(dense)
        into = dace.Memlet(data=edge.data.data, subset=dc(edge.data.subset), other_subset=whole)
        state.add_edge(edge.src, edge.src_conn, copy, None, into)
        state.add_edge(copy, None, node, edge.dst_conn, dace.Memlet.from_array(name, dense))
        state.remove_edge(edge)


def _get_codegen_gemm_opts(node, state, sdfg, adesc, bdesc, cdesc, alpha, beta, cdtype, func) -> dict[str, Any]:
    """Get option map for GEMM code generation (with column-major order)."""
    # Avoid import loops
    from dace.codegen.common import sym2cpp
    from dace.libraries.blas.blas_helpers import get_gemm_opts, packed_unit_extent
    from dace.libraries.blas.nodes.batched_matmul import BatchedMatMul

    densify_matrix_operands(node, state, sdfg)
    # M/N/K and the leading dimensions come from the matrix view the dispatcher matched. A batched
    # product keeps its batch dimensions, which that view's squeeze would fold into rows: the
    # (A, 1, B) row block an ``abij,ab->aij`` einsum lowers to became an (A, B) matrix, and every batch
    # multiplied the same rows. The pure expansion already reads the raw operands.
    adata, bdata, cdata = _get_matmul_operands(node, state, sdfg)
    view = (lambda operand: operand[:4]) if isinstance(node, BatchedMatMul) else _matrix_operand
    _, _, ashape, astride = view(adata)
    _, _, bshape, bstride = view(bdata)
    _, _, cshape, cstride = view(cdata)

    if node.transA:
        ashape = [*ashape[:-2], ashape[-1], ashape[-2]]
        astride = [*astride[:-2], astride[-1], astride[-2]]
    if node.transB:
        bshape = [*bshape[:-2], bshape[-1], bshape[-2]]
        bstride = [*bstride[:-2], bstride[-1], bstride[-2]]

    opt = get_gemm_opts(
        packed_unit_extent(ashape, astride), packed_unit_extent(bshape, bstride), packed_unit_extent(cshape, cstride)
    )
    bopt = _get_batchmm_opts(ashape, astride, bshape, bstride, cshape, cstride)

    opt["x"] = "_a"
    opt["y"] = "_b"
    opt["xdtype"] = adesc.dtype
    opt["ydtype"] = bdesc.dtype
    opt["cdtype"] = cdesc.dtype
    opt["M"] = sym2cpp(ashape[-2])
    opt["N"] = sym2cpp(bshape[-1])
    opt["K"] = sym2cpp(ashape[-1])
    opt["lda"] = sym2cpp(opt["lda"])
    opt["ldb"] = sym2cpp(opt["ldb"])
    opt["ldc"] = sym2cpp(opt["ldc"])

    if opt["swap"]:
        if bopt:
            bopt["sa"], bopt["sb"] = bopt["sb"], bopt["sa"]
        opt["lda"], opt["ldb"] = opt["ldb"], opt["lda"]
        opt["x"], opt["y"] = opt["y"], opt["x"]
        opt["xdtype"], opt["ydtype"] = opt["ydtype"], opt["xdtype"]
        opt["ta"], opt["tb"] = opt["tb"], opt["ta"]
        opt["M"], opt["N"] = opt["N"], opt["M"]

    opt["alpha"] = alpha
    opt["beta"] = beta
    opt["dtype"] = cdtype
    opt["func"] = func
    if bopt:
        opt["stride_a"] = sym2cpp(bopt["sa"])
        opt["stride_b"] = sym2cpp(bopt["sb"])
        opt["stride_c"] = sym2cpp(bopt["sc"])
        opt["BATCH"] = sym2cpp(bopt["b"])
    else:
        opt["BATCH"] = None

    return opt


def specialization(a, b, c) -> str | None:
    """What :class:`SpecializeMatMul` lowers a product of operands ``a``, ``b`` into ``c`` to (``_get_matmul_operands``
    tuples): ``gemm``, ``batched``, ``gemv``, ``gemvt``, ``dot``, or ``None`` for shapes it has no lowering for."""
    size_a, size_b, size_c = a[4], b[4], c[4]
    # A degenerate operand dimension is squeezed with a unit batch, so also check the output
    is_batched = len(size_a) >= 3 or len(size_b) >= 3 or (len(size_c) >= 3 and (len(a[2]) >= 3 or len(b[2]) >= 3))
    # Squeezing a unit dimension makes a matrix look like a vector: only a one-element result is a dot product
    rank_a, rank_b = len(size_a), len(size_b)
    squeezed = rank_a == rank_b == 1 and not all(symbolic.equal_valued(1, extent) for extent in size_c)
    if squeezed:
        rank_a, rank_b = len(a[2]), len(b[2])
    if (squeezed and rank_a == rank_b == 2) or is_gemm_shape(a, b, c):
        return "gemm"
    if is_batched and len(size_a) >= 2 and len(size_b) >= 2:
        return "batched"
    # Without its unit dimensions a stack of vectors looks like a matrix, ``(I, J, K) @ (K, 1)``, and a column times a row
    # like two vectors, ``(1, M, 1) @ (1, N)``
    if (squeezed or not (one_matrix(a) and one_matrix(b))) and matrices_last(a, b, c):
        return "batched"
    if rank_a == 2 and rank_b == 1:
        return "gemv"
    if rank_a == 1 and rank_b == 2:
        return "gemvt"
    if rank_a == 1 and rank_b == 1:
        return "dot"
    return None


def specialized_type(node, state, sdfg) -> type | None:
    """The library node class :class:`SpecializeMatMul` lowers ``node`` to."""
    from dace.libraries.blas.nodes.batched_matmul import BatchedMatMul
    from dace.libraries.blas.nodes.dot import Dot
    from dace.libraries.blas.nodes.gemm import Gemm
    from dace.libraries.blas.nodes.gemv import Gemv

    kinds = {"gemm": Gemm, "batched": BatchedMatMul, "gemv": Gemv, "gemvt": Gemv, "dot": Dot}
    return kinds.get(specialization(*_get_matmul_operands(node, state, sdfg)))


def adds_without_conflict(node, state, output) -> bool:
    """Whether ``node`` adds a product with no ``beta`` term to its ``output`` edge, and nothing else writes there."""
    from dace.codegen.targets.cpp import is_write_conflicted  # Avoid import loop
    from dace.frontend.operations import detect_reduction_type

    return (
        output.data.wcr is not None
        and detect_reduction_type(output.data.wcr) == dace.dtypes.ReductionType.Sum
        and is_literal_scale(node, "beta", node.beta, 0)
        and not is_write_conflicted(state, output)
    )


@dace.library.expansion
class SpecializeMatMul(dace.transformation.transformation.ExpandTransformation):
    environments = []
    # The node it becomes places the value beta scales
    reads_prior_operand = True

    @staticmethod
    def expansion(node, state, sdfg):
        a, b, c = _get_matmul_operands(node, state, sdfg)
        kind = specialization(a, b, c)

        if kind == "gemm":
            # Matrix and matrix -> GEMM
            from dace.libraries.blas.nodes.gemm import Gemm

            beta = node.beta
            cin = "_c" in node.in_connectors
            if adds_without_conflict(node, state, c[0]):
                # Nothing else writes the output meanwhile: the product adds to it in place, with no scratch to fold
                beta = 1
                for hop in state.memlet_path(c[0]):
                    hop.data.wcr = None
            gemm = Gemm(
                node.name + "gemm",
                location=node.location,
                alpha=node.alpha,
                beta=beta,
                cin=cin,
                transA=node.transA,
                transB=node.transB,
            )
            return gemm
        elif kind == "batched":
            # Batched matrix multiplication with broadcasting support
            # Handles: [b, m, k] @ [b, k, n], [b, m, k] @ [k, n], [m, k] @ [b, k, n], [b1, b2, m, k] @ [b1, b2, k, n], etc.
            from dace.libraries.blas.nodes.batched_matmul import BatchedMatMul

            result = BatchedMatMul(node.name + "bmm", location=node.location)
            result.transA, result.transB = node.transA, node.transB
        elif kind == "gemv":
            # Matrix and vector -> GEMV.  ``transA`` flows through:
            # Fortran ``MATMUL(TRANSPOSE(A), v)`` arrives with the
            # node's ``transA=True`` flag, A is read as the
            # un-transposed (k, m) box, and Gemv treats it as A^T
            # via the BLAS transpose flag.
            from dace.libraries.blas.nodes.gemv import Gemv

            # Rename inputs to match dot naming
            a[0].dst_conn = "_A"
            b[0].dst_conn = "_x"
            c[0].src_conn = "_y"
            result = Gemv(node.name + "gemv", location=node.location, transA=node.transA)
        elif kind == "gemvt":
            # Vector and matrix -> GEMV with transposed matrix.
            # ``node.transA`` flipping the second operand
            # corresponds to ``v @ A^T``; XOR with the implicit
            # vector-side transpose so the BLAS flag carries the
            # net effect.
            from dace.libraries.blas.nodes.gemv import Gemv

            # Rename inputs to match dot naming
            a[0].dst_conn = "_x"
            b[0].dst_conn = "_A"
            c[0].src_conn = "_y"
            result = Gemv(node.name + "gemvt", location=node.location, transA=not node.transB)
        elif kind == "dot":
            # Vector and vector -> dot product
            from dace.libraries.blas.nodes.dot import Dot

            wired = {"_alpha", "_beta"} & set(node.in_connectors)
            if wired or not (symbolic.equal_valued(1, node.alpha) and symbolic.equal_valued(0, node.beta)):
                raise NotImplementedError(f"{node.label}: Dot takes no alpha or beta")
            # Rename inputs to match dot naming
            a[0].dst_conn = "_x"
            b[0].dst_conn = "_y"
            c[0].src_conn = "_result"
            result = Dot(node.name + "dot", location=node.location)
        else:
            raise NotImplementedError(f"Matrix multiplication not implemented for shapes: {a[4]} and {b[4]}")

        if kind in ("gemv", "gemvt"):
            for edge in state.in_edges_by_connector(node, "_c"):
                edge.dst_conn = result.prior_operand
                result.add_in_connector(result.prior_operand, force=True)
        result.alpha = node.alpha
        result.beta = node.beta
        if hasattr(result, "alpha_input") and "_alpha" in node.in_connectors:
            result.alpha_input = True
        if hasattr(result, "beta_input") and "_beta" in node.in_connectors:
            result.beta_input = True
        return result


@dace.library.node
class MatMul(dace.sdfg.nodes.LibraryNode):
    """This is a "meta-node" which delegates to different implementations of
    matrix multiplication in the mathematical sense to the appropriate
    computational operators, namely GEMM, batched matrix multiplication,
    GEMV, and DOT."""

    operand_subsets = "squeeze"
    prior_operand = "_c"

    def operand_dims(self, connector, subset, array, operand, state=None):
        if state is not None and isinstance(subset, dace.subsets.Range):
            from dace.libraries.blas.nodes.batched_matmul import BatchedMatMul

            in_conns = {edge.dst_conn for edge in state.in_edges(self)}
            out_edges = list(state.out_edges(self))
            if {"_a", "_b"} <= in_conns and any(edge.src_conn == "_c" for edge in out_edges):
                batched = specialized_type(self, state, state.sdfg) is BatchedMatMul
            else:
                batched = any(edge.src_conn == "_c" and len(edge.data.subset) >= 3 for edge in out_edges)
            if batched and len(subset.size()) != len(operand.shape):
                return None
        return super().operand_dims(connector, subset, array, operand, state=state)

    # Global properties
    implementations = {
        "specialize": SpecializeMatMul,
    }
    default_implementation = "specialize"
    coefficient_properties = {"_alpha": "alpha", "_beta": "beta"}
    composed_coefficients = frozenset({"_alpha", "_beta"})

    alpha = properties.Property(
        allow_none=False,
        default=1,
        category="Semantics",
        desc="A scalar which will be multiplied with A @ B before adding C",
    )

    def folds_onto_output(self) -> bool:
        return folds_by_beta(self.beta)

    beta = properties.Property(
        allow_none=False,
        default=0,
        category="Semantics",
        desc="A scalar which will be multiplied with C before adding C",
    )
    transA = properties.Property(dtype=bool, default=False, desc="Whether to transpose A before multiplying")
    transB = properties.Property(dtype=bool, default=False, desc="Whether to transpose B before multiplying")

    def __init__(self, name, location=None, alpha=1, beta=0, transA=False, transB=False):
        self.alpha = alpha
        self.beta = beta
        self.transA = transA
        self.transB = transB
        super().__init__(name, location=location, inputs={"_a", "_b"}, outputs={"_c"})
