# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import itertools
import math
import warnings
from copy import deepcopy as dc
from typing import Any

import numpy as np

import dace.library
import dace.sdfg.nodes
from dace import SDFG, SDFGState, cpf_lowering, dtypes, properties
from dace import data as dt
from dace import memlet as mm
from dace.codegen.common import global_code_id
from dace.frontend.common import op_repository as oprepo
from dace.libraries import hip_dialect
from dace.libraries.blas import blas_helpers, environments
from dace.libraries.blas.blas_helpers import (
    add_scale_scalars,
    blas_prefix,
    check_access,
    collapsed_matrix,
    device_scales,
    dtype_to_cudadatatype,
    folds_by_beta,
    host_scale,
    matrix_view,
    on_device,
    packed_unit_extent,
    reject_overlapping_output,
    stepped_strides,
    to_blastype,
    to_cublas_computetype,
    wired_scales,
)
from dace.libraries.blas.nodes.matmul import (
    _get_codegen_gemm_opts,
    _get_matmul_operands,
    _matrix_operand,
    _matrix_subset_size,
)
from dace.libraries.standard.block_reduce import (
    BLOCK_COLLECTIVE_THREADS,
    add_block_fold,
    add_block_lane_map,
)
from dace.libraries.standard.environments.cuda import CUDA
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES, free_parameters
from dace.libraries.standard.nodes.sync import Sync
from dace.libraries.standard.pure_components import counted_loop
from dace.sdfg import infer_types
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.sdfg.symbol_scopes import declare_parent_symbols
from dace.symbolic import equal, equal_valued, pystr_to_symbolic, symstr
from dace.transformation.transformation import ExpandTransformation


def _is_complex(dtype):
    if isinstance(dtype, dtypes.typeclass):
        return dtype.is_complex()
    else:
        return dtype in [np.complex64, np.complex128]


def _cast_to_dtype_str(value, dtype: dace.dtypes.typeclass) -> str:
    if _is_complex(dtype) and _is_complex(type(value)):
        raise ValueError("Cannot use complex beta with non-complex array")

    if _is_complex(dtype):
        cast_value = complex(value)

        return f"dace.{dace.dtype_to_typeclass(dtype).to_string()}({cast_value.real}, {cast_value.imag})"
    else:
        return f"dace.{dace.dtype_to_typeclass(dtype).to_string()}({value})"


def _host_value_expr(conn: str) -> str:
    """C expression that reads the value of a host coefficient connector.

    A runtime coefficient is wired as a single-element access (``_alpha[0]``) of a host ``Scalar`` or
    a host length-1 array (a device one is copied into a host scalar first). Either way the connector reaches the expansion by value (a scalar
    reference, ``const T&``), so the connector name is the value and is used directly -- a ``[0]``
    subscript would be applied to a non-array reference and fails to compile.

    :param conn: The tasklet-visible connector name of the coefficient.
    :return: A C expression evaluating to the scalar coefficient value.
    """
    return conn


def _host_coeff(
    var: str, conn: str, prop: Any, desc: dt.Data | None, arr_prefix: str, dtype: dtypes.typeclass, cdtype: str
) -> tuple[str, str]:
    """Render a host-pointer-mode coefficient for the GPU BLAS call.

    A wired runtime host scalar is read by value and composed multiplicatively with the compile-time
    ``prop`` (the identity in the usual runtime case); otherwise ``prop`` is inlined (the existing
    behavior). cuBLAS always dereferences the coefficient through a pointer, so the value is
    materialized into a host local and its address is passed.

    :param var: Name of the host local to declare (for example ``__alpha``).
    :param conn: The coefficient connector name (for example ``_alpha``), without the copy prefix.
    :param prop: The compile-time coefficient property (number, complex, or symbol).
    :param desc: The wired runtime scalar descriptor, or ``None`` when the coefficient is compile-time.
    :param arr_prefix: Connector-name prefix used when A/B/C are staged to the GPU (``_conn`` or ``''``).
    :param dtype: The element type of the coefficient.
    :param cdtype: The C type name the BLAS call expects the pointer cast to.
    :return: A ``(declaration, pointer_argument)`` pair for the emitted code.
    """
    if desc is not None:
        val = _host_value_expr(f"{arr_prefix}{conn}")
        if equal_valued(1, prop):
            rhs = val
        elif _is_complex(dtype):
            raise NotImplementedError(
                f"Gemm GPU host pointer mode: a non-unit complex coefficient "
                f"composed with a runtime {conn} scalar is unsupported."
            )
        else:
            rhs = f"{dtype.ctype}({prop}) * {val}"
        decl = f"{dtype.ctype} {var} = {rhs};\n"
    elif isinstance(prop, complex):
        decl = f"{dtype.ctype} {var} = {dtype.ctype}({prop.real}, {prop.imag});\n"
    else:
        decl = f"{dtype.ctype} {var} = {dtype.ctype}({prop});\n"
    return decl, f"({cdtype} *)&{var}"


def device_coeff(
    conn: str, prop: Any, desc: dt.Data | None, arr_prefix: str, cdtype: str, constants: dict[float, str]
) -> str:
    """Render a device-pointer-mode coefficient for the GPU BLAS call.

    A wired runtime GPU length-1 array is passed straight through as a device pointer (never copied
    host to device). A compile-time ``0``/``1`` uses the preallocated device constant so it can
    coexist with a device-scalar partner under the single handle-wide device pointer mode. Scaling a
    device scalar host-side, or materializing an arbitrary compile-time constant as a device scalar,
    is out of scope for this prototype.

    :param conn: The coefficient connector name (for example ``_alpha``), without the copy prefix.
    :param prop: The compile-time coefficient property (number, complex, or symbol).
    :param desc: The wired runtime scalar descriptor, or ``None`` when the coefficient is compile-time.
    :param arr_prefix: Connector-name prefix used when A/B/C are staged to the GPU (``_conn`` or ``''``).
    :param cdtype: The C type name the BLAS call expects the pointer cast to.
    :param constants: Mapping from ``0.0``/``1.0`` to the corresponding preallocated device constant.
    :return: The device-pointer argument for the emitted code.
    """
    if desc is not None:
        if not equal_valued(1, prop):
            raise NotImplementedError(
                f"Gemm GPU device pointer mode: a runtime {conn} device scalar "
                f"cannot be scaled host-side by a non-unit coefficient ({prop})."
            )
        return f"({cdtype} *){arr_prefix}{conn}"
    if prop in constants:
        return constants[prop]
    raise NotImplementedError(
        f"Gemm GPU device pointer mode: compile-time {conn}={prop} would need a "
        f"device scalar; only 0/1 are supported next to a device-scalar coefficient."
    )


def _cblas_coeff(var: str, conn: str, prop: Any, desc: dt.Data | None, dtype: dtypes.typeclass) -> str:
    """Render a host declaration of an effective CBLAS coefficient.

    The declared local holds the compile-time ``prop``, times the wired runtime host scalar when one
    is present (composed multiplicatively, mirroring ``symm._coeff_decl``).

    :param var: Name of the host local to declare (for example ``__alpha``).
    :param conn: The coefficient connector name (for example ``_alpha``).
    :param prop: The compile-time coefficient property (number, complex, or symbol).
    :param desc: The wired runtime scalar descriptor, or ``None`` when the coefficient is compile-time.
    :param dtype: The element type of the coefficient.
    :return: A C declaration statement for the effective coefficient local.
    """
    if isinstance(prop, complex):
        lit = f"{dtype.ctype}({prop.real}, {prop.imag})"
    else:
        lit = f"{dtype.ctype}({prop})"
    if desc is None:
        return f"{dtype.ctype} {var} = {lit};\n"
    val = _host_value_expr(conn)
    if equal_valued(1, prop):
        return f"{dtype.ctype} {var} = {val};\n"
    return f"{dtype.ctype} {var} = {lit} * {val};\n"


def _operand_window(edge, desc, shape, strides, split=0):
    """
    The inner descriptor of a GEMM operand, and how its matrix view is indexed. An operand squeezed into its
    matrix view (an ``(NQ, 1, NP)`` reshape) keeps the memlet's whole window, so the connector stays the container
    it is connected to rather than becoming a view of it.

    :return: The shape and strides of the connector, and a function from a matrix row and column, each a list of the
             positions in the dimensions it stands for (or one position in their row-major flattening), to its index.
    """
    window = edge.data.subset.size()
    if len(window) == 2:
        return shape, strides, lambda row, col: f"{row[0]}, {col[0]}"
    if split:
        # An N-D box read as a matrix: a row (column) is the row-major flattening of the dimensions before
        # (from) ``split``
        def unflatten(positions: list[str], dims: range) -> list[str]:
            if len(positions) == len(dims):
                return positions
            [position] = positions
            below = 1
            parts = []
            for dim in reversed(dims):
                parts.append(f"({position} // ({symstr(below)})) % ({symstr(window[dim])})")
                below = below * window[dim]
            return parts[::-1]

        def box_index(row: list[str], col: list[str]) -> str:
            return ", ".join(unflatten(row, range(split)) + unflatten(col, range(split, len(window))))

        return window, stepped_strides(desc, edge.data.subset), box_index
    _, dims = matrix_view(edge.data.subset)

    def index(row: list[str], col: list[str]) -> str:
        idx = ["0"] * len(window)
        idx[dims[0]], idx[dims[1]] = row[0], col[0]
        return ", ".join(idx)

    return window, stepped_strides(desc, edge.data.subset), index


def matrix_dimensions(window: list, shape: list, split: int) -> tuple[list, list]:
    """The extents of the box dimensions that are the rows, and of those that are the columns, of an operand."""
    if split and len(window) > 2:
        return list(window[:split]), list(window[split:]) or [shape[1]]
    return [shape[0]], [shape[1]]


def shared_dimensions(extent, first: list, second: list) -> list:
    """The extents to walk a matrix dimension of ``extent`` by: those of the box dimensions it stands for when both
    operands have the same ones, else ``extent`` alone. With an index per dimension a write shows which iteration owns it,
    and the innermost loop has no division."""
    if len(first) == len(second) and all(equal(a, b) is True for a, b in zip(first, second)):
        return first
    return [extent]


@dace.library.expansion
class ExpandGemmPure(ExpandTransformation):
    environments = []
    # A loop nest over the operands: code a kernel's thread runs as well as the host does.
    runs_inside_kernel = True

    @staticmethod
    def make_sdfg(node, parent_state, parent_sdfg, rowwise=False):
        sdfg = dace.SDFG(node.label + "_sdfg")

        adata, bdata, cdata = _get_matmul_operands(node, parent_state, parent_sdfg)
        edge_a, outer_array_a, shape_a, strides_a = _matrix_operand(adata)
        edge_b, outer_array_b, shape_b, strides_b = _matrix_operand(bdata)
        edge_c, outer_array_c, _, strides_c = _matrix_operand(cdata)

        dtype_a = outer_array_a.dtype.type
        dtype_b = outer_array_b.dtype.type
        dtype_c = dace.dtype_to_typeclass(np.result_type(dtype_a, dtype_b).type)

        if node.transA:
            trans_shape_a = list(reversed(shape_a))
        else:
            trans_shape_a = shape_a

        if node.transB:
            trans_shape_b = list(reversed(shape_b))
        else:
            trans_shape_b = shape_b

        if len(trans_shape_a) != 2 or len(trans_shape_b) != 2:
            raise SyntaxError("Matrix sizes must match")
        res = equal(trans_shape_a[1], trans_shape_b[0])
        if res is None:
            warnings.warn(
                f"First matrix columns {trans_shape_a[1]} may not match second matrix rows {trans_shape_b[0]}",
                UserWarning,
            )
        elif not res:
            raise SyntaxError("Matrix sizes must match")
        M, K, N = trans_shape_a[0], trans_shape_a[1], trans_shape_b[1]
        shape_c = (M, N)

        storage = outer_array_a.storage

        window_a, strides_a, index_a = _operand_window(edge_a, outer_array_a, shape_a, strides_a, node.a_split)
        window_b, strides_b, index_b = _operand_window(edge_b, outer_array_b, shape_b, strides_b, node.b_split)
        window_c, strides_c, index_c = _operand_window(edge_c, outer_array_c, shape_c, strides_c, node.c_split)
        # The box dimensions behind the rows and the columns of each operand
        rows_a, cols_a = matrix_dimensions(window_a, shape_a, node.a_split)
        rows_b, cols_b = matrix_dimensions(window_b, shape_b, node.b_split)
        rows_c, cols_c = matrix_dimensions(window_c, shape_c, node.c_split)
        if node.transA:
            rows_a, cols_a = cols_a, rows_a
        if node.transB:
            rows_b, cols_b = cols_b, rows_b
        dims_m, dims_k = shared_dimensions(M, rows_a, rows_c), shared_dimensions(K, cols_a, rows_b)
        dims_n = shared_dimensions(N, cols_b, cols_c)
        declare_parent_symbols(
            sdfg,
            parent_sdfg,
            [
                window_a,
                window_b,
                window_c,
                strides_a,
                strides_b,
                strides_c,
                outer_array_a.shape,
                outer_array_b.shape,
                outer_array_c.shape,
                M,
                K,
                N,
                node.alpha,
                node.beta,
            ],
            parent_state,
            node,
        )
        # The operands' own typeclasses: ``add_array`` maps only numpy's scalar types, not ``ml_dtypes``' bfloat16.
        _, array_a = sdfg.add_array(
            "_a", window_a, outer_array_a.dtype, strides=strides_a, storage=outer_array_a.storage
        )
        _, array_b = sdfg.add_array(
            "_b", window_b, outer_array_b.dtype, strides=strides_b, storage=outer_array_b.storage
        )
        _, array_c = sdfg.add_array("_c", window_c, dtype_c, strides=strides_c, storage=outer_array_c.storage)

        # Runtime coefficients: wired ``_alpha`` / ``_beta`` compose with the properties
        scalars = wired_scales(node, parent_state, parent_sdfg)
        add_scale_scalars(sdfg, node, parent_state, parent_sdfg)
        rt_alpha = "_alpha" in scalars
        rt_beta = "_beta" in scalars

        if rt_alpha:
            if equal_valued(1, node.alpha):
                mul_program = "__out = __alpha * __a * __b"
            else:
                mul_program = f"__out = {_cast_to_dtype_str(node.alpha, dtype_a)} * __alpha * __a * __b"
        elif equal_valued(1, node.alpha):
            mul_program = "__out = __a * __b"
        else:
            mul_program = f"__out = {_cast_to_dtype_str(node.alpha, dtype_a)} * __a * __b"

        if equal_valued(1, node.beta) and not rt_beta:
            state = sdfg.add_state(node.label + "_state")
        else:
            init_state = sdfg.add_state(node.label + "_initstate")
            state = sdfg.add_state_after(init_state, node.label + "_state")

        def iterators(names: list[str], dims: list[list]) -> list[list[str]]:
            """One parameter per extent of each group of ``dims``, named after the group's name."""
            wanted = [
                [name] if len(group) == 1 else [f"{name}_{i}" for i in range(len(group))]
                for name, group in zip(names, dims)
            ]
            free = iter(free_parameters([n for group in wanted for n in group], [*sdfg.arrays.values(), node]))
            return [[next(free) for name in group] for group in wanted]

        def ranges(*groups: tuple[list[str], list]) -> dict[str, str]:
            return {i: f"0:{symstr(size)}" for names, dims in groups for i, size in zip(names, dims)}

        rows, cols, inner = iterators(["__i0", "__i1", "__i2"], [dims_m, dims_n, dims_k])
        init_rows, init_cols = iterators(["_o0", "_o1"], [dims_m, dims_n])

        # The rows are shared out whole: one dimension of them alone may be short. Only a schedule can say so, and the
        # maps get one after the expansion: outside every map and with host operands it is the parallel loop
        host = all(
            array.storage not in GPU_RESIDENT_STORAGES for array in (outer_array_a, outer_array_b, outer_array_c)
        )
        schedule = dtypes.ScheduleType.Default
        if len(rows) > 1 and host and infer_types.enclosing_schedules(parent_state, node) == [None]:
            schedule = dtypes.ScheduleType.CPU_Multicore(collapse=len(rows))

        def add_map(where: dace.SDFGState, *args, **kwargs) -> dace.sdfg.nodes.MapEntry:
            _, entry, _ = where.add_mapped_tasklet(*args, external_edges=True, schedule=schedule, **kwargs)
            return entry

        mul_out = "_c"
        output_nodes = None

        # Initialization / beta map
        if rt_beta:
            # Runtime beta: always take the scale path (its value is unknown at build time),
            # composing the ``_beta`` connector with any compile-time ``beta`` property.
            if equal_valued(1, node.beta):
                add_program = "__y = (__beta * __c)"
            else:
                add_program = f"__y = ({_cast_to_dtype_str(node.beta, dtype_a)} * __beta * __c)"
            if list(shape_c) == [M, N]:
                memlet_idx = index_c(rows, cols)
            elif list(shape_c) == [1, N]:
                memlet_idx = f"0, {cols[0]}"
            elif list(shape_c) == [M, 1]:
                memlet_idx = f"{rows[0]}, 0"
            elif list(shape_c) == [N]:
                memlet_idx = cols[0]
            else:
                raise ValueError(f"Could not broadcast input _c to ({M}, {N})")
            add_map(
                init_state,
                "gemm_init",
                ranges((rows, dims_m), (cols, dims_n)),
                {
                    "__c": dace.Memlet.simple("_c", memlet_idx),
                    "__beta": dace.Memlet.simple("_beta", "0"),
                },
                add_program,
                {"__y": dace.Memlet.simple("_c", index_c(rows, cols))},
            )
        elif equal_valued(0, node.beta):
            add_map(
                init_state,
                "gemm_init",
                ranges((init_rows, dims_m), (init_cols, dims_n)),
                {},
                "out = 0",
                {"out": dace.Memlet.simple(mul_out, index_c(init_rows, init_cols))},
            )
        elif equal_valued(1, node.beta):
            # Do nothing for initialization, only update the values
            pass
        else:
            # Beta map
            add_program = f"__y = ({_cast_to_dtype_str(node.beta, dtype_a)} * __c)"

            # manually broadcasting C to [M, N]
            if list(shape_c) == [M, N]:
                memlet_idx = index_c(rows, cols)
            elif list(shape_c) == [1, N]:
                memlet_idx = f"0, {cols[0]}"
            elif list(shape_c) == [M, 1]:
                memlet_idx = f"{rows[0]}, 0"
            elif list(shape_c) == [N]:
                memlet_idx = cols[0]
            else:
                raise ValueError(f"Could not broadcast input _c to ({M}, {N})")

            add_map(
                init_state,
                "gemm_init",
                ranges((rows, dims_m), (cols, dims_n)),
                {
                    "__c": dace.Memlet.simple("_c", memlet_idx),
                },
                add_program,
                {"__y": dace.Memlet.simple("_c", index_c(rows, cols))},
            )

        # Multiplication map. The default (``rowwise=False``) form is a single 3D
        # ``(M, N, K)`` map whose K axis is the per-element WCR contraction. The row-wise
        # (ikj) form instead puts K as the MIDDLE param ``(M, K, N)`` and then peels the map
        # apart with MapExpansion, making the inner (k, j) maps Sequential: this yields
        # ``for i (parallel): for k (seq): for j (vector)`` -- i.e. ``C[i,:] += A[i,k]*B[k,:]``,
        # a vectorizable row update with a sequential K accumulation -- instead of a per-element
        # inner-K reduction. Used by canonicalize for known-small GEMMs, where a loop of tiny
        # BLAS calls is pure overhead and a fusible/vectorizable nest is faster.
        if rowwise:
            mult_entry = add_map(
                state,
                "gemm",
                ranges((rows, dims_m), (inner, dims_k), (cols, dims_n)),
                {
                    "__a": dace.Memlet.simple("_a", index_a(inner, rows) if node.transA else index_a(rows, inner)),
                    "__b": dace.Memlet.simple("_b", index_b(cols, inner) if node.transB else index_b(inner, cols)),
                    **({"__alpha": dace.Memlet.simple("_alpha", "0")} if rt_alpha else {}),
                },
                mul_program,
                {"__out": dace.Memlet.simple(mul_out, index_c(rows, cols), wcr_str="lambda x, y: x + y")},
                output_nodes=output_nodes,
            )
            # Peel into i / k / j maps; inner (k, j) become Sequential (the MapExpansion
            # default), leaving the outer i-map parallel.
            from dace.transformation.dataflow.map_expansion import MapExpansion

            if len(rows) > 1:
                _, mult_entry = MapExpansion.apply_to(
                    sdfg, verify=False, map_entry=mult_entry, options={"split_at": len(rows)}
                )
            MapExpansion.apply_to(sdfg, verify=False, map_entry=mult_entry)
        else:
            add_map(
                state,
                "gemm",
                ranges((rows, dims_m), (cols, dims_n), (inner, dims_k)),
                {
                    "__a": dace.Memlet.simple("_a", index_a(inner, rows) if node.transA else index_a(rows, inner)),
                    "__b": dace.Memlet.simple("_b", index_b(cols, inner) if node.transB else index_b(inner, cols)),
                    **({"__alpha": dace.Memlet.simple("_alpha", "0")} if rt_alpha else {}),
                },
                mul_program,
                {"__out": dace.Memlet.simple(mul_out, index_c(rows, cols), wcr_str="lambda x, y: x + y")},
                output_nodes=output_nodes,
            )

        return sdfg

    @staticmethod
    def expansion(node, state, sdfg):
        node.validate(sdfg, state)
        return ExpandGemmPure.make_sdfg(node, state, sdfg)


def block_tiled_gemm_code(
    ctypes: tuple[str, str, str], extents: tuple[str, str, str], at: tuple[str, str, str], result: str, lanes: int
) -> str:
    """C++ for ``C = result(sum_k A[i, k] * B[k, j])`` by one block of ``lanes`` threads, a square number: square
    tiles of A and B staged through shared memory, one element of C per lane and tile.

    :param ctypes: The C types of A, B and the accumulator.
    :param extents: ``M``, ``N`` and ``K`` as C++.
    :param at: The offsets of ``A[__gi, __bri]``, ``B[__bri, __gj]`` and ``C[__gi, __gj]`` as C++, over the
               pointers ``__a``, ``__b`` and ``__c``.
    :param result: The value stored to C, over the accumulator ``__gacc``.
    """
    tile = math.isqrt(lanes)
    if tile * tile != lanes:
        raise ValueError(f"A tiled block GEMM needs a square lane count, not {lanes}")
    (ctype_a, ctype_b, ctype), (m, n, k), (a_at, b_at, c_at) = ctypes, extents, at
    pitch = tile + 1
    stage = []
    for name, elem in (("a", ctype_a), ("b", ctype_b)):
        stage.append(
            f"alignas({elem}) __shared__ unsigned char __gs{name}_raw[{tile * pitch} * sizeof({elem})];\n"
            f"{elem} *__gs{name} = reinterpret_cast<{elem} *>(__gs{name}_raw);"
        )
    staged = "\n".join(stage)
    return f"""{{
{staged}
const long __gm = (long)({m}), __gn = (long)({n}), __gk = (long)({k});
const long __gtx = (long)threadIdx.x % {tile}, __gty = (long)threadIdx.x / {tile};
for (long __gti = 0; __gti < __gm; __gti += {tile}) {{
    for (long __gtj = 0; __gtj < __gn; __gtj += {tile}) {{
        const long __gi = __gti + __gty, __gj = __gtj + __gtx;
        {ctype} __gacc = static_cast<{ctype}>(0);
        for (long __gtk = 0; __gtk < __gk; __gtk += {tile}) {{
            {{
                const long __bri = __gtk + __gtx;
                __gsa[__gty * {pitch} + __gtx] = (__gi < __gm && __bri < __gk) ? __a[{a_at}] : static_cast<{ctype_a}>(0);
            }}
            {{
                const long __bri = __gtk + __gty;
                __gsb[__gty * {pitch} + __gtx] = (__bri < __gk && __gj < __gn) ? __b[{b_at}] : static_cast<{ctype_b}>(0);
            }}
            __syncthreads();
            for (long __gkk = 0; __gkk < {tile}; ++__gkk) {{
                __gacc = __gacc + __gsa[__gty * {pitch} + __gkk] * __gsb[__gkk * {pitch} + __gtx];
            }}
            __syncthreads();
        }}
        if (__gi < __gm && __gj < __gn) __c[{c_at}] = {result};
    }}
}}
}}"""


#: The largest extent of a small GEMM: libxsmm's bound, ``M``, ``N`` and ``K`` each at most 64.
SMALL_GEMM_EXTENT = 64


def small_gemm_shape(extents: tuple) -> tuple[int, int, int] | None:
    """``(M, N, K)`` as integers when every extent is a literal no larger than :data:`SMALL_GEMM_EXTENT`."""
    values = tuple(pystr_to_symbolic(extent) for extent in extents)
    if not all(value.is_Integer and 0 < int(value) <= SMALL_GEMM_EXTENT for value in values):
        return None
    m, n, k = (int(value) for value in values)
    return m, n, k


def block_small_gemm_code(
    ctypes: tuple[str, str, str], shape: tuple[int, int, int], at: tuple[str, str, str], result: str, lanes: int
) -> str:
    """C++ for ``C = result(sum_k A[i, k] * B[k, j])`` of a literal small shape by one block of ``lanes`` threads,
    the libxsmm way: specialized to the shape, no run-time dispatch, register blocked.

    Each work item is a column strip of ``rows`` consecutive elements of C, with ``rows`` the fewest that give every
    lane at most one item; the lanes of a warp take neighbouring columns, so loads of B and stores of C coalesce. The
    strip's accumulators stay in registers over the fully unrolled K loop, which loads each B element once for all
    of them. No shared memory and no barrier inside: the operands are read straight from memory.

    :param ctypes: The C types of A, B and the accumulator.
    :param shape: ``M``, ``N`` and ``K``.
    :param at: The offsets of ``A[__gi, __bri]``, ``B[__bri, __gj]`` and ``C[__gi, __gj]`` as C++, over the
               pointers ``__a``, ``__b`` and ``__c``.
    :param result: The value stored to C, over the accumulator ``__gacc``.
    """
    (_ctype_a, ctype_b, ctype), (m, n, k), (a_at, b_at, c_at) = ctypes, shape, at
    rows = min(m, -(-m * n // lanes))
    items = -(-m // rows) * n
    return f"""{{
for (long __gw = (long)threadIdx.x; __gw < {items}; __gw += {lanes}) {{
    const long __gj = __gw % {n}, __gi0 = (__gw / {n}) * {rows};
    {ctype} __gstrip[{rows}];
    #pragma unroll
    for (int __gr = 0; __gr < {rows}; ++__gr) __gstrip[__gr] = static_cast<{ctype}>(0);
    #pragma unroll
    for (long __bri = 0; __bri < {k}; ++__bri) {{
        const {ctype_b} __gbk = __b[{b_at}];
        #pragma unroll
        for (int __gr = 0; __gr < {rows}; ++__gr) {{
            const long __gi = __gi0 + __gr;
            if (__gi < {m}) __gstrip[__gr] = __gstrip[__gr] + __a[{a_at}] * __gbk;
        }}
    }}
    #pragma unroll
    for (int __gr = 0; __gr < {rows}; ++__gr) {{
        const long __gi = __gi0 + __gr;
        if (__gi < {m}) {{
            const {ctype} __gacc = __gstrip[__gr];
            __c[{c_at}] = {result};
        }}
    }}
}}
}}"""


@dace.library.expansion
class ExpandGemmCUDABlock(ExpandTransformation):
    """In-kernel GEMM by ONE thread block, chosen by shape.

    CUB has no GEMM, and the device-wide vendor call cannot be issued from inside a kernel. When C has more
    elements than its square tiles have steps along K, the block computes C in square shared-memory tiles, one
    element per lane (:func:`block_tiled_gemm_code`); otherwise (a long K under a small C) each element of C is
    one ``gpucub::BlockReduce`` over K (:func:`add_block_fold`). A literal small shape takes neither: it gets code
    specialized to that shape, register blocked (:func:`block_small_gemm_code`). A broadcast C or a runtime
    coefficient is refused.
    """

    runs_inside_kernel = True
    environments = [CUDA]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        adata, bdata, cdata = _get_matmul_operands(node, state, sdfg)
        shape_a, shape_b, shape_c = (_matrix_operand(data)[2] for data in (adata, bdata, cdata))
        op_a = list(reversed(shape_a)) if node.transA else list(shape_a)
        op_b = list(reversed(shape_b)) if node.transB else list(shape_b)
        if wired_scales(node, state, sdfg):
            return "a runtime coefficient is not read by the block lanes"
        if (
            len(op_a) != 2
            or len(op_b) != 2
            or len(shape_c) != 2
            or equal(op_a[0], shape_c[0]) is not True
            or equal(op_b[1], shape_c[1]) is not True
        ):
            return "the operands are not matrices of provably matching extents (a broadcast C is not supported)"
        return None

    @staticmethod
    def expansion(node, parent_state, parent_sdfg):
        ExpandGemmCUDABlock.require_supported(node, parent_state, parent_sdfg)
        adata, bdata, cdata = _get_matmul_operands(node, parent_state, parent_sdfg)
        desc_a, shape_a, strides_a = _matrix_operand(adata)[1:]
        desc_b, shape_b, strides_b = _matrix_operand(bdata)[1:]
        desc_c, shape_c, strides_c = _matrix_operand(cdata)[1:]
        op_a = list(reversed(shape_a)) if node.transA else list(shape_a)
        op_b = list(reversed(shape_b)) if node.transB else list(shape_b)
        M, K, N = op_a[0], op_a[1], op_b[1]
        ctype = desc_c.dtype.base_type.ctype

        def element(strides, row: str, col: str, transposed: bool) -> str:
            first, second = (col, row) if transposed else (row, col)
            return f"{first} * ({symstr(strides[0])}) + {second} * ({symstr(strides[1])})"

        a_at = element(strides_a, "__gi", "__bri", node.transA)
        b_at = element(strides_b, "__bri", "__gj", node.transB)
        c_at = element(strides_c, "__gi", "__gj", False)

        def coefficient(value) -> str:
            if _is_complex(desc_c.dtype):
                value = complex(value)
                return f"{ctype}({value.real}, {value.imag})"
            return f"static_cast<{ctype}>({value})"

        result = "__gacc" if equal_valued(1, node.alpha) else f"{coefficient(node.alpha)} * __gacc"
        if not equal_valued(0, node.beta):
            scale = "" if equal_valued(1, node.beta) else f"{coefficient(node.beta)} * "
            result = f"{result} + {scale}__c[{c_at}]"
        tiled = block_tiled_gemm_code(
            (desc_a.dtype.base_type.ctype, desc_b.dtype.base_type.ctype, ctype),
            (symstr(M), symstr(N), symstr(K)),
            (a_at, b_at, c_at),
            result,
            BLOCK_COLLECTIVE_THREADS,
        )
        small = small_gemm_shape((M, N, K))

        sdfg = dace.SDFG(node.label + "_block")
        declare_parent_symbols(
            sdfg,
            parent_sdfg,
            [
                shape_a,
                shape_b,
                shape_c,
                strides_a,
                strides_b,
                strides_c,
                desc_a.shape,
                desc_b.shape,
                desc_c.shape,
                M,
                K,
                N,
                node.alpha,
                node.beta,
            ]
            + sorted(node.free_symbols),
        )
        sdfg.add_array("_a", shape_a, desc_a.dtype, strides=strides_a, storage=desc_a.storage)
        sdfg.add_array("_b", shape_b, desc_b.dtype, strides=strides_b, storage=desc_b.storage)
        sdfg.add_array("_c", shape_c, desc_c.dtype, strides=strides_c, storage=desc_c.storage)

        def add_whole_product(state: SDFGState, code: str) -> None:
            tasklet = state.add_tasklet(
                node.label + "_block_gemm",
                {"__a": dace.pointer(desc_a.dtype.base_type), "__b": dace.pointer(desc_b.dtype.base_type)},
                {"__c": dace.pointer(desc_c.dtype.base_type)},
                code,
                language=dace.Language.CPP,
            )
            entry, exit_node = add_block_lane_map(state, node.label + "_block_lanes")
            for conn, name in (("__a", "_a"), ("__b", "_b")):
                whole = dace.Memlet.from_array(name, sdfg.arrays[name])
                state.add_memlet_path(state.add_read(name), entry, tasklet, dst_conn=conn, memlet=whole)
            whole = dace.Memlet.from_array("_c", sdfg.arrays["_c"])
            state.add_memlet_path(tasklet, exit_node, state.add_write("_c"), src_conn="__c", memlet=whole)

        if small is not None:
            code = block_small_gemm_code(
                (desc_a.dtype.base_type.ctype, desc_b.dtype.base_type.ctype, ctype),
                small,
                (a_at, b_at, c_at),
                result,
                BLOCK_COLLECTIVE_THREADS,
            )
            add_whole_product(sdfg.add_state(node.label + "_block_state"), code + "\n__syncthreads();")
            return sdfg

        # Tiles where they take fewer steps than C has elements
        tile = math.isqrt(BLOCK_COLLECTIVE_THREADS)
        steps = " * ".join(f"((({symstr(d)}) + {tile - 1}) // {tile})" for d in (M, N, K))
        choice = ConditionalBlock("tiles_or_elements")
        sdfg.add_node(choice, is_start_block=True)
        tiles, elements = ControlFlowRegion("tiles", sdfg=sdfg), ControlFlowRegion("elements", sdfg=sdfg)
        choice.add_branch(f"{steps} <= ({symstr(M)}) * ({symstr(N)})", tiles)
        choice.add_branch(None, elements)
        add_whole_product(tiles.add_state(node.label + "_block_state", is_start_block=True), tiled)

        # Otherwise one fold over K per element of C, the elements one after the other
        row, col = free_parameters(["__gi", "__gj"], [*sdfg.arrays.values(), node])
        rows = counted_loop("rows", row, "0", symstr(M))
        elements.add_node(rows, is_start_block=True)
        cols = counted_loop("cols", col, "0", symstr(N))
        rows.add_node(cols, is_start_block=True)
        state = cols.add_state("element", is_start_block=True)

        def factors(k: str) -> dict[str, dace.Memlet]:
            at_a = f"{k}, {row}" if node.transA else f"{row}, {k}"
            at_b = f"{col}, {k}" if node.transB else f"{k}, {col}"
            return {"__lane_a": dace.Memlet(f"_a[{at_a}]"), "__lane_b": dace.Memlet(f"_b[{at_b}]")}

        entry, leave, total = add_block_fold(
            state,
            node.label,
            global_code_id(parent_sdfg, parent_state, node),
            BLOCK_COLLECTIVE_THREADS,
            K,
            factors,
            "__lane_a * __lane_b",
            "lambda a, b: a + b",
            desc_c.dtype.base_type,
            0,
        )
        value = (
            "__sum"
            if equal_valued(1, node.alpha)
            else f"{_cast_to_dtype_str(node.alpha, desc_c.dtype.base_type.type)} * __sum"
        )
        reads = {"__sum"}
        if not equal_valued(0, node.beta):
            reads.add("__old")
            scale = (
                "" if equal_valued(1, node.beta) else f"{_cast_to_dtype_str(node.beta, desc_c.dtype.base_type.type)} * "
            )
            value = f"{value} + {scale}__old"
        store = state.add_tasklet("store", reads, {"__new"}, f"if {entry.map.params[0]} == 0:\n    __new = {value}")
        state.add_edge(total, None, store, "__sum", dace.Memlet(f"{total.data}[0]"))
        at_c = f"_c[{row}, {col}]"
        if "__old" in reads:
            state.add_memlet_path(state.add_read("_c"), entry, store, dst_conn="__old", memlet=dace.Memlet(at_c))
        # Lane zero alone stores
        stored = dace.Memlet(at_c, dynamic=True)
        state.add_memlet_path(store, leave, state.add_write("_c"), src_conn="__new", memlet=stored)

        # Every lane sees all of C
        sdfg.add_state_after(choice, "product_done").add_node(Sync("product_done"))
        return sdfg


@dace.library.expansion
class ExpandGemmPureRowWise(ExpandTransformation):
    """Row-wise (ikj) pure expansion: ``for i (parallel): for k (seq): for j (vector)``.

    A semantically-identical alternative to :class:`ExpandGemmPure` that lowers to a
    vectorizable row update (``C[i,:] += A[i,k]*B[k,:]``) with a sequential K accumulation,
    rather than a 3D map with a per-element inner-K WCR. Selected by canonicalization for
    known-small GEMMs, where a loop of tiny BLAS calls is overhead and an inner-K WCR
    serializes on the reduction; here j (unit-stride) vectorizes and k stays a clean
    sequential accumulation.
    """

    environments = []
    # The same loop nest as ``pure``, row by row.
    runs_inside_kernel = True

    @staticmethod
    def expansion(node, state, sdfg):
        node.validate(sdfg, state)
        return ExpandGemmPure.make_sdfg(node, state, sdfg, rowwise=True)


def in_place_c_connectors(node: "Gemm", state: SDFGState) -> tuple[dict, dict]:
    """Tasklet connector maps for ``node``, renaming an in-place C read to ``_c_in``."""
    inputs = dict(node.in_connectors)
    outputs = dict(node.out_connectors)
    if "_c" in inputs and "_c" in outputs:
        # A tasklet cannot carry one connector name as both input and output. Keep the write as
        # ``_c`` and rename the read; the emitted code still addresses C through ``_c`` because an
        # in-place update reads and writes the same memory.
        inputs["_c_in"] = inputs.pop("_c")
        for edge in state.in_edges(node):
            if edge.dst_conn == "_c":
                edge.dst_conn = "_c_in"
    return inputs, outputs


@dace.library.expansion
class ExpandGemmOpenBLAS(ExpandTransformation):
    environments = [environments.openblas.OpenBLAS]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        (_, adesc, _, _, _, _), _, cdata = _get_matmul_operands(node, state, sdfg)
        _, _, cshape, cstrides = _matrix_operand(cdata)
        if blas_prefix(adesc.dtype.base_type) is None:
            return f"BLAS has no gemm for {adesc.dtype.base_type}"
        # BLAS writes along one unit stride, and a dense copy would have to read back C for beta
        if 1 not in packed_unit_extent(cshape, cstrides)[-2:]:
            return "BLAS writes C along one unit stride"
        return None

    @staticmethod
    def expansion(node, state, sdfg):
        node.validate(sdfg, state)
        ExpandGemmOpenBLAS.require_supported(node, state, sdfg)
        (_, adesc, _, _, _, _), (_, bdesc, _, _, _, _), cdata = _get_matmul_operands(node, state, sdfg)
        dtype = adesc.dtype.base_type
        func = to_blastype(dtype.type).lower() + "gemm"
        alpha = f"{dtype.ctype}({node.alpha})"
        beta = f"{dtype.ctype}({node.beta})"

        # Deal with complex input constants
        if isinstance(node.alpha, complex):
            alpha = f"{dtype.ctype}({node.alpha.real}, {node.alpha.imag})"
        if isinstance(node.beta, complex):
            beta = f"{dtype.ctype}({node.beta.real}, {node.beta.imag})"

        cdesc = sdfg.arrays[blas_helpers.data_out_edges(node, state)[0].data.data]

        check_access(dtypes.ScheduleType.CPU_Multicore, adesc, bdesc, cdesc)

        opt = _get_codegen_gemm_opts(node, state, sdfg, adesc, bdesc, cdesc, alpha, beta, dtype.ctype, func)

        # Adaptations for BLAS API
        opt["ta"] = "CblasNoTrans" if opt["ta"] == "N" else "CblasTrans"
        opt["tb"] = "CblasNoTrans" if opt["tb"] == "N" else "CblasTrans"

        # Runtime coefficients: a wired ``_alpha`` / ``_beta`` host scalar is composed with the
        # compile-time property into a host local. Complex CBLAS takes coefficient pointers, real
        # takes values -- so the effective locals are declared whenever a coefficient is complex or
        # supplied at runtime, and passed accordingly.
        scalars = wired_scales(node, state, sdfg)
        is_complex = dtype in (dace.complex64, dace.complex128)
        code = ""
        if is_complex or scalars:
            code = _cblas_coeff("__alpha", "_alpha", node.alpha, scalars.get("_alpha"), dtype) + _cblas_coeff(
                "__beta", "_beta", node.beta, scalars.get("_beta"), dtype
            )
            opt["alpha"] = "&__alpha" if is_complex else "__alpha"
            opt["beta"] = "&__beta" if is_complex else "__beta"

        if node.schedule == dtypes.ScheduleType.Sequential:
            code += (
                "cblas_{func}(CblasColMajor, {ta}, {tb}, "
                "{M}, {N}, {K}, {alpha}, {x}, {lda}, {y}, {ldb}, {beta}, "
                "_c, {ldc});"
            ).format_map(opt)
        else:
            code += ExpandGemmOpenBLAS.team_call(opt, dtype.bytes if is_complex else None)

        # Pointers even for one element, whose memlet would bind a value; a wired scale stays a value
        read_connectors, write_connectors = in_place_c_connectors(node, state)
        inputs = {
            connector: ctype if connector in blas_helpers.SCALE_CONNECTORS else dtypes.pointer(dtype)
            for connector, ctype in read_connectors.items()
        }
        outputs = {connector: dtypes.pointer(dtype) for connector in write_connectors}
        tasklet = dace.sdfg.nodes.Tasklet(node.name, inputs, outputs, code, language=dace.dtypes.Language.CPP)
        return tasklet

    #: The smallest tile side :meth:`team_call` gives a thread.
    MIN_TILE = 128

    @staticmethod
    def team_call(opt: dict[str, Any], complex_bytes: int | None = None, out: str = "_c") -> str:
        """The call split over the OpenMP team as a grid of result tiles, one single-threaded call per tile.

        A pthreads OpenBLAS is kept on one thread (``DeferOpenBlasThreadsToOpenMP``), so one call outside a parallel
        region ran on one core (gemm at size L: 0.89x numba). Tiles keep their aspect near the result's, so each
        operand is read once per tile row or column; ``K`` is not split, so every element is one full dot product.
        Inside a parallel region (or without OpenMP) the grid is one tile and the ``if`` clause opens no region.
        No preprocessor line (``_Pragma``; the grid comes from ``dace_blas_team_grid``): the code generator inlines a
        tasklet's connectors only without one. ``out`` names the result (``_c``, or a scratch the caller folds).
        """
        x_offset = "__mm_i0" if opt["ta"] == "CblasNoTrans" else f"__mm_i0 * ({opt['lda']})"
        y_offset = f"__mm_j0 * ({opt['ldb']})" if opt["tb"] == "CblasNoTrans" else "__mm_j0"
        c_offset = f"__mm_i0 + __mm_j0 * ({opt['ldc']})"

        def at(pointer: str, offset: str, const: str = "const ") -> str:
            # A leading dimension may print as ``dace::math::pow`` (a double): the offset is an integer
            offset = f"(int64_t)({offset})"
            # A complex call takes ``void *`` operands, which may arrive cast to another element type: step in bytes
            if complex_bytes is None:
                return f"{pointer} + {offset}"
            return f"({const}void *)(({const}char *)({pointer}) + {offset} * {complex_bytes})"

        tile = ExpandGemmOpenBLAS.MIN_TILE
        # One line: a reader (and the readable generator's tests) sees the whole call at once
        call = (
            f"CblasColMajor, {opt['ta']}, {opt['tb']}, __mm_i1 - __mm_i0, __mm_j1 - __mm_j0, __mm_k, {opt['alpha']}, "
            f"{at(opt['x'], x_offset)}, {opt['lda']}, {at(opt['y'], y_offset)}, {opt['ldb']}, {opt['beta']}, "
            f"{at(out, c_offset, '')}, {opt['ldc']}"
        )
        return f"""
{{
const int64_t __mm_m = {opt["M"]}, __mm_n = {opt["N"]}, __mm_k = {opt["K"]};
int64_t __pr, __pc;
dace_blas_team_grid(__mm_m, __mm_n, {tile}, &__pr, &__pc);
_Pragma("omp parallel for collapse(2) schedule(static) if(__pr * __pc > 1)")
for (int64_t __mm_r = 0; __mm_r < __pr; ++__mm_r) {{
    for (int64_t __mm_s = 0; __mm_s < __pc; ++__mm_s) {{
        const int64_t __mm_i0 = __mm_m * __mm_r / __pr, __mm_i1 = __mm_m * (__mm_r + 1) / __pr;
        const int64_t __mm_j0 = __mm_n * __mm_s / __pc, __mm_j1 = __mm_n * (__mm_s + 1) / __pc;
        cblas_{opt["func"]}({call});
    }}
}}
}}
"""


#: The element types the planned GEMM lowers.
PLANNED_GEMM_TYPES: tuple[dtypes.typeclass, ...] = (dace.float32, dace.float64, dace.complex64, dace.complex128)


@dace.library.expansion
class ExpandGemmPlanned(ExpandTransformation):
    """OpenBLAS with a shape plan made at run time, the way a BLAS picks its kernel.

    * A small ``M x N`` result over a long ``K`` splits ``K``: each thread multiplies one slice into a private
      partial with a single-threaded call, and the partials are summed in slice order (deterministic). OpenBLAS
      threads over ``M`` and ``N`` only, so a tall-skinny Gramian (``X.T @ W``) otherwise keeps few cores busy.
    * The same operand on both sides (``X.T @ X``) multiplies each slice with ``syrk``, half the flops, and the
      sum mirrors the triangle, so the result is exactly symmetric at any thread count and size (one slice when
      the result is too large to split).
    * Any other shape is one ``gemm`` split over the team by result tiles (:meth:`ExpandGemmOpenBLAS.team_call`).

    Complex types pass their coefficients by pointer, as CBLAS takes them.
    """

    environments = [environments.openblas.OpenBLAS]

    #: The shortest ``K`` slice a thread multiplies.
    MIN_SLICE = 256
    #: The largest result split: beyond it OpenBLAS's own ``M x N`` threading has the work.
    MAX_SPLIT_RESULT = 128 * 128

    @classmethod
    def unsupported(cls, node, state, sdfg):
        dtype = _get_matmul_operands(node, state, sdfg)[0][1].dtype.base_type
        return None if dtype in PLANNED_GEMM_TYPES else f"the planned GEMM does not support {dtype}"

    @staticmethod
    def expansion(node, state, sdfg):
        node.validate(sdfg, state)
        ExpandGemmPlanned.require_supported(node, state, sdfg)
        (_, adesc, _, _, _, _), (_, bdesc, _, _, _, _), _ = _get_matmul_operands(node, state, sdfg)
        dtype = adesc.dtype.base_type
        is_complex = dtype in (dace.complex64, dace.complex128)
        scalars = wired_scales(node, state, sdfg)
        prefix = to_blastype(dtype.type).lower()
        cdesc = sdfg.arrays[blas_helpers.data_out_edges(node, state)[0].data.data]
        check_access(dtypes.ScheduleType.CPU_Multicore, adesc, bdesc, cdesc)
        opt = _get_codegen_gemm_opts(node, state, sdfg, adesc, bdesc, cdesc, "1", "0", dtype.ctype, prefix + "gemm")
        ctype = dtype.ctype
        # A runtime coefficient (``_alpha`` / ``_beta``) arrives by value and composes with the property
        alpha = f"(({ctype})({node.alpha}))" + (" * _alpha" if "_alpha" in scalars else "")
        beta = f"(({ctype})({node.beta}))" + (" * _beta" if "_beta" in scalars else "")
        one, zero, coeffs, whole_alpha, whole_beta = f"({ctype})(1)", f"({ctype})(0)", "", alpha, beta
        if is_complex:
            coeffs = (
                _cblas_coeff("__alpha", "_alpha", node.alpha, scalars.get("_alpha"), dtype)
                + _cblas_coeff("__beta", "_beta", node.beta, scalars.get("_beta"), dtype)
                + f"{ctype} __one = {ctype}(1);\n{ctype} __zero = {ctype}(0);\n"
            )
            alpha, beta, one, zero, whole_alpha, whole_beta = (
                "__alpha",
                "__beta",
                "&__one",
                "&__zero",
                "&__alpha",
                "&__beta",
            )
        # Column-major views: the first operand is M x K (K x M when transposed), the second K x N (N x K).
        x_offset = "__mm_k0" if opt["ta"] == "T" else "__mm_k0 * __lda"
        y_offset = "__mm_k0 * __ldb" if opt["tb"] == "T" else "__mm_k0"
        x_slice, y_slice = f"{opt['x']} + {x_offset}", f"{opt['y']} + {y_offset}"
        if is_complex:
            # An operand may arrive cast to another element type (``team_call``): step in bytes
            x_slice = f"(const void *)((const char *)({opt['x']}) + (int64_t)({x_offset}) * {dtype.bytes})"
            y_slice = f"(const void *)((const char *)({opt['y']}) + (int64_t)({y_offset}) * {dtype.bytes})"
        ta = "CblasNoTrans" if opt["ta"] == "N" else "CblasTrans"
        tb = "CblasNoTrans" if opt["tb"] == "N" else "CblasTrans"
        # ``X X^T`` (``ta`` N, ``tb`` T) is syrk NoTrans; ``X^T X`` (``ta`` T, ``tb`` N) is syrk Trans.
        gram = opt["ta"] != opt["tb"]
        syrk_trans = "CblasTrans" if opt["ta"] == "T" else "CblasNoTrans"
        keep = "" if node.beta == 0 and "_beta" not in scalars else f" + {beta} * _c[__mm_i + __mm_j * __ldc]"
        whole = dict(opt, ta=ta, tb=tb, alpha=whole_alpha, beta=whole_beta)
        code = f"""{coeffs}
const int64_t __mm_m = {opt["M"]}, __mm_n = {opt["N"]}, __mm_k = {opt["K"]};
const int64_t __lda = {opt["lda"]}, __ldb = {opt["ldb"]}, __ldc = {opt["ldc"]};
const int64_t __slices = __mm_m * __mm_n > {ExpandGemmPlanned.MAX_SPLIT_RESULT} ? 1
    : std::max<int64_t>(1, std::min<int64_t>(omp_get_max_threads(), __mm_k / {ExpandGemmPlanned.MIN_SLICE}));
const bool __gram = {"true" if gram else "false"} && (const void*){opt["x"]} == (const void*){opt["y"]} && __lda == __ldb && __mm_m == __mm_n;
if (!__gram && __slices < 2) {{
{ExpandGemmOpenBLAS.team_call(whole, dtype.bytes if is_complex else None)}
}} else {{
    // malloc, not a vector: the code is C as well as C++ (a CPF C unit keeps this expansion). _Pragma, not a
    // preprocessor line, so the connectors inline (an operand of another element type keeps its own pointer)
    {ctype}* __partial = ({ctype}*)malloc(sizeof({ctype}) * __slices * __mm_m * __mm_n);
    if (__slices < 2) {{
    // A Gramian past the split: one syrk would run on one core, so the team computes the whole product and the
    // mirror below keeps it exactly symmetric (covariance, correlation)
{ExpandGemmOpenBLAS.team_call(dict(whole, alpha=one, beta=zero, ldc="__mm_m"), dtype.bytes if is_complex else None, "__partial")}
    }} else {{
    _Pragma("omp parallel for schedule(static)")
    for (int64_t __mm_p = 0; __mm_p < __slices; ++__mm_p) {{
        const int64_t __mm_k0 = __mm_k * __mm_p / __slices, __mm_k1 = __mm_k * (__mm_p + 1) / __slices;
        {ctype}* __part = __partial + __mm_p * __mm_m * __mm_n;
        if (__gram) {{
            cblas_{prefix}syrk(CblasColMajor, CblasUpper, {syrk_trans}, __mm_m, __mm_k1 - __mm_k0, {one}, {x_slice},
                        __lda, {zero}, __part, __mm_m);
        }} else {{
            cblas_{prefix}gemm(CblasColMajor, {ta}, {tb}, __mm_m, __mm_n, __mm_k1 - __mm_k0, {one}, {x_slice}, __lda,
                         {y_slice}, __ldb, {zero}, __part, __mm_m);
        }}
    }}
    }}
    _Pragma("omp parallel for collapse(2) schedule(static)")
    for (int64_t __mm_j = 0; __mm_j < __mm_n; ++__mm_j) {{
        for (int64_t __mm_i = 0; __mm_i < __mm_m; ++__mm_i) {{
            const int64_t __at = (__gram && __mm_i > __mm_j) ? __mm_j + __mm_i * __mm_m : __mm_i + __mm_j * __mm_m;
            {ctype} __mm_s = 0;
            for (int64_t __mm_p = 0; __mm_p < __slices; ++__mm_p) {{
                __mm_s += __partial[__mm_p * __mm_m * __mm_n + __at];
            }}
            _c[__mm_i + __mm_j * __ldc] = {alpha} * __mm_s{keep};
        }}
    }}
    free(__partial);
}}
"""
        read_connectors, write_connectors = in_place_c_connectors(node, state)
        return dace.sdfg.nodes.Tasklet(
            node.name, read_connectors, write_connectors, code, language=dace.dtypes.Language.CPP
        )


@dace.library.expansion
class ExpandGemmLIBXSMM(ExpandTransformation):
    """``libxsmm_?gemm``: a JIT-generated kernel for a small real GEMM, no per-call buffer allocation or threading
    (cp2k_grid_integrate's per-task contractions: OpenBLAS spends 41% in ``blas_memory_alloc``/``free`` there).
    LIBXSMM calls the BLAS ``?gemm_`` for a shape it does not generate; it generates no complex GEMM."""

    environments = [environments.libxsmm.LIBXSMM, environments.openblas.OpenBLAS]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        dtype = _get_matmul_operands(node, state, sdfg)[0][1].dtype.base_type
        return None if dtype in (dace.float32, dace.float64) else f"LIBXSMM generates no kernel for {dtype}"

    @staticmethod
    def expansion(node, state, sdfg):
        node.validate(sdfg, state)
        ExpandGemmLIBXSMM.require_supported(node, state, sdfg)
        (_, adesc, _, _, _, _), (_, bdesc, _, _, _, _), _ = _get_matmul_operands(node, state, sdfg)
        dtype = adesc.dtype.base_type
        func = to_blastype(dtype.type).lower() + "gemm"
        cdesc = sdfg.arrays[blas_helpers.data_out_edges(node, state)[0].data.data]
        check_access(dtypes.ScheduleType.CPU_Multicore, adesc, bdesc, cdesc)
        opt = _get_codegen_gemm_opts(
            node,
            state,
            sdfg,
            adesc,
            bdesc,
            cdesc,
            f"{dtype.ctype}({node.alpha})",
            f"{dtype.ctype}({node.beta})",
            dtype.ctype,
            func,
        )
        scalars = wired_scales(node, state, sdfg)
        code = _cblas_coeff("__alpha", "_alpha", node.alpha, scalars.get("_alpha"), dtype) + _cblas_coeff(
            "__beta", "_beta", node.beta, scalars.get("_beta"), dtype
        )
        if cpf_lowering.standalone_c():
            # The C spelling of the wrapper (``cpf_lowering.LIBXSMM_C_DEFINITIONS``)
            code += (
                "const cpf_small_{c}gemm __plan = cpf_small_{c}gemm_plan('{ta}', '{tb}', {M}, {N}, {K}, {lda}, {ldb}, "
                "{ldc}, __alpha, __beta);\ncpf_small_{c}gemm_run(&__plan, {x}, {y}, _c);"
            ).format_map({**opt, "c": func[0]})
        else:
            code += (
                "dace::blas::SmallGemm<{dtype}>('{ta}', '{tb}', {M}, {N}, {K}, {lda}, {ldb}, {ldc}, __alpha, __beta)"
                "({x}, {y}, _c);"
            ).format_map(opt)
        read_connectors, write_connectors = in_place_c_connectors(node, state)
        return dace.sdfg.nodes.Tasklet(
            node.name, read_connectors, write_connectors, code, language=dace.dtypes.Language.CPP
        )


@dace.library.expansion
class ExpandGemmMKL(ExpandTransformation):
    environments = [environments.intel_mkl.IntelMKL]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        return ExpandGemmOpenBLAS.unsupported(node, state, sdfg)

    @staticmethod
    def expansion(*args, **kwargs):
        return ExpandGemmOpenBLAS.expansion(*args, **kwargs)


@dace.library.expansion
class ExpandGemmGPUBLAS(ExpandTransformation):
    environments = []

    @classmethod
    def complex_ctype(cls, double: bool) -> str:
        """The C type a complex operand pointer is cast to for this vendor."""
        return f"{cls.dtype_backend}{'Double' if double else ''}Complex"

    @classmethod
    def unsupported(cls, node, state, sdfg):
        dtype = _get_matmul_operands(node, state, sdfg)[0][1].dtype.base_type
        try:
            blas_helpers.cublas_type_metadata(dtype)
        except TypeError as ex:
            return str(ex)
        return None

    @classmethod
    def expansion(cls, node, state, sdfg):
        node.validate(sdfg, state)

        # Find inputs and output
        adesc, bdesc, cdesc = None, None, None
        for e in state.in_edges(node):
            if e.dst_conn == "_a":
                anode = state.memlet_path(e)[0].src
                if isinstance(anode, dace.sdfg.nodes.AccessNode):
                    adesc: dt.Array = sdfg.arrays[anode.data]
            elif e.dst_conn == "_b":
                bnode = state.memlet_path(e)[0].src
                if isinstance(bnode, dace.sdfg.nodes.AccessNode):
                    bdesc: dt.Array = sdfg.arrays[bnode.data]
        for e in state.out_edges(node):
            if e.src_conn == "_c":
                cnode = state.memlet_path(e)[-1].dst
                if isinstance(cnode, dace.sdfg.nodes.AccessNode):
                    cdesc: dt.Array = sdfg.arrays[cnode.data]
        if not adesc or not bdesc or not cdesc:
            raise ValueError("Unsupported input/output arrays")

        # If buffers are not on the GPU, copy them. Note: a wired ``_alpha`` / ``_beta`` scalar is
        # never staged to the GPU -- it is passed through wherever it already lives (host or device),
        # and the pointer mode is chosen accordingly. ``arr_prefix`` (``_conn`` when staging A/B/C)
        # therefore also prefixes the scalar connector names inside the emitted call.
        needs_copy = any(
            desc.storage not in (dace.StorageType.GPU_Global, dace.StorageType.CPU_Pinned)
            for desc in (adesc, bdesc, cdesc)
        )
        # The expansion is always wrapped in a nested SDFG whose connectors live in the `_conn`
        # namespace (see below), so the emitted call always addresses `_conn`-prefixed names --
        # whether or not A/B/C are staged to the device.
        arr_prefix = "_conn"

        dtype = adesc.dtype.base_type
        func = cls.funcname(to_blastype(dtype.type))
        if dtype == dace.float16:
            cdtype = "__half"
            factort = "Half"
        elif dtype == dace.float32:
            cdtype = "float"
            factort = "Float"
        elif dtype == dace.float64:
            cdtype = "double"
            factort = "Double"
        elif dtype == dace.complex64:
            cdtype = cls.complex_ctype(double=False)
            factort = "Complex64"
        elif dtype == dace.complex128:
            cdtype = cls.complex_ctype(double=True)
            factort = "Complex128"
        else:
            raise ValueError("Unsupported type: " + str(dtype))

        call_prefix = cls.environments[0].handle_setup_code(node)
        call_suffix = ""

        # Handle alpha / beta
        constants = {
            1.0: f"__state->{cls.backend}blas_handle.Constants().{factort}Pone()",
            # -1.0: f"__state->cublas_handle.Constants().{factort}Mone()",
            0.0: f"__state->{cls.backend}blas_handle.Constants().{factort}Zero()",
        }
        handle = f"__dace_{cls.backend}blas_handle"
        scalars = wired_scales(node, state, sdfg)
        device_mode = False
        if scalars:
            # Runtime coefficient(s): the pointer mode follows where they live (blas_helpers.device_scales)
            alpha_desc = scalars.get("_alpha")
            beta_desc = scalars.get("_beta")
            device_mode = device_scales(scalars, alpha=node.alpha, beta=node.beta)
            if device_mode:
                call_prefix += f"{cls.set_pointer_mode}({handle}, {cls.pointer_device});\n"
                alpha = device_coeff("_alpha", node.alpha, alpha_desc, arr_prefix, cdtype, constants)
                beta = device_coeff("_beta", node.beta, beta_desc, arr_prefix, cdtype, constants)
            else:
                call_prefix += f"{cls.set_pointer_mode}({handle}, {cls.pointer_host});\n"
                adecl, alpha = _host_coeff("__alpha", "_alpha", node.alpha, alpha_desc, arr_prefix, dtype, cdtype)
                bdecl, beta = _host_coeff("__beta", "_beta", node.beta, beta_desc, arr_prefix, dtype, cdtype)
                call_prefix += adecl + bdecl
                call_suffix += f"{cls.set_pointer_mode}({handle}, {cls.pointer_device});"
        else:
            # Compile-time coefficients go in as host values, under host pointer mode for this call: under device
            # mode rocBLAS copies both back to the host (a synchronizing copy each) to test for a quick return.
            # Deal with complex input constants
            if isinstance(node.alpha, complex):
                alpha = f"{dtype.ctype}({node.alpha.real}, {node.alpha.imag})"
            else:
                alpha = f"{dtype.ctype}({node.alpha})"
            if isinstance(node.beta, complex):
                beta = f"{dtype.ctype}({node.beta.real}, {node.beta.imag})"
            else:
                beta = f"{dtype.ctype}({node.beta})"

            # Set pointer mode to host
            call_prefix += f"""{cls.check_error}(
            {cls.set_pointer_mode}(__dace_{cls.backend}blas_handle, {cls.pointer_host}));
            {dtype.ctype} __alpha = {alpha};
            {dtype.ctype} __beta = {beta};
            """
            call_suffix += f"""{cls.check_error}(
            {cls.set_pointer_mode}(__dace_{cls.backend}blas_handle, {cls.pointer_device}));"""
            alpha = f"({cdtype} *)&__alpha"
            beta = f"({cdtype} *)&__beta"

        # Set up options for code formatting
        opt = _get_codegen_gemm_opts(node, state, sdfg, adesc, bdesc, cdesc, alpha, beta, cdtype, func)
        opt["arr_prefix"] = arr_prefix

        # Matrix multiplication
        if node.compute_type is None and node.accumulator_type is None and node.algorithm is None:
            opt["backend"] = cls.backend
            opt["backend_op_ta"] = cls.backend_op(opt["ta"])
            opt["backend_op_tb"] = cls.backend_op(opt["tb"])
            opt["check_error"] = cls.check_error

            call = """{check_error}({backend}blas{func}(__dace_{backend}blas_handle,
                {backend_op_ta}, {backend_op_tb},
                {M}, {N}, {K},
                {alpha},
                ({dtype}*){arr_prefix}{x}, {lda},
                ({dtype}*){arr_prefix}{y}, {ldb},
                {beta},
                ({dtype}*){arr_prefix}_c, {ldc}));""".format_map(opt)
        else:
            if node.compute_type is not None:
                acctype = node.compute_type
            elif node.accumulator_type is not None:
                acc_dtype: dtypes.typeclass = node.accumulator_type
                acctype = f"{cls.backend.upper()}BLAS_COMPUTE_{to_cublas_computetype(acc_dtype)}"
            else:
                acctype = f"{cls.backend.upper()}BLAS_COMPUTE_{to_cublas_computetype(dtype)}"

            algorithm = f"{cls.backend.upper()}BLAS_GEMM_DEFAULT_TENSOR_OP"
            if node.algorithm is not None:
                algorithm = node.algorithm

            call = f"""
            {cls.check_error}({cls.backend}blas{cls.ex_suffix}(__dace_{cls.backend}blas_handle,
                {cls.backend_op(opt["ta"])},
                {cls.backend_op(opt["tb"])},
                {opt["M"]}, {opt["N"]}, {opt["K"]},
                {alpha},
                {arr_prefix}{opt["x"]},
                {dtype_to_cudadatatype(opt["xdtype"])},
                {opt["lda"]},
                {arr_prefix}{opt["y"]},
                {dtype_to_cudadatatype(opt["ydtype"])},
                {opt["ldb"]},
                {beta},
                {arr_prefix}_c,
                {dtype_to_cudadatatype(opt["cdtype"])},
                {opt["ldc"]},
                {acctype},
                {algorithm}));
            """

        code = call_prefix + call + call_suffix
        tasklet = dace.sdfg.nodes.Tasklet(
            node.name,
            node.in_connectors,
            node.out_connectors,
            code,
            language=dace.dtypes.Language.CPP,
        )
        # apply() tags only the NestedSDFG wrapper below, so inlining it would strip the tasklet's
        # header requirement. Tag the tasklet itself.
        tasklet.environments = {env.full_class_path() for env in cls.environments}

        # cuBLAS reads and writes C in place through a single pointer, so the expansion is
        # ALWAYS wrapped in a nested SDFG: a bare tasklet cannot carry `_c` as both an in- and an
        # out-connector (a duplicate-connector error -- which surfaces once the operands are already
        # on the GPU, e.g. after apply_gpu_transformations, so no host staging renames it away).
        # Inside the wrapper the connectors live in the `_conn` namespace so they never collide with
        # the nested `_a`/`_b`/`_c`/`_alpha`/`_beta` arrays, and the C read (`_conn_cin`, only when
        # beta != 0) is a distinct connector from the C write (`_conn_c`). A/B/C are additionally
        # staged through GPU_Global transients when they are not already resident on the device
        # (`needs_copy`); when they already are, the nested arrays pass straight through.
        # Each nested array is the box its connector's memlet names, in the caller's strides: the
        # connector points at that box's first element, and a whole-array shape runs past the end
        # of the caller's array as soon as the box starts at an offset (an out-of-bounds memlet
        # once the wrapper is inlined).
        # Densification may have rewired an operand to a dense copy, so each box reads its edge's current array.
        boxes = {e.dst_conn: e.data for e in state.in_edges(node) if e.dst_conn in ("_a", "_b")}
        boxes["_c"] = next(e for e in state.out_edges(node) if e.src_conn == "_c").data
        nsdfg = dace.SDFG("nested_gemm")
        declare_parent_symbols(
            nsdfg,
            sdfg,
            [
                boxes["_a"].subset.size(),
                boxes["_b"].subset.size(),
                boxes["_c"].subset.size(),
                adesc.strides,
                bdesc.strides,
                cdesc.strides,
                adesc.shape,
                bdesc.shape,
                cdesc.shape,
                node.alpha,
                node.beta,
            ]
            + sorted(node.free_symbols),
        )
        for name in ("_a", "_b", "_c"):
            desc = sdfg.arrays[boxes[name].data]
            if isinstance(desc, dt.View):
                dcopy = desc.as_array()
            else:
                dcopy = dc(desc)
            dcopy.transient = False
            dcopy.set_shape(boxes[name].subset.size(), strides=desc.strides)
            nsdfg.add_datadesc(name, dcopy)
            if needs_copy:
                dcopy_gpu = dc(dcopy)
                dcopy_gpu.transient = True
                dcopy_gpu.storage = dace.StorageType.GPU_Global
                dcopy_gpu.lifetime = dtypes.AllocationLifetime.Automatic
                nsdfg.add_datadesc(name + "_gpu", dcopy_gpu)
        nstate = nsdfg.add_state()

        # Rename the tasklet connectors into the `_conn` namespace and drop the `_conn_c` INPUT; the
        # C read is re-added below as the distinct `_conn_cin` connector so the single-pointer
        # in-place update never needs `_c` as both an in- and an out-connector.
        tasklet.in_connectors = {"_conn" + k: None for k in tasklet.in_connectors}
        tasklet.out_connectors = {"_conn" + k: None for k in tasklet.out_connectors}
        if "_conn_c" in tasklet.in_connectors:
            tasklet.remove_in_connector("_conn_c")
        nstate.add_node(tasklet)

        # A and B inputs: staged through a GPU_Global transient when a copy is needed, else passed
        # straight through to the tasklet.
        for name, desc in (("_a", adesc), ("_b", bdesc)):
            src = nstate.add_read(name)
            if needs_copy:
                gpu = nstate.add_access(name + "_gpu")
                nstate.add_nedge(src, gpu, dace.Memlet.from_array(name, nsdfg.arrays[name]))
                nstate.add_edge(
                    gpu,
                    None,
                    tasklet,
                    "_conn" + name,
                    dace.Memlet.from_array(name + "_gpu", nsdfg.arrays[name + "_gpu"]),
                )
            else:
                nstate.add_edge(src, None, tasklet, "_conn" + name, dace.Memlet.from_array(name, nsdfg.arrays[name]))

        # C output, with a device-to-host copyback when C was staged.
        cout = nstate.add_write("_c")
        if needs_copy:
            gc = nstate.add_access("_c_gpu")
            nstate.add_edge(tasklet, "_conn_c", gc, None, dace.Memlet.from_array("_c_gpu", nsdfg.arrays["_c_gpu"]))
            nstate.add_nedge(gc, cout, dace.Memlet.from_array("_c", nsdfg.arrays["_c"]))
        else:
            nstate.add_edge(tasklet, "_conn_c", cout, None, dace.Memlet.from_array("_c", nsdfg.arrays["_c"]))

        # Runtime coefficient scalars pass straight to the tasklet -- no host<->device staging,
        # so a host scalar stays on the host and a device scalar stays on the device.
        add_scale_scalars(nsdfg, node, state, sdfg)
        for conn, desc in scalars.items():
            source = host_scale(nsdfg, conn) if on_device(desc) and not device_mode else conn
            memlet = dace.Memlet.from_array(source, nsdfg.arrays[source])
            nstate.add_edge(nstate.add_read(source), None, tasklet, "_conn" + conn, memlet)
            if on_device(desc) and device_mode:
                # A device pointer pass-through: a by-value connector would dereference GPU memory on the host
                tasklet.in_connectors["_conn" + conn] = dtypes.pointer(nsdfg.arrays[conn].dtype)

        # C read for beta != 0, through the distinct `_conn_cin` connector (staged when needed).
        if not equal_valued(0, node.beta):
            tasklet.add_in_connector("_conn_cin")
            rc = nstate.add_read("_c")
            if needs_copy:
                rgc = nstate.add_access("_c_gpu")
                nstate.add_nedge(rc, rgc, dace.Memlet.from_array("_c", nsdfg.arrays["_c"]))
                nstate.add_edge(
                    rgc, None, tasklet, "_conn_cin", dace.Memlet.from_array("_c_gpu", nsdfg.arrays["_c_gpu"])
                )
            else:
                nstate.add_edge(rc, None, tasklet, "_conn_cin", dace.Memlet.from_array("_c", nsdfg.arrays["_c"]))

        return nsdfg


@dace.library.expansion
class ExpandGemmCuBLAS(ExpandGemmGPUBLAS):
    environments = [environments.cublas.cuBLAS]
    backend = "cu"
    dtype_backend = "cu"
    set_pointer_mode = "cublasSetPointerMode"
    pointer_host = "CUBLAS_POINTER_MODE_HOST"
    pointer_device = "CUBLAS_POINTER_MODE_DEVICE"
    ex_suffix = "GemmEx"
    check_error = "dace::blas::CheckCublasError"

    @classmethod
    def backend_op(cls, mode: str) -> str:
        return f"CUBLAS_OP_{mode}"

    @classmethod
    def funcname(cls, dtype: str) -> str:
        return f"{dtype}gemm"


ExpandGemmHipBLAS = hip_dialect.hip_expansion(
    "ExpandGemmHipBLAS", ExpandGemmCuBLAS, environments.hipblas.hipBLAS, hip_dialect.BLAS
)


@dace.library.expansion
class ExpandGemmPBLAS(ExpandTransformation):
    environments = []

    @classmethod
    def unsupported(cls, node, state, sdfg):
        wired = {"_alpha", "_beta"} & set(node.in_connectors)
        if wired or not equal_valued(1, node.alpha) or not equal_valued(0, node.beta):
            return "the PBLAS lowering delegates to dace.distr.MatMult, which takes no alpha or beta"
        return None

    @staticmethod
    def expansion(node, state, sdfg):
        ExpandGemmPBLAS.require_supported(node, state, sdfg)
        node.validate(sdfg, state)
        # Read the same matrix view validate accepted; the raw subset would mis-size an operand
        # such as an (NQ, 1, NP) reshape.
        adata, bdata, _ = _get_matmul_operands(node, state, sdfg)
        _, adesc, ashape, _ = _matrix_operand(adata)
        _, bdesc, bshape, _ = _matrix_operand(bdata)
        dtype = adesc.dtype.base_type

        M = ashape[0]
        K = ashape[1]
        N = bshape[1]
        Px = dace.symbol("Px", dtype=dace.int32, integer=True, positive=True)
        Py = dace.symbol("Py", dtype=dace.int32, integer=True, positive=True)
        sdfg.add_symbol(Px)
        sdfg.add_symbol(Py)

        @dace.program
        def _gemm_pblas(_a: dtype[M, K], _b: dtype[K, N], _c: dtype[M, N]):
            lA = np.empty((M // Px, K // Py), dtype=_a.dtype)
            lB = np.empty((K // Px, N // Py), dtype=_b.dtype)
            dace.comm.BCScatter(_a, lA, (M // Px, K // Py))
            dace.comm.BCScatter(_b, lB, (K // Px, N // Py))
            lC = dace.distr.MatMult(lA, lB, (M, N, K))
            dace.comm.BCGather(lC, _c, (M // Px, N // Py))

        return _gemm_pblas.to_sdfg()


@dace.library.node
class Gemm(dace.sdfg.nodes.LibraryNode):
    """Executes ``alpha * (A @ B) + beta * C``. ``C`` is the value that comes in on ``_c``, whichever container or subset
    it is read from. Without an edge there (``cin`` false) it is what the output holds."""

    #: Every expansion reads the matrices from the memlet subsets (``_get_matmul_operands``)
    operand_subsets = "squeeze"
    matrix_connectors = ("_a", "_b", "_c")

    # Global properties
    expansions_overwrite_outputs = True
    prior_operand = "_c"
    promoted_operands = ("_a", "_b")
    implementations = {
        "pure": ExpandGemmPure,
        "rowwise": ExpandGemmPureRowWise,
        "MKL": ExpandGemmMKL,
        "OpenBLAS": ExpandGemmOpenBLAS,
        "LIBXSMM": ExpandGemmLIBXSMM,
        "Planned": ExpandGemmPlanned,
        "cuBLAS": ExpandGemmCuBLAS,
        "CUDA (block strided)": ExpandGemmCUDABlock,
        "hipBLAS": ExpandGemmHipBLAS,
        "rocBLAS": ExpandGemmHipBLAS,
        "PBLAS": ExpandGemmPBLAS,
    }
    default_implementation = None
    #: The vendor calls read a runtime coefficient through a host or a device pointer alike.
    coefficient_properties = {"_alpha": "alpha", "_beta": "beta"}
    composed_coefficients = frozenset({"_alpha", "_beta"})

    def add_coefficient_connector(self, connector: str) -> None:
        if connector == "_beta" and "_c" not in self.in_connectors:
            raise NotImplementedError(f"{self.label}: a runtime beta needs the C input, which this node has not")
        super().add_coefficient_connector(connector)
        if connector == "_alpha":
            self.alpha_input = True
        else:
            self.beta_input = True

    # Object fields
    transA = properties.Property(dtype=bool, category="Semantics", desc="Whether to transpose A before multiplying")
    transB = properties.Property(dtype=bool, category="Semantics", desc="Whether to transpose B before multiplying")
    alpha = properties.Property(
        allow_none=False,
        default=1,
        category="Semantics",
        desc="A scalar which will be multiplied with A @ B before adding C",
    )

    a_split = properties.Property(
        dtype=int,
        default=0,
        category="Semantics",
        desc="Where the rows of an N-D ``_a`` end: its dimensions before this index are the rows of the matrix, "
        "the others its columns. 0 reads the operand as the matrix it is.",
    )
    b_split = properties.Property(dtype=int, default=0, category="Semantics", desc="The ``a_split`` of ``_b``")
    c_split = properties.Property(dtype=int, default=0, category="Semantics", desc="The ``a_split`` of ``_c``")

    def split_of(self, connector: str) -> int:
        """Where the rows of the N-D operand on ``connector`` end (0: it is a matrix)."""
        return {"_a": self.a_split, "_b": self.b_split, "_c": self.c_split}[connector]

    def operand_dims(self, connector, subset, array, operand, state=None):
        # A split operand is a box of several dimensions the expansions collapse into rows and columns
        if connector in self.matrix_connectors and self.split_of(connector):
            return None
        return super().operand_dims(connector, subset, array, operand, state=state)

    def folds_onto_output(self) -> bool:
        return folds_by_beta(self.beta)

    beta = properties.Property(
        allow_none=False,
        default=0,
        category="Semantics",
        desc="A scalar which will be multiplied with C before adding C",
    )
    cin = properties.Property(
        dtype=bool,
        default=True,
        category="Semantics",
        desc="Whether a _c in connector gives the value beta scales. Without it beta scales the old value of the output",
    )
    alpha_input = properties.Property(
        dtype=bool,
        default=False,
        category="Semantics",
        desc="Whether alpha is supplied at runtime through an '_alpha' scalar "
        "connector (composed multiplicatively with the 'alpha' property). The GPU "
        "expansion selects the cuBLAS pointer mode by the connector's storage: a "
        "host CPU scalar -> host pointer mode, a GPU length-1 array -> device "
        "pointer mode. A host scalar is never promoted to the GPU.",
    )
    beta_input = properties.Property(
        dtype=bool,
        default=False,
        category="Semantics",
        desc="Whether beta is supplied at runtime through a '_beta' scalar connector "
        "(composed multiplicatively with the 'beta' property); forces C to be read. "
        "Same host/device pointer-mode selection as alpha_input.",
    )
    algorithm = properties.Property(
        dtype=str,
        allow_none=True,
        default=None,
        category="Code Generation",
        desc="If applicable, chooses the vendor-provided implementation (algorithm) for the multiplication",
    )
    accumulator_type = properties.TypeClassProperty(
        default=None,
        allow_none=True,
        category="Semantics",
        desc="Accumulator or intermediate storage type used in multiplication",
    )
    compute_type = properties.Property(
        default=None,
        dtype=str,
        allow_none=True,
        category="Code Generation",
        desc="If applicable, overrides computation type (CUBLAS-specific, see ``cublasComputeType_t``)",
    )

    def __init__(
        self,
        name,
        location=None,
        transA=False,
        transB=False,
        alpha=1,
        beta=0,
        cin=True,
        alpha_input=False,
        beta_input=False,
        a_split=0,
        b_split=0,
        c_split=0,
    ):
        # C is read when a nonzero compile-time beta is added in place, or whenever beta is a
        # runtime input (its value is unknown at build time, so C must be available).
        reads_c = (not equal_valued(0, beta) and cin) or beta_input
        inputs = {"_a", "_b"}
        if reads_c:
            inputs.add("_c")
        if alpha_input:
            inputs.add("_alpha")
        if beta_input:
            inputs.add("_beta")
        super().__init__(name, location=location, inputs=inputs, outputs={"_c"})
        self.transA = True if transA else False
        self.transB = True if transB else False
        self.alpha = alpha
        self.beta = beta
        self.cin = cin
        self.alpha_input = alpha_input
        self.beta_input = beta_input
        self.a_split = a_split
        self.b_split = b_split
        self.c_split = c_split

    def matrix_size(self, sdfg, connector: str, memlet) -> list:
        """The size of the matrix ``memlet`` moves on ``connector``: an N-D box splits into rows and columns where
        the node's split says, else the matrix view of the subset."""
        size = memlet.subset.size()
        split = self.split_of(connector)
        if not split or len(size) == 2:
            return _matrix_subset_size(memlet.subset)
        return collapsed_matrix(size, blas_helpers.stepped_strides(sdfg.arrays[memlet.data], memlet.subset), split)[0]

    def validate(self, sdfg, state):
        in_edges = state.in_edges(self)
        # ``_alpha`` / ``_beta`` runtime coefficient connectors are not matrix operands.
        matrix_in = [e for e in in_edges if e.dst_conn in ("_a", "_b", "_c")]
        if len(matrix_in) not in [2, 3]:
            raise ValueError("Expected 2 or 3 matrix inputs to gemm")
        size2 = None
        for _, _, _, dst_conn, memlet in state.in_edges(self):
            if dst_conn == "_a":
                size0 = self.matrix_size(sdfg, "_a", memlet)
            if dst_conn == "_b":
                size1 = self.matrix_size(sdfg, "_b", memlet)
            if dst_conn == "_c":
                size2 = self.matrix_size(sdfg, "_c", memlet)

        if self.transA:
            size0 = list(reversed(size0))
        if self.transB:
            size1 = list(reversed(size1))

        out_edges = blas_helpers.data_out_edges(self, state)
        if len(out_edges) != 1:
            raise ValueError("Expected exactly one output from matrix-matrix product")
        reject_overlapping_output(self, state, "_c", "_c")
        out_memlet = out_edges[0].data
        # Function is symmetric, edge order does not matter
        if len(size0) != 2 or len(size1) != 2:
            raise ValueError("matrix-matrix product only supported on matrices")
        res = equal(size0[1], size1[0])
        if res is None:
            warnings.warn(
                f"First matrix columns {size0[1]} and second matrix rows {size1[0]} may not match", UserWarning
            )
        elif not res:
            raise ValueError("Inputs to matrix-matrix product must agree in the k-dimension")
        size3 = self.matrix_size(sdfg, "_c", out_memlet)
        if size2 is not None:
            res = list(itertools.starmap(equal, zip(size2, size3)))
            fail = any(r is False for r in res)
            success = all(r is True for r in res)
            if fail:
                raise ValueError("Input C matrix must match output matrix.")
            elif not success:
                warnings.warn(f"Size of input C matrix {size2} may not match output matrix size {size3}", UserWarning)
        if len(size3) != 2:
            raise ValueError("matrix-matrix product only supported on matrices")
        if len(size3) == 2:
            res = list(itertools.starmap(equal, zip(size3, [size0[-2], size1[-1]])))
            fail = any(r is False for r in res)
            success = all(r is True for r in res)
            if fail:
                raise ValueError("Output to matrix-matrix product must agree in the m and n dimensions")
            elif not success:
                warnings.warn(f"Size of output {size3} may not match input {size0} @ {size1}", UserWarning)


# Numpy replacement
@oprepo.replaces("dace.libraries.blas.gemm")
@oprepo.replaces("dace.libraries.blas.Gemm")
def gemm_libnode(
    pv: "ProgramVisitor", sdfg: SDFG, state: SDFGState, A, B, C, alpha, beta, trans_a=False, trans_b=False
):
    # ``alpha`` / ``beta`` may be numbers/symbols (compile-time coefficients) or the name of a scalar
    # array already in the SDFG (a runtime coefficient wired via ``_alpha`` / ``_beta``, with the GPU
    # pointer mode chosen by the array's storage). Mirrors ``symm.symm_libnode``.
    alpha_input = isinstance(alpha, str) and alpha in sdfg.arrays
    beta_input = isinstance(beta, str) and beta in sdfg.arrays
    reads_c = beta_input or (not isinstance(beta, str) and not equal_valued(0, beta))

    # Add nodes
    A_in, B_in = (state.add_read(name) for name in (A, B))
    C_out = state.add_write(C)

    libnode = Gemm(
        "gemm",
        transA=trans_a,
        transB=trans_b,
        alpha=1 if alpha_input else alpha,
        beta=1 if beta_input else beta,
        alpha_input=alpha_input,
        beta_input=beta_input,
    )
    state.add_node(libnode)

    # Connect nodes
    state.add_edge(A_in, None, libnode, "_a", mm.Memlet(A))
    state.add_edge(B_in, None, libnode, "_b", mm.Memlet(B))
    state.add_edge(libnode, "_c", C_out, None, mm.Memlet(C))

    if reads_c:
        C_in = state.add_read(C)
        state.add_edge(C_in, None, libnode, "_c", mm.Memlet(C))
    if alpha_input:
        state.add_edge(state.add_read(alpha), None, libnode, "_alpha", mm.Memlet(alpha))
    if beta_input:
        state.add_edge(state.add_read(beta), None, libnode, "_beta", mm.Memlet(beta))

    return []
