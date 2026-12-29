# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy

import numpy as np

import dace.library
import dace.sdfg.nodes
from dace import memlet as mm
from dace import properties, symbolic
from dace.codegen.common import sym2cpp
from dace.frontend.common import op_repository as oprepo
from dace.libraries import hip_dialect
from dace.libraries.blas import blas_helpers, block, environments
from dace.libraries.blas.blas_helpers import folds_by_beta
from dace.libraries.blas.nodes.gemm import _cast_to_dtype_str, _is_complex
from dace.libraries.blas.nodes.matmul import _get_matmul_operands, _matrix_operand
from dace.libraries.standard.environments.cuda import CUDA
from dace.libraries.standard.helper import free_parameters
from dace.sdfg import SDFG, SDFGState
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.symbol_scopes import declare_parent_symbols
from dace.transformation.transformation import ExpandTransformation


def zero_extent_may_occur(extent) -> bool:
    """True unless ``extent`` is provably a positive constant.

    ``gemv`` returns IMMEDIATELY when either dimension is 0 -- without applying ``beta`` -- so a
    contraction that can be empty leaves the output at whatever was already in memory. With
    ``beta == 0`` the caller is promised a written result and gets uninitialized storage instead.
    A provably positive extent skips the guard so the common shape stays a bare library call.
    """
    try:
        value = symbolic.simplify(symbolic.pystr_to_symbolic(str(extent)))
    except Exception:
        return True
    return not (value.is_number and value > 0)


def coefficient_str(value, dtype) -> str:
    """``value`` spelled in ``dtype`` when it is a number, and as written, parenthesized, when it is symbolic: ``s + 1``
    scales as a whole."""
    if (isinstance(value, str) or symbolic.issymbolic(value)) and not symbolic.pystr_to_symbolic(value).is_number:
        return f"({value})"
    return _cast_to_dtype_str(complex(value) if _is_complex(dtype) else value, dtype)


def typed_scale_term(node: "Gemv", name: str, value, dtype) -> tuple[str, dict]:
    """:func:`blas_helpers.scale_term`, with a numeric coefficient in the element type: C++ has no operator* for
    int and std::complex."""
    if f"_{name}" in node.in_connectors:
        return blas_helpers.scale_term(node, name, value)
    return coefficient_str(value, dtype), {}


def gemv_operands(node: "Gemv", state: dace.SDFGState, sdfg: dace.SDFG) -> tuple:
    """The operands of ``node``, with ``_A`` in its matrix view: a genuine ``(N, 1)`` keeps both dimensions.

    :return: ``_A`` as ``(edge, descriptor, shape, strides)``, then the two vectors as :func:`_get_matmul_operands` does.
    """
    a, x, y = _get_matmul_operands(node, state, sdfg, name_lhs="_A", name_rhs="_x", name_out="_y")
    return _matrix_operand(a), x, y


def binds_a_value(*shapes: list) -> bool:
    """Whether a vector of ``shapes`` has one element, whose memlet binds the value a vendor call needs a pointer to.

    :param shapes: The shapes of the vectors.
    :return: True if a vendor call cannot take them.
    """
    return any(symbolic.equal_valued(1, shape[0]) for shape in shapes)


def gemv_unsupported(node, state, sdfg, library: str) -> str | None:
    """Why ``library``'s ``?gemv`` cannot compute ``node``, or None."""
    node.validate(sdfg, state)
    (
        (_, _, _, strides_a),
        (_, outer_array_x, _, _, shape_x, _),
        (_, _, _, _, shape_y, _),
    ) = gemv_operands(node, state, sdfg)
    if binds_a_value(shape_x, shape_y):
        return f"{library} ?gemv takes a buffer, and a one-element vector is a scalar"
    if strides_a[0] != 1 and strides_a[1] != 1:
        return "the matrix must be contiguous in at least one dimension"
    if outer_array_x.dtype.veclen != 1:
        return "vector GEMV is not supported"
    try:
        blas_helpers.cublas_type_metadata(outer_array_x.dtype.base_type)
    except TypeError as ex:
        return str(ex)
    return None


@dace.library.expansion
class ExpandGemvPure(ExpandTransformation):
    environments = []

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        node.validate(parent_sdfg, parent_state)
        sdfg = dace.SDFG(node.label + "_sdfg")
        (
            (edge_a, outer_array_a, shape_a, strides_a),
            (edge_x, outer_array_x, _, _, shape_x, strides_x),
            (edge_y, outer_array_y, _, _, shape_y, strides_y),
        ) = gemv_operands(node, parent_state, parent_sdfg)
        declare_parent_symbols(
            sdfg,
            parent_sdfg,
            [shape_a, strides_a, shape_x, strides_x, shape_y, strides_y, node.alpha, node.beta, node.m, node.n],
            parent_state,
            node,
        )
        dtype_a = outer_array_a.dtype.type
        dtype_x = outer_array_x.dtype.type
        dtype_y = outer_array_y.dtype.type

        if outer_array_a.dtype.veclen > 1 or outer_array_x.dtype.veclen > 1:
            raise NotImplementedError("Vectorization for pure GEMV NYI.")

        if node.transA:
            trans_shape_a = list(reversed(shape_a))
        else:
            trans_shape_a = shape_a

        if trans_shape_a[1] != shape_x[0]:
            raise SyntaxError(f"Matrix-vector product size mismatch: {trans_shape_a[1]} vs. {shape_x[0]}")

        N, M = trans_shape_a[0], trans_shape_a[1]

        blas_helpers.check_one_device(outer_array_a, outer_array_x)

        _, array_a = sdfg.add_array("_A", shape_a, dtype_a, strides=strides_a, storage=outer_array_a.storage)
        _, array_x = sdfg.add_array("_x", shape_x, dtype_x, strides=strides_x, storage=outer_array_x.storage)
        _, array_y = sdfg.add_array("_y", shape_y, dtype_y, strides=strides_y, storage=outer_array_y.storage)
        blas_helpers.add_scale_scalars(sdfg, node, parent_state, parent_sdfg)

        alpha, alpha_inputs = typed_scale_term(node, "alpha", node.alpha, dtype_a)
        beta, beta_inputs = typed_scale_term(node, "beta", node.beta, dtype_y)
        zero = blas_helpers.is_literal_scale(node, "beta", node.beta, 0)
        mul_program = f"__out = {alpha} * __A * __x"

        init_state = sdfg.add_state(node.label + "_initstate")
        state = sdfg.add_state_after(init_state, node.label + "_state")

        if zero:
            mul_out, mul_out_array = "_y", array_y
            output_nodes = None
        else:
            mul_out, mul_out_array = tmp, array_tmp = sdfg.add_transient(
                "gemv_tmp", shape_y, dtype_y, storage=outer_array_y.storage, find_new_name=True
            )

            access_tmp = state.add_read(tmp)
            output_nodes = {mul_out: access_tmp}

        row, col, i, *out = free_parameters(
            ["__i0", "__i1", "__i", *(f"_o{d}" for d in range(len(shape_y)))], [*sdfg.arrays.values(), node]
        )

        # Initialization map
        init_state.add_mapped_tasklet(
            "gemv_init",
            {o: f"0:{symbolic.symstr(d)}" for o, d in zip(out, shape_y)},
            {},
            "out = 0",
            {"out": dace.Memlet(f"{mul_out}[{','.join(out)}]")},
            external_edges=True,
        )

        # Multiplication map
        state.add_mapped_tasklet(
            "_GEMV_",
            {row: f"0:{N}", col: f"0:{M}"},
            {
                "__A": dace.Memlet(f"_A[{col}, {row}]" if node.transA else f"_A[{row}, {col}]"),
                "__x": dace.Memlet(f"_x[{col}]"),
                **alpha_inputs,
            },
            mul_program,
            {"__out": dace.Memlet(f"{mul_out}[{row}]", wcr="lambda x, y: x + y")},
            external_edges=True,
            output_nodes=output_nodes,
        )

        add_program = f"__y_out = ({beta} * __y_in) + __tmp"

        # addition map
        if not zero:
            state.add_mapped_tasklet(
                "_Add_",
                {i: f"0:{N}"},
                {
                    "__y_in": dace.Memlet(f"_y[{i}]"),
                    "__tmp": dace.Memlet(f"{mul_out}[{i}]"),
                    **beta_inputs,
                },
                add_program,
                {"__y_out": dace.Memlet(f"_y[{i}]")},
                external_edges=True,
                input_nodes={mul_out: access_tmp},
            )

        return sdfg


@dace.library.expansion
class ExpandGemvCUDABlock(ExpandTransformation):
    """In-kernel GEMV by ONE thread block: each lane computes rows of ``_y``, strided over the block."""

    runs_inside_kernel = True
    environments = [CUDA]

    @staticmethod
    def lane_sdfg(node, parent_state, parent_sdfg):
        operands = _get_matmul_operands(node, parent_state, parent_sdfg, name_lhs="_A", name_rhs="_x", name_out="_y")
        sdfg = dace.SDFG(node.label + "_block")
        declare_parent_symbols(
            sdfg,
            parent_sdfg,
            [list(operand[2]) + list(operand[3]) + list(operand[4]) + list(operand[5]) for operand in operands]
            + [node.alpha, node.beta, node.m, node.n],
            parent_state,
            node,
        )
        for name, operand in zip(("_A", "_x", "_y"), operands):
            desc, shape, strides = operand[1], operand[4], operand[5]
            sdfg.add_array(name, shape, desc.dtype, strides=strides, storage=desc.storage)
        return sdfg

    @classmethod
    def unsupported(cls, node, state, sdfg):
        return block.lanes_unsupported(node, cls.lane_sdfg(node, state, sdfg))

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        node.validate(parent_sdfg, parent_state)
        ExpandGemvCUDABlock.require_supported(node, parent_state, parent_sdfg)
        sdfg = ExpandGemvCUDABlock.lane_sdfg(node, parent_state, parent_sdfg)
        i, j = free_parameters(["__i", "__j"], [*sdfg.arrays.values(), node])
        dtype = sdfg.arrays["_y"].dtype.base_type
        a = block.at(sdfg, "_A", *((j, i) if node.transA else (i, j)))
        result, values = block.scaled_sum(sdfg, "_y", node.alpha, node.beta, i)
        code = block.coefficients(dtype, **values) + block.block_contraction_code(
            [(i, sdfg.arrays["_y"].shape[0])],
            [(j, sdfg.arrays["_x"].shape[0])],
            f"{a} * {block.at(sdfg, '_x', j)}",
            f"{block.at(sdfg, '_y', i)} = {result};",
            dtype.ctype,
        )
        reads = {"__A": "_A", "__x": "_x"}
        if "_y" in node.in_connectors:
            reads["__y_in"] = "_y"
        return block.block_sdfg(node, parent_state, sdfg, code, tuple(values.values()), reads, {"__y": "_y"})


@dace.library.expansion
class ExpandGemvCuBLAS(ExpandTransformation):
    environments = [environments.cublas.cuBLAS]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        return gemv_unsupported(node, state, sdfg, "cuBLAS")

    @staticmethod
    def expansion(node: "Gemv", state, sdfg, m=None, n=None, **kwargs):
        ExpandGemvCuBLAS.require_supported(node, state, sdfg)
        node.validate(sdfg, state)

        (
            (edge_a, outer_array_a, shape_a, strides_a),
            (edge_x, outer_array_x, _, _, shape_x, strides_x),
            (edge_y, outer_array_y, _, _, shape_y, strides_y),
        ) = gemv_operands(node, state, sdfg)
        dtype = outer_array_x.dtype.base_type
        m = m or node.m
        n = n or node.n
        if m is None:
            m = shape_y[0]
        if n is None:
            n = shape_x[0]

        y_len, k_dim = m, n

        transA = node.transA
        if strides_a[0] == 1:
            transA = not transA
            lda = strides_a[1]
        else:
            lda = strides_a[0]

        trans = "CUBLAS_OP_N" if transA else "CUBLAS_OP_T"
        if not transA:
            m, n = n, m

        gpu = blas_helpers.cublas_dtype(dtype)
        scales = blas_helpers.cublas_scales(node, state, sdfg, gpu, dtype, alpha=node.alpha, beta=node.beta)
        arg = scales.args
        overwrites = blas_helpers.is_literal_scale(node, "beta", node.beta, 0)
        gemv_call = (
            f"{gpu.routine('gemv')}({blas_helpers.CUBLAS_HANDLE}, {trans}, {sym2cpp(m)}, {sym2cpp(n)}, {arg['alpha']}, "
            f"{gpu.pointer('__A')}, {sym2cpp(lda)}, {gpu.pointer('__x')}, {sym2cpp(strides_x[0])}, {arg['beta']}, "
            f"{gpu.pointer('__y')}, {sym2cpp(strides_y[0])})"
        )
        # cuBLAS/hipBLAS gemv returns immediately when the contracted dimension is 0 without zeroing or scaling y.
        # On contiguous y with literal beta == 0, gpuMemsetAsync also clears uninitialized NaN bit patterns.
        k_sym = symbolic.pystr_to_symbolic(k_dim)
        if k_sym.is_number and int(k_sym) > 0:
            code = blas_helpers.cublas_call_code(environments.cublas.cuBLAS, node, scales, gemv_call)
        else:
            if overwrites and symbolic.equal_valued(strides_y[0], 1):
                empty_stmt = (
                    f"DACE_GPU_CHECK(gpuMemsetAsync(__y, 0, ({sym2cpp(y_len)}) * sizeof({dtype.ctype}), "
                    f"__dace_current_stream));"
                )
            else:
                scal_call = (
                    f"{gpu.routine('scal')}({blas_helpers.CUBLAS_HANDLE}, {sym2cpp(y_len)}, {arg['beta']}, "
                    f"{gpu.pointer('__y')}, {sym2cpp(strides_y[0])})"
                )
                empty_stmt = f"dace::blas::CheckCublasError({scal_call});"
            body = (
                f"{scales.declarations}"
                f"if (({sym2cpp(k_dim)}) <= 0) {{\n"
                f"    if (({sym2cpp(y_len)}) > 0) {{ {empty_stmt} }}\n"
                f"}} else {{\n"
                f"    dace::blas::CheckCublasError({gemv_call});\n"
                f"}}"
            )
            code = environments.cublas.cuBLAS.handle_setup_code(node) + (
                f"{body}\n" if scales.device else blas_helpers.cublas_host_scalar_mode(body)
            )
        return blas_helpers.in_place_call(
            node, state, sdfg, "_y", "_y", code, overwrites=overwrites, device_scales=scales.device
        )


@dace.library.expansion
class ExpandGemvOpenBLAS(ExpandTransformation):
    environments = [environments.openblas.OpenBLAS]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        if is_devicelevel_gpu(sdfg, state, node):
            return "cblas cannot run inside a GPU kernel"
        return gemv_unsupported(node, state, sdfg, "cblas")

    @staticmethod
    def expansion(node: "Gemv", state, sdfg, m=None, n=None, **kwargs):
        ExpandGemvOpenBLAS.require_supported(node, state, sdfg)
        node.validate(sdfg, state)

        (
            (edge_a, outer_array_a, shape_a, strides_a),
            (edge_x, outer_array_x, _, _, shape_x, strides_x),
            (edge_y, outer_array_y, _, _, shape_y, strides_y),
        ) = gemv_operands(node, state, sdfg)
        dtype_a = outer_array_a.dtype.type
        dtype = outer_array_x.dtype.base_type

        m = m or node.m
        n = n or node.n
        if m is None:
            m = shape_y[0]
        if n is None:
            n = shape_x[0]

        transA = node.transA
        if strides_a[0] == 1:
            transA = not transA
            lda = strides_a[1]
        else:
            lda = strides_a[0]

        layout = "CblasColMajor"
        trans = "CblasNoTrans" if transA else "CblasTrans"
        if not transA:
            m, n = n, m

        func, ctype, runtimetype = blas_helpers.cublas_type_metadata(dtype)

        func = func.lower() + "gemv"

        # ``_y`` is read and updated in place when beta is not a literal 0
        values = blas_helpers.scales(node, alpha=node.alpha, beta=node.beta)
        scalars, arg = blas_helpers.scalar_arguments(dtype, **values)
        call = (
            f"cblas_{func}({layout}, {trans}, {sym2cpp(m)}, {sym2cpp(n)}, {arg['alpha']}, __A, {sym2cpp(lda)}, "
            f"__x, {sym2cpp(strides_x[0])}, {arg['beta']}, __y, {sym2cpp(strides_y[0])});"
        )
        overwrites = blas_helpers.is_literal_scale(node, "beta", node.beta, 0)
        # ``_y`` runs along the dimension BLAS does not contract over. An empty contraction returns without touching
        # ``_y``: at ``j == 0`` cholesky's freshly allocated output came back as garbage.
        y_len, contracted = (n, m) if trans == "CblasTrans" else (m, n)
        if zero_extent_may_occur(contracted):
            (i,) = free_parameters(
                ["__i"], [outer_array_a, outer_array_x, outer_array_y, edge_y.data.subset, edge_a.data.subset, node]
            )
            stride_y = sym2cpp(strides_y[0])
            # beta == 0: BLAS never reads y, and 0 * (uninitialized NaN) stays NaN
            y_value = "0" if overwrites else f"__beta * __y[{i} * ({stride_y})]"
            call = (
                f"if (({sym2cpp(contracted)}) <= 0) {{\n"
                f"    for (long long {i} = 0; {i} < ({sym2cpp(y_len)}); ++{i}) __y[{i} * ({stride_y})] = {y_value};\n"
                f"}} else {{\n    {call}\n}}"
            )
        return blas_helpers.in_place_call(node, state, sdfg, "_y", "_y", scalars + call, overwrites=overwrites)


@dace.library.expansion
class ExpandGemvMKL(ExpandTransformation):
    environments = [environments.intel_mkl.IntelMKL]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        return ExpandGemvOpenBLAS.unsupported(node, state, sdfg)

    @staticmethod
    def expansion(*args, **kwargs):
        return ExpandGemvOpenBLAS.expansion(*args, **kwargs)


@dace.library.expansion
class ExpandGemvPBLAS(ExpandTransformation):
    environments = []

    @classmethod
    def unsupported(cls, node, state, sdfg):
        wired = {"_alpha", "_beta"} & set(node.in_connectors)
        if wired or not symbolic.equal_valued(1, node.alpha) or not symbolic.equal_valued(0, node.beta):
            return "the PBLAS lowering delegates to dace.distr.MatMult, which takes no alpha or beta"
        return None

    @staticmethod
    def expansion(node: "Gemv", state, sdfg, m=None, n=None, **kwargs):
        ExpandGemvPBLAS.require_supported(node, state, sdfg)
        ExpandGemvCuBLAS.require_supported(node, state, sdfg)
        node.validate(sdfg, state)
        (
            (edge_a, outer_array_a, shape_a, strides_a),
            (edge_x, outer_array_x, _, _, shape_x, strides_x),
            (edge_y, outer_array_y, _, _, shape_y, strides_y),
        ) = gemv_operands(node, state, sdfg)
        dtype_a = outer_array_a.dtype.type
        dtype = outer_array_x.dtype.base_type
        veclen = outer_array_x.dtype.veclen
        m = m or node.m
        n = n or node.n
        if m is None:
            m = shape_y[0]
        if n is None:
            n = shape_x[0]

        transA = node.transA

        Px = dace.symbol("Px", dtype=dace.int32, integer=True, positive=True)
        Py = dace.symbol("Py", dtype=dace.int32, integer=True, positive=True)
        try:
            sdfg.add_symbol("Px", dace.int32)
            sdfg.add_symbol("Py", dace.int32)
        except FileExistsError:
            pass

        @dace.program
        def _gemNv_pblas(_A: dtype[m, n], _x: dtype[n], _y: dtype[m]):
            lA = np.empty((m // Px, n // Py), dtype=_A.dtype)
            lx = np.empty((n // Px,), dtype=_x.dtype)
            dace.comm.BCScatter(_A, lA, (m // Px, n // Py))
            dace.comm.BCScatter(_x, lx, (n // Px, 1))
            ly = dace.distr.MatMult(lA, lx, (m, n))
            dace.comm.BCGather(ly, _y, (m // Px, 1))

        @dace.program
        def _gemTv_pblas(_A: dtype[m, n], _x: dtype[m], _y: dtype[n]):
            lA = np.empty((m // Px, n // Py), dtype=_A.dtype)
            lx = np.empty((m // Px,), dtype=_x.dtype)
            dace.comm.BCScatter(_A, lA, (m // Px, n // Py))
            dace.comm.BCScatter(_x, lx, (m // Px, 1))
            ly = dace.distr.MatMult(lx, lA, (m, n))
            dace.comm.BCGather(ly, _y, (n // Px, 1))

        # NOTE: The following is done to avoid scalar promotion, which results
        # in ValueError: Node type "BlockCyclicScatter" not supported for
        # promotion
        if transA:
            sdfg = _gemTv_pblas.to_sdfg(simplify=False)
        else:
            sdfg = _gemNv_pblas.to_sdfg(simplify=False)
        sdfg.simplify()
        return sdfg


ExpandGemvHipBLAS = hip_dialect.hip_expansion(
    "ExpandGemvHipBLAS", ExpandGemvCuBLAS, environments.hipblas.hipBLAS, hip_dialect.BLAS
)


@dace.library.node
class Gemv(dace.sdfg.nodes.LibraryNode):
    """BLAS ``?gemv``: ``_y = alpha * _A @ _x + beta * _y``, with ``_A^T`` if ``transA``. The ``_y`` that ``beta`` scales is
    the value on the input connector, whichever container or subset it is read from, else what the output holds."""

    # Global properties
    #: Its expansions read the operands from the memlet subsets (``blas_helpers.operand``)
    operand_subsets = "squeeze"

    expansions_overwrite_outputs = True
    prior_operand = "_y"
    promoted_operands = ("_A", "_x")
    implementations = {
        "pure": ExpandGemvPure,
        "OpenBLAS": ExpandGemvOpenBLAS,
        "MKL": ExpandGemvMKL,
        "cuBLAS": ExpandGemvCuBLAS,
        "hipBLAS": ExpandGemvHipBLAS,
        "rocBLAS": ExpandGemvHipBLAS,
        "PBLAS": ExpandGemvPBLAS,
        "CUDA (block strided)": ExpandGemvCUDABlock,
    }
    default_implementation = None
    coefficient_properties = {"_alpha": "alpha", "_beta": "beta"}
    matrix_connectors = ("_A",)

    # Object fields
    alpha = properties.SymbolicProperty(allow_none=False, default=1, category="Semantics")

    def folds_onto_output(self) -> bool:
        return folds_by_beta(self.beta)

    beta = properties.SymbolicProperty(allow_none=False, default=0, category="Semantics")

    transA = properties.Property(dtype=bool, category="Semantics", desc="Whether to transpose A before multiplying")

    n = properties.SymbolicProperty(allow_none=True, default=None, category="Semantics")
    m = properties.SymbolicProperty(allow_none=True, default=None, category="Semantics")

    def __init__(self, name, location=None, transA=False, alpha=1, beta=0):
        super().__init__(
            name,
            location=location,
            # A string beta is an expression: "s - 3" is parsed before it is compared with 0
            inputs={"_A", "_x"} if symbolic.equal_valued(0, symbolic.pystr_to_symbolic(beta)) else {"_A", "_x", "_y"},
            outputs={"_y"},
        )
        self.transA = transA
        self.alpha = blas_helpers.real_scale(alpha)
        self.beta = blas_helpers.real_scale(beta)

    def validate(self, sdfg, state):
        if len(blas_helpers.data_in_edges(self, state)) not in [2, 3]:
            raise ValueError("Expected 2 or 3 inputs to GEMV")
        size_y_in = None
        for _, _, _, dst_conn, memlet in state.in_edges(self):
            if dst_conn == "_A":
                size_a, _ = blas_helpers.matrix_view(memlet.subset)
            if dst_conn == "_x":
                subset = copy.deepcopy(memlet.subset)
                subset.squeeze()
                size_x = subset.size()
            if dst_conn == "_y":
                subset = copy.deepcopy(memlet.subset)
                subset.squeeze()
                size_y_in = subset.size()

        if len(size_a) != 2 or len(size_x) != 1:
            raise ValueError("Matrix-vector product only supported on matrix-vector input")

        a_cols = size_a[1] if not self.transA else size_a[0]
        a_rows = size_a[0] if not self.transA else size_a[1]

        if a_cols != size_x[0]:
            raise ValueError(f"Columns of A ({a_cols}) don't match size of x ({size_x[0]}).")

        out_edges = blas_helpers.data_out_edges(self, state)
        if len(out_edges) != 1:
            raise ValueError("Expected exactly one output from matrix-vector product")
        blas_helpers.reject_overlapping_output(self, state, "_y", "_y")
        out_memlet = out_edges[0].data

        out_subset = copy.deepcopy(out_memlet.subset)
        out_subset.squeeze()
        size_y_out = out_subset.size()
        if size_y_in is not None and size_y_in != size_y_out:
            raise ValueError("Input y-vector must match output y-vector.")
        if len(size_y_out) != 1 or size_y_out[0] != a_rows:
            raise ValueError("Vector input to GEMV must match matrix rows.")


# Numpy replacement
@oprepo.replaces("dace.libraries.blas.gemv")
@oprepo.replaces("dace.libraries.blas.Gemv")
def gemv_libnode(pv: "ProgramVisitor", sdfg: SDFG, state: SDFGState, A, x, y, alpha, beta, trans=None):
    # Get properties
    if trans is None:
        trans = sdfg.arrays[x].shape[0] == sdfg.arrays[A].shape[0]

    # Add nodes
    A_in, x_in = (state.add_read(name) for name in (A, x))
    y_out = state.add_write(y)

    libnode = Gemv("gemv", transA=trans)
    state.add_node(libnode)

    # Connect nodes
    state.add_edge(A_in, None, libnode, "_A", mm.Memlet(A))
    state.add_edge(x_in, None, libnode, "_x", mm.Memlet(x))
    state.add_edge(libnode, "_y", y_out, None, mm.Memlet(y))
    libnode.alpha = blas_helpers.connect_scale(sdfg, state, libnode, "alpha", alpha)
    libnode.beta = blas_helpers.connect_scale(sdfg, state, libnode, "beta", beta)

    if beta != 0:
        y_in = state.add_read(y)
        libnode.add_in_connector("_y")
        state.add_edge(y_in, None, libnode, "_y", mm.Memlet(y))

    return []
