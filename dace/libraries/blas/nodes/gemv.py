# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import copy
import warnings

import numpy as np

import dace.library
import dace.sdfg.nodes
from dace import memlet as mm
from dace import properties, symbolic
from dace.codegen.common import sym2cpp
from dace.frontend.common import op_repository as oprepo
from dace.libraries import hip_dialect
from dace.libraries.blas import blas_helpers, block, environments, gpu_dialect
from dace.libraries.blas.nodes import matmul
from dace.libraries.blas.nodes.gemm import _cast_to_dtype_str, _is_complex
from dace.libraries.blas.nodes.matmul import _get_matmul_operands
from dace.libraries.standard.environments.cuda import CUDA
from dace.ordered import OrderedSet
from dace.sdfg import SDFG, SDFGState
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
    return matmul._matrix_operand(a), x, y


def binds_a_value(*shapes: list) -> bool:
    """Whether a vector of ``shapes`` has one element, whose memlet binds the value a vendor call needs a pointer to.

    :param shapes: The shapes of the vectors.
    :return: True if a vendor call cannot take them.
    """
    return any(symbolic.equal_valued(1, shape[0]) for shape in shapes)


def _declare_parent_symbols(
    sdfg: SDFG, parent_sdfg: SDFG, exprs, parent_state: SDFGState | None = None, node=None
) -> None:
    """Declare the parent symbols actually free in ``exprs`` before any descriptor.

    Only names the parent SDFG declares are declared with its dtype/predicates/scale/shape and
    constant provenance (never hardcoded); scope-bound names are not in ``parent_sdfg.symbols``.
    A scope-owned name still needed by a descriptor shape (an enclosing loop iterator such as
    covariance's ``i``) is declared with exactly the scope dtype from ``defined`` and gains no
    assumptions, mapped onto the parent scope by the nested SDFG mapping. The common path walks
    nothing: ``symbols_defined_at`` and ``scope_bound_names`` run once at most, only when a used
    name is missing from the parent, with one cached result each.
    """
    free: dict[str, None] = {}
    for expr in exprs:
        if expr is None:
            continue
        try:
            symbolic.free_symbol_names(expr, free)
        except Exception:
            continue
    missing: list[str] = []
    for name in sorted(free):
        if name in sdfg.symbols or name in sdfg.arrays:
            continue
        if name in parent_sdfg.symbols:
            try:
                predicates = parent_sdfg.symbol_repo.params.predicates.get(name, frozenset())
            except Exception:
                predicates = frozenset()
            try:
                scale = symbolic.Scale.SMALL if name in parent_sdfg.symbol_repo.small else symbolic.Scale.DEFAULT
            except Exception:
                scale = symbolic.Scale.DEFAULT
            sdfg.add_symbol(name, parent_sdfg.symbols[name], predicates=predicates, scale=scale)
            if name in parent_sdfg.symbol_repo.shape_declared:
                sdfg.symbol_repo.shape_declared.add(name)
            if name in parent_sdfg.constants_prop and name not in sdfg.constants_prop:
                ctype, cval = parent_sdfg.constants_prop[name]
                sdfg.add_constant(name, cval, ctype)
        else:
            missing.append(name)
    if not missing:
        return
    try:
        from dace.sdfg.symbol_repo import scope_bound_names

        scope_names = scope_bound_names(parent_sdfg)
    except Exception:
        scope_names = set()
    # Scalar/constant fallback only for names no scope owns; scope-owned names are handled below
    # with exactly the scope dtype and never gain parent assumptions.
    remaining = [n for n in missing if n not in scope_names and n not in sdfg.symbols and n not in sdfg.arrays]
    if not remaining:
        still: list[str] = []
    else:
        still = []
        for name in remaining:
            arr = parent_sdfg.arrays.get(name)
            try:
                from dace import data as _data

                is_scalar = isinstance(arr, _data.Scalar)
            except Exception:
                is_scalar = False
            if is_scalar:
                sdfg.add_symbol(name, arr.dtype)
                continue
            if name in parent_sdfg.constants_prop and name not in sdfg.constants_prop:
                ctype, cval = parent_sdfg.constants_prop[name]
                sdfg.add_constant(name, cval, ctype)
                continue
            still.append(name)
    # Scope-owned names (an enclosing LoopRegion iterator or map parameter) are never declared as
    # ordinary parent symbols, but a descriptor shape naming one still needs it: declare it with
    # exactly the scope dtype, gaining no assumptions, mapped onto the parent scope.
    scoped = [n for n in missing if n in scope_names and n not in sdfg.symbols and n not in sdfg.arrays]
    need_defined = sorted(set(still) | set(scoped))
    if not need_defined or parent_state is None or node is None:
        return
    try:
        defined = parent_state.symbols_defined_at(node)
    except Exception:
        defined = {}
    for name in need_defined:
        if name in sdfg.symbols or name in sdfg.arrays:
            continue
        if name in defined:
            sdfg.add_symbol(name, defined[name])


@dace.library.expansion
class ExpandGemvPure(ExpandTransformation):
    environments = []

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        node.validate(parent_sdfg, parent_state)
        sdfg = dace.SDFG(node.label + "_sdfg")
        (
            (edge_a, outer_array_a, shape_a, strides_a),
            (edge_x, outer_array_x, full_shape_x, full_strides_x, shape_x, strides_x),
            (edge_y, outer_array_y, full_shape_y, full_strides_y, shape_y, strides_y),
        ) = gemv_operands(node, parent_state, parent_sdfg)
        _declare_parent_symbols(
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

        if symbolic.inequal_symbols(trans_shape_a[1], shape_x[0]):
            raise SyntaxError(f"Matrix-vector product size mismatch: {trans_shape_a[1]} vs. {shape_x[0]}")

        N, M = trans_shape_a[0], trans_shape_a[1]

        blas_helpers.check_one_device(outer_array_a, outer_array_x)

        _, array_a = sdfg.add_array("_A", shape_a, dtype_a, strides=strides_a, storage=outer_array_a.storage)
        _, array_x = sdfg.add_array("_x", shape_x, dtype_x, strides=strides_x, storage=outer_array_x.storage)
        array_y = sdfg.add_array("_y", shape_y, dtype_y, strides=strides_y, storage=outer_array_y.storage)[1]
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

        # Initialization map. Reserved (__-prefixed) connector name: after this expansion's
        # nested SDFG is inlined, a bare 'out' would collide with an outer array named 'out'.
        init_state.add_mapped_tasklet(
            "gemv_init",
            {"_o%d" % i: f"0:{symbolic.symstr(d)}" for i, d in enumerate(shape_y)},
            {},
            "__out = 0",
            {"__out": dace.Memlet("{}[{}]".format(mul_out, ",".join(["_o%d" % i for i in range(len(shape_y))])))},
            external_edges=True,
        )

        # Multiplication map
        state.add_mapped_tasklet(
            "_GEMV_",
            {"__i%d" % i: f"0:{s}" for i, s in enumerate([N, M])},
            {
                "__A": dace.Memlet("_A[{}]".format("__i1, __i0" if node.transA else "__i0, __i1")),
                "__x": dace.Memlet("_x[__i1]"),
                **alpha_inputs,
            },
            mul_program,
            {"__out": dace.Memlet(f"{mul_out}[__i0]", wcr="lambda x, y: x + y")},
            external_edges=True,
            output_nodes=output_nodes,
        )

        add_program = f"__y_out = ({beta} * __y_in) + __tmp"

        memlet_idx = "__i"

        # addition map
        if not zero:
            state.add_mapped_tasklet(
                "_Add_",
                {"__i": f"0:{N}"},
                {
                    "__y_in": dace.Memlet(f"_y[{memlet_idx}]"),
                    "__tmp": dace.Memlet(f"{mul_out}[__i]"),
                    **beta_inputs,
                },
                add_program,
                {"__y_out": dace.Memlet("_y[__i]")},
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
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        node.validate(parent_sdfg, parent_state)
        operands = _get_matmul_operands(node, parent_state, parent_sdfg, name_lhs="_A", name_rhs="_x", name_out="_y")
        sdfg = dace.SDFG(node.label + "_block")
        _declare_parent_symbols(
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
        if block.lanes_unsupported(node, sdfg):
            return ExpandGemvPure.expansion(node, parent_state, parent_sdfg, **kwargs)
        dtype = sdfg.arrays["_y"].dtype.base_type
        a = block.at(sdfg, "_A", *(("__j", "__i") if node.transA else ("__i", "__j")))
        result, values = block.scaled_sum(sdfg, "_y", node.alpha, node.beta, "__i")
        code = block.coefficients(dtype, **values) + block.block_contraction_code(
            [("__i", sdfg.arrays["_y"].shape[0])],
            [("__j", sdfg.arrays["_x"].shape[0])],
            f"{a} * {block.at(sdfg, '_x', '__j')}",
            f"{block.at(sdfg, '_y', '__i')} = {result};",
            dtype.ctype,
        )
        reads = {"__A": "_A", "__x": "_x"}
        if "_y" in node.in_connectors:
            reads["__y_in"] = "_y"
        return block.block_sdfg(node, parent_state, sdfg, code, tuple(values.values()), reads, {"__y": "_y"})


@dace.library.expansion
class ExpandGemvGPUBLAS(ExpandTransformation):
    environments = []

    @classmethod
    def expansion(cls, node: "Gemv", state, sdfg, m=None, n=None, **kwargs):
        node.validate(sdfg, state)

        (
            (edge_a, outer_array_a, shape_a, strides_a),
            (edge_x, outer_array_x, full_shape_x, full_strides_x, shape_x, strides_x),
            (edge_y, outer_array_y, full_shape_y, full_strides_y, shape_y, strides_y),
        ) = gemv_operands(node, state, sdfg)
        if binds_a_value(shape_x, shape_y):
            return ExpandGemvPure.expansion(node, state, sdfg, m=m, n=n, **kwargs)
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
        if strides_a[0] == 1:
            transA = not transA
            lda = strides_a[1]
        elif strides_a[1] == 1:
            lda = strides_a[0]
        else:
            warnings.warn("Matrix must be contiguous in at least one dimension. Falling back to pure expansion.")
            return ExpandGemvPure.expansion(node, state, sdfg, m=m, n=n, **kwargs)

        trans = cls.dialect.op("N" if transA else "T")
        if not transA:
            m, n = n, m

        if veclen != 1:
            warnings.warn("Vector GEMV not supported, falling back to pure")
            return ExpandGemvPure.expansion(node, state, sdfg, m=m, n=n, **kwargs)

        try:
            func, ctype, runtimetype = blas_helpers.cublas_type_metadata(dtype)
        except TypeError as ex:
            warnings.warn(f"{ex}. Falling back to pure expansion")
            return ExpandGemvPure.expansion(node, state, sdfg, m=m, n=n, **kwargs)
        # Use the vendor's type name for both the coefficients and the operands. The connectors are
        # dace::complex128 pointers, which do not convert to cuDoubleComplex*.
        ctype = cls.dialect.ctype(ctype)
        scal_func = func + "scal"
        func += "gemv"
        call_prefix = cls.environments[0].handle_setup_code(node)
        call_suffix = ""

        # Alpha and beta go in as host values, under host pointer mode for this call: under device mode rocBLAS
        # copies both back to the host (a synchronizing copy each) to test for a quick return.
        if isinstance(node.alpha, complex):
            alpha = f"{dtype.ctype}({node.alpha.real}, {node.alpha.imag})"
        else:
            alpha = f"{dtype.ctype}({node.alpha})"
        if isinstance(node.beta, complex):
            beta = f"{dtype.ctype}({node.beta.real}, {node.beta.imag})"
        else:
            beta = f"{dtype.ctype}({node.beta})"
        # A wired scale is read from its connector
        if "_alpha" in node.in_connectors:
            alpha = f"{dtype.ctype}(_alpha)"
        if "_beta" in node.in_connectors:
            beta = f"{dtype.ctype}(_beta)"

        # Set pointer mode to host
        call_prefix += f"""{cls.dialect.check_error}(
        {cls.dialect.set_pointer_mode}({cls.dialect.handle}, {cls.dialect.pointer_host}));
        {dtype.ctype} alpha = {alpha};
        {dtype.ctype} beta = {beta};
        """
        call_suffix += f"""
{cls.dialect.check_error}({cls.dialect.set_pointer_mode}({cls.dialect.handle}, {cls.dialect.pointer_device}));
        """
        alpha = f"({ctype} *)&alpha"
        beta = f"({ctype} *)&beta"

        call = f"""
{cls.dialect.check_error}({cls.dialect.routine(func)}({cls.dialect.handle}, {trans}, {symbolic.symstr(m)}, {symbolic.symstr(n)}, {alpha}, ({ctype} *)_A, {symbolic.symstr(lda)},
             ({ctype} *)_x, {symbolic.symstr(strides_x[0])}, {beta}, ({ctype} *)_y, {symbolic.symstr(strides_y[0])}));
                """
        # Same empty-contraction hazard as the cblas path, scaled on the device: cuBLAS also
        # returns early for a zero dimension and leaves ``_y`` unwritten. ``scal`` applies the
        # ``beta`` the skipped call owed, under whichever pointer mode this branch set up.
        y_len, contracted = (n, m) if trans == cls.dialect.op("T") else (m, n)
        if zero_extent_may_occur(contracted):
            scal = f"""
{cls.dialect.check_error}({cls.dialect.routine(scal_func)}({cls.dialect.handle}, {symbolic.symstr(y_len)}, {beta}, ({ctype} *)_y, {symbolic.symstr(strides_y[0])}));
                """
            call = f"if (({symbolic.symstr(contracted)}) <= 0) {{{scal}}} else {{{call}}}"
        code = call_prefix + call + call_suffix

        tasklet = dace.sdfg.nodes.Tasklet(
            node.name, node.in_connectors, node.out_connectors, code, language=dace.dtypes.Language.CPP
        )

        return tasklet


@dace.library.expansion
class ExpandGemvOpenBLAS(ExpandTransformation):
    environments = [environments.openblas.OpenBLAS]

    @staticmethod
    def expansion(node: "Gemv", state, sdfg, m=None, n=None, **kwargs):
        from dace.sdfg.scope import is_devicelevel_gpu

        if is_devicelevel_gpu(sdfg, state, node):
            return ExpandGemvPure.expansion(node, state, sdfg)

        node.validate(sdfg, state)

        (
            (edge_a, outer_array_a, shape_a, strides_a),
            (edge_x, outer_array_x, full_shape_x, full_strides_x, shape_x, strides_x),
            (edge_y, outer_array_y, full_shape_y, full_strides_y, shape_y, strides_y),
        ) = gemv_operands(node, state, sdfg)
        if binds_a_value(shape_x, shape_y):
            return ExpandGemvPure.expansion(node, state, sdfg, m=m, n=n, **kwargs)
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
        if strides_a[0] == 1:
            transA = not transA
            lda = strides_a[1]
        elif strides_a[1] == 1:
            lda = strides_a[0]
        else:
            warnings.warn("Matrix must be contiguous in at least one dimension. Falling back to pure expansion.")
            return ExpandGemvPure.expansion(node, state, sdfg, m=m, n=n, **kwargs)

        layout = "CblasColMajor"
        trans = "CblasNoTrans" if transA else "CblasTrans"
        if not transA:
            m, n = n, m

        if veclen != 1:
            warnings.warn("Vector GEMV not supported, falling back to pure.")
            return ExpandGemvPure.expansion(node, state, sdfg, m=m, n=n, **kwargs)

        try:
            func, ctype, runtimetype = blas_helpers.cublas_type_metadata(dtype)
        except TypeError as ex:
            warnings.warn(f"{ex}. Falling back to pure expansion")
            return ExpandGemvPure.expansion(node, state, sdfg, m=m, n=n, **kwargs)

        func = func.lower() + "gemv"

        # ``_y`` is read and updated in place when beta is not a literal 0
        values = blas_helpers.scales(node, alpha=node.alpha, beta=node.beta)
        scalars, arg = blas_helpers.scalar_arguments(dtype, **values)
        overwrites = blas_helpers.is_literal_scale(node, "beta", node.beta, 0)
        call = (
            f"cblas_{func}({layout}, {trans}, {sym2cpp(m)}, {sym2cpp(n)}, {arg['alpha']}, __A, {sym2cpp(lda)}, "
            f"__x, {sym2cpp(strides_x[0])}, {arg['beta']}, __y, {sym2cpp(strides_y[0])});"
        )
        # ``_y`` runs along the dimension BLAS does not contract over. An empty contraction returns without touching
        # ``_y``: at ``j == 0`` cholesky's freshly allocated output came back as garbage.
        y_len, contracted = (n, m) if trans == "CblasTrans" else (m, n)
        if zero_extent_may_occur(contracted):
            stride_y = sym2cpp(strides_y[0])
            # beta == 0: BLAS never reads y, and 0 * (uninitialized NaN) stays NaN
            y_value = "0" if overwrites else f"__beta * __y[__i * ({stride_y})]"
            call = (
                f"if (({sym2cpp(contracted)}) <= 0) {{\n"
                f"    for (long long __i = 0; __i < ({sym2cpp(y_len)}); ++__i) __y[__i * ({stride_y})] = {y_value};\n"
                f"}} else {{\n    {call}\n}}"
            )
        return blas_helpers.in_place_call(node, state, sdfg, "_y", "_y", scalars + call, overwrites=overwrites)


@dace.library.expansion
class ExpandGemvMKL(ExpandTransformation):
    environments = [environments.intel_mkl.IntelMKL]

    @staticmethod
    def expansion(*args, **kwargs):
        return ExpandGemvOpenBLAS.expansion(*args, **kwargs)


@dace.library.expansion
class ExpandGemvPBLAS(ExpandTransformation):
    environments = []

    @staticmethod
    def expansion(node: "Gemv", state, sdfg, m=None, n=None, **kwargs):
        node.validate(sdfg, state)
        (
            (edge_a, outer_array_a, shape_a, strides_a),
            (edge_x, outer_array_x, full_shape_x, full_strides_x, shape_x, strides_x),
            (edge_y, outer_array_y, full_shape_y, full_strides_y, shape_y, strides_y),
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
        sdfg.add_symbol(Px)
        sdfg.add_symbol(Py)

        @dace.program
        def _gemNv_pblas(_A: dtype[m, n], _x: dtype[n], _y: dtype[m]):
            lA = np.empty((m // Px, n // Py), dtype=_A.dtype)
            lx = np.empty((n // Px,), dtype=_x.dtype)
            dace.comm.BCScatter(_A, lA, (m // Px, n // Py))
            dace.comm.BCScatter(_x, lx, (n // Px, 1))
            ly = distr.MatMult(lA, lx, (m, n))
            dace.comm.BCGather(ly, _y, (m // Px, 1))

        @dace.program
        def _gemTv_pblas(_A: dtype[m, n], _x: dtype[m], _y: dtype[n]):
            lA = np.empty((m // Px, n // Py), dtype=_A.dtype)
            lx = np.empty((m // Px,), dtype=_x.dtype)
            dace.comm.BCScatter(_A, lA, (m // Px, n // Py))
            dace.comm.BCScatter(_x, lx, (m // Px, 1))
            ly = distr.MatMult(lx, lA, (m, n))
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


@dace.library.expansion
class ExpandGemvCuBLAS(ExpandGemvGPUBLAS):
    environments = [environments.cublas.cuBLAS]
    dialect = gpu_dialect.CUBLAS


ExpandGemvHipBLAS = hip_dialect.hip_expansion(ExpandGemvCuBLAS, environments.hipblas.hipBLAS, hip_dialect.BLAS)


@dace.library.node
class Gemv(dace.sdfg.nodes.LibraryNode):
    """BLAS ``?gemv``: ``_y = alpha * _A @ _x + beta * _y``, with ``_A^T`` if ``transA``."""

    # Global properties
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
    matrix_connectors = ("_A",)

    # Object fields
    alpha = properties.SymbolicProperty(allow_none=False, default=1, category="Semantics")

    def folds_onto_output(self) -> bool:
        return self.folds_by_beta(self.beta)

    beta = properties.SymbolicProperty(allow_none=False, default=0, category="Semantics")

    transA = properties.Property(dtype=bool, category="Semantics", desc="Whether to transpose A before multiplying")

    n = properties.SymbolicProperty(allow_none=True, default=None, category="Semantics")
    m = properties.SymbolicProperty(allow_none=True, default=None, category="Semantics")

    def __init__(self, name, location=None, transA=False, alpha=1, beta=0):
        super().__init__(
            name,
            location=location,
            inputs=OrderedSet(("_A", "_x"))
            if symbolic.equal_valued(0, symbolic.pystr_to_symbolic(beta))
            else OrderedSet(("_A", "_x", "_y")),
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
                size_a = blas_helpers.matrix_view(memlet.subset)[0]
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

        # Equalized, not raw '!=': the two subsets can carry the same name as different sympy
        # instances, which compare unequal by identity and reject matching shapes.
        if symbolic.inequal_symbols(a_cols, size_x[0]):
            raise ValueError(f"Columns of A ({a_cols}) don't match size of x ({size_x[0]}).")

        out_edges = blas_helpers.data_out_edges(self, state)
        if len(out_edges) != 1:
            raise ValueError("Expected exactly one output from matrix-vector product")
        blas_helpers.reject_overlapping_output(self, state, "_y", accumulator="_y")
        out_memlet = out_edges[0].data

        out_subset = copy.deepcopy(out_memlet.subset)
        out_subset.squeeze()
        size_y_out = out_subset.size()
        if size_y_in is not None and not symbolic.shapes_equal(size_y_in, size_y_out):
            raise ValueError("Input y-vector must match output y-vector.")
        if len(size_y_out) != 1 or symbolic.inequal_symbols(size_y_out[0], a_rows):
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
