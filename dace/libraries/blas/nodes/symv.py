# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import dace
from dace import SDFG, SDFGState, library, properties, subsets, symbolic
from dace import memlet as mm
from dace.codegen.common import sym2cpp
from dace.frontend.common import op_repository as oprepo
from dace.libraries.blas import blas_helpers, block, vendor
from dace.libraries.blas.blas_helpers import operand
from dace.libraries.standard.environments.cuda import CUDA
from dace.libraries.standard.helper import free_parameters
from dace.sdfg import nodes
from dace.transformation.transformation import ExpandTransformation


def stored_and_mirrored(uplo: bool, inner_is_row: bool, fixed: str, extent) -> tuple[subsets.Range, subsets.Range]:
    """The ranges of one index of a symmetric matrix's elements whose other index is ``fixed``: those stored at their
    position, and those stored at their mirror, when only the upper (``uplo``) or lower triangle is referenced.

    :param inner_is_row: Whether the ranged index is the row index.
    :param extent: The extent of the ranged index.
    """
    i = symbolic.pystr_to_symbolic(fixed)
    # Upper: row <= col. The ranged index starts at ``fixed`` for an upper column or a lower row.
    if uplo != inner_is_row:
        return subsets.Range([(i, extent - 1, 1)]), subsets.Range([(0, i - 1, 1)])
    return subsets.Range([(0, i, 1)]), subsets.Range([(i + 1, extent - 1, 1)])


def symmetric_element(uplo: bool, row: str, col: str) -> str:
    """The condition under which element ``(row, col)`` of a symmetric matrix is stored at that position rather than
    at its mirror, when only the upper (``uplo``) or lower triangle is referenced."""
    return f"{row} <= {col}" if uplo else f"{row} >= {col}"


@library.expansion
class ExpandSymvPure(ExpandTransformation):
    environments: list[type] = []

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        node.validate(parent_sdfg, parent_state)
        sdfg = blas_helpers.connector_sdfg(node, parent_state, parent_sdfg)
        i, j = free_parameters(["__i", "__j"], [*sdfg.arrays.values(), node])
        n = sdfg.arrays["_x"].shape[0]
        init = sdfg.add_state(f"{node.label}_init")
        # As in BLAS, beta == 0 does not read y, so NaN there does not reach the result
        alpha, alpha_inputs = blas_helpers.scale_term(node, "alpha", node.alpha)
        beta, beta_inputs = blas_helpers.scale_term(node, "beta", node.beta)
        if blas_helpers.is_literal_scale(node, "beta", node.beta, 0):
            blas_helpers.add_fill(init, "_yout")
        else:
            init.add_mapped_tasklet(
                "scale_y",
                {i: f"0:{n}"},
                {"__y": dace.Memlet(f"_yin[{i}]"), **beta_inputs},
                f"__out = {beta} * __y",
                {"__out": dace.Memlet(f"_yout[{i}]")},
                external_edges=True,
            )
        # Each row sums the stored triangle's elements, then those read at their mirror
        after = init
        for ranged, a in zip(stored_and_mirrored(node.uplo, False, i, n), (f"_A[{i}, {j}]", f"_A[{j}, {i}]")):
            after = sdfg.add_state_after(after, f"{node.label}_product")
            blas_helpers.add_nested_mapped_tasklet(
                after,
                "symv",
                {i: subsets.Range([(0, n - 1, 1)])},
                {j: ranged},
                {"__a": dace.Memlet(a), "__x": dace.Memlet(f"_x[{j}]"), **alpha_inputs},
                f"__out = {alpha} * __a * __x",
                {"__out": dace.Memlet(f"_yout[{i}]", wcr="lambda a, b: a + b")},
            )
        return sdfg


def symv_unsupported(node, state, sdfg, gpu_environment) -> str | None:
    reason = blas_helpers.vendor_unsupported(node, state, sdfg, gpu_environment, "_A", ("_A",))
    # CBLAS has no complex symv
    if reason is None and gpu_environment is None and operand(node, state, sdfg, "_A").desc.dtype.is_complex():
        return "cblas has no complex ?symv"
    return reason


def symv_call(node, state, sdfg, environment=None) -> SDFG:
    """``_yout = _yin``, then ``?symv`` updates ``_yout`` in place, through CBLAS or the GPU library of ``environment``."""
    a, x, yout = (operand(node, state, sdfg, c) for c in ("_A", "_x", "_yout"))
    prefix = blas_helpers.blas_prefix(a.desc.dtype)
    layout = blas_helpers.matrix_layout(a)
    if environment is not None:
        # A row-major symmetric matrix is its own transpose in column-major order, with the other triangle stored
        gpu = blas_helpers.cublas_dtype(a.desc.dtype)
        scales = blas_helpers.cublas_scales(node, state, sdfg, gpu, a.desc.dtype, alpha=node.alpha, beta=node.beta)
        arg = scales.args
        upper = node.uplo != layout.row_major
        call = (
            f"{gpu.routine('symv')}({blas_helpers.CUBLAS_HANDLE}, {blas_helpers.cublas_fill(upper)}, {sym2cpp(x.shape[0])}, {arg['alpha']}, "
            f"{gpu.pointer('__A')}, {sym2cpp(layout.leading[0])}, {gpu.pointer('__x')}, {sym2cpp(x.strides[0])}, {arg['beta']}, "
            f"{gpu.pointer('__yout')}, {sym2cpp(yout.strides[0])})"
        )
        code = blas_helpers.cublas_call_code(environment, node, scales, call)
        overwrites = blas_helpers.is_literal_scale(node, "beta", node.beta, 0)
        return blas_helpers.in_place_call(
            node, state, sdfg, "_yin", "_yout", code, overwrites=overwrites, device_scales=scales.device
        )
    values = blas_helpers.scales(node, alpha=node.alpha, beta=node.beta)
    scalars, arg = blas_helpers.scalar_arguments(a.desc.dtype, **values)
    order = "CblasRowMajor" if layout.row_major else "CblasColMajor"
    uplo = "CblasUpper" if node.uplo else "CblasLower"
    call = (
        f"cblas_{prefix.lower()}symv({order}, {uplo}, {sym2cpp(x.shape[0])}, {arg['alpha']}, __A, {sym2cpp(layout.leading[0])}, __x, "
        f"{sym2cpp(x.strides[0])}, {arg['beta']}, __yout, {sym2cpp(yout.strides[0])});"
    )
    overwrites = blas_helpers.is_literal_scale(node, "beta", node.beta, 0)
    return blas_helpers.in_place_call(node, state, sdfg, "_yin", "_yout", scalars + call, overwrites=overwrites)


@library.expansion
class ExpandSymvCUDABlock(ExpandTransformation):
    """In-kernel SYMV by ONE thread block: each lane computes rows of ``_yout``, strided over the block."""

    runs_inside_kernel = True
    environments = [CUDA]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        return block.lanes_unsupported(node, blas_helpers.connector_sdfg(node, state, sdfg))

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        node.validate(parent_sdfg, parent_state)
        ExpandSymvCUDABlock.require_supported(node, parent_state, parent_sdfg)
        sdfg = blas_helpers.connector_sdfg(node, parent_state, parent_sdfg)
        i, j = free_parameters(["__i", "__j"], [*sdfg.arrays.values(), node])
        dtype = sdfg.arrays["_yout"].dtype
        n = sdfg.arrays["_x"].shape[0]
        a = block.symmetric_at(sdfg, "_A", node.uplo, i, j)
        result, values = block.scaled_sum(sdfg, "_yin", node.alpha, node.beta, i)
        code = block.coefficients(dtype, **values) + block.block_contraction_code(
            [(i, n)],
            [(j, n)],
            f"{a} * {block.at(sdfg, '_x', j)}",
            f"{block.at(sdfg, '_yout', i)} = {result};",
            dtype.ctype,
        )
        return block.block_sdfg(node, parent_state, sdfg, code, tuple(values.values()))


@library.node
class Symv(nodes.LibraryNode):
    """BLAS ``?symv``: ``_yout = alpha * _A @ _x + beta * _yin`` for a symmetric ``_A`` of which only the upper
    (``uplo``) or the lower triangle is read."""

    #: Its expansions read the operands from the memlet subsets (``blas_helpers.operand``)
    operand_subsets = "squeeze"
    promoted_operands = ("_A", "_x", "_yin")

    implementations = {
        "pure": ExpandSymvPure,
        **vendor.vendor_expansions("Symv", symv_call, symv_unsupported),
        "CUDA (block strided)": ExpandSymvCUDABlock,
    }
    default_implementation = None
    coefficient_properties = {"_alpha": "alpha", "_beta": "beta"}
    matrix_connectors = ("_A",)

    uplo = properties.Property(dtype=bool, default=False, desc="Read the upper triangle of _A instead of the lower.")
    alpha = properties.SymbolicProperty(allow_none=False, default=1)
    beta = properties.SymbolicProperty(allow_none=False, default=0)

    def __init__(self, name, uplo=False, alpha=1, beta=0, **kwargs):
        super().__init__(name, inputs=["_A", "_x", "_yin"], outputs=["_yout"], **kwargs)
        self.uplo, self.alpha, self.beta = uplo, blas_helpers.real_scale(alpha), blas_helpers.real_scale(beta)

    def validate(self, sdfg, state):
        blas_helpers.require_complex_output(self, state, sdfg, "_yout")
        blas_helpers.reject_overlapping_output(self, state, "_yout", "_yin")
        a, x, yin, yout = (operand(self, state, sdfg, c).shape for c in ("_A", "_x", "_yin", "_yout"))
        if len(a) != 2 or not blas_helpers.extents_agree(a[:1], a[1:]):
            raise ValueError(f"{self.label}: _A must be a square matrix")
        if not blas_helpers.extents_agree(x, yin, yout, a[:1]):
            raise ValueError(f"{self.label}: _x, _yin and _yout must be vectors of {a[0]} elements")


@oprepo.replaces("dace.libraries.blas.symv")
@oprepo.replaces("dace.libraries.blas.Symv")
def symv_libnode(pv, sdfg: SDFG, state: SDFGState, A, x, y, result=None, alpha=1, beta=0, uplo=False):
    """Adds a :class:`Symv` writing ``alpha * A @ x + beta * y`` to ``result``, by default ``y``."""
    result = result if result is not None else y
    node = Symv("symv", uplo=uplo)
    node.alpha = blas_helpers.connect_scale(sdfg, state, node, "alpha", alpha)
    node.beta = blas_helpers.connect_scale(sdfg, state, node, "beta", beta)
    for name, connector in ((A, "_A"), (x, "_x"), (y, "_yin")):
        state.add_edge(state.add_read(name), None, node, connector, mm.Memlet(name))
    state.add_edge(node, "_yout", state.add_write(result), None, mm.Memlet(result))
    return []
