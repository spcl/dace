# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import dace
from dace import SDFG, SDFGState, library, properties, subsets
from dace import memlet as mm
from dace.codegen.common import sym2cpp
from dace.frontend.common import op_repository as oprepo
from dace.libraries.blas import blas_helpers, block, vendor
from dace.libraries.blas.blas_helpers import operand
from dace.libraries.blas.nodes.symv import stored_and_mirrored
from dace.libraries.standard.environments.cuda import CUDA
from dace.libraries.standard.helper import free_parameters
from dace.sdfg import nodes
from dace.transformation.transformation import ExpandTransformation


@library.expansion
class ExpandSymmPure(ExpandTransformation):
    environments: list[type] = []

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        node.validate(parent_sdfg, parent_state)
        sdfg = blas_helpers.connector_sdfg(node, parent_state, parent_sdfg)
        i, j, k = free_parameters(["__i", "__j", "__k"], [*sdfg.arrays.values(), node])
        m, n = sdfg.arrays["_Cin"].shape
        init = sdfg.add_state(f"{node.label}_init")
        # As in BLAS, beta == 0 does not read C, so NaN there does not reach the result
        alpha, alpha_inputs = blas_helpers.scale_term(node, "alpha", node.alpha)
        beta, beta_inputs = blas_helpers.scale_term(node, "beta", node.beta)
        if blas_helpers.is_literal_scale(node, "beta", node.beta, 0):
            blas_helpers.add_fill(init, "_Cout")
        else:
            init.add_mapped_tasklet(
                "scale_c",
                {i: f"0:{m}", j: f"0:{n}"},
                {"__c": dace.Memlet(f"_Cin[{i}, {j}]"), **beta_inputs},
                f"__out = {beta} * __c",
                {"__out": dace.Memlet(f"_Cout[{i}, {j}]")},
                external_edges=True,
            )
        # Left: C += alpha * A[i, k] * B[k, j], k a column of A; right: C += alpha * B[i, k] * A[k, j], k a row of A.
        # The stored triangle's elements are read in place, the others at their mirror.
        row, col = (k, j) if node.side else (i, k)
        b = f"_B[{i}, {k}]" if node.side else f"_B[{k}, {j}]"
        ranges = stored_and_mirrored(node.uplo, node.side, j if node.side else i, n if node.side else m)
        after = init
        for ranged, a in zip(ranges, (f"_A[{row}, {col}]", f"_A[{col}, {row}]")):
            after = sdfg.add_state_after(after, f"{node.label}_product")
            blas_helpers.add_nested_mapped_tasklet(
                after,
                "symm",
                {i: subsets.Range([(0, m - 1, 1)]), j: subsets.Range([(0, n - 1, 1)])},
                {k: ranged},
                {"__a": dace.Memlet(a), "__b": dace.Memlet(b), **alpha_inputs},
                f"__out = {alpha} * __a * __b",
                {"__out": dace.Memlet(f"_Cout[{i}, {j}]", wcr="lambda a, b: a + b")},
            )
        return sdfg


def symm_unsupported(node, state, sdfg, gpu_environment) -> str | None:
    return blas_helpers.vendor_unsupported(node, state, sdfg, gpu_environment, "_A", ("_A", "_B", "_Cout"))


def symm_call(node, state, sdfg, environment=None) -> SDFG:
    """``_Cout = _Cin``, then ``?symm`` updates ``_Cout`` in place, through CBLAS or the GPU library of ``environment``."""
    a, b, c = (operand(node, state, sdfg, conn) for conn in ("_A", "_B", "_Cout"))
    prefix = blas_helpers.blas_prefix(a.desc.dtype)
    layout = blas_helpers.matrix_layout(a, b, c)
    (m, n), (lda, ldb, ldc) = c.shape, layout.leading
    if environment is not None:
        # Row-major C = A B is column-major C^T = B^T A^T = B^T A: the side and the stored triangle flip, the
        # dimensions swap
        gpu = blas_helpers.cublas_dtype(a.desc.dtype)
        scales = blas_helpers.cublas_scales(node, state, sdfg, gpu, a.desc.dtype, alpha=node.alpha, beta=node.beta)
        arg = scales.args
        right, upper = node.side != layout.row_major, node.uplo != layout.row_major
        rows, cols = (n, m) if layout.row_major else (m, n)
        call = (
            f"{gpu.routine('symm')}({blas_helpers.CUBLAS_HANDLE}, {blas_helpers.cublas_side(right)}, {blas_helpers.cublas_fill(upper)}, {sym2cpp(rows)}, {sym2cpp(cols)}, "
            f"{arg['alpha']}, {gpu.pointer('__A')}, {sym2cpp(lda)}, {gpu.pointer('__B')}, {sym2cpp(ldb)}, {arg['beta']}, "
            f"{gpu.pointer('__Cout')}, {sym2cpp(ldc)})"
        )
        code = blas_helpers.cublas_call_code(environment, node, scales, call)
        overwrites = blas_helpers.is_literal_scale(node, "beta", node.beta, 0)
        return blas_helpers.in_place_call(
            node, state, sdfg, "_Cin", "_Cout", code, overwrites=overwrites, device_scales=scales.device
        )
    values = blas_helpers.scales(node, alpha=node.alpha, beta=node.beta)
    scalars, arg = blas_helpers.scalar_arguments(a.desc.dtype, **values)
    order = "CblasRowMajor" if layout.row_major else "CblasColMajor"
    side = "CblasRight" if node.side else "CblasLeft"
    uplo = "CblasUpper" if node.uplo else "CblasLower"
    call = (
        f"cblas_{prefix.lower()}symm({order}, {side}, {uplo}, {sym2cpp(m)}, {sym2cpp(n)}, {arg['alpha']}, __A, {sym2cpp(lda)}, __B, {sym2cpp(ldb)}, "
        f"{arg['beta']}, __Cout, {sym2cpp(ldc)});"
    )
    overwrites = blas_helpers.is_literal_scale(node, "beta", node.beta, 0)
    return blas_helpers.in_place_call(node, state, sdfg, "_Cin", "_Cout", scalars + call, overwrites=overwrites)


@library.expansion
class ExpandSymmCUDABlock(ExpandTransformation):
    """In-kernel SYMM by ONE thread block: each lane computes elements of ``_Cout``, strided over the block."""

    runs_inside_kernel = True
    environments = [CUDA]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        return block.lanes_unsupported(node, blas_helpers.connector_sdfg(node, state, sdfg))

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        node.validate(parent_sdfg, parent_state)
        ExpandSymmCUDABlock.require_supported(node, parent_state, parent_sdfg)
        sdfg = blas_helpers.connector_sdfg(node, parent_state, parent_sdfg)
        i, j, k = free_parameters(["__i", "__j", "__k"], [*sdfg.arrays.values(), node])
        dtype = sdfg.arrays["_Cout"].dtype
        m, n = sdfg.arrays["_Cout"].shape
        # Left: C += A[i, k] * B[k, j]; right: C += B[i, k] * A[k, j]
        if node.side:
            term = f"{block.at(sdfg, '_B', i, k)} * {block.symmetric_at(sdfg, '_A', node.uplo, k, j)}"
        else:
            term = f"{block.symmetric_at(sdfg, '_A', node.uplo, i, k)} * {block.at(sdfg, '_B', k, j)}"
        result, values = block.scaled_sum(sdfg, "_Cin", node.alpha, node.beta, i, j)
        code = block.coefficients(dtype, **values) + block.block_contraction_code(
            [(i, m), (j, n)],
            [(k, n if node.side else m)],
            term,
            f"{block.at(sdfg, '_Cout', i, j)} = {result};",
            dtype.ctype,
        )
        return block.block_sdfg(node, parent_state, sdfg, code, tuple(values.values()))


@library.node
class Symm(nodes.LibraryNode):
    """BLAS ``?symm``: ``_Cout = alpha * _A @ _B + beta * _Cin``, or ``alpha * _B @ _A + beta * _Cin`` with ``side``,
    for a symmetric ``_A`` of which only the upper (``uplo``) or the lower triangle is read."""

    #: Its expansions read the operands from the memlet subsets (``blas_helpers.operand``)
    operand_subsets = "squeeze"
    promoted_operands = ("_A", "_B", "_Cin")

    implementations = {
        "pure": ExpandSymmPure,
        **vendor.vendor_expansions("Symm", symm_call, symm_unsupported),
        "CUDA (block strided)": ExpandSymmCUDABlock,
    }
    default_implementation = None
    coefficient_properties = {"_alpha": "alpha", "_beta": "beta"}
    matrix_connectors = ("_A", "_B", "_Cin", "_Cout")

    side = properties.Property(dtype=bool, default=False, desc="Multiply _A from the right instead of the left.")
    uplo = properties.Property(dtype=bool, default=False, desc="Read the upper triangle of _A instead of the lower.")
    alpha = properties.SymbolicProperty(allow_none=False, default=1)
    beta = properties.SymbolicProperty(allow_none=False, default=0)

    def __init__(self, name, side=False, uplo=False, alpha=1, beta=0, **kwargs):
        super().__init__(name, inputs=["_A", "_B", "_Cin"], outputs=["_Cout"], **kwargs)
        self.side, self.uplo = side, uplo
        self.alpha, self.beta = blas_helpers.real_scale(alpha), blas_helpers.real_scale(beta)

    def validate(self, sdfg, state):
        blas_helpers.require_complex_output(self, state, sdfg, "_Cout")
        blas_helpers.reject_overlapping_output(self, state, "_Cout", "_Cin")
        a, b, cin, cout = (operand(self, state, sdfg, c).shape for c in ("_A", "_B", "_Cin", "_Cout"))
        if len(cin) != 2 or not blas_helpers.extents_agree(b, cin, cout):
            raise ValueError(f"{self.label}: _B, _Cin and _Cout must be matrices of one shape")
        k = cin[1] if self.side else cin[0]
        if not blas_helpers.extents_agree(a, [k, k]):
            raise ValueError(f"{self.label}: _A must be a {k} x {k} matrix")


@oprepo.replaces("dace.libraries.blas.symm")
@oprepo.replaces("dace.libraries.blas.Symm")
def symm_libnode(pv, sdfg: SDFG, state: SDFGState, A, B, C, result=None, side=False, uplo=False, alpha=1, beta=0):
    """Adds a :class:`Symm` writing ``alpha * A @ B + beta * C`` to ``result``, by default ``C``."""
    result = result if result is not None else C
    node = Symm("symm", side=side, uplo=uplo)
    node.alpha = blas_helpers.connect_scale(sdfg, state, node, "alpha", alpha)
    node.beta = blas_helpers.connect_scale(sdfg, state, node, "beta", beta)
    for name, connector in ((A, "_A"), (B, "_B"), (C, "_Cin")):
        state.add_edge(state.add_read(name), None, node, connector, mm.Memlet(name))
    state.add_edge(node, "_Cout", state.add_write(result), None, mm.Memlet(result))
    return []
