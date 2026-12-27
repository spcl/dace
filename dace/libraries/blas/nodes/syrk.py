# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import dace
from dace import SDFG, SDFGState, library, properties, subsets
from dace import memlet as mm
from dace.codegen.common import sym2cpp
from dace.frontend.common import op_repository as oprepo
from dace.libraries.blas import blas_helpers, block, vendor
from dace.libraries.blas.blas_helpers import operand
from dace.libraries.blas.nodes.symv import stored_and_mirrored, symmetric_element
from dace.libraries.standard.environments.cuda import CUDA
from dace.libraries.standard.helper import free_parameters
from dace.sdfg import nodes
from dace.transformation.transformation import ExpandTransformation


@library.expansion
class ExpandSyrkPure(ExpandTransformation):
    environments: list[type] = []

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        node.validate(parent_sdfg, parent_state)
        sdfg = blas_helpers.connector_sdfg(node, parent_state, parent_sdfg)
        i, j, k = free_parameters(["__i", "__j", "__k"], [*sdfg.arrays.values(), node])
        n = sdfg.arrays["_Cin"].shape[0]
        depth = sdfg.arrays["_A"].shape[0 if node.transA else 1]
        sdfg.add_transient("_product", [n, n], sdfg.arrays["_Cout"].dtype, sdfg.arrays["_Cin"].storage)
        init = sdfg.add_state(f"{node.label}_init")
        blas_helpers.add_fill(init, "_product")
        # A @ A^T multiplies rows i and j of A; A^T @ A its columns
        ai, aj = (f"_A[{k}, {i}]", f"_A[{k}, {j}]") if node.transA else (f"_A[{i}, {k}]", f"_A[{j}, {k}]")
        product = sdfg.add_state_after(init, f"{node.label}_product")
        product.add_mapped_tasklet(
            "syrk",
            {i: f"0:{n}", j: f"0:{n}", k: f"0:{depth}"},
            {"__ai": dace.Memlet(ai), "__aj": dace.Memlet(aj)},
            "__out = __ai * __aj",
            {"__out": dace.Memlet(f"_product[{i}, {j}]", wcr="lambda a, b: a + b")},
            external_edges=True,
        )
        # As in BLAS, only the referenced triangle of C is updated, and beta == 0 does not read it: C is copied, then
        # the triangle overwritten
        alpha, alpha_inputs = blas_helpers.scale_term(node, "alpha", node.alpha)
        beta, beta_inputs = blas_helpers.scale_term(node, "beta", node.beta)
        zero = blas_helpers.is_literal_scale(node, "beta", node.beta, 0)
        keep = sdfg.add_state_after(product, f"{node.label}_keep")
        whole = f"0:{n}, 0:{n}"
        keep.add_nedge(
            keep.add_read("_Cin"), keep.add_write("_Cout"), mm.Memlet(data="_Cin", subset=whole, other_subset=whole)
        )
        update = sdfg.add_state_after(keep, f"{node.label}_update")
        blas_helpers.add_nested_mapped_tasklet(
            update,
            "update",
            {i: subsets.Range([(0, n - 1, 1)])},
            {j: stored_and_mirrored(node.uplo, False, i, n)[0]},
            {"__p": dace.Memlet(f"_product[{i}, {j}]"), **alpha_inputs}
            | ({} if zero else {"__c": dace.Memlet(f"_Cin[{i}, {j}]"), **beta_inputs}),
            f"__out = {alpha} * __p" + ("" if zero else f" + {beta} * __c"),
            {"__out": dace.Memlet(f"_Cout[{i}, {j}]")},
        )
        return sdfg


def syrk_unsupported(node, state, sdfg, gpu_environment) -> str | None:
    return blas_helpers.vendor_unsupported(node, state, sdfg, gpu_environment, "_A", ("_A", "_Cout"))


def syrk_call(node, state, sdfg, environment=None) -> SDFG:
    """``_Cout = _Cin``, then ``?syrk`` updates ``_Cout`` in place, through CBLAS or the GPU library of ``environment``."""
    a, c = operand(node, state, sdfg, "_A"), operand(node, state, sdfg, "_Cout")
    prefix = blas_helpers.blas_prefix(a.desc.dtype)
    layout = blas_helpers.matrix_layout(a, c)
    lda, ldc = layout.leading
    k = a.shape[0 if node.transA else 1]
    if environment is not None:
        # In column-major order a row-major A reads as A^T and C as C^T: the transposition and the triangle flip
        gpu = blas_helpers.cublas_dtype(a.desc.dtype)
        scales = blas_helpers.cublas_scales(node, state, sdfg, gpu, a.desc.dtype, alpha=node.alpha, beta=node.beta)
        arg = scales.args
        upper, trans = node.uplo != layout.row_major, node.transA != layout.row_major
        call = (
            f"{gpu.routine('syrk')}({blas_helpers.CUBLAS_HANDLE}, {blas_helpers.cublas_fill(upper)}, {blas_helpers.cublas_op(trans)}, {sym2cpp(c.shape[0])}, {sym2cpp(k)}, "
            f"{arg['alpha']}, {gpu.pointer('__A')}, {sym2cpp(lda)}, {arg['beta']}, {gpu.pointer('__Cout')}, {sym2cpp(ldc)})"
        )
        code = blas_helpers.cublas_call_code(environment, node, scales, call)
        return blas_helpers.in_place_call(node, state, sdfg, "_Cin", "_Cout", code, device_scales=scales.device)
    values = blas_helpers.scales(node, alpha=node.alpha, beta=node.beta)
    scalars, arg = blas_helpers.scalar_arguments(a.desc.dtype, **values)
    order = "CblasRowMajor" if layout.row_major else "CblasColMajor"
    uplo = "CblasUpper" if node.uplo else "CblasLower"
    trans = "CblasTrans" if node.transA else "CblasNoTrans"
    call = (
        f"cblas_{prefix.lower()}syrk({order}, {uplo}, {trans}, {sym2cpp(c.shape[0])}, {sym2cpp(a.shape[0 if node.transA else 1])}, "
        f"{arg['alpha']}, __A, {sym2cpp(lda)}, {arg['beta']}, __Cout, {sym2cpp(ldc)});"
    )
    return blas_helpers.in_place_call(node, state, sdfg, "_Cin", "_Cout", scalars + call)


@library.expansion
class ExpandSyrkCUDABlock(ExpandTransformation):
    """In-kernel SYRK by ONE thread block: each lane computes elements of ``_Cout``, strided over the block;
    outside the updated triangle it copies ``_Cin``."""

    runs_inside_kernel = True
    environments = [CUDA]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        return block.lanes_unsupported(node, blas_helpers.connector_sdfg(node, state, sdfg))

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        node.validate(parent_sdfg, parent_state)
        ExpandSyrkCUDABlock.require_supported(node, parent_state, parent_sdfg)
        sdfg = blas_helpers.connector_sdfg(node, parent_state, parent_sdfg)
        i, j, k = free_parameters(["__i", "__j", "__k"], [*sdfg.arrays.values(), node])
        dtype = sdfg.arrays["_Cout"].dtype
        n = sdfg.arrays["_Cin"].shape[0]
        depth = sdfg.arrays["_A"].shape[0 if node.transA else 1]
        # A @ A^T multiplies rows i and j of A; A^T @ A its columns
        rows = ((k, i), (k, j)) if node.transA else ((i, k), (j, k))
        ai, aj = (block.at(sdfg, "_A", *r) for r in rows)
        result, values = block.scaled_sum(sdfg, "_Cin", node.alpha, node.beta, i, j)
        cout, cin = block.at(sdfg, "_Cout", i, j), block.at(sdfg, "_Cin", i, j)
        code = block.coefficients(dtype, **values) + block.block_contraction_code(
            [(i, n), (j, n)],
            [(k, depth)],
            f"{ai} * {aj}",
            f"{cout} = ({symmetric_element(node.uplo, i, j)}) ? {result} : {cin};",
            dtype.ctype,
        )
        return block.block_sdfg(node, parent_state, sdfg, code, tuple(values.values()))


@library.node
class Syrk(nodes.LibraryNode):
    """BLAS ``?syrk``: ``_Cout = alpha * _A @ _A^T + beta * _Cin``, or ``alpha * _A^T @ _A + beta * _Cin`` with
    ``transA``, updating only the upper (``uplo``) or the lower triangle; the other one keeps ``_Cin``."""

    #: Its expansions read the operands from the memlet subsets (``blas_helpers.operand``)
    operand_subsets = "squeeze"
    promoted_operands = ("_A", "_Cin")

    implementations = {
        "pure": ExpandSyrkPure,
        **vendor.vendor_expansions("Syrk", syrk_call, syrk_unsupported),
        "CUDA (block strided)": ExpandSyrkCUDABlock,
    }
    default_implementation = None
    coefficient_properties = {"_alpha": "alpha", "_beta": "beta"}
    matrix_connectors = ("_A", "_Cin", "_Cout")

    uplo = properties.Property(dtype=bool, default=False, desc="Update the upper triangle of C instead of the lower.")
    transA = properties.Property(dtype=bool, default=False, desc="Compute _A^T @ _A instead of _A @ _A^T.")
    alpha = properties.SymbolicProperty(allow_none=False, default=1)
    beta = properties.SymbolicProperty(allow_none=False, default=0)

    def __init__(self, name, uplo=False, transA=False, alpha=1, beta=0, **kwargs):
        super().__init__(name, inputs=["_A", "_Cin"], outputs=["_Cout"], **kwargs)
        self.uplo, self.transA = uplo, transA
        self.alpha, self.beta = blas_helpers.real_scale(alpha), blas_helpers.real_scale(beta)

    def validate(self, sdfg, state):
        blas_helpers.require_complex_output(self, state, sdfg, "_Cout")
        blas_helpers.reject_overlapping_output(self, state, "_Cout", "_Cin")
        a, cin, cout = (operand(self, state, sdfg, c).shape for c in ("_A", "_Cin", "_Cout"))
        if len(a) != 2:
            raise ValueError(f"{self.label}: _A must be a matrix")
        n = a[1] if self.transA else a[0]
        if not blas_helpers.extents_agree(cin, cout, [n, n]):
            raise ValueError(f"{self.label}: _Cin and _Cout must be {n} x {n} matrices")


@oprepo.replaces("dace.libraries.blas.syrk")
@oprepo.replaces("dace.libraries.blas.Syrk")
def syrk_libnode(pv, sdfg: SDFG, state: SDFGState, A, C, result=None, uplo=False, transA=False, alpha=1, beta=0):
    """Adds a :class:`Syrk` writing ``alpha * A @ A^T + beta * C`` to ``result``, by default ``C``."""
    result = result if result is not None else C
    node = Syrk("syrk", uplo=uplo, transA=transA)
    node.alpha = blas_helpers.connect_scale(sdfg, state, node, "alpha", alpha)
    node.beta = blas_helpers.connect_scale(sdfg, state, node, "beta", beta)
    for name, connector in ((A, "_A"), (C, "_Cin")):
        state.add_edge(state.add_read(name), None, node, connector, mm.Memlet(name))
    state.add_edge(node, "_Cout", state.add_write(result), None, mm.Memlet(result))
    return []
