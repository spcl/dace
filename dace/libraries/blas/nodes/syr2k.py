# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""BLAS ``?syr2k``: the symmetric rank-2k update polybench ``syr2k`` writes by hand, which
:class:`~dace.transformation.passes.canonicalize.idiom_recognition.lift_contractions.LiftContractions` lifts to this node."""

import dace
from dace import SDFG, SDFGState, library, properties
from dace import memlet as mm
from dace.frontend.common import op_repository as oprepo
from dace.libraries.blas import blas_helpers, block, vendor
from dace.libraries.blas.blas_helpers import operand
from dace.libraries.blas.nodes.symv import symmetric_element
from dace.libraries.standard.environments.cuda import CUDA
from dace.libraries.standard.helper import free_parameters
from dace.sdfg import nodes
from dace.transformation.transformation import ExpandTransformation


@library.expansion
class ExpandSyr2kPure(ExpandTransformation):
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
        init.add_mapped_tasklet(
            "zero",
            {i: f"0:{n}", j: f"0:{n}"},
            {},
            "__out = 0",
            {"__out": dace.Memlet(f"_product[{i}, {j}]")},
            external_edges=True,
        )
        # A @ B^T + B @ A^T multiplies rows i and j; A^T @ B + B^T @ A columns
        rows = (f"[{k}, {i}]", f"[{k}, {j}]") if node.transA else (f"[{i}, {k}]", f"[{j}, {k}]")
        product = sdfg.add_state_after(init, f"{node.label}_product")
        product.add_mapped_tasklet(
            "syr2k",
            {i: f"0:{n}", j: f"0:{n}", k: f"0:{depth}"},
            {
                "__ai": dace.Memlet("_A" + rows[0]),
                "__aj": dace.Memlet("_A" + rows[1]),
                "__bi": dace.Memlet("_B" + rows[0]),
                "__bj": dace.Memlet("_B" + rows[1]),
            },
            "__out = __ai * __bj + __bi * __aj",
            {"__out": dace.Memlet(f"_product[{i}, {j}]", wcr="lambda a, b: a + b")},
            external_edges=True,
        )
        # As in BLAS, only the referenced triangle of C is updated, and beta == 0 does not read it
        alpha, alpha_inputs = blas_helpers.scale_term(node, "alpha", node.alpha)
        beta, beta_inputs = blas_helpers.scale_term(node, "beta", node.beta)
        zero = blas_helpers.is_literal_scale(node, "beta", node.beta, 0)
        scaled_c = "" if zero else f" + {beta} * __c"
        update = sdfg.add_state_after(product, f"{node.label}_update")
        update.add_mapped_tasklet(
            "update",
            {i: f"0:{n}", j: f"0:{n}"},
            {
                "__c": dace.Memlet(f"_Cin[{i}, {j}]"),
                "__p": dace.Memlet(f"_product[{i}, {j}]"),
                **alpha_inputs,
                **beta_inputs,
            },
            f"__out = {alpha} * __p{scaled_c} if {symmetric_element(node.uplo, i, j)} else __c",
            {"__out": dace.Memlet(f"_Cout[{i}, {j}]")},
            external_edges=True,
        )
        return sdfg


def syr2k_unsupported(node, state, sdfg, gpu_environment) -> str | None:
    return blas_helpers.vendor_unsupported(node, state, sdfg, gpu_environment, "_A", ("_A", "_B", "_Cout"))


def syr2k_call(node, state, sdfg, environment=None) -> SDFG:
    """``_Cout = _Cin``, then ``?syr2k`` updates ``_Cout`` in place, through CBLAS or the GPU library of
    ``environment``."""
    a, b, c = (operand(node, state, sdfg, conn) for conn in ("_A", "_B", "_Cout"))
    prefix = blas_helpers.blas_prefix(a.desc.dtype)
    layout = blas_helpers.matrix_layout(a, b, c)
    lda, ldb, ldc = layout.leading
    k = a.shape[0 if node.transA else 1]
    if environment is not None:
        # In column-major order a row-major A reads as A^T and C as C^T: the transposition and the triangle flip
        gpu = blas_helpers.cublas_dtype(a.desc.dtype)
        scales = blas_helpers.cublas_scales(node, state, sdfg, gpu, a.desc.dtype, alpha=node.alpha, beta=node.beta)
        arg = scales.args
        upper, trans = node.uplo != layout.row_major, node.transA != layout.row_major
        call = (
            f"{gpu.routine('syr2k')}({blas_helpers.CUBLAS_HANDLE}, {blas_helpers.cublas_fill(upper)}, {blas_helpers.cublas_op(trans)}, "
            f"{c.shape[0]}, {k}, {arg['alpha']}, {gpu.pointer('__A')}, {lda}, {gpu.pointer('__B')}, {ldb}, "
            f"{arg['beta']}, {gpu.pointer('__Cout')}, {ldc})"
        )
        code = blas_helpers.cublas_call_code(environment, node, scales, call)
        return blas_helpers.in_place_call(node, state, sdfg, "_Cin", "_Cout", code, device_scales=scales.device)
    values = blas_helpers.scales(node, alpha=node.alpha, beta=node.beta)
    scalars, arg = blas_helpers.scalar_arguments(a.desc.dtype, **values)
    order = "CblasRowMajor" if layout.row_major else "CblasColMajor"
    uplo = "CblasUpper" if node.uplo else "CblasLower"
    trans = "CblasTrans" if node.transA else "CblasNoTrans"
    call = (
        f"cblas_{prefix.lower()}syr2k({order}, {uplo}, {trans}, {c.shape[0]}, {k}, "
        f"{arg['alpha']}, __A, {lda}, __B, {ldb}, {arg['beta']}, __Cout, {ldc});"
    )
    return blas_helpers.in_place_call(node, state, sdfg, "_Cin", "_Cout", scalars + call)


@library.expansion
class ExpandSyr2kCUDABlock(ExpandTransformation):
    """In-kernel SYR2K by ONE thread block: each lane computes elements of ``_Cout``, strided over the block;
    outside the updated triangle it copies ``_Cin``."""

    runs_inside_kernel = True
    environments = [CUDA]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        return block.lanes_unsupported(node, blas_helpers.connector_sdfg(node, state, sdfg))

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        node.validate(parent_sdfg, parent_state)
        ExpandSyr2kCUDABlock.require_supported(node, parent_state, parent_sdfg)
        sdfg = blas_helpers.connector_sdfg(node, parent_state, parent_sdfg)
        i, j, k = free_parameters(["__i", "__j", "__k"], [*sdfg.arrays.values(), node])
        dtype = sdfg.arrays["_Cout"].dtype
        n = sdfg.arrays["_Cin"].shape[0]
        depth = sdfg.arrays["_A"].shape[0 if node.transA else 1]
        # A @ A^T multiplies rows i and j of A; A^T @ A its columns
        rows = ((k, i), (k, j)) if node.transA else ((i, k), (j, k))
        ai, aj = (block.at(sdfg, "_A", *r) for r in rows)
        bi, bj = (block.at(sdfg, "_B", *r) for r in rows)
        result, values = block.scaled_sum(sdfg, "_Cin", node.alpha, node.beta, i, j)
        cout, cin = block.at(sdfg, "_Cout", i, j), block.at(sdfg, "_Cin", i, j)
        code = block.coefficients(dtype, **values) + block.block_contraction_code(
            [(i, n), (j, n)],
            [(k, depth)],
            f"{ai} * {bj} + {bi} * {aj}",
            f"{cout} = ({symmetric_element(node.uplo, i, j)}) ? {result} : {cin};",
            dtype.ctype,
        )
        return block.block_sdfg(node, parent_state, sdfg, code, tuple(values.values()))


@library.node
class Syr2k(nodes.LibraryNode):
    """BLAS ``?syr2k``: ``_Cout = alpha * (_A @ _B^T + _B @ _A^T) + beta * _Cin``, or the ``_A^T @ _B + _B^T @ _A``
    form with ``transA``, updating only the upper (``uplo``) or the lower triangle; the other one keeps ``_Cin``."""

    #: Its expansions read the operands from the memlet subsets (``blas_helpers.operand``)
    operand_subsets = "squeeze"
    promoted_operands = ("_A", "_B", "_Cin")

    implementations = {
        "pure": ExpandSyr2kPure,
        **vendor.vendor_expansions("Syr2k", syr2k_call, syr2k_unsupported),
        "CUDA (block strided)": ExpandSyr2kCUDABlock,
    }
    default_implementation = None
    coefficient_properties = {"_alpha": "alpha", "_beta": "beta"}
    matrix_connectors = ("_A", "_B", "_Cin", "_Cout")

    uplo = properties.Property(dtype=bool, default=False, desc="Update the upper triangle of C instead of the lower.")
    transA = properties.Property(dtype=bool, default=False, desc="Contract the rows of _A and _B instead of columns.")
    alpha = properties.SymbolicProperty(allow_none=False, default=1)
    beta = properties.SymbolicProperty(allow_none=False, default=0)

    def __init__(self, name, uplo=False, transA=False, alpha=1, beta=0, **kwargs):
        super().__init__(name, inputs=["_A", "_B", "_Cin"], outputs=["_Cout"], **kwargs)
        self.uplo, self.transA = uplo, transA
        self.alpha, self.beta = blas_helpers.real_scale(alpha), blas_helpers.real_scale(beta)

    def validate(self, sdfg, state):
        blas_helpers.require_complex_output(self, state, sdfg, "_Cout")
        a, b, cin, cout = (operand(self, state, sdfg, c).shape for c in ("_A", "_B", "_Cin", "_Cout"))
        if len(a) != 2 or a != b:
            raise ValueError(f"{self.label}: _A and _B must be matrices of one shape")
        n = a[1] if self.transA else a[0]
        if not cin == cout == [n, n]:
            raise ValueError(f"{self.label}: _Cin and _Cout must be {n} x {n} matrices")


@oprepo.replaces("dace.libraries.blas.syr2k")
@oprepo.replaces("dace.libraries.blas.Syr2k")
def syr2k_libnode(pv, sdfg: SDFG, state: SDFGState, A, B, C, result=None, uplo=False, transA=False, alpha=1, beta=0):
    result = result if result is not None else C
    node = Syr2k("syr2k", uplo=uplo, transA=transA)
    node.alpha = blas_helpers.connect_scale(sdfg, state, node, "alpha", alpha)
    node.beta = blas_helpers.connect_scale(sdfg, state, node, "beta", beta)
    for name, connector in ((A, "_A"), (B, "_B"), (C, "_Cin")):
        state.add_edge(state.add_read(name), None, node, connector, mm.Memlet(name))
    state.add_edge(node, "_Cout", state.add_write(result), None, mm.Memlet(result))
    return []
