# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import dace
from dace import SDFG, SDFGState, library, properties
from dace import memlet as mm
from dace.codegen.common import sym2cpp
from dace.frontend.common import op_repository as oprepo
from dace.libraries.blas import blas_helpers, block, vendor
from dace.libraries.blas.blas_helpers import operand
from dace.libraries.standard.environments.cuda import CUDA
from dace.libraries.standard.helper import free_parameters
from dace.sdfg import nodes
from dace.transformation.transformation import ExpandTransformation


@library.expansion
class ExpandScalPure(ExpandTransformation):
    environments: list[type] = []

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        node.validate(parent_sdfg, parent_state)
        sdfg = blas_helpers.connector_sdfg(node, parent_state, parent_sdfg)
        alpha, scale_inputs = blas_helpers.scale_term(node, "alpha", node.a)
        (i,) = free_parameters(["__i"], [*sdfg.arrays.values(), node])
        sdfg.add_state().add_mapped_tasklet(
            "scal",
            {i: f"0:{sdfg.arrays['_x'].shape[0]}"},
            {"__x": dace.Memlet(f"_x[{i}]"), **scale_inputs},
            f"__res = {alpha} * __x",
            {"__res": dace.Memlet(f"_res[{i}]")},
            external_edges=True,
        )
        return sdfg


def scal_unsupported(node, state, sdfg, gpu_environment) -> str | None:
    return blas_helpers.vendor_unsupported(node, state, sdfg, gpu_environment, "_x", ())


def scal_call(node, state, sdfg, environment=None) -> SDFG:
    """``_res = _x``, then ``?scal`` scales ``_res`` in place, through CBLAS or the GPU library of ``environment``."""
    x, res = operand(node, state, sdfg, "_x"), operand(node, state, sdfg, "_res")
    dtype = x.desc.dtype
    if environment is not None:
        gpu = blas_helpers.cublas_dtype(dtype)
        scales = blas_helpers.cublas_scales(node, state, sdfg, gpu, dtype, alpha=node.a)
        call = f"{gpu.routine('scal')}({blas_helpers.CUBLAS_HANDLE}, {sym2cpp(x.shape[0])}, {scales.args['alpha']}, {gpu.pointer('__res')}, {sym2cpp(res.strides[0])})"
        code = blas_helpers.cublas_call_code(environment, node, scales, call)
        return blas_helpers.in_place_call(node, state, sdfg, "_x", "_res", code, device_scales=scales.device)
    prefix = blas_helpers.blas_prefix(dtype)
    scalars, arg = blas_helpers.scalar_arguments(dtype, **blas_helpers.scales(node, alpha=node.a))
    call = f"cblas_{prefix.lower()}scal({sym2cpp(x.shape[0])}, {arg['alpha']}, __res, {sym2cpp(res.strides[0])});"
    return blas_helpers.in_place_call(node, state, sdfg, "_x", "_res", scalars + call)


@library.expansion
class ExpandScalCUDABlock(ExpandTransformation):
    """In-kernel SCAL by ONE thread block: each lane scales elements, strided over the block."""

    runs_inside_kernel = True
    environments = [CUDA]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        return block.lanes_unsupported(node, blas_helpers.connector_sdfg(node, state, sdfg))

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        node.validate(parent_sdfg, parent_state)
        ExpandScalCUDABlock.require_supported(node, parent_state, parent_sdfg)
        sdfg = blas_helpers.connector_sdfg(node, parent_state, parent_sdfg)
        (i,) = free_parameters(["__i"], [*sdfg.arrays.values(), node])
        dtype = sdfg.arrays["_res"].dtype
        store = f"{block.at(sdfg, '_res', i)} = __a * {block.at(sdfg, '_x', i)};"
        code = block.coefficients(dtype, a=node.a) + block.block_contraction_code(
            [(i, sdfg.arrays["_res"].shape[0])], [], "", store, dtype.ctype
        )
        return block.block_sdfg(node, parent_state, sdfg, code, (node.a,))


@library.node
class Scal(nodes.LibraryNode):
    """BLAS ``?scal``: ``_res = a * _x`` for vectors."""

    #: Its expansions read the operands from the memlet subsets (``blas_helpers.operand``)
    operand_subsets = "squeeze"
    promoted_operands = ("_x",)

    implementations = {
        "pure": ExpandScalPure,
        **vendor.vendor_expansions("Scal", scal_call, scal_unsupported),
        "CUDA (block strided)": ExpandScalCUDABlock,
    }
    default_implementation = None
    coefficient_properties = {"_alpha": "a"}
    matrix_connectors = ()

    a = properties.SymbolicProperty(allow_none=False, default=1, desc="The scaling factor.")

    def __init__(self, name, a=1, **kwargs):
        super().__init__(name, inputs=["_x"], outputs=["_res"], **kwargs)
        self.a = blas_helpers.real_scale(a)

    def validate(self, sdfg, state):
        blas_helpers.require_complex_output(self, state, sdfg, "_res")
        blas_helpers.reject_overlapping_output(self, state, "_res", "_x")
        x, res = operand(self, state, sdfg, "_x").shape, operand(self, state, sdfg, "_res").shape
        if len(x) != 1 or not blas_helpers.extents_agree(x, res):
            raise ValueError(f"{self.label}: _x and _res must be vectors of one length")


@oprepo.replaces("dace.libraries.blas.scal")
@oprepo.replaces("dace.libraries.blas.Scal")
def scal_libnode(pv, sdfg: SDFG, state: SDFGState, a, x, result=None):
    """Adds a :class:`Scal` writing ``a * x`` to ``result``, by default ``x``."""
    result = result if result is not None else x
    node = Scal("scal")
    node.a = blas_helpers.connect_scale(sdfg, state, node, "alpha", a)
    state.add_edge(state.add_read(x), None, node, "_x", mm.Memlet(x))
    state.add_edge(node, "_res", state.add_write(result), None, mm.Memlet(result))
    return []
