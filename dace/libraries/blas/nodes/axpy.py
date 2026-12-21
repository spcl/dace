# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy

import dace.library
import dace.properties
import dace.sdfg.nodes
from dace import SDFG, SDFGState, symbolic
from dace import memlet as mm
from dace.codegen.common import sym2cpp
from dace.frontend.common import op_repository as oprepo
from dace.libraries import hip_dialect
from dace.libraries.blas import blas_helpers, block, environments
from dace.libraries.standard.environments.cuda import CUDA
from dace.transformation.transformation import ExpandTransformation


@dace.library.expansion
class ExpandAxpyVectorized(ExpandTransformation):
    """
    Generic expansion of AXPY with support for vectorized data types.
    """

    environments = []

    @staticmethod
    def expansion(node, parent_state: SDFGState, parent_sdfg, schedule=dace.ScheduleType.Default):
        """
        :param node: Node to expand.
        :param parent_state: State that the node is in.
        :param parent_sdfg: SDFG that the node is in.
        :param schedule: The schedule to set on maps in the expansion.
        """
        node.validate(parent_sdfg, parent_state)

        a, scale_inputs = blas_helpers.scale_term(node, "alpha", node.a)

        axpy_sdfg = blas_helpers.connector_sdfg(node, parent_state, parent_sdfg)
        n = node.n / axpy_sdfg.arrays["_x"].dtype.veclen
        axpy_state = axpy_sdfg.add_state("axpy")

        x_in = axpy_state.add_read("_x")
        y_in = axpy_state.add_read("_y")
        z_out = axpy_state.add_write("_res")

        vec_map_entry, vec_map_exit = axpy_state.add_map("axpy", {"i": f"0:{n}"}, schedule=schedule)

        axpy_tasklet = axpy_state.add_tasklet(
            "axpy", ["x_conn", "y_conn", *scale_inputs], ["z_conn"], f"z_conn = {a} * x_conn + y_conn"
        )

        axpy_state.add_memlet_path(x_in, vec_map_entry, axpy_tasklet, dst_conn="x_conn", memlet=dace.Memlet("_x[i]"))
        axpy_state.add_memlet_path(y_in, vec_map_entry, axpy_tasklet, dst_conn="y_conn", memlet=dace.Memlet("_y[i]"))

        for connector, memlet in scale_inputs.items():
            axpy_state.add_memlet_path(
                axpy_state.add_read(memlet.data), vec_map_entry, axpy_tasklet, dst_conn=connector, memlet=memlet
            )

        axpy_state.add_memlet_path(axpy_tasklet, vec_map_exit, z_out, src_conn="z_conn", memlet=dace.Memlet("_res[i]"))

        return axpy_sdfg


def is_single_element(node, parent_sdfg, parent_state) -> bool:
    """Whether the vectors provably hold one element: the codegen types a one-element subset as a SCALAR, which a
    ``cblas_?axpy`` / ``cublas?axpy`` call expecting a buffer cannot take."""
    shape = blas_helpers.operand(node, parent_state, parent_sdfg, "_x").shape
    return symbolic.equal(shape[0], 1) is True


def axpy_unsupported(node, state, sdfg, library: str) -> str | None:
    """Why ``library``'s ``?axpy`` cannot compute ``node``, or None."""
    if is_single_element(node, sdfg, state):
        return f"{library} ?axpy takes a buffer, and a one-element operand is a scalar"
    if library == "cuBLAS" and "_alpha" in node.in_connectors:
        desc = sdfg.arrays[next(state.in_edges_by_connector(node, "_alpha")).data.data]
        if desc.storage == dace.StorageType.GPU_Global:
            return "cuBLAS ?axpy reads its wired scale on the host"
    x_outer = sdfg.arrays[next(state.in_edges_by_connector(node, "_x")).data.data]
    dtype = x_outer.dtype.base_type
    if not blas_helpers.blas_supports_type(dtype):
        return f"{library} has no ?axpy for {dtype}"
    return None


def _axpy_strides(node, parent_sdfg, parent_state):
    """Extract the leading-dim strides from the ``_x`` and ``_y`` memlets."""
    sx = sy = None
    for e in blas_helpers.data_in_edges(node, parent_state):
        sq = copy.deepcopy(e.data.subset)
        dims = sq.squeeze()
        desc = parent_sdfg.arrays[e.data.data]
        if e.dst_conn == "_x":
            sx = desc.strides[dims[0]]
        elif e.dst_conn == "_y":
            sy = desc.strides[dims[0]]
    return sx, sy


@dace.library.expansion
class ExpandAxpyOpenBLAS(ExpandTransformation):
    """``cblas_?axpy(N, alpha, X, incX, Y, incY)`` -- writes the result back into ``_res``.

    Because cBLAS ``?axpy`` updates ``Y`` in-place but the DaCe node has a
    separate ``_res`` output, the expansion emits a ``cblas_?copy`` from
    ``_y`` into ``_res`` first, then calls ``?axpy`` with ``_res`` in the
    ``Y`` position. This preserves the node's three-buffer convention.
    """

    environments = [environments.openblas.OpenBLAS]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        return axpy_unsupported(node, state, sdfg, "OpenBLAS")

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        node.validate(parent_sdfg, parent_state)
        ExpandAxpyOpenBLAS.require_supported(node, parent_state, parent_sdfg)
        x_outer = parent_sdfg.arrays[next(parent_state.in_edges_by_connector(node, "_x")).data.data]
        dtype = x_outer.dtype.base_type
        func = blas_helpers.cublas_type_metadata(dtype)[0]
        sx, sy = _axpy_strides(node, parent_sdfg, parent_state)
        prefix = func.lower()
        n = node.n
        a = blas_helpers.scale_text(node, "alpha", node.a)
        if dtype in (dace.complex64, dace.complex128):
            code = f"""
            {dtype.ctype} __alpha = {dtype.ctype}({a});
            cblas_{prefix}copy({sym2cpp(n)}, _y, {sym2cpp(sy)}, _res, {sym2cpp(sy)});
            cblas_{prefix}axpy({sym2cpp(n)}, &__alpha, _x, {sym2cpp(sx)}, _res, {sym2cpp(sy)});
            """
        else:
            code = f"""
            cblas_{prefix}copy({sym2cpp(n)}, _y, {sym2cpp(sy)}, _res, {sym2cpp(sy)});
            cblas_{prefix}axpy({sym2cpp(n)}, ({dtype.ctype})({a}), _x, {sym2cpp(sx)}, _res, {sym2cpp(sy)});
            """
        return dace.sdfg.nodes.Tasklet(
            node.name, node.in_connectors, node.out_connectors, code, language=dace.dtypes.Language.CPP
        )


@dace.library.expansion
class ExpandAxpyMKL(ExpandTransformation):
    environments = [environments.intel_mkl.IntelMKL]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        return ExpandAxpyOpenBLAS.unsupported(node, state, sdfg)

    @staticmethod
    def expansion(*args, **kwargs):
        return ExpandAxpyOpenBLAS.expansion(*args, **kwargs)


@dace.library.expansion
class ExpandAxpyCuBLAS(ExpandTransformation):
    """cuBLAS ``cublas?axpy(handle, n, &alpha, X, incX, Y, incY)`` with a prior ``copy`` into ``_res``."""

    environments = [environments.cublas.cuBLAS]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        return axpy_unsupported(node, state, sdfg, "cuBLAS")

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        node.validate(parent_sdfg, parent_state)
        ExpandAxpyCuBLAS.require_supported(node, parent_state, parent_sdfg)
        x_outer = parent_sdfg.arrays[next(parent_state.in_edges_by_connector(node, "_x")).data.data]
        dtype = x_outer.dtype.base_type
        func = blas_helpers.cublas_type_metadata(dtype)[0]
        sx, sy = _axpy_strides(node, parent_sdfg, parent_state)
        n, a = node.n, blas_helpers.scale_text(node, "alpha", node.a)
        code = environments.cublas.cuBLAS.handle_setup_code(node)
        code += blas_helpers.cublas_host_scalar_mode(
            f"""
        {dtype.ctype} __alpha = {dtype.ctype}({a});
        cublas{func}copy(__dace_cublas_handle, {n}, _y, {sy}, _res, {sy});
        cublas{func}axpy(__dace_cublas_handle, {n}, &__alpha, _x, {sx}, _res, {sy});
        """,
        )
        return dace.sdfg.nodes.Tasklet(
            node.name, node.in_connectors, node.out_connectors, code, language=dace.dtypes.Language.CPP
        )


ExpandAxpyHipBLAS = hip_dialect.hip_expansion(
    "ExpandAxpyHipBLAS", ExpandAxpyCuBLAS, environments.hipblas.hipBLAS, hip_dialect.BLAS
)


@dace.library.expansion
class ExpandAxpyCUDABlock(ExpandTransformation):
    """In-kernel AXPY by ONE thread block: each lane computes elements of ``_res``, strided over the block."""

    runs_inside_kernel = True
    environments = [CUDA]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        return block.lanes_unsupported(node, blas_helpers.connector_sdfg(node, state, sdfg))

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        node.validate(parent_sdfg, parent_state)
        ExpandAxpyCUDABlock.require_supported(node, parent_state, parent_sdfg)
        sdfg = blas_helpers.connector_sdfg(node, parent_state, parent_sdfg)
        dtype = sdfg.arrays["_res"].dtype
        store = (
            f"{block.at(sdfg, '_res', '__i')} = __a * {block.at(sdfg, '_x', '__i')} + {block.at(sdfg, '_y', '__i')};"
        )
        code = block.coefficients(dtype, a=node.a) + block.block_contraction_code(
            [("__i", sdfg.arrays["_res"].shape[0])], [], "", store, dtype.ctype
        )
        return block.block_sdfg(node, parent_state, sdfg, code, (node.a,))


@dace.library.node
class Axpy(dace.sdfg.nodes.LibraryNode):
    """
    Implements the BLAS AXPY operation, which computes a*x + y, where the
    vectors x and y are of size n. Expects input connectrs "_x" and "_y", and
    output connector "_res".
    """

    # Global properties
    #: Its expansions read the operands from the memlet subsets (``blas_helpers.operand``)
    operand_subsets = "squeeze"

    implementations = {
        "pure": ExpandAxpyVectorized,
        "OpenBLAS": ExpandAxpyOpenBLAS,
        "MKL": ExpandAxpyMKL,
        "cuBLAS": ExpandAxpyCuBLAS,
        "hipBLAS": ExpandAxpyHipBLAS,
        "CUDA (block strided)": ExpandAxpyCUDABlock,
    }
    default_implementation = None
    coefficient_properties = {"_alpha": "a"}

    # Object fields
    a = dace.properties.SymbolicProperty(allow_none=False, default=dace.symbolic.symbol("a"), category="Semantics")
    n = dace.properties.SymbolicProperty(allow_none=False, default=dace.symbolic.symbol("n"), category="Semantics")

    def __init__(self, name, a=None, n=None, *args, **kwargs):
        super().__init__(name, *args, inputs={"_x", "_y"}, outputs={"_res"}, **kwargs)
        self.a = dace.symbolic.symbol("a") if a is None else blas_helpers.real_scale(a)
        self.n = n or dace.symbolic.symbol("n")

    def compare(self, other):

        if self.veclen == other.veclen and self.implementation == other.implementation:
            return True
        else:
            return False

    def validate(self, sdfg, state):

        in_edges = blas_helpers.data_in_edges(self, state)
        if len(in_edges) != 2:
            raise ValueError("Expected exactly two inputs to axpy")

        in_memlets = [in_edges[0].data, in_edges[1].data]
        out_edges = blas_helpers.data_out_edges(self, state)
        if len(out_edges) != 1:
            raise ValueError("Expected exactly one output from axpy")

        out_memlet = out_edges[0].data
        # A vector a kernel slices out of a batch keeps its unit batch dimension
        size, size_y, size_res = (blas_helpers.operand(self, state, sdfg, c).shape for c in ("_x", "_y", "_res"))

        if len(size) != 1:
            raise ValueError("axpy only supported on 1-dimensional arrays")

        if not symbolic.shapes_equal(size, size_y):
            raise ValueError("Inputs to axpy must have equal size")

        if not symbolic.shapes_equal(size, size_res):
            raise ValueError("Output of axpy must have same size as input")

        if in_memlets[0].wcr is not None or in_memlets[1].wcr is not None or out_memlet.wcr is not None:
            raise ValueError("WCR on axpy memlets not supported")

        return True


# Numpy replacement
@oprepo.replaces("dace.libraries.blas.axpy")
@oprepo.replaces("dace.libraries.blas.Axpy")
def axpy_libnode(pv: "ProgramVisitor", sdfg: SDFG, state: SDFGState, a, x, y, result):
    # Add nodes
    x_in, y_in = (state.add_read(name) for name in (x, y))
    res = state.add_write(result)

    libnode = Axpy("axpy")
    state.add_node(libnode)
    libnode.a = blas_helpers.connect_scale(sdfg, state, libnode, "alpha", a)

    # Connect nodes
    state.add_edge(x_in, None, libnode, "_x", mm.Memlet(x))
    state.add_edge(y_in, None, libnode, "_y", mm.Memlet(y))
    state.add_edge(libnode, "_res", res, None, mm.Memlet(result))

    return []
