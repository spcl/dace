# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import dace.library
import dace.properties
import dace.sdfg.nodes
from dace import SDFG, SDFGState
from dace import data as dt
from dace import memlet as mm
from dace.frontend.common import op_repository as oprepo
from dace.libraries.blas import blas_helpers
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

        x_outer = parent_sdfg.arrays[next(parent_state.in_edges_by_connector(node, "_x")).data.data]
        y_outer = parent_sdfg.arrays[next(parent_state.in_edges_by_connector(node, "_y")).data.data]
        res_outer = parent_sdfg.arrays[next(parent_state.out_edges_by_connector(node, "_res")).data.data]

        a, scale_inputs = blas_helpers.scale_term(node, "alpha", node.a)
        n = node.n / x_outer.dtype.veclen

        axpy_sdfg = dace.SDFG("axpy")
        axpy_state = axpy_sdfg.add_state("axpy")

        x_inner = x_outer.clone()
        x_inner.transient = False
        y_inner = y_outer.clone()
        y_inner.transient = False
        res_inner = res_outer.clone()
        res_inner.transient = False

        axpy_sdfg.add_datadesc("_x", x_inner)
        axpy_sdfg.add_datadesc("_y", y_inner)
        axpy_sdfg.add_datadesc("_res", res_inner)
        blas_helpers.add_scale_scalars(axpy_sdfg, node, parent_state, parent_sdfg)

        x_in = axpy_state.add_read("_x")
        y_in = axpy_state.add_read("_y")
        z_out = axpy_state.add_write("_res")

        vec_map_entry, vec_map_exit = axpy_state.add_map("axpy", {"i": f"0:{n}"}, schedule=schedule)

        axpy_tasklet = axpy_state.add_tasklet(
            "axpy", ["x_conn", "y_conn", *scale_inputs], ["z_conn"], f"z_conn = {a} * x_conn + y_conn"
        )

        # Access container either as an array or as a stream
        index = "0" if isinstance(x_inner, dt.Stream) else "i"
        axpy_state.add_memlet_path(
            x_in, vec_map_entry, axpy_tasklet, dst_conn="x_conn", memlet=dace.Memlet(f"_x[{index}]")
        )

        index = "0" if isinstance(y_inner, dt.Stream) else "i"
        axpy_state.add_memlet_path(
            y_in, vec_map_entry, axpy_tasklet, dst_conn="y_conn", memlet=dace.Memlet(f"_y[{index}]")
        )

        for connector, memlet in scale_inputs.items():
            axpy_state.add_memlet_path(
                axpy_state.add_read(memlet.data), vec_map_entry, axpy_tasklet, dst_conn=connector, memlet=memlet
            )

        index = "0" if isinstance(res_inner, dt.Stream) else "i"
        axpy_state.add_memlet_path(
            axpy_tasklet, vec_map_exit, z_out, src_conn="z_conn", memlet=dace.Memlet(f"_res[{index}]")
        )

        return axpy_sdfg


@dace.library.node
class Axpy(dace.sdfg.nodes.LibraryNode):
    """
    Implements the BLAS AXPY operation, which computes a*x + y, where the
    vectors x and y are of size n. Expects input connectrs "_x" and "_y", and
    output connector "_res".
    """

    # Global properties
    implementations = {
        "pure": ExpandAxpyVectorized,
    }
    default_implementation = None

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
        out_edges = state.out_edges(self)
        if len(out_edges) != 1:
            raise ValueError("Expected exactly one output from axpy")

        out_memlet = out_edges[0].data
        size = in_memlets[0].subset.size()

        if len(size) != 1:
            raise ValueError("axpy only supported on 1-dimensional arrays")

        if size != in_memlets[1].subset.size():
            raise ValueError("Inputs to axpy must have equal size")

        if size != out_memlet.subset.size():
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


@oprepo.infers_descriptor("dace.libraries.blas.axpy")
@oprepo.infers_descriptor("dace.libraries.blas.Axpy")
def _infer_axpy_libnode(input_descs, a, x, y, result, **_kw):
    return ()
