# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import copy

import dace.library
import dace.properties
import dace.sdfg.nodes
from dace import SDFG, dtypes, symbolic
from dace.codegen.common import global_code_id
from dace.libraries import hip_dialect
from dace.libraries.blas import blas_helpers
from dace.libraries.blas import environments as blas_environments
from dace.libraries.lapack import block as lapack_block
from dace.libraries.lapack import environments
from dace.libraries.lapack.block import BLOCK_LAPACK, ExpandLapackBlock
from dace.libraries.standard.block_reduce import add_lane_tasklet
from dace.ordered import OrderedSet
from dace.transformation.transformation import ExpandTransformation


def _declare_parent_symbols(nested: SDFG, parent_sdfg: SDFG, exprs) -> None:
    # Only names actually free in the nested shapes/strides, typed as the parent types them.
    free: dict[str, None] = {}
    for expr in exprs:
        if expr is None:
            continue
        if isinstance(expr, str):
            if dtypes.validate_name(expr):
                free.setdefault(expr, None)
                continue
            try:
                from dace.symbolic import pystr_to_symbolic

                expr = pystr_to_symbolic(expr)
            except Exception:
                continue
        try:
            symbolic.free_symbol_names(expr, free)
        except Exception:
            continue
    for name in sorted(free):
        if name in nested.symbols or name in nested.arrays:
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
            nested.add_symbol(name, parent_sdfg.symbols[name], predicates=predicates, scale=scale)


@dace.library.expansion
class ExpandPotrfPure(ExpandTransformation):
    """
    Naive backend-agnostic expansion of LAPACK POTRF.
    """

    environments = []

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, n=None, **kwargs):
        raise (NotImplementedError)


@dace.library.expansion
class ExpandPotrfOpenBLAS(ExpandTransformation):
    environments = [blas_environments.openblas.OpenBLAS]

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, n=None, **kwargs):
        (desc_x, stride_x, rows_x, cols_x), desc_result = node.validate(parent_sdfg, parent_state)
        dtype = desc_x.dtype.base_type
        lapack_dtype = blas_helpers.to_blastype(dtype.type).lower()
        cast = {"c": "(lapack_complex_float*)", "z": "(lapack_complex_double*)"}.get(lapack_dtype, "")
        if desc_x.dtype.veclen > 1:
            raise (NotImplementedError)

        n = n or node.n
        uplo = "'L'" if node.lower else "'U'"
        order = blas_helpers.lapack_order(desc_x)
        code = f"_res = LAPACKE_{lapack_dtype}potrf({order}, {uplo}, {rows_x}, {cast}_xin, {stride_x});"
        tasklet = dace.sdfg.nodes.Tasklet(
            node.name, node.in_connectors, node.out_connectors, code, language=dace.dtypes.Language.CPP
        )
        return tasklet


@dace.library.expansion
class ExpandPotrfMKL(ExpandTransformation):
    environments = [blas_environments.intel_mkl.IntelMKL]

    @staticmethod
    def expansion(*args, **kwargs):
        return ExpandPotrfOpenBLAS.expansion(*args, **kwargs)


@dace.library.expansion
class ExpandPotrfGPUSolver(ExpandTransformation):
    """Cholesky factorization on a vendor GPU solver.

    cuSolverDn sizes and allocates a workspace through ``*_bufferSize`` before the call; hipSOLVER
    is the same call renamed. Validation, the veclen division and the fill mode are shared.
    """

    environments = []

    @classmethod
    def expansion(cls, node, parent_state, parent_sdfg, n=None, **kwargs):
        (desc_x, stride_x, rows_x, cols_x), desc_result = node.validate(parent_sdfg, parent_state)
        dtype = desc_x.dtype.base_type
        veclen = desc_x.dtype.veclen

        func, cuda_type, _ = blas_helpers.cublas_type_metadata(dtype)
        func = func + "potrf"

        n = n or node.n
        if veclen != 1:
            n /= veclen
        uplo = cls.fill_enum(node.lower)

        code = cls.environments[0].handle_setup_code(node) + cls.call(func, cuda_type, uplo, rows_x, stride_x)

        tasklet = dace.sdfg.nodes.Tasklet(
            node.name, node.in_connectors, node.out_connectors, code, language=dace.dtypes.Language.CPP
        )
        conn = tasklet.out_connectors
        conn = {c: (dtypes.pointer(dace.int32) if c == "_res" else t) for c, t in conn.items()}
        tasklet.out_connectors = conn

        return tasklet


@dace.library.expansion
class ExpandPotrfCuSolverDn(ExpandPotrfGPUSolver):
    environments = [environments.cusolverdn.cuSolverDn]

    @classmethod
    def fill_enum(cls, lower: bool) -> str:
        return "CUBLAS_FILL_MODE_LOWER" if lower else "CUBLAS_FILL_MODE_UPPER"

    @classmethod
    def call(cls, func, ctype, uplo, rows, stride) -> str:
        return f"""
                int __dace_workspace_size = 0;
                cusolverDn{func}_bufferSize(
                    __dace_cusolverDn_handle, {uplo}, {rows}, ({ctype}*)_xin,
                    {stride}, &__dace_workspace_size);
                {ctype}* __dace_workspace = static_cast<{ctype}*>(
                    __state->cusolverDn_handle.Workspace(0, sizeof({ctype}) * __dace_workspace_size, __dace_current_stream));
                cusolverDn{func}(
                    __dace_cusolverDn_handle, {uplo}, {rows}, ({ctype}*)_xin,
                    {stride}, __dace_workspace, __dace_workspace_size, _res);
                """


ExpandPotrfHipSolverDn = hip_dialect.hip_expansion(
    "ExpandPotrfHipSolverDn", ExpandPotrfCuSolverDn, environments.hipsolverdn.hipSolverDn, hip_dialect.SOLVER
)


@dace.library.expansion
class ExpandPotrfBlock(ExpandLapackBlock):
    """In-kernel Cholesky by one thread block (``block_lapack::potrf``); the other triangle is left as it is."""

    @classmethod
    def body(cls, node, ops, uid):
        lower = "true" if node.lower else "false"
        return (
            lapack_block.copy_code(ops, "_xin", "_xout")
            + f"const int __info = dace::block_lapack::potrf({lapack_block.mat(ops, '_xout')}, {lapack_block.order(ops, '_xin')}, {lower});\n"
            + lapack_block.info_code(ops, "__info")
        )

    @classmethod
    def expansion(cls, node, parent_state, parent_sdfg, **kwargs):
        reason = cls.refusal(node, parent_state, parent_sdfg)
        if reason is not None:
            raise NotImplementedError(f"{node.label}: no thread-block lowering, {reason}")
        ops = lapack_block.operands(node, parent_state, parent_sdfg)
        for conn in [c for c in node.out_connectors if c not in ops]:
            node.remove_out_connector(conn)
        sdfg = SDFG(node.label + "_block")
        _declare_parent_symbols(
            sdfg,
            parent_sdfg,
            [item for op in ops.values() for item in (op.shape, op.strides, op.desc.shape)]
            + [node.n]
            + sorted(node.free_symbols),
        )
        for conn, op in ops.items():
            sdfg.add_array(conn, op.shape, op.desc.dtype, strides=op.strides, storage=op.desc.storage)
        reads = {lapack_block.pointer(c, True): c for c, op in ops.items() if op.is_input}
        writes = {
            lapack_block.pointer(c, False): c for c, op in ops.items() if not op.is_input or c in node.out_connectors
        }
        code = cls.body(node, ops, global_code_id(parent_sdfg, parent_state, node))
        add_lane_tasklet(sdfg, node.label, code, reads, writes)
        return sdfg


@dace.library.node
class Potrf(dace.sdfg.nodes.LibraryNode):
    # Global properties
    implementations = {
        "OpenBLAS": ExpandPotrfOpenBLAS,
        "MKL": ExpandPotrfMKL,
        "cuSolverDn": ExpandPotrfCuSolverDn,
        "hipSolverDn": ExpandPotrfHipSolverDn,
        BLOCK_LAPACK: ExpandPotrfBlock,
    }
    default_implementation = None
    matrix_connectors = ("_xin",)

    # Object fields
    n = dace.properties.SymbolicProperty(allow_none=True, default=None, category="Semantics")
    lower = dace.properties.Property(dtype=bool, default=True, category="Semantics")

    def __init__(self, name, lower=True, n=None, *args, **kwargs):
        super().__init__(name, *args, inputs={"_xin"}, outputs=OrderedSet(("_xout", "_res")), **kwargs)
        self.lower = lower

    def validate(self, sdfg, state):
        """
        :return: A two-tuple (x, res) of the two data descriptors in the
                 parent SDFG.
        """
        in_edges = blas_helpers.data_in_edges(self, state)
        if len(in_edges) != 1:
            raise ValueError("Expected exactly one input to potrf")
        in_memlets = [in_edges[0].data]
        out_edges = blas_helpers.data_out_edges(self, state)
        if len(out_edges) != 2:
            raise ValueError("Expected exactly two outputs from potrf product")
        out_memlet = out_edges[0].data

        # Squeeze input memlets
        squeezed1 = copy.deepcopy(in_memlets[0].subset)
        sqdims1 = squeezed1.squeeze()

        desc_xin, desc_xout, desc_res = None, None, None
        for e in state.in_edges(self):
            if e.dst_conn == "_xin":
                desc_xin = sdfg.arrays[e.data.data]
        for e in state.out_edges(self):
            if e.src_conn == "_xout":
                desc_xout = sdfg.arrays[e.data.data]
            if e.src_conn == "_result":
                desc_res = sdfg.arrays[e.data.data]

        if desc_xin.dtype.base_type != desc_xout.dtype.base_type:
            raise ValueError("Basetype of input and output must be equal!")

        layout = blas_helpers.matrix_layout(blas_helpers.operand(self, state, sdfg, "_xin"))
        if layout is None:
            raise ValueError("Matrix must be contiguous along one dimension")
        stride_x = layout.leading[0]
        shape_x = squeezed1.size()
        rows_x = shape_x[0]
        cols_x = shape_x[1]

        if len(squeezed1.size()) != 2:
            print(str(squeezed1))
            raise ValueError("potrf only supported on 2-dimensional arrays")

        return (desc_xin, stride_x, rows_x, cols_x), desc_res
