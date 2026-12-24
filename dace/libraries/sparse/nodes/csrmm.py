# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
from ordered_set import OrderedSet

import dace.library
import dace.sdfg.nodes
from dace import SDFG, SDFGState, dtypes, propagate_memlets_sdfg, properties
from dace import memlet as mm
from dace.libraries.blas.blas_helpers import (
    check_access,
    connector_sdfg,
    folds_by_beta,
    operand,
    reject_overlapping_output,
    require_layout,
    same_memory,
    to_blastype,
    to_cublas_computetype,
)
from dace.libraries.sparse import environments, sparse_dialect
from dace.libraries.sparse.block import csr_block_sdfg
from dace.libraries.sparse.staging import (
    CONNECTORS,
    needs_copy,
    needs_initial_copy,
    require_contiguous,
    stage_on_device,
    with_initial_c,
)
from dace.libraries.standard.environments.cuda import CUDA
from dace.libraries.standard.helper import free_parameters
from dace.sdfg.utils import data_in_edges
from dace.symbolic import symstr
from dace.transformation.transformation import ExpandTransformation


@dace.library.expansion
class ExpandCSRMMPure(ExpandTransformation):
    environments = []

    @staticmethod
    def expansion(node, state: SDFGState, sdfg: SDFG):
        node.validate(sdfg, state)
        reject_overlapping_output(node, state, "_c", accumulator="_cin")
        in_place = "_cin" in node.in_connectors and same_memory(node, state, "_cin", "_c")
        if node.beta == 1.0 and in_place:
            # Simplify computation when accumulating directly onto _c in place
            for edge in state.in_edges_by_connector(node, "_cin"):
                state.remove_edge(edge)

                if state.in_degree(edge.src) == 0 and state.out_degree(edge.src) == 0:
                    state.remove_node(edge.src)

            node.remove_in_connector("_cin")

        nsdfg = connector_sdfg(node, state, sdfg)
        nstate = nsdfg.add_state("state", is_start_block=True)

        array_a_vals = nsdfg.arrays["_a_vals"]
        array_a_rows = nsdfg.arrays["_a_rows"]
        array_a_cols = nsdfg.arrays["_a_cols"]
        array_b = nsdfg.arrays["_b"]
        array_c = nsdfg.arrays["_c"]

        i, j, k, *out = free_parameters(["i", "j", "k", "_o0", "_o1"], [*nsdfg.arrays.values(), node])
        a_val_node = nstate.add_access("_a_vals")
        a_row_node = nstate.add_access("_a_rows")
        a_col_node = nstate.add_access("_a_cols")
        b_node = nstate.add_access("_b")
        c_node = nstate.add_access("_c")

        shape_c = array_c.shape
        if node.beta == 0.0:
            init_state = nsdfg.add_state_before(nstate, node.label + "_initstate")
            init_state.add_mapped_tasklet(
                "csrmm_init",
                {o: f"0:{symstr(d)}" for o, d in zip(out, shape_c)},
                {},
                "out = 0",
                {"out": dace.Memlet.simple("_c", ",".join(out))},
                external_edges=True,
            )
        elif not (node.beta == 1.0 and in_place):
            init_state = nsdfg.add_state_before(nstate, node.label + "_initstate")
            init_src = "_cin" if "_cin" in nsdfg.arrays else "_c"
            init_code = "_out = _in" if node.beta == 1.0 else f"_out = {node.beta} * _in"
            init_state.add_mapped_tasklet(
                "csrmm_init",
                {o: f"0:{symstr(d)}" for o, d in zip(out, shape_c)},
                {"_in": dace.Memlet.simple(init_src, ",".join(out))},
                init_code,
                {"_out": dace.Memlet.simple("_c", ",".join(out))},
                external_edges=True,
            )

        # Multiplication map
        outer_map_entry, outer_map_exit = nstate.add_map("spmm_1", {i: f"0:{array_a_rows.shape[0] - 1}"})
        outer_map_entry.add_in_connector("IN__a_vals")
        outer_map_entry.add_in_connector("IN__a_cols")
        outer_map_entry.add_in_connector("IN__a_rows")
        outer_map_entry.add_in_connector("IN__b")
        outer_map_exit.add_out_connector("OUT__c")

        nstate.add_edge(a_val_node, None, outer_map_entry, "IN__a_vals", mm.Memlet.from_array("_a_vals", array_a_vals))
        nstate.add_edge(a_col_node, None, outer_map_entry, "IN__a_cols", mm.Memlet.from_array("_a_cols", array_a_cols))
        nstate.add_edge(a_row_node, None, outer_map_entry, "IN__a_rows", mm.Memlet.from_array("_a_rows", array_a_rows))
        nstate.add_edge(b_node, None, outer_map_entry, "IN__b", mm.Memlet.from_array("_b", array_b))
        nstate.add_edge(outer_map_exit, "OUT__c", c_node, None, mm.Memlet.from_array("_c", array_c))

        outer_map_entry.add_out_connector("OUT__a_vals")
        outer_map_entry.add_out_connector("OUT__a_cols")
        outer_map_entry.add_out_connector("OUT__a_rows")
        outer_map_entry.add_out_connector("OUT__b")

        inner_map_entry, inner_map_exit = nstate.add_map("spmm_2", {j: "__map_19_b0:__map_19_e1"})
        inner_map_entry.add_in_connector("__map_19_b0")
        inner_map_entry.add_in_connector("__map_19_e1")
        nstate.add_edge(
            outer_map_entry, "OUT__a_rows", inner_map_entry, "__map_19_b0", mm.Memlet(f"_a_rows[{i}]", data="_a_rows")
        )
        nstate.add_edge(
            outer_map_entry,
            "OUT__a_rows",
            inner_map_entry,
            "__map_19_e1",
            mm.Memlet(f"_a_rows[{i} + 1]", data="_a_rows"),
        )

        inner_map_entry.add_in_connector("IN_tmp_a_vals")
        nstate.add_edge(
            outer_map_entry,
            "OUT__a_vals",
            inner_map_entry,
            "IN_tmp_a_vals",
            mm.Memlet.from_array("_a_vals", array_a_vals),
        )

        inner_map_entry.add_in_connector("IN_tmp_a_cols")
        nstate.add_edge(
            outer_map_entry,
            "OUT__a_cols",
            inner_map_entry,
            "IN_tmp_a_cols",
            mm.Memlet.from_array("_a_cols", array_a_cols),
        )

        inner_map_entry.add_in_connector("IN_tmp_b")
        nstate.add_edge(outer_map_entry, "OUT__b", inner_map_entry, "IN_tmp_b", mm.Memlet.from_array("_b", array_b))

        inner_map_exit.add_out_connector("OUT__c_1")
        outer_map_exit.add_in_connector("IN__c")
        nstate.add_edge(
            inner_map_exit, "OUT__c_1", outer_map_exit, "IN__c", mm.Memlet(expr=f"_c[{i}, 0:{array_c.shape[1]}]")
        )

        inner_map_entry.add_out_connector("OUT_tmp_a_vals")
        inner_map_entry.add_out_connector("OUT_tmp_a_cols")
        inner_map_entry.add_out_connector("OUT_tmp_b")

        if node.transB:
            B_rows = array_b.shape[1]
            B_cols = array_b.shape[0]
        else:
            B_rows = array_b.shape[0]
            B_cols = array_b.shape[1]

        k_map_entry, k_map_exit = nstate.add_map("spmm_3", {k: f"0:{B_cols}"})
        k_map_entry.add_in_connector("IN_tmp_a_vals_1")
        nstate.add_edge(
            inner_map_entry, "OUT_tmp_a_vals", k_map_entry, "IN_tmp_a_vals_1", mm.Memlet.simple("_a_vals", j)
        )

        k_map_entry.add_in_connector("IN_tmp_a_cols_1")
        nstate.add_edge(
            inner_map_entry, "OUT_tmp_a_cols", k_map_entry, "IN_tmp_a_cols_1", mm.Memlet.simple("_a_cols", j)
        )

        k_map_entry.add_in_connector("IN_tmp_b_1")
        nstate.add_edge(inner_map_entry, "OUT_tmp_b", k_map_entry, "IN_tmp_b_1", mm.Memlet.from_array("_b", array_b))

        k_map_exit.add_out_connector("OUT__c_1")
        inner_map_exit.add_in_connector("IN__c_1")
        nstate.add_edge(
            k_map_exit, "OUT__c_1", inner_map_exit, "IN__c_1", mm.Memlet(expr=f"_c[{i}, 0:{array_c.shape[1]}]")
        )

        k_map_entry.add_out_connector("OUT_tmp_a_cols_1")
        k_map_entry.add_out_connector("OUT_tmp_a_vals_1")
        k_map_entry.add_out_connector("OUT_tmp_b_1")

        tasklet_ind = nstate.add_tasklet(
            "Indirection",
            inputs=OrderedSet(("__ind_b", "index_a_cols_0")),
            outputs={"lookup": None},
            code="lookup = __ind_b[index_a_cols_0]",
        )
        nsdfg.add_scalar("_b_value", dtype=array_b.dtype, transient=True)
        nstate.add_edge(k_map_entry, "OUT_tmp_a_cols_1", tasklet_ind, "index_a_cols_0", mm.Memlet.simple("_a_cols", j))
        nstate.add_edge(
            k_map_entry,
            "OUT_tmp_b_1",
            tasklet_ind,
            "__ind_b",
            mm.Memlet.simple("_b", f"{k}, 0:{B_rows}" if node.transB else f"0:{B_rows}, {k}"),
        )

        tasklet_mult = nstate.add_tasklet(
            "spmm", OrderedSet(("__a", "__b")), {"__o": None}, code=f"__o = {node.alpha} * (__a * __b)"
        )
        nstate.add_edge(k_map_entry, "OUT_tmp_a_vals_1", tasklet_mult, "__a", mm.Memlet.simple("_a_vals", j))
        b_value = nstate.add_access("_b_value")
        nstate.add_edge(tasklet_ind, "lookup", b_value, None, mm.Memlet.simple("_b_value", "0"))
        nstate.add_edge(b_value, None, tasklet_mult, "__b", mm.Memlet.simple("_b_value", "0"))

        k_map_exit.add_in_connector("IN__c_1")
        nstate.add_edge(
            tasklet_mult,
            "__o",
            k_map_exit,
            "IN__c_1",
            mm.Memlet.simple("_c", subset_str=f"{i}, {k}", wcr_str="lambda x, y: (x + y)"),
        )

        nsdfg.validate()
        propagate_memlets_sdfg(nsdfg)

        return nsdfg


@dace.library.expansion
class ExpandCSRMMMKL(ExpandTransformation):
    environments = [environments.IntelMKLSparse]

    @staticmethod
    def expansion(node, state, sdfg):
        if node.transB:
            raise NotImplementedError

        node.validate(sdfg, state)
        reject_overlapping_output(node, state, "_c", accumulator="_cin")
        arows, acols, avals, b, c = (operand(node, state, sdfg, conn) for conn in CONNECTORS)
        require_contiguous(node, arows, acols, avals)
        layout = require_layout(node, b, c)
        ldb, ldc = layout.leading
        copy_cin = needs_initial_copy(node, state)

        dtype = avals.desc.dtype.base_type
        func = f"mkl_sparse_{to_blastype(dtype.type).lower()}"
        alpha = f"{dtype.ctype}({node.alpha})"
        beta = f"{dtype.ctype}({node.beta})"

        # Deal with complex input constants
        if isinstance(node.alpha, complex):
            alpha = f"{dtype.ctype}({node.alpha.real}, {node.alpha.imag})"
        if isinstance(node.beta, complex):
            beta = f"{dtype.ctype}({node.beta.real}, {node.beta.imag})"

        extra = [operand(node, state, sdfg, "_cin").desc] if "_cin" in node.in_connectors else []
        check_access(dtypes.ScheduleType.CPU_Multicore, arows.desc, acols.desc, avals.desc, b.desc, c.desc, *extra)

        opt = {}

        opt["arr_prefix"] = "_conn" if copy_cin else ""
        opt["func"] = func

        opt["opA"] = "SPARSE_OPERATION_NON_TRANSPOSE"

        opt["layout"] = "SPARSE_LAYOUT_ROW_MAJOR" if layout.row_major else "SPARSE_LAYOUT_COLUMN_MAJOR"

        code = ""
        if dtype in (dace.complex64, dace.complex128):
            code = f"""
            {dtype.ctype} alpha = {alpha};
            {dtype.ctype} beta = {beta};
            """
            opt["alpha"] = "&alpha"
            opt["beta"] = "&beta"
        else:
            opt["alpha"] = alpha
            opt["beta"] = beta

        opt["nrows"] = c.shape[0]
        opt["ncols"] = c.shape[1]
        opt["arows"] = c.shape[0]
        opt["acols"] = b.shape[0]

        opt["ldb"] = ldb
        opt["ldc"] = ldc

        code += """
            sparse_matrix_t __csrA;
            {func}_create_csr(&__csrA, SPARSE_INDEX_BASE_ZERO, {arows}, {acols}, {arr_prefix}_a_rows, {arr_prefix}_a_rows + 1, {arr_prefix}_a_cols, {arr_prefix}_a_vals);
            struct matrix_descr __descrA;
            __descrA.type = SPARSE_MATRIX_TYPE_GENERAL;
            __descrA.mode = SPARSE_FILL_MODE_UPPER;
            __descrA.diag = SPARSE_DIAG_NON_UNIT;

            {func}_mm({opA}, {alpha}, __csrA, __descrA, {layout}, {arr_prefix}_b, {ncols}, {ldb}, {beta}, {arr_prefix}_c, {ldc});
        """.format_map(opt)

        tasklet = dace.sdfg.nodes.Tasklet(
            node.name,
            node.in_connectors,
            node.out_connectors,
            code,
            language=dace.dtypes.Language.CPP,
        )
        if copy_cin:
            return with_initial_c(node, state, sdfg, tasklet, gpu=False)
        return tasklet


@dace.library.expansion
class ExpandCSRMMGPUSparse(ExpandTransformation):
    environments = [environments.cuSPARSE]

    @classmethod
    def expansion(cls, node, state, sdfg):
        d = cls.dialect
        node.validate(sdfg, state)
        reject_overlapping_output(node, state, "_c", accumulator="_cin")

        arows, acols, avals, b, c = (operand(node, state, sdfg, conn) for conn in CONNECTORS)
        require_contiguous(node, arows, acols, avals)
        layout = require_layout(node, b, c)
        ldb, ldc = layout.leading
        extra = [operand(node, state, sdfg, "_cin")] if "_cin" in node.in_connectors else []
        copies = needs_copy(arows, acols, avals, b, c, *extra)
        copy_cin = not copies and needs_initial_copy(node, state)

        dtype = avals.desc.dtype.base_type
        func = f"{d.prefix}SpMM"
        if dtype == dace.float16:
            cdtype = "__half"
            factort = "Half"
        elif dtype == dace.float32:
            cdtype = "float"
            factort = "Float"
        elif dtype == dace.float64:
            cdtype = "double"
            factort = "Double"
        elif dtype == dace.complex64:
            cdtype = "cuComplex"
            factort = "Complex64"
        elif dtype == dace.complex128:
            cdtype = "cuDoubleComplex"
            factort = "Complex128"
        else:
            raise ValueError("Unsupported type: " + str(dtype))

        call_prefix = cls.environments[0].handle_setup_code(node)
        call_suffix = ""

        # Deal with complex input constants
        if isinstance(node.alpha, complex):
            alpha = f"{dtype.ctype}({node.alpha.real}, {node.alpha.imag})"
        else:
            alpha = f"{dtype.ctype}({node.alpha})"
        if isinstance(node.beta, complex):
            beta = f"{dtype.ctype}({node.beta.real}, {node.beta.imag})"
        else:
            beta = f"{dtype.ctype}({node.beta})"

        # Set pointer mode to host
        call_prefix += f"""{d.prefix}SetPointerMode({d.handle}, {d.upper}_POINTER_MODE_HOST);
        {dtype.ctype} alpha = {alpha};
        {dtype.ctype} beta = {beta};
        """
        call_suffix += f"""{d.prefix}SetPointerMode({d.handle}, {d.upper}_POINTER_MODE_DEVICE);"""
        alpha = f"({cdtype} *)&alpha"
        beta = f"({cdtype} *)&beta"

        # Set up options for code formatting
        opt = {"d": d}

        opt["arr_prefix"] = arr_prefix = "_conn" if (copies or copy_cin) else ""

        opt["func"] = func

        opt["opA"] = f"{d.upper}_OPERATION_NON_TRANSPOSE"

        if node.transB:
            opt["opB"] = f"{d.upper}_OPERATION_TRANSPOSE"
        else:
            opt["opB"] = f"{d.upper}_OPERATION_NON_TRANSPOSE"

        opt["layout"] = f"{d.upper}_ORDER_ROW" if layout.row_major else f"{d.upper}_ORDER_COL"

        opt["compute"] = f"{d.datatype_prefix}_R_{to_cublas_computetype(dtype)}"
        opt["handle"] = f"{d.handle}"

        opt["alpha"] = alpha
        opt["beta"] = beta

        opt["nrows"] = c.shape[0]
        opt["ncols"] = c.shape[1]
        opt["ldc"] = ldc

        opt["brows"] = b.shape[0]
        opt["bcols"] = b.shape[1]
        opt["ldb"] = ldb

        opt["arows"] = c.shape[0]
        if node.transB:
            opt["acols"] = b.shape[1]
        else:
            opt["acols"] = b.shape[0]

        opt["annz"] = avals.shape[0]

        call = """
            {d.prefix}SpMatDescr_t matA;
            {d.prefix}DnMatDescr_t matB, matC;
            void*                dBuffer    = NULL;
            size_t               bufferSize = 0;
            // Create sparse matrix A in CSR format (the descriptors take ``void *``; the inputs arrive ``const``)
            {d.check}( {d.prefix}CreateCsr(&matA, {arows}, {acols}, {annz},
                                                (void *){arr_prefix}_a_rows, (void *){arr_prefix}_a_cols,
                                                (void *){arr_prefix}_a_vals,
                                                {d.upper}_INDEX_32I, {d.upper}_INDEX_32I,
                                                {d.upper}_INDEX_BASE_ZERO, {compute}) );
            // Create dense matrix B
            {d.check}( {d.prefix}CreateDnMat(&matB, {brows}, {bcols}, {ldb}, (void *){arr_prefix}_b,
                                                {compute}, {layout}) );
            // Create dense matrix C
            {d.check}( {d.prefix}CreateDnMat(&matC, {nrows}, {ncols}, {ldc}, {arr_prefix}_c,
                                                {compute}, {layout}) );
            // allocate an external buffer if needed
            {d.check}( {d.prefix}SpMM_bufferSize(
                                            {handle},
                                            {opA},
                                            {opB},
                                            {alpha}, matA, matB, {beta}, matC, {compute},
                                            {d.upper}_SPMM_ALG_DEFAULT, &bufferSize) );
            gpuMalloc(&dBuffer, bufferSize);

            // execute SpMM
            {d.check}( {d.prefix}SpMM({handle},
                                            {opA},
                                            {opB},
                                            {alpha}, matA, matB, {beta}, matC, {compute},
                                            {d.upper}_SPMM_ALG_DEFAULT, dBuffer) );

            // destroy matrix/vector descriptors
            {d.check}( {d.prefix}DestroySpMat(matA) );
            {d.check}( {d.prefix}DestroyDnMat(matB) );
            {d.check}( {d.prefix}DestroyDnMat(matC) );
            gpuFree(dBuffer);
        """.format_map(opt)

        code = call_prefix + call + call_suffix
        tasklet = dace.sdfg.nodes.Tasklet(
            node.name,
            node.in_connectors,
            node.out_connectors,
            code,
            language=dace.dtypes.Language.CPP,
        )

        if copies:
            return stage_on_device(node, state, sdfg, tasklet)
        if copy_cin:
            return with_initial_c(node, state, sdfg, tasklet, gpu=True)

        return tasklet


@dace.library.expansion
class ExpandCSRMMCuSPARSE(ExpandCSRMMGPUSparse):
    environments = [environments.cusparse.cuSPARSE]
    dialect = sparse_dialect.CUSPARSE


@dace.library.expansion
class ExpandCSRMMHipSPARSE(ExpandCSRMMGPUSparse):
    environments = [environments.hipsparse.hipSPARSE]
    dialect = sparse_dialect.HIPSPARSE


@dace.library.expansion
class ExpandCSRMMBlock(ExpandTransformation):
    """In-kernel CSRMM by ONE thread block (:mod:`dace.libraries.sparse.block`)."""

    runs_inside_kernel = True
    environments = [CUDA]

    @staticmethod
    def expansion(node, state: SDFGState, sdfg: SDFG):
        node.validate(sdfg, state)
        return csr_block_sdfg(node, state, sdfg, node.transB)


@dace.library.node
class CSRMM(dace.sdfg.nodes.LibraryNode):
    """
    Executes alpha * (A @ B) + beta * C. C should be unidirectionally broadcastable (ONNX terminology) to A @ B.
    A is a sparse matrix in CSR format, while B is dense.
    """

    # Global properties
    implementations = {
        "pure": ExpandCSRMMPure,
        "MKL": ExpandCSRMMMKL,
        "cuSPARSE": ExpandCSRMMCuSPARSE,
        "hipSPARSE": ExpandCSRMMHipSPARSE,
        "CUDA (block strided)": ExpandCSRMMBlock,
    }
    # The ``sparse`` library has no config-schema entry, so an unset node resolved to nothing and
    # raised "No implementation or default implementation specified" at codegen. ``pure`` is the
    # dependency-free CPU lowering (row map over an nnz map).
    default_implementation = "pure"
    operand_subsets = "squeeze"
    matrix_connectors = ("_b", "_c", "_cin")

    # Object fields
    transB = properties.Property(dtype=bool, category="Semantics", desc="Whether to transpose B before multiplying")
    alpha = properties.Property(
        allow_none=False,
        default=1,
        category="Semantics",
        desc="A scalar which will be multiplied with A @ B before adding C",
    )

    def folds_onto_output(self) -> bool:
        return folds_by_beta(self.beta)

    beta = properties.Property(
        allow_none=False,
        default=0,
        category="Semantics",
        desc="A scalar which will be multiplied with C before adding C",
    )

    def __init__(self, name, location=None, transB=False, alpha=1, beta=0):
        super().__init__(
            name,
            location=location,
            inputs=(
                OrderedSet(("_a_rows", "_a_cols", "_a_vals", "_b", "_cin"))
                if beta != 0
                else OrderedSet(("_a_rows", "_a_cols", "_a_vals", "_b"))
            ),
            outputs={"_c"},
        )
        self.transB = transB
        self.alpha = alpha
        self.beta = beta

    def validate(self, sdfg, state):
        if len(data_in_edges(state, self)) not in [4, 5]:
            raise ValueError("Expected 4 or 5 inputs to CSRMM")
        size_a_rowptr, size_a_cols, size_a_vals, size_b, size_out_c = (
            operand(self, state, sdfg, conn).shape for conn in CONNECTORS
        )
        size_in_c = operand(self, state, sdfg, "_cin").shape if "_cin" in self.in_connectors else None

        if len([e for e in state.out_edges(self) if not e.data.is_empty()]) != 1:  # ordering edges carry no operand
            raise ValueError("Expected exactly one output from matrix-matrix product")
        if len(size_a_rowptr) != 1 or len(size_a_cols) != 1 or len(size_a_vals) != 1:
            raise ValueError(
                f"Expected rowptr,cols,vals of CSR matrix A as 1D array inputs, got "
                f"{len(size_a_rowptr)},{len(size_a_cols)},{len(size_a_vals)}"
            )
        if len(size_b) != 2:
            raise ValueError("matrix-matrix product only supported on matrices")

        A_rows = size_a_rowptr[0] - 1
        B_cols = size_b[0] if self.transB else size_b[1]
        if size_in_c is not None and size_in_c != size_out_c:
            raise ValueError("Input C matrix must match output matrix.")
        if len(size_out_c) != 2:
            raise ValueError("matrix-matrix product only supported on matrices")
        if list(size_out_c) != [A_rows, B_cols]:
            raise ValueError("Output to matrix-matrix product must agree in the m and n dimensions")
