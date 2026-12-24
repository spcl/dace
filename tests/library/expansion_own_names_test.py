# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""No map, loop or C++ variable of an expansion has the name of a symbol the node's operands bring from outside.

The operands lie in strides or extents that name the parameter of the map around the node. An expansion that declares
the name again reads its own index there. The graphs are read, not run, so the device expansions need no GPU.
:mod:`tests.library.expansion_parameter_capture_test` runs the host expansions.
"""

import re
from collections.abc import Callable
from typing import NamedTuple

import pytest

import dace
from dace.libraries.blas.nodes import Axpy, BatchedMatMul, Dot, Einsum, Gemm, Gemv, Ger, Scal, Symm, Symv, Syr2k, Syrk
from dace.libraries.fft.nodes import FFT
from dace.libraries.lapack.nodes import Getri
from dace.libraries.lapack.nodes.getrf_nopivot import GetrfNoPivot
from dace.libraries.linalg.nodes import Cholesky, Inv, TensorDot, TensorTranspose, Transpose
from dace.libraries.linalg.nodes.lu import LU, LUSolve
from dace.libraries.linalg.nodes.triangular_solve import TriangularSolve
from dace.libraries.sort.nodes.integer_sort import IntegerSort
from dace.libraries.sort.nodes.scatter_conflict_check import ScatterConflictCheck
from dace.libraries.sort.nodes.sort import Sort
from dace.libraries.sparse.nodes import CSRMM, CSRMV
from dace.libraries.standard.nodes import Reduce
from dace.libraries.standard.nodes.arg_reduce import ArgReduce
from dace.libraries.standard.nodes.broadcast import Broadcast
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.cshift import CShift
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.libraries.standard.nodes.find_first import FindFirst
from dace.libraries.standard.nodes.gearbox import Gearbox
from dace.libraries.standard.nodes.mask_reduction import AnyNode
from dace.libraries.standard.nodes.merge_node import MergeLibraryNode
from dace.libraries.standard.nodes.scan import Scan, ScanOp
from dace.libraries.standard.nodes.state_scan import StateScan, StateScanKind
from dace.libraries.standard.nodes.symmetrize import Symmetrize
from dace.libraries.stencil import Stencil
from dace.libraries.tile_expansions import IMPLEMENTATION as TILES
from dace.libraries.tileops.lanes import LaneBounds, TileLowering
from dace.libraries.tileops.nodes.tile_mma import TileMMA
from dace.sdfg import nodes

HOST, DEVICE = dace.StorageType.Default, dace.StorageType.GPU_Global
SUM = "lambda a, b: a + b"
BLOCK, STRIDED = "CUDA (block)", "CUDA (block strided)"
INT, F64, Z = dace.int32, dace.float64, dace.complex128
#: The parameter of the map around the node, in an extent or a property
P = "P"


class Case(NamedTuple):
    """A node and the shapes, with their element type, its connectors move. ``around`` schedules the map around it."""

    make: Callable[[str], nodes.LibraryNode]
    implementation: str
    params: list[str]
    inputs: dict[str, tuple]
    outputs: dict[str, tuple]
    storage: dace.StorageType = HOST
    around: dace.ScheduleType = dace.ScheduleType.Sequential
    #: Whether the operands are packed, so that only their extents name the parameter
    packed: bool = False
    #: Whether the elements of a row are adjacent, so that only the outer strides name the parameter
    rows: bool = False
    #: The storage of a connector's data, where it is not ``storage``
    stored: dict[str, dace.StorageType] = {}


def in_kernel(make, implementation, params, inputs, outputs, **layout) -> Case:
    return Case(make, implementation, params, inputs, outputs, DEVICE, dace.ScheduleType.GPU_Device, **layout)


def on_device(make, implementation, params, inputs, outputs, **layout) -> Case:
    return Case(make, implementation, params, inputs, outputs, DEVICE, **layout)


def einsum(subscripts: str, **scales) -> Callable[[str], Einsum]:
    def make(name: str) -> Einsum:
        terms = subscripts.split("->")[0].split(",")
        node = Einsum(name, inputs={f"_in{i}" for i in range(len(terms))}, outputs={"_result"})
        node.einsum_str = subscripts
        node.alpha = scales.get("alpha", 1.0)
        return node

    return make


def gathered(name: str) -> BatchedMatMul:
    node = BatchedMatMul(name)
    node.add_in_connector("_a_batch_index")
    return node


def scaled(node_type, **properties):
    def make(name: str):
        node = node_type(name)
        for key, value in properties.items():
            setattr(node, key, value)
        return node

    return make


def seeded(op: ScanOp) -> Callable[[str], Scan]:
    def make(name: str) -> Scan:
        node = Scan(name, op=op)
        node.add_in_connector("_scan_init")
        return node

    return make


def automaton(name: str) -> StateScan:
    """``s = table[s]`` for ``P + 4`` iterations over 3 states."""
    step = dace.SDFG("step")
    step.add_array("table", [3], dace.int64)
    step.add_symbol("s", dace.int64)
    first, last = step.add_state(is_start_block=True), step.add_state()
    step.add_edge(first, last, dace.InterstateEdge(assignments={"s": "table[s]"}))
    node = StateScan(name, tables=("table",))
    node.kind, node.step, node.state, node.iterate = StateScanKind.FINITE, step, "s", "k"
    node.begin, node.end, node.count, node.chunks = 0, dace.symbolic.pystr_to_symbolic(f"{P} + 4"), 3, 4
    return node


def matrix(*names: str) -> dict[str, tuple]:
    return dict.fromkeys(names, (3, 3, F64))


VEC, MAT, CUBE = (4, F64), (3, 4, F64), (2, 3, 4, F64)
CSR_IN = {"_a_vals": (5, F64), "_a_cols": (5, INT), "_a_rows": (4, INT)}
BATCHED = ({"_a": CUBE, "_b": (2, 4, 5, F64)}, {"_c": (2, 3, 5, F64)})
SCAN = ({"_scan_in": VEC}, {"_scan_out": VEC})
CONTRACTED = ({"_left_tensor": CUBE, "_right_tensor": (4, 5, F64)}, {"_out_tensor": (2, 3, 5, F64)})
CASES = {
    # BLAS in one thread block
    "scal_block": in_kernel(scaled(Scal, a=2), STRIDED, ["__i"], {"_x": VEC}, {"_res": VEC}),
    "axpy_block": in_kernel(scaled(Axpy, a=2), STRIDED, ["__i"], {"_x": VEC, "_y": VEC}, {"_res": VEC}),
    "ger_block": in_kernel(Ger, STRIDED, ["__i", "__j"], {"_A": MAT, "_x": (3, F64), "_y": VEC}, {"_res": MAT}),
    "gemv_block": in_kernel(Gemv, STRIDED, ["__i", "__j"], {"_A": MAT, "_x": VEC}, {"_y": (3, F64)}),
    "symm_block": in_kernel(Symm, STRIDED, ["__i", "__j", "__k"], matrix("_A", "_B", "_Cin"), matrix("_Cout")),
    "symv_block": in_kernel(
        Symv, STRIDED, ["__i", "__j"], {"_A": (3, 3, F64), "_x": (3, F64), "_yin": (3, F64)}, {"_yout": (3, F64)}
    ),
    "syrk_block": in_kernel(Syrk, STRIDED, ["__i", "__j", "__k"], matrix("_A", "_Cin"), matrix("_Cout")),
    "syr2k_block": in_kernel(Syr2k, STRIDED, ["__i", "__j", "__k"], matrix("_A", "_B", "_Cin"), matrix("_Cout")),
    "batched_matmul_block": in_kernel(BatchedMatMul, STRIDED, ["__b0", "__m", "__n", "__k"], *BATCHED),
    "einsum_block": in_kernel(
        einsum("ij,jk->ik"),
        STRIDED,
        ["__ei", "__ej", "__ek"],
        {"_in0": MAT, "_in1": (4, 3, F64)},
        {"_result": (3, 3, F64)},
    ),
    "dot_block": in_kernel(Dot, STRIDED, ["__lane"], {"_x": VEC, "_y": VEC}, {"_result": (1, F64)}),
    "csrmv_block": in_kernel(
        CSRMV, STRIDED, ["__r", "__j", "__t", "__m", "__n"], {**CSR_IN, "_b": (3, F64)}, {"_c": (3, F64)}
    ),
    "csrmm_block": in_kernel(CSRMM, STRIDED, ["__k"], {**CSR_IN, "_b": (3, 2, F64)}, {"_c": (3, 2, F64)}),
    # The rest of the products
    "batched_matmul_gathered": Case(
        gathered, "pure", ["__p", "__m", "__n", "__k"], {**BATCHED[0], "_a_batch_index": (2, INT)}, BATCHED[1]
    ),
    "batched_matmul_pointers": on_device(
        gathered,
        "cuBLAS",
        ["__p"],
        {"_a": (2, P, P, F64), "_b": (2, P, P, F64), "_a_batch_index": (2, INT)},
        {"_c": (2, P, P, F64)},
        packed=True,
    ),
    "gemm_team": Case(
        Gemm,
        "OpenBLAS",
        ["__m", "__n", "__k", "__i0", "__j0", "__r"],
        {"_a": (P, P, F64), "_b": (P, P, F64)},
        {"_c": (P, P, F64)},
        packed=True,
    ),
    "gemm_planned": Case(
        Gemm, "Planned", ["__m", "__p", "__i"], {"_a": (P, P, F64), "_b": (P, P, F64)}, {"_c": (P, P, F64)}, packed=True
    ),
    "gemm_promoted": Case(
        Gemm,
        "OpenBLAS",
        ["__promote0", "__promote1"],
        {"_a": (P, P, F64), "_b": (P, P, Z)},
        {"_c": (P, P, Z)},
        packed=True,
    ),
    "gemv_empty_contraction": Case(
        Gemv, "OpenBLAS", ["__i"], {"_A": (3, P, F64), "_x": (P, F64)}, {"_y": (3, F64)}, packed=True
    ),
    "einsum_dot": Case(
        einsum("i,i->", alpha=dace.symbolic.pystr_to_symbolic(P)),
        "specialize",
        ["__s"],
        {"_in0": VEC, "_in1": VEC},
        {"_result": (1, F64)},
    ),
    # Tile kernels
    "gemm_tiles": on_device(
        Gemm,
        TILES,
        ["tile_i", "tile_j", "tile_k"],
        {"_a": (P, P, F64), "_b": (P, P, F64)},
        {"_c": (P, P, F64)},
        packed=True,
    ),
    "batched_matmul_tiles": on_device(
        BatchedMatMul,
        TILES,
        ["tile_b0", "tile_i", "tile_j", "tile_k"],
        {"_a": (2, P, P, F64), "_b": (2, P, P, F64)},
        {"_c": (2, P, P, F64)},
        packed=True,
    ),
    "gemv_tiles": on_device(
        Gemv, TILES, ["tile_i", "tile_k"], {"_A": (P, P, F64), "_x": (P, F64)}, {"_y": (P, F64)}, packed=True
    ),
    "dot_tiles": on_device(
        Dot, TILES, ["tile_p", "tile_c"], {"_x": (P, F64), "_y": (P, F64)}, {"_result": (1, F64)}, packed=True
    ),
    "ger_tiles": on_device(
        Ger,
        TILES,
        ["tile_i", "tile_j"],
        {"_A": (P, P, F64), "_x": (P, F64), "_y": (P, F64)},
        {"_res": (P, P, F64)},
        packed=True,
    ),
    "axpy_tiles": on_device(Axpy, TILES, ["tile_i"], {"_x": (P, F64), "_y": (P, F64)}, {"_res": (P, F64)}, packed=True),
    "reduce_tiles": on_device(
        lambda n: Reduce(n, SUM, axes=[1], identity=0),
        TILES,
        ["tile_t0", "tile_c1"],
        {"_in": (P, P, F64)},
        {"_out": (P, F64)},
        packed=True,
    ),
    # Linear algebra
    "tensordot_block": in_kernel(lambda n: TensorDot(n, left_axes=[2], right_axes=[0]), BLOCK, ["__lane"], *CONTRACTED),
    "ttranspose_block": in_kernel(
        lambda n: TensorTranspose(n, axes=[2, 0, 1]),
        BLOCK,
        ["__i0", "__lane"],
        {"_inp_tensor": CUBE},
        {"_out_tensor": (4, 2, 3, F64)},
    ),
    "ttranspose_beta": on_device(
        lambda n: TensorTranspose(n, axes=[2, 0, 1], beta=2),
        "cuTENSOR",
        ["__i0", "__i2"],
        {"_inp_tensor": CUBE},
        {"_out_tensor": (4, 2, 3, F64)},
    ),
    "ttranspose": Case(
        lambda n: TensorTranspose(n, axes=[2, 0, 1]),
        "pure",
        ["__i0", "__i1", "__i2"],
        {"_inp_tensor": CUBE},
        {"_out_tensor": (4, 2, 3, F64)},
    ),
    "transpose_block": in_kernel(
        lambda n: Transpose(n, dtype=F64), BLOCK, ["__i0", "__i1", "__lane"], {"_inp": MAT}, {"_out": (4, 3, F64)}
    ),
    "cholesky": Case(Cholesky, "OpenBLAS", ["__i", "__j"], matrix("_a"), matrix("_b")),
    "cholesky_pure": Case(Cholesky, "pure", ["i", "j", "k"], matrix("_a"), matrix("_b")),
    "cholesky_block": in_kernel(Cholesky, BLOCK, ["__e", "__i", "__j"], {"_a": (P, P, F64)}, {"_b": (P, P, F64)}),
    "inv": Case(
        lambda n: Inv(n, use_getri=False),
        "OpenBLAS",
        ["__i"],
        {"_ain": (P, P, F64)},
        {"_aout": (P, P, F64)},
        packed=True,
    ),
    "lu": Case(LU, "OpenBLAS", ["__i"], matrix("_a"), {**matrix("_lu"), "_piv": (3, INT)}),
    "lu_pure": Case(LU, "pure", ["i", "j", "c"], matrix("_a"), {**matrix("_lu"), "_piv": (3, INT)}),
    "lu_block": in_kernel(LU, BLOCK, ["__i"], matrix("_a"), {**matrix("_lu"), "_piv": (3, INT)}),
    "lu_solve_pure": Case(LUSolve, "pure", ["i", "r"], {**matrix("_lu", "_b"), "_piv": (3, INT)}, matrix("_x")),
    "lu_solve_block": in_kernel(LUSolve, BLOCK, ["__i"], {**matrix("_lu", "_b"), "_piv": (3, INT)}, matrix("_x")),
    "getrf_nopivot": Case(GetrfNoPivot, "pure", ["__lu_k", "__lu_i", "__lu_j"], matrix("_x"), matrix("_x")),
    "getri": on_device(
        Getri,
        "cuSolverDn",
        ["__i0", "__i1"],
        {**matrix("_xin"), "_ipiv": (3, INT)},
        {**matrix("_xout"), "_res": (1, INT)},
    ),
    "triangular_solve": Case(
        TriangularSolve,
        "OpenBLAS",
        ["__r", "__c"],
        {"_a": (P, P, F64), "_b": (P, P, F64)},
        {"_x": (P, P, F64)},
        packed=True,
    ),
    "triangular_solve_pure": Case(TriangularSolve, "pure", ["r", "c"], matrix("_a", "_b"), matrix("_x")),
    "fft_pure": Case(FFT, "pure", ["__c0", "__i0", "__i1", "__n", "__m"], {"_inp": (3, 4, Z)}, {"_out": (3, 4, Z)}),
    "fft_slices": Case(lambda n: FFT(n, axes=[1]), "FFTW3", ["__b0"], {"_inp": (2, 3, 4, Z)}, {"_out": (2, 3, 4, Z)}),
    "fft_real_input": Case(
        lambda n: scaled(FFT, input_real=True)(n), "FFTW3", ["__i0", "__i1"], {"_inp": (3, 4, Z)}, {"_out": (3, 4, Z)}
    ),
    # Sorts, scans and searches
    "sort": Case(lambda n: Sort(n, axis=1), "CPU", ["__s0", "__k", "__n"], {"_keys_in": MAT}, {"_out": MAT}),
    "argsort": Case(
        lambda n: Sort(n, axis=1, argsort=True), "CPU", ["a", "b"], {"_keys_in": MAT}, {"_out": (3, 4, dace.int64)}
    ),
    "integer_sort": Case(
        lambda n: IntegerSort(n, axis=1),
        "CPU",
        ["__s0", "__k", "__n"],
        {"_keys_in": (3, 4, INT)},
        {"_keys_out": (3, 4, INT)},
    ),
    "scatter_check": Case(
        ScatterConflictCheck, "pure", ["conflict_i"], {"_idx_in": (4, INT)}, {"_count_out": (1, dace.int64)}
    ),
    "scatter_check_in_kernel": in_kernel(
        ScatterConflictCheck,
        "pure",
        ["conflict_i", "conflict_j"],
        {"_idx_in": (4, INT)},
        {"_count_out": (1, dace.int64)},
    ),
    "scan": Case(Scan, "pure", ["scan_k"], *SCAN),
    "scan_strided": Case(scaled(Scan, stride=2), "pure", ["scan_r", "scan_k"], *SCAN),
    "scan_block": in_kernel(Scan, BLOCK, ["__lane"], *SCAN),
    "scan_chains": Case(
        lambda n: Scan(n, chains=2),
        "CPU",
        ["__n"],
        {"_scan_in": (P, F64), "_scan_in_1": (P, F64)},
        {"_scan_out": (P, F64), "_scan_out_1": (P, F64)},
        packed=True,
    ),
    "scan_moebius": Case(
        seeded(ScanOp.MOEBIUS),
        "pure",
        ["scan_k"],
        {"_scan_in": VEC, "_scan_coef": VEC, "_scan_coef2": VEC, "_scan_den": VEC, "_scan_init": (1, F64)},
        {"_scan_out": VEC},
    ),
    "scan_linear2": Case(
        seeded(ScanOp.LINEAR2),
        "pure",
        ["scan_k"],
        {"_scan_in": VEC, "_scan_coef": VEC, "_scan_coef2": VEC, "_scan_init": (2, F64)},
        {"_scan_out": VEC},
    ),
    "scan_one_element": on_device(Scan, "CUDA", ["scan_one"], {"_scan_in": (1, F64)}, {"_scan_out": (1, F64)}),
    "state_scan": Case(
        automaton,
        "CPU",
        ["__c", "__j", "__r", "__lo", "__hi", "__pos", "__rec", "__changed", "__unit"],
        {"table": (3, dace.int64), "_init": (1, dace.int64)},
        {"_out": (f"{P} + 5", dace.int64)},
        packed=True,
    ),
    "arg_reduce": Case(ArgReduce, "pure", ["argreduce_k"], {"_in": VEC}, {"_out_val": (1, F64), "_out_idx": (1, INT)}),
    "arg_reduce_cpu": Case(
        ArgReduce, "CPU", ["__i"], {"_in": (P, F64)}, {"_out_val": (1, F64), "_out_idx": (1, INT)}, packed=True
    ),
    "find_first": Case(lambda n: search(n), "pure", ["__i"], {"_x": (8, F64)}, {"_out_idx": (1, dace.int64)}),
    "find_first_cpu": Case(lambda n: search(n), "CPU", ["__i"], {"_x": (8, F64)}, {"_out_idx": (1, dace.int64)}),
    "find_first_block": in_kernel(lambda n: search(n), BLOCK, ["__i"], {"_x": (8, F64)}, {"_out_idx": (1, dace.int64)}),
    # Copies, fills and reductions
    "any_sequential": Case(AnyNode, "sequential", ["i"], {"_mask": VEC}, {"_out": (1, dace.bool_)}),
    "merge": Case(
        MergeLibraryNode, "pure", ["__i0", "__i1"], {"_mrg_t": MAT, "_mrg_f": MAT, "_mrg_mask": MAT}, {"_mrg_out": MAT}
    ),
    "merge_block": in_kernel(
        MergeLibraryNode, BLOCK, ["__lane"], {"_mrg_t": MAT, "_mrg_f": MAT, "_mrg_mask": MAT}, {"_mrg_out": MAT}
    ),
    "broadcast_block": in_kernel(lambda n: Broadcast(n, dim=None), BLOCK, ["__lane"], {"_src": VEC}, {"_dst": MAT}),
    "cshift_block": in_kernel(lambda n: CShift(n, dim=2, shift=1), BLOCK, ["__lane"], {"_x": MAT}, {"_out": MAT}),
    "symmetrize": Case(
        lambda n: Symmetrize(n, row_hi="3", col_hi="3"), "pure", ["__i", "__j"], matrix("_in"), matrix("_out")
    ),
    "symmetrize_box": Case(
        lambda n: Symmetrize(n, row_hi="3", col_hi="3"), "bounding_box", ["__i", "__jj"], matrix("_in"), matrix("_out")
    ),
    "fill_block": in_kernel(
        FillLibraryNode, BLOCK, ["__i0", "__i1", "__lane"], {}, {FillLibraryNode.OUTPUT_CONNECTOR_NAME: MAT}
    ),
    "copy_block": in_kernel(
        CopyLibraryNode,
        BLOCK,
        ["__lane"],
        {CopyLibraryNode.INPUT_CONNECTOR_NAME: MAT},
        {CopyLibraryNode.OUTPUT_CONNECTOR_NAME: MAT},
    ),
    "copy_reshaped": Case(
        CopyLibraryNode,
        "MappedTasklet",
        ["__b_i"],
        {CopyLibraryNode.INPUT_CONNECTOR_NAME: (P, 4, F64)},
        {CopyLibraryNode.OUTPUT_CONNECTOR_NAME: (f"4*{P}", F64)},
        packed=True,
    ),
    "copy_rows": on_device(
        CopyLibraryNode,
        "MemcpyCUDANDStrided",
        ["__cpy_i0"],
        {CopyLibraryNode.INPUT_CONNECTOR_NAME: (2, 3, 4, 5, F64)},
        {CopyLibraryNode.OUTPUT_CONNECTOR_NAME: (2, 3, 4, 5, F64)},
        rows=True,
    ),
    "copy_staged": on_device(
        CopyLibraryNode,
        "MemcpyCUDAStaged",
        ["__cpy_i0", "__cpy_i1"],
        {CopyLibraryNode.INPUT_CONNECTOR_NAME: MAT},
        {CopyLibraryNode.OUTPUT_CONNECTOR_NAME: MAT},
        stored={CopyLibraryNode.INPUT_CONNECTOR_NAME: dace.StorageType.CPU_Heap},
    ),
    "copy_collective": in_kernel(
        CopyLibraryNode,
        "SharedMemoryCollective",
        ["__cpy_o0"],
        {CopyLibraryNode.INPUT_CONNECTOR_NAME: (2, 3, 4, 5, F64)},
        {CopyLibraryNode.OUTPUT_CONNECTOR_NAME: (2, 3, 4, 5, F64)},
        stored={CopyLibraryNode.OUTPUT_CONNECTOR_NAME: dace.StorageType.GPU_Shared},
    ),
    "cshift": Case(lambda n: CShift(n, dim=2, shift=1), "pure", ["__i0", "__i1"], {"_x": MAT}, {"_out": MAT}),
    "reduce_contiguous": on_device(
        lambda n: Reduce(n, SUM, axes=[1], identity=0),
        "GPUAuto",
        ["_o0", "_i0", "tid"],
        {"_in": (P, P, F64)},
        {"_out": (P, F64)},
        packed=True,
    ),
    "reduce_strided": on_device(
        lambda n: Reduce(n, SUM, axes=[0], identity=0),
        "GPUAuto",
        ["_g", "_b", "_b0", "_b1", "_bb"],
        {"_in": (P, P, F64)},
        {"_out": (P, F64)},
        packed=True,
    ),
}


def search(name: str) -> FindFirst:
    """The first ``i`` below ``P + 3`` with a positive ``_x[i]``."""
    node = FindFirst(name, predicate="_x[__i] > 0", begin=0, end=dace.symbolic.pystr_to_symbolic(f"{P} + 3"))
    node.add_in_connector("_x")
    return node


def expanded(name: str, param: str) -> dace.SDFG:
    """The expansion of the node of the case ``name`` in a map over ``param``."""
    case = CASES[name]
    outer, inner = dace.SDFG(f"{name}_in_{param}"), dace.SDFG("body")
    inner.add_symbol(param, dace.int64)
    body, state = inner.add_state(), outer.add_state()
    node = case.make(name)
    inside = {P: dace.symbolic.symbol(param)}
    for prop, value in node.properties():
        if dace.symbolic.issymbolic(value) and P in map(str, value.free_symbols):
            setattr(node, prop.attr_name, dace.symbolic.pystr_to_symbolic(re.sub(rf"\b{P}\b", param, str(value))))
    body.add_node(node)
    for conn in (*case.inputs, *case.outputs):
        *extents, dtype = case.inputs.get(conn, case.outputs.get(conn))
        shape = [dace.symbolic.pystr_to_symbolic(str(extent)).subs(inside) for extent in extents]
        storage = case.stored.get(conn, case.storage)
        if case.packed:
            inner.add_array(conn[1:] + "_data", shape, dtype, storage)
        else:
            # Every (param + 1)-th element, as a view: only a view has strides of its own
            strides = [dace.symbolic.pystr_to_symbolic(f"{param} + 1")] * len(shape)
            for dim in range(len(shape)):
                for extent in shape[dim + 1 :]:
                    strides[dim] = strides[dim] * extent
            if case.rows:
                strides[-1] = 1
            if conn[1:] + "_data" not in inner.arrays:
                inner.add_array(conn[1:] + "_data", [1000], dtype, storage)
                inner.add_view(conn[1:] + "_every", shape, dtype, storage, strides=strides)
    ends = {"_in": "in", "_out": "in"} if isinstance(node, Symmetrize) else {}
    for conn, incoming in [*((c, True) for c in case.inputs), *((c, False) for c in case.outputs)]:
        data = ends.get(conn, conn[1:]) + "_data"
        access, moved = body.add_access(data), data
        if not case.packed:
            moved = data.removesuffix("_data") + "_every"
            view = body.add_access(moved)
            whole = dace.Memlet.from_array(data, inner.arrays[data])
            if incoming:
                body.add_edge(access, None, view, "views", whole)
            else:
                body.add_edge(view, "views", access, None, whole)
            access = view
        memlet = dace.Memlet.from_array(moved, inner.arrays[moved])
        body.add_edge(*((access, None, node, conn) if incoming else (node, conn, access, None)), memlet)
    used = {n.data for n in body.data_nodes() if n.data.endswith("_data")}
    for data in sorted(set(inner.arrays) - used - {u.removesuffix("_data") + "_every" for u in used}):
        inner.remove_data(data)
    entry, exit_ = state.add_map("around", {param: "1:4"}, schedule=case.around)
    read = {n.data for n in body.source_nodes() if isinstance(n, nodes.AccessNode)}
    written = {n.data for n in body.sink_nodes() if isinstance(n, nodes.AccessNode)}
    for data in sorted(used):
        outer.add_array(data, [1000], inner.arrays[data].dtype, inner.arrays[data].storage)
    nested = state.add_nested_sdfg(inner, dict.fromkeys(sorted(read)), dict.fromkeys(sorted(written)), {param: param})
    for data in sorted(read):
        memlet = dace.Memlet.from_array(data, outer.arrays[data])
        state.add_memlet_path(state.add_read(data), entry, nested, dst_conn=data, memlet=memlet)
    if not read:
        state.add_nedge(entry, nested, dace.Memlet())
    for data in sorted(written):
        memlet = dace.Memlet.from_array(data, outer.arrays[data])
        state.add_memlet_path(nested, exit_, state.add_write(data), src_conn=data, memlet=memlet)
    if name == "gemm_promoted":
        # The operands are promoted before the expansion runs, into the state of the node
        node.expand(body, case.implementation)
        return inner
    # Not through ``expand``: it renames some of the clashing parameters after the fact, where they are mixed already
    result = node.implementations[case.implementation].expansion(node, body, inner)
    if isinstance(result, dace.SDFG):
        return result
    tasklet = dace.SDFG("tasklet")
    tasklet.add_state().add_node(result)
    return tasklet


def binders(sdfg: dace.SDFG, name: str) -> list[str]:
    """The maps, loops, interstate edges and C++ declarations in ``sdfg`` that bind ``name``."""
    declared = re.compile(rf"\b(?:int|long|int64_t|size_t|auto)\s+(?:{name}\b|[^;]*,\s*{name}\s*=(?!=))")
    found = []
    for node, parent in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry) and name in node.map.params:
            found.append(f"map {node.label}")
        elif isinstance(node, nodes.Tasklet) and declared.search(node.code.as_string):
            found.append(f"tasklet {node.label}")
    for graph in sdfg.all_sdfgs_recursive():
        for region in graph.all_control_flow_regions():
            if getattr(region, "loop_variable", None) == name:
                found.append(f"loop {region.label}")
            found += [f"edge {edge.src}" for edge in region.edges() if name in edge.data.assignments]
    return found


@pytest.mark.parametrize("case, param", [(case, param) for case, spec in CASES.items() for param in spec.params])
def test_an_expansion_does_not_bind_the_name_of_the_parameter_around_it(case, param):
    """No scope of the expansion takes the name of the parameter of the map around the node."""
    assert binders(expanded(case, param), param) == []


# Reproducer: the lane bounds of a tile at the end of a map over ``k`` read ``N - k``, where ``k`` was the summed lane
@pytest.mark.parametrize("param", ["i", "j", "k"])
def test_a_tile_product_does_not_bind_the_name_its_lane_bounds_read(param):
    """The loops of the tile product do not take the name of the parameter in its lane bounds."""
    sdfg = dace.SDFG("tiles")
    state = sdfg.add_state()
    node = TileMMA("mma", widths=(4, 4, 4), alpha=1, beta=0)
    for conn in ("_a", "_b"):
        sdfg.add_array(conn[1:], [4, 4], F64)
        state.add_edge(state.add_read(conn[1:]), None, node, conn, dace.Memlet(f"{conn[1:]}[0:4, 0:4]"))
    sdfg.add_array("c", [4, 4], F64)
    state.add_edge(node, "_c", state.add_write("c"), None, dace.Memlet("c[0:4, 0:4]"))
    bounds = LaneBounds((4, 4, 4), (f"N - {param}",) * 3)
    body = dace.SDFG("body")
    body.add_state().add_node(node.pure_tasklet(state, sdfg, TileLowering(bounds=bounds)))
    assert binders(body, param) == []


@pytest.mark.parametrize("param", ["_gear_i", "_gear_w"])
def test_a_gearbox_does_not_bind_the_name_in_its_size(param):
    """The maps of the gearbox do not take the name of the parameter in its size."""
    sdfg = dace.SDFG("gears")
    sdfg.add_symbol(param, dace.int64)
    sdfg.add_stream("narrow", dace.vector(dace.float32, 2), transient=True)
    sdfg.add_stream("wide", dace.vector(dace.float32, 4), transient=True)
    state = sdfg.add_state()
    node = Gearbox(dace.symbolic.pystr_to_symbolic(f"{param} + 1"), name="gear")
    state.add_edge(state.add_read("narrow"), None, node, "from_memory", dace.Memlet("narrow[0]", volume=2))
    state.add_edge(node, "to_kernel", state.add_write("wide"), None, dace.Memlet("wide[0]", volume=1))
    node.add_in_connector("from_memory")
    node.add_out_connector("to_kernel")
    node.expand(state, "pure")
    assert binders(sdfg, param) == []


def test_a_stencil_does_not_bind_the_name_in_its_extents():
    """The map of the stencil does not take the name of the parameter in its extents."""
    sdfg = dace.SDFG("stencils")
    sdfg.add_symbol("_i0", dace.int64)
    for name in ("a", "b"):
        sdfg.add_array(name, ["_i0 + 4"], F64)
    state = sdfg.add_state()
    node = Stencil("stencil", code="b[0] = a[-1] + a[1]", inputs={"a"}, outputs={"b"})
    state.add_edge(state.add_read("a"), None, node, "a", dace.Memlet("a[0:_i0 + 4]"))
    state.add_edge(node, "b", state.add_write("b"), None, dace.Memlet("b[0:_i0 + 4]"))
    node.expand(state, "pure")
    assert binders(sdfg, "_i0") == []


if __name__ == "__main__":
    for case, spec in CASES.items():
        for param in spec.params:
            test_an_expansion_does_not_bind_the_name_of_the_parameter_around_it(case, param)
    for param in ("i", "j", "k"):
        test_a_tile_product_does_not_bind_the_name_its_lane_bounds_read(param)
    for param in ("_gear_i", "_gear_w"):
        test_a_gearbox_does_not_bind_the_name_in_its_size(param)
    test_a_stencil_does_not_bind_the_name_in_its_extents()
