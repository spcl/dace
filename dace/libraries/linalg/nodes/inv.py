# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy

import numpy as np

import dace
import dace.library
import dace.properties
import dace.sdfg.nodes
from dace import Memlet
from dace.libraries.blas import environments as blas_environments
from dace.libraries.blas.blas_helpers import data_in_edges, data_out_edges, stepped_strides
from dace.libraries.lapack import block as lapack_block
from dace.libraries.lapack import environments
from dace.libraries.lapack.block import BLOCK_LAPACK, ExpandLapackBlock
from dace.libraries.lapack.nodes import Getrf, Getri, Getrs
from dace.libraries.linalg.nodes.solve import gesv_core_program, restride
from dace.libraries.standard.helper import (
    GPU_RESIDENT_STORAGES,
    add_info_status,
    call_scratch_lifetime,
    free_parameters,
    host_accessible_info_storage,
    scratch_storage,
)
from dace.libraries.standard.nodes.fill import node as fill
from dace.transformation.transformation import ExpandTransformation


def input_operand_storage(node, parent_state, parent_sdfg):
    """Storage of the ``_ain`` operand, used to place the host-checkable ``devInfo`` scalar."""
    for e in parent_state.in_edges(node):
        if e.dst_conn == "_ain":
            return parent_sdfg.arrays[e.data.data].storage
    return dace.StorageType.Default


def _make_sdfg(node, parent_state, parent_sdfg, implementation):

    arr_desc = node.validate(parent_sdfg, parent_state)
    if node.overwrite:
        in_shape, in_dtype, in_strides, n = arr_desc
    else:
        (in_shape, in_dtype, in_strides, out_shape, out_dtype, out_strides, n) = arr_desc
    dtype = in_dtype
    # cuSOLVER writes ``devInfo`` through a raw pointer; the host-checkable status scalar must live in
    # host-accessible (pinned) memory when the operand is GPU-resident.
    info_storage = host_accessible_info_storage(input_operand_storage(node, parent_state, parent_sdfg))

    sdfg = dace.SDFG(f"{node.label}_sdfg")

    a_arr = sdfg.add_array("_ain", in_shape, dtype=in_dtype, strides=in_strides)
    if not node.overwrite:
        ain_arr = a_arr
        a_arr = sdfg.add_array("_aout", out_shape, dtype=out_dtype, strides=out_strides)
    lifetime = call_scratch_lifetime(node, parent_state, parent_sdfg, n)
    ipiv_arr = sdfg.add_array(
        "_pivots",
        [n],
        dtype=dace.int32,
        transient=True,
        storage=scratch_storage(dace.StorageType.Default, lifetime),
        lifetime=lifetime,
    )
    info_arr = add_info_status(sdfg, info_storage, lifetime, implementation)

    state = sdfg.add_state(f"{node.label}_state")

    getrf_node = Getrf("getrf")
    getrf_node.implementation = implementation
    getri_node = Getri("getri")
    getri_node.implementation = implementation

    if node.overwrite:
        ain = state.add_read("_ain")
        ainout = state.add_access("_ain")
        aout = state.add_write("_ain")
    else:
        a = state.add_read("_ain")
        ain = state.add_read("_aout")
        ainout = state.add_access("_aout")
        aout = state.add_write("_aout")
        state.add_nedge(a, ain, Memlet.from_array(*ain_arr))

    ipiv = state.add_access("_pivots")
    info1 = state.add_write("_info")
    info2 = state.add_write("_info")

    state.add_memlet_path(ain, getrf_node, dst_conn="_xin", memlet=Memlet.from_array(*a_arr))
    state.add_memlet_path(getrf_node, info1, src_conn="_res", memlet=Memlet.from_array(*info_arr))
    state.add_memlet_path(getrf_node, ipiv, src_conn="_ipiv", memlet=Memlet.from_array(*ipiv_arr))
    state.add_memlet_path(getrf_node, ainout, src_conn="_xout", memlet=Memlet.from_array(*a_arr))
    state.add_memlet_path(ainout, getri_node, dst_conn="_xin", memlet=Memlet.from_array(*a_arr))
    state.add_memlet_path(ipiv, getri_node, dst_conn="_ipiv", memlet=Memlet.from_array(*ipiv_arr))
    state.add_memlet_path(getri_node, info2, src_conn="_res", memlet=Memlet.from_array(*info_arr))
    state.add_memlet_path(getri_node, aout, src_conn="_xout", memlet=Memlet.from_array(*a_arr))

    return sdfg


def _make_sdfg_getrs(node, parent_state, parent_sdfg, implementation):

    arr_desc = node.validate(parent_sdfg, parent_state)
    if node.overwrite:
        in_shape, in_dtype, in_strides, n = arr_desc
    else:
        (in_shape, in_dtype, in_strides, out_shape, out_dtype, out_strides, n) = arr_desc
    dtype = in_dtype
    # cuSOLVER writes ``devInfo`` through a raw pointer; the host-checkable status scalar must live in
    # host-accessible (pinned) memory when the operand is GPU-resident.
    operand_storage = input_operand_storage(node, parent_state, parent_sdfg)
    info_storage = host_accessible_info_storage(operand_storage)

    sdfg = dace.SDFG(f"{node.label}_sdfg")

    a_arr = sdfg.add_array("_ain", in_shape, dtype=in_dtype, strides=in_strides)
    lifetime = call_scratch_lifetime(node, parent_state, parent_sdfg, n)
    if not node.overwrite:
        ain_arr = a_arr
        a_arr = sdfg.add_array(
            "_ainout",
            [n, n],
            dtype=in_dtype,
            transient=True,
            storage=scratch_storage(operand_storage, lifetime),
            lifetime=lifetime,
        )
        b_arr = sdfg.add_array("_aout", out_shape, dtype=out_dtype, strides=out_strides)
    else:
        b_arr = sdfg.add_array(
            "_b",
            [n, n],
            dtype=dtype,
            transient=True,
            storage=scratch_storage(operand_storage, lifetime),
            lifetime=lifetime,
        )
    ipiv_arr = sdfg.add_array(
        "_pivots",
        [n],
        dtype=dace.int32,
        transient=True,
        storage=scratch_storage(operand_storage, lifetime),
        lifetime=lifetime,
    )
    info_arr = add_info_status(sdfg, info_storage, lifetime, implementation)

    state = sdfg.add_state(f"{node.label}_state")

    getrf_node = Getrf("getrf")
    getrf_node.implementation = implementation
    getrs_node = Getrs("getrs")
    getrs_node.implementation = implementation

    if node.overwrite:
        ain = state.add_read("_ain")
        ainout = state.add_access("_ain")
        aout = state.add_write("_ain")
        bin_name = "_b"
        bout = state.add_write("_b")
        state.add_nedge(bout, aout, Memlet.from_array(*a_arr))
    else:
        a = state.add_read("_ain")
        ain = state.add_read("_ainout")
        ainout = state.add_access("_ainout")
        # aout = state.add_write('_aout')
        state.add_nedge(a, ain, Memlet.from_array(*ain_arr))
        bin_name = "_aout"
        bout = state.add_access("_aout")

    # The identity: a zero fill, then ones on the diagonal
    zero = sdfg.add_state_before(state, f"{node.label}_zero")
    zero_fill = fill.FillLibraryNode(f"{node.label}_zero", value=0)
    zero.add_edge(
        zero_fill,
        fill.FillLibraryNode.OUTPUT_CONNECTOR_NAME,
        zero.add_write(bin_name),
        None,
        Memlet.from_array(bin_name, sdfg.arrays[bin_name]),
    )
    # Over device storage the diagonal map is a kernel: a host map over GPU_Global memory is invalid (quatrex_rgf)
    eye_schedule = (
        dace.dtypes.ScheduleType.GPU_Device
        if operand_storage in GPU_RESIDENT_STORAGES
        else dace.dtypes.ScheduleType.Default
    )
    (i,) = free_parameters(["__i"], sdfg.arrays.values())
    _, _, mx = state.add_mapped_tasklet(
        "_eye_",
        {i: f"0:{n}"},
        {},
        "_out = 1",
        dict(_out=Memlet.simple(bin_name, f"{i}, {i}")),
        schedule=eye_schedule,
        external_edges=True,
    )
    bin = state.out_edges(mx)[0].dst

    ipiv = state.add_access("_pivots")
    info1 = state.add_write("_info")
    info2 = state.add_write("_info")

    state.add_memlet_path(ain, getrf_node, dst_conn="_xin", memlet=Memlet.from_array(*a_arr))
    state.add_memlet_path(getrf_node, info1, src_conn="_res", memlet=Memlet.from_array(*info_arr))
    state.add_memlet_path(getrf_node, ipiv, src_conn="_ipiv", memlet=Memlet.from_array(*ipiv_arr))
    state.add_memlet_path(getrf_node, ainout, src_conn="_xout", memlet=Memlet.from_array(*a_arr))
    state.add_memlet_path(ainout, getrs_node, dst_conn="_a", memlet=Memlet.from_array(*a_arr))
    state.add_memlet_path(bin, getrs_node, dst_conn="_rhs_in", memlet=Memlet.from_array(*b_arr))
    state.add_memlet_path(ipiv, getrs_node, dst_conn="_ipiv", memlet=Memlet.from_array(*ipiv_arr))
    state.add_memlet_path(getrs_node, info2, src_conn="_res", memlet=Memlet.from_array(*info_arr))
    state.add_memlet_path(getrs_node, bout, src_conn="_rhs_out", memlet=Memlet.from_array(*b_arr))

    return sdfg


@dace.library.expansion
class ExpandInvPure(ExpandTransformation):
    """``A^-1`` as loops and tasklets, with no library behind it.

    The same elimination the pure ``Solve`` runs, against the identity: inverting is solving with
    ``n`` right-hand sides. Correct rather than fast, and an explicit inverse is rarely what a
    numerical program wants in the first place -- it exists so a program that already asks for one
    can be rendered.
    """

    environments = []

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        if node.overwrite:
            raise NotImplementedError(
                "pure linalg.inv does not implement overwrite; the elimination needs the "
                "original matrix while it builds the inverse."
            )
        (shape_ain, dtype, strides_ain, shape_aout, _, strides_aout, n) = node.validate(parent_sdfg, parent_state)

        gesv_core = gesv_core_program(dtype, n, n)

        @dace.program
        def inv_pure(_ain: dtype[n, n], _aout: dtype[n, n]):
            work = dace.define_local([n, n], dtype)
            work[:] = _ain
            columns = dace.define_local([n, n], dtype)
            columns[:] = 0
            for i in dace.map[0:n]:
                columns[i, i] = 1
            gesv_core(work, columns)
            _aout[:] = columns

        nsdfg = inv_pure.to_sdfg(simplify=True)
        restride(nsdfg, (("_ain", shape_ain, strides_ain), ("_aout", shape_aout, strides_aout)), dtype)
        return nsdfg


@dace.library.expansion
class ExpandInvOpenBLAS(ExpandTransformation):
    environments = [blas_environments.openblas.OpenBLAS]

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        if node.use_getri:
            return _make_sdfg(node, parent_state, parent_sdfg, "OpenBLAS")
        else:
            return _make_sdfg_getrs(node, parent_state, parent_sdfg, "OpenBLAS")


@dace.library.expansion
class ExpandInvMKL(ExpandTransformation):
    environments = [blas_environments.intel_mkl.IntelMKL]

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        if node.use_getri:
            return _make_sdfg(node, parent_state, parent_sdfg, "MKL")
        else:
            return _make_sdfg_getrs(node, parent_state, parent_sdfg, "MKL")


@dace.library.expansion
class ExpandInvCuSolverDn(ExpandTransformation):
    environments = [environments.cusolverdn.cuSolverDn]

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        return _make_sdfg_getrs(node, parent_state, parent_sdfg, "cuSolverDn")


@dace.library.expansion
class ExpandInvHipSolverDn(ExpandTransformation):
    environments = [environments.hipsolverdn.hipSolverDn]

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        return _make_sdfg_getrs(node, parent_state, parent_sdfg, "hipSolverDn")


@dace.library.expansion
class ExpandInvBlock(ExpandLapackBlock):
    """In-kernel inverse by one thread block: ``block_lapack::getrf`` then ``getri`` on the output, the pivots in
    shared memory."""

    matrix = "_ain"
    inverts = True

    @classmethod
    def scratch_bytes(cls, node, ops, n):
        return 4 * n

    @classmethod
    def body(cls, node, ops, uid):
        n = lapack_block.order(ops, "_ain")
        pivots = f"__inv_pivots_{uid}"
        return (
            lapack_block.scratch_code("int", pivots, int(ops["_ain"].shape[0]))
            + lapack_block.copy_code(ops, "_ain", "_aout")
            + f"dace::block_lapack::getrf({lapack_block.mat(ops, '_aout')}, {n}, {n}, {pivots}, 1L);\n"
            + f"dace::block_lapack::getri({lapack_block.mat(ops, '_aout')}, {n}, {pivots}, 1L);\n"
        )


@dace.library.node
class Inv(dace.sdfg.nodes.LibraryNode):
    operand_subsets = "squeeze"
    # Global properties
    implementations = {
        "pure": ExpandInvPure,
        "OpenBLAS": ExpandInvOpenBLAS,
        "MKL": ExpandInvMKL,
        "cuSolverDn": ExpandInvCuSolverDn,
        "hipSolverDn": ExpandInvHipSolverDn,
        BLOCK_LAPACK: ExpandInvBlock,
    }
    default_implementation = None

    overwrite = dace.properties.Property(dtype=bool, default=False, category="Semantics")
    use_getri = dace.properties.Property(dtype=bool, default=True, category="Code Generation")

    # Object fields
    def __init__(self, name, overwrite_a=False, use_getri=True, *args, **kwargs):
        super().__init__(name, *args, inputs={"_ain"}, outputs={"_aout"}, **kwargs)
        self.overwrite = overwrite_a
        self.use_getri = use_getri

    def validate(self, sdfg, state):
        """
        :return: A four-tuple (ain, aout, ipiv, info) of the three data
                 descriptors in the parent SDFG.
        """

        in_edges = data_in_edges(self, state)
        if len(in_edges) != 1:
            raise ValueError("Expected exactly one input to inv")
        in_memlet = in_edges[0].data
        out_edges = data_out_edges(self, state)
        if len(out_edges) != 1:
            raise ValueError("Expected exactly one output from inv")
        out_memlet = out_edges[0].data

        # Squeeze input memlets
        squeezed1 = copy.deepcopy(in_memlet.subset)
        dims1 = squeezed1.squeeze()
        # Squeeze output memlets
        squeezed2 = copy.deepcopy(out_memlet.subset)
        dims2 = squeezed2.squeeze()

        desc_ain, desc_aout = (
            None,
            None,
        )
        for e in state.in_edges(self):
            if e.dst_conn == "_ain":
                desc_ain = sdfg.arrays[e.data.data]
        for e in state.out_edges(self):
            if e.src_conn == "_aout":
                desc_aout = sdfg.arrays[e.data.data]

        if desc_ain.dtype.base_type != desc_aout.dtype.base_type:
            raise ValueError("Basetype of input and output must be equal!")

        if len(squeezed1.size()) != 2 or len(squeezed2.size()) != 2:
            raise ValueError("linalg.inv only supported on matrices")

        shape1 = squeezed1.size()
        shape2 = squeezed2.size()
        if shape1[0] != shape1[1]:
            raise ValueError("linalg.inv only supported on square matrices")
        if not np.array_equal(shape1, shape2):
            raise ValueError("Squeezed shape of input and output must be the same")

        strides1 = [stepped_strides(desc_ain, in_memlet.subset)[d] for d in dims1]
        strides2 = [stepped_strides(desc_aout, out_memlet.subset)[d] for d in dims2]
        if strides2[-1] != 1:
            raise ValueError("Matrices with column strides greater than 1 are unsupported")

        if self.overwrite and desc_ain is not desc_aout:
            raise ValueError("Overwrite enabled but output is different than input")
        if not self.overwrite and desc_ain is desc_aout:
            raise ValueError("Overwrite disabled but output is same as input")

        if self.overwrite:
            return shape1, desc_ain.dtype, strides1, shape1[0]
        else:
            return (shape1, desc_ain.dtype, strides1, shape2, desc_aout.dtype, strides2, shape1[0])
