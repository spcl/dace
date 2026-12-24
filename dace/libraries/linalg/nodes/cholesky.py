# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy
import math

import numpy as np

import dace.library
import dace.properties
import dace.sdfg.nodes
from dace import Memlet, dtypes
from dace.codegen import common
from dace.libraries import hip_dialect
from dace.libraries.blas import blas_helpers
from dace.libraries.blas import environments as blas_environments
from dace.libraries.lapack import Potrf, environments
from dace.libraries.lapack import block as lapack_block
from dace.libraries.lapack.block import BLOCK_LAPACK, ExpandLapackBlock
from dace.libraries.linalg.nodes.solve import restride
from dace.libraries.linalg.nodes.transpose import Transpose
from dace.libraries.standard.helper import (
    GPU_RESIDENT_STORAGES,
    add_info_status,
    call_scratch_lifetime,
    free_parameters,
    scratch_storage,
)
from dace.transformation.transformation import ExpandTransformation

#: The vendor GPU solvers. The branches below are about whether the factorization runs ON THE
#: DEVICE -- which decides the column-major transposes and the device-side info code -- and not
#: about which vendor it is, so a second backend must not need a second branch.
GPU_SOLVERS = tuple(hip_dialect.GPU_SOLVER_BLAS)

#: The vendor BLAS that goes with each, for the transposes staged around the factorization. Naming
#: a cuBLAS transpose inside a hipSOLVER graph selects an expansion whose environment is not
#: installed, and every one of them silently drops to the serial loop.
SOLVER_BLAS = hip_dialect.GPU_SOLVER_BLAS


def matrix_view(desc: dace.data.Array, subset: dace.subsets.Range, shape: list, dims: list) -> dace.data.Array:
    """``desc`` cut to the matrix ``subset`` selects: ``shape``, and the strides the subset walks the kept ``dims`` by."""
    strides = blas_helpers.stepped_strides(desc, subset)
    view = copy.deepcopy(desc)
    view.set_shape(shape, strides=[strides[d] for d in dims])
    return view


def device_solver_implementation(node, state, connector):
    """The vendor GPU solver for ``node`` when its ``connector`` operand is GPU-resident, else ``None``.

    A storage-aware pick for a node expanded with no implementation set: without it
    ``apply_gpu_transformations + expand_library_nodes`` lands on the library default (OpenBLAS)
    for a device matrix, whose host call then reads ``GPU_Global`` memory. WHICH device solver
    follows the configured backend -- cuSolverDn on an AMD node names an environment that is not
    installed.
    """
    in_edges = [e for e in state.in_edges(node) if e.dst_conn == connector]
    if in_edges:
        outer = state.memlet_path(in_edges[0])[0].src
        if (
            isinstance(outer, dace.sdfg.nodes.AccessNode)
            and state.sdfg.arrays[outer.data].storage == dtypes.StorageType.GPU_Global
        ):
            return "hipSolverDn" if common.get_gpu_backend() == "hip" else "cuSolverDn"
    return None


def _make_sdfg(node, parent_state, parent_sdfg, implementation):

    inp_desc, inp_shape, out_desc, out_shape = node.validate(parent_sdfg, parent_state)
    dtype = inp_desc.dtype
    storage = inp_desc.storage

    sdfg = dace.SDFG(f"{node.label}_sdfg")

    ain_arr = sdfg.add_array("_a", inp_shape, dtype=dtype, strides=inp_desc.strides)
    bout_arr = sdfg.add_array("_b", out_shape, dtype=dtype, strides=out_desc.strides)
    lifetime = call_scratch_lifetime(node, parent_state, parent_sdfg, *inp_shape)
    info_arr = add_info_status(sdfg, storage, lifetime, implementation)
    if implementation in GPU_SOLVERS:
        info_host_arr = sdfg.add_array(
            "_info_host",
            [1],
            dtype=dace.int32,
            transient=True,
            storage=scratch_storage(dtypes.StorageType.CPU_Heap, lifetime),
            lifetime=lifetime,
        )
        binout_arr = sdfg.add_array(
            "_bt", inp_shape, dtype=dtype, transient=True, storage=scratch_storage(storage, lifetime), lifetime=lifetime
        )
    else:
        binout_arr = bout_arr

    state = sdfg.add_state(f"{node.label}_state")

    potrf_node = Potrf("potrf", lower=node.lower)
    potrf_node.implementation = implementation

    ain = state.add_read("_a")
    info = state.add_access("_info")
    if implementation in GPU_SOLVERS:
        binout1 = state.add_access("_bt")
        binout2 = state.add_access("_bt")
        transpose_ain = Transpose("AT", dtype=dtype)
        transpose_ain.implementation = SOLVER_BLAS[implementation]
        state.add_edge(ain, None, transpose_ain, "_inp", Memlet.from_array(*ain_arr))
        state.add_edge(transpose_ain, "_out", binout1, None, Memlet.from_array(*binout_arr))
        transpose_out = Transpose("BT", dtype=dtype)
        transpose_out.implementation = SOLVER_BLAS[implementation]
        state.add_edge(binout2, None, transpose_out, "_inp", Memlet.from_array(*binout_arr))
        state.add_edge(transpose_out, "_out", state.add_write("_b"), None, Memlet.from_array(*bout_arr))
    else:
        binout1 = state.add_access("_b")
        binout2 = state.add_access("_b")
        state.add_nedge(ain, binout1, Memlet.from_array(*ain_arr))

    # POTRF leaves the other triangle as it was: a map over that strict triangle writes its zeros. Over device
    # memory the map is a kernel: host code writing GPU_Global memory fails validation (cegterg's canon GPU run).
    n = out_shape[0]
    i, j = free_parameters(["__i", "__j"], sdfg.arrays.values())
    zero = sdfg.add_state_after(state, f"{node.label}_zero_triangle")
    blas_helpers.add_nested_mapped_tasklet(
        zero,
        "_zero_",
        {i: f"0:{n}"},
        {j: f"{i} + 1:{n}" if node.lower else f"0:{i}"},
        {},
        "_out = 0",
        {"_out": Memlet.simple("_b", f"{i}, {j}")},
        schedule=dtypes.ScheduleType.GPU_Device if storage in GPU_RESIDENT_STORAGES else dtypes.ScheduleType.Default,
    )

    if implementation in GPU_SOLVERS:
        # A vendor transpose reads and writes contiguous rows only; a stepped operand takes the element-wise map
        vendor = Transpose.implementations[SOLVER_BLAS[implementation]]
        for transpose in (transpose_ain, transpose_out):
            if vendor.unsupported(transpose, state, sdfg) is not None:
                transpose.implementation = "pure"

    state.add_memlet_path(binout1, potrf_node, dst_conn="_xin", memlet=Memlet.from_array(*binout_arr))
    state.add_memlet_path(potrf_node, info, src_conn="_res", memlet=Memlet.from_array(*info_arr))
    state.add_memlet_path(potrf_node, binout2, src_conn="_xout", memlet=Memlet.from_array(*binout_arr))

    if implementation in GPU_SOLVERS:
        info_host = state.add_write("_info_host")
        state.add_nedge(info, info_host, Memlet.from_array(*info_host_arr))

    return sdfg


@dace.library.expansion
class ExpandCholeskyPure(ExpandTransformation):
    """Cholesky as loops and tasklets, with no library behind it.

    Exists so a Cholesky can be rendered, read and edited on its own -- CPF emits one translation
    unit with no BLAS to link, and an SDFG that reaches a vendor implementation cannot be rendered
    at all. It is the textbook right-looking factorization, so it is correct rather than fast; a
    build that has MKL or OpenBLAS should keep using them.
    """

    environments = []

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        inp_desc, inp_shape, out_desc, out_shape = node.validate(parent_sdfg, parent_state)
        dtype = inp_desc.dtype
        n = inp_shape[0]
        lower = node.lower

        # Every statement under the column loop is a map, the pivot a one-point one, so that over
        # device memory each one is a kernel and the host loop touches no element of ``factor``.
        @dace.program
        def cholesky_pure(_a: dtype[n, n], _b: dtype[n, n]):
            factor = dace.define_local([n, n], dtype)
            factor[:] = 0  # the strict upper triangle is never assigned, and is read back on the copy
            for j in range(n):
                for single in dace.map[0:1]:
                    diagonal = _a[j, j]
                    for k in range(j):
                        diagonal = diagonal - factor[j, k] * np.conj(factor[j, k])
                    # A Hermitian positive-definite pivot is real; its rounding residue must not reach the factor.
                    factor[j, j] = math.sqrt(np.real(diagonal))
                for i in dace.map[j + 1 : n]:
                    off = _a[i, j]
                    for k in range(j):
                        off = off - factor[i, k] * np.conj(factor[j, k])
                    factor[i, j] = off / factor[j, j]
            # ``factor`` is always the LOWER triangle; ``lower=False`` asks for the upper one, which
            # is its conjugate transpose (A = L L^H = U^H U), so the orientation is a copy and not a
            # second factorization. The conjugate is the identity on a real dtype.
            for i, j in dace.map[0:n, 0:n]:
                _b[i, j] = factor[i, j] if lower else np.conj(factor[j, i])

        nsdfg = cholesky_pure.to_sdfg(simplify=True)
        if node.schedule in dtypes.GPU_SCHEDULES:
            # Left to the scope default, a device schedule makes the host-level scratch shared memory.
            nsdfg.arrays["factor"].storage = dtypes.StorageType.GPU_Global
        # See ``restride``: a connector may be a strided slice of a bigger array, and a contiguous
        # reading of it is silently wrong rather than an error.
        restride(nsdfg, (("_a", inp_shape, inp_desc.strides), ("_b", out_shape, out_desc.strides)), dtype)
        return nsdfg


@dace.library.expansion
class ExpandCholeskyOpenBLAS(ExpandTransformation):
    environments = [blas_environments.openblas.OpenBLAS]

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        return _make_sdfg(node, parent_state, parent_sdfg, "OpenBLAS")


@dace.library.expansion
class ExpandCholeskyMKL(ExpandTransformation):
    environments = [blas_environments.intel_mkl.IntelMKL]

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        return _make_sdfg(node, parent_state, parent_sdfg, "MKL")


@dace.library.expansion
class ExpandCholeskyCuSolverDn(ExpandTransformation):
    environments = [environments.cusolverdn.cuSolverDn]

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        return _make_sdfg(node, parent_state, parent_sdfg, "cuSolverDn")


@dace.library.expansion
class ExpandCholeskyHipSolverDn(ExpandTransformation):
    environments = [environments.hipsolverdn.hipSolverDn]

    @staticmethod
    def expansion(node, parent_state, parent_sdfg, **kwargs):
        return _make_sdfg(node, parent_state, parent_sdfg, "hipSolverDn")


@dace.library.expansion
class ExpandCholeskyBlock(ExpandLapackBlock):
    """In-kernel Cholesky by one thread block: ``block_lapack::potrf`` on a copy, the other triangle zeroed."""

    matrix = "_a"

    @classmethod
    def body(cls, node, ops, uid):
        n = lapack_block.order(ops, "_a")
        other = "__chol_i < __chol_j" if node.lower else "__chol_i > __chol_j"
        return (
            lapack_block.copy_code(ops, "_a", "_b")
            + f"const auto __f = {lapack_block.mat(ops, '_b')};\n"
            + f"dace::block_lapack::potrf(__f, {n}, {'true' if node.lower else 'false'});\n"
            + f"for (long __chol_e = threadIdx.x; __chol_e < {n} * {n}; __chol_e += blockDim.x) {{\n"
            + f"    const long __chol_i = __chol_e / {n}, __chol_j = __chol_e % {n};\n"
            + f"    if ({other}) __f(__chol_i, __chol_j) = 0;\n"
            + "}\n__syncthreads();\n"
        )


@dace.library.node
class Cholesky(dace.sdfg.nodes.LibraryNode):
    # Global properties
    implementations = {
        "pure": ExpandCholeskyPure,
        "OpenBLAS": ExpandCholeskyOpenBLAS,
        "MKL": ExpandCholeskyMKL,
        "cuSolverDn": ExpandCholeskyCuSolverDn,
        "hipSolverDn": ExpandCholeskyHipSolverDn,
        BLOCK_LAPACK: ExpandCholeskyBlock,
    }
    default_implementation = None

    lower = dace.properties.Property(dtype=bool, default=True, category="Semantics")

    def __init__(self, name, lower=True, *args, **kwargs):
        super().__init__(
            name,
            *args,
            inputs={"_a"},
            outputs={
                "_b",
            },
            **kwargs,
        )
        self.lower = lower

    def expand(self, state_or_sdfg, *args, **kwargs):
        if self.implementation is None:
            state = state_or_sdfg if isinstance(state_or_sdfg, dace.SDFGState) else args[0]
            self.implementation = device_solver_implementation(self, state, "_a")
        return super().expand(state_or_sdfg, *args, **kwargs)

    def validate(self, sdfg, state):
        """
        :return: A two-tuple of the input and output descriptors
        """
        # The GPU stream pipeline attaches a non-dataflow in-edge, so select the data connector.
        in_edges = list(state.in_edges_by_connector(self, "_a"))
        if len(in_edges) != 1:
            raise ValueError("Expected exactly one input to pcholesky")
        in_memlet = in_edges[0].data
        out_edges = list(state.out_edges_by_connector(self, "_b"))
        if len(out_edges) != 1:
            raise ValueError("Expected exactly one input from cholesky node")
        out_memlet = out_edges[0].data

        # Squeeze input memlets
        squeezed1 = copy.deepcopy(in_memlet.subset)
        sqdims1 = squeezed1.squeeze()
        # Squeeze output memlets
        squeezed2 = copy.deepcopy(out_memlet.subset)
        sqdims2 = squeezed2.squeeze()

        (
            desc_ain,
            desc_aout,
        ) = None, None
        for e in state.in_edges(self):
            if e.dst_conn == "_a":
                desc_ain = sdfg.arrays[e.data.data]
        for e in state.out_edges(self):
            if e.src_conn == "_b":
                desc_bout = sdfg.arrays[e.data.data]

        if desc_ain.dtype.base_type != desc_bout.dtype.base_type:
            raise ValueError("Basetype of input and output must be equal!")

        stride_a = desc_ain.strides[sqdims1[0]]
        shape_a = squeezed1.size()
        rows_a = shape_a[0]
        cols_a = shape_a[1]
        stride_b = desc_bout.strides[sqdims2[0]]
        shape_b = squeezed2.size()
        rows_b = shape_b[0]
        cols_b = shape_b[1]

        if len(squeezed1.size()) != 2:
            raise ValueError("Cholesky only supported on 2-dimensional arrays")

        # A matrix of a stack (``A[b, :, :]``) is the container's descriptor cut to the matrix: its own strides
        view_a = matrix_view(desc_ain, in_memlet.subset, shape_a, sqdims1)
        view_b = matrix_view(desc_bout, out_memlet.subset, shape_b, sqdims2)
        return view_a, shape_a, view_b, shape_b
