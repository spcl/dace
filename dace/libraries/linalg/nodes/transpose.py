# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import functools
from typing import Any

import dace.library
import dace.properties
import dace.sdfg.nodes
from dace import symbolic
from dace.codegen.common import global_code_id, sym2cpp
from dace.libraries import hip_dialect
from dace.libraries.blas import blas_helpers
from dace.libraries.blas import environments as blas_environments
from dace.libraries.blas.environments import openblas
from dace.libraries.linalg.nodes.ttranspose import TensorTranspose
from dace.libraries.standard import block_reduce
from dace.libraries.standard.block_reduce import BLOCK_COLLECTIVE_THREADS
from dace.libraries.standard.environments.tiled_transpose import TiledTranspose
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES, free_parameters
from dace.sdfg import scope
from dace.sdfg.propagation import propagate_memlets_state
from dace.transformation.transformation import ExpandTransformation


def _get_transpose_input(node, state, sdfg):
    """Returns the transpose input edge, array, and shape."""
    for edge in state.in_edges(node):
        if edge.dst_conn == "_inp":
            size, idx = blas_helpers.matrix_view(edge.data.subset)
            outer_array = sdfg.data(dace.sdfg.find_input_arraynode(state, edge).data)
            return (
                edge,
                outer_array,
                (size[0], size[1]),
                tuple(blas_helpers.stepped_strides(outer_array, edge.data.subset)[d] for d in idx[:2]),
            )
    raise ValueError('Transpose input connector "_inp" not found.')


def _get_transpose_output(node, state, sdfg):
    """Returns the transpose output edge, array, and shape."""
    for edge in state.out_edges(node):
        if edge.src_conn == "_out":
            size, idx = blas_helpers.matrix_view(edge.data.subset)
            outer_array = sdfg.data(dace.sdfg.find_output_arraynode(state, edge).data)
            return (
                edge,
                outer_array,
                (size[0], size[1]),
                tuple(blas_helpers.stepped_strides(outer_array, edge.data.subset)[d] for d in idx[:2]),
            )
    raise ValueError('Transpose output connector "_out" not found.')


def _is_single_element(node, state, sdfg) -> bool:
    """``True`` when the operand provably holds exactly one element.

    A 1x1 transpose is a one-element copy, but every BLAS path below takes ``_inp`` / ``_out`` as
    BUFFERS, and the codegen types a single-element subset as a SCALAR -- so the emitted
    ``omatcopy`` / ``geam`` call is handed a value where it declared a pointer and the build fails.
    :class:`ExpandTransposePure` already carries the one-element tasklet for exactly this case.

    A symbolic extent answers ``None``, which reads as False: an extent that is not KNOWN to be one
    keeps the BLAS path it has today.
    """
    _, _, (m, n), _ = _get_transpose_input(node, state, sdfg)
    return symbolic.equal(m * n, 1) is True


OMATCOPY_DTYPES = (dace.float32, dace.float64, dace.complex64, dace.complex128)


def omatcopy_supports(dtype) -> bool:
    """Whether ``?omatcopy`` exists for ``dtype``: only the four BLAS floating types."""
    return dtype in OMATCOPY_DTYPES


def single_element_copy(node, state, sdfg):
    """The one-element transpose: a plain Python tasklet copy, which every vendor expansion emits itself."""
    return ExpandTransposePure.make_sdfg(node, state, sdfg)


def _leading_dimensions(node, state, sdfg):
    """The row strides of the row-major input and output, which BLAS takes as their leading dimensions, or ``None``
    if a row is not contiguous (a vendor transpose cannot read it; the pure expansion can)."""
    _, in_desc, in_shape, in_strides = _get_transpose_input(node, state, sdfg)
    _, out_desc, out_shape, out_strides = _get_transpose_output(node, state, sdfg)
    if in_strides[1] != 1 or out_strides[1] != 1:
        return None
    source = blas_helpers.Operand(in_desc, in_shape, in_strides)
    target = blas_helpers.Operand(out_desc, out_shape, out_strides)
    return sym2cpp(blas_helpers.leading_dimension(source, 0)), sym2cpp(blas_helpers.leading_dimension(target, 0))


def _skip_when_empty(code: str, m: Any, n: Any) -> str:
    """``code`` guarded on a nonempty matrix: ``?omatcopy`` aborts the process on a zero extent."""
    return f"if (({sym2cpp(m)}) > 0 && ({sym2cpp(n)}) > 0) {{ {code} }}"


@dace.library.expansion
class ExpandTransposePure(ExpandTransformation):
    environments = []

    @staticmethod
    def map_schedule(node, parent_state, parent_sdfg):
        """Schedule for the element-wise map this expansion builds.

        Schedule inference has already run by the time a library node expands, so a map left at the
        default schedule is whatever surrounds it -- and on device-resident data at host level that
        is a host loop over ``GPU_Global`` memory. npbench nbody lands here exactly: ``pos[:, 0:1]``
        is a strided view, so every packed-layout expansion declines it and this one takes over.
        Inside a kernel the opposite holds: everything below is device code already, and a nested
        device map is not allowed.
        """
        if scope.is_devicelevel_gpu(parent_sdfg, parent_state, node):
            return dace.dtypes.ScheduleType.Sequential
        operands = [
            blas_helpers.data_in_edges(node, parent_state)[0].data.data,
            blas_helpers.data_out_edges(node, parent_state)[0].data.data,
        ]
        if any(parent_sdfg.arrays[name].storage in GPU_RESIDENT_STORAGES for name in operands):
            return dace.dtypes.ScheduleType.GPU_Device
        return dace.dtypes.ScheduleType.Default

    @staticmethod
    def make_sdfg(node, parent_state, parent_sdfg):

        in_edge, in_outer_array, in_shape, in_strides = _get_transpose_input(node, parent_state, parent_sdfg)
        out_edge, out_outer_array, out_shape, out_strides = _get_transpose_output(node, parent_state, parent_sdfg)
        dtype = node.dtype

        sdfg = dace.SDFG(node.label + "_sdfg")
        state = sdfg.add_state(node.label + "_state")

        _, in_array = sdfg.add_array("_inp", in_shape, dtype, strides=in_strides, storage=in_outer_array.storage)
        _, out_array = sdfg.add_array("_out", out_shape, dtype, strides=out_strides, storage=out_outer_array.storage)

        num_elements = functools.reduce(lambda x, y: x * y, in_array.shape)
        if num_elements == 1:
            inp = state.add_read("_inp")
            out = state.add_write("_out")
            tasklet = state.add_tasklet("transpose", {"__inp"}, {"__out"}, "__out = __inp")
            state.add_edge(inp, None, tasklet, "__inp", dace.memlet.Memlet.from_array("_inp", in_array))
            state.add_edge(tasklet, "__out", out, None, dace.memlet.Memlet.from_array("_out", out_array))
        else:
            params = free_parameters([f"__i{i}" for i in range(len(in_array.shape))], sdfg.arrays.values())
            state.add_mapped_tasklet(
                name="transpose",
                schedule=ExpandTransposePure.map_schedule(node, parent_state, parent_sdfg),
                map_ranges={param: f"0:{n}" for param, n in zip(params, in_array.shape)},
                inputs={
                    "__inp": dace.memlet.Memlet.simple("_inp", ",".join(params)),
                },
                code="__out = __inp",
                outputs={
                    "__out": dace.memlet.Memlet.simple("_out", ",".join(reversed(params))),
                },
                external_edges=True,
            )

        return sdfg

    @staticmethod
    def expansion(node, state, sdfg):
        node.validate(sdfg, state)
        return ExpandTransposePure.make_sdfg(node, state, sdfg)


def transpose_unsupported(node, state, sdfg, library: str, routine: str, supports_type) -> str | None:
    """Why ``library``'s 2-D transpose call cannot compute ``node``, or None: a row without a leading dimension (see
    :func:`_leading_dimensions`), operand types that differ, or a type the call has no routine for."""
    if _is_single_element(node, state, sdfg):
        return None
    if _leading_dimensions(node, state, sdfg) is None:
        return "a row is not contiguous, so it has no leading dimension"
    in_type = sdfg.arrays[list(state.in_edges_by_connector(node, "_inp"))[0].data.data].dtype
    out_type = sdfg.arrays[list(state.out_edges_by_connector(node, "_out"))[0].data.data].dtype
    if in_type != out_type:
        return f"{library} needs equal operand types, got {in_type} and {out_type}"
    if not supports_type(node.dtype):
        return f"{library} has no {routine} for {node.dtype}"
    return None


@dace.library.expansion
class ExpandTransposeMKL(ExpandTransformation):
    environments = [blas_environments.intel_mkl.IntelMKL]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        return transpose_unsupported(node, state, sdfg, "MKL", "omatcopy", omatcopy_supports)

    @staticmethod
    def expansion(node, state, sdfg):
        node.validate(sdfg, state)
        ExpandTransposeMKL.require_supported(node, state, sdfg)

        if _is_single_element(node, state, sdfg):
            return single_element_copy(node, state, sdfg)

        lda, ldb = _leading_dimensions(node, state, sdfg)

        dtype = node.dtype
        if dtype == dace.float32:
            func = "somatcopy"
            alpha = "1.0f"
            cast = ""
        elif dtype == dace.float64:
            func = "domatcopy"
            alpha = "1.0"
            cast = ""
        elif dtype == dace.complex64:
            func = "comatcopy"
            alpha = "*(MKL_Complex8*)dace::blas::BlasConstants::Get().Complex64Pone()"
            cast = "(MKL_Complex8*)"
        elif dtype == dace.complex128:
            func = "zomatcopy"
            alpha = "*(MKL_Complex16*)dace::blas::BlasConstants::Get().Complex128Pone()"
            cast = "(MKL_Complex16*)"
        else:
            raise ValueError("Unsupported type for MKL omatcopy extension: " + str(dtype))

        _, _, (m, n), _ = _get_transpose_input(node, state, sdfg)
        code = f"mkl_{func}('R', 'T', {sym2cpp(m)}, {sym2cpp(n)}, {alpha}, {cast}_inp, {lda}, {cast}_out, {ldb});"
        code = _skip_when_empty(code, m, n)
        tasklet = dace.sdfg.nodes.Tasklet(
            node.name, node.in_connectors, node.out_connectors, code, language=dace.dtypes.Language.CPP
        )
        return tasklet


@dace.library.expansion
class ExpandTransposeHPTT(ExpandTransformation):
    """The 2-D transpose as a ``TensorTranspose`` on a tensor library (:attr:`tensor_implementation`): HPTT on the host,
    a vectorized, threaded transpose. A one-element operand is a plain copy tasklet. Differing operand types are refused."""

    environments = []
    tensor_implementation = "HPTT"

    @classmethod
    def unsupported(cls, node, state, sdfg):
        if _is_single_element(node, state, sdfg):
            return None
        in_types = {sdfg.arrays[e.data.data].dtype for e in blas_helpers.data_in_edges(node, state)}
        out_types = {sdfg.arrays[e.data.data].dtype for e in blas_helpers.data_out_edges(node, state)}
        if in_types != out_types:
            return (
                f"{cls.tensor_implementation} needs equal operand types, got "
                f"{sorted(map(str, in_types))} and {sorted(map(str, out_types))}"
            )
        return None

    @classmethod
    def expansion(cls, node, state, sdfg):
        node.validate(sdfg, state)
        cls.require_supported(node, state, sdfg)
        if _is_single_element(node, state, sdfg):
            return single_element_copy(node, state, sdfg)
        nested = ExpandTransposePure.make_sdfg(node, state, sdfg)
        body = nested.start_state
        body.remove_nodes_from(list(body.nodes()))
        transpose = TensorTranspose(f"{node.label}_{cls.tensor_implementation.lower()}", axes=[1, 0])
        transpose.implementation = cls.tensor_implementation
        body.add_node(transpose)
        inp, out = nested.arrays["_inp"], nested.arrays["_out"]
        body.add_edge(body.add_read("_inp"), None, transpose, "_inp_tensor", dace.Memlet.from_array("_inp", inp))
        body.add_edge(transpose, "_out_tensor", body.add_write("_out"), None, dace.Memlet.from_array("_out", out))
        return nested


@dace.library.expansion
class ExpandTransposeCPU(ExpandTransposeHPTT):
    """The 2-D transpose as a ``TensorTranspose`` on DaCe's own CPU kernel (``dace::ttranspose``)."""

    tensor_implementation = "CPU"


@dace.library.expansion
class ExpandTransposeCuTensor(ExpandTransposeHPTT):
    """The 2-D transpose of device memory as a ``TensorTranspose`` on cuTENSOR."""

    tensor_implementation = "cuTENSOR"


@dace.library.expansion
class ExpandTransposeHipTensor(ExpandTransposeHPTT):
    """The 2-D transpose of device memory as a ``TensorTranspose`` on hipTensor."""

    tensor_implementation = "hipTENSOR"


@dace.library.expansion
class ExpandTransposeOpenBLAS(ExpandTransformation):
    environments = [blas_environments.openblas.OpenBLAS]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        reason = transpose_unsupported(node, state, sdfg, "OpenBLAS", "omatcopy", omatcopy_supports)
        if reason is not None or _is_single_element(node, state, sdfg):
            return reason
        # ``cblas_?omatcopy`` is an OpenBLAS/MKL EXTENSION, not part of CBLAS. A linked reference netlib build lacks
        # it, and the kernel then dies at link time (banded_mmt's canonicalized CPU form). Ask before committing.
        func = blas_helpers.to_blastype(node.dtype.type).lower() + "omatcopy"
        if openblas.exports_symbol("cblas_" + func) is False:
            return f"the linked CBLAS does not export cblas_{func}"
        return None

    @staticmethod
    def expansion(node, state, sdfg):
        node.validate(sdfg, state)
        ExpandTransposeOpenBLAS.require_supported(node, state, sdfg)

        if _is_single_element(node, state, sdfg):
            return single_element_copy(node, state, sdfg)

        lda, ldb = _leading_dimensions(node, state, sdfg)

        dtype = node.dtype
        cast = ""
        if dtype == dace.float32:
            func = "somatcopy"
            alpha = "1.0f"
            cast = ""
        elif dtype == dace.float64:
            func = "domatcopy"
            alpha = "1.0"
            cast = ""
        elif dtype == dace.complex64:
            func = "comatcopy"
            alpha = "dace::blas::BlasConstants::Get().Complex64Pone()"
            cast = "(float*)"
        elif dtype == dace.complex128:
            func = "zomatcopy"
            alpha = "dace::blas::BlasConstants::Get().Complex128Pone()"
            cast = "(double*)"
        else:
            raise ValueError("Unsupported type for OpenBLAS omatcopy extension: " + str(dtype))
        _, _, (m, n), _ = _get_transpose_input(node, state, sdfg)
        # Adaptations for BLAS API
        order = "CblasRowMajor"
        trans = "CblasTrans"
        code = f"cblas_{func}({order}, {trans}, {sym2cpp(m)}, {sym2cpp(n)}, {cast}{alpha}, {cast}_inp, {lda}, {cast}_out, {ldb});"
        code = _skip_when_empty(code, m, n)
        tasklet = dace.sdfg.nodes.Tasklet(
            node.name, node.in_connectors, node.out_connectors, code, language=dace.dtypes.Language.CPP
        )
        return tasklet


@dace.library.expansion
class ExpandTransposeGPUBLAS(ExpandTransformation):
    """Transpose as a vendor ``?geam`` with alpha=1, beta=0; the two backends differ only below."""

    environments = []

    @classmethod
    def cast_ctype(cls, cuda_type: str) -> str:
        """The C type this vendor casts an operand pointer to, from the CUDA spelling."""
        return cuda_type

    @classmethod
    def unsupported(cls, node, state, sdfg):
        return transpose_unsupported(node, state, sdfg, "the vendor BLAS", "geam", blas_helpers.blas_supports_type)

    @classmethod
    def expansion(cls, node, state, sdfg, **kwargs):
        node.validate(sdfg, state)
        cls.require_supported(node, state, sdfg)
        dtype = node.dtype

        if _is_single_element(node, state, sdfg):
            return single_element_copy(node, state, sdfg)

        lda, ldb = _leading_dimensions(node, state, sdfg)
        func, cdtype, factort = blas_helpers.cublas_type_metadata(dtype)

        func = func + "geam"
        cdtype = cls.cast_ctype(cdtype)

        # Host coefficients under host pointer mode: under device mode rocBLAS copies both back to the host (a
        # synchronizing copy each) to test for a quick return.
        one, zero = ("{1, 0}", "{0, 0}") if factort.startswith("Complex") else ("1", "0")
        _, _, (m, n), _ = _get_transpose_input(node, state, sdfg)

        code = (
            cls.environments[0].handle_setup_code(node)
            + f"""{cls.check_error}(cublasSetPointerMode({cls.handle}, CUBLAS_POINTER_MODE_HOST));
                const {cdtype} __one = {one};
                const {cdtype} __zero = {zero};
                {cls.check_error}({cls.funcname(func)}(
                    {cls.handle}, {cls.op("T")}, {cls.op("N")},
                    {sym2cpp(m)}, {sym2cpp(n)}, &__one, ({cdtype}*)_inp, {lda}, &__zero, ({cdtype}*)_inp, {sym2cpp(m)}, ({cdtype}*)_out, {ldb}));
                {cls.check_error}(cublasSetPointerMode({cls.handle}, CUBLAS_POINTER_MODE_DEVICE));
                """
        )

        tasklet = dace.sdfg.nodes.Tasklet(
            node.name, node.in_connectors, node.out_connectors, code, language=dace.dtypes.Language.CPP
        )

        return tasklet


@dace.library.expansion
class ExpandTransposeCuBLAS(ExpandTransposeGPUBLAS):
    environments = [blas_environments.cublas.cuBLAS]
    handle = "__dace_cublas_handle"
    handle_field = "cublas_handle"
    check_error = "dace::blas::CheckCublasError"

    @classmethod
    def op(cls, mode: str) -> str:
        return f"CUBLAS_OP_{mode}"

    @classmethod
    def funcname(cls, func: str) -> str:
        return f"cublas{func}"


ExpandTransposeHipBLAS = hip_dialect.hip_expansion(
    "ExpandTransposeHipBLAS", ExpandTransposeCuBLAS, blas_environments.hipblas.hipBLAS, hip_dialect.BLAS
)


@dace.library.expansion
class ExpandTransposeCUDABlock(ExpandTransformation):
    """Inside a GPU kernel: the block's lanes split the elements, the innermost input axis strided across them so
    adjacent lanes read adjacent elements, and a barrier at the lane map's exit publishes the result."""

    environments = []
    runs_inside_kernel = True

    @staticmethod
    def expansion(node, state, sdfg):
        node.validate(sdfg, state)
        _, in_outer, in_shape, in_strides = _get_transpose_input(node, state, sdfg)
        _, out_outer, out_shape, out_strides = _get_transpose_output(node, state, sdfg)
        nsdfg = dace.SDFG(node.label + "_sdfg")
        nstate = nsdfg.add_state(node.label + "_state")
        nsdfg.add_array("_inp", in_shape, node.dtype, strides=in_strides, storage=in_outer.storage)
        nsdfg.add_array("_out", out_shape, node.dtype, strides=out_strides, storage=out_outer.storage)
        *params, lane = free_parameters([*(f"__i{i}" for i in range(len(in_shape))), "__lane"], nsdfg.arrays.values())
        ranges = {param: (0, extent - 1, 1) for param, extent in zip(params, in_shape)}
        ranges[params[-1]] = (lane, in_shape[-1] - 1, BLOCK_COLLECTIVE_THREADS)
        lanes, lanes_exit = nstate.add_map(
            node.label + "_lanes",
            {lane: f"0:{BLOCK_COLLECTIVE_THREADS}"},
            dace.ScheduleType.GPU_ThreadBlock(force_syncthreads=True),
        )
        entry, leave = nstate.add_map(node.label + "_elements", ranges, dace.ScheduleType.Sequential)
        tasklet = nstate.add_tasklet("transpose", {"__inp"}, {"__out"}, "__out = __inp")
        nstate.add_memlet_path(
            nstate.add_read("_inp"),
            lanes,
            entry,
            tasklet,
            dst_conn="__inp",
            memlet=dace.Memlet(f"_inp[{', '.join(params)}]"),
        )
        nstate.add_memlet_path(
            tasklet,
            leave,
            lanes_exit,
            nstate.add_write("_out"),
            src_conn="__out",
            memlet=dace.Memlet(f"_out[{', '.join(reversed(params))}]"),
        )
        propagate_memlets_state(nsdfg, nstate)
        return nsdfg


@dace.library.expansion
class ExpandTransposeCUDA(ExpandTransformation):
    """Our own tiled kernel: ``dace::cuda_transpose::transpose``.

    Preferred over ``cuBLAS`` ``geam`` for a plain matrix transpose. ``geam`` is a general
    ``alpha*op(A) + beta*op(B)`` and pays for reading a second operand and scaling it; a transpose
    only needs one coalesced read and one coalesced write per element, which is what the 32x32
    shared-memory tile gives. Measured on an RTX 4050 at 88% of a straight device-to-device copy.
    """

    environments = [TiledTranspose]

    @classmethod
    def unsupported(cls, node, state, sdfg):
        if _is_single_element(node, state, sdfg):
            return None
        in_edge, _, _, (_, in_elem) = _get_transpose_input(node, state, sdfg)
        out_edge, _, _, (_, out_elem) = _get_transpose_output(node, state, sdfg)
        # The kernel indexes rows by a leading dimension and elements by 1, so a non-unit element
        # stride (a transposed VIEW handed in as the operand) is not addressable this way.
        if symbolic.equal(in_elem, 1) is not True or symbolic.equal(out_elem, 1) is not True:
            return f"the tiled CUDA kernel needs unit element strides, got {in_elem} and {out_elem}"
        if sdfg.arrays[in_edge.data.data].dtype != sdfg.arrays[out_edge.data.data].dtype:
            return "the tiled CUDA kernel needs equal operand types"
        return None

    @staticmethod
    def expansion(node, state, sdfg, **kwargs):

        node.validate(sdfg, state)
        ExpandTransposeCUDA.require_supported(node, state, sdfg)
        in_edge, in_outer, (m, n), (istride, in_elem) = _get_transpose_input(node, state, sdfg)
        out_edge, out_outer, _, (ostride, out_elem) = _get_transpose_output(node, state, sdfg)
        dtype = node.dtype

        # ``ExpandTransformation.apply`` attaches THIS class's ``environments`` to whatever is returned, so a
        # delegation resets them: the pure copy calls no kernel and must not carry the CUDA header.
        if _is_single_element(node, state, sdfg):
            ExpandTransposeCUDA.environments = []
            return single_element_copy(node, state, sdfg)
        ExpandTransposeCUDA.environments = [TiledTranspose]

        idstr = global_code_id(sdfg, state, node)
        ctype = dtype.base_type.ctype
        prototype = (
            f"DACE_EXPORTED gpuError_t __dace_transpose_{idstr}(const {ctype} *__tr_in, {ctype} *__tr_out, "
            f"int __tr_rows, int __tr_cols, int __tr_ldin, int __tr_ldout, gpuStream_t __tr_stream);"
        )
        sdfg.append_global_code(prototype + "\n")
        # No ``DACE_GPU_CHECK`` in this body: the macro reports through ``__state``, which a free
        # function in the CUDA unit does not have. The status is returned and checked at the call.
        sdfg.append_global_code(
            f"{prototype}\n"
            f"gpuError_t __dace_transpose_{idstr}(const {ctype} *__tr_in, {ctype} *__tr_out, int __tr_rows, "
            f"int __tr_cols, int __tr_ldin, int __tr_ldout, gpuStream_t __tr_stream) {{\n"
            f"    return ::dace::cuda_transpose::transpose<{ctype}>(__tr_in, __tr_out, __tr_rows, __tr_cols, "
            f"__tr_ldin, __tr_ldout, __tr_stream);\n"
            f"}}\n",
            "cuda",
        )

        code = (
            f"DACE_GPU_CHECK(__dace_transpose_{idstr}(_inp, _out, (int)({sym2cpp(m)}), (int)({sym2cpp(n)}), "
            f"(int)({sym2cpp(istride)}), (int)({sym2cpp(ostride)}), __dace_current_stream));"
        )
        return dace.sdfg.nodes.Tasklet(
            node.name, node.in_connectors, node.out_connectors, code, language=dace.dtypes.Language.CPP
        )


@dace.library.node
class Transpose(dace.sdfg.nodes.LibraryNode):
    operand_subsets = "squeeze"
    # Global properties
    implementations = {
        "pure": ExpandTransposePure,
        "MKL": ExpandTransposeMKL,
        "OpenBLAS": ExpandTransposeOpenBLAS,
        "HPTT": ExpandTransposeHPTT,
        "CPU": ExpandTransposeCPU,
        "cuTENSOR": ExpandTransposeCuTensor,
        "hipTENSOR": ExpandTransposeHipTensor,
        "cuBLAS": ExpandTransposeCuBLAS,
        "hipBLAS": ExpandTransposeHipBLAS,
        "CUDA": ExpandTransposeCUDA,
        "CUDA (block)": ExpandTransposeCUDABlock,
        "rocBLAS": ExpandTransposeHipBLAS,
    }
    default_implementation = "pure"

    dtype = dace.properties.TypeClassProperty(allow_none=True, category="General")

    def __init__(self, name, dtype=None, location=None):
        super().__init__(name, location=location, inputs={"_inp"}, outputs={"_out"})
        self.dtype = dtype

    def validate(self, sdfg, state):
        in_edges = blas_helpers.data_in_edges(self, state)
        if len(in_edges) != 1:
            raise ValueError("Expected exactly one input to transpose operation")
        for _, _, _, dst_conn, memlet in state.in_edges(self):
            if dst_conn == "_inp":
                in_size, _ = blas_helpers.matrix_view(memlet.subset)
        out_edges = blas_helpers.data_out_edges(self, state)
        if len(out_edges) != 1:
            raise ValueError("Expected exactly one output from transpose operation")
        out_memlet = out_edges[0].data
        if len(in_size) != 2:
            raise ValueError("Transpose operation only supported on matrices")
        out_size, _ = blas_helpers.matrix_view(out_memlet.subset)
        if len(out_size) != 2:
            raise ValueError("Transpose operation only supported on matrices")
        if not blas_helpers.extents_agree(list(out_size), [in_size[1], in_size[0]]):
            raise ValueError("Output to transpose operation must agree in the m and n dimensions")


block_reduce.LANE_MAP_NODES.append(Transpose)
