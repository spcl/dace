# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``IntegerSort`` library node: sort a 1-D integer array ascending.

The node is deliberately specialised: integer keys, ascending order, no values, no
custom comparator, no stability requirement. This matches the radix-sort sweet spot
on both CPU (`ska_sort`) and GPU (`gpucub::DeviceRadixSort`), and keeps the libnode
surface minimal so it can serve as the sort primitive behind the scatter-conflict
guard (and any future DaCe pass that needs to sort integer indices).

Implementations:

- ``CPU`` -- vendored Boost-licensed ``ska_sort`` (single header at
  :file:`dace/runtime/include/dace/ska_sort.hpp`). The clear winner among MSD radix
  sorts in the Probably Dance benchmarks, and on the same order as `vqsort` on
  non-AVX-512 CPUs. Zero added external dependency: ``#include <dace/ska_sort.hpp>``.
- ``CUDA`` -- ``gpucub::DeviceRadixSort::SortKeys``. Uses scratch allocated via
  ``gpuMalloc`` once per call; for the scatter-guard use case the sort runs at
  most once per scatter so the allocation cost is acceptable.
- ``CUDA (block)`` -- one thread block sorts a literal number of keys inside a kernel with
  ``gpucub::BlockRadixSort`` (at most :data:`MAX_BLOCK_SORT_KEYS`).
- ``pure`` -- a ``std::sort`` C++ tasklet. Used as a portable fallback when neither
  CPU nor CUDA expansion is selectable (e.g. FPGA backends), and as the default
  ``Auto`` choice if no GPU storage is detected.

The output buffer must have the same shape and dtype as the input buffer; both must
be 1-D contiguous integer arrays.
"""

import numpy as np

import dace
from dace import dtypes, library, nodes, symbolic
from dace.codegen.common import global_code_id, sym2cpp
from dace.libraries.blas.blas_helpers import Operand, operand
from dace.libraries.sort import environments
from dace.libraries.standard import block_reduce
from dace.libraries.standard.block_reduce import BLOCK_COLLECTIVE_THREADS, block_tasklet_sdfg
from dace.optionals import required
from dace.symbolic import as_expr
from dace.transformation.transformation import ExpandTransformation

from . import helpers  # local helper functions kept out of this file for readability

# Connector names exposed for library-node builders.
INPUT_CONNECTOR_NAME = "_keys_in"
OUTPUT_CONNECTOR_NAME = "_keys_out"


def _validate_inputs_and_outputs(
    node: "IntegerSort", state: dace.SDFGState, sdfg: dace.SDFG
) -> tuple[dace.data.Array, dace.data.Array, str, str]:
    """Resolve and validate the in/out edges; return ``(in_desc, out_desc, in_name, out_name)``.

    :param node: The IntegerSort node being expanded.
    :param state: The state containing the node.
    :param sdfg: The SDFG containing the state.
    :returns: ``(in_desc, out_desc, in_name, out_name)``.
    :raises ValueError: On any wiring/shape/dtype mismatch.
    """
    in_edges = [e for e in state.in_edges(node) if e.dst_conn == INPUT_CONNECTOR_NAME]
    out_edges = [e for e in state.out_edges(node) if e.src_conn == OUTPUT_CONNECTOR_NAME]
    if len(in_edges) != 1 or len(out_edges) != 1:
        raise ValueError(
            f"IntegerSort node {node.label} expects exactly one ``{INPUT_CONNECTOR_NAME}`` "
            f"in-edge and one ``{OUTPUT_CONNECTOR_NAME}`` out-edge."
        )
    in_name = in_edges[0].data.data
    out_name = out_edges[0].data.data
    in_desc = sdfg.arrays[required(in_name)]
    out_desc = sdfg.arrays[required(out_name)]
    if not isinstance(in_desc, dace.data.Array) or not isinstance(out_desc, dace.data.Array):
        raise ValueError(
            f"IntegerSort requires Array inputs/outputs; got {type(in_desc).__name__} -> {type(out_desc).__name__}."
        )
    if in_desc.dtype != out_desc.dtype:
        raise ValueError(f"IntegerSort input/output dtype mismatch: {in_desc.dtype} vs {out_desc.dtype}.")
    if not helpers.is_integer_dtype(in_desc.dtype):
        raise ValueError(f"IntegerSort requires an integer dtype; got {in_desc.dtype}.")
    return in_desc, out_desc, in_name, out_name


def _resolve_length(node: "IntegerSort", state: dace.SDFGState, sdfg: dace.SDFG) -> str:
    """Return a C++ expression for the input length ``N`` from the in-edge memlet."""
    in_edges = [e for e in state.in_edges(node) if e.dst_conn == INPUT_CONNECTOR_NAME]
    return sym2cpp(required(in_edges[0].data.subset).num_elements())


def _is_length_one(node: "IntegerSort", state: dace.SDFGState) -> bool:
    """``True`` if the input subset is statically a single element. Sorts of length 1
    degenerate to a copy: the sole element is trivially "sorted"."""
    in_edges = [e for e in state.in_edges(node) if e.dst_conn == INPUT_CONNECTOR_NAME]
    n = symbolic.simplify(required(in_edges[0].data.subset).num_elements())
    return getattr(n, "is_Integer", False) and int(as_expr(n)) == 1


def _degenerate_single_element_tasklet(node: "IntegerSort") -> nodes.Tasklet:
    """Single-element ``IntegerSort`` is a no-op copy. Python-language scalar tasklet so
    the codegen handles the connector typing naturally (no array indexing, no iterator
    templates that would mis-type a single-element subset)."""
    return nodes.Tasklet(
        node.name,
        inputs={INPUT_CONNECTOR_NAME},
        outputs={OUTPUT_CONNECTOR_NAME},
        code=f"{OUTPUT_CONNECTOR_NAME} = {INPUT_CONNECTOR_NAME}",
        language=dace.Language.Python,
    )


def sort_operands(node: "IntegerSort", state: dace.SDFGState, sdfg: dace.SDFG) -> tuple[Operand, Operand]:
    """Validate and return the 1-D input and output operands of ``node`` with their stepped strides."""
    _validate_inputs_and_outputs(node, state, sdfg)
    in_op = operand(node, state, sdfg, INPUT_CONNECTOR_NAME)
    out_op = operand(node, state, sdfg, OUTPUT_CONNECTOR_NAME)
    if len(in_op.shape) != 1 or len(out_op.shape) != 1:
        raise ValueError(
            f"IntegerSort {node.label}: expects 1-D operands, got shapes {list(in_op.shape)} and {list(out_op.shape)}."
        )
    if symbolic.equal(in_op.shape[0], out_op.shape[0]) is False:
        raise ValueError(
            f"IntegerSort {node.label}: input length {in_op.shape[0]} and output length {out_op.shape[0]} disagree."
        )
    return in_op, out_op


def is_contiguous_operand(op: Operand) -> bool:
    """Whether a 1-D operand has unit stride."""
    return symbolic.equal(op.strides[0], 1) is True


@library.expansion
class ExpandISOCpp(ExpandTransformation):
    """Portable ISO C++ lowering: ``std::sort`` under ``std::execution::par_unseq``."""

    environments = [environments.ParallelSTL]

    @staticmethod
    def expansion(node: "IntegerSort", state: dace.SDFGState, sdfg: dace.SDFG) -> nodes.Tasklet:
        in_op, out_op = sort_operands(node, state, sdfg)
        if _is_length_one(node, state):
            return _degenerate_single_element_tasklet(node)
        n_expr = _resolve_length(node, state, sdfg)
        if is_contiguous_operand(in_op) and is_contiguous_operand(out_op):
            code = (
                f"std::copy({INPUT_CONNECTOR_NAME}, {INPUT_CONNECTOR_NAME} + ({n_expr}), {OUTPUT_CONNECTOR_NAME});\n"
                f"std::sort(std::execution::par_unseq, {OUTPUT_CONNECTOR_NAME}, {OUTPUT_CONNECTOR_NAME} + ({n_expr}));"
            )
            return nodes.Tasklet(
                node.name,
                inputs={INPUT_CONNECTOR_NAME},
                outputs={OUTPUT_CONNECTOR_NAME},
                code=f"{{\n{code}\n}}",
                language=dace.Language.CPP,
            )
        ctype = in_op.desc.dtype.ctype
        in_stride, out_stride = sym2cpp(in_op.strides[0]), sym2cpp(out_op.strides[0])
        code = (
            f"const long long __is_n = ({n_expr});\n"
            f"std::vector<{ctype}> __is_buf(__is_n);\n"
            f"for (long long __is_k = 0; __is_k < __is_n; ++__is_k)\n"
            f"    __is_buf[__is_k] = {INPUT_CONNECTOR_NAME}[__is_k * ({in_stride})];\n"
            f"std::sort(std::execution::par_unseq, __is_buf.begin(), __is_buf.end());\n"
            f"for (long long __is_k = 0; __is_k < __is_n; ++__is_k)\n"
            f"    {OUTPUT_CONNECTOR_NAME}[__is_k * ({out_stride})] = __is_buf[__is_k];"
        )
        tasklet = nodes.Tasklet(
            node.name,
            inputs={INPUT_CONNECTOR_NAME: dtypes.pointer(in_op.desc.dtype)},
            outputs={OUTPUT_CONNECTOR_NAME: dtypes.pointer(out_op.desc.dtype)},
            code=f"{{\n{code}\n}}",
            language=dace.Language.CPP,
        )
        tasklet.code_global = dace.properties.CodeBlock("#include <vector>\n", dtypes.Language.CPP)
        return tasklet


@library.expansion
class ExpandCPU(ExpandTransformation):
    """``ska_sort`` MSD radix sort over the input array."""

    environments = [environments.SkaSort]

    @staticmethod
    def expansion(node: "IntegerSort", state: dace.SDFGState, sdfg: dace.SDFG) -> nodes.Tasklet:
        in_op, out_op = sort_operands(node, state, sdfg)
        if _is_length_one(node, state):
            return _degenerate_single_element_tasklet(node)
        n_expr = _resolve_length(node, state, sdfg)
        if is_contiguous_operand(in_op) and is_contiguous_operand(out_op):
            # ``ska_sort`` lives in the global namespace (see the vendored header). It sorts the
            # range in place, so we first copy ``_keys_in`` into ``_keys_out`` and then sort the
            # output range. The copy keeps the input array untouched (which matters because the
            # libnode contract is "produce a sorted copy"; some callers may read ``_keys_in``
            # elsewhere in the SDFG).
            code = (
                f"std::copy({INPUT_CONNECTOR_NAME}, {INPUT_CONNECTOR_NAME} + ({n_expr}), {OUTPUT_CONNECTOR_NAME});\n"
                f"::ska_sort({OUTPUT_CONNECTOR_NAME}, {OUTPUT_CONNECTOR_NAME} + ({n_expr}));"
            )
            return nodes.Tasklet(
                node.name,
                inputs={INPUT_CONNECTOR_NAME},
                outputs={OUTPUT_CONNECTOR_NAME},
                code=code,
                language=dace.Language.CPP,
            )
        ctype = in_op.desc.dtype.ctype
        in_stride, out_stride = sym2cpp(in_op.strides[0]), sym2cpp(out_op.strides[0])
        code = (
            f"{{\n"
            f"const long long __is_n = ({n_expr});\n"
            f"std::vector<{ctype}> __is_buf(__is_n);\n"
            f"for (long long __is_k = 0; __is_k < __is_n; ++__is_k)\n"
            f"    __is_buf[__is_k] = {INPUT_CONNECTOR_NAME}[__is_k * ({in_stride})];\n"
            f"::ska_sort(__is_buf.begin(), __is_buf.end());\n"
            f"for (long long __is_k = 0; __is_k < __is_n; ++__is_k)\n"
            f"    {OUTPUT_CONNECTOR_NAME}[__is_k * ({out_stride})] = __is_buf[__is_k];\n"
            f"}}"
        )
        tasklet = nodes.Tasklet(
            node.name,
            inputs={INPUT_CONNECTOR_NAME: dtypes.pointer(in_op.desc.dtype)},
            outputs={OUTPUT_CONNECTOR_NAME: dtypes.pointer(out_op.desc.dtype)},
            code=code,
            language=dace.Language.CPP,
        )
        tasklet.code_global = dace.properties.CodeBlock("#include <vector>\n", dtypes.Language.CPP)
        return tasklet


@library.expansion
class ExpandCUDA(ExpandTransformation):
    """``gpucub::DeviceRadixSort::SortKeys`` over the input array (device-global memory).

    Temporary storage is obtained from the per-libnode-class, per-stream CUB scratch pool
    tagged ``SortTag`` (see :file:`dace/runtime/include/dace/cub_scratch.cuh` and the
    :class:`SortScratch` environment): the default-stream entry is pre-allocated to 128 MB
    at SDFG init; additional streams allocate lazily on first use. Each per-stream entry is
    reused across every ``IntegerSort`` call on that stream, grown in place if a request
    exceeds the current allocation, and released at SDFG exit. The libnode threads
    ``__dace_current_stream`` to both the scratch lookup and the underlying
    ``gpucub::DeviceRadixSort`` call, so concurrent launches on different streams cannot race
    on the pool.
    """

    environments = [environments.SortScratch]

    @staticmethod
    def expansion(node: "IntegerSort", state: dace.SDFGState, sdfg: dace.SDFG) -> nodes.Tasklet:
        in_op, out_op = sort_operands(node, state, sdfg)
        if _is_length_one(node, state):
            return _degenerate_single_element_tasklet(node)
        if not (is_contiguous_operand(in_op) and is_contiguous_operand(out_op)):
            raise ValueError(
                f"IntegerSort {node.label}: CUDA requires contiguous 1-D operands, got strides "
                f"{list(in_op.strides)} and {list(out_op.strides)}."
            )
        n_expr = _resolve_length(node, state, sdfg)
        in_dtype = in_op.desc.dtype.ctype
        bit_args = f"0, sizeof({in_dtype}) * 8"
        # The CUB call goes into the CUDA translation unit behind a wrapper, the same shape the
        # Scan libnode uses: this tasklet is at host schedule, and the host compiler gets only the
        # scratch header -- hipCUB in particular does not parse under g++.
        wrapper = f"__dace_isort_{global_code_id(sdfg, state, node)}"
        params = f"const {in_dtype}* __ks_in, {in_dtype}* __ks_out, long long __ks_n, gpuStream_t __ks_stream"
        prototype = f"DACE_EXPORTED gpuError_t {wrapper}({params});"
        args = f"__ks_in, __ks_out, __ks_n, {bit_args}, __ks_stream"
        sdfg.append_global_code(prototype + "\n")
        sdfg.append_global_code(
            f"{prototype}\n"
            f"gpuError_t {wrapper}({params}) {{\n"
            f"    size_t _ks_needed = 0;\n"
            f"    gpuError_t _ks_status = ::gpucub::DeviceRadixSort::SortKeys(nullptr, _ks_needed, {args});\n"
            f"    if (_ks_status != gpuSuccess) return _ks_status;\n"
            f"    void* _ks_scratch = ::dace::cub::get_scratch<::dace::cub::SortTag>("
            f"_ks_needed, __ks_stream, &_ks_status);\n"
            # A null workspace makes CUB report the size and return, leaving the keys UNSORTED.
            f"    if (_ks_scratch == nullptr) return _ks_status != gpuSuccess ? _ks_status : "
            f"gpuErrorMemoryAllocation;\n"
            f"    return ::gpucub::DeviceRadixSort::SortKeys(_ks_scratch, _ks_needed, {args});\n"
            f"}}\n",
            "cuda",
        )
        code = (
            f"DACE_GPU_CHECK({wrapper}({INPUT_CONNECTOR_NAME}, {OUTPUT_CONNECTOR_NAME}, "
            f"({n_expr}), __dace_current_stream));"
        )
        return nodes.Tasklet(
            node.name,
            inputs={INPUT_CONNECTOR_NAME},
            outputs={OUTPUT_CONNECTOR_NAME},
            code=code,
            language=dace.Language.CPP,
        )


#: Keys each thread of the block holds in ``gpucub::BlockRadixSort``.
BLOCK_SORT_ITEMS_PER_THREAD = 8
#: The most keys one block sorts: its shared scratch grows with it.
MAX_BLOCK_SORT_KEYS = BLOCK_COLLECTIVE_THREADS * BLOCK_SORT_ITEMS_PER_THREAD


def block_refusal(node: "IntegerSort", state: dace.SDFGState, sdfg: dace.SDFG) -> str | None:
    """Why the block lowering cannot take ``node``, or ``None``: the keys are a literal count one block holds."""
    in_edges = [e for e in state.in_edges(node) if e.dst_conn == INPUT_CONNECTOR_NAME]
    count = symbolic.pystr_to_symbolic(required(in_edges[0].data.subset).num_elements())
    if not count.is_number:
        return "its key count is not a literal"
    if not 1 <= int(count) <= MAX_BLOCK_SORT_KEYS:
        return f"{count} keys are not between 1 and the {MAX_BLOCK_SORT_KEYS} one block sorts"
    return None


@library.expansion
class ExpandCUDABlock(ExpandTransformation):
    """One thread block sorts the keys inside a kernel: every thread loads its run of keys (the lanes past the end
    take the largest key, which sorts last), ``gpucub::BlockRadixSort`` sorts them across the block, and every thread
    stores its run. The input may be the output buffer: all loads precede the sort's barriers."""

    environments = [environments.BlockCollectives]
    runs_inside_kernel = True

    @staticmethod
    def expansion(node: "IntegerSort", state: dace.SDFGState, sdfg: dace.SDFG) -> dace.SDFG:
        in_op, out_op = sort_operands(node, state, sdfg)
        in_desc = in_op.desc
        reason = block_refusal(node, state, sdfg)
        if reason is not None:
            raise NotImplementedError(f"{node.label}: no thread-block lowering, {reason}")
        count = int(symbolic.pystr_to_symbolic(_resolve_length(node, state, sdfg)))
        ctype, items = in_desc.dtype.ctype, BLOCK_SORT_ITEMS_PER_THREAD
        largest = f"{np.iinfo(in_desc.dtype.type).max}{'U' if np.dtype(in_desc.dtype.type).kind == 'u' else ''}LL"
        in_stride, out_stride = sym2cpp(in_op.strides[0]), sym2cpp(out_op.strides[0])

        def code(arrays: dict[str, dace.data.Data]) -> str:
            read = f"__b{INPUT_CONNECTOR_NAME}[__is_g * ({in_stride})]"
            write = f"__b{OUTPUT_CONNECTOR_NAME}[__is_g * ({out_stride})]"
            return f"""{{
    typedef gpucub::BlockRadixSort<{ctype}, {BLOCK_COLLECTIVE_THREADS}, {items}> __is_sort_t;
    __shared__ typename __is_sort_t::TempStorage __is_storage;
    {ctype} __is_keys[{items}];
    for (int __is_k = 0; __is_k < {items}; ++__is_k) {{
        const long __is_g = (long)threadIdx.x * {items} + __is_k;
        __is_keys[__is_k] = __is_g < {count} ? {read} : ({ctype}){largest};
    }}
    __is_sort_t(__is_storage).Sort(__is_keys);
    for (int __is_k = 0; __is_k < {items}; ++__is_k) {{
        const long __is_g = (long)threadIdx.x * {items} + __is_k;
        if (__is_g < {count}) {write} = __is_keys[__is_k];
    }}
    __syncthreads();
}}
"""

        return block_tasklet_sdfg(node, state, sdfg, code)


@library.node
class IntegerSort(nodes.LibraryNode):
    """Sort a 1-D integer array ascending.

    Inputs / outputs:

    - ``_keys_in``: input 1-D contiguous integer array of length ``N``.
    - ``_keys_out``: output 1-D contiguous integer array of length ``N`` and same dtype.

    Implementations:

    - ``'CPU'`` -- ska_sort (vendored, fast MSD radix). Default on host.
    - ``'CUDA'`` -- ``gpucub::DeviceRadixSort::SortKeys`` (memory-bandwidth bound on GPU).
    - ``'CUDA (block)'`` -- ``gpucub::BlockRadixSort`` by one thread block inside a kernel, for a literal key count
      of at most :data:`MAX_BLOCK_SORT_KEYS`.
    - ``'isocpp'`` -- ``std::sort`` under ``std::execution::par_unseq``, portable.

    The libnode is contractually pure: it neither aliases the input/output buffers
    nor reads/writes any other state. A caller may pass the same buffer for input
    and output -- in that case ``std::copy`` collapses to a self-copy then sort.
    """

    INPUT_CONNECTOR_NAME = INPUT_CONNECTOR_NAME
    OUTPUT_CONNECTOR_NAME = OUTPUT_CONNECTOR_NAME

    implementations = {"CPU": ExpandCPU, "CUDA": ExpandCUDA, "CUDA (block)": ExpandCUDABlock, "isocpp": ExpandISOCpp}
    default_implementation = "CPU"
    operand_subsets = "squeeze"

    def __init__(self, name: str = "IntegerSort", *args, **kwargs):
        super().__init__(name, *args, inputs={INPUT_CONNECTOR_NAME}, outputs={OUTPUT_CONNECTOR_NAME}, **kwargs)

    def validate(self, sdfg: dace.SDFG, state: dace.SDFGState):
        """Verify wiring + dtypes; called from each expansion's helper."""
        _validate_inputs_and_outputs(self, state, sdfg)


block_reduce.BLOCK_REFUSALS[IntegerSort] = block_refusal
