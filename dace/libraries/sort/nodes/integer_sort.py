# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``IntegerSort`` library node: ``Sort`` for integer and boolean keys, which ``Sort`` lowers to on its own.

On the CPU a row is sorted by the third-party ``ska_sort`` radix sort (``dace/integer_sort.hpp``); a single long row
outside a parallel region takes every thread, one block each, merged. ``ska_sort`` is not stable: equal integers are
indistinguishable, and ``argsort`` sorts (key, position) pairs, which orders equal keys by position."""

import dace
from dace import library, nodes, properties
from dace.codegen.common import sym2cpp
from dace.libraries.sort import environments
from dace.transformation.transformation import ExpandTransformation

from . import row_sort

#: What the standalone row code needs beyond ``<algorithm>``; a C rendering takes no row that needs them.
STANDALONE_HEADERS = "#include <algorithm>\n#include <cmath>\n#include <numeric>\n#include <vector>\n"


def sorts_in_place(node: nodes.LibraryNode, keys: dace.data.Array, in_stride: str, out_stride: str) -> bool:
    """Whether a row is one ``std::copy`` and ``std::sort``, which a C rendering can also spell."""
    return keys.dtype not in dace.dtypes.FLOAT_TYPES and not node.argsort and in_stride == out_stride == "1"


def standalone_code(node: nodes.LibraryNode, keys: dace.data.Array, n: str, in_stride: str, out_stride: str) -> str:
    """C++ standard library only: what a rendering without the DaCe headers compiles, and one core per row."""
    ctype = keys.dtype.ctype
    floats = keys.dtype in dace.dtypes.FLOAT_TYPES
    if sorts_in_place(node, keys, in_stride, out_stride):
        return (
            f"std::copy({row_sort.ROW_IN}, {row_sort.ROW_IN} + ({n}), {row_sort.ROW_OUT});\n"
            f"std::sort({row_sort.ROW_OUT}, {row_sort.ROW_OUT} + ({n}));"
        )
    less = "return a < b || (std::isnan(b) && !std::isnan(a));" if floats else "return a < b;"
    head = f"const long long __sort_n = {n};\nauto __less = [](const {ctype}& a, const {ctype}& b) {{ {less} }};\n"
    if node.argsort:
        return head + (
            "std::vector<long long> __order(__sort_n);\n"
            "std::iota(__order.begin(), __order.end(), 0LL);\n"
            "std::stable_sort(__order.begin(), __order.end(), [&](long long __sort_a, long long __sort_b) {\n"
            f"    return __less({row_sort.ROW_IN}[__sort_a * ({in_stride})], {row_sort.ROW_IN}[__sort_b * ({in_stride})]);\n"
            "});\n"
            f"for (long long __sort_k = 0; __sort_k < __sort_n; ++__sort_k) "
            f"{row_sort.ROW_OUT}[__sort_k * ({out_stride})] = __order[__sort_k];"
        )
    return head + (
        f"std::vector<{ctype}> __row(__sort_n);\n"
        f"for (long long __sort_k = 0; __sort_k < __sort_n; ++__sort_k) "
        f"__row[__sort_k] = {row_sort.ROW_IN}[__sort_k * ({in_stride})];\n"
        "std::stable_sort(__row.begin(), __row.end(), __less);\n"
        f"for (long long __sort_k = 0; __sort_k < __sort_n; ++__sort_k) "
        f"{row_sort.ROW_OUT}[__sort_k * ({out_stride})] = __row[__sort_k];"
    )


def standalone_sdfg(node: nodes.LibraryNode, state: dace.SDFGState) -> dace.SDFG:
    def code(keys, out, n, in_stride, out_stride, one_row):
        return standalone_code(node, keys, n, in_stride, out_stride)

    keys, out = row_sort.operands(node, state)
    plain = sorts_in_place(node, keys, sym2cpp(keys.strides[node.axis]), sym2cpp(out.strides[node.axis]))
    return row_sort.row_sdfg(node, state, code, "" if plain else STANDALONE_HEADERS, parallel=True)


def header_sdfg(node: nodes.LibraryNode, state: dace.SDFGState, parallel: bool) -> dace.SDFG:
    """One ``dace::integer_sort`` call per row."""

    def code(keys, out, n, in_stride, out_stride, one_row):
        threads = f"::dace::sort::row_threads({n})" if parallel and one_row else "1"
        function = "argsort_row" if node.argsort else "sort_row"
        return (
            f"::dace::integer_sort::{function}({row_sort.ROW_IN}, {in_stride}, {row_sort.ROW_OUT}, {out_stride}, "
            f"{n}, {threads});"
        )

    return row_sort.row_sdfg(node, state, code, "", parallel)


class SortExpansion(ExpandTransformation):
    """A host sort lowering, outside any kernel."""

    @classmethod
    def unsupported(cls, node, state, sdfg) -> str | None:
        refusal = row_sort.kernel_refusal(node, state)
        moved = [sdfg.arrays[edge.data.data] for edge in state.all_edges(node) if not edge.data.is_empty()]
        if refusal is None and any(desc.storage == dace.StorageType.GPU_Global for desc in moved):
            return "its operands are in GPU memory, which only 'CUDA' sorts"
        return refusal


@library.expansion
class ExpandCPU(SortExpansion):
    """Rows in parallel; a single long row on all threads."""

    environments = [environments.DaceIntegerSort]

    @classmethod
    def expansion(cls, node: "IntegerSort", state: dace.SDFGState, sdfg: dace.SDFG) -> dace.SDFG:
        cls.require_supported(node, state, sdfg)
        return header_sdfg(node, state, parallel=True)


@library.expansion
class ExpandSequential(SortExpansion):
    """The CPU lowering on one core, for a node a parallel region encloses."""

    environments = [environments.DaceIntegerSort]

    @classmethod
    def expansion(cls, node: "IntegerSort", state: dace.SDFGState, sdfg: dace.SDFG) -> dace.SDFG:
        cls.require_supported(node, state, sdfg)
        return header_sdfg(node, state, parallel=False)


@library.expansion
class ExpandPure(SortExpansion):
    """The C++ standard library alone, for a standalone rendering."""

    environments = []

    @classmethod
    def expansion(cls, node: "IntegerSort", state: dace.SDFGState, sdfg: dace.SDFG) -> dace.SDFG:
        cls.require_supported(node, state, sdfg)
        return standalone_sdfg(node, state)


@library.expansion
class ExpandCUDA(ExpandTransformation):
    """One CUB (hipCUB) sort of all rows of an array in device memory."""

    environments = [environments.SortScratch]

    @classmethod
    def unsupported(cls, node, state, sdfg) -> str | None:
        return row_sort.device_refusal(node, state)

    @classmethod
    def expansion(cls, node: "IntegerSort", state: dace.SDFGState, sdfg: dace.SDFG) -> dace.SDFG:
        cls.require_supported(node, state, sdfg)
        return row_sort.device_sdfg(node, state)


@library.node
class IntegerSort(nodes.LibraryNode):
    """Sort (or argsort) the integer keys ``_keys_in`` along ``axis`` into ``_keys_out``, stably.

    - ``_keys_in``: integer or boolean keys of any rank.
    - ``_keys_out``: same shape; the keys' dtype, or ``int64`` positions along ``axis`` when ``argsort``.

    Implementations: ``'CPU'``, ``'sequential'``, ``'pure'`` (C++ standard library only) and ``'CUDA'``.
    """

    INPUT_CONNECTOR_NAME = row_sort.INPUT_CONNECTOR_NAME
    OUTPUT_CONNECTOR_NAME = "_keys_out"

    implementations = {"CPU": ExpandCPU, "sequential": ExpandSequential, "pure": ExpandPure, "CUDA": ExpandCUDA}
    default_implementation = "CPU"

    axis = properties.Property(dtype=int, default=0, desc="The axis sorted along (nonnegative)")
    argsort = properties.Property(dtype=bool, default=False, desc="Write int64 positions instead of the keys")

    def __init__(self, name: str = "IntegerSort", axis: int = 0, argsort: bool = False, *args, **kwargs):
        super().__init__(
            name, *args, inputs={self.INPUT_CONNECTOR_NAME}, outputs={self.OUTPUT_CONNECTOR_NAME}, **kwargs
        )
        self.axis = axis
        self.argsort = argsort

    def validate(self, sdfg: dace.SDFG, state: dace.SDFGState):
        keys = row_sort.operands(self, state)[0]
        if keys.dtype not in row_sort.INTEGER_KEYS:
            raise ValueError(f"IntegerSort {self.label} requires an integer dtype; got {keys.dtype}.")
