# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``Sort`` library node: ``numpy.sort`` / ``numpy.argsort`` along one axis of an N-D array.

Any real key dtype, ascending and stable (equal keys keep their order, NumPy's ``kind='stable'``), NaN last as NumPy
orders it. ``argsort`` writes the ``int64`` positions instead of the keys. Every row along ``axis`` is independent.

The lowering picks the sort by the key type: integer and boolean keys become an :class:`IntegerSort`, floats are merge
sorted on the CPU (``dace/sort.hpp``) and radix sorted on the device by their order-preserving bit patterns."""

import dace
from dace import dtypes, library, nodes, properties
from dace.libraries.sort import environments
from dace.transformation.transformation import ExpandTransformation

from . import row_sort
from .integer_sort import IntegerSort, SortExpansion, standalone_sdfg

INPUT_CONNECTOR_NAME = row_sort.INPUT_CONNECTOR_NAME
OUTPUT_CONNECTOR_NAME = "_out"


def integer_sort_sdfg(node: "Sort", state: dace.SDFGState, implementation: str) -> dace.SDFG:
    """``node`` as one :class:`IntegerSort` of the same implementation."""
    keys, out = row_sort.operands(node, state)
    nsdfg = row_sort.operand_sdfg(node, keys, out)
    body = nsdfg.add_state(f"{node.label}_integers")
    inner = IntegerSort(node.label, axis=node.axis, argsort=node.argsort)
    inner.implementation = implementation
    inner.schedule = node.schedule
    body.add_node(inner)
    source, sink = body.add_read(INPUT_CONNECTOR_NAME), body.add_write(OUTPUT_CONNECTOR_NAME)
    body.add_edge(source, None, inner, inner.INPUT_CONNECTOR_NAME, dace.Memlet.from_array(INPUT_CONNECTOR_NAME, keys))
    body.add_edge(inner, inner.OUTPUT_CONNECTOR_NAME, sink, None, dace.Memlet.from_array(OUTPUT_CONNECTOR_NAME, out))
    return nsdfg


def merge_sort_sdfg(node: "Sort", state: dace.SDFGState, parallel: bool) -> dace.SDFG:
    """One ``dace::sort`` call per row."""

    def code(keys, out, n, in_stride, out_stride, one_row):
        ctype = keys.dtype.ctype
        floats = keys.dtype in dtypes.FLOAT_TYPES
        less = "return a < b || (std::isnan(b) && !std::isnan(a));" if floats else "return a < b;"
        threads = f"::dace::sort::row_threads({n})" if parallel and one_row else "1"
        function = "argsort_row" if node.argsort else "sort_row"
        return (
            f"::dace::sort::{function}({row_sort.ROW_IN}, {in_stride}, {row_sort.ROW_OUT}, {out_stride}, {n}, "
            f"[](const {ctype}& a, const {ctype}& b) {{ {less} }}, {threads});"
        )

    return row_sort.row_sdfg(node, state, code, "#include <cmath>\n", parallel)


def is_integer(node: "Sort", state: dace.SDFGState) -> bool:
    return row_sort.operands(node, state)[0].dtype in row_sort.INTEGER_KEYS


@library.expansion
class ExpandCPU(SortExpansion):
    """Rows in parallel; a single long row on all threads."""

    environments = [environments.DaceSort]

    @classmethod
    def expansion(cls, node: "Sort", state: dace.SDFGState, sdfg: dace.SDFG) -> dace.SDFG:
        cls.require_supported(node, state, sdfg)
        if is_integer(node, state):
            return integer_sort_sdfg(node, state, "CPU")
        return merge_sort_sdfg(node, state, parallel=True)


@library.expansion
class ExpandSequential(SortExpansion):
    """The CPU lowering on one core, for a node a parallel region encloses."""

    environments = [environments.DaceSort]

    @classmethod
    def expansion(cls, node: "Sort", state: dace.SDFGState, sdfg: dace.SDFG) -> dace.SDFG:
        cls.require_supported(node, state, sdfg)
        if is_integer(node, state):
            return integer_sort_sdfg(node, state, "sequential")
        return merge_sort_sdfg(node, state, parallel=False)


@library.expansion
class ExpandPure(SortExpansion):
    """The C++ standard library alone, for a standalone rendering."""

    environments = []

    @classmethod
    def expansion(cls, node: "Sort", state: dace.SDFGState, sdfg: dace.SDFG) -> dace.SDFG:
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
    def expansion(cls, node: "Sort", state: dace.SDFGState, sdfg: dace.SDFG) -> dace.SDFG:
        cls.require_supported(node, state, sdfg)
        if is_integer(node, state):
            return integer_sort_sdfg(node, state, "CUDA")
        return row_sort.device_sdfg(node, state)


@library.node
class Sort(nodes.LibraryNode):
    """Sort (or argsort) ``_keys_in`` along ``axis`` into ``_out``, stably, NaN last.

    - ``_keys_in``: the keys, any real dtype, any rank.
    - ``_out``: same shape; the keys' dtype, or ``int64`` positions along ``axis`` when ``argsort``.

    Implementations: ``'CPU'``, ``'sequential'``, ``'pure'`` (C++ standard library only) and ``'CUDA'``.
    """

    INPUT_CONNECTOR_NAME = INPUT_CONNECTOR_NAME
    OUTPUT_CONNECTOR_NAME = OUTPUT_CONNECTOR_NAME

    implementations = {"CPU": ExpandCPU, "sequential": ExpandSequential, "pure": ExpandPure, "CUDA": ExpandCUDA}
    default_implementation = "CPU"

    axis = properties.Property(dtype=int, default=0, desc="The axis sorted along (nonnegative)")
    argsort = properties.Property(dtype=bool, default=False, desc="Write int64 positions instead of the keys")

    def __init__(self, name: str = "Sort", axis: int = 0, argsort: bool = False, *args, **kwargs):
        super().__init__(name, *args, inputs={INPUT_CONNECTOR_NAME}, outputs={OUTPUT_CONNECTOR_NAME}, **kwargs)
        self.axis = axis
        self.argsort = argsort

    def validate(self, sdfg: dace.SDFG, state: dace.SDFGState):
        row_sort.operands(self, state)
