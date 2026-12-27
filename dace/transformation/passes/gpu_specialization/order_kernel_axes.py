# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Order the parameters of each kernel by the strides they walk, the contiguous one last.

The last parameter of a ``GPU_Device`` map is ``threadIdx.x`` and the two before it are y and z, so the thread block
covers the axes of the smallest strides and the other axes are the grid::

    GPU_Device map i, b, j:  a[b, i, j]    ->    GPU_Device map b, i, j

:class:`~dace.transformation.passes.minimize_access_strides.MinimizeAccessStrides` orders the nests of the canonical
form by the same scores (:func:`~dace.transformation.passes.minimize_access_strides.min_stride_order`). The rewrites of
the offload fuse, split and collapse maps after it, so the kernels are ordered once more, before their block is chosen.

An atomic scatter through index tables puts the parameters its targets are indexed by directly next to the contiguous
one, for the thread block to span them
(:func:`~dace.transformation.passes.gpu_block_size_selection.scatter_thread_params`).

A kernel keeps its order when

* two of its strides do not compare, or no parameter walks an array at unit stride,
* its thread block is decided: ``gpu_block_size`` is set, or a thread-block map is inside,
* its result can depend on the order (:func:`depends_on_order`),
* its block is one row of threads (:func:`~dace.transformation.passes.gpu_block_size_selection.row_block`) and the new
  last axis would not fill that row, or the block would no longer fold the reduction.
"""

import re
from typing import Any

from dace import SDFG, data, dtypes, properties
from dace.frontend.operations import detect_reduction_type
from dace.libraries.standard.nodes.scan import Scan
from dace.libraries.standard.nodes.state_scan import StateScan
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.helpers import permute_map
from dace.transformation.passes.gpu_block_size_selection import (
    constant_extent,
    row_block,
    scatter_thread_params,
    scope_contains_threadblock_map,
)
from dace.transformation.passes.gpu_specialization.block_tile_kernels import is_kernel
from dace.transformation.passes.minimize_access_strides import (
    min_stride_order,
    score_indexed_strides,
    stride_difference_sign,
)

#: The registers through which a body sees which thread or block runs it.
THREAD_REGISTERS = re.compile(r"\b(threadIdx|blockIdx|blockDim|gridDim)\b")


def depends_on_order(state: SDFGState, kernel: nodes.MapEntry) -> bool:
    """Whether the result of ``kernel`` can depend on which thread runs which iteration: a scan, a side effect (a
    barrier, a call), a body that reads its thread or block index, a stream, an unknown reduction, or an element that
    several iterations overwrite."""
    exit_node = state.exit_node(kernel)
    body = [(node, state) for node in state.all_nodes_between(kernel, exit_node)]
    for nested, parent in list(body):
        if isinstance(nested, nodes.NestedSDFG):
            body += [(n, parent) for n, parent in nested.sdfg.all_nodes_recursive() if isinstance(parent, SDFGState)]
    for node, parent in body:
        if isinstance(node, (Scan, StateScan)):
            return True
        if isinstance(node, (nodes.Tasklet, nodes.LibraryNode)) and node.has_side_effects(parent.sdfg):
            return True
        if isinstance(node, nodes.Tasklet) and THREAD_REGISTERS.search(node.code.as_string):
            return True
        if isinstance(node, nodes.AccessNode) and isinstance(node.desc(parent.sdfg), data.Stream):
            return True
    moving = {p for p, size in zip(kernel.map.params, kernel.map.range.size()) if constant_extent(size) != 1}
    for edge in state.in_edges(exit_node):
        if edge.data.is_empty():
            continue
        if isinstance(state.sdfg.arrays[edge.data.data], data.Stream):
            return True
        if edge.data.wcr is not None:
            if detect_reduction_type(edge.data.wcr) == dtypes.ReductionType.Custom:
                return True
            continue
        # A wider subset over-approximates what a nested body writes and says nothing about one element
        written = edge.data.get_dst_subset(edge, state)
        if written is not None and written.num_elements() == 1:
            if not moving <= {str(symbol) for symbol in written.free_symbols}:
                return True
    return False


def order_kernel_axes(state: SDFGState, kernel: nodes.MapEntry) -> bool:
    """Order the parameters of ``kernel`` by stride (module docstring). :returns: whether the order changed."""
    params = list(kernel.map.params)
    if len(params) < 2 or kernel.map.gpu_block_size is not None or scope_contains_threadblock_map(state, kernel):
        return False
    edges = state.scope_subgraph(kernel, include_entry=True, include_exit=True).edges()
    order = min_stride_order(edges, state.sdfg, params)
    if order is None:
        return False
    last = params[order[-1]]
    if row_block(state, kernel) is None:
        # A scatter's thread parameters go last, next to the contiguous one, the others keep the grid
        threaded = scatter_thread_params(state, kernel) | {last}
        order = sorted(order, key=lambda i: params[i] in threaded)
    if order == list(range(len(params))):
        return False
    if stride_difference_sign(score_indexed_strides(edges, state.sdfg, [last])[last][0], 1) != 0:
        return False
    if depends_on_order(state, kernel):
        return False
    before, kept = row_block(state, kernel), (kernel.map.params, kernel.map.range)
    permute_map(kernel, order)
    after = row_block(state, kernel)
    extent = constant_extent(kernel.map.range.size()[-1])
    if (before and after != before) or (after and extent is not None and extent < after[0]):
        kernel.map.params, kernel.map.range = kept
        return False
    return True


@properties.make_properties
@transformation.explicit_cf_compatible
class OrderKernelAxes(ppl.Pass):
    """Order the parameters of every kernel by stride, the contiguous one last (module docstring)."""

    CATEGORY: str = "Device Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Scopes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Scopes | ppl.Modifies.Memlets))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many kernels were reordered, or ``None`` if none were."""
        kernels = [
            (state, node)
            for node, state in sdfg.all_nodes_recursive()
            if isinstance(node, nodes.MapEntry) and is_kernel(state, node)
        ]
        return sum(order_kernel_axes(state, kernel) for state, kernel in kernels) or None
