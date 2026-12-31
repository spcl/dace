# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Give every thread of a GPU kernel 16 bytes of each unit-stride array it touches.

After the offload a kernel runs one thread per iteration of its ``GPU_Device`` map, its last parameter
``threadIdx.x``. When every array the kernel reads or writes along that parameter is indexed by it alone, with
coefficient one, on the array's stride-1 dimension, the pass gives each thread ``w = 16 / e`` consecutive elements
of it (``e`` the widest element so indexed) as one register tile
(:class:`~dace.transformation.passes.vectorization.vectorize_multi_dim.VectorizeGPUMultiDim`). An access is one
16-byte word only where its alignment is proven; elsewhere (a row stride that is a runtime symbol, a neighbor
at an odd offset) the tile is loaded and stored one element at a time, and only the index arithmetic is shared.
On CUDA, a kernel whose block DaCe picked keeps the elements that block spans along ``x`` where they fill a cache line
(:func:`~dace.transformation.passes.gpu_block_size_selection.widened_block`)::

    GPU_Device map (jc, jk):                    GPU_Device map (jc, jk = 0:N:w):
        out[jc, jk] = f(kin[idx[jc], jk])  ->       out[jc, jk:jk+w] = f(kin[idx[jc], jk:jk+w])

An extent that ``w`` does not divide keeps its last partial word as a masked tile in the same kernel; the extent
is never rounded up. A kernel stays unchanged, with the reason in the pass result, when it:

* reads more than one element of an array's stride-1 dimension per thread (a gather through an index table, or a
  stencil), or one array at several offsets along ``threadIdx.x`` (a stencil of single-element reads),
* indexes an array along ``threadIdx.x`` on a dimension other than the stride-1 one, or with a coefficient other
  than one,
* touches no array at unit stride along ``threadIdx.x``,
* has a write-conflict-resolved output, is a tree reduction, or is already tiled into thread blocks,
* spans fewer elements of ``threadIdx.x`` than one word holds,
* branches on data that differs per lane,
* holds a loop in its body while the tiled extent is not provably divisible by ``w`` (the branched remainder
  would duplicate the loop and run both arms serially in the last warp),
* holds a body the vectorizer refuses (an inner map, a library node, per-lane control flow), or one whose nested
  SDFG body flattening cannot inline and that indexes by the lane (the vectorizer then leaves the map scalar, which
  only the vectorization shows).

The vectorizer normalizes every map and write-conflict resolution of the SDFG it runs on, so each chosen kernel is
vectorized alone in a nested SDFG, inlined back after where that is possible: no other kernel changes. A kernel that passes the test and is
then not vectorized stays scalar, with a warning.
"""

import warnings
from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, SDFGState, dtypes, properties, symbolic
from dace.codegen.common import get_gpu_backend
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, LoopRegion, SymbolResolver
from dace.subsets import as_range
from dace.transformation import helpers as xfh
from dace.transformation import pass_pipeline as ppl
from dace.transformation.interstate import sdfg_nesting
from dace.transformation.passes.canonicalize.annotate_loop_kinds import label_loops_around
from dace.transformation.passes.gpu_block_size_selection import (
    map_is_tree_reduction,
    scope_contains_threadblock_map,
    widened_block,
)
from dace.transformation.passes.gpu_specialization.block_tile_kernels import is_kernel
from dace.transformation.passes.privatize_transients import privatize_interior_transients
from dace.transformation.passes.vectorization.split_map_for_tile_remainder import unproven_strides
from dace.transformation.passes.vectorization.utils.map_predicates import (
    NO_VECTORIZE_MARKER,
    is_vectorizable_map,
    map_tile_widths,
    tile_widths_state,
)

#: Bytes of the widest aligned load or store a thread issues.
WORD_BYTES = 16


def branches_per_lane(sdfg: SDFG, lane_names: OrderedSet[str]) -> bool:
    """Whether a branch in ``sdfg`` or below tests data, a symbol the body assigns, or one of ``lane_names``."""
    varying = lane_names | OrderedSet(sdfg.arrays.keys())
    varying |= OrderedSet(name for edge in sdfg.all_interstate_edges() for name in edge.data.assignments)
    for block in sdfg.all_control_flow_blocks():
        if isinstance(block, ConditionalBlock) and any(
            cond is not None and varying & cond.get_free_symbols() for cond, branch in block.branches
        ):
            return True
    return any(
        branches_per_lane(node.sdfg, inner_lane_names(node, varying))
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.NestedSDFG) and node.sdfg.parent_sdfg is sdfg
    )


def inner_lane_names(node: nodes.NestedSDFG, outer: OrderedSet[str]) -> OrderedSet[str]:
    """The symbols of ``node``'s SDFG that the mapping binds to an expression of ``outer``."""
    return OrderedSet(
        inner
        for inner, value in node.symbol_mapping.items()
        if outer & OrderedSet(symbolic.free_symbols_and_functions(value))
    )


def kernel_has_inner_loop(state: SDFGState, kernel: nodes.MapEntry) -> bool:
    """Whether ``kernel``'s body holds a ``LoopRegion`` at any nesting depth."""
    for node in state.scope_subgraph(kernel, include_entry=False, include_exit=False).nodes():
        if isinstance(node, nodes.NestedSDFG) and any(
            isinstance(region, LoopRegion) for region in node.sdfg.all_control_flow_regions(recursive=True)
        ):
            return True
    return False


def extent_divisible_by(state: SDFGState, kernel: nodes.MapEntry, width: int) -> bool:
    """Whether the innermost dimension of ``kernel`` is provably a multiple of ``width``."""
    lb, ub, step = kernel.map.range.ranges[-1]
    if symbolic.simplify(step) != 1:
        return True
    trip = symbolic.simplify(ub - lb + 1)
    facts = SymbolResolver().facts_at(state, kernel)
    return symbolic.ask(symbolic.Relation(symbolic.RelationKind.DIVIDES, width, trip), facts) is symbolic.Truth.TRUE


def vector_width(
    state: SDFGState, kernel: nodes.MapEntry, tile_widths: dict[nodes.MapEntry, tuple[int, ...]]
) -> int | str:
    """Elements of ``threadIdx.x`` (the last parameter) each thread of ``kernel`` takes, or the reason it takes one."""
    if xfh.gpu_map_has_explicit_threadblocks(state, kernel) or scope_contains_threadblock_map(state, kernel):
        return "already tiled into thread blocks"
    if map_is_tree_reduction(state, kernel):
        return "tree reduction"
    lane = kernel.map.params[-1]
    writes = state.in_edges(state.exit_node(kernel))
    widest = 0
    offsets: dict[str, OrderedSet[Any]] = {}
    for edge in [*state.out_edges(kernel), *writes]:
        memlet = edge.data
        if memlet.is_empty():
            continue
        desc = state.sdfg.arrays[memlet.data]
        if desc.storage != dtypes.StorageType.GPU_Global:
            continue
        if memlet.wcr is not None and edge in writes:
            return f"write-conflict-resolved output {memlet.data}"
        subset = as_range(memlet.subset)
        for (begin, end, step), size, stride in zip(subset.ranges, subset.size(), desc.strides):
            # A coarsened bound is a SymExpr (``Min(NLEV - 1, c_jk + 8)``): as_expr takes its exact expression.
            begin, end = symbolic.as_expr(begin), symbolic.as_expr(end)
            free = {str(s): s for s in (begin + end).free_symbols}
            unit = symbolic.simplify(stride) == 1
            if unit and symbolic.simplify(size) != 1:
                return f"reads more than one element of {memlet.data}'s unit-stride axis per thread (gather or stencil)"
            if lane not in free:
                continue
            coefficient = symbolic.simplify(begin.diff(free[lane]))
            if not unit or coefficient != 1:
                return f"{memlet.data} is not unit stride along {lane}"
            unproven = unproven_strides(desc)
            if unproven:
                stride, chunk = unproven[0]
                return (
                    f"the row length {stride} of {memlet.data} may be no multiple of the {chunk} elements a load takes"
                )
            offsets.setdefault(memlet.data, OrderedSet()).add(symbolic.simplify(begin))
            widest = max(widest, desc.dtype.bytes)
    stencils = [name for name, begins in offsets.items() if len(begins) > 1]
    if stencils:
        return f"touches {stencils[0]} at several offsets along {lane} per thread (stencil)"
    if widest == 0:
        return f"no array is unit stride along {lane}"
    body = state.scope_subgraph(kernel, include_entry=False, include_exit=False).nodes()
    if any(
        isinstance(node, nodes.NestedSDFG) and branches_per_lane(node.sdfg, inner_lane_names(node, OrderedSet([lane])))
        for node in body
    ):
        return "a branch in its body tests what differs per lane"
    if not is_vectorizable_map(state, kernel, 1):
        return "the vectorizer refuses its body (an inner map, a library node or per-lane control flow)"
    if widest > WORD_BYTES // 2:
        return f"elements of {widest} bytes fill a word alone"
    width = WORD_BYTES // widest
    if map_tile_widths(state, kernel, (width,), tile_widths) != (width,):
        return f"{lane} spans fewer than {width} elements"
    if kernel_has_inner_loop(state, kernel) and not extent_divisible_by(state, kernel, width):
        return f"its body holds a loop and {lane}'s extent is not provably divisible by {width}"
    return width


@properties.make_properties
class AutoSpecializeKernels(ppl.Pass):
    """See the module docstring."""

    CATEGORY: str = "Device Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, str] | None:
        """:returns: per kernel ``state/label``, what the pass did or why it left the kernel alone; None without
        kernels."""
        tile_widths = tile_widths_state(pipeline_results)
        report: dict[str, str] = {}
        chosen: list[tuple[SDFGState, nodes.MapEntry, int, str]] = []
        kernels = [
            (state, node)
            for node, state in sdfg.all_nodes_recursive()
            if isinstance(node, nodes.MapEntry) and is_kernel(state, node)
        ]
        for state, kernel in kernels:
            key = f"{state.label}/{kernel.map.label}"
            width = vector_width(state, kernel, tile_widths)
            if isinstance(width, str):
                report[key] = width
            else:
                chosen.append((state, kernel, width, key))
        for state, kernel, width, key in chosen:
            # Fused maps may share the name of a per-element scalar, which nesting one kernel would take for its data
            if not privatize_interior_transients(state.sdfg, state, kernel):
                report[key] = "it shares a temporary with another scope, and a value may pass between them through it"
            else:
                refusal = vectorize(state, kernel, width, key)
                # Timed on CUDA only: on HIP the block stays as picked
                picked = kernel.map.schedule.picked_block is not None
                if refusal is None and picked and get_gpu_backend() == "cuda":
                    block = widened_block(kernel.map, width, WORD_BYTES)
                    kernel.map.schedule = kernel.map.schedule.replace(block_size=tuple(block))
                report[key] = refusal or f"vectorized, {width} elements per thread"
        return report or None


def vectorize(state: SDFGState, kernel: nodes.MapEntry, width: int, key: str) -> str | None:
    """Give each thread of ``kernel`` ``width`` lanes, and return why it did not, if so. The vectorizer marks a map it
    deliberately leaves scalar (:data:`NO_VECTORIZE_MARKER`, with a warning): that decision falls out of body
    flattening, after the scope test, so it is read back here and the kernel stays scalar. The vectorizer
    normalizes every map and WCR of the SDFG it runs on, so it runs on a nested SDFG that holds the kernel alone,
    inlined back after where :class:`InlineSDFG` can."""
    # The vectorizer imports canonicalization, which the codegen (and so this module) is imported under
    from dace.transformation.passes.vectorization.config import TileGroup, VectorizeConfig
    from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeGPUMultiDim, vectorize_alone

    # The loops around keep the dependences of the scalar kernel, which the analysis reads off its element accesses
    label_loops_around(state)
    vectorizer = VectorizeGPUMultiDim(VectorizeConfig(widths=(width,), tile_group=TileGroup.THREAD))
    nested = vectorize_alone(state, kernel, vectorizer, f"{kernel.map.label}_word")
    refusal = None
    if kernel.map.label.endswith(NO_VECTORIZE_MARKER):
        refusal = "the vectorizer left its map scalar (a nested SDFG in its body could not be inlined)"
    elif symbolic.simplify(kernel.map.range[-1][2]) != width:
        # The scope test missed this body; the vectorizer gave the map its unit step back
        refusal = "the vectorizer built no tile for its body"
        warnings.warn(f"AutoSpecializeKernels: leaving kernel {key} scalar: {refusal}", stacklevel=2)
    # A kernel that reads or writes an array only through access nodes in its scope cannot go back: it runs from the nest
    if sdfg_nesting.InlineSDFG.can_be_applied_to(state.sdfg, nested_sdfg=nested):
        sdfg_nesting.InlineSDFG.apply_to(state.sdfg, nested_sdfg=nested, verify=False, save=False)
    return refusal
