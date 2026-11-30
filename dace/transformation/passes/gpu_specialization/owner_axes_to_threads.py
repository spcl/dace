# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Give each thread of a kernel the elements it accumulates into, so the accumulation needs no atomic.

A kernel over ``(nt, na, ig)`` accumulating ``rhoc[nl[ig]] += aux2(na, ig)`` (QE ``addusxx_g``, ``nl`` declared
``INJECTIVE``) updates each element of ``rhoc`` from every ``(nt, na)``: one device atomic per update. When every
write-conflict-resolved output of a kernel is owned by the same of its axes (:mod:`~dace.transformation.passes.
analysis.owner_axes`: the write index is affine in them, or loaded through an ``INJECTIVE`` array without sentinel) and
the others are reduced, the owner axes stay the kernel's threads and the reduced ones become a ``Sequential`` loop
each thread walks, the CPU's split (:func:`~dace.transformation.passes.split_reduced_axes.split_off_reduced_axes`):
a fixed target element accumulates in a register, and every update is a plain read-modify-write.

Legality: the kernel reads nothing it writes (a reduced iteration would see another one's update), and every
resolution is a sum. Guards inside are fine: a skipped iteration adds nothing. Anything else, and a kernel whose owner
axes provably span fewer threads than the device holds resident (a ``SMALL`` or bounded extent, against the device
query or ``compiler.cuda.device_*``), keeps the thread-block reduction and atomics, which
:class:`~dace.transformation.passes.gpu_specialization.coarsen_scatter_kernels.CoarsenScatterKernels` and
:class:`~dace.transformation.passes.gpu_specialization.privatize_scatter_per_block.PrivatizeScatterPerBlock` serve.
Runs after the offload and before the block size is chosen, which then sees the owner axes alone.
"""

from typing import Any

import sympy

from dace import SDFG, dtypes, properties, symbolic
from dace.frontend.operations import detect_reduction_type
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState, SymbolResolver
from dace.transformation import helpers as xfh
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis.owner_axes import (
    injective_scatters,
    owned_by_iteration,
    reduction_output_params,
)
from dace.transformation.passes.gpu_specialization.block_tile_kernels import is_kernel
from dace.transformation.passes.gpu_specialization.resident_blocks import DeviceLimits, device_limits
from dace.transformation.passes.split_reduced_axes import split_off_reduced_axes


def owner_axes(
    state: SDFGState, kernel: nodes.MapEntry
) -> tuple[set[str], list[tuple[nodes.NestedSDFG, str, str]]] | None:
    """The axes of ``kernel`` that own every element its write-conflict-resolved outputs update, all of them sums,
    with the other axes reduced and no container both read and written, and its injective scatters
    (:func:`~dace.transformation.passes.analysis.owner_axes.injective_scatters`); ``None`` if there are none."""
    from dace.transformation.dataflow.map_fusion_helper import scope_accesses  # Avoid an import cycle

    indexing = reduction_output_params(state, kernel)
    if indexing is None:
        return None
    wcr = [e for e in state.in_edges(state.exit_node(kernel)) if not e.data.is_empty() and e.data.wcr is not None]
    if any(detect_reduction_type(e.data.wcr) != dtypes.ReductionType.Sum for e in wcr):
        return None
    scatters = injective_scatters(state, kernel, indexing)
    scattered = {name for _, _, name in scatters}
    owners = sorted(indexing)
    if not all(e.data.data in scattered if e.data.dynamic else owned_by_iteration(e.data.subset, owners) for e in wcr):
        return None
    reads, writes = scope_accesses(state, kernel, state.exit_node(kernel))
    read, written = {name for name, _ in reads}, {name for name, _ in writes}
    if None in read or None in written or read & written:
        return None
    return indexing, scatters


def too_few_owners(count: Any, facts: symbolic.Facts, limits: list[DeviceLimits]) -> bool:
    """Whether ``count`` owner iterations provably leave the device's resident threads idle."""
    if symbolic.is_small_extent(count, facts):
        return True
    upper = symbolic.numeric_bounds(sympy.sympify(count))[1] if symbolic.issymbolic(count) else count
    if upper is None:
        return False
    limits[:] = limits or [device_limits()]
    return upper < limits[0].resident_threads


@properties.make_properties
class OwnerAxesToThreads(ppl.Pass):
    """Split the reduced axes off every kernel whose threads can own its accumulations (module docstring)."""

    CATEGORY: str = "Device Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Scopes | ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many kernels were split, or ``None`` if none were."""
        kernels = [
            (node, state)
            for node, state in sdfg.all_nodes_recursive()
            if isinstance(node, nodes.MapEntry) and is_kernel(state, node)
        ]
        limits: list[DeviceLimits] = []  # asked for at the first kernel whose owner extent has a bound, once
        return sum(self.split(state, kernel, limits) for kernel, state in kernels) or None

    def split(self, state: SDFGState, kernel: nodes.MapEntry, limits: list[DeviceLimits]) -> bool:
        # Cheapest first: an accumulation leaves the kernel, whose block nothing decided yet
        if not any(e.data.wcr is not None for e in state.in_edges(state.exit_node(kernel))):
            return False
        if kernel.map.gpu_block_size is not None or kernel.map.collapse > 1:
            return False
        if xfh.gpu_map_has_explicit_threadblocks(state, kernel):
            return False
        found = owner_axes(state, kernel)
        if found is None:
            return False
        owners, scatters = found
        sizes = dict(zip(kernel.map.params, kernel.map.range.size()))
        count = sympy.Mul(*(sympy.sympify(sizes[p]) for p in kernel.map.params if p in owners))
        if too_few_owners(count, SymbolResolver().facts_at(state, kernel), limits):
            return False
        names = {e.data.data for e in state.in_edges(state.exit_node(kernel)) if e.data.wcr is not None}
        split_off_reduced_axes(state, kernel, owners, scatters)
        # One thread runs every update of its elements, through the reduced loop and the kernel's exit. Not the edges
        # out of the reduced loop's exit: marked, they would read as distinct per reduced iteration, which they are not
        exit_node = state.exit_node(kernel)
        for edge in state.scope_subgraph(kernel, include_entry=False).edges() + state.out_edges(exit_node):
            reduced_exit = isinstance(edge.src, nodes.MapExit) and edge.src is not exit_node
            if edge.data.wcr is not None and edge.data.data in names and not reduced_exit:
                edge.data.wcr_nonatomic = True
        return True


__all__ = ["OwnerAxesToThreads", "owner_axes"]
