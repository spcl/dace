# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Coarsen a kernel whose WCR scatters into a small array, so the block-private copy of that array pays.

A kernel scattering into a small target (``h[idx[i]] += w[i]``, ``s[j] += a[i, j]``) folds per block into a
shared-memory copy and commits it with one global atomic per element (see
:func:`~dace.transformation.passes.gpu_specialization.scatter_reduce_passes.LiftScatterToScatterReduce`). That trades the per-thread global atomics for ``m`` per
block, which only pays when a block covers many more elements than the target has: the kernel is coarsened along
its outermost parameter until a block covers ``COVERAGE`` times the target. A thread already covers the iterations of
the maps it loops over around the write: a loop of unknown trip count is taken to cover enough, and its kernel is
left alone (ls3df's fragment scatter, fused into its density map, ran 64 fragments per thread over a 158-fragment axis).
"""

import math
from typing import Any

from dace import SDFG, SDFGState, properties, symbolic
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.transformation import helpers as xfh
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import block_private_scatter as bps
from dace.transformation.passes.analysis import scatter_privatization
from dace.transformation.passes.gpu_specialization.block_tile_kernels import is_kernel
from dace.transformation.passes.gpu_specialization.coarsen_kernel_threads import CoarsenKernelThreads

#: Elements a block covers per element of the target it commits.
COVERAGE = 16
#: Most elements of the coarsened parameter one thread takes.
MAX_FACTOR = 64


def writes_per_iteration(state: SDFGState, edge: MultiConnectorEdge) -> symbolic.SymbolicType:
    """The writes one iteration of a kernel makes through ``edge``, an edge into its exit: the product of the trip
    counts of the maps nested in the kernel the write leaves through."""
    count = 1
    while isinstance(edge.src, nodes.MapExit):
        count *= edge.src.map.range.num_elements()
        inner = list(state.in_edges_by_connector(edge.src, "IN_" + edge.src_conn[len("OUT_") :]))
        if len(inner) != 1:
            break
        edge = inner[0]
    return count


@properties.make_properties
class CoarsenScatterKernels(ppl.Pass):
    """Coarsen every kernel with a privatizable scatter target (module docstring)."""

    CATEGORY: str = "Device Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Memlets | ppl.Modifies.Symbols

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        kernels = [(s, n) for n, s in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry) and is_kernel(s, n)]
        coarsened = 0
        for state, kernel in kernels:
            if xfh.gpu_map_has_explicit_threadblocks(state, kernel):
                continue
            params = set(kernel.map.params)
            extent = {str(sym) for sym in kernel.map.range.free_symbols}
            edges = [
                e
                for e in state.in_edges(state.exit_node(kernel))
                # A fold the kernel's thread owns (OwnerAxesToThreads) conflicts with no other block
                if e.data.wcr is not None
                and not e.data.wcr_nonatomic
                and (e.data.dynamic or {str(sym) for sym in e.data.subset.free_symbols} & params)
                and bps.fits_shared(state.sdfg, desc := state.sdfg.arrays[e.data.data])
                and bps.block_private_target(state.sdfg, state, kernel, e.data.data, desc)
                # A target sized by the iteration space grows with it: no block holds it once that is large
                and not symbolic.free_symbols_and_functions(desc.total_size) & extent
            ]
            if not edges:
                continue
            # The writes one thread makes into its targets per iteration of the kernel
            counts = [writes_per_iteration(state, e) for e in edges]
            if any(symbolic.issymbolic(c, state.sdfg.constants) for c in counts):
                continue
            per_thread = min(int(c) for c in counts)
            targets = [state.sdfg.arrays[e.data.data] for e in edges]
            # A symbolic size is privatized up to the shared capacity, so the block is sized for that
            size = max(
                scatter_privatization.SHARED_PRIVATE_ELEMENTS
                if symbolic.issymbolic(t.total_size, state.sdfg.constants)
                else int(t.total_size)
                for t in targets
            )
            block = math.prod(int(b) for b in (kernel.map.schedule.block_size or [256]))
            factor = min(MAX_FACTOR, math.ceil(COVERAGE * size / (block * per_thread)))
            if factor < 2:
                continue
            if CoarsenKernelThreads().coarsen(state, kernel, {kernel.map.params[0]: factor}):
                coarsened += 1
        return coarsened or None
