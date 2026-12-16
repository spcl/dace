# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Device-neutral legality predicates of scatter-reduction privatization.

The CPU passes (:class:`~dace.transformation.passes.privatize_scatter_reduction.PrivatizeScatterReduction`,
:func:`~dace.transformation.passes.cpu_specialization.range_privatize_scatter_reductions.range_private_accumulators`)
and the GPU per-block privatization
(:func:`~dace.transformation.passes.analysis.block_private_scatter.block_private_target`) each give a map's
accumulator a private copy. Whether a copy is legal at all is decided here, once; what each device does with it, and
which operators it combines, stays in its own pass.
"""

from dace import data
from dace.sdfg import SDFGState, nodes
from dace.sdfg.utils import get_last_view_node
from dace.symbolic import as_expr

#: Elements of a block-private scatter copy that fit in shared memory; a larger target takes a global slice.
SHARED_PRIVATE_ELEMENTS = 2048

#: Elements of the largest scatter target a block's slice of a global buffer holds.
GLOBAL_PRIVATE_ELEMENTS = 8192


def plain_array(desc: data.Data) -> bool:
    """Whether ``desc`` is a plain array with no start offset, so a copy of ``total_size`` elements takes its strides."""
    return type(desc) is data.Array and desc.start_offset == 0


def accumulator_scales_with_map(desc: data.Data, map_entry: nodes.MapEntry) -> bool:
    """True if the accumulator's size shares a symbol with the map's range, so a private copy per thread
    costs ``T`` times the iteration space (``bins[ip[i]] += src[i]`` with ``bins`` of length ``N``: 96 private
    ``N``-element copies, a stack overflow or a blown memory cap at large ``N``). Privatisation pays only for
    a histogram whose bin count is independent of the iteration count; such an accumulator keeps the atomic."""
    range_symbols = {str(s) for s in map_entry.map.range.free_symbols}
    return bool(range_symbols & {str(s) for s in as_expr(desc.total_size).free_symbols})


def resolve_root_data(state: SDFGState, node: nodes.AccessNode) -> str:
    """The underlying array name ``node`` ultimately accesses: follow a View chain to its
    root viewed AccessNode (:func:`~dace.sdfg.utils.get_last_view_node`), else ``node``'s
    own ``data``. A plain array resolves to itself; a View (or a chain of Views) resolves
    to the concrete array it aliases, so a self-referential accumulator read *through a
    View* is not missed by a name-only comparison."""
    root = get_last_view_node(state, node)
    return root.data if root is not None else node.data


def map_reads_accumulator(state: SDFGState, map_entry: nodes.MapEntry, name: str) -> bool:
    """True if ``map_entry`` reads the array ``name``, directly or through a View. A private copy starts at the
    identity, so such a read would miss the live contribution. Empty (ordering) memlets move no data."""
    for edge in state.in_edges(map_entry):
        if edge.data.is_empty():
            continue
        if edge.data.data == name or (
            isinstance(edge.src, nodes.AccessNode) and resolve_root_data(state, edge.src) == name
        ):
            return True
    return False


__all__ = [
    "SHARED_PRIVATE_ELEMENTS",
    "GLOBAL_PRIVATE_ELEMENTS",
    "plain_array",
    "accumulator_scales_with_map",
    "resolve_root_data",
    "map_reads_accumulator",
]
