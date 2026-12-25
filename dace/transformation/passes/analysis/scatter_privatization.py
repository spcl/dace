# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Device-neutral legality predicates of scatter-reduction privatization.

The CPU lowerings (the ``thread_private`` and ``range_private`` ScatterReduce) and the GPU per-block privatization
(:func:`~dace.transformation.passes.analysis.block_private_scatter.block_private_target`) each give a map's
accumulator a private copy. Whether a copy is legal at all is decided here, once; what each device does with it, and
which operators it combines, stays in its own pass.
"""

from dace import data, dtypes, symbolic
from dace.frontend import operations
from dace.libraries.tileops.nodes.tile_scatter import TileScatter
from dace.sdfg import SDFGState, nodes
from dace.sdfg.utils import get_last_view_node
from dace.symbolic import as_expr

#: Elements of a block-private scatter copy that fit in shared memory; a larger target takes a global slice.
SHARED_PRIVATE_ELEMENTS = 2048

#: Elements of the largest scatter target a block's slice of a global buffer holds.
GLOBAL_PRIVATE_ELEMENTS = 8192

#: Bytes of the largest CPU scatter target a thread copies whole; a larger one takes only the rows the thread writes.
THREAD_PRIVATE_BYTES = 1 << 20

#: Updates a thread makes per element of its private copy before the copy pays: an element is filled with the identity
#: and added back with an atomic, an update without a copy is one atomic.
UPDATES_PER_COPIED_ELEMENT = 2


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


def same_layout(inner: data.Data, outer: data.Data) -> bool:
    """Whether ``inner`` indexes the memory of ``outer`` element for element."""
    if len(inner.shape) != len(outer.shape) or inner.start_offset != outer.start_offset:
        return False
    pairs = list(zip(inner.shape, outer.shape)) + list(zip(inner.strides, outer.strides))
    return all(symbolic.equal(a, b) is True for a, b in pairs)


def indexed_row_scatter(node: TileScatter, redtype: dtypes.ReductionType) -> bool:
    """Whether ``node`` adds the lanes of one tile dimension into the rows its index tile names: the form of
    :class:`~dace.libraries.tileops.nodes.tile_scatter.TileScatter` a private copy of the rows can take."""
    return (
        redtype == dtypes.ReductionType.Sum
        and node.wcr is not None
        and operations.detect_reduction_type(node.wcr) == redtype
        and len(node.widths) == 1
        and list(node.gather_dims) == [0]
    )


def nested_only_reduces(node: nodes.NestedSDFG, conn: str, outer: data.Data, redtype: dtypes.ReductionType) -> bool:
    """Whether ``node`` only folds into its array ``conn``, which holds all of ``outer``: it never reads it, and every
    write folds with ``redtype`` through sequential maps only, from a tasklet, an access node or a nested SDFG that
    does the same. A copy handed in for ``conn`` then takes every write."""
    inner = node.sdfg
    if conn not in inner.arrays or not same_layout(inner.arrays[conn], outer):
        return False
    for region in inner.all_control_flow_regions():
        if any(conn in code.get_free_symbols() for code in region.get_meta_codeblocks()):
            return False
        if any(conn in edge.data.read_symbols() for edge in region.edges()):
            return False
    found = False
    for state in inner.states():
        for access in state.data_nodes():
            if access.data != conn:
                continue
            if any(not e.data.is_empty() for e in state.out_edges(access)):
                return False
            for edge in state.in_edges(access):
                path = state.memlet_path(edge)
                for step in path:
                    if step.data.wcr is None or operations.detect_reduction_type(step.data.wcr) != redtype:
                        return False
                for step in path[:-1]:
                    if not isinstance(step.dst, nodes.MapExit):
                        return False
                    if step.dst.map.schedule not in (dtypes.ScheduleType.Sequential, dtypes.ScheduleType.Default):
                        return False
                leaf = path[0]
                found = True
                if isinstance(leaf.src, nodes.NestedSDFG):
                    if not nested_only_reduces(leaf.src, leaf.src_conn, inner.arrays[conn], redtype):
                        return False
                elif isinstance(leaf.src, TileScatter):
                    if not indexed_row_scatter(leaf.src, redtype):
                        return False
                elif not isinstance(leaf.src, (nodes.Tasklet, nodes.AccessNode)):
                    return False
    return found


__all__ = [
    "SHARED_PRIVATE_ELEMENTS",
    "GLOBAL_PRIVATE_ELEMENTS",
    "THREAD_PRIVATE_BYTES",
    "UPDATES_PER_COPIED_ELEMENT",
    "plain_array",
    "accumulator_scales_with_map",
    "resolve_root_data",
    "map_reads_accumulator",
    "same_layout",
    "nested_only_reduces",
]
