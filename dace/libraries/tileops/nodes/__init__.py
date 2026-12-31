# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The tile library nodes."""

from collections.abc import Callable

from dace import library
from dace.sdfg import dealias
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import SDFGState
from dace.libraries.standard import block_reduce
from dace.libraries.tileops.dispatch import BLOCK_IMPLEMENTATION, thread_group_refusal
from dace.libraries.tileops.expansions import ExpandTileBlock

from dace.libraries.tileops.nodes.tile_mask_gen import TileMaskGen
from dace.libraries.tileops.nodes.tile_gather import TileGather
from dace.libraries.tileops.nodes.tile_scatter import TileScatter
from dace.libraries.tileops.nodes.tile_binop import TileBinop
from dace.libraries.tileops.nodes.tile_fma import TileFMA
from dace.libraries.tileops.nodes.tile_unop import TileUnop
from dace.libraries.tileops.nodes.tile_ite import TileITE
from dace.libraries.tileops.nodes.tile_reduce import TileReduce
from dace.libraries.tileops.nodes.tile_scan import TileScan
from dace.libraries.tileops.nodes.tile_iota import TileIota
from dace.libraries.tileops.nodes.tile_mma import TileMMA
from dace.libraries.tileops.nodes.masked_copy import MaskedCopyLibraryNode

#: The nodes that move a tile between an array and registers.
TILE_TRANSFER_NODES = (MaskedCopyLibraryNode, TileGather, TileScatter)

#: Every tile library node.
TILE_NODES = (
    *TILE_TRANSFER_NODES,
    TileBinop,
    TileFMA,
    TileIota,
    TileITE,
    TileMaskGen,
    TileMMA,
    TileReduce,
    TileScan,
    TileUnop,
)

for _node in TILE_NODES:
    library.register_expansion(_node, BLOCK_IMPLEMENTATION)(
        type(f"Expand{_node.__name__}Block", (ExpandTileBlock,), {})
    )
    block_reduce.GROUP_NODES.append(_node)
    block_reduce.BLOCK_REFUSALS[_node] = thread_group_refusal


def restate_tile_dims(
    state: SDFGState,
    edge: MultiConnectorEdge,
    old_ndim: int,
    new_ndim: int,
    restated: Callable[[list[int]], list[int]] | None,
) -> None:
    """The container dims the tile gather or scatter at ``edge`` addresses, restated: its lanes and index tiles
    step along the same dims of the restated container, which has more (:data:`~dace.sdfg.dealias.DIM_RESTATERS`)."""
    if new_ndim == old_ndim:
        return
    node = edge.dst if isinstance(edge.dst, TileGather) else edge.src
    if not isinstance(node, (TileGather, TileScatter)):
        return
    if restated is None:
        raise NotImplementedError(f"{node.label}: its container gains dims that do not keep the old ones in order")
    widths = len(node.widths)
    # No dims named: the innermost ones of the old container
    dims = node.src_dims if isinstance(node, TileGather) else node.dst_dims
    dims = restated(list(dims) or list(range(old_ndim - widths, old_ndim)))
    if isinstance(node, TileGather):
        node.src_dims = dims
    else:
        node.dst_dims = dims
    gathered = dict(zip(node.gather_dims, restated(list(node.gather_dims))))
    for index in [e for e in state.in_edges(node) if e.dst_conn in {f"_idx_{d}" for d in gathered}]:
        conn = f"_idx_{gathered[int(index.dst_conn[5:])]}"
        node.remove_in_connector(index.dst_conn)
        node.add_in_connector(conn)
        state.add_edge(index.src, index.src_conn, node, conn, index.data)
        state.remove_edge(index)
    node.gather_dims = sorted(gathered.values())


dealias.DIM_RESTATERS.append(restate_tile_dims)
