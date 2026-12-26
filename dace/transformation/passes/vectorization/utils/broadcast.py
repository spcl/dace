# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Splat a single-element source across a full tile via ``TileGather``."""

from dace import data as dd
from dace import symbolic
from dace.libraries.tileops import TileGather
from dace.memlet import Memlet
from dace.sdfg.graph import Edge
from dace.sdfg.nodes import AccessNode, Node
from dace.sdfg.state import SDFGState


def is_scalar_or_len1_source(state: SDFGState, edge: Edge[Memlet]) -> bool:
    """True when ``edge.src`` reads a Scalar or an all-extent-1 Array."""
    if not isinstance(edge.src, AccessNode):
        return False
    desc = state.sdfg.arrays.get(edge.src.data)
    if desc is None:
        return False
    if isinstance(desc, dd.Scalar):
        return True
    if isinstance(desc, dd.Array):
        try:
            return all(bool(symbolic.simplify(s - 1) == 0) for s in desc.shape)
        except Exception:  # noqa: BLE001
            return False
    return False


def splat_scalar_to_tile(
    state: SDFGState,
    name: str,
    src_node: Node,
    src_conn: str | None,
    src_memlet: Memlet,
    dst_node: Node,
    dst_conn: str | None,
    dst_data: str,
    widths: tuple[int, ...],
) -> TileGather:
    """Wire a ``TileGather(src_kind='Scalar')`` splatting one element into every lane.

    :param state: State to build in.
    :param name: Label for the new node.
    :param src_node: Producer of the single-element value.
    :param src_conn: Source connector on ``src_node``, or ``None``.
    :param src_memlet: Memlet reading that value.
    :param dst_node: Endpoint receiving the full tile.
    :param dst_conn: Destination connector, or ``None``.
    :param dst_data: Name of the ``widths``-shaped tile the result lands in.
    :param widths: Per-tile-dim widths, innermost-last.
    :returns: The inserted node.
    """
    tile_load = TileGather(name=name, widths=widths, src_kind="Scalar")
    state.add_node(tile_load)
    state.add_edge(src_node, src_conn, tile_load, "_src", Memlet.from_memlet(src_memlet))
    tile_subset = ", ".join(f"0:{w}" for w in widths)
    state.add_edge(tile_load, "_dst", dst_node, dst_conn, Memlet(data=dst_data, subset=tile_subset))
    return tile_load
