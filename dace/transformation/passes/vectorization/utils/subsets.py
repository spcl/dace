# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Subset and memlet rewriting helpers for the vectorization pipeline."""

import copy

import dace
from dace.memlet import Memlet
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.nodes import AccessNode
from dace.subsets import Range


def infer_edge_endpoints(
    edge: MultiConnectorEdge[Memlet], sdfg: dace.SDFG, state: "dace.SDFGState"
) -> tuple[str | None, Range | None, str | None, Range | None]:
    """``(src_name, src_subset, dst_name, dst_subset)`` for a memlet edge, both endpoints inferred."""
    mem = edge.data
    if mem is None:
        raise ValueError(f"infer_edge_endpoints: edge {edge} has no memlet")
    src_an = edge.src if isinstance(edge.src, AccessNode) else None
    dst_an = edge.dst if isinstance(edge.dst, AccessNode) else None
    src_data = src_an.data if src_an is not None else None
    dst_data = dst_an.data if dst_an is not None else None
    src_subset: Range | None = None
    dst_subset: Range | None = None
    if src_an is not None:
        src_subset = an_side_subset(edge, src_an, sdfg, state)
    if dst_an is not None:
        dst_subset = an_side_subset(edge, dst_an, sdfg, state)
    return src_data, src_subset, dst_data, dst_subset


def an_side_subset(edge: MultiConnectorEdge[Memlet], an: AccessNode, sdfg: dace.SDFG, state: "dace.SDFGState") -> Range:
    """Subset belonging to ``an`` on the AN-incident ``edge`` (fresh copy).

    :raises ValueError: When ``edge`` has no memlet or omits ``an``.
    """
    mem = edge.data
    if mem is None:
        raise ValueError(f"an_side_subset: edge {edge} has no memlet")
    if edge.src is not an and edge.dst is not an:
        raise ValueError(f"an_side_subset: AN {an.data!r} is not an endpoint of edge {edge}")
    side = mem.get_src_subset(edge, state) if edge.src is an else mem.get_dst_subset(edge, state)
    if side is not None:
        return copy.deepcopy(side)
    desc = an.desc(sdfg)
    return Range([(0, s - 1, 1) for s in desc.shape])
