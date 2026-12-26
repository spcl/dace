# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Sum in a register where a loop of one thread reduces into one element of device memory."""

from dace import SDFG, dtypes
from dace.sdfg import nodes
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import SDFGState
from dace.transformation.dataflow.warp_tiling import accumulate_per_lane


def only_reduces_into(state: SDFGState, entry: nodes.MapEntry, data: str) -> bool:
    """Whether the map at ``entry`` touches ``data`` through one reduction alone, and nothing is ordered behind its
    exit by an edge without data: a read or write in the map would miss the terms the registers hold, and a node
    ordered behind the exit would not wait for their combine."""
    resolutions = {edge.data.wcr for edge in state.scope_subgraph(entry).edges() if edge.data.data == data}
    return (
        len(resolutions) == 1
        and None not in resolutions
        and not any(edge.data.is_empty() for edge in state.out_edges(state.exit_node(entry)))
    )


def accumulate_in_registers(sdfg: SDFG) -> None:
    """Give every sequential map in device code a private partial for each fixed element of global memory it reduces
    into (:func:`~dace.transformation.dataflow.warp_tiling.accumulate_per_lane`): one update of memory when the loop is
    done, not one per iteration."""
    for node, state in list(sdfg.all_nodes_recursive()):
        if not isinstance(node, nodes.MapEntry) or node.map.schedule != dtypes.ScheduleType.Sequential:
            continue
        if not is_devicelevel_gpu(state.sdfg, state, node):
            continue
        for edge in list(state.out_edges(state.exit_node(node))):
            if edge.data.wcr is None or state.sdfg.arrays[edge.data.data].storage != dtypes.StorageType.GPU_Global:
                continue
            if only_reduces_into(state, node, edge.data.data):
                accumulate_per_lane(state, node, edge)
