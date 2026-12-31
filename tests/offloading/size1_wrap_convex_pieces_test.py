# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Size-1 wrap pieces stay convex after the access nodes a later piece reads are dropped.

bicgstab's ``rho = dot(...)``, ``beta = rho / rho_prev * ...`` and ``alpha = rho / (r_tilde . v)`` share ``rho`` between
two host regions with a kernel on the path from one to the other. Splitting them while ``rho`` was still in the region
and dropping it afterwards left a piece with a path through the dropped node, and wrapping it formed a cycle.
"""

from ordered_set import OrderedSet

import dace
from dace.transformation.passes.offloading.size1_wrappers import (
    convex_pieces,
    remove_all_outer_access_nodes_from_group,
    wrap_region_in_size1_map,
)


def build() -> tuple[dace.SDFG, dace.SDFGState]:
    sdfg = dace.SDFG("size1_wrap_convex_pieces")
    for name in ("a", "y"):
        sdfg.add_array(name, [1], dace.float64, storage=dace.StorageType.GPU_Global)
    for name in ("rho", "beta"):
        sdfg.add_array(name, [1], dace.float64, transient=True, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("w", [4], dace.float64, transient=True, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    first = state.add_tasklet("first", {"i"}, {"o"}, "o = i + 1")
    scale = state.add_tasklet("scale", {"i"}, {"o"}, "o = 2 * i")
    last = state.add_tasklet("last", {"r", "v"}, {"o"}, "o = r + v")
    rho, beta, w = state.add_access("rho"), state.add_access("beta"), state.add_access("w")
    state.add_edge(state.add_read("a"), None, first, "i", dace.Memlet("a[0]"))
    state.add_edge(first, "o", rho, None, dace.Memlet("rho[0]"))
    state.add_edge(rho, None, scale, "i", dace.Memlet("rho[0]"))
    state.add_edge(scale, "o", beta, None, dace.Memlet("beta[0]"))
    # A kernel between the two host regions: scale feeds it, last reads its result
    entry, exit_ = state.add_map("kernel", {"k": "0:4"}, schedule=dace.ScheduleType.GPU_Device)
    body = state.add_tasklet("body", {"b"}, {"o"}, "o = b")
    entry.add_in_connector("IN_b")
    entry.add_out_connector("OUT_b")
    exit_.add_in_connector("IN_w")
    exit_.add_out_connector("OUT_w")
    state.add_edge(beta, None, entry, "IN_b", dace.Memlet("beta[0]"))
    state.add_edge(entry, "OUT_b", body, "b", dace.Memlet("beta[0]"))
    state.add_edge(body, "o", exit_, "IN_w", dace.Memlet("w[k]"))
    state.add_edge(exit_, "OUT_w", w, None, dace.Memlet("w[0:4]"))
    state.add_edge(rho, None, last, "r", dace.Memlet("rho[0]"))
    state.add_edge(w, None, last, "v", dace.Memlet("w[0]"))
    state.add_edge(last, "o", state.add_write("y"), None, dace.Memlet("y[0]"))
    return sdfg, state


def test_pieces_stay_convex_when_a_shared_access_node_is_dropped() -> None:
    sdfg, state = build()
    partition = OrderedSet(
        n
        for n in state.nodes()
        if not isinstance(n, (dace.nodes.MapEntry, dace.nodes.MapExit)) and state.entry_node(n) is None
    )
    remove_all_outer_access_nodes_from_group(state, partition)
    pieces = convex_pieces(state, partition)
    for piece in pieces:
        wrap_region_in_size1_map(state, piece)
    sdfg.validate()


if __name__ == "__main__":
    test_pieces_stay_convex_when_a_shared_access_node_is_dropped()
