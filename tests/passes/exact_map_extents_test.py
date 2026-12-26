# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A lowering that flattens or strides a map counts the iterations up to the exact end of its range, not the
approximation beside it (the ``32`` of a tile that ends at ``Min(N, 32)``)."""

import numpy as np

import dace
from dace import symbolic
from dace.libraries.standard.block_reduce import BLOCK_COLLECTIVE_THREADS, stride_over_lanes
from dace.subsets import Range
from dace.transformation.passes.megakernel.grid_stride import to_grid_stride

SIZE, EXACT = 40, 5


def clamped_map(dims: int, name: str) -> tuple[dace.SDFG, dace.SDFGState, dace.nodes.MapEntry]:
    """``out[i, ...] += 1`` over ``0:Min(N, 32)`` in every dimension."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("out", [SIZE] * dims, dace.float64)
    state = sdfg.add_state(is_start_block=True)
    params = ["i", "j"][:dims]
    end = symbolic.SymExpr(symbolic.pystr_to_symbolic("Min(N, 32) - 1"), 31)
    entry, leave = state.add_map("clamped", dict.fromkeys(params, "0:32"))
    entry.map.range = Range([(0, end, 1)] * dims)
    tasklet = state.add_tasklet("one", {}, {"o"}, "o = 1.0")
    state.add_nedge(entry, tasklet, dace.Memlet())
    index = ", ".join(params)
    state.add_memlet_path(
        tasklet,
        leave,
        state.add_write("out"),
        src_conn="o",
        memlet=dace.Memlet(f"out[{index}]", wcr="lambda a, b: a + b"),
    )
    return sdfg, state, entry


def run(sdfg: dace.SDFG, dims: int) -> None:
    out = np.zeros([SIZE] * dims)
    sdfg(out=out, N=EXACT)
    expected = np.zeros_like(out)
    expected[(slice(0, EXACT),) * dims] = 1
    np.testing.assert_array_equal(out, expected)


# Reproducer (never remove): the loop of a grid stride ran to the approximate end of a tile
def test_a_grid_stride_stops_at_the_exact_end() -> None:
    sdfg, state, entry = clamped_map(1, "exact_grid_stride")
    to_grid_stride(state, entry, "0", "1")
    run(sdfg, 1)


# Reproducer (never remove): the lanes of a block split a flat index by the approximate extents
def test_lanes_stop_at_the_exact_end() -> None:
    sdfg, state, entry = clamped_map(2, "exact_lanes")
    stride_over_lanes(state, entry, "lane")
    lanes, lanes_exit = state.add_map("lanes", {"lane": f"0:{BLOCK_COLLECTIVE_THREADS}"})
    (out_edge,) = state.out_edges(state.exit_node(entry))
    state.add_nedge(lanes, entry, dace.Memlet())
    state.add_memlet_path(
        state.exit_node(entry), lanes_exit, out_edge.dst, memlet=out_edge.data, src_conn=out_edge.src_conn
    )
    state.remove_edge(out_edge)
    sdfg.validate()
    run(sdfg, 2)


if __name__ == "__main__":
    test_a_grid_stride_stops_at_the_exact_end()
    test_lanes_stop_at_the_exact_end()
