# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A map writing a grid's boundary ring through four tasklets has the whole grid as its propagated hull, yet it
overwrites only the ring: a corner written before it is still read (bdf_newton_krylov's Neumann Laplacian)."""

import numpy as np

import dace
from dace.sdfg import nodes, propagation
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import analysis as ap
from dace.transformation.passes.dead_dataflow_elimination import DeadDataflowElimination

N = dace.symbol("N")

RING = {
    "top": "t[0, i + 1]",
    "bottom": "t[N - 1, i + 1]",
    "left": "t[i + 1, 0]",
    "right": "t[i + 1, N - 1]",
}


def corner_then_ring_sdfg() -> tuple[dace.SDFG, dace.SDFGState]:
    """``t[0, 0] = 5``, then (ordered after it) one map writing ``t``'s four edges without corners, then
    ``out = t``."""
    sdfg = dace.SDFG("dde_corner_then_ring")
    sdfg.add_array("out", [N, N], dace.float64)
    sdfg.add_transient("t", [N, N], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    corner = state.add_tasklet("corner", {}, {"o"}, "o = 5.0")
    first = state.add_write("t")
    state.add_edge(corner, "o", first, None, dace.Memlet("t[0, 0]"))
    entry, exit_node = state.add_map("ring", {"i": "0:N - 2"})
    ring = state.add_write("t")
    exit_node.add_in_connector("IN_t")
    exit_node.add_out_connector("OUT_t")
    for side, subset in RING.items():
        tasklet = state.add_tasklet(side, {}, {"o"}, "o = 1.0")
        state.add_nedge(entry, tasklet, dace.Memlet())
        state.add_edge(tasklet, "o", exit_node, "IN_t", dace.Memlet(subset))
    state.add_edge(exit_node, "OUT_t", ring, None, dace.Memlet("t[0:N, 0:N]"))
    # Ordered after the corner, as the frontend's state fusion leaves it
    state.add_nedge(first, entry, dace.Memlet())
    state.add_nedge(ring, state.add_write("out"), dace.Memlet("t[0:N, 0:N] -> [0:N, 0:N]"))
    propagation.propagate_memlets_sdfg(sdfg)
    sdfg.validate()
    return sdfg, state


def test_a_ring_map_does_not_write_the_whole_array():
    sdfg, state = corner_then_ring_sdfg()
    ring_write = next(e for e in state.edges() if isinstance(e.src, nodes.MapExit))
    assert str(ring_write.data.subset) == "0:N, 0:N"
    assert not ap.writes_whole_array(state, ring_write, sdfg.arrays["t"])


def test_a_map_of_one_full_write_writes_the_whole_array():
    sdfg = dace.SDFG("dde_full_map")
    sdfg.add_array("out", [N, N], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    state.add_mapped_tasklet(
        "fill", {"i": "0:N", "j": "0:N"}, {}, "o = 1.0", {"o": dace.Memlet("out[i, j]")}, external_edges=True
    )
    write = next(e for e in state.edges() if isinstance(e.src, nodes.MapExit))
    assert ap.writes_whole_array(state, write, sdfg.arrays["out"])


def test_a_diagonal_map_does_not_write_the_whole_array():
    # Reproducer: tsvc s2102_d_single on the GPU. ``aa[i, i]`` over a map propagates to ``aa[0:N, 0:N]`` with volume N,
    # so the zeroing before it looked overwritten and the simplify of apply_gpu_transformations removed it.
    sdfg = dace.SDFG("dde_diagonal_map")
    sdfg.add_array("aa", [N, N], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    state.add_mapped_tasklet("diag", {"i": "0:N"}, {}, "o = 1.0", {"o": dace.Memlet("aa[i, i]")}, external_edges=True)
    write = next(e for e in state.edges() if isinstance(e.src, nodes.MapExit))
    assert str(write.data.subset) == "0:N, 0:N"
    assert not ap.writes_whole_array(state, write, sdfg.arrays["aa"])


def test_a_corner_the_ring_map_leaves_is_kept():
    sdfg, state = corner_then_ring_sdfg()
    ppl.Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert "corner" in {n.label for n in state.nodes() if isinstance(n, nodes.Tasklet)}
    out = np.zeros((6, 6))
    sdfg(out=out, N=6)
    assert out[0, 0] == 5.0
    assert np.all(out[0, 1:-1] == 1.0) and np.all(out[1:-1, -1] == 1.0)


if __name__ == "__main__":
    test_a_ring_map_does_not_write_the_whole_array()
    test_a_map_of_one_full_write_writes_the_whole_array()
    test_a_diagonal_map_does_not_write_the_whole_array()
    test_a_corner_the_ring_map_leaves_is_kept()
