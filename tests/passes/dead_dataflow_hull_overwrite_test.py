# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A map writing a grid's boundary ring through four tasklets has the whole grid as its propagated hull, yet it
overwrites only the ring: a corner written before it is still read (bdf_newton_krylov's Neumann Laplacian)."""

import numpy as np
import pytest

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


@pytest.mark.parametrize("write", ("reduction", "dynamic", "partial", "full"))
def test_a_write_through_a_view_in_a_map_hides_an_earlier_write_only_if_it_fills_the_view(write):
    """Reproducer: the fill of ``A`` was removed, although the map only adds to it (or writes parts of it)."""
    sdfg = dace.SDFG(f"view_in_map_after_fill_{write}")
    sdfg.add_array("A", [8], dace.float64, transient=True)
    sdfg.add_array("result", [8], dace.float64)
    sdfg.add_view("V", [2], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    filled = state.add_mapped_tasklet(
        "fill", {"i": "0:8"}, {}, "out = 5", {"out": dace.Memlet("A[i]")}, external_edges=True
    )[2]
    first = next(edge.dst for edge in state.out_edges(filled))
    entry, exit_node = state.add_map("outer", {"i": "0:4"})
    inner_entry, inner_exit = state.add_map("inner", {"j": "0:1" if write == "partial" else "0:2"})
    tasklet = state.add_tasklet("tasklet", {}, {"out"}, "if i > 1: out = 1" if write == "dynamic" else "out = 1")
    view = state.add_access("V")
    state.add_nedge(first, entry, dace.Memlet())
    state.add_nedge(entry, inner_entry, dace.Memlet())
    state.add_nedge(inner_entry, tasklet, dace.Memlet())
    wcr = "lambda a, b: a + b" if write == "reduction" else None
    memlet = dace.Memlet("V[j]", wcr=wcr, dynamic=write == "dynamic")
    state.add_memlet_path(tasklet, inner_exit, view, src_conn="out", memlet=memlet)
    updated = state.add_access("A")
    state.add_memlet_path(view, exit_node, updated, src_conn="views", memlet=dace.Memlet("A[2*i:2*i + 2]"))
    state.add_nedge(updated, state.add_write("result"), dace.Memlet("A[0:8]"))
    expected = {"reduction": [6] * 8, "dynamic": [5] * 4 + [1] * 4, "partial": [1, 5] * 4, "full": [1] * 8}[write]

    ppl.Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})

    result = np.zeros(8)
    sdfg(result=result)
    assert result.tolist() == expected
    kept = any(
        isinstance(node, dace.nodes.Tasklet) and node.label == "fill" for node, parent in sdfg.all_nodes_recursive()
    )
    assert kept == (write != "full")


if __name__ == "__main__":
    test_a_ring_map_does_not_write_the_whole_array()
    test_a_map_of_one_full_write_writes_the_whole_array()
    test_a_diagonal_map_does_not_write_the_whole_array()
    test_a_corner_the_ring_map_leaves_is_kept()
    for kind in ("reduction", "dynamic", "partial", "full"):
        test_a_write_through_a_view_in_a_map_hides_an_earlier_write_only_if_it_fills_the_view(kind)
