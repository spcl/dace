# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of the device-neutral scatter-privatization predicates."""

import dace
from dace import SDFG, Memlet, data, nodes
from dace.transformation.passes.analysis import scatter_privatization as sp


def map_over(read_through: str) -> tuple[dace.SDFGState, nodes.MapEntry]:
    """A map ``B[i] = <read>[i]``, where the read goes straight to ``acc``, through a View of it, or is empty."""
    sdfg = SDFG("scatter_privatization_" + read_through)
    sdfg.add_array("acc", [10], dace.float64)
    sdfg.add_array("other", [10], dace.float64)
    sdfg.add_array("B", [10], dace.float64)
    sdfg.add_view("V", [10], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:10"})
    tasklet = state.add_tasklet("t", {"a"}, {"b"}, "b = a")
    entry.add_in_connector("IN_a")
    entry.add_out_connector("OUT_a")
    state.add_edge(entry, "OUT_a", tasklet, "a", Memlet("other[i]" if read_through == "none" else "acc[i]"))
    if read_through == "view":
        src = state.add_access("V")
        state.add_edge(state.add_access("acc"), None, src, "views", Memlet("acc[0:10]"))
        state.add_edge(src, None, entry, "IN_a", Memlet("V[0:10]"))
    else:
        src = state.add_access("acc" if read_through == "direct" else "other")
        state.add_edge(src, None, entry, "IN_a", Memlet("acc[0:10]" if read_through == "direct" else "other[0:10]"))
    exit_.add_in_connector("IN_b")
    exit_.add_out_connector("OUT_b")
    state.add_edge(tasklet, "b", exit_, "IN_b", Memlet("B[i]"))
    state.add_edge(exit_, "OUT_b", state.add_access("B"), None, Memlet("B[0:10]"))
    return state, entry


def test_direct_read_is_a_read():
    state, entry = map_over("direct")
    assert sp.map_reads_accumulator(state, entry, "acc")


def test_unrelated_read_is_no_read():
    state, entry = map_over("none")
    assert not sp.map_reads_accumulator(state, entry, "acc")


def test_read_through_view_is_a_read():
    # Reproducer: range and block privatization compared names only, so a read of the accumulator through a View
    # slipped past their check and saw the private identity copy
    state, entry = map_over("view")
    assert sp.map_reads_accumulator(state, entry, "acc")


def test_ordering_edge_is_no_read():
    state, entry = map_over("none")
    state.add_nedge(state.add_access("acc"), entry, Memlet())
    assert not sp.map_reads_accumulator(state, entry, "acc")


def test_plain_array_rejects_offset_and_views():
    assert sp.plain_array(data.Array(dace.float64, [4]))
    assert not sp.plain_array(data.Array(dace.float64, [4], start_offset=1))
    assert not sp.plain_array(data.ArrayView(dace.float64, [4]))


def test_accumulator_scales_with_map():
    state, entry = map_over("none")
    n = dace.symbol("N")
    entry.map.range = dace.subsets.Range([(0, n - 1, 1)])
    assert sp.accumulator_scales_with_map(data.Array(dace.float64, [n]), entry)
    assert not sp.accumulator_scales_with_map(data.Array(dace.float64, [dace.symbol("bins")]), entry)


if __name__ == "__main__":
    test_direct_read_is_a_read()
    test_unrelated_read_is_no_read()
    test_read_through_view_is_a_read()
    test_ordering_edge_is_no_read()
    test_plain_array_rejects_offset_and_views()
    test_accumulator_scales_with_map()
