# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""SinkLoadIntoMap: a scalar loaded in the outer map's body moves into the inner map, so the nest collapses."""

import numpy as np

import dace
from dace.sdfg import nodes
from dace.transformation.dataflow.map_collapse import MapCollapse
from dace.transformation.dataflow.sink_load_into_map import SinkLoadIntoMap

N = dace.symbol("N")
M = dace.symbol("M")


def nest(rewrite_source: bool, staged: bool = False) -> dace.SDFG:
    """``Map i { s = x[i]; Map j { y[i, j] = s * 2 [; x[i] = 0] } }`` with ``s`` a transient scalar; ``staged`` stores
    the 0 through a scalar whose memlet into the map exit names that scalar, not ``x``."""
    sdfg = dace.SDFG("sink_load_into_map_nest")
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [N, M], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state()
    outer_entry, outer_exit = state.add_map("outer", dict(i="0:N"))
    inner_entry, inner_exit = state.add_map("inner", dict(j="0:M"))
    x, y = state.add_read("x"), state.add_write("y")
    scalar = state.add_access("s")
    outputs = {"o", "z"} if rewrite_source else {"o"}
    tasklet = state.add_tasklet("scale", {"v"}, outputs, "o = v * 2" + ("\nz = 0" if rewrite_source else ""))
    inner_entry.add_in_connector("IN_s")
    inner_entry.add_out_connector("OUT_s")
    outer_entry.add_in_connector("IN_x")
    outer_entry.add_out_connector("OUT_x")
    state.add_edge(x, None, outer_entry, "IN_x", dace.Memlet("x[0:N]"))
    state.add_edge(outer_entry, "OUT_x", scalar, None, dace.Memlet("x[i] -> s[0]"))
    state.add_edge(scalar, None, inner_entry, "IN_s", dace.Memlet("s[0]"))
    state.add_edge(inner_entry, "OUT_s", tasklet, "v", dace.Memlet("s[0]"))
    state.add_edge(tasklet, "o", inner_exit, "IN_y", dace.Memlet("y[i, j]"))
    inner_exit.add_in_connector("IN_y")
    inner_exit.add_out_connector("OUT_y")
    state.add_edge(inner_exit, "OUT_y", outer_exit, "IN_y", dace.Memlet("y[i, 0:M]"))
    outer_exit.add_in_connector("IN_y")
    outer_exit.add_out_connector("OUT_y")
    state.add_edge(outer_exit, "OUT_y", y, None, dace.Memlet("y[0:N, 0:M]"))
    state.add_edge(outer_entry, None, inner_entry, None, dace.Memlet())
    if rewrite_source:
        written = state.add_write("x")
        if staged:
            sdfg.add_scalar("t", dace.float64, transient=True)
            zero = state.add_access("t")
            state.add_edge(tasklet, "z", zero, None, dace.Memlet("t[0]"))
            state.add_edge(zero, None, inner_exit, "IN_x", dace.Memlet("t[0] -> x[i]"))
        else:
            state.add_edge(tasklet, "z", inner_exit, "IN_x", dace.Memlet("x[i]"))
        inner_exit.add_in_connector("IN_x")
        inner_exit.add_out_connector("OUT_x")
        state.add_edge(inner_exit, "OUT_x", outer_exit, "IN_x", dace.Memlet("x[i]"))
        outer_exit.add_in_connector("IN_x")
        outer_exit.add_out_connector("OUT_x")
        state.add_edge(outer_exit, "OUT_x", written, None, dace.Memlet("x[0:N]"))
    return sdfg


def test_the_load_moves_into_the_inner_map_and_the_nest_collapses():
    sdfg = nest(False)
    sdfg.validate()
    assert sdfg.apply_transformations_repeated(SinkLoadIntoMap, validate=True) == 1
    assert sdfg.apply_transformations_repeated(MapCollapse, validate=True) == 1
    assert len([n for n in sdfg.node(0).nodes() if isinstance(n, nodes.MapEntry)]) == 1
    x, y = np.arange(1.0, 5.0), np.zeros((4, 3))
    sdfg(x=x, y=y, N=4, M=3)
    assert np.allclose(y, 2.0 * x[:, None])


def test_a_source_the_inner_map_writes_keeps_its_load_outside():
    for staged in (False, True):
        assert nest(True, staged).apply_transformations_repeated(SinkLoadIntoMap) == 0


def test_a_stream_read_is_not_repeated_per_inner_iteration():
    sdfg = nest(False)
    sdfg.remove_data("x", validate=False)
    sdfg.add_stream("x", dace.float64, shape=[N], transient=True)
    assert sdfg.apply_transformations_repeated(SinkLoadIntoMap, validate=False) == 0


if __name__ == "__main__":
    test_the_load_moves_into_the_inner_map_and_the_nest_collapses()
    test_a_source_the_inner_map_writes_keeps_its_load_outside()
    test_a_stream_read_is_not_repeated_per_inner_iteration()
