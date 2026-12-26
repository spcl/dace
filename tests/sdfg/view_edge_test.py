# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``get_view_edge`` on a view with no in-edges and several out-edges."""

import dace
from dace import data
from dace.sdfg import utils as sdutil


def view_read_twice(bind: bool):
    sdfg = dace.SDFG("view_read_twice")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_view("V", [4], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    state = sdfg.add_state()
    a, v, b = state.add_access("A"), state.add_access("V"), state.add_access("B")
    state.add_edge(v, "views" if bind else None, a, None, dace.Memlet("A[0:4]"))
    state.add_nedge(v, b, dace.Memlet("V[0:4]"))
    return state, v


def test_view_without_in_edges_returns_its_views_edge():
    # Reproducer: Tactics blocker 8, IndexError on in_edges[0] for a view with 0 in-edges and 2 out-edges
    state, v = view_read_twice(bind=True)
    assert isinstance(v.desc(state.sdfg), data.View)
    edge = sdutil.get_view_edge(state, v)
    assert edge is not None and edge.src_conn == "views" and edge.dst.data == "A"


def test_view_without_in_edges_or_views_connector_is_invalid():
    state, v = view_read_twice(bind=False)
    assert sdutil.get_view_edge(state, v) is None


if __name__ == "__main__":
    test_view_without_in_edges_returns_its_views_edge()
    test_view_without_in_edges_or_views_connector_is_invalid()
