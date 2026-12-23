# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Regression test: the SDFG -> schedule tree -> SDFG roundtrip must preserve nested SDFG
boundaries and the transiency of their internal arrays.

Bug: nested SDFGs are flattened into the parent tree, their internal transient arrays are
merged into the top-level repository, and the backward conversion re-wraps the parent scope
into a new nested SDFG, promoting those arrays to connectors (transient=False). This changes
array lifetime/sharing and can change numerical results.
"""

import dace


def _make_inner():
    inner = dace.SDFG("inner")
    inner.add_array("x", [1], dace.float32, transient=False)
    inner.add_array("y", [1], dace.float32, transient=False)
    inner.add_array("s", [1], dace.float32, transient=True)  # internal scalar
    st = inner.add_state("compute")
    ax = st.add_access("x")
    ay = st.add_access("y")
    as_read = st.add_access("s")
    as_write = st.add_access("s")
    t = st.add_tasklet("comp", {"xv", "sv"}, {"yv", "sn"}, "yv = xv + sv\nsn = sv + 1.0")
    st.add_edge(ax, None, t, "xv", dace.Memlet("x[0]"))
    st.add_edge(as_read, None, t, "sv", dace.Memlet("s[0]"))
    st.add_edge(t, "yv", ay, None, dace.Memlet("y[0]"))
    st.add_edge(t, "sn", as_write, None, dace.Memlet("s[0]"))
    return inner


def _make_sdfg():
    sdfg = dace.SDFG("parent")
    sdfg.add_array("X", [4], dace.float32)
    sdfg.add_array("Y", [4], dace.float32)
    sdfg.add_array("w", [4], dace.float32, transient=True)
    sdfg.add_array("xin", [1], dace.float32)
    sdfg.add_array("zout", [1], dace.float32)

    st0 = sdfg.add_state("init")
    st = sdfg.add_state("main")
    me, mx = st.add_map("map", {"i": "0:4"})
    x_node = st.add_access("X")
    w_node = st.add_access("w")
    y_node = st.add_access("Y")
    xin_node = st.add_access("xin")
    zout_node = st.add_access("zout")

    # Original nested SDFG inside the map, with its internal scalar 's'
    inner = _make_inner()
    node = st.add_nested_sdfg(inner, ["x"], ["y"])
    st.add_nedge(me, node, dace.Memlet())
    st.add_memlet_path(xin_node, me, node, dst_conn="x", memlet=dace.Memlet("xin[0]"))
    st.add_memlet_path(node, mx, zout_node, src_conn="y", memlet=dace.Memlet("zout[0]"))
    st.add_nedge(node, mx, dace.Memlet())

    # T1/T2: WAW hazard on w inside the map body (forces a StateBoundaryNode)
    t1 = st.add_tasklet("T1", {"xv"}, {"wv"}, "wv = xv")
    st.add_nedge(me, t1, dace.Memlet())
    st.add_memlet_path(x_node, me, t1, dst_conn="xv", memlet=dace.Memlet("X[i]"))
    st.add_memlet_path(t1, mx, w_node, src_conn="wv", memlet=dace.Memlet("w[i]"))

    t2 = st.add_tasklet("T2", {}, {"wv2", "yv"}, "wv2 = 2.0\nyv = 3.0")
    st.add_nedge(me, t2, dace.Memlet())
    st.add_memlet_path(t2, mx, w_node, src_conn="wv2", memlet=dace.Memlet("w[i]"))
    st.add_memlet_path(t2, mx, y_node, src_conn="yv", memlet=dace.Memlet("Y[i]"))

    sdfg.add_edge(st0, st, dace.InterstateEdge())
    return sdfg


def _nested_sdfgs(sdfg):
    return [ns for ns in sdfg.all_sdfgs_recursive() if ns is not sdfg]


def test_roundtrip_preserves_nested_sdfg_internal_transients():
    """A nested SDFG's internal transient scalar must stay internal after the roundtrip."""
    sdfg = _make_sdfg()
    sdfg.validate()

    stree = sdfg.as_schedule_tree()
    rebuilt = stree.as_sdfg(validate=False, simplify=False)

    nested = _nested_sdfgs(rebuilt)
    assert len(nested) == 1, f"Expected the nested SDFG to be preserved, got {len(nested)} nested SDFGs"
    inner = nested[0]
    assert "s" in inner.arrays, "Internal scalar 's' is missing from the nested SDFG"
    assert inner.arrays["s"].transient, "Internal scalar 's' must remain transient (not a connector)"
    assert "s" not in rebuilt.arrays, "Internal scalar 's' must not be duplicated at the top level"


if __name__ == "__main__":
    test_roundtrip_preserves_nested_sdfg_internal_transients()
