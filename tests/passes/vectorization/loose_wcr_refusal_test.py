# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A loose WCR in one map's body leaves that map scalar, marked before any tile pass runs: the rest still tiles."""

import pytest

import dace
from dace.transformation.passes.vectorization.utils.map_predicates import NO_VECTORIZE_MARKER, mark_maps_no_vectorize
from dace.transformation.passes.vectorization.vectorize_multi_dim import AssertNoBodyWCR

N = 64


def two_maps_one_loose_wcr() -> dace.SDFG:
    """``loose``: its body accumulates into a transient through a WCR edge that stays inside the map (no lifted
    reduction boundary). ``clean``: an elementwise map beside it."""
    sdfg = dace.SDFG("loose_wcr_two_maps")
    for name in ("a", "b", "c"):
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_scalar("acc", dace.float64, transient=True)
    state = sdfg.add_state()

    entry, exit_ = state.add_map("loose", dict(i=f"0:{N}"))
    add = state.add_tasklet("add", {"x"}, {"y"}, "y = x")
    acc = state.add_access("acc")
    copy = state.add_tasklet("copy", {"v"}, {"w"}, "w = v")
    state.add_memlet_path(state.add_read("a"), entry, add, dst_conn="x", memlet=dace.Memlet("a[i]"))
    state.add_edge(add, "y", acc, None, dace.Memlet("acc[0]", wcr="lambda p, q: p + q"))
    state.add_edge(acc, None, copy, "v", dace.Memlet("acc[0]"))
    state.add_memlet_path(copy, exit_, state.add_write("b"), src_conn="w", memlet=dace.Memlet("b[i]"))

    state.add_mapped_tasklet(
        "clean",
        dict(j=f"0:{N}"),
        {"x": dace.Memlet("a[j]")},
        "y = 2 * x",
        {"y": dace.Memlet("c[j]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def test_a_loose_wcr_marks_only_the_map_whose_body_holds_it_scalar():
    sdfg = two_maps_one_loose_wcr()
    with pytest.warns(UserWarning, match=r"leaving map\(s\) \['loose'\] .* un-tiled"):
        assert AssertNoBodyWCR().apply_pass(sdfg, {}) is None
    labels = {n.map.label for n, state in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)}
    assert labels == {"loose" + NO_VECTORIZE_MARKER, "clean_map"}
    assert AssertNoBodyWCR().apply_pass(sdfg, {}) is None


def test_a_map_marked_scalar_no_longer_refuses():
    """The retry after the refusal marks the map scalar; its body is then outside the region to be tiled."""
    sdfg = two_maps_one_loose_wcr()
    assert mark_maps_no_vectorize(sdfg, ("loose",)) == {"loose"}
    assert AssertNoBodyWCR().apply_pass(sdfg, {}) is None


# Reproducer: TSVC s141's outer and inner map were both ``single_state_body_map``; the outer one's loose WCR left the
# inner one scalar too, and the kernel came back with no tile (ault 943630)
def test_a_map_that_shares_the_label_of_a_refused_one_still_tiles():
    sdfg = two_maps_one_loose_wcr()
    maps = [n.map for n, state in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    loose = next(m for m in maps if m.label == "loose")
    for shared in maps:
        shared.label = "m"
    with pytest.warns(UserWarning, match="un-tiled"):
        AssertNoBodyWCR().apply_pass(sdfg, {})
    assert [m.label.endswith(NO_VECTORIZE_MARKER) for m in maps] == [m is loose for m in maps]


if __name__ == "__main__":
    test_a_loose_wcr_marks_only_the_map_whose_body_holds_it_scalar()
    test_a_map_marked_scalar_no_longer_refuses()
    test_a_map_that_shares_the_label_of_a_refused_one_still_tiles()
