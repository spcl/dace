# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``privatize_interior_transients`` renames a shared transient along every edge of its memlet paths, not only the
edges next to its access nodes, and leaves one a nested SDFG updates in place alone."""

import dace
from dace.transformation.passes.privatize_transients import privatize_interior_transients


def copy_into_an_inner_map() -> tuple[dace.SDFG, dace.SDFGState, dace.nodes.MapEntry]:
    """``map i: s = A[i]; map j: t[j] = s; B[i, j] = t[j]`` with the copy ``s -> t`` named by ``t`` through the inner map's entry,
    and ``t`` also used in a later state, so the outer map's scope shares it."""
    sdfg = dace.SDFG("privatize_interior_copy_path")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("B", [4, 3], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    sdfg.add_array("t", [3], dace.float64, transient=True)
    state = sdfg.add_state()
    a, b = state.add_read("A"), state.add_write("B")
    outer_entry, outer_exit = state.add_map("outer", {"i": "0:4"})
    inner_entry, inner_exit = state.add_map("inner", {"j": "0:3"})
    load = state.add_tasklet("load", {"x"}, {"y"}, "y = x")
    s = state.add_access("s")
    t = state.add_access("t")
    state.add_memlet_path(a, outer_entry, load, dst_conn="x", memlet=dace.Memlet("A[i]"))
    state.add_edge(load, "y", s, None, dace.Memlet("s[0]"))
    # The copy is named by its destination along its whole path: ``t[j]``, with ``s[0]`` as the other subset.
    state.add_memlet_path(s, inner_entry, t, memlet=dace.Memlet(data="t", subset="j", other_subset="0"))
    state.add_memlet_path(t, inner_exit, outer_exit, b, memlet=dace.Memlet(data="B", subset="i, j", other_subset="j"))
    later = sdfg.add_state_after(state)
    later.add_nedge(later.add_read("A"), later.add_write("t"), dace.Memlet("A[0:3]"))
    sdfg.validate()
    return sdfg, state, outer_entry


def test_a_copy_through_an_inner_map_entry_is_renamed_along_its_path():
    sdfg, state, outer_entry = copy_into_an_inner_map()
    assert privatize_interior_transients(sdfg, state, outer_entry)
    sdfg.validate()
    inner_names = {n.data for n in state.data_nodes() if state.entry_node(n) is not None}
    assert "t" not in inner_names and "s" in inner_names


def test_a_transient_a_nested_sdfg_updates_in_place_and_stores_outside_keeps_its_name():
    """``map i: t[i] = A[i]; t[i] += 1`` with the update in a nested SDFG: ``t`` leaves the map, it is no temporary."""
    body = dace.SDFG("update")
    body.add_array("t", [4], dace.float64)
    body.add_symbol("i", dace.int64)
    inner = body.add_state()
    add = inner.add_tasklet("add", {"x"}, {"y"}, "y = x + 1.0")
    inner.add_edge(inner.add_read("t"), None, add, "x", dace.Memlet("t[i]"))
    inner.add_edge(add, "y", inner.add_write("t"), None, dace.Memlet("t[i]"))

    sdfg = dace.SDFG("update_in_place")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    sdfg.add_transient("t", [4], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"i": "0:4"})
    load = state.add_tasklet("load", {"x"}, {"y"}, "y = x")
    local, t = state.add_access("t"), state.add_access("t")
    nest = state.add_nested_sdfg(body, ["t"], ["t"], {"i": "i"})
    state.add_memlet_path(state.add_read("A"), entry, load, dst_conn="x", memlet=dace.Memlet("A[i]"))
    state.add_edge(load, "y", local, None, dace.Memlet("t[i]"))
    state.add_edge(local, None, nest, "t", dace.Memlet("t[i]"))
    state.add_memlet_path(nest, exit_node, t, src_conn="t", memlet=dace.Memlet("t[i]"))
    state.add_nedge(t, state.add_write("B"), dace.Memlet("t[0:4]"))
    sdfg.validate()

    assert not privatize_interior_transients(sdfg, state, entry)
    assert local.data == "t"
    sdfg.validate()


def guarded_store(extent: int, guarded: bool) -> tuple[dace.SDFG, dace.SDFGState, dace.nodes.MapEntry]:
    """``map i: t[i] = A[i]; if t[i] < 0: t[i] = 1`` and ``B = t`` after it. ``t`` is a scalar for ``extent`` 1, and the
    second store always runs without ``guarded``."""
    sdfg = dace.SDFG(f"guarded_store_{extent}_{int(guarded)}")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("B", [extent], dace.float64)
    sdfg.add_transient("t", [extent], dace.float64)
    element = "t[i]" if extent > 1 else "t[0]"
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"i": "0:4"})
    load = state.add_tasklet("load", {"x"}, {"y"}, "y = x")
    store = state.add_tasklet("store", {"x"}, {"y"}, "if x < 0: y = 1.0" if guarded else "y = x + 1.0")
    local, t = state.add_access("t"), state.add_access("t")
    state.add_memlet_path(state.add_read("A"), entry, load, dst_conn="x", memlet=dace.Memlet("A[i]"))
    state.add_edge(load, "y", local, None, dace.Memlet(element))
    state.add_edge(local, None, store, "x", dace.Memlet(element))
    state.add_memlet_path(store, exit_node, t, src_conn="y", memlet=dace.Memlet(element, dynamic=guarded))
    state.add_nedge(t, state.add_write("B"), dace.Memlet(f"t[0:{extent}]"))
    sdfg.validate()
    return sdfg, state, entry


# Reproducer: the first store went to a private copy, and ``B`` took what the array held before (correlation on the GPU)
def test_an_array_a_guarded_store_leaves_partly_alone_keeps_its_name():
    sdfg, state, entry = guarded_store(4, guarded=True)
    assert privatize_interior_transients(sdfg, state, entry)
    assert {n.data for n in state.data_nodes()} == {"A", "B", "t"}


def test_a_scalar_a_guarded_store_may_leave_alone_refuses_the_map():
    sdfg, state, entry = guarded_store(1, guarded=True)
    assert not privatize_interior_transients(sdfg, state, entry)
    assert {n.data for n in state.data_nodes()} == {"A", "B", "t"}


def test_a_value_the_last_store_replaces_is_private():
    sdfg, state, entry = guarded_store(4, guarded=False)
    assert privatize_interior_transients(sdfg, state, entry)
    assert {n.data for n in state.data_nodes()} == {"A", "B", "t", "t_0"}
    sdfg.validate()


def test_an_accumulator_another_scope_sets_first_does_not_read_this_one():
    """``map i: t = A[i]; B[i] = t`` beside ``t = 0; map j: t += A[j]; C = t``."""
    sdfg = dace.SDFG("accumulator_of_its_own")
    for name in ("A", "B"):
        sdfg.add_array(name, [4], dace.float64)
    sdfg.add_array("C", [1], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"i": "0:4"})
    load = state.add_tasklet("load", {"x"}, {"y"}, "y = x")
    store = state.add_tasklet("store", {"x"}, {"y"}, "y = x")
    local = state.add_access("t")
    state.add_memlet_path(state.add_read("A"), entry, load, dst_conn="x", memlet=dace.Memlet("A[i]"))
    state.add_edge(load, "y", local, None, dace.Memlet("t[0]"))
    state.add_edge(local, None, store, "x", dace.Memlet("t[0]"))
    state.add_memlet_path(store, exit_node, state.add_write("B"), src_conn="y", memlet=dace.Memlet("B[i]"))

    zero = state.add_tasklet("zero", {}, {"y"}, "y = 0.0")
    start, total = state.add_access("t"), state.add_access("t")
    state.add_edge(zero, "y", start, None, dace.Memlet("t[0]"))
    fold_entry, fold_exit = state.add_map("fold", {"j": "0:4"})
    add = state.add_tasklet("add", {"x"}, {"y"}, "y = x")
    state.add_nedge(start, fold_entry, dace.Memlet())
    state.add_memlet_path(state.add_read("A"), fold_entry, add, dst_conn="x", memlet=dace.Memlet("A[j]"))
    state.add_memlet_path(add, fold_exit, total, src_conn="y", memlet=dace.Memlet("t[0]", wcr="lambda a, b: a + b"))
    state.add_nedge(total, state.add_write("C"), dace.Memlet("t[0]"))
    sdfg.validate()

    assert privatize_interior_transients(sdfg, state, entry)
    assert local.data != "t" and total.data == "t"
    sdfg.validate()


if __name__ == "__main__":
    test_a_copy_through_an_inner_map_entry_is_renamed_along_its_path()
    test_a_transient_a_nested_sdfg_updates_in_place_and_stores_outside_keeps_its_name()
    test_an_array_a_guarded_store_leaves_partly_alone_keeps_its_name()
    test_a_scalar_a_guarded_store_may_leave_alone_refuses_the_map()
    test_a_value_the_last_store_replaces_is_private()
    test_an_accumulator_another_scope_sets_first_does_not_read_this_one()
