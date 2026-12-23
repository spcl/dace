# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import pytest

import dace


def test_connector_mismatch():
    """Try to detect invalid scopes in SDFG"""
    sdfg = dace.SDFG("a")
    sdfg.add_array("A", [1], dace.float32)

    state = sdfg.add_state()
    me, mx = state.add_map("b", dict(i="0:1"))
    A = state.add_access("A")
    T = state.add_tasklet("T", {"a"}, {}, 'printf("%f", a)')

    me.add_in_connector("IN_a")
    me.add_out_connector("OUT_b")
    state.add_edge(A, None, me, "IN_a", dace.Memlet.from_array(A.data, A.desc(sdfg)))
    state.add_edge(me, "OUT_b", T, "a", dace.Memlet.simple(A, "0"))
    state.add_edge(T, None, mx, None, dace.Memlet())

    with pytest.raises(dace.sdfg.InvalidSDFGError):
        sdfg.validate()


def scope_ordered_after_an_outside_write(scope: str, end: str) -> dace.SDFG:
    """A scope filling ``s``, with an ordering edge from a write of ``w`` outside it into the scope's ``end``."""
    sdfg = dace.SDFG(f"{scope}_ordered_at_{end}")
    sdfg.add_array("s", [8], dace.float64)
    sdfg.add_array("w", [8], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    outer_entry, outer_exit = state.add_map("outer", {"o": "0:1"}) if scope == "nested_map" else (None, None)
    if scope == "consume":
        sdfg.add_stream("stream", dace.float64, transient=True)
        entry, exit_node = state.add_consume("fill", ("p", "4"))
        entry.add_in_connector("IN_stream")
        entry.add_out_connector("OUT_stream")
        state.add_edge(state.add_read("stream"), None, entry, "IN_stream", dace.Memlet("stream[0]"))
        fill = state.add_tasklet("fill", {"a"}, {"out"}, "out = a")
        state.add_edge(entry, "OUT_stream", fill, "a", dace.Memlet("stream[0]"))
        subset = "s[p]"
    else:
        entry, exit_node = state.add_map("fill", {"i": "0:8"})
        if outer_entry is not None:
            state.add_nedge(outer_entry, entry, dace.Memlet())
        fill = state.add_tasklet("fill", {}, {"out"}, "out = 0.0")
        state.add_nedge(entry, fill, dace.Memlet())
        subset = "s[i]"
    write = state.add_tasklet("write", {}, {"out"}, "out = 1.0")
    path = [fill, exit_node, *([outer_exit] if outer_exit is not None else []), state.add_write("s")]
    state.add_memlet_path(*path, src_conn="out", memlet=dace.Memlet(subset))
    if outer_entry is None:
        w = state.add_write("w")
        state.add_edge(write, "out", w, None, dace.Memlet("w[0]"))
        state.add_nedge(w, entry if end == "entry" else exit_node, dace.Memlet())
    else:
        state.add_nedge(outer_entry, write, dace.Memlet())
        state.add_memlet_path(write, outer_exit, state.add_write("w"), src_conn="out", memlet=dace.Memlet("w[o]"))
        state.add_nedge(write, entry if end == "entry" else exit_node, dace.Memlet())
    return sdfg


@pytest.mark.parametrize("scope", ["map", "nested_map", "consume"])
def test_an_edge_from_outside_a_scope_into_its_exit_is_refused(scope):
    """The exit would be in two scopes at once: ``scope_dict`` places it outside its scope, ``scope_children`` lists it
    twice, and a saved SDFG loads with an exit that has lost its map. The order belongs on the scope's entry."""
    with pytest.raises(dace.sdfg.InvalidSDFGError, match="enters the scope exit .* from outside its scope"):
        scope_ordered_after_an_outside_write(scope, "exit").validate()
    scope_ordered_after_an_outside_write(scope, "entry").validate()


if __name__ == "__main__":
    test_connector_mismatch()
    for name in ("map", "nested_map", "consume"):
        test_an_edge_from_outside_a_scope_into_its_exit_is_refused(name)
