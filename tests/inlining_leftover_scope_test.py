# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Inlining must never leave a map exit that every scope walk refuses."""

import dace
from dace.transformation.interstate import InlineSDFG


def nested_node_as_sole_exit_feeder() -> tuple[dace.SDFG, dace.SDFGState, dace.nodes.NestedSDFG]:
    """# Reproducer: CloudSC velocity_tendencies' dead short loops.

    A node-less nested SDFG is the sole feeder of its enclosing map's exit. The map still holds other content, so
    inlining cannot delete the emptied scope; removing the nested node leaves the exit without an in-edge and every
    later ``scope_dict`` / ``scope_children`` walk raises "Leftover nodes in queue".
    """
    body = dace.SDFG("empty_body")
    body.add_state("body", is_start_block=True)
    sdfg = dace.SDFG("sole_exit_feeder")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("tmp", [4], dace.float64, transient=True)
    state = sdfg.add_state("state", is_start_block=True)
    entry, exit_node = state.add_map("m", {"i": "0:4"})
    nested = state.add_nested_sdfg(body, {}, {})
    dead = state.add_tasklet("dead", {}, {"o"}, "o = 1.0")
    temp = state.add_access("tmp")
    state.add_edge(entry, None, nested, None, dace.Memlet())
    state.add_edge(nested, None, exit_node, None, dace.Memlet())
    state.add_edge(entry, None, dead, None, dace.Memlet())
    state.add_edge(dead, "o", temp, None, dace.Memlet("tmp[i]"))
    state.add_edge(exit_node, None, state.add_write("A"), None, dace.Memlet())
    return sdfg, state, nested


def test_inlining_the_sole_exit_feeder_keeps_the_scope_walkable() -> None:
    sdfg, state, nested = nested_node_as_sole_exit_feeder()
    InlineSDFG.apply_to(sdfg, nested_sdfg=nested, verify=False)
    state.scope_dict()
    state.scope_children()
    sdfg.validate()
    entries = [node for node in state.nodes() if isinstance(node, dace.nodes.MapEntry)]
    exits = [node for node in state.nodes() if isinstance(node, dace.nodes.MapExit)]
    assert len(entries) == len(exits) == 1, (entries, exits)
    assert state.edges_between(entries[0], exits[0]), "the scope lost its entry-to-exit path"


def test_inlining_the_sole_exit_feeder_of_a_removed_scope() -> None:
    """A map emptied by the inline is still removed outright, not patched with an empty path."""
    body = dace.SDFG("empty_body")
    body.add_state("body", is_start_block=True)
    sdfg = dace.SDFG("emptied_scope")
    sdfg.add_array("A", [4], dace.float64)
    state = sdfg.add_state("state", is_start_block=True)
    entry, exit_node = state.add_map("m", {"i": "0:4"})
    nested = state.add_nested_sdfg(body, {}, {})
    state.add_edge(entry, None, nested, None, dace.Memlet())
    state.add_edge(nested, None, exit_node, None, dace.Memlet())
    state.add_edge(exit_node, None, state.add_write("A"), None, dace.Memlet())
    InlineSDFG.apply_to(sdfg, nested_sdfg=nested, verify=False)
    assert not [node for node in state.nodes() if isinstance(node, (dace.nodes.MapEntry, dace.nodes.MapExit))]
    state.scope_children()
    sdfg.validate()


if __name__ == "__main__":
    test_inlining_the_sole_exit_feeder_keeps_the_scope_walkable()
    test_inlining_the_sole_exit_feeder_of_a_removed_scope()
