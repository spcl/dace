# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``MapEntry.used_symbols_within_scope`` reports the symbols the scope's contents use, as on main: the map's own
range symbols count only where the scope mentions them."""

import dace


def _map_over(range_str: str, write: str = "A[0]") -> dace.SDFG:
    """One map with the given range writing a constant to ``write``."""
    sdfg = dace.SDFG("map_range_symbols")
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_symbol("M", dace.int32)
    sdfg.add_array("A", [20], dace.float64)
    state = sdfg.add_state()

    tasklet = state.add_tasklet("t", {}, {"o"}, "o = 1.0")
    entry, exit_node = state.add_map("m", {"i": range_str})
    exit_node.add_in_connector("IN_A")
    exit_node.add_out_connector("OUT_A")
    state.add_edge(entry, None, tasklet, None, dace.Memlet())
    state.add_edge(tasklet, "o", exit_node, "IN_A", dace.Memlet(write))
    state.add_edge(exit_node, "OUT_A", state.add_write("A"), None, dace.Memlet("A[0]"))
    return sdfg


def test_a_range_symbol_the_scope_does_not_mention_is_not_reported():
    """Only the range names ``N``; the scope's contents do not, so the scope does not use it."""
    sdfg = _map_over("0:N")
    entry = next(n for n in next(iter(sdfg.states())).nodes() if isinstance(n, dace.nodes.MapEntry))
    assert "N" not in entry.used_symbols_within_scope(next(iter(sdfg.states())), all_symbols=True)


def test_symbols_the_scope_mentions_are_reported():
    """A memlet inside the scope names ``M`` and ``N``."""
    sdfg = _map_over("0:N", write="A[M + N - 1]")
    entry = next(n for n in next(iter(sdfg.states())).nodes() if isinstance(n, dace.nodes.MapEntry))
    assert {"M", "N"} <= entry.used_symbols_within_scope(next(iter(sdfg.states())), all_symbols=True)


def test_map_parameter_is_not_reported():
    """The parameter is defined by the map, not used by it."""
    sdfg = _map_over("0:N")
    entry = next(n for n in next(iter(sdfg.states())).nodes() if isinstance(n, dace.nodes.MapEntry))
    assert "i" not in entry.used_symbols_within_scope(next(iter(sdfg.states())), all_symbols=True)


if __name__ == "__main__":
    test_a_range_symbol_the_scope_does_not_mention_is_not_reported()
    test_symbols_the_scope_mentions_are_reported()
    test_map_parameter_is_not_reported()
