# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Map-bound `i` with an `i + 1` transient stays scope-bound through nesting."""

import warnings

import dace
from dace import symbolic
from dace.transformation.helpers import nest_state_subgraph


def make_nest_sdfg():
    sdfg = dace.SDFG("nest_symbols_probe")
    sdfg.add_symbol("N", dace.int64, predicates=frozenset({dace.symbolic.Predicate.POSITIVE}))
    sdfg.add_symbol("UNUSED", dace.int64)
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_array("B", ["N"], dace.float64)
    state = sdfg.add_state("s0")
    me, mx = state.add_map("m", {"i": "0:N"})
    sdfg.add_transient("__tmp", ["i + 1"], dace.float64)
    acc = state.add_access("__tmp")
    t1 = state.add_tasklet("t1", {"a"}, {"o"}, "o = a + 1")
    t2 = state.add_tasklet("t2", {"a"}, {"o"}, "o = a * 2")
    state.add_memlet_path(state.add_read("A"), me, t1, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_edge(t1, "o", acc, None, dace.Memlet("__tmp[i]"))
    state.add_edge(acc, None, t2, "a", dace.Memlet("__tmp[i]"))
    state.add_memlet_path(t2, mx, state.add_write("B"), src_conn="o", memlet=dace.Memlet("B[i]"))
    return sdfg, state, me


def test_scope_bound_i_and_outer_extent_keep_contract():
    """Map param `i` shaping `__tmp` stays scope-bound with outer `N` intact."""
    sdfg, state, me = make_nest_sdfg()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        node = nest_state_subgraph(sdfg, state, state.scope_subgraph(me), name="probe_nest")
    nsdfg = node.sdfg
    assert "i" not in nsdfg.symbols
    assert "i" not in node.symbol_mapping
    assert nsdfg.symbols["N"] == dace.int64
    assert symbolic.provably_positive(symbolic.symbol("N"), nsdfg.start_block.facts_at())
    assert str(node.symbol_mapping.get("N")) == "N"
    assert tuple(map(str, nsdfg.arrays["__tmp"].shape)) == ("i + 1",)
    sdfg.validate()
    nsdfg.validate()


def test_unused_outer_symbol_stays_outside():
    """An outer symbol nothing in the nest names is not declared or mapped inside."""
    sdfg, state, me = make_nest_sdfg()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        node = nest_state_subgraph(sdfg, state, state.scope_subgraph(me), name="probe_nest")
    nsdfg = node.sdfg
    assert "UNUSED" not in nsdfg.symbols
    assert "UNUSED" not in node.symbol_mapping
    assert "UNUSED" in sdfg.symbols
    sdfg.validate()
    nsdfg.validate()


if __name__ == "__main__":
    test_scope_bound_i_and_outer_extent_keep_contract()
    test_unused_outer_symbol_stays_outside()
