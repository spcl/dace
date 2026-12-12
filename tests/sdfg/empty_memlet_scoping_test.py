# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""An empty memlet only ties a node to its scope; ``misplaced_empty_edges`` finds every other one."""

import dace
from dace.memlet import Memlet
from dace.sdfg import utils as sdutil


def test_scope_ties_are_the_only_empty_edges_in_place():
    sdfg = dace.SDFG("empty_memlet_scoping")
    sdfg.add_array("A", [4, 4], dace.float64)
    state = sdfg.add_state()
    outer_entry, outer_exit = state.add_map("outer", {"i": "0:4"})
    inner_entry, inner_exit = state.add_map("inner", {"j": "0:4"})
    tasklet = state.add_tasklet("t", {}, {"o"}, "o = 1.0")
    state.add_nedge(outer_entry, inner_entry, Memlet())
    state.add_nedge(inner_entry, tasklet, Memlet())
    state.add_memlet_path(tasklet, inner_exit, outer_exit, state.add_write("A"), src_conn="o", memlet=Memlet("A[i, j]"))
    empty_entry, empty_exit = state.add_map("empty", {"k": "0:4"})
    state.add_nedge(empty_entry, empty_exit, Memlet())
    sdfg.validate()
    assert sdutil.misplaced_empty_edges(state) == []

    # Ordering two top-level maps, or two tasklets, is not scoping
    state.add_nedge(outer_exit, empty_entry, Memlet())
    first = state.add_tasklet("first", {}, {}, "")
    second = state.add_tasklet("second", {}, {}, "")
    state.add_nedge(first, second, Memlet())
    misplaced = {(e.src, e.dst) for e in sdutil.misplaced_empty_edges(state)}
    assert misplaced == {(outer_exit, empty_entry), (first, second)}


if __name__ == "__main__":
    test_scope_ties_are_the_only_empty_edges_in_place()
