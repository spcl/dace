# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""MapToForLoop moves the map's state into a fresh one before inlining; the move keeps the ordering tokens there.

Reproducer of CloudSC's finalize ``KeyError: '__dep_0'``: the move went through ``remove_node``, which drops the
descriptor of a removed token, so the token's access node reached the inline with no descriptor anywhere.
"""

import numpy as np

import dace
from dace.sdfg import nodes
from dace.transformation.dataflow.map_for_loop import MapToForLoop


def map_beside_ordered_tasklets() -> tuple[dace.SDFG, dace.SDFGState, nodes.MapEntry]:
    """``B[i] = A[i] + 1`` over a map, in one state with ``first -> __dep_0 -> second`` writing ``C``."""
    sdfg = dace.SDFG("map_for_loop_keeps_tokens")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    sdfg.add_array("C", [2], dace.float64)
    state = sdfg.add_state("body")
    _, entry, _ = state.add_mapped_tasklet(
        "add_one",
        {"i": "0:8"},
        {"a": dace.Memlet("A[i]")},
        "b = a + 1",
        {"b": dace.Memlet("B[i]")},
        external_edges=True,
    )
    first = state.add_tasklet("first", {}, {"c": None}, "c = 1.0")
    second = state.add_tasklet("second", {}, {"c": None}, "c = 2.0")
    state.add_edge(first, "c", state.add_write("C"), None, dace.Memlet("C[0]"))
    state.add_edge(second, "c", state.add_write("C"), None, dace.Memlet("C[1]"))
    state.add_dependency(first, second)
    return sdfg, state, entry


# Reproducer (never remove): MapToForLoop(inline_after) moved its state through remove_node, dropping the __dep token
# descriptor; CloudSC finalize KeyError '__dep_0' (ault job 933235, fix d699944afc)
def test_map_to_for_loop_keeps_the_ordering_token_of_the_moved_state():
    sdfg, state, entry = map_beside_ordered_tasklets()
    token = next(n.data for n in state.data_nodes() if n.data.startswith("__dep_"))
    MapToForLoop.apply_to(sdfg, map_entry=entry, options={"inline_after": True})

    undeclared = [(st.label, n.data) for st in sdfg.states() for n in st.data_nodes() if n.data not in st.sdfg.arrays]
    assert not undeclared, undeclared
    assert token in sdfg.arrays
    sdfg.validate()

    a = np.arange(8, dtype=np.float64)
    b = np.zeros(8)
    c = np.zeros(2)
    sdfg(A=a, B=b, C=c)
    assert np.array_equal(b, a + 1) and np.array_equal(c, [1.0, 2.0])


if __name__ == "__main__":
    test_map_to_for_loop_keeps_the_ordering_token_of_the_moved_state()
