# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``drop_dataless_access_nodes`` removes a producer whose only remaining out-edges are ordering edges."""

import numpy as np

import dace
from dace.transformation.passes.canonicalize.loop_distribution import drop_dataless_access_nodes


def producer_chain_with_dead_tail() -> tuple[dace.SDFG, dace.SDFGState]:
    """``t = a + 1`` (ordered before ``o = a - 1`` by an empty edge) feeds ``dead = t * 2``, which nothing reads."""
    sdfg = dace.SDFG("drop_dataless_keeps_connectors")
    for name in ("a", "o"):
        sdfg.add_array(name, [1], dace.float64)
    sdfg.add_array("dead", [1], dace.float64, transient=True)
    sdfg.add_scalar("t", dace.float64, transient=True)
    state = sdfg.add_state()
    a, o, dead, t = state.add_read("a"), state.add_write("o"), state.add_write("dead"), state.add_access("t")
    first = state.add_tasklet("first", {"x"}, {"y"}, "y = x + 1")
    second = state.add_tasklet("second", {"x"}, {"y"}, "y = x * 2")
    last = state.add_tasklet("last", {"x"}, {"y"}, "y = x - 1")
    state.add_edge(a, None, first, "x", dace.Memlet("a[0]"))
    state.add_edge(first, "y", t, None, dace.Memlet("t[0]"))
    state.add_edge(t, None, second, "x", dace.Memlet("t[0]"))
    state.add_edge(second, "y", dead, None, dace.Memlet("dead[0]"))
    state.add_edge(a, None, last, "x", dace.Memlet("a[0]"))
    state.add_edge(last, "y", o, None, dace.Memlet("o[0]"))
    state.add_order(first, last)
    sdfg.validate()
    return sdfg, state


# Reproducer: CloudSC canonicalize "Dangling out-connector __out" in slice_zlcust_682 (v1.2.0 RC): ``value_edges`` counted
# the token edge of a dead producer as a value, so the producer stayed with the out-connector of the pruned store
def test_dead_producer_ordered_by_a_token_leaves_with_its_connector():
    sdfg, state = producer_chain_with_dead_tail()
    drop_dataless_access_nodes(sdfg)
    sdfg.validate()
    assert sorted(n.label for n in state.nodes() if isinstance(n, dace.nodes.Tasklet)) == ["last"]

    a, o = np.full(1, 3.0), np.zeros(1)
    sdfg(a=a, o=o)
    assert o[0] == 2.0


if __name__ == "__main__":
    test_dead_producer_ordered_by_a_token_leaves_with_its_connector()
