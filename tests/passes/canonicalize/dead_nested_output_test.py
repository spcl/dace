# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A nested SDFG whose dead store is removed no longer claims to write the container outside."""

import numpy as np

import dace
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.dead_stores import EliminateDeadStores


def program() -> dace.SDFG:
    """A nested SDFG stores row 2 of ``t``, a tasklet stores row 0, and only rows 0 and 1 are read."""
    body = dace.SDFG("body")
    body.add_array("t", [3], dace.float64)
    inner = body.add_state(is_start_block=True)
    one = inner.add_tasklet("one", {}, {"o"}, "o = 1.0")
    inner.add_edge(one, "o", inner.add_write("t"), None, dace.Memlet("t[2]"))

    sdfg = dace.SDFG("dead_nested_output")
    sdfg.add_array("out", [2], dace.float64)
    sdfg.add_transient("t", [3], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    t = state.add_access("t")
    nest = state.add_nested_sdfg(body, {}, {"t"})
    state.add_edge(nest, "t", t, None, dace.Memlet("t[2]"))
    two = state.add_tasklet("two", {}, {"a", "b"}, "a = 2.0\nb = 3.0")
    state.add_edge(two, "a", t, None, dace.Memlet("t[0]"))
    state.add_edge(two, "b", t, None, dace.Memlet("t[1]"))
    state.add_edge(t, None, state.add_write("out"), None, dace.Memlet("t[0:2] -> out[0:2]"))
    return sdfg


# Reproducer (never remove): the store was guarded by a false condition, lifted away later, and the nested SDFG stayed
# empty with its output memlet (CloudSC zqx0)
def test_a_dead_nested_store_takes_the_output_of_its_nested_sdfg_along():
    sdfg = program()
    EliminateDeadStores().apply_pass(sdfg, {})

    sdfg.validate()
    assert not any(isinstance(item[0], nodes.NestedSDFG) for item in sdfg.all_nodes_recursive())
    out = np.zeros(2)
    sdfg(out=out)
    assert np.array_equal(out, [2.0, 3.0])


if __name__ == "__main__":
    test_a_dead_nested_store_takes_the_output_of_its_nested_sdfg_along()
