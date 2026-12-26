# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""LoopToMap on a loop body with an access node that moves no data."""

import numpy as np

import dace
from dace import graphlib
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate.loop_to_map import LoopToMap


def loop_with_an_order_only_node(ordered_after_a_write: bool) -> dace.SDFG:
    """``b[i] = 2 * a[i]`` in a loop, where ``buf`` has no data edge and orders the copy ``c[i] = b[i]``."""
    sdfg = dace.SDFG(f"order_only_node_{ordered_after_a_write}")
    for name in "abc":
        sdfg.add_array(name, [8], dace.float64)
    sdfg.add_transient("buf", [8], dace.float64)
    loop = LoopRegion("loop", "i < 8", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    double = body.add_tasklet("double", {"x"}, {"y"}, "y = 2 * x")
    copy = body.add_tasklet("copy", {"x"}, {"y"}, "y = x")
    written, buf, read = body.add_access("b"), body.add_access("buf"), body.add_access("b")
    body.add_edge(body.add_access("a"), None, double, "x", dace.Memlet("a[i]"))
    body.add_edge(double, "y", written, None, dace.Memlet("b[i]"))
    if ordered_after_a_write:
        body.add_nedge(written, buf, dace.Memlet())
        body.add_nedge(buf, read, dace.Memlet())
        body.add_edge(read, None, copy, "x", dace.Memlet("b[i]"))
    else:
        body.remove_node(read)
        body.add_nedge(buf, copy, dace.Memlet())
        body.add_edge(written, None, copy, "x", dace.Memlet("b[i]"))
    body.add_edge(copy, "y", body.add_access("c"), None, dace.Memlet("c[i]"))
    sdfg.validate()
    return sdfg


def check_lift(ordered_after_a_write: bool) -> None:
    sdfg = loop_with_an_order_only_node(ordered_after_a_write)
    assert sdfg.apply_transformations(LoopToMap) == 1
    sdfg.validate()
    found = [(node, state) for node, state in sdfg.all_nodes_recursive() if isinstance(node, nodes.CodeNode)]
    tasklets = {node.label: (node, state) for node, state in found if isinstance(node, nodes.Tasklet)}
    double, body = tasklets["double"]
    copy = tasklets["copy"][0]
    assert "buf" not in [node.data for node in body.data_nodes()]
    assert graphlib.has_path(body.nx, double, copy)
    a = np.arange(8.0)
    b, c = np.zeros(8), np.zeros(8)
    sdfg(a=a, b=b, c=c)
    assert np.array_equal(b, 2 * a) and np.array_equal(c, 2 * a), (b, c)


def test_a_source_that_only_orders_is_left_out_of_the_nest():
    check_lift(ordered_after_a_write=False)


def test_the_order_through_a_node_without_data_stays():
    check_lift(ordered_after_a_write=True)


if __name__ == "__main__":
    test_a_source_that_only_orders_is_left_out_of_the_nest()
    test_the_order_through_a_node_without_data_stays()
