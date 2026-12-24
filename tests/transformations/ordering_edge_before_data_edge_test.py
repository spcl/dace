# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A node's first edge need not be its data edge: a saved state lists its edges by connector name, so an ordering edge
(empty memlet, no connector) comes first once the SDFG is loaded again. It also does where a pass orders two nodes before
it wires them."""

import numpy as np

import dace
from dace.libraries.sparse import CSRMV
from dace.sdfg import nodes
from dace.sdfg.graph import SubgraphView
from dace.sdfg.utils import data_in_edges, data_out_edges
from dace.transformation.dataflow import MapReduceFusion, WarpTiling
from dace.transformation.helpers import nest_state_subgraph
from dace.transformation.passes.cpu_specialization.interchange_column_folds import share_maximum


def reloaded(sdfg: dace.SDFG) -> tuple[dace.SDFG, dace.SDFGState]:
    """``sdfg``, of one state, saved and loaded, and its state."""
    loaded = dace.SDFG.from_json(sdfg.to_json())
    (state,) = loaded.states()
    return loaded, state


def the(state: dace.SDFGState, kind: type) -> nodes.Node:
    (node,) = [n for n in state.nodes() if isinstance(n, kind)]
    return node


# Reproducer: the first out-edge of the Reduce was taken for its result, so the map and the Reduce were not fused
def test_the_result_of_a_node_is_found_behind_an_ordering_edge():
    sdfg = dace.SDFG("ordered_reduce")
    sdfg.add_array("a", [4, 5], dace.float64)
    sdfg.add_array("total", [4], dace.float64)
    sdfg.add_array("flag", [1], dace.float64)
    sdfg.add_transient("doubled", [4, 5], dace.float64)
    state = sdfg.add_state()
    _, _, leaving = state.add_mapped_tasklet(
        "double",
        {"i": "0:4", "j": "0:5"},
        {"x": dace.Memlet("a[i, j]")},
        "y = 2 * x",
        {"y": dace.Memlet("doubled[i, j]")},
        external_edges=True,
    )
    (written,) = [e.dst for e in state.out_edges(leaving)]
    reduce = state.add_reduce("lambda p, q: p + q", [1], 0.0)
    state.add_edge(written, None, reduce, None, dace.Memlet("doubled[0:4, 0:5]"))
    done = state.add_tasklet("done", {}, {"o"}, "o = 1.0")
    state.add_edge(done, "o", state.add_write("flag"), None, dace.Memlet("flag[0]"))
    state.add_order(reduce, done)
    state.add_edge(reduce, None, state.add_write("total"), None, dace.Memlet("total[0:4]"))

    assert sdfg.apply_transformations(MapReduceFusion) == 1
    sdfg.validate()
    a, total, flag = np.arange(20.0).reshape(4, 5), np.zeros(4), np.zeros(1)
    sdfg(a=a, total=total, flag=flag)
    np.testing.assert_allclose(total, 2 * a.sum(axis=1))
    assert flag[0] == 1.0


# Reproducer: the reduction was read off the ordering edge, so the nested SDFG's output was a plain write
def test_a_nested_write_keeps_its_reduction_behind_an_ordering_edge():
    sdfg = dace.SDFG("ordered_sum")
    sdfg.add_array("a", [1], dace.float64)
    sdfg.add_array("b", [1], dace.float64)
    state = sdfg.add_state()
    first = state.add_write("b")
    start = state.add_tasklet("start", {}, {"o"}, "o = 1.0")
    state.add_edge(start, "o", first, None, dace.Memlet("b[0]"))
    add = state.add_tasklet("add", {"x"}, {"o"}, "o = x")
    state.add_edge(state.add_read("a"), None, add, "x", dace.Memlet("a[0]"))
    summed = state.add_write("b")
    state.add_edge(add, "o", summed, None, dace.Memlet("b[0]", wcr="lambda p, q: p + q"))
    state.add_order(first, summed)

    sdfg, state = reloaded(sdfg)
    (add,) = [n for n in state.nodes() if isinstance(n, nodes.Tasklet) and n.label == "add"]
    (written,) = [e.dst for e in state.out_edges(add)]
    nested = nest_state_subgraph(sdfg, state, SubgraphView(state, [add, written]))
    (out,) = data_out_edges(state, nested)
    assert out.data.wcr is not None


# Reproducer: "too many values to unpack", every edge of the Reduce was expected to carry data
def test_a_maximum_is_shared_beside_an_ordering_edge():
    sdfg = dace.SDFG("ordered_maximum")
    sdfg.add_array("a", [5, 4], dace.float64)
    sdfg.add_array("column", [4], dace.float64)
    sdfg.add_array("top", [4], dace.float64)
    state = sdfg.add_state()
    reduce = state.add_reduce("lambda p, q: max(p, q)", [0])
    clear = state.add_mapped_tasklet(
        "clear", {"i": "0:4"}, {}, "o = -1e300", {"o": dace.Memlet("top[i]")}, external_edges=True
    )[2]
    state.add_edge(state.add_read("a"), None, reduce, None, dace.Memlet("a[0:5, 0:4]"))
    state.add_edge(reduce, None, state.add_write("top"), None, dace.Memlet("top[0:4]"))
    (cleared,) = [e.dst for e in state.out_edges(clear)]
    state.add_order(cleared, reduce)

    sdfg, state = reloaded(sdfg)
    assert share_maximum(state, "column", "a")
    sdfg.validate()
    (copied,) = [n for n in state.data_nodes() if n.data == "column"]
    (order,) = state.in_edges(copied)
    assert order.data.is_empty() and order.src.data == "top"  # the copy still follows the fill it overwrites


# Reproducer: "Expected 4 or 5 inputs to CSRMV", ordering edges counted as operands
def test_an_ordering_edge_is_no_operand_of_a_sparse_product():
    sdfg = dace.SDFG("ordered_csrmv")
    for name, size, dtype in (("rows", 4, dace.int32), ("cols", 5, dace.int32), ("vals", 5, dace.float64)):
        sdfg.add_array(name, [size], dtype)
    for name in ("x", "y"):
        sdfg.add_array(name, [3], dace.float64)
    state = sdfg.add_state()
    product = CSRMV("product", alpha=1, beta=1)
    operands = {"_a_rows": "rows", "_a_cols": "cols", "_a_vals": "vals", "_b": "x", "_cin": "y"}
    for connector, name in operands.items():
        state.add_edge(state.add_read(name), None, product, connector, dace.Memlet.from_array(name, sdfg.arrays[name]))
    state.add_edge(product, "_c", state.add_write("y"), None, dace.Memlet("y[0:3]"))
    state.add_order(state.add_tasklet("before", {}, {}, "pass", side_effects=True), product)

    sdfg, state = reloaded(sdfg)
    assert len(data_in_edges(state, the(state, CSRMV))) == 5
    sdfg.validate()


# Reproducer: the ordering edge was redirected as a second reader and became a copy of a replicated map's output
def test_an_ordering_edge_does_not_replicate_a_map():
    sdfg = dace.SDFG("ordered_warp")
    sdfg.add_array("a", [8, 64], dace.float64)
    sdfg.add_transient("staged", [64], dace.float64)
    sdfg.add_array("b", [8, 64], dace.float64)
    sdfg.add_array("flag", [8], dace.float64)
    state = sdfg.add_state()
    entry, leaving = state.add_map("rows", {"i": "0:8"}, schedule=dace.ScheduleType.GPU_Device)
    staged = state.add_access("staged")
    first, last = (state.add_map(name, {"j": "0:64"}) for name in ("fill", "drain"))
    fill = state.add_tasklet("fill", {"x"}, {"y"}, "y = x")
    drain = state.add_tasklet("drain", {"x"}, {"y"}, "y = x")
    source, target = state.add_read("a"), state.add_write("b")
    state.add_memlet_path(source, entry, first[0], fill, dst_conn="x", memlet=dace.Memlet("a[i, j]"))
    state.add_memlet_path(fill, first[1], staged, src_conn="y", memlet=dace.Memlet("staged[j]"))
    state.add_memlet_path(staged, last[0], drain, dst_conn="x", memlet=dace.Memlet("staged[j]"))
    state.add_memlet_path(drain, last[1], leaving, target, src_conn="y", memlet=dace.Memlet("b[i, j]"))
    done = state.add_tasklet("done", {}, {"o"}, "o = 1.0")
    state.add_order(staged, done)
    state.add_memlet_path(done, leaving, state.add_write("flag"), src_conn="o", memlet=dace.Memlet("flag[i]"))

    sdfg, state = reloaded(sdfg)
    (rows,) = [n for n in state.nodes() if isinstance(n, nodes.MapEntry) and n.map.label == "rows"]
    WarpTiling.apply_to(sdfg, options={"replicate_maps": True}, mapentry=rows, verify=False)
    fills = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.Tasklet) and n.label == "fill"]
    assert len(fills) == 1


if __name__ == "__main__":
    test_the_result_of_a_node_is_found_behind_an_ordering_edge()
    test_a_nested_write_keeps_its_reduction_behind_an_ordering_edge()
    test_a_maximum_is_shared_beside_an_ordering_edge()
    test_an_ordering_edge_is_no_operand_of_a_sparse_product()
    test_an_ordering_edge_does_not_replicate_a_map()
