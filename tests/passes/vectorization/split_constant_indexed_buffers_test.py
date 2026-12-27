# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``SplitConstantIndexedBuffers``: a small buffer accessed at constant elements becomes one scalar per element."""

import numpy as np

import dace
from dace import graphlib as nx
from dace.sdfg import nodes
from dace.transformation.passes.vectorization.split_constant_indexed_buffers import (
    SplitConstantIndexedBuffers,
    split_constant_indexed_buffer,
)


def buffer_copied_out(name: str) -> dace.SDFG:
    """``B[0, 0] = a[0] * 2; B[1, 0] = a[1] + 1; out[2:4] <- B[0:2, 0]`` -- a fused map's per-iteration buffer."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", [2], dace.float64)
    sdfg.add_array("out", [5], dace.float64)
    sdfg.add_array("B", [2, 1], dace.float64, transient=True)
    state = sdfg.add_state()
    buffer = state.add_access("B")
    for index, code in enumerate(("y = x * 2.0", "y = x + 1.0")):
        tasklet = state.add_tasklet(f"t{index}", {"x"}, {"y"}, code)
        state.add_edge(state.add_read("a"), None, tasklet, "x", dace.Memlet(f"a[{index}]"))
        state.add_edge(tasklet, "y", buffer, None, dace.Memlet(f"B[{index}, 0]"))
    state.add_edge(buffer, None, state.add_write("out"), None, dace.Memlet("B[0:2, 0] -> [2:4]"))
    sdfg.validate()
    return sdfg


def buffers(sdfg: dace.SDFG) -> set[str]:
    return {n.data for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.AccessNode)} - {"a", "out"}


def test_a_buffer_copied_out_by_range_becomes_one_scalar_per_element():
    sdfg = buffer_copied_out("split_buffer_copied_out")
    assert SplitConstantIndexedBuffers().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert "B" not in sdfg.arrays
    split = buffers(sdfg)
    assert len(split) == 2 and all(isinstance(sdfg.arrays[name], dace.data.Scalar) for name in split)

    a = np.array([3.0, 5.0])
    out = np.zeros(5)
    sdfg(a=a, out=out)
    np.testing.assert_array_equal(out, [0.0, 0.0, 6.0, 6.0, 0.0])


def test_a_buffer_read_at_a_symbolic_index_is_left_alone():
    sdfg = buffer_copied_out("split_buffer_symbolic_read")
    sdfg.add_symbol("k", dace.int64)
    state = sdfg.add_state_after(sdfg.start_block)
    tasklet = state.add_tasklet("read", {"x"}, {"y"}, "y = x")
    state.add_edge(state.add_read("B"), None, tasklet, "x", dace.Memlet("B[k, 0]"))
    state.add_edge(tasklet, "y", state.add_write("out"), None, dace.Memlet("out[0]"))
    assert SplitConstantIndexedBuffers().apply_pass(sdfg, {}) is None
    assert "B" in sdfg.arrays


def buffer_into_a_nested_map(name: str) -> dace.SDFG:
    """``B[0] = a[0] * 2; B[1] = a[1] + 1``, then a nested SDFG takes ``B`` whole and its map reads ``B[0]`` and
    ``B[1]`` at every iteration: ``out[i] = B[0] * i + B[1]``. A complex scalar's pair crosses QE ``newdxx_g`` so."""
    inner = dace.SDFG(f"{name}_inner")
    inner.add_symbol("n", dace.int64)
    inner.add_array("pair", [2], dace.float64)
    inner.add_array("result", ["n"], dace.float64)
    body = inner.add_state()
    entry, exit_node = body.add_map("lines", {"i": "0:n"})
    line = body.add_tasklet("line", {"slope", "offset"}, {"y"}, "y = slope * i + offset")
    pair = body.add_read("pair")
    body.add_memlet_path(pair, entry, line, dst_conn="slope", memlet=dace.Memlet("pair[0]"))
    body.add_memlet_path(pair, entry, line, dst_conn="offset", memlet=dace.Memlet("pair[1]"))
    body.add_memlet_path(line, exit_node, body.add_write("result"), src_conn="y", memlet=dace.Memlet("result[i]"))

    sdfg = dace.SDFG(name)
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_array("a", [2], dace.float64)
    sdfg.add_array("out", ["n"], dace.float64)
    sdfg.add_array("B", [2], dace.float64, transient=True)
    state = sdfg.add_state()
    buffer = state.add_access("B")
    for index, code in enumerate(("y = x * 2.0", "y = x + 1.0")):
        tasklet = state.add_tasklet(f"t{index}", {"x"}, {"y"}, code)
        state.add_edge(state.add_read("a"), None, tasklet, "x", dace.Memlet(f"a[{index}]"))
        state.add_edge(tasklet, "y", buffer, None, dace.Memlet(f"B[{index}]"))
    nested = state.add_nested_sdfg(inner, {"pair"}, {"result"}, {"n": "n"})
    state.add_edge(buffer, None, nested, "pair", dace.Memlet("B[0:2]"))
    state.add_edge(nested, "result", state.add_write("out"), None, dace.Memlet("out[0:n]"))
    sdfg.validate()
    return sdfg


def test_a_buffer_a_nested_map_reads_by_element_splits_with_its_connector():
    sdfg = buffer_into_a_nested_map("split_buffer_into_nested_map")
    assert not split_constant_indexed_buffer(sdfg, "B", scopes=True)  # without nested: the nested SDFG refuses

    assert split_constant_indexed_buffer(sdfg, "B", scopes=True, nested=True)
    sdfg.validate()
    (nested,) = [node for node in sdfg.start_block.nodes() if isinstance(node, nodes.NestedSDFG)]
    assert "B" not in sdfg.arrays and "pair" not in nested.sdfg.arrays
    assert all(isinstance(nested.sdfg.arrays[conn], dace.data.Scalar) for conn in nested.in_connectors)
    assert len(nested.in_connectors) == 2

    out = np.zeros(5)
    sdfg(a=np.array([3.0, 5.0]), out=out, n=5)
    np.testing.assert_array_equal(out, 6.0 * np.arange(5) + 6.0)


def buffer_ordered_between_two_nodes() -> dace.SDFG:
    """``B[0] = a[0]; B[1] = a[1]`` at one node of ``B``, an ordering edge to another, which ``out`` reads."""
    sdfg = dace.SDFG("split_buffer_ordered_between_two_nodes")
    sdfg.add_array("a", [2], dace.float64)
    sdfg.add_array("out", [2], dace.float64)
    sdfg.add_array("B", [2], dace.float64, transient=True)
    state = sdfg.add_state()
    written, read = state.add_access("B"), state.add_access("B")
    for index in range(2):
        copy_in = state.add_tasklet(f"in{index}", {"x"}, {"y"}, "y = x")
        state.add_edge(state.add_read("a"), None, copy_in, "x", dace.Memlet(f"a[{index}]"))
        state.add_edge(copy_in, "y", written, None, dace.Memlet(f"B[{index}]"))
        copy_out = state.add_tasklet(f"out{index}", {"x"}, {"y"}, "y = x")
        state.add_edge(read, None, copy_out, "x", dace.Memlet(f"B[{index}]"))
        state.add_edge(copy_out, "y", state.add_write("out"), None, dace.Memlet(f"out[{index}]"))
    state.add_edge(written, None, read, None, dace.Memlet())
    sdfg.validate()
    return sdfg


# Reproducer (qe_cegterg): an ordering edge between two nodes of the buffer was planned at both of its ends and
# removed twice (KeyError in remove_edge)
def test_an_ordering_edge_between_two_nodes_of_the_buffer_orders_their_elements():
    sdfg = buffer_ordered_between_two_nodes()

    assert split_constant_indexed_buffer(sdfg, "B", scopes=True)
    sdfg.validate()

    assert "B" not in sdfg.arrays
    a, out = np.array([3.0, 4.0]), np.zeros(2)
    sdfg(a=a, out=out)
    assert np.array_equal(out, a)


if __name__ == "__main__":
    test_a_buffer_copied_out_by_range_becomes_one_scalar_per_element()
    test_a_buffer_read_at_a_symbolic_index_is_left_alone()
    test_a_buffer_a_nested_map_reads_by_element_splits_with_its_connector()
    test_an_ordering_edge_between_two_nodes_of_the_buffer_orders_their_elements()


def test_a_compile_time_constant_buffer_is_left_alone():
    """CloudSC's fall speeds ``zvqx`` are a constant array (``constants_prop``) the species loop reads at constant
    elements once unrolled; split, its scalars held no values and rain fell at speed 0."""
    sdfg = dace.SDFG("split_buffer_constant")
    sdfg.add_array("out", [2], dace.float64)
    sdfg.add_array("C", [2], dace.float64, transient=True)
    sdfg.add_constant("C", np.array([1.5, 2.5]), sdfg.arrays["C"])
    state = sdfg.add_state()
    constant = state.add_read("C")
    for index in range(2):
        tasklet = state.add_tasklet(f"t{index}", {"x"}, {"y"}, "y = x * 2.0")
        state.add_edge(constant, None, tasklet, "x", dace.Memlet(f"C[{index}]"))
        state.add_edge(tasklet, "y", state.add_write("out"), None, dace.Memlet(f"out[{index}]"))
    sdfg.validate()
    assert SplitConstantIndexedBuffers(scopes=True).apply_pass(sdfg, {}) is None
    assert "C" in sdfg.arrays
    out = np.zeros(2)
    sdfg(out=out)
    np.testing.assert_array_equal(out, [3.0, 5.0])


def test_what_wrote_the_buffer_still_runs_before_all_that_read_it():
    """One access node held both elements, so each writer ran before each reader, and an order between the reader of one
    element and a write elsewhere in the state may rest on it (rk4_ensemble, ``u`` read before its new value)."""
    sdfg = dace.SDFG("split_keeps_the_order")
    sdfg.add_array("a", [2], dace.float64)
    sdfg.add_array("out", [2], dace.float64)
    sdfg.add_array("B", [2], dace.float64, transient=True)
    state = sdfg.add_state()
    buffer = state.add_access("B")
    writers, readers = [], []
    for index in range(2):
        writer = state.add_tasklet(f"write{index}", {"x"}, {"y"}, "y = x * 2.0")
        state.add_edge(state.add_read("a"), None, writer, "x", dace.Memlet(f"a[{index}]"))
        state.add_edge(writer, "y", buffer, None, dace.Memlet(f"B[{index}]"))
        reader = state.add_tasklet(f"read{index}", {"x"}, {"y"}, "y = x + 1.0")
        state.add_edge(buffer, None, reader, "x", dace.Memlet(f"B[{index}]"))
        state.add_edge(reader, "y", state.add_write("out"), None, dace.Memlet(f"out[{index}]"))
        writers.append(writer)
        readers.append(reader)

    assert SplitConstantIndexedBuffers().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    for writer in writers:
        assert set(readers) <= nx.descendants(state.nx, writer)
    out = np.zeros(2)
    sdfg(a=np.array([3.0, 5.0]), out=out)
    np.testing.assert_array_equal(out, [7.0, 11.0])
