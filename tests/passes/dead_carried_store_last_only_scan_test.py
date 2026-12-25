# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the last-only scan case of :class:`EliminateDeadStores`: a scan read only at its last element
loses its dead stores and keeps its summation order."""

import copy

import numpy as np

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.canonicalize.dead_stores import EliminateDeadStores
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")
M = dace.symbol("M")
K = dace.symbol("K")


def _apply(sdfg) -> int:
    res = Pipeline([EliminateDeadStores(peel=False)]).apply_pass(sdfg, {})
    return (res or {}).get("EliminateDeadStores", 0) or 0


def _num_loops(sdfg) -> int:
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, LoopRegion))


@dace.program
def _two_scans_read_at_last(a: dace.float64[N], b: dace.float64[N], out: dace.float64[2]):
    scan_aa = np.zeros(N, dtype=np.float64)
    scan_ab = np.zeros(N, dtype=np.float64)
    acc_aa = 0.0
    acc_ab = 0.0
    for i in range(N):
        acc_aa = acc_aa + a[i] * a[i]
        acc_ab = acc_ab + a[i] * b[i]
        scan_aa[i] = acc_aa
        scan_ab[i] = acc_ab
    out[0] = scan_aa[N - 1]
    out[1] = scan_ab[N - 1]


@dace.program
def _scan_read_at_middle(a: dace.float64[N], out: dace.float64[2]):
    scan = np.zeros(N, dtype=np.float64)
    acc = 0.0
    for i in range(N):
        acc = acc + a[i]
        scan[i] = acc
    out[0] = scan[N - 1]
    out[1] = scan[N // 2]


@dace.program
def _scan_read_in_loop(a: dace.float64[N], out: dace.float64[N]):
    scan = np.zeros(N, dtype=np.float64)
    acc = 0.0
    for i in range(N):
        acc = acc + a[i]
        scan[i] = acc
        out[i] = scan[i] * 2.0
    out[0] = scan[N - 1]


@dace.program
def _acc_written_after_store(a: dace.float64[N], out: dace.float64[1]):
    scan = np.zeros(N, dtype=np.float64)
    acc = 0.0
    for i in range(N):
        acc = acc + a[i]
        scan[i] = acc
        acc = acc * 0.5
    out[0] = scan[N - 1]


@dace.program
def row_scans_read_at_last(a: dace.float64[N, M], out: dace.float64[N]):
    scan = np.zeros((N, M), dtype=np.float64)
    for row in dace.map[0:N]:
        acc = 0.0
        for col in range(M):
            acc = acc + a[row, col] * a[row, col]
            scan[row, col] = acc
    out[:] = scan[:, M - 1]


@dace.program
def row_scans_read_at_middle(a: dace.float64[N, M], out: dace.float64[N]):
    scan = np.zeros((N, M), dtype=np.float64)
    for row in dace.map[0:N]:
        acc = 0.0
        for col in range(M):
            acc = acc + a[row, col]
            scan[row, col] = acc
    out[:] = scan[:, M // 2]


@dace.program
def row_scans_read_in_loop(a: dace.float64[N, M], out: dace.float64[N, M]):
    scan = np.zeros((N, M), dtype=np.float64)
    for row in dace.map[0:N]:
        acc = 0.0
        for col in range(M):
            acc = acc + a[row, col]
            scan[row, col] = acc
            out[row, col] = scan[row, col] * 2.0
    out[:, M - 1] = scan[:, M - 1]


@dace.program
def triangular_row_scans_read_whole_array(a: dace.float64[5, 5], out: dace.float64[5, 5]):
    scan = np.zeros((5, 5), dtype=np.float64)
    for row in dace.map[0:5]:
        acc = 0.0
        for col in range(5 - row):
            acc = acc + a[row, col]
            scan[row, col] = acc
    out[:] = scan


@dace.program
def shifted_row_scans_with_dynamic_trip(a: dace.float64[5, 5], out: dace.float64[5]):
    scan = np.ones((5, 6), dtype=np.float64)
    for row in dace.map[0:5]:
        acc = 7.0
        for col in range(N):
            acc = acc + a[row, col]
            scan[row, col + 1] = acc
    out[:] = scan[:, N]


@dace.program
def shifted_scan_read_at_last(a: dace.float64[N], out: dace.float64[1]):
    scan = np.zeros(N + 1, dtype=np.float64)
    acc = 0.0
    for i in range(N):
        acc = acc + a[i]
        scan[i + 1] = acc
    out[0] = scan[N]


@dace.program
def shifted_scan_with_dynamic_trip(a: dace.float64[N], out: dace.float64[1]):
    scan = np.ones(N + 1, dtype=np.float64)
    acc = 7.0
    for i in range(N):
        acc = acc + a[i]
        scan[i + 1] = acc
    out[0] = scan[N]


def test_a_scan_stored_one_past_its_iterator_keeps_one_store():
    """``scan[i + 1] = acc`` (an origin-normalized ``for i in range(1, N + 1)``) reads at ``end + 1``."""
    sdfg = shifted_scan_read_at_last.to_sdfg(simplify=True)
    assert _apply(sdfg) == 1
    sdfg.validate()
    a, out = np.random.rand(100), np.zeros(1)
    sdfg(a=a, out=out, N=100)
    assert out[0] == np.cumsum(a)[-1]


def test_zero_trip_shifted_scan_keeps_its_unwritten_value():
    reference = shifted_scan_with_dynamic_trip.to_sdfg(simplify=True)
    reference.name = f"{reference.name}_reference"
    sdfg = shifted_scan_with_dynamic_trip.to_sdfg(simplify=True)
    assert _apply(sdfg) == 1
    sdfg.validate()
    actual, expected = np.zeros(1), np.zeros(1)
    sdfg(a=np.empty(0), out=actual, N=0)
    reference(a=np.empty(0), out=expected, N=0)
    np.testing.assert_array_equal(actual, expected)


def test_zero_trip_nested_shifted_scans_keep_their_unwritten_values():
    reference = shifted_row_scans_with_dynamic_trip.to_sdfg(simplify=True)
    reference.name = f"{reference.name}_reference"
    sdfg = shifted_row_scans_with_dynamic_trip.to_sdfg(simplify=True)
    assert _apply(sdfg) == 1
    sdfg.validate()
    a = np.random.default_rng(83).random((5, 5))
    actual, expected = np.zeros(5), np.zeros(5)
    sdfg(a=a, out=actual, N=0)
    reference(a=a, out=expected, N=0)
    np.testing.assert_array_equal(actual, expected)


def count_scan_stores_in_loops(sdfg: dace.SDFG) -> int:
    count = 0
    for graph in sdfg.all_sdfgs_recursive():
        for loop in graph.all_control_flow_regions():
            if not isinstance(loop, LoopRegion):
                continue
            for state in loop.states():
                count += sum(state.in_degree(node) > 0 for node in state.data_nodes() if node.data == "scan")
    return count


def test_independent_row_scans_keep_only_each_rows_last_store():
    reference = row_scans_read_at_last.to_sdfg(simplify=True)
    reference.name = f"{reference.name}_reference"
    sdfg = row_scans_read_at_last.to_sdfg(simplify=True)
    # The last store of each row sinks, then the zero fill goes: the sunk stores overwrite every element read.
    assert _apply(sdfg) == 2
    assert count_scan_stores_in_loops(sdfg) == 0
    writers = sum(
        state.in_degree(node) for state in sdfg.states() for node in state.data_nodes() if node.data == "scan"
    )
    assert writers == 1
    sdfg.validate()
    a = np.random.default_rng(42).random((7, 5))
    out, expected = np.zeros(7), np.zeros(7)
    cpu_args = dace.config.Config.get("compiler", "cpu", "args") + " -fno-fast-math -ffp-contract=off"
    with dace.config.set_temporary("compiler", "cpu", "args", value=cpu_args):
        reference(a=a, out=expected, N=7, M=5)
        sdfg(a=a, out=out, N=7, M=5)
    np.testing.assert_array_equal(out, expected)


def test_canonicalization_sinks_row_scans_exposed_by_its_later_phases():
    sdfg = row_scans_read_at_last.to_sdfg(simplify=True)
    canonicalize(sdfg)
    assert _apply(sdfg) == 0
    assert count_scan_stores_in_loops(sdfg) == 0
    writers = sum(
        state.in_degree(node) for state in sdfg.states() for node in state.data_nodes() if node.data == "scan"
    )
    assert writers == 1
    sdfg.validate()


def reverse_nested_scan_output(sdfg: dace.SDFG) -> None:
    outputs = []
    for state in sdfg.states():
        for nested in (n for n in state.nodes() if isinstance(n, dace.nodes.NestedSDFG)):
            for out in state.out_edges(nested):
                path = state.memlet_path(out)
                if isinstance(path[-1].dst, dace.nodes.AccessNode) and path[-1].dst.data == "scan":
                    outputs.append(path)
    assert len(outputs) == 1
    for edge in outputs[0]:
        edge.data.other_subset = copy.deepcopy(edge.data.subset)
        edge.data.subset[1] = (M - 1, 0, -1)


def test_non_identity_nested_output_coordinates_are_refused():
    reference = row_scans_read_at_last.to_sdfg(simplify=True)
    reference.name = f"{reference.name}_reference"
    reverse_nested_scan_output(reference)
    reference.validate()
    sdfg = row_scans_read_at_last.to_sdfg(simplify=True)
    reverse_nested_scan_output(sdfg)
    sdfg.validate()
    assert _apply(sdfg) == 0
    a = np.random.default_rng(79).random((7, 5))
    actual, expected = np.zeros(7), np.zeros(7)
    reference(a=a, out=expected, N=7, M=5)
    sdfg(a=a, out=actual, N=7, M=5)
    np.testing.assert_array_equal(actual, expected)


def read_penultimate_parent_column_through_symbol_mapping(sdfg: dace.SDFG) -> None:
    nested = next(
        node
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.NestedSDFG) and "scan" in node.out_connectors
    )
    loop = next(region for region in nested.sdfg.all_control_flow_regions() if isinstance(region, LoopRegion))
    loop.loop_condition = dace.properties.CodeBlock("col < K")
    nested.sdfg.add_symbol("K", dace.int64)
    nested.symbol_mapping["K"] = M
    reads = [
        (state, edge)
        for state in sdfg.states()
        for node in state.data_nodes()
        if node.data == "scan"
        for edge in state.out_edges(node)
        if not edge.data.is_empty()
        and isinstance(state.memlet_path(edge)[-1].dst, dace.nodes.AccessNode)
        and state.memlet_path(edge)[-1].dst.data == "out"
    ]
    assert len(reads) == 1
    state, edge = reads[0]
    edge.data.get_src_subset(edge, state)[1] = (M - 2, M - 2, 1)


def test_child_loop_bound_symbols_are_translated_for_parent_reads():
    reference = row_scans_read_at_last.to_sdfg(simplify=True)
    reference.name = f"{reference.name}_reference"
    read_penultimate_parent_column_through_symbol_mapping(reference)
    reference.validate()
    sdfg = row_scans_read_at_last.to_sdfg(simplify=True)
    read_penultimate_parent_column_through_symbol_mapping(sdfg)
    sdfg.validate()
    assert _apply(sdfg) == 0
    a = np.array([[1.0, 2.0, 4.0]])
    actual, expected = np.zeros(1), np.zeros(1)
    reference(a=a, out=expected, N=1, M=3)
    np.testing.assert_array_equal(expected, [5.0])
    sdfg(a=a, out=actual, N=1, M=3)
    np.testing.assert_array_equal(actual, expected)


def test_row_dependent_last_column_does_not_expand_to_the_whole_scan():
    reference = triangular_row_scans_read_whole_array.to_sdfg(simplify=True)
    reference.name = f"{reference.name}_reference"
    sdfg = triangular_row_scans_read_whole_array.to_sdfg(simplify=True)
    assert _apply(sdfg) == 0
    a = np.random.default_rng(71).random((5, 5))
    actual, expected = np.zeros((5, 5)), np.zeros((5, 5))
    sdfg(a=a, out=actual)
    reference(a=a, out=expected)
    np.testing.assert_array_equal(actual, expected)


def test_row_scans_read_at_another_column_are_refused():
    assert _apply(row_scans_read_at_middle.to_sdfg(simplify=True)) == 0


def test_row_scans_read_in_the_loop_are_refused():
    assert _apply(row_scans_read_in_loop.to_sdfg(simplify=True)) == 0


def test_scans_read_at_last_keep_one_store_and_the_sequential_order():
    sdfg = _two_scans_read_at_last.to_sdfg(simplify=True)
    assert _apply(sdfg) == 2
    sdfg.validate()
    sdfg = _two_scans_read_at_last.to_sdfg(simplify=True)
    canonicalize(sdfg)
    assert _num_loops(sdfg) == 1
    # The scans' zero init is a fill map now (fills stay maps); no map computes the scans
    assert not any(
        isinstance(n, dace.nodes.MapEntry)
        and any(isinstance(m, dace.nodes.Tasklet) and m.in_connectors for m in state.scope_subgraph(n).nodes())
        for n, state in sdfg.all_nodes_recursive()
    )
    a, b, out = np.random.rand(1000), np.random.rand(1000), np.zeros(2)
    sdfg(a=a, b=b, out=out, N=1000)
    # Bit-identical to the sequential cumsum: the summation order is kept
    assert out[0] == np.cumsum(a * a)[-1] and out[1] == np.cumsum(a * b)[-1]


@dace.program
def nest_scan_read_at_last(a: dace.float64[N, M], out: dace.float64[1]):
    scan = np.full(N * M + 1, 5.0, dtype=np.float64)
    acc = 0.0
    for i in range(N):
        for j in range(M):
            acc = acc + a[i, j]
            scan[i * M + j + 1] = acc
    out[0] = scan[N * M]


# Reproducer: a reshaped fold the views' removal delinearized into a nest kept storing its whole scan
def test_a_nest_scan_read_at_last_keeps_one_store_and_pins_the_nest():
    sdfg = nest_scan_read_at_last.to_sdfg(simplify=True)
    assert _apply(sdfg) == 1
    loops = [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, LoopRegion)]
    assert len(loops) == 2 and all(loop.pinned_by for loop in loops)
    a = np.random.default_rng(5).random((7, 9))
    out = np.zeros(1)
    sdfg(a=a, out=out, N=7, M=9)
    assert out[0] == np.cumsum(a.ravel())[-1]
    # An empty level runs no iteration: the scan keeps what it held
    for n, m in ((0, 9), (7, 0)):
        out = np.zeros(1)
        sdfg(a=np.zeros((n, m)), out=out, N=n, M=m)
        assert out[0] == 5.0


@dace.program
def nest_scan_read_on_exit(a: dace.float64[N, M], out: dace.float64[2]):
    scan = np.full(N * M + 1, 5.0, dtype=np.float64)
    acc = 0.0
    for i in range(N):
        for j in range(M):
            acc = acc + a[i, j]
            scan[i * M + j + 1] = acc
    out[0] = scan[N * M]


# Reproducer: cp2k trs4 reads its trace scans on the nest's exit edge, which kept the whole nest's stores
def test_a_nest_scan_read_on_the_exit_edge_keeps_one_store():
    sdfg = nest_scan_read_on_exit.to_sdfg(simplify=True)
    nest = next(node for node in sdfg.nodes() if isinstance(node, LoopRegion))
    exit_edge = sdfg.out_edges(nest)[0]
    sdfg.add_symbol("last", dace.float64)
    exit_edge.data.assignments["last"] = "scan[M * N]"
    put = exit_edge.dst.add_tasklet("put", {}, {"o"}, "o = last")
    exit_edge.dst.add_edge(put, "o", exit_edge.dst.add_write("out"), None, dace.Memlet("out[1]"))
    assert _apply(sdfg) == 1
    for n, m in ((7, 9), (0, 9), (7, 0)):
        a = np.random.default_rng(5).random((n, m))
        out = np.zeros(2)
        sdfg(a=a, out=out, N=n, M=m)
        expected = np.cumsum(a.ravel())[-1] if a.size else 5.0
        assert out[0] == expected and out[1] == expected


def test_scan_read_at_another_index_is_refused():
    assert _apply(_scan_read_at_middle.to_sdfg(simplify=True)) == 0


def test_scan_read_in_the_loop_is_refused():
    assert _apply(_scan_read_in_loop.to_sdfg(simplify=True)) == 0


def test_accumulator_written_after_the_store_is_refused():
    assert _apply(_acc_written_after_store.to_sdfg(simplify=True)) == 0


def _store_named_by_its_source() -> dace.SDFG:
    """``scan[i] = acc`` with the memlet naming ``acc``, so it carries no subset of ``scan``."""
    sdfg = dace.SDFG("sink_last_store_named_by_source")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_array("scan", [N], dace.float64, transient=True)
    sdfg.add_array("acc", [1], dace.float64, transient=True)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("add", {"x", "s"}, {"o"}, "o = s + x")
    acc_in, acc = body.add_read("acc"), body.add_access("acc")
    body.add_edge(body.add_read("a"), None, tasklet, "x", dace.Memlet("a[i]"))
    body.add_edge(acc_in, None, tasklet, "s", dace.Memlet("acc[0]"))
    body.add_edge(tasklet, "o", acc, None, dace.Memlet("acc[0]"))
    body.add_nedge(acc, body.add_write("scan"), dace.Memlet(data="acc", subset="0"))
    tail = sdfg.add_state_after(loop, "tail")
    tail.add_nedge(tail.add_read("scan"), tail.add_write("out"), dace.Memlet("scan[N - 1]", other_subset="0"))
    return sdfg


def test_side_effecting_copy_tasklet_is_not_removed():
    sdfg = _store_named_by_its_source()
    body = next(state for state in sdfg.states() if state.label == "body")
    old_store = next(
        edge for edge in body.edges() if isinstance(edge.dst, dace.nodes.AccessNode) and edge.dst.data == "scan"
    )
    acc, scan = old_store.src, old_store.dst
    body.remove_edge(old_store)
    copy_tasklet = body.add_tasklet("effectful_copy", {"v": None}, {"o": None}, "o = v", side_effects=True)
    body.add_edge(acc, None, copy_tasklet, "v", dace.Memlet("acc[0]"))
    body.add_edge(copy_tasklet, "o", scan, None, dace.Memlet("scan[i]"))
    sdfg.validate()
    assert _apply(sdfg) == 0
    assert copy_tasklet in body.nodes()


def test_store_memlet_naming_its_source_is_refused():
    sdfg = _store_named_by_its_source()
    sdfg.validate()
    body = next(s for s in sdfg.states() if s.label == "body")
    store = next(e for e in body.edges() if isinstance(e.dst, dace.nodes.AccessNode) and e.dst.data == "scan")
    assert store.data.get_dst_subset(store, body) is None
    assert _apply(sdfg) == 0


if __name__ == "__main__":
    test_scans_read_at_last_keep_one_store_and_the_sequential_order()
    test_a_nest_scan_read_at_last_keeps_one_store_and_pins_the_nest()
    test_a_nest_scan_read_on_the_exit_edge_keeps_one_store()
    test_scan_read_at_another_index_is_refused()
    test_scan_read_in_the_loop_is_refused()
    test_accumulator_written_after_the_store_is_refused()
    test_store_memlet_naming_its_source_is_refused()
    test_a_scan_stored_one_past_its_iterator_keeps_one_store()
    test_zero_trip_shifted_scan_keeps_its_unwritten_value()
    test_zero_trip_nested_shifted_scans_keep_their_unwritten_values()
    test_independent_row_scans_keep_only_each_rows_last_store()
    test_canonicalization_sinks_row_scans_exposed_by_its_later_phases()
    test_non_identity_nested_output_coordinates_are_refused()
    test_child_loop_bound_symbols_are_translated_for_parent_reads()
    test_side_effecting_copy_tasklet_is_not_removed()
    test_row_dependent_last_column_does_not_expand_to_the_whole_scan()
    test_row_scans_read_at_another_column_are_refused()
    test_row_scans_read_in_the_loop_are_refused()


def unread_store_of_a_forwarded_value() -> tuple[dace.SDFG, LoopRegion]:
    """``for i: t = 2 * a[i]; dead[i] = t; out[i] = t + 1`` with ``dead`` a transient nothing reads: the store
    ForwardValues leaves behind once it routes the array's in-loop read through the scalar."""
    sdfg = dace.SDFG("unread_store_of_a_forwarded_value")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_array("dead", [N], dace.float64, transient=True)
    sdfg.add_scalar("t", dace.float64, transient=True)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    scale = state.add_tasklet("scale", {"x"}, {"y"}, "y = 2.0 * x")
    shift = state.add_tasklet("shift", {"x"}, {"y"}, "y = x + 1.0")
    t = state.add_access("t")
    state.add_edge(state.add_read("a"), None, scale, "x", dace.Memlet("a[i]"))
    state.add_edge(scale, "y", t, None, dace.Memlet("t[0]"))
    state.add_edge(t, None, state.add_write("dead"), None, dace.Memlet("t[0]", other_subset="i"))
    state.add_edge(t, None, shift, "x", dace.Memlet("t[0]"))
    state.add_edge(shift, "y", state.add_write("out"), None, dace.Memlet("out[i]"))
    sdfg.validate()
    return sdfg, loop


def test_an_unread_store_is_no_scan_and_leaves_the_loop_parallel():
    # Reproducer: CloudSC loop_jl_206 pinned sequential for zdqsicedt, a store nothing read after ForwardValues
    sdfg, loop = unread_store_of_a_forwarded_value()
    # The one change is dead-write elimination dropping the store; no scan sinks it after the loop
    assert _apply(sdfg) == 1
    assert not any(isinstance(n, dace.nodes.AccessNode) and n.data == "dead" for n, _ in sdfg.all_nodes_recursive())
    assert not loop.pinned_by
    a = np.arange(6, dtype=np.float64)
    out = np.zeros(6)
    sdfg(a=a, out=out, N=6)
    assert np.allclose(out, 2.0 * a + 1.0)
