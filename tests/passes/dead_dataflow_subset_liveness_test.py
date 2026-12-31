# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Subset liveness in DeadDataflowElimination: a write into a transient that no later read can see is dead, while
the container (and every write a read covers) stays."""

import numpy as np

import dace
from dace.sdfg import nodes
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes import dead_dataflow_elimination
from dace.transformation.passes.dead_dataflow_elimination import DeadDataflowElimination

N = dace.symbol("N")


def dump_row_sdfg(read_rows: str) -> dace.SDFG:
    """``sink = zeros(N + 1, 4)`` as a fill of row ``N`` and a copy of ``c`` into rows ``0:N``, an accumulation into
    row ``N``, then ``c[read_rows] = sink[read_rows]``."""
    sdfg = dace.SDFG("subset_liveness_" + read_rows.replace(":", "_").replace(" ", "").replace("+", "p"))
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_array("c", [N + 1, 4], dace.float64)
    sdfg.add_array("v", [4], dace.float64)
    sdfg.add_transient("sink", [N + 1, 4], dace.float64)
    state = sdfg.add_state("init", is_start_block=True)
    state.add_mapped_tasklet(
        "dump_fill", {"t": "0:4"}, {}, "o = 0.0", {"o": dace.Memlet("sink[N, t]")}, external_edges=True
    )
    state.add_nedge(state.add_read("c"), state.add_write("sink"), dace.Memlet("c[0:N, 0:4] -> [0:N, 0:4]"))
    state = sdfg.add_state_after(state, "accumulate")
    state.add_mapped_tasklet(
        "dump_add",
        {"t": "0:4"},
        {"a": dace.Memlet("v[t]")},
        "b = a",
        {"b": dace.Memlet("sink[N, t]", wcr="lambda x, y: x + y")},
        external_edges=True,
    )
    state = sdfg.add_state_after(state, "back")
    copy = f"sink[{read_rows}, 0:4] -> [{read_rows}, 0:4]"
    state.add_nedge(state.add_read("sink"), state.add_write("c"), dace.Memlet(copy))
    sdfg.validate()
    return sdfg


def tasklet_labels(sdfg: dace.SDFG) -> set[str]:
    return {n.label for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.Tasklet)}


def test_a_fill_of_rows_no_later_read_sees_is_dead():
    # Reproducer: cp2k_density_matrix_trs4's sink = zeros(3n + 1) fills row 3n, which only += stores touch
    sdfg = dump_row_sdfg("0:N")
    assert "DeadDataflowElimination" in ppl.Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    # A += store reads row N only through a later plain read of it, so it goes too
    assert not {"dump_fill", "dump_add"} & tasklet_labels(sdfg)
    # Only the writes go: the container keeps its shape
    assert "sink" in sdfg.arrays and str(sdfg.arrays["sink"].shape[0]) == "N + 1"
    # Nothing is left to remove, and a pass reporting a change anyway keeps simplify looping
    assert "DeadDataflowElimination" not in ppl.Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    n = 6
    c = np.random.default_rng(1).random((n + 1, 4))
    want = c.copy()
    sdfg(c=c, v=np.ones(4), N=n)
    assert np.allclose(c, want)


def test_the_rebound_symbols_of_an_sdfg_are_walked_once_for_all_its_states():
    # Reproducer: warpx_field_gather (5523 states) spent most of GPU canonicalization re-walking the SDFG per state
    sdfg = dump_row_sdfg("0:N")
    walks = [0]
    original = dead_dataflow_elimination.bound_names

    def counting(target: dace.SDFG) -> set[str]:
        walks[0] += 1
        return original(target)

    dead_dataflow_elimination.bound_names = counting
    try:
        ppl.Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    finally:
        dead_dataflow_elimination.bound_names = original
    assert walks[0] == 1, walks[0]


def test_a_fill_a_later_read_covers_is_kept():
    sdfg = dump_row_sdfg("0:N + 1")
    ppl.Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    assert {"dump_fill", "dump_add"} <= tasklet_labels(sdfg)
    n = 6
    c = np.random.default_rng(2).random((n + 1, 4))
    v = np.random.default_rng(3).random(4)
    want = c.copy()
    want[n] = v
    sdfg(c=c, v=v, N=n)
    assert np.allclose(c, want)


def test_a_write_a_loop_body_reads_on_its_next_trip_is_kept():
    """``for it: c[it] = t[0]; t[0] = c[it] + 1``: the read sits upstream of the write in the state, and the next trip
    runs it after the write."""
    sdfg = dace.SDFG("subset_liveness_loop")
    sdfg.add_array("c", [N], dace.float64)
    sdfg.add_transient("t", [2], dace.float64)
    init = sdfg.add_state("init", is_start_block=True)
    init.add_mapped_tasklet("t_fill", {"q": "0:2"}, {}, "o = 0.0", {"o": dace.Memlet("t[q]")}, external_edges=True)
    loop = dace.sdfg.state.LoopRegion("trips", "it < N", "it", "it = 0", "it = it + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge())
    body = loop.add_state("body", is_start_block=True)
    read, write = body.add_read("t"), body.add_write("t")
    out = body.add_access("c")
    first = body.add_tasklet("take", {"a"}, {"b"}, "b = a")
    body.add_edge(read, None, first, "a", dace.Memlet("t[0]"))
    body.add_edge(first, "b", out, None, dace.Memlet("c[it]"))
    second = body.add_tasklet("bump", {"a"}, {"b"}, "b = a + 1")
    body.add_edge(out, None, second, "a", dace.Memlet("c[it]"))
    body.add_edge(second, "b", write, None, dace.Memlet("t[0]"))
    sdfg.validate()
    ppl.Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    assert "bump" in tasklet_labels(sdfg)
    c = np.zeros(5)
    sdfg(c=c, N=5)
    assert np.allclose(c, np.arange(5))


def test_a_fill_a_loop_bound_read_may_see_is_kept():
    """``for it in 0:N + 1: c[it] = sink[it]``: the read row names the loop variable, so it counts as the whole array."""
    sdfg = dump_row_sdfg("0:N")
    back = next(s for s in sdfg.states() if s.label == "back")
    sdfg.remove_node(back)
    loop = dace.sdfg.state.LoopRegion("rows", "it < N + 1", "it", "it = 0", "it = it + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(next(s for s in sdfg.states() if s.label == "accumulate"), loop, dace.InterstateEdge())
    body = loop.add_state("row", is_start_block=True)
    body.add_nedge(body.add_read("sink"), body.add_write("c"), dace.Memlet("sink[it, 0:4] -> [it, 0:4]"))
    sdfg.validate()
    ppl.Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    assert {"dump_fill", "dump_add"} <= tasklet_labels(sdfg)


def test_a_table_an_interstate_edge_reads_is_kept():
    """Reproducer: CloudSC's melting table ``iphase`` is read only by an interstate assignment
    (``iphase_index = iphase[jm]``); its element writes were removed as unread and the branch read garbage."""
    sdfg = dace.SDFG("subset_liveness_edge_read")
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_transient("table", [3], dace.int64)
    sdfg.add_symbol("k", dace.int64)
    init = sdfg.add_state("init", is_start_block=True)
    init.add_mapped_tasklet(
        "table_fill", {"t": "1:3"}, {}, "o = t", {"o": dace.Memlet("table[t]")}, external_edges=True
    )
    use = sdfg.add_state("use")
    sdfg.add_edge(init, use, dace.InterstateEdge(assignments={"k": "table[2]"}))
    tasklet = use.add_tasklet("store", {}, {"o"}, "o = k")
    use.add_edge(tasklet, "o", use.add_write("out"), None, dace.Memlet("out[0]"))
    sdfg.validate()
    ppl.Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    assert "table_fill" in tasklet_labels(sdfg)
    out = np.zeros(1)
    sdfg(out=out)
    assert out[0] == 2


# Reproducer: removing a dead copy left its source access node without edges, and validation failed with
#  "Isolated node" (redundant_copy_test.py::test_out_failure_no_overlap under simplify)
def test_a_dead_copy_takes_its_source_read_along():
    sdfg = dace.SDFG("subset_liveness_dead_copy")
    sdfg.add_array("a", [5, 5, 5], dace.float32)
    sdfg.add_transient("b", [8, 8], dace.float32)
    sdfg.add_array("c", [5, 5, 5, 5], dace.float32)
    state = sdfg.add_state()
    a, b, c = state.add_access("a"), state.add_access("b"), state.add_access("c")
    state.add_nedge(a, b, dace.Memlet.simple("a", "0, 0:3, 2:5", other_subset_str="5:8, 5:8"))
    state.add_nedge(b, c, dace.Memlet.simple("b", "0:3, 2", other_subset_str="1, 2, 0:3, 4"))
    ppl.Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert a not in state.nodes() and state.in_degree(b) == 0


# Reproducer: a map wrote its last level of a transient out to an access node no later read sees; removing that
#  write left the outer access node without edges, and validation failed with "Isolated node" (vadv under canonicalize)
def test_a_dead_write_out_of_a_map_takes_its_outer_access_node_along():
    sdfg = dace.SDFG("subset_liveness_dead_map_write")
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("c", [N], dace.float64)
    sdfg.add_transient("t", [N, 2], dace.float64)
    init = sdfg.add_state("init", is_start_block=True)
    init.add_mapped_tasklet(
        "seed", {"i": "0:N"}, {"x": dace.Memlet("b[i]")}, "y = x", {"y": dace.Memlet("t[i, 0]")}, external_edges=True
    )
    state = sdfg.add_state_after(init, "use")
    entry, exit_node = state.add_map("level", {"i": "0:N"})
    first = state.add_tasklet("first", {"x"}, {"y"}, "y = x + 1")
    second = state.add_tasklet("second", {"x"}, {"y"}, "y = x - 1")
    inner, outer = state.add_access("t"), state.add_access("t")
    state.add_memlet_path(state.add_read("t"), entry, first, dst_conn="x", memlet=dace.Memlet("t[i, 0]"))
    state.add_edge(first, "y", inner, None, dace.Memlet("t[i, 1]"))
    state.add_memlet_path(inner, second, dst_conn="x", memlet=dace.Memlet("t[i, 1]"))
    state.add_memlet_path(second, exit_node, state.add_write("a"), src_conn="y", memlet=dace.Memlet("a[i]"))
    # A same-container copy out of the map, its subset on the destination side (as the frontend writes it)
    state.add_memlet_path(inner, exit_node, outer, memlet=dace.Memlet("[i, 1] -> t[i, 1]"))
    state.in_edges(outer)[0].data = dace.Memlet("[0:N, 1] -> t[0:N, 1]")
    # A later read of level 0 keeps the container live, so only the write of level 1 is dead
    after = sdfg.add_state_after(state, "after")
    after.add_mapped_tasklet(
        "back", {"i": "0:N"}, {"x": dace.Memlet("t[i, 0]")}, "y = x", {"y": dace.Memlet("c[i]")}, external_edges=True
    )
    sdfg.validate()
    ppl.Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert outer not in state.nodes(), [(str(e.src), str(e.data)) for e in state.in_edges(outer)]
    b = np.random.default_rng(4).random(7)
    a, c = np.zeros(7), np.zeros(7)
    sdfg(a=a, b=b, c=c, N=7)
    assert np.allclose(a, b) and np.allclose(c, b)


# Reproducer: the transient source of a dead copy, removed with it, was still visited as a write target afterwards
# (KeyError in in_edges; canonicalize of cloudsc_monolith)
def test_a_transient_source_removed_with_its_dead_copy_is_not_visited():
    sdfg = dace.SDFG("subset_liveness_dead_transient_source")
    sdfg.add_array("a", [8], dace.float32)
    sdfg.add_transient("b", [8], dace.float32)
    sdfg.add_transient("t", [8], dace.float32)
    first = sdfg.add_state()
    first.add_nedge(first.add_read("a"), first.add_write("t"), dace.Memlet("a[0:8] -> [0:8]"))
    state = sdfg.add_state_after(first)
    b, t = state.add_access("b"), state.add_access("t")
    state.add_nedge(t, b, dace.Memlet("t[0:4] -> [0:4]"))
    ppl.Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert t not in state.nodes()


# Reproducer (never remove): a dropped output connector left a C++ tasklet assigning an undeclared name (canonicalize review)
def test_a_dead_write_of_a_cpp_tasklet_output_declares_it():
    sdfg = dace.SDFG("dead_write_of_a_cpp_output")
    for name in "arq":
        sdfg.add_array(name, [1], dace.float64)
    sdfg.add_transient("t", [4], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    two = state.add_tasklet("two", {"x"}, {"y", "z"}, "y = x; z = x + 1;", language=dace.dtypes.Language.CPP)
    state.add_edge(state.add_read("a"), None, two, "x", dace.Memlet("a[0]"))
    state.add_edge(two, "y", state.add_write("r"), None, dace.Memlet("r[0]"))
    state.add_edge(two, "z", state.add_write("t"), None, dace.Memlet("t[0]"))
    after = sdfg.add_state_after(state, "u")
    after.add_edge(after.add_read("t"), None, after.add_write("q"), None, dace.Memlet("t[1]", other_subset="0"))
    ppl.Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    assert "z" not in two.out_connectors
    r = np.zeros(1)
    sdfg(a=np.full(1, 2.0), r=r, q=np.zeros(1))
    np.testing.assert_array_equal(r, [2.0])


if __name__ == "__main__":
    test_a_fill_of_rows_no_later_read_sees_is_dead()
    test_the_rebound_symbols_of_an_sdfg_are_walked_once_for_all_its_states()
    test_a_fill_a_later_read_covers_is_kept()
    test_a_write_a_loop_body_reads_on_its_next_trip_is_kept()
    test_a_fill_a_loop_bound_read_may_see_is_kept()
    test_a_table_an_interstate_edge_reads_is_kept()
    test_a_dead_copy_takes_its_source_read_along()
    test_a_dead_write_out_of_a_map_takes_its_outer_access_node_along()
    test_a_transient_source_removed_with_its_dead_copy_is_not_visited()
    test_a_dead_write_of_a_cpp_tasklet_output_declares_it()
