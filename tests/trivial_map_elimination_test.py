# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import unittest

import networkx
import numpy as np

import dace
from dace.sdfg.dealias import convert_legacy_nested_sdfgs
from dace.transformation.dataflow import TrivialMapElimination


def trivial_map_sdfg():
    sdfg = dace.SDFG("trivial_map")
    sdfg.add_array("A", [5], dace.float64)
    sdfg.add_array("B", [5], dace.float64)
    state = sdfg.add_state()

    # Nodes
    read = state.add_read("A")
    map_entry, map_exit = state.add_map("map", dict(i="0:1"))
    tasklet = state.add_tasklet("tasklet", {"a"}, {"b"}, "b = a")
    write = state.add_write("B")

    # Edges
    state.add_memlet_path(read, map_entry, tasklet, memlet=dace.Memlet.simple("A", "0"), dst_conn="a")
    state.add_memlet_path(tasklet, map_exit, write, memlet=dace.Memlet.simple("B", "i"), src_conn="b")

    sdfg.validate()
    return sdfg


def trivial_map_init_sdfg():
    sdfg = dace.SDFG("trivial_map_range_expanded")
    sdfg.add_array("B", [5, 1], dace.float64)
    state = sdfg.add_state()

    # Nodes
    map_entry_outer, map_exit_outer = state.add_map("map_outer", dict(j="0:5"))
    map_entry_inner, map_exit_inner = state.add_map("map_inner", dict(i="0:1"))

    tasklet = state.add_tasklet("tasklet", {}, {"b"}, "b = 1")
    write = state.add_write("B")

    # Edges
    state.add_memlet_path(map_entry_outer, map_entry_inner, memlet=dace.Memlet())
    state.add_memlet_path(map_entry_inner, tasklet, memlet=dace.Memlet())

    state.add_memlet_path(
        tasklet, map_exit_inner, memlet=dace.Memlet.simple("B", "j, i"), src_conn="b", dst_conn="IN_B"
    )
    state.add_memlet_path(
        map_exit_inner, map_exit_outer, memlet=dace.Memlet.simple("B", "j, 0"), src_conn="OUT_B", dst_conn="IN_B"
    )
    state.add_memlet_path(map_exit_outer, write, memlet=dace.Memlet.simple("B", "0:5, 0"), src_conn="OUT_B")

    sdfg.validate()
    return sdfg


def trivial_map_with_dynamic_map_range_sdfg():
    sdfg = dace.SDFG("trivial_map_with_dynamic_map_range")
    state = sdfg.add_state("state1", is_start_block=True)

    for name in "ABC":
        sdfg.add_scalar(name, dtype=dace.float32, transient=False)
    A, B, C = (state.add_access(name) for name in "ABC")

    _, me, _ = state.add_mapped_tasklet(
        name="MAP",
        map_ranges=[("__i", "0:1"), ("__j", "10:11")],
        inputs={"__in": dace.Memlet("A[0]")},
        input_nodes={"A": A},
        code="__out = __in + 1",
        outputs={"__out": dace.Memlet("B[0]")},
        output_nodes={"B": B},
        external_edges=True,
    )
    state.add_edge(
        C,
        None,
        me,
        "dynamic_variable",
        dace.Memlet("C[0]"),
    )
    me.add_in_connector("dynamic_variable")
    sdfg.validate()

    return sdfg


def trivial_map_pseudo_init_sdfg():
    sdfg = dace.SDFG("trivial_map_range_expanded")
    sdfg.add_array("A", [5, 1], dace.float64)
    sdfg.add_array("B", [5, 1], dace.float64)
    state = sdfg.add_state()

    # Nodes
    map_entry_outer, map_exit_outer = state.add_map("map_outer", dict(j="0:5"))
    map_entry_inner, map_exit_inner = state.add_map("map_inner", dict(i="0:1"))

    read = state.add_read("A")
    tasklet = state.add_tasklet("tasklet", {"a"}, {"b"}, "b = a")
    write = state.add_write("B")

    # Edges
    state.add_memlet_path(map_entry_outer, map_entry_inner, memlet=dace.Memlet())
    state.add_memlet_path(
        read, map_entry_outer, map_entry_inner, memlet=dace.Memlet.simple("A", "0:5, 0"), dst_conn="IN_A"
    )
    state.add_memlet_path(map_entry_inner, tasklet, memlet=dace.Memlet())
    state.add_memlet_path(
        map_entry_inner, tasklet, memlet=dace.Memlet.simple("A", "j, 0"), src_conn="OUT_A", dst_conn="a"
    )

    state.add_memlet_path(
        tasklet, map_exit_inner, memlet=dace.Memlet.simple("B", "j, i"), src_conn="b", dst_conn="IN_B"
    )
    state.add_memlet_path(
        map_exit_inner, map_exit_outer, memlet=dace.Memlet.simple("B", "j, 0"), src_conn="OUT_B", dst_conn="IN_B"
    )
    state.add_memlet_path(map_exit_outer, write, memlet=dace.Memlet.simple("B", "0:5, 0"), src_conn="OUT_B")

    sdfg.validate()
    return sdfg


def ordered_trivial_map_sdfg():
    """``A[0] = 1`` (access node A1), then a one-iteration map reading ``A[0]`` through a second access node A2 and
    writing ``B[0]``, then ``A[0] = 2`` through A3; the two hazards on A are held only by empty ordering edges
    ``A1 -> map entry`` and ``map exit -> writer of A3``."""
    sdfg = dace.SDFG("trivial_map_ordering")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state()
    first = state.add_tasklet("first", {}, {"o"}, "o = 1.0")
    a1 = state.add_write("A")
    state.add_edge(first, "o", a1, None, dace.Memlet("A[0]"))
    entry, exit_ = state.add_map("map", dict(i="0:1"))
    read = state.add_tasklet("read", {"x"}, {"y"}, "y = x")
    state.add_memlet_path(state.add_read("A"), entry, read, dst_conn="x", memlet=dace.Memlet("A[0]"))
    state.add_memlet_path(read, exit_, state.add_write("B"), src_conn="y", memlet=dace.Memlet("B[0]"))
    state.add_nedge(a1, entry, dace.Memlet())
    last = state.add_tasklet("last", {}, {"o"}, "o = 2.0")
    state.add_edge(last, "o", state.add_write("A"), None, dace.Memlet("A[0]"))
    state.add_nedge(exit_, last, dace.Memlet())
    sdfg.validate()
    return sdfg, state, first, read, last


def test_removing_a_trivial_map_keeps_the_order_its_empty_edges_held():
    sdfg, state, first, read, last = ordered_trivial_map_sdfg()
    assert sdfg.apply_transformations(TrivialMapElimination) == 1
    assert not any(isinstance(n, dace.nodes.MapEntry) for n in state.nodes())
    sdfg.validate()
    assert networkx.has_path(state._nx, first, read), "the write of A[0] no longer precedes its read"
    assert networkx.has_path(state._nx, read, last), "the read of A[0] no longer precedes its overwrite"


def data_ordered_trivial_map_sdfg():
    """``t = 2 * u`` (``first``), then a one-iteration map whose ``use`` reads ``t`` and whose ``bump`` updates ``u``
    in place. Only the map entry orders ``bump`` after ``first``'s read of ``u``: ``bump`` takes no input from ``t``
    (warpx_boris_push on GPU, whose ``uz_p`` read the updated ``uz``)."""
    sdfg = dace.SDFG("trivial_map_data_ordering")
    for name in ("u", "t", "b"):
        sdfg.add_array(name, [1], dace.float64)
    state = sdfg.add_state()
    u_in = state.add_read("u")
    first = state.add_tasklet("first", {"x"}, {"y"}, "y = 2 * x")
    t = state.add_access("t")
    state.add_edge(u_in, None, first, "x", dace.Memlet("u[0]"))
    state.add_edge(first, "y", t, None, dace.Memlet("t[0]"))
    entry, exit_ = state.add_map("map", dict(i="0:1"))
    use = state.add_tasklet("use", {"x"}, {"y"}, "y = x + 1")
    state.add_memlet_path(t, entry, use, dst_conn="x", memlet=dace.Memlet("t[0]"))
    state.add_memlet_path(use, exit_, state.add_write("b"), src_conn="y", memlet=dace.Memlet("b[0]"))
    bump = state.add_tasklet("bump", {"x"}, {"y"}, "y = x + 1")
    state.add_memlet_path(u_in, entry, bump, dst_conn="x", memlet=dace.Memlet("u[0]"))
    state.add_memlet_path(bump, exit_, state.add_write("u"), src_conn="y", memlet=dace.Memlet("u[0]"))
    sdfg.validate()
    return sdfg, state, first, bump


def test_removing_a_trivial_map_keeps_the_order_its_data_inputs_held():
    sdfg, state, first, bump = data_ordered_trivial_map_sdfg()
    assert networkx.has_path(state._nx, first, bump)
    assert sdfg.apply_transformations(TrivialMapElimination) == 1
    sdfg.validate()
    assert networkx.has_path(state._nx, first, bump), "the read of u no longer precedes its in-place update"


def test_removing_a_trivial_map_orders_a_nested_scope_by_its_entry():
    """The in-place update of ``u`` sits in a nested map; its order after ``first`` must attach to the nested entry."""
    sdfg = dace.SDFG("trivial_map_nested_data_ordering")
    for name, size in (("u", 2), ("t", 1), ("b", 1)):
        sdfg.add_array(name, [size], dace.float64)
    state = sdfg.add_state()
    u_in = state.add_read("u")
    first = state.add_tasklet("first", {"x"}, {"y"}, "y = 2 * x")
    t = state.add_access("t")
    state.add_edge(u_in, None, first, "x", dace.Memlet("u[0]"))
    state.add_edge(first, "y", t, None, dace.Memlet("t[0]"))
    entry, exit_ = state.add_map("map", dict(i="0:1"))
    use = state.add_tasklet("use", {"x"}, {"y"}, "y = x + 1")
    state.add_memlet_path(t, entry, use, dst_conn="x", memlet=dace.Memlet("t[0]"))
    state.add_memlet_path(use, exit_, state.add_write("b"), src_conn="y", memlet=dace.Memlet("b[0]"))
    bump = state.add_tasklet("bump", {"x"}, {"y"}, "y = x + 1")
    inner_entry, inner_exit = state.add_map("inner", dict(j="0:2"))
    state.add_memlet_path(u_in, entry, inner_entry, bump, dst_conn="x", memlet=dace.Memlet("u[j]"))
    state.add_memlet_path(bump, inner_exit, exit_, state.add_write("u"), src_conn="y", memlet=dace.Memlet("u[j]"))
    sdfg.validate()
    assert sdfg.apply_transformations(TrivialMapElimination) == 1
    sdfg.validate()
    assert state.scope_dict()[bump] is inner_entry
    assert networkx.has_path(state._nx, first, inner_entry), "the read of u no longer precedes its in-place update"


class TrivialMapEliminationTest(unittest.TestCase):
    """
    Tests the case where the map has an empty input edge
    """

    def test_can_be_applied(self):
        graph = trivial_map_sdfg()

        count = graph.apply_transformations(TrivialMapElimination)

        self.assertGreater(count, 0)

    def test_removes_map(self):
        graph = trivial_map_sdfg()

        graph.apply_transformations(TrivialMapElimination)

        state = graph.nodes()[0]
        map_entries = [n for n in state.nodes() if isinstance(n, dace.sdfg.nodes.MapEntry)]
        self.assertEqual(len(map_entries), 0)

    def test_raplaces_map_params_in_scope(self):
        # Tests if the 'i' in the range of the memlet to B gets replaced
        # with the value 'i' obtains in the map, namely '0'.

        graph = trivial_map_sdfg()

        graph.apply_transformations(TrivialMapElimination)

        state = graph.nodes()[0]
        B = [n for n in state.nodes() if isinstance(n, dace.sdfg.nodes.AccessNode) and n.data == "B"][0]
        out_memlet = state.in_edges(B)[0]
        self.assertEqual(out_memlet.data.subset, dace.subsets.Range([(0, 0, 1)]))


class TrivialMapInitEliminationTest(unittest.TestCase):
    def test_can_be_applied(self):
        graph = trivial_map_init_sdfg()

        count = graph.apply_transformations(TrivialMapElimination, validate=False, validate_all=False)
        graph.validate()

        self.assertGreater(count, 0)

    def test_removes_map(self):
        graph = trivial_map_init_sdfg()

        state = graph.nodes()[0]
        map_entries = [n for n in state.nodes() if isinstance(n, dace.sdfg.nodes.MapEntry)]
        self.assertEqual(len(map_entries), 2)

        graph.apply_transformations(TrivialMapElimination)

        state = graph.nodes()[0]
        map_entries = [n for n in state.nodes() if isinstance(n, dace.sdfg.nodes.MapEntry)]
        self.assertEqual(len(map_entries), 1)

    def test_reconnects_edges(self):
        graph = trivial_map_init_sdfg()

        graph.apply_transformations(TrivialMapElimination)
        state = graph.nodes()[0]
        map_entries = [n for n in state.nodes() if isinstance(n, dace.sdfg.nodes.MapEntry)]
        self.assertEqual(len(map_entries), 1)
        # Check that there is an outgoing edge from the map entry
        self.assertEqual(len(state.out_edges(map_entries[0])), 1)


class TrivialMapPseudoInitEliminationTest(unittest.TestCase):
    """
    Test cases where the map has an empty input and a non empty input
    """

    def test_can_be_applied(self):
        graph = trivial_map_pseudo_init_sdfg()

        count = graph.apply_transformations(TrivialMapElimination, validate=False, validate_all=False)
        graph.validate()

        self.assertGreater(count, 0)

    def test_removes_map(self):
        graph = trivial_map_pseudo_init_sdfg()

        state = graph.nodes()[0]
        map_entries = [n for n in state.nodes() if isinstance(n, dace.sdfg.nodes.MapEntry)]
        self.assertEqual(len(map_entries), 2)

        graph.apply_transformations(TrivialMapElimination)

        state = graph.nodes()[0]
        map_entries = [n for n in state.nodes() if isinstance(n, dace.sdfg.nodes.MapEntry)]
        self.assertEqual(len(map_entries), 1)

    def test_reconnects_edges(self):
        graph = trivial_map_pseudo_init_sdfg()

        graph.apply_transformations(TrivialMapElimination)
        state = graph.nodes()[0]
        map_entries = [n for n in state.nodes() if isinstance(n, dace.sdfg.nodes.MapEntry)]
        self.assertEqual(len(map_entries), 1)
        # Check that there is an outgoing edge from the map entry
        self.assertEqual(len(state.out_edges(map_entries[0])), 1)


class TrivialMapEliminationWithDynamicMapRangesTest(unittest.TestCase):
    """
    Tests the case where the map has trivial ranges and dynamic map ranges.
    """

    def test_can_be_applied(self):
        graph = trivial_map_with_dynamic_map_range_sdfg()

        count = graph.apply_transformations(TrivialMapElimination)
        graph.validate()

        self.assertEqual(count, 1)

    def test_removes_map(self):
        graph = trivial_map_with_dynamic_map_range_sdfg()

        graph.apply_transformations(TrivialMapElimination)

        state = graph.nodes()[0]
        map_entries = [n for n in state.nodes() if isinstance(n, dace.sdfg.nodes.MapEntry)]
        self.assertEqual(len(map_entries), 1)
        self.assertEqual(state.in_degree(map_entries[0]), 2)
        self.assertTrue(any(e.dst_conn.startswith("IN_") for e in state.in_edges(map_entries[0])))
        self.assertTrue(any(not e.dst_conn.startswith("IN_") for e in state.in_edges(map_entries[0])))

    def test_not_remove_dynamic_map_range(self):
        graph = trivial_map_with_dynamic_map_range_sdfg()

        count1 = graph.apply_transformations(TrivialMapElimination)
        self.assertEqual(count1, 1)

        count2 = graph.apply_transformations(TrivialMapElimination)
        self.assertEqual(count2, 0)


def test_an_ordering_edge_into_the_removed_map_still_orders_its_body():
    """``t0 -> A -(empty)-> map[i=0] { t1 -> A }``: the empty edge is all that orders the two writes of ``A``."""
    sdfg = dace.SDFG("ordering_into_entry")
    sdfg.add_array("A", [1], dace.float64)
    state = sdfg.add_state()
    first = state.add_access("A")
    t0 = state.add_tasklet("t0", {}, {"o"}, "o = 1")
    state.add_edge(t0, "o", first, None, dace.Memlet("A[0]"))
    me, mx = state.add_map("trivial", {"i": "0:1"})
    t1 = state.add_tasklet("t1", {}, {"o"}, "o = 2")
    state.add_edge(first, None, me, None, dace.Memlet())
    state.add_edge(me, None, t1, None, dace.Memlet())
    state.add_memlet_path(t1, mx, state.add_access("A"), src_conn="o", memlet=dace.Memlet("A[0]"))
    sdfg.validate()

    assert sdfg.apply_transformations(TrivialMapElimination) == 1
    sdfg.validate()
    assert networkx.has_path(state.nx, first, t1)


def test_a_body_node_the_entry_reaches_only_by_an_ordering_edge_stays_after_the_inputs():
    """``P -> C; C -(empty)-> B -> map[i=0] { B -> t1; (empty) -> t2 -> C }``: ``t2`` overwrites ``C`` and only the
    map ordered it after ``P``."""
    sdfg = dace.SDFG("ordering_out_of_entry")
    for name in "BCD":
        sdfg.add_array(name, [1], dace.float64)
    state = sdfg.add_state()
    c_first = state.add_access("C")
    p = state.add_tasklet("p", {}, {"o"}, "o = 1")
    state.add_edge(p, "o", c_first, None, dace.Memlet("C[0]"))
    b = state.add_access("B")
    state.add_edge(c_first, None, b, None, dace.Memlet())
    me, mx = state.add_map("trivial", {"i": "0:1"})
    t1 = state.add_tasklet("t1", {"x"}, {"y"}, "y = x")
    state.add_memlet_path(b, me, t1, dst_conn="x", memlet=dace.Memlet("B[0]"))
    state.add_memlet_path(t1, mx, state.add_access("D"), src_conn="y", memlet=dace.Memlet("D[0]"))
    t2 = state.add_tasklet("t2", {}, {"o"}, "o = 2")
    state.add_edge(me, None, t2, None, dace.Memlet())
    state.add_memlet_path(t2, mx, state.add_access("C"), src_conn="o", memlet=dace.Memlet("C[0]"))
    sdfg.validate()

    assert sdfg.apply_transformations(TrivialMapElimination) == 1
    sdfg.validate()
    assert networkx.has_path(state.nx, c_first, t2)


def test_an_ordering_edge_out_of_the_removed_map_still_orders_its_body():
    """``map[i=0] { A -> t1 -> D } -(empty)-> t3 -> A``: ``t3`` overwrites what ``t1`` reads, ordered by the exit."""
    sdfg = dace.SDFG("ordering_out_of_exit")
    for name in "AD":
        sdfg.add_array(name, [1], dace.float64)
    state = sdfg.add_state()
    me, mx = state.add_map("trivial", {"i": "0:1"})
    t1 = state.add_tasklet("t1", {"x"}, {"y"}, "y = x")
    state.add_memlet_path(state.add_access("A"), me, t1, dst_conn="x", memlet=dace.Memlet("A[0]"))
    state.add_memlet_path(t1, mx, state.add_access("D"), src_conn="y", memlet=dace.Memlet("D[0]"))
    t3 = state.add_tasklet("t3", {}, {"o"}, "o = 3")
    state.add_edge(mx, None, t3, None, dace.Memlet())
    state.add_edge(t3, "o", state.add_access("A"), None, dace.Memlet("A[0]"))
    sdfg.validate()

    assert sdfg.apply_transformations(TrivialMapElimination) == 1
    sdfg.validate()
    assert networkx.has_path(state.nx, t1, t3)


def test_what_waited_for_the_removed_map_waits_for_the_write_behind_its_exit():
    """``map[i=0] { A -> t1 -> s } -> B; (exit) -(empty)-> B -> t2 -> C``: the second ``B`` node reads what the map
    wrote, so it follows the write into the first one, and not only the tasklet that produced the value."""
    sdfg = dace.SDFG("ordering_after_the_write")
    for name in "ABC":
        sdfg.add_array(name, [1], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state()
    me, mx = state.add_map("trivial", {"i": "0:1"})
    t1 = state.add_tasklet("t1", {"x"}, {"y"}, "y = x + 1")
    inner = state.add_access("s")
    written = state.add_access("B")
    read = state.add_access("B")
    state.add_memlet_path(state.add_access("A"), me, t1, dst_conn="x", memlet=dace.Memlet("A[0]"))
    state.add_edge(t1, "y", inner, None, dace.Memlet("s[0]"))
    state.add_memlet_path(inner, mx, written, memlet=dace.Memlet("B[0]"))
    state.add_edge(mx, None, read, None, dace.Memlet())
    t2 = state.add_tasklet("t2", {"x"}, {"y"}, "y = x")
    state.add_edge(read, None, t2, "x", dace.Memlet("B[0]"))
    state.add_edge(t2, "y", state.add_access("C"), None, dace.Memlet("C[0]"))
    sdfg.validate()

    assert sdfg.apply_transformations(TrivialMapElimination) == 1
    sdfg.validate()
    assert networkx.has_path(state.nx, written, read)
    a, b, c = np.full(1, 4.0), np.zeros(1), np.zeros(1)
    sdfg(A=a, B=b, C=c)
    assert b[0] == 5.0 and c[0] == 5.0


# Reproducer (never remove): warpx_esirkepov_deposition
def test_a_read_behind_another_output_follows_a_copy_out_of_the_removed_map():
    """``map[i=0] { A -> t1 -> s -> B; t2 -> D } ; D -(empty)-> B -> t3 -> C``: the second ``B`` node followed the map
    through ``D``. The map wrote the first ``B`` node by a copy of ``s``, which the read must follow as well."""
    sdfg = dace.SDFG("order_through_another_output")
    for name in "ABCD":
        sdfg.add_array(name, [1], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state()
    me, mx = state.add_map("trivial", {"i": "0:1"})
    other = state.add_access("D")
    read = state.add_access("B")
    t3 = state.add_tasklet("t3", {"x"}, {"y"}, "y = x")
    state.add_edge(read, None, t3, "x", dace.Memlet("B[0]"))
    state.add_edge(t3, "y", state.add_access("C"), None, dace.Memlet("C[0]"))
    t2 = state.add_tasklet("t2", {}, {"y"}, "y = 7")
    state.add_nedge(me, t2, dace.Memlet())
    state.add_memlet_path(t2, mx, other, src_conn="y", memlet=dace.Memlet("D[0]"))
    state.add_nedge(other, read, dace.Memlet())
    t1 = state.add_tasklet("t1", {"x"}, {"y"}, "y = x + 1")
    inner = state.add_access("s")
    written = state.add_access("B")
    state.add_memlet_path(state.add_access("A"), me, t1, dst_conn="x", memlet=dace.Memlet("A[0]"))
    state.add_edge(t1, "y", inner, None, dace.Memlet("s[0]"))
    state.add_memlet_path(inner, mx, written, memlet=dace.Memlet("B[0]"))
    sdfg.validate()

    assert sdfg.apply_transformations(TrivialMapElimination) == 1
    sdfg.validate()
    assert networkx.has_path(state.nx, written, read)
    a, b, c, d = np.full(1, 4.0), np.zeros(1), np.zeros(1), np.zeros(1)
    sdfg(A=a, B=b, C=c, D=d)
    assert b[0] == 5.0 and c[0] == 5.0 and d[0] == 7.0


def test_a_copy_into_the_removed_map_follows_a_write_ahead_of_another_input():
    """``t1 -> B -(empty)-> D -> map[i=0] { D -> t2 -> E; B -> s -> t3 -> C }``: the copy of ``B`` into ``s`` followed
    the write of ``B`` through the input ``D``, and reads ``B`` from a node of its own."""
    sdfg = dace.SDFG("order_through_another_input")
    for name in "ABCDE":
        sdfg.add_array(name, [1], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state()
    me, mx = state.add_map("trivial", {"i": "0:1"})
    inner = state.add_access("s")
    t3 = state.add_tasklet("t3", {"x"}, {"y"}, "y = x")
    state.add_memlet_path(state.add_access("B"), me, inner, memlet=dace.Memlet("B[0]"))
    state.add_edge(inner, None, t3, "x", dace.Memlet("s[0]"))
    state.add_memlet_path(t3, mx, state.add_access("C"), src_conn="y", memlet=dace.Memlet("C[0]"))
    t1 = state.add_tasklet("t1", {"x"}, {"y"}, "y = x + 1")
    written = state.add_access("B")
    other = state.add_access("D")
    state.add_edge(state.add_access("A"), None, t1, "x", dace.Memlet("A[0]"))
    state.add_edge(t1, "y", written, None, dace.Memlet("B[0]"))
    state.add_nedge(written, other, dace.Memlet())
    t2 = state.add_tasklet("t2", {"x"}, {"y"}, "y = x")
    state.add_memlet_path(other, me, t2, dst_conn="x", memlet=dace.Memlet("D[0]"))
    state.add_memlet_path(t2, mx, state.add_access("E"), src_conn="y", memlet=dace.Memlet("E[0]"))
    sdfg.validate()

    assert sdfg.apply_transformations(TrivialMapElimination) == 1
    sdfg.validate()
    assert networkx.has_path(state.nx, written, inner)
    a, b, c, d, e = np.full(1, 4.0), np.zeros(1), np.zeros(1), np.full(1, 7.0), np.zeros(1)
    sdfg(A=a, B=b, C=c, D=d, E=e)
    assert b[0] == 5.0 and c[0] == 5.0 and e[0] == 7.0


def test_a_map_whose_two_writes_would_wait_for_each_other_stays():
    """``map[i=0] { t1 -> s -> D1, t2 -> u -> D2 }; (exit) -(empty)-> e1 -(empty)-> D2`` and the same from ``e2`` to
    ``D1``: ``D1`` before ``e1`` and ``D2`` before ``e2`` each fit alone and together form a cycle."""
    sdfg = dace.SDFG("crossed_orders")
    state = sdfg.add_state()
    me, mx = state.add_map("trivial", {"i": "0:1"})
    written, waiting = [], []
    for n in "12":
        sdfg.add_array("D" + n, [1], dace.float64)
        sdfg.add_scalar("s" + n, dace.float64, transient=True)
        t = state.add_tasklet("t" + n, {}, {"o"}, "o = " + n)
        inner = state.add_access("s" + n)
        written.append(state.add_access("D" + n))
        state.add_edge(me, None, t, None, dace.Memlet())
        state.add_edge(t, "o", inner, None, dace.Memlet(f"s{n}[0]"))
        state.add_memlet_path(inner, mx, written[-1], memlet=dace.Memlet(f"D{n}[0]"))
        waiting.append(state.add_tasklet("e" + n, {}, {}, ""))
        state.add_edge(mx, None, waiting[-1], None, dace.Memlet())
    state.add_edge(waiting[0], None, written[1], None, dace.Memlet())
    state.add_edge(waiting[1], None, written[0], None, dace.Memlet())
    sdfg.validate()

    assert sdfg.apply_transformations(TrivialMapElimination) == 0
    sdfg.validate()


def test_the_order_reaches_a_nested_scope_at_its_entry():
    """The removed map's body is a nested map: its order attaches to the nested entry, never inside the scope."""
    sdfg = dace.SDFG("ordering_nested_scope")
    sdfg.add_array("A", [4], dace.float64)
    state = sdfg.add_state()
    first = state.add_access("A")
    t0 = state.add_tasklet("t0", {}, {"o"}, "o = 1")
    state.add_edge(t0, "o", first, None, dace.Memlet("A[0]"))
    me, mx = state.add_map("trivial", {"i": "0:1"})
    ie, ix = state.add_map("inner", {"j": "0:4"})
    t1 = state.add_tasklet("t1", {}, {"o"}, "o = 2")
    state.add_edge(first, None, me, None, dace.Memlet())
    state.add_edge(me, None, ie, None, dace.Memlet())
    state.add_edge(ie, None, t1, None, dace.Memlet())
    state.add_memlet_path(t1, ix, mx, state.add_access("A"), src_conn="o", memlet=dace.Memlet("A[j]"))
    sdfg.validate()

    assert sdfg.apply_transformations(TrivialMapElimination) == 1
    sdfg.validate()
    assert networkx.has_path(state.nx, first, t1)
    assert state.scope_dict()[t1] is ie
    assert all(e.src is ie for e in state.in_edges(t1))


def two_state_body() -> dace.SDFG:
    """``t = 2 * a`` then, in a state of its own, ``b = t + 1``: a body only multistate inlining takes."""
    inner = dace.SDFG("two_state_body")
    inner.add_array("a", [1], dace.float64)
    inner.add_array("b", [1], dace.float64)
    inner.add_scalar("t", dace.float64, transient=True)
    first = inner.add_state("first")
    task = first.add_tasklet("double", {"inp"}, {"res"}, "res = 2 * inp")
    first.add_edge(first.add_read("a"), None, task, "inp", dace.Memlet("a[0]"))
    first.add_edge(task, "res", first.add_write("t"), None, dace.Memlet("t[0]"))
    second = inner.add_state_after(first, "second")
    task = second.add_tasklet("inc", {"inp"}, {"res"}, "res = inp + 1")
    second.add_edge(second.add_read("t"), None, task, "inp", dace.Memlet("t[0]"))
    second.add_edge(task, "res", second.add_write("b"), None, dace.Memlet("b[0]"))
    return inner


def lane_map_sdfg(outer_map: bool) -> dace.SDFG:
    """A one-lane map ``i = 3`` around the two-state body, at the top level or inside a map over ``j``."""
    sdfg = dace.SDFG("lane_map_outer" if outer_map else "lane_map")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    state = sdfg.add_state()
    index = "j" if outer_map else "i"
    scopes = [state.add_map("outer", dict(j="0:8"))] if outer_map else []
    scopes.append(state.add_map("lane", dict(i="3")))
    body = state.add_nested_sdfg(two_state_body(), {"a"}, {"b"})
    entries = [entry for entry, _ in scopes]
    exits = [exit_ for _, exit_ in reversed(scopes)]
    state.add_memlet_path(state.add_read("A"), *entries, body, dst_conn="a", memlet=dace.Memlet(f"A[{index}]"))
    state.add_memlet_path(body, *exits, state.add_write("B"), src_conn="b", memlet=dace.Memlet(f"B[{index}]"))
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    return sdfg


def test_the_body_a_removed_lane_map_unwraps_is_inlined_over_its_states():
    sdfg = lane_map_sdfg(outer_map=False)
    assert sdfg.apply_transformations(TrivialMapElimination) == 1
    sdfg.validate()
    assert not [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG)]
    assert len(list(sdfg.states())) >= 2, "the two body states are spliced into the outer control flow"
    a = np.arange(8, dtype=np.float64)
    b = np.zeros(8)
    sdfg(A=a, B=b)
    assert b[3] == 2 * a[3] + 1 and not np.any(np.delete(b, 3))


def test_a_thread_team_of_one_iteration_survives():
    """A ``CPU_Persistent`` map opens the parallel region: every thread of the team runs its body."""
    sdfg = trivial_map_sdfg()
    (entry,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    entry.map.schedule = dace.ScheduleType.CPU_Persistent

    assert sdfg.apply_transformations_repeated(TrivialMapElimination) == 0

    assert [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)] == [entry]


def test_a_body_still_inside_a_map_stays_nested():
    sdfg = lane_map_sdfg(outer_map=True)
    assert sdfg.apply_transformations(TrivialMapElimination) == 1
    sdfg.validate()
    assert len([n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG)]) == 1
    a = np.arange(8, dtype=np.float64)
    b = np.zeros(8)
    sdfg(A=a, B=b)
    assert np.array_equal(b, 2 * a + 1)


def test_a_container_relayed_through_the_removed_map_is_not_copied_onto_itself():
    """The body writes ``A`` at an access node of its own, which the exit relays to ``A`` outside: an order, no copy."""
    sdfg = dace.SDFG("relayed_through_the_exit")
    sdfg.add_array("A", [4, 8], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_ = state.add_map("one", {"k": "3:4"})
    fill, filled = state.add_map("fill", {"i": "0:4"})
    write = state.add_tasklet("write", {}, {"o"}, "o = i + 1")
    inner, outer = state.add_access("A"), state.add_access("A")
    state.add_nedge(entry, fill, dace.Memlet())
    state.add_nedge(fill, write, dace.Memlet())
    state.add_memlet_path(write, filled, inner, src_conn="o", memlet=dace.Memlet("A[i, k]"))
    state.add_memlet_path(inner, exit_, outer, memlet=dace.Memlet("A[0:4, k]"))
    state.add_mapped_tasklet(
        "read",
        {"i": "0:4"},
        {"x": dace.Memlet("A[i, 3]")},
        "y = x",
        {"y": dace.Memlet("B[i]")},
        input_nodes={"A": outer},
        external_edges=True,
    )
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(TrivialMapElimination) == 1

    (relayed,) = state.edges_between(inner, outer)
    assert relayed.data.is_empty()
    a, b = np.zeros((4, 8)), np.zeros(4)
    sdfg(A=a, B=b)
    assert np.array_equal(b, [1, 2, 3, 4])


if __name__ == "__main__":
    test_removing_a_trivial_map_keeps_the_order_its_empty_edges_held()
    test_removing_a_trivial_map_keeps_the_order_its_data_inputs_held()
    test_removing_a_trivial_map_orders_a_nested_scope_by_its_entry()
    test_an_ordering_edge_into_the_removed_map_still_orders_its_body()
    test_a_body_node_the_entry_reaches_only_by_an_ordering_edge_stays_after_the_inputs()
    test_an_ordering_edge_out_of_the_removed_map_still_orders_its_body()
    test_what_waited_for_the_removed_map_waits_for_the_write_behind_its_exit()
    test_a_read_behind_another_output_follows_a_copy_out_of_the_removed_map()
    test_a_copy_into_the_removed_map_follows_a_write_ahead_of_another_input()
    test_a_map_whose_two_writes_would_wait_for_each_other_stays()
    test_the_order_reaches_a_nested_scope_at_its_entry()
    test_the_body_a_removed_lane_map_unwraps_is_inlined_over_its_states()
    test_a_thread_team_of_one_iteration_survives()
    test_a_body_still_inside_a_map_stays_nested()
    test_a_container_relayed_through_the_removed_map_is_not_copied_onto_itself()
    unittest.main()
