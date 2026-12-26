# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy

import numpy as np
import pytest

import dace
from dace.codegen import codegen
from dace.memlet import Memlet
from dace.sdfg import nodes as nd
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.canonicalize import dead_stores
from dace.transformation.passes.dead_dataflow_elimination import DeadDataflowElimination


def empty_edges(state):
    return [(e.src, e.dst) for e in state.edges() if e.data.is_empty()]


def conflicting_chain(name):
    """``first`` writes ``A``, ``middle`` is ordered between it and ``last``, which reads ``A``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state("state")
    first = state.add_tasklet("first", {}, {"o"}, "o = 1")
    state.add_edge(first, "o", state.add_write("A"), None, Memlet("A[0]"))
    middle = state.add_tasklet("middle", {}, {}, "pass")
    last = state.add_tasklet("last", {"i"}, {"o"}, "o = i")
    state.add_edge(state.add_read("A"), None, last, "i", Memlet("A[0]"))
    state.add_edge(last, "o", state.add_write("B"), None, Memlet("B[0]"))
    state.add_nedge(first, middle, Memlet())
    state.add_nedge(middle, last, Memlet())
    return state, first, middle, last


def test_removal_keeps_a_conflicting_order():
    state, first, middle, last = conflicting_chain("removal_keeps_conflict")
    state.remove_node(middle)
    assert (first, last) in empty_edges(state)
    state.sdfg.validate()


def test_detach_drops_the_order():
    state, first, middle, last = conflicting_chain("detach_drops_order")
    state.detach_node(middle)
    assert (first, last) not in empty_edges(state)


# Reproducer (never remove): removing B from A -> B -> {C, D} added A -> C and A -> D for pairs that share no data,
# an order nothing needs
def test_removal_drops_an_order_without_conflict():
    sdfg = dace.SDFG("removal_drops_unneeded_order")
    for name in "XYZ":
        sdfg.add_array(name, [1], dace.float64)
    state = sdfg.add_state("state")
    writer = state.add_tasklet("writer", {}, {"o"}, "o = 1")
    state.add_edge(writer, "o", state.add_write("X"), None, Memlet("X[0]"))
    middle = state.add_tasklet("middle", {}, {}, "pass")
    readers = []
    for name in "YZ":
        reader = state.add_tasklet(f"write_{name}", {}, {"o"}, "o = 2")
        state.add_edge(reader, "o", state.add_write(name), None, Memlet(f"{name}[0]"))
        state.add_nedge(middle, reader, Memlet())
        readers.append(reader)
    state.add_nedge(writer, middle, Memlet())
    state.remove_node(middle)
    assert empty_edges(state) == []


def test_side_effects_keep_the_order():
    state, first, middle, last = conflicting_chain("side_effects_keep_order")
    first.side_effects = True
    state.remove_edge(state.out_edges(first)[0])
    first.remove_out_connector("o")
    state.remove_node(middle)
    assert (first, last) in empty_edges(state)


def test_many_to_many_goes_through_one_hub():
    sdfg = dace.SDFG("removal_order_hub")
    sdfg.add_array("A", [1], dace.float64)
    state = sdfg.add_state("state")
    middle = state.add_tasklet("middle", {}, {}, "pass")
    sources, sinks = [], []
    for i in range(2):
        src = state.add_tasklet(f"src{i}", {}, {}, "pass", side_effects=True)
        dst = state.add_tasklet(f"dst{i}", {}, {}, "pass", side_effects=True)
        state.add_nedge(src, middle, Memlet())
        state.add_nedge(middle, dst, Memlet())
        sources.append(src)
        sinks.append(dst)
    state.remove_node(middle)
    (hub,) = [n for n in state.nodes() if isinstance(n, nd.Tasklet) and n.label == "order_hub"]
    assert len(state.edges()) == 4
    assert all(state.edges_between(src, hub) for src in sources)
    assert all(state.edges_between(hub, dst) for dst in sinks)


def test_war_order_by_empty_edge_runs():
    sdfg = dace.SDFG("war_empty_edge")
    sdfg.add_array("A", [1], dace.int32)
    sdfg.add_array("B", [1], dace.int32)
    state = sdfg.add_state("war")
    reader = state.add_tasklet("reader", {"value_in"}, {"value_out"}, "value_out = value_in")
    writer = state.add_tasklet("writer", {}, {"new_value"}, "new_value = 42")
    state.add_edge(state.add_read("A"), None, reader, "value_in", Memlet("A[0]"))
    state.add_edge(reader, "value_out", state.add_write("B"), None, Memlet("B[0]"))
    state.add_edge(writer, "new_value", state.add_write("A"), None, Memlet("A[0]"))
    state.add_nedge(reader, writer, Memlet())
    codegen.generate_code(sdfg)
    a = np.array([7], dtype=np.int32)
    b = np.array([0], dtype=np.int32)
    sdfg(A=a, B=b)
    assert b[0] == 7
    assert a[0] == 42


def test_control_flow_explicit_removal_keeps_valid_start_state():
    sdfg = dace.SDFG("start_state_removal")
    start = sdfg.add_state("start", is_start_block=True)
    successor = sdfg.add_state("successor")
    sdfg.add_edge(start, successor, dace.InterstateEdge())

    sdfg.remove_node(start)

    assert sdfg.start_block is successor


def test_inline_sinkless_region_discards_unconnectable_exit():
    sdfg = dace.SDFG("sinkless_region_inline")
    before = sdfg.add_state("before", is_start_block=True)
    after = sdfg.add_state("after")
    region = dace.sdfg.state.ControlFlowRegion("sinkless")
    body = region.add_state("body", is_start_block=True)
    region.add_edge(body, body, dace.InterstateEdge())
    sdfg.add_node(region)
    sdfg.add_edge(before, region, dace.InterstateEdge())
    sdfg.add_edge(region, after, dace.InterstateEdge())

    assert region.inline() == (True, None)
    assert region not in sdfg.nodes()
    assert body in sdfg.nodes() and after in sdfg.nodes()
    assert len(sdfg.out_edges(before)) == 1
    assert sdfg.out_edges(before)[0].dst is body
    assert not sdfg.in_edges(after) and not sdfg.out_edges(after)


# Reproducer (never remove): LoopToScan prunes a deepcopied loop body, whose state has no SDFG to read descriptors from
def test_a_tasklet_leaves_a_detached_state_copy():
    state, first, middle, last = conflicting_chain("detached_removal")
    copy_state = copy.deepcopy(state)
    assert copy_state.sdfg is None
    copy_middle = next(n for n in copy_state.nodes() if isinstance(n, nd.Tasklet) and n.label == "middle")
    copy_state.remove_nodes_from([copy_middle])
    assert copy_middle not in copy_state.nodes()
    assert middle in state.nodes()
    # The access nodes go too (thomas_solve's split carriers): a detached state keeps every descriptor
    copy_state.remove_nodes_from([n for n in copy_state.nodes() if isinstance(n, nd.AccessNode)])
    assert not any(isinstance(n, nd.AccessNode) for n in copy_state.nodes())


def hub_program(in_map: bool, name: str) -> dace.SDFG:
    """``A`` and ``B`` written, then read through other access nodes ordered only by an ``order_hub`` tasklet."""
    sdfg = dace.SDFG(name)
    for array in "ABCD":
        sdfg.add_array(array, [4], dace.float64)
    state = sdfg.add_state()
    index = "i" if in_map else "0"
    writers = [state.add_tasklet(f"w{a}", {}, {"o"}, f"o = {v}") for a, v in (("A", 1.0), ("B", 2.0))]
    hub = state.add_tasklet("order_hub", {}, {}, "")
    reads = [state.add_access(a) for a in "AB"]
    for writer, array in zip(writers, "AB"):
        written = state.add_access(array)
        state.add_edge(writer, "o", written, None, Memlet(f"{array}[{index}]"))
        state.add_nedge(written, hub, Memlet())
    for read in reads:
        state.add_nedge(hub, read, Memlet())
    if in_map:
        entry, exit_ = state.add_map("m", dict(i="0:4"))
        for writer in writers:
            state.add_nedge(entry, writer, Memlet())
    for out, code in (("C", "o = a + b"), ("D", "o = a * b")):
        compute = state.add_tasklet(f"t{out}", {"a", "b"}, {"o"}, code)
        for read, conn in zip(reads, "ab"):
            state.add_edge(read, None, compute, conn, Memlet(f"{read.data}[{index}]"))
        if in_map:
            state.add_memlet_path(compute, exit_, state.add_access(out), src_conn="o", memlet=Memlet(f"{out}[i]"))
        else:
            state.add_edge(compute, "o", state.add_access(out), None, Memlet(f"{out}[0]"))
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("implementation", ["legacy", "experimental_readable"])
@pytest.mark.parametrize("in_map", [False, True])
def test_order_hub_compiles_to_nothing_and_orders(implementation: str, in_map: bool):
    # Reproducer: the empty ``order_hub`` tasklet ``keep_order_through`` inserts must emit no code and keep the order.
    with dace.config.set_temporary("compiler", "cpu", "implementation", value=implementation):
        sdfg = hub_program(in_map, f"order_hub_{implementation}_{int(in_map)}")
        arrays = {array: np.zeros(4) for array in "ABCD"}
        sdfg(**arrays)
    count = 4 if in_map else 1
    assert np.all(arrays["C"][:count] == 3.0) and np.all(arrays["D"][:count] == 2.0)


def test_order_hub_in_a_gpu_kernel_generates():
    # Reproducer: an ``order_hub`` inside a GPU kernel map goes through the CUDA generator (code only, no device).
    sdfg = hub_program(True, "order_hub_gpu")
    sdfg.apply_gpu_transformations()
    with dace.config.set_temporary("compiler", "cuda", "chiplet_number", value=1):
        with dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"):
            objects = codegen.generate_code(sdfg)
    assert any(o.language == "cu" and "order_hub" in o.clean_code for o in objects)


def ordered_two_steps_out(name):
    """``first`` writes ``X`` and ``last`` reads it. ``bystander``, ahead of ``last``, touches neither: a node the test
    puts between ``first`` and ``bystander`` is all that orders the two."""
    sdfg = dace.SDFG(name)
    for array in "XYZ":
        sdfg.add_array(array, [4], dace.float64)
    state = sdfg.add_state("state")
    first = state.add_tasklet("first", {}, {"o"}, "o = 1")
    state.add_edge(first, "o", state.add_write("X"), None, Memlet("X[0]"))
    bystander = state.add_tasklet("bystander", {}, {"o"}, "o = 2")
    state.add_edge(bystander, "o", state.add_write("Y"), None, Memlet("Y[0]"))
    last = state.add_tasklet("last", {"i"}, {"o"}, "o = i")
    state.add_edge(state.add_read("X"), None, last, "i", Memlet("X[0]"))
    state.add_edge(last, "o", state.add_write("Z"), None, Memlet("Z[0]"))
    state.add_nedge(bystander, state.in_edges(last)[0].src, Memlet())
    return state, first, bystander, last


def by_remove_node(state, first, bystander):
    middle = state.add_tasklet("middle", {}, {}, "pass")
    state.add_nedge(first, middle, Memlet())
    state.add_nedge(middle, bystander, Memlet())
    state.remove_node(middle)


def by_remove_nodes_from(state, first, bystander):
    middle, second = (state.add_tasklet(name, {}, {}, "pass") for name in ("middle", "second"))
    state.add_nedge(first, middle, Memlet())
    state.add_nedge(middle, second, Memlet())
    state.add_nedge(second, bystander, Memlet())
    state.remove_nodes_from([middle, second])


def by_dead_dataflow_elimination(state, first, bystander, size=1, reads=True):
    state.sdfg.add_transient("unread", [size], dace.float64)
    dead = state.add_tasklet("dead", {"i"} if reads else {}, {"o"}, "o = i" if reads else "o = 3")
    if reads:
        state.sdfg.add_array("W", [4], dace.float64)
        state.add_edge(state.add_read("W"), None, dead, "i", Memlet("W[0]"))
    written = state.add_access("unread")
    state.add_edge(dead, "o", written, None, Memlet("unread[0]"))
    state.add_nedge(first, dead, Memlet())
    state.add_nedge(written, bystander, Memlet())
    Pipeline([DeadDataflowElimination()]).apply_pass(state.sdfg, {})
    assert dead not in state.nodes()


def by_dead_partial_write(state, first, bystander):
    by_dead_dataflow_elimination(state, first, bystander, size=4)


def by_dead_partial_constant(state, first, bystander):
    by_dead_dataflow_elimination(state, first, bystander, size=4, reads=False)


def by_dropped_writer(state, first, bystander):
    state.sdfg.add_array("W", [4], dace.float64)
    writer = state.add_tasklet("writer", {}, {"o"}, "o = 3")
    state.add_edge(writer, "o", state.add_write("W"), None, Memlet("W[0]"))
    state.add_nedge(first, writer, Memlet())
    state.add_nedge(writer, bystander, Memlet())
    dead_stores.drop_writer(state, writer)
    assert writer not in state.nodes()


def by_dropped_fill(state, first, bystander):
    state.sdfg.add_array("W", [4], dace.float64)
    fill = dead_stores.FillLibraryNode("fill", value=0)
    state.add_node(fill)
    zeroed = state.add_access("W")
    state.add_edge(fill, dead_stores.FillLibraryNode.OUTPUT_CONNECTOR_NAME, zeroed, None, Memlet("W[0:4]"))
    state.add_nedge(first, fill, Memlet())
    state.add_nedge(zeroed, bystander, Memlet())
    dead_stores.drop_fill(state, fill, zeroed)


def by_dropped_fill_map(state, first, bystander):
    state.sdfg.add_array("W", [4], dace.float64)
    zeroed = state.add_access("W")
    _, entry, _ = state.add_mapped_tasklet(
        "zero", {"i": "0:4"}, {}, "o = 0", {"o": Memlet("W[i]")}, external_edges=True, output_nodes={"W": zeroed}
    )
    state.add_nedge(first, entry, Memlet())
    state.add_nedge(zeroed, bystander, Memlet())
    dead_stores.narrow_fill_map(state, entry, (-1, None))


REMOVALS = (
    by_remove_node,
    by_remove_nodes_from,
    by_dead_dataflow_elimination,
    by_dead_partial_write,
    by_dead_partial_constant,
    by_dropped_writer,
    by_dropped_fill,
    by_dropped_fill_map,
)


# Reproducer (never remove): only the two neighbours of the removed node were compared, so ``last`` could read ``X``
# before ``first`` wrote it
@pytest.mark.parametrize("remove", REMOVALS)
def test_removal_keeps_an_order_two_steps_out(remove):
    state, first, bystander, last = ordered_two_steps_out(remove.__name__)
    remove(state, first, bystander)
    assert last in set(state.bfs_nodes(first))


def test_removal_keeps_the_order_behind_a_map_that_fills_an_array():
    """``fill -> a -> middle -> b -> use -> a[0]``: ``a`` and ``b`` share no data, the fill and ``use`` do."""
    sdfg = dace.SDFG("removal_behind_a_fill")
    for name in "ab":
        sdfg.add_array(name, [4], dace.float64)
    state = sdfg.add_state()
    filled, read = state.add_access("a"), state.add_access("b")
    state.add_mapped_tasklet(
        "fill", {"i": "0:4"}, {}, "o = 1.0", {"o": Memlet("a[i]")}, external_edges=True, output_nodes={"a": filled}
    )
    middle = state.add_tasklet("middle", {}, {}, "pass")
    use = state.add_tasklet("use", {"x"}, {"y"}, "y = x")
    state.add_nedge(filled, middle, Memlet())
    state.add_nedge(middle, read, Memlet())
    state.add_edge(read, None, use, "x", Memlet("b[1]"))
    state.add_edge(use, "y", state.add_access("a"), None, Memlet("a[0]"))
    state.remove_node(middle)
    assert use in set(state.bfs_nodes(filled))


# Reproducer (never remove): icon_aes_graupel, and lulesh with a view, stopped with StopIteration in a half-removed map
@pytest.mark.parametrize("view", [False, True])
def test_removal_beside_a_scope_that_is_taken_apart(view):
    """``inner``, copied out through the map exit or a view of what is behind it, lost its path beyond the exit: what
    it stores is not known, so the order of the removed node stays."""
    state, first, bystander, last = ordered_two_steps_out(f"removal_beside_a_broken_scope_{int(view)}")
    if view:
        state.sdfg.add_view("inner", [1], dace.float64)
    else:
        state.sdfg.add_transient("inner", [1], dace.float64)
    entry, exit_node = state.add_map("m", {"i": "0:4"})
    write = state.add_tasklet("write", {}, {"o"}, "o = 4")
    inner = state.add_access("inner")
    state.add_nedge(entry, write, Memlet())
    state.add_edge(write, "o", inner, None, Memlet("inner[0]"))
    state.add_memlet_path(inner, exit_node, state.add_write("Y"), memlet=Memlet("Y[i]"))
    state.add_nedge(last, entry, Memlet())
    state.remove_edge(state.out_edges(exit_node)[0])
    by_remove_node(state, first, bystander)
    assert last in set(state.bfs_nodes(first))


def test_removal_adds_no_edge_where_another_path_orders_the_conflict():
    state, first, bystander, last = ordered_two_steps_out("removal_ordered_elsewhere")
    state.add_nedge(first, last, Memlet())
    before = empty_edges(state)
    by_remove_node(state, first, bystander)
    assert empty_edges(state) == before


def test_removal_adds_no_edge_beside_a_map_without_a_conflict():
    """The map writes ``X`` ahead of ``first`` and ``last`` reads ``Q``: a scope in the way is no conflict."""
    sdfg = dace.SDFG("removal_beside_a_map")
    for name in "XYZQ":
        sdfg.add_array(name, [4], dace.float64)
    state = sdfg.add_state()
    filled = state.add_access("X")
    state.add_mapped_tasklet(
        "fill", {"i": "0:4"}, {}, "o = 1.0", {"o": Memlet("X[i]")}, external_edges=True, output_nodes={"X": filled}
    )
    first = state.add_tasklet("first", {"i"}, {"o"}, "o = i")
    state.add_edge(filled, None, first, "i", Memlet("X[0]"))
    state.add_edge(first, "o", state.add_write("Y"), None, Memlet("Y[0]"))
    second = state.add_tasklet("second", {}, {"o"}, "o = 2")
    written = state.add_access("Z")
    state.add_edge(second, "o", written, None, Memlet("Z[0]"))
    last = state.add_tasklet("last", {"i"}, {"o"}, "o = i")
    state.add_edge(written, None, last, "i", Memlet("Z[0]"))
    state.add_edge(last, "o", state.add_write("Q"), None, Memlet("Q[0]"))
    before = empty_edges(state)
    by_remove_node(state, first, second)
    assert empty_edges(state) == before


if __name__ == "__main__":
    test_removal_keeps_a_conflicting_order()
    test_detach_drops_the_order()
    test_removal_drops_an_order_without_conflict()
    test_side_effects_keep_the_order()
    test_many_to_many_goes_through_one_hub()
    test_war_order_by_empty_edge_runs()
    test_control_flow_explicit_removal_keeps_valid_start_state()
    test_inline_sinkless_region_discards_unconnectable_exit()
    test_a_tasklet_leaves_a_detached_state_copy()
    for implementation in ("legacy", "experimental_readable"):
        test_order_hub_compiles_to_nothing_and_orders(implementation, False)
        test_order_hub_compiles_to_nothing_and_orders(implementation, True)
    test_order_hub_in_a_gpu_kernel_generates()
    for remove in REMOVALS:
        test_removal_keeps_an_order_two_steps_out(remove)
    test_removal_keeps_the_order_behind_a_map_that_fills_an_array()
    for view in (False, True):
        test_removal_beside_a_scope_that_is_taken_apart(view)
    test_removal_adds_no_edge_where_another_path_orders_the_conflict()
    test_removal_adds_no_edge_beside_a_map_without_a_conflict()
