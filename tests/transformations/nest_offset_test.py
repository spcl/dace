# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A nest may index a container from another origin than its parent does (``offset``): Fortran lower bounds."""

import numpy as np

import dace
from dace import Memlet, symbolic
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.interstate import InlineSDFG, LoopToMap, MoveLoopIntoMap
from dace.transformation.interstate.expand_nested_sdfg_inputs import ExpandNestedSDFGInputs
from dace.transformation.interstate.loop_to_map import exact_accesses, nested_bindings
from dace.transformation.interstate.move_loop_into_map import map_accesses
from dace.transformation.passes.analysis.element_ranges import element_ranges
from dace.transformation.passes.canonicalize.annotate_loop_kinds import AnnotateLoopKinds
from dace.transformation.passes.loop_range_reduction import LoopRangeReduction
from dace.transformation.passes.move_array_out_of_kernel import read_in_kernel_sdfg
from dace.transformation.passes.parallelization.contracts.versioning import LevelLoop

N = 64


def add_increment(state: dace.SDFGState, read: str, write: str) -> None:
    tasklet = state.add_tasklet("t", {"x"}, {"y"}, "y = x + 1")
    state.add_edge(state.add_read("a"), None, tasklet, "x", Memlet(read))
    state.add_edge(tasklet, "y", state.add_write("o"), None, Memlet(write))


def loop_over_nest(read: str, read_offset: int, write_offset: int) -> dace.SDFG:
    """``for i``: a nest reading connector ``a`` and writing ``o[i]``, both of them the array ``A``."""
    sdfg = dace.SDFG(f"loop_over_nest_{read_offset + 9}_{write_offset + 9}_{len(read)}")
    sdfg.add_array("A", [N], dace.float64)
    inner = dace.SDFG("body")
    inner.add_symbol("i", dace.int64)
    inner.add_array("a", [N], dace.float64, offset=[read_offset])
    inner.add_array("o", [N], dace.float64, offset=[write_offset])
    add_increment(inner.add_state(), read, "o[i]")
    loop = LoopRegion("loop", f"i < {N - 2}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    nest = state.add_nested_sdfg(inner, {"a"}, {"o"}, {"i": "i"})
    state.add_edge(state.add_read("A"), None, nest, "a", Memlet(f"A[0:{N}]"))
    state.add_edge(nest, "o", state.add_write("A"), None, Memlet(f"A[0:{N}]"))
    sdfg.validate()
    return sdfg


# Reproducer (never remove): LoopToMap ignored the offset of a nest's descriptor and mapped a serial chain
def test_loop_to_map_keeps_a_chain_hidden_by_offsets():
    sdfg = loop_over_nest("a[i]", 0, 1)
    assert sdfg.apply_transformations_repeated(LoopToMap) == 0
    a = np.zeros(N)
    sdfg(A=a)
    expected = np.zeros(N)
    for i in range(N - 2):
        expected[i + 1] = expected[i] + 1
    np.testing.assert_array_equal(a, expected)


def test_loop_to_map_still_maps_an_in_place_update_through_shifted_descriptors():
    # ``a[i + 1]`` from origin 0 and ``o[i]`` from origin 1 are one element
    sdfg = loop_over_nest("a[i + 1]", 0, 1)
    assert sdfg.apply_transformations_repeated(LoopToMap) == 1
    a = np.arange(N, dtype=np.float64)
    sdfg(A=a)
    expected = np.arange(N, dtype=np.float64)
    expected[1 : N - 1] += 1
    np.testing.assert_array_equal(a, expected)


def sweep_over_lanes() -> dace.SDFG:
    """``for i: map j``: a nest that reads ``A[i - 1, j + 1]`` as ``a[i - 1, j]`` and writes ``A[i, j]``."""
    rows, lanes = 6, N
    sdfg = dace.SDFG("sweep_over_lanes")
    sdfg.add_array("A", [rows, lanes], dace.float64)
    inner = dace.SDFG("body")
    inner.add_symbol("i", dace.int64)
    inner.add_symbol("j", dace.int64)
    inner.add_array("a", [rows, lanes], dace.float64, offset=[0, 1])
    inner.add_array("o", [rows, lanes], dace.float64)
    add_increment(inner.add_state(), "a[i - 1, j]", "o[i, j]")
    loop = LoopRegion("loop", f"i < {rows}", "i", "i = 1", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    entry, exit_node = state.add_map("lanes", {"j": f"0:{lanes - 1}"})
    nest = state.add_nested_sdfg(inner, {"a"}, {"o"}, {"i": "i", "j": "j"})
    whole = f"A[0:{rows}, 0:{lanes}]"
    state.add_memlet_path(state.add_read("A"), entry, nest, dst_conn="a", memlet=Memlet(whole))
    state.add_memlet_path(nest, exit_node, state.add_write("A"), src_conn="o", memlet=Memlet(whole))
    sdfg.validate()
    return sdfg


# Reproducer (never remove): MoveLoopIntoMap ignored a nest's offset and moved a loop into lanes it connects
def test_loop_stays_outside_lanes_that_an_offset_connects():
    sdfg = sweep_over_lanes()
    assert sdfg.apply_transformations_repeated(MoveLoopIntoMap) == 0
    a = np.arange(6 * N, dtype=np.float64).reshape(6, N)
    expected = a.copy()
    for i in range(1, 6):
        expected[i, : N - 1] = expected[i - 1, 1:] + 1
    sdfg(A=a)
    np.testing.assert_array_equal(a, expected)


# Reproducer (never remove): the lane analysis listed a nest's accesses in the nest's indices
def test_lane_accesses_of_a_nest_are_in_the_container_indices():
    sdfg = sweep_over_lanes()
    state = next(s for loop in sdfg.nodes() for s in loop.nodes())
    entry = next(n for n in state.nodes() if isinstance(n, dace.nodes.MapEntry))
    reads = [str(subset) for _, subset, write in map_accesses(state, entry) if not write]
    assert reads == ["i - 1, j + 1"]


def guarded_map(offset: int) -> dace.SDFG:
    """``map i``: a nest guarded by the constant table ``C``, which it indexes from ``offset``."""
    sdfg = dace.SDFG(f"guarded_map_{offset}")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [20], dace.float64)
    sdfg.add_constant("C", table())
    sdfg.add_array("C", [20], dace.int64)
    inner = dace.SDFG("body")
    inner.add_symbol("i", dace.int64)
    inner.add_array("C", [20], dace.int64, offset=[offset])
    inner.add_array("A", [20], dace.float64)
    inner.add_array("B", [20], dace.float64)
    guard = ConditionalBlock("guard")
    inner.add_node(guard, is_start_block=True)
    body = ControlFlowRegion("then", sdfg=inner)
    guard.add_branch(CodeBlock("C[i] > 0"), body)
    state = body.add_state(is_start_block=True)
    tasklet = state.add_tasklet("t", {"x"}, {"y"}, "y = x + 1")
    state.add_edge(state.add_read("A"), None, tasklet, "x", Memlet("A[i]"))
    state.add_edge(tasklet, "y", state.add_write("B"), None, Memlet("B[i]"))
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:19"})
    nest = state.add_nested_sdfg(inner, {"A", "C"}, {"B"}, {"i": "i"})
    state.add_memlet_path(state.add_read("A"), entry, nest, dst_conn="A", memlet=Memlet("A[0:20]"))
    state.add_memlet_path(state.add_read("C"), entry, nest, dst_conn="C", memlet=Memlet("C[0:20]"))
    state.add_memlet_path(nest, exit_node, state.add_write("B"), src_conn="B", memlet=Memlet("B[0:20]"))
    sdfg.validate()
    return sdfg


def table() -> np.ndarray:
    values = np.zeros(20, dtype=np.int64)
    values[5:11] = 1
    return values


# Reproducer (never remove): LoopRangeReduction read a nest's constant table without the nest's offset
def test_range_reduction_reads_a_shifted_table_where_the_nest_does():
    sdfg = guarded_map(1)
    LoopRangeReduction().apply_pass(sdfg, {})
    a = np.arange(20, dtype=np.float64)
    b = np.zeros(20)
    sdfg(A=a, B=b, C=table())
    np.testing.assert_array_equal(b, np.where(np.append(table()[1:], 0) > 0, a + 1, 0))


def nest_reading_from(offset: int) -> tuple[dace.SDFG, dace.SDFG]:
    """``T[k] = k``, then a nest that reads ``T`` as ``t``, indexing it from ``offset``."""
    sdfg = dace.SDFG(f"nest_reading_from_{offset}")
    sdfg.add_array("T", [10], dace.int64, transient=True)
    sdfg.add_array("B", [10], dace.int64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("fill", {"k": "0:10"})
    tasklet = state.add_tasklet("t", {}, {"y"}, "y = k")
    state.add_edge(entry, None, tasklet, None, Memlet())
    filled = state.add_access("T")
    state.add_memlet_path(tasklet, exit_node, filled, src_conn="y", memlet=Memlet("T[k]"))
    inner = dace.SDFG("body")
    inner.add_array("t", [10], dace.int64, offset=[offset])
    inner.add_array("o", [10], dace.int64)
    body = inner.add_state()
    body.add_nedge(body.add_read("t"), body.add_write("o"), Memlet("t[0:9]"))
    nest = state.add_nested_sdfg(inner, {"t"}, {"o"})
    state.add_edge(filled, None, nest, "t", Memlet("T[0:10]"))
    state.add_edge(nest, "o", state.add_write("B"), None, Memlet("B[0:10]"))
    return sdfg, inner


# Reproducer (never remove): element_ranges gave the value of the neighboring element through a shifted connector
def test_element_ranges_reads_through_a_shifted_connector():
    _, inner = nest_reading_from(1)
    j = symbolic.symbol("j", dace.int64)
    ((low, high),) = element_ranges(inner, "t", [j])
    assert (str(low), str(high)) == ("j + 1", "j + 1")


# Reproducer (never remove): a kernel read lifted out of a nest named the neighboring element
def test_kernel_read_through_a_shifted_connector_names_the_container_element():
    sdfg, inner = nest_reading_from(1)
    container, index = read_in_kernel_sdfg([inner, sdfg], inner, "t", "j")
    assert (container, [str(i) for i in index]) == ("T", ["j + 1"])


# Reproducer (never remove): the class hint did not prove the chain that a connector's offset hides
def test_class_hint_sees_a_chain_hidden_by_offsets():
    sdfg = loop_over_nest("a[i]", 0, 1)
    AnnotateLoopKinds().apply_pass(sdfg, {})
    loop = next(block for block in sdfg.nodes() if isinstance(block, LoopRegion))
    assert loop.specialization_hint.startswith("sequential -- proven dependence on A[i]")


def table_reading_nest() -> tuple[dace.SDFG, dace.SDFGState, dace.nodes.NestedSDFG]:
    """A nest that reads ``idx`` as ``t`` from origin 1: ``k = t[i]``, and writes ``o[k]`` where ``t[i] > 0``."""
    sdfg = dace.SDFG("table_reading_nest")
    sdfg.add_array("idx", [N], dace.int64)
    sdfg.add_array("A", [N], dace.float64)
    inner = dace.SDFG("body")
    inner.add_symbol("i", dace.int64)
    inner.add_array("t", [N], dace.int64, offset=[1])
    inner.add_array("o", [N], dace.float64)
    guard = ConditionalBlock("guard")
    inner.add_node(guard, is_start_block=True)
    body = ControlFlowRegion("then", sdfg=inner)
    guard.add_branch(CodeBlock("t[i] > 0"), body)
    first = body.add_state(is_start_block=True)
    second = body.add_state_after(first, assignments={"k": "t[i]"})
    tasklet = second.add_tasklet("t", {}, {"y"}, "y = 1")
    second.add_edge(tasklet, "y", second.add_write("o"), None, Memlet("o[k]"))
    state = sdfg.add_state()
    nest = state.add_nested_sdfg(inner, {"t"}, {"o"}, {"i": "0"})
    state.add_edge(state.add_read("idx"), None, nest, "t", Memlet(f"idx[0:{N}]"))
    state.add_edge(nest, "o", state.add_write("A"), None, Memlet(f"A[0:{N}]"))
    return sdfg, state, nest


# Reproducer (never remove): a symbol and a guard loaded in a nest named the neighboring element of the table
def test_loads_of_a_nest_name_the_container_element():
    _, state, nest = table_reading_nest()
    assert str(nested_bindings(state, nest)["k"]) == "idx[i + 1]"
    ((access,),) = [exact_accesses(state, edge) for edge in state.out_edges(nest)]
    assert "t[" not in str(access.guard)


# Reproducer (never remove): code generation lowered a mapped load onto a connector that counts from another origin
def test_mapped_load_reads_the_element_it_names():
    sdfg = dace.SDFG("mapped_load")
    sdfg.add_array("idx", [8], dace.int64)
    sdfg.add_array("B", [8], dace.int64)
    sdfg.add_array("C", [8], dace.int64)
    inner = dace.SDFG("body")
    inner.add_symbol("s", dace.int64)
    inner.add_array("t", [8], dace.int64, offset=[1])
    inner.add_array("o", [8], dace.int64)
    inner.add_array("p", [8], dace.int64)
    body = inner.add_state()
    body.add_nedge(body.add_read("t"), body.add_write("p"), Memlet("t[0:7]", other_subset="0:7"))
    tasklet = body.add_tasklet("t", {}, {"y"}, "y = s")
    body.add_edge(tasklet, "y", body.add_write("o"), None, Memlet("o[0]"))
    state = sdfg.add_state()
    nest = state.add_nested_sdfg(inner, {"t"}, {"o", "p"}, {"s": "idx[2]"})
    state.add_edge(state.add_read("idx"), None, nest, "t", Memlet("idx[0:8]"))
    state.add_edge(nest, "o", state.add_write("B"), None, Memlet("B[0:8]"))
    state.add_edge(nest, "p", state.add_write("C"), None, Memlet("C[0:8]"))
    b = np.zeros(8, np.int64)
    sdfg(idx=np.arange(8, dtype=np.int64) * 10, B=b, C=np.zeros(8, np.int64))
    assert b[0] == 20


# Reproducer (never remove): the level schedule proof took a nest's column read for the neighboring entry
def test_level_schedule_reads_the_column_entry_the_nest_reads():
    sdfg = dace.SDFG("level_reads")
    for name in ("x", "indices"):
        sdfg.add_array(name, [N], dace.int64)
    sdfg.add_array("y", [1], dace.int64)
    inner = dace.SDFG("body")
    inner.add_symbol("j", dace.int64)
    inner.add_array("xx", [N], dace.int64)
    inner.add_array("col", [N], dace.int64, offset=[1])
    inner.add_array("o", [1], dace.int64)
    first = inner.add_state(is_start_block=True)
    second = inner.add_state_after(first, assignments={"c": "col[j]"})
    second.add_edge(second.add_read("xx"), None, second.add_write("o"), None, Memlet("xx[c]", other_subset="0"))
    loop = LoopRegion("row", "row < 8", "row", "row = 0", "row = row + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("s", is_start_block=True)
    entry, exit_node = state.add_map("m", {"j": "0:4"})
    nest = state.add_nested_sdfg(inner, {"xx", "col"}, {"o"}, {"j": "j"})
    state.add_memlet_path(state.add_read("x"), entry, nest, dst_conn="xx", memlet=Memlet(f"x[0:{N}]"))
    state.add_memlet_path(state.add_read("indices"), entry, nest, dst_conn="col", memlet=Memlet(f"indices[0:{N}]"))
    state.add_memlet_path(nest, exit_node, state.add_write("y"), src_conn="o", memlet=Memlet("y[0]"))
    level = LevelLoop(loop)
    loads = []
    level.read_at = lambda subset, iterators, layers, order: loads.append(str(layers[0]["c"])) or set()
    level.reads(state, next(e for e in state.in_edges(entry) if e.data.data == "x"), "order")
    assert loads == ["indices[j + 1]"]


# Reproducer (never remove): ExpandNestedSDFGInputs replaced a connector's descriptor and lost its offset
def test_expansion_leaves_a_connector_with_its_own_origin():
    sdfg = dace.SDFG("expand_shifted")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    inner = dace.SDFG("body")
    inner.add_array("a", [N], dace.float64, offset=[1])
    inner.add_array("o", [N], dace.float64)
    add_increment(inner.add_state(), "a[5]", "o[0]")
    state = sdfg.add_state()
    nest = state.add_nested_sdfg(inner, {"a"}, {"o"})
    state.add_edge(state.add_read("A"), None, nest, "a", Memlet(f"A[1:{N}]"))
    state.add_edge(nest, "o", state.add_write("B"), None, Memlet(f"B[0:{N}]"))
    sdfg.apply_transformations_repeated(ExpandNestedSDFGInputs)
    a, b = np.arange(N, dtype=np.float64), np.zeros(N)
    sdfg(A=a, B=b)
    assert b[0] == 7


# Reproducer (never remove): InlineSDFG made a shifted connector a view of the edge's subset, not of the container
def test_inlining_a_shifted_connector_keeps_its_element():
    sdfg = dace.SDFG("inline_shifted")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    inner = dace.SDFG("body")
    inner.add_array("a", [N], dace.float64, offset=[1])
    inner.add_array("o", [N], dace.float64)
    add_increment(inner.add_state(), "a[5]", "o[0]")
    state = sdfg.add_state()
    nest = state.add_nested_sdfg(inner, {"a"}, {"o"})
    state.add_edge(state.add_read("A"), None, nest, "a", Memlet(f"A[2:{N - 1}]"))
    state.add_edge(nest, "o", state.add_write("B"), None, Memlet(f"B[0:{N}]"))
    assert sdfg.apply_transformations_repeated(InlineSDFG) == 1
    a, b = np.arange(N, dtype=np.float64), np.zeros(N)
    sdfg(A=a, B=b)
    assert b[0] == 7


def test_lane_accesses_are_refused_where_the_ranks_differ():
    sdfg = dace.SDFG("lanes_of_another_rank")
    sdfg.add_array("A", [4, 4], dace.float64, offset=[1, 1])
    inner = dace.SDFG("body")
    inner.add_array("a", [16], dace.float64)
    body = inner.add_state()
    body.add_nedge(body.add_read("a"), body.add_write("a"), Memlet("a[0]"))
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"j": "0:4"})
    nest = state.add_nested_sdfg(inner, {"a"}, set())
    state.add_memlet_path(state.add_read("A"), entry, nest, dst_conn="a", memlet=Memlet("A[0:4, 0:4]"))
    state.add_nedge(nest, exit_node, Memlet())
    assert map_accesses(state, entry) is None


if __name__ == "__main__":
    test_loop_to_map_keeps_a_chain_hidden_by_offsets()
    test_loop_to_map_still_maps_an_in_place_update_through_shifted_descriptors()
    test_loop_stays_outside_lanes_that_an_offset_connects()
    test_lane_accesses_of_a_nest_are_in_the_container_indices()
    test_range_reduction_reads_a_shifted_table_where_the_nest_does()
    test_element_ranges_reads_through_a_shifted_connector()
    test_kernel_read_through_a_shifted_connector_names_the_container_element()
    test_class_hint_sees_a_chain_hidden_by_offsets()
    test_loads_of_a_nest_name_the_container_element()
    test_mapped_load_reads_the_element_it_names()
    test_level_schedule_reads_the_column_entry_the_nest_reads()
    test_expansion_leaves_a_connector_with_its_own_origin()
    test_inlining_a_shifted_connector_keeps_its_element()
    test_lane_accesses_are_refused_where_the_ranks_differ()
