# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later

import ast

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion
from dace.transformation.helpers import (
    all_isedges_between,
    names_in,
    nest_state_subgraph,
    reconnect_edge_through_map,
)
from dace.transformation.passes.analysis.loop_analysis import enclosing_loops
from dace.transformation.passes.cpu_specialization.chunk_stream_compaction import inside_map


def _make_consecutive_loops_sdfg():
    sdfg = dace.SDFG("consecutive_loops")

    before_first = sdfg.add_state("before_first", is_start_block=True)
    first_body = sdfg.add_state("first_body")
    between_loops = sdfg.add_state("between_loops")
    sdfg.add_loop(before_first, first_body, between_loops, "i", "0", "i < 4", "i + 1", label="first_loop")

    second_body = sdfg.add_state("second_body")
    after_second = sdfg.add_state("after_second")
    sdfg.add_loop(between_loops, second_body, after_second, "j", "0", "j < 4", "j + 1", label="second_loop")

    return sdfg


def _make_nested_loops_sdfg():
    sdfg = dace.SDFG("nested_loops")

    before_outer = sdfg.add_state("before_outer", is_start_block=True)
    outer_before_inner = sdfg.add_state("outer_before_inner")
    inner_body = sdfg.add_state("inner_body")
    after_inner = sdfg.add_state("after_inner")
    after_outer = sdfg.add_state("after_outer")

    sdfg.add_loop(outer_before_inner, inner_body, after_inner, "j", "0", "j < 4", "j + 1", label="inner_loop")
    sdfg.add_loop(
        before_outer,
        outer_before_inner,
        after_outer,
        "i",
        "0",
        "i < 4",
        "i + 1",
        label="outer_loop",
        loop_end_block=after_inner,
    )

    return sdfg


def _edge_signature(edge):
    return (
        edge.src.label,
        type(edge.src).__name__,
        getattr(edge.src.parent_graph, "label", None),
        edge.dst.label,
        type(edge.dst).__name__,
        getattr(edge.dst.parent_graph, "label", None),
        edge.data.condition.as_string if edge.data.condition else None,
        tuple(sorted((str(k), str(v)) for k, v in edge.data.assignments.items())),
    )


def test_all_isedges_between_consecutive_loops():
    sdfg = _make_consecutive_loops_sdfg()
    blocks = {block.label: block for block in sdfg.all_control_flow_blocks()}

    edges_to_after_first = {
        _edge_signature(edge) for edge in all_isedges_between(blocks["first_body"], blocks["between_loops"])
    }
    assert edges_to_after_first == {
        ("first_loop", "LoopRegion", "consecutive_loops", "between_loops", "SDFGState", "consecutive_loops", "1", ()),
    }

    edges_to_second_body = {
        _edge_signature(edge) for edge in all_isedges_between(blocks["first_body"], blocks["second_body"])
    }
    assert edges_to_second_body == {
        ("first_loop", "LoopRegion", "consecutive_loops", "between_loops", "SDFGState", "consecutive_loops", "1", ()),
        ("between_loops", "SDFGState", "consecutive_loops", "second_loop", "LoopRegion", "consecutive_loops", "1", ()),
    }


def test_all_isedges_between_nested_loops():
    sdfg = _make_nested_loops_sdfg()
    blocks = {block.label: block for block in sdfg.all_control_flow_blocks()}

    edges_to_after_inner = {
        _edge_signature(edge) for edge in all_isedges_between(blocks["inner_body"], blocks["after_inner"])
    }
    assert edges_to_after_inner == {
        ("inner_loop", "LoopRegion", "outer_loop", "after_inner", "SDFGState", "outer_loop", "1", ()),
    }

    edges_to_after_outer = {
        _edge_signature(edge) for edge in all_isedges_between(blocks["inner_body"], blocks["after_outer"])
    }
    assert edges_to_after_outer == {
        ("inner_loop", "LoopRegion", "outer_loop", "after_inner", "SDFGState", "outer_loop", "1", ()),
        ("outer_loop", "LoopRegion", "nested_loops", "after_outer", "SDFGState", "nested_loops", "1", ()),
    }


def test_an_empty_edge_reconnects_through_a_map_without_connectors():
    """``s = 0`` inside a map is bound to the scope by an empty edge. Routed through a new inner map it must
    stay connector-free on both sides: one ``IN_``/``OUT_`` pair around a ``None`` left the memlet path
    walking back to a ``None`` connector."""
    sdfg = dace.SDFG("empty_edge_reconnect")
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state()
    me, mx = state.add_map("outer", dict(i="0:4"))
    seed = state.add_tasklet("seed", {}, {"__out"}, "__out = 0")
    state.add_nedge(me, seed, dace.Memlet())
    state.add_memlet_path(seed, mx, state.add_write("s"), src_conn="__out", memlet=dace.Memlet("s[0]"))
    inner_me, _ = state.add_map("inner", dict(j="0:1"))
    outer_edge, inner_edge = reconnect_edge_through_map(state, state.out_edges(me)[0], inner_me, True)
    for edge in (outer_edge, inner_edge):
        assert edge.data.is_empty() and edge.src_conn is None and edge.dst_conn is None
        assert state.memlet_path(edge) == [edge]


def loops_by_label(sdfg: dace.SDFG) -> dict[str, LoopRegion]:
    return {block.label: block for block in sdfg.all_control_flow_blocks() if isinstance(block, LoopRegion)}


def blocks_by_label(sdfg: dace.SDFG) -> dict[str, ControlFlowBlock]:
    return {block.label: block for block in sdfg.all_control_flow_blocks()}


def add_guarded_loop(region: ControlFlowRegion, sdfg: dace.SDFG, label: str) -> LoopRegion:
    """``if N > 0: for i ...`` inside ``region``; returns the loop."""
    guard = ConditionalBlock(f"{label}_guard", sdfg=sdfg)
    region.add_node(guard, is_start_block=True)
    branch = ControlFlowRegion(f"{label}_then", sdfg=sdfg)
    guard.add_branch(CodeBlock("N > 0"), branch)
    loop = LoopRegion(label, "i < 4", "i", "i = 0", "i = i + 1", sdfg=sdfg)
    branch.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True)
    return loop


def make_loop_in_conditional_sdfg() -> dace.SDFG:
    sdfg = dace.SDFG("loop_in_conditional")
    sdfg.add_symbol("N", dace.int64)
    add_guarded_loop(sdfg, sdfg, "guarded_loop")
    return sdfg


def make_loop_around_conditional_loop_sdfg() -> dace.SDFG:
    sdfg = dace.SDFG("loop_around_conditional_loop")
    sdfg.add_symbol("N", dace.int64)
    outer = LoopRegion("outer_loop", "k < 4", "k", "k = 0", "k = k + 1", sdfg=sdfg)
    sdfg.add_node(outer, is_start_block=True)
    add_guarded_loop(outer, sdfg, "inner_loop")
    return sdfg


def make_triple_nested_loops_sdfg() -> dace.SDFG:
    sdfg = dace.SDFG("triple_loops")
    outer = LoopRegion("outer_loop", "k < 4", "k", "k = 0", "k = k + 1", sdfg=sdfg)
    sdfg.add_node(outer, is_start_block=True)
    middle = LoopRegion("middle_loop", "j < 4", "j", "j = 0", "j = j + 1", sdfg=sdfg)
    outer.add_node(middle, is_start_block=True)
    inner = LoopRegion("inner_loop", "i < 4", "i", "i = 0", "i = i + 1", sdfg=sdfg)
    middle.add_node(inner, is_start_block=True)
    inner.add_state("body", is_start_block=True)
    return sdfg


def make_loop_with_nested_sdfg() -> tuple[dace.SDFG, dace.SDFG]:
    outer = dace.SDFG("outer")
    before = outer.add_state("before", is_start_block=True)
    body = outer.add_state("body")
    after = outer.add_state("after")
    outer.add_loop(before, body, after, "i", "0", "i < 4", "i + 1", label="outer_loop")
    inner = dace.SDFG("inner")
    inner.add_state("inner_body", is_start_block=True)
    body.add_nested_sdfg(inner, {}, {})
    return outer, inner


def add_map_with_nested_sdfg(state: dace.SDFGState, label: str) -> dace.SDFG:
    """Wrap a fresh nested SDFG in a map of ``state``; returns the nested SDFG."""
    inner = dace.SDFG(label)
    inner.add_state("inner_body", is_start_block=True)
    node = state.add_nested_sdfg(inner, {}, {})
    entry, exit_node = state.add_map(f"{label}_map", dict(i="0:4"))
    state.add_edge(entry, None, node, None, dace.Memlet())
    state.add_edge(node, None, exit_node, None, dace.Memlet())
    return inner


def add_nested_sdfg(state: dace.SDFGState, label: str) -> dace.SDFG:
    inner = dace.SDFG(label)
    inner.add_state("inner_body", is_start_block=True)
    state.add_nested_sdfg(inner, {}, {})
    return inner


def test_enclosing_loops_innermost_first() -> None:
    sdfg = _make_nested_loops_sdfg()
    blocks = blocks_by_label(sdfg)
    assert [loop.label for loop in enclosing_loops(blocks["inner_body"])] == ["inner_loop", "outer_loop"]
    assert [loop.label for loop in enclosing_loops(blocks["outer_before_inner"])] == ["outer_loop"]
    assert enclosing_loops(blocks["before_outer"]) == []


def test_enclosing_loops_of_a_loop_excludes_itself() -> None:
    sdfg = make_triple_nested_loops_sdfg()
    loops = loops_by_label(sdfg)
    assert [loop.label for loop in enclosing_loops(loops["middle_loop"])] == ["outer_loop"]
    assert [loop.label for loop in enclosing_loops(loops["inner_loop"])] == ["middle_loop", "outer_loop"]
    assert enclosing_loops(loops["outer_loop"]) == []


def test_enclosing_loops_sees_a_loop_through_a_conditional() -> None:
    sdfg = make_loop_in_conditional_sdfg()
    assert [loop.label for loop in enclosing_loops(blocks_by_label(sdfg)["body"])] == ["guarded_loop"]


def test_enclosing_loops_through_a_conditional_between_loops() -> None:
    sdfg = make_loop_around_conditional_loop_sdfg()
    assert [loop.label for loop in enclosing_loops(blocks_by_label(sdfg)["body"])] == ["inner_loop", "outer_loop"]
    assert [loop.label for loop in enclosing_loops(loops_by_label(sdfg)["inner_loop"])] == ["outer_loop"]


def test_enclosing_loops_stops_at_the_sdfg_boundary() -> None:
    outer, inner = make_loop_with_nested_sdfg()
    outer_body = blocks_by_label(outer)["body"]
    inner_body = blocks_by_label(inner)["inner_body"]
    assert [loop.label for loop in enclosing_loops(outer_body)] == ["outer_loop"]
    assert enclosing_loops(inner_body) == []


def test_inside_map_direct_nesting() -> None:
    outer = dace.SDFG("outer")
    state = outer.add_state("state", is_start_block=True)
    inner = add_map_with_nested_sdfg(state, "inner")
    assert inside_map(inner)
    assert not inside_map(outer)


def test_inside_map_through_an_intermediate_sdfg() -> None:
    outer = dace.SDFG("outer")
    state = outer.add_state("state", is_start_block=True)
    middle = add_map_with_nested_sdfg(state, "middle")
    deep = add_nested_sdfg(next(middle.states()), "deep")
    assert inside_map(deep)


def test_inside_map_false_without_an_enclosing_map() -> None:
    outer = dace.SDFG("outer")
    state = outer.add_state("state", is_start_block=True)
    inner = add_nested_sdfg(state, "inner")
    assert not inside_map(inner)
    assert not inside_map(outer)


def test_inside_map_counts_a_map_inside_a_loop() -> None:
    outer = dace.SDFG("outer")
    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1", sdfg=outer)
    outer.add_node(loop, is_start_block=True)
    state = loop.add_state("state", is_start_block=True)
    inner = add_map_with_nested_sdfg(state, "inner")
    assert inside_map(inner)


def test_inside_map_is_false_above_the_map() -> None:
    outer = dace.SDFG("outer")
    state = outer.add_state("state", is_start_block=True)
    middle = add_nested_sdfg(state, "middle")
    deep = add_map_with_nested_sdfg(next(middle.states()), "deep")
    assert not inside_map(middle)
    assert inside_map(deep)


def test_names_in_reads_expression_statement_and_ast() -> None:
    assert names_in("a[i] + min(b, c)") == {"a", "i", "min", "b", "c"}
    assert names_in("i = i + 1\nif a[i] > b: pass") == {"i", "a", "b"}
    assert list(names_in(ast.parse("b + a + b", mode="eval"))) == ["b", "a"]


# Reproducer (never remove): a map that ends at a symbol only an edge assigns was nested with the symbol as int (s481)
def test_nesting_a_map_keeps_the_type_of_a_symbol_an_edge_assigns() -> None:
    sdfg = dace.SDFG("nest_assigned_symbol")
    sdfg.add_array("a", [20], dace.float64)
    sdfg.add_scalar("last", dace.int64)
    first, second = sdfg.add_state(is_start_block=True), sdfg.add_state()
    sdfg.add_edge(first, second, dace.InterstateEdge(assignments={"end": "last"}))
    _, entry, _ = second.add_mapped_tasklet(
        "fill", {"i": "0:end"}, {}, "o = 1.0", {"o": dace.Memlet("a[i]")}, external_edges=True
    )
    nested = nest_state_subgraph(sdfg, second, second.scope_subgraph(entry))
    assert nested.sdfg.symbols["end"] == dace.int64
    sdfg.validate()


if __name__ == "__main__":
    test_nesting_a_map_keeps_the_type_of_a_symbol_an_edge_assigns()
    test_all_isedges_between_consecutive_loops()
    test_all_isedges_between_nested_loops()
    test_an_empty_edge_reconnects_through_a_map_without_connectors()
    test_enclosing_loops_innermost_first()
    test_enclosing_loops_of_a_loop_excludes_itself()
    test_enclosing_loops_sees_a_loop_through_a_conditional()
    test_enclosing_loops_through_a_conditional_between_loops()
    test_enclosing_loops_stops_at_the_sdfg_boundary()
    test_inside_map_direct_nesting()
    test_inside_map_through_an_intermediate_sdfg()
    test_inside_map_false_without_an_enclosing_map()
    test_inside_map_counts_a_map_inside_a_loop()
    test_inside_map_is_false_above_the_map()
    test_names_in_reads_expression_statement_and_ast()
