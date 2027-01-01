# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.

import dace
from dace import dtypes
from dace.sdfg.state import LoopRegion
from dace.transformation.helpers import all_isedges_between, constant_symbols, get_parent_map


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


def test_loop_variables_are_not_constant_symbols():
    sdfg = dace.SDFG("loop_symbols")
    for name in ("N", "i", "assigned"):
        sdfg.add_symbol(name, dace.int64)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state(is_start_block=True)
    sdfg.add_state_after(loop, assignments={"assigned": "N + 1"})
    assert constant_symbols(sdfg) == {"N"}


def test_get_parent_map_with_schedules():
    """Maps with other schedules are skipped, in the same state and across nested SDFGs."""
    nested = dace.SDFG("nested")
    body = nested.add_state()
    inner_entry, inner_exit = body.add_map("inner", {"k": "0:4"}, dtypes.ScheduleType.GPU_ThreadBlock)
    body.add_nedge(inner_entry, inner_exit, dace.Memlet())

    sdfg = dace.SDFG("parent_map")
    state = sdfg.add_state()
    kernel_entry, kernel_exit = state.add_map("kernel", {"i": "0:4"}, dtypes.ScheduleType.GPU_Device)
    loop_entry, loop_exit = state.add_map("loop", {"j": "0:4"}, dtypes.ScheduleType.Sequential)
    node = state.add_nested_sdfg(nested, {}, {})
    path = [kernel_entry, loop_entry, node, loop_exit, kernel_exit]
    for src, dst in zip(path, path[1:]):
        state.add_nedge(src, dst, dace.Memlet())

    assert get_parent_map(body, inner_entry) == (loop_entry, state)
    assert get_parent_map(body, inner_entry, dtypes.GPU_KERNEL_SCHEDULES) == (kernel_entry, state)
    assert get_parent_map(state, loop_entry, dtypes.GPU_KERNEL_SCHEDULES) == (kernel_entry, state)
    assert get_parent_map(body, inner_entry, [dtypes.ScheduleType.CPU_Multicore]) is None
    assert get_parent_map(state, kernel_entry, dtypes.GPU_KERNEL_SCHEDULES) is None


if __name__ == "__main__":
    test_loop_variables_are_not_constant_symbols()
    test_all_isedges_between_consecutive_loops()
    test_all_isedges_between_nested_loops()
    test_get_parent_map_with_schedules()
