# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``InterchangeLoopsIntoLaneMaps``: a level loop over block maps becomes one block map with the loop inside."""

import re

import numpy as np
import pytest

import dace
from dace import nodes
from dace.libraries.standard.nodes import Reduce
from dace.properties import CodeBlock
from dace.sdfg.dealias import convert_legacy_nested_sdfgs
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.cpu_specialization.interchange_loops_into_lane_maps import (
    InterchangeLoopsIntoLaneMaps,
    iterator_indexes,
    unfold_small_maps,
)

NB, NK, NL = (dace.symbol(name) for name in ("NB", "NK", "NL"))


def level_sweep() -> dace.SDFG:
    """``for k in 1..NK: t[b, :] = q[b, k - 1, :] * 2; q[b, k, :] = q[b, k, :] + t[b, :]; s[b] += q[b, k, 0]``."""
    sdfg = dace.SDFG("level_sweep")
    sdfg.add_array("q", [NB, NK, NL], dace.float64)
    sdfg.add_array("s", [NB], dace.float64)
    sdfg.add_transient("t", [NB, NL], dace.float64)
    loop = LoopRegion("levels", "k < NK", "k", "k = 1", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    first = loop.add_state("scale", is_start_block=True)
    first.add_mapped_tasklet(
        "scale",
        {"b": "0:NB", "l": "0:NL"},
        {"x": dace.Memlet("q[b, k - 1, l]")},
        "y = 2 * x",
        {"y": dace.Memlet("t[b, l]")},
        external_edges=True,
    )
    second = loop.add_state_after(first, "accumulate")
    t = second.add_read("t")
    q_in, q_out = second.add_read("q"), second.add_write("q")
    entry, exit_node = second.add_map("add", {"b": "0:NB", "l": "0:NL"})
    tasklet = second.add_tasklet("add", {"a", "c"}, {"o"}, "o = a + c")
    second.add_memlet_path(q_in, entry, tasklet, dst_conn="a", memlet=dace.Memlet("q[b, k, l]"))
    second.add_memlet_path(t, entry, tasklet, dst_conn="c", memlet=dace.Memlet("t[b, l]"))
    second.add_memlet_path(tasklet, exit_node, q_out, src_conn="o", memlet=dace.Memlet("q[b, k, l]"))
    third = loop.add_state_after(second, "sum")
    third.add_mapped_tasklet(
        "sum",
        {"b": "0:NB"},
        {"x": dace.Memlet("q[b, k, 0]"), "acc": dace.Memlet("s[b]")},
        "out = acc + x",
        {"out": dace.Memlet("s[b]")},
        external_edges=True,
    )
    return sdfg


def test_level_loop_moves_into_one_block_map():
    sdfg = level_sweep()
    assert InterchangeLoopsIntoLaneMaps().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    # The loop now runs inside a map over the blocks
    loop = next(
        r for sd in sdfg.all_sdfgs_recursive() for r in sd.all_control_flow_regions() if isinstance(r, LoopRegion)
    )
    assert loop.sdfg is not sdfg and sdfg.start_block.entry_node(loop.sdfg.parent_nsdfg_node).map.range[0][1] == NB - 1

    rng = np.random.default_rng(0)
    q, s = rng.random((8, 6, 5)), rng.random(8)
    ref_q, ref_s = q.copy(), s.copy()
    for k in range(1, 6):
        ref_q[:, k, :] += 2 * ref_q[:, k - 1, :]
        ref_s += ref_q[:, k, 0]
    sdfg(q=q, s=s, NB=8, NK=6, NL=5)
    assert np.allclose(q, ref_q) and np.allclose(s, ref_s)


# Reproducer: cloudsc_monolith's level loop stayed outside its block maps (37 barriers per level): one block map
# named its lane parameter apart and touched only a block-local array, so that parameter's summed stride came out
# below the level iterator's, although both index with the same narrowest stride.
def test_a_lane_parameter_named_apart_does_not_refuse_the_loop():
    sdfg = level_sweep()
    sdfg.add_transient("u", [NB, NL], dace.float64)
    loop = next(r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion))
    last = next(s for s in loop.states() if s.label == "sum")
    copy = loop.add_state_after(last, "copy")
    copy.add_mapped_tasklet(
        "copy",
        {"c": "0:NB", "m": "0:NL"},
        {"x": dace.Memlet("t[c, m]")},
        "y = x",
        {"y": dace.Memlet("u[c, m]")},
        external_edges=True,
    )
    # A constant column width, as cloudsc's 64: the scores compare as numbers
    sdfg.replace_dict({"NL": 5})
    assert InterchangeLoopsIntoLaneMaps().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    rng = np.random.default_rng(1)
    q, s = rng.random((8, 6, 5)), rng.random(8)
    ref_q, ref_s = q.copy(), s.copy()
    for k in range(1, 6):
        ref_q[:, k, :] += 2 * ref_q[:, k - 1, :]
        ref_s += ref_q[:, k, 0]
    sdfg(q=q, s=s, NB=8, NK=6)
    assert np.allclose(q, ref_q) and np.allclose(s, ref_s)


def test_a_time_step_loop_stays_outside():
    """A loop whose iterator indexes nothing re-applies the same statements to the same cells: inside the lanes it only
    grows each lane's working set (fv3_xppm), so it is left alone."""
    sdfg = dace.SDFG("time_steps")
    sdfg.add_array("q", [NB, NL], dace.float64)
    sdfg.add_array("r", [NB, NL], dace.float64)
    loop = LoopRegion("steps", "k < NK", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    first = loop.add_state("twice", is_start_block=True)
    first.add_mapped_tasklet(
        "twice",
        {"b": "0:NB", "l": "0:NL"},
        {"x": dace.Memlet("q[b, l]")},
        "y = 2 * x",
        {"y": dace.Memlet("r[b, l]")},
        external_edges=True,
    )
    second = loop.add_state_after(first, "back")
    second.add_mapped_tasklet(
        "back",
        {"b": "0:NB", "l": "0:NL"},
        {"x": dace.Memlet("r[b, l]")},
        "y = x - 1",
        {"y": dace.Memlet("q[b, l]")},
        external_edges=True,
    )
    assert InterchangeLoopsIntoLaneMaps().apply_pass(sdfg, {}) is None


def test_a_loop_whose_iterator_bounds_an_inner_loop_indexes_its_cells():
    """``for k: for j in range(k): q[b, j] += 1``: ``k`` reaches the cells only through the inner bound, a
    triangular level sweep, not a time step."""
    sdfg = dace.SDFG("triangular")
    sdfg.add_array("q", [NB, NK], dace.float64)
    outer = LoopRegion("levels", "k < NK", "k", "k = 0", "k = k + 1")
    sdfg.add_node(outer, is_start_block=True)
    inner = LoopRegion("below", "j < k", "j", "j = 0", "j = j + 1")
    outer.add_node(inner, is_start_block=True)
    body = inner.add_state("bump", is_start_block=True)
    body.add_mapped_tasklet(
        "bump",
        {"b": "0:NB"},
        {"x": dace.Memlet("q[b, j]")},
        "y = x + 1",
        {"y": dace.Memlet("q[b, j]")},
        external_edges=True,
    )
    assert iterator_indexes(outer)


NI = dace.symbol("NI")


@dace.program
def column_steps(q: dace.float64[NI + 2, NB, NL], f: dace.float64[NI + 2, NB, NL]):
    """Time steps over stencils along ``i`` only: the ``(b, l)`` plane columns never interact."""
    for k in range(NK):
        for i, b, l in dace.map[1 : NI + 2, 0:NB, 0:NL]:
            f[i, b, l] = q[i - 1, b, l] - q[i, b, l]
        for i, b, l in dace.map[1 : NI + 1, 0:NB, 0:NL]:
            q[i, b, l] = q[i, b, l] + 0.25 * (f[i + 1, b, l] - f[i, b, l])


def test_stencil_time_steps_stay_outside_the_lanes():
    """A time-step loop over stencil maps (its iterator indexes nothing) stays outside the lanes."""
    sdfg = column_steps.to_sdfg(simplify=True)
    assert InterchangeLoopsIntoLaneMaps().apply_pass(sdfg, {}) is None


def weight_table_body() -> dace.SDFG:
    inner = dace.SDFG("weight")
    inner.add_array("w", [1], dace.float64)
    body = inner.add_state("set", is_start_block=True)
    body.add_edge(body.add_tasklet("set", {}, {"o"}, "o = 3.0"), "o", body.add_write("w"), None, dace.Memlet("w[0]"))
    return inner


# Reproducer: cloudsc_monolith kept one parallel region per prologue and epilogue statement around its block map:
# the whole body moved into the lanes on GPU only, and a small table map without the lane axis ahead of every block
# map left no lane axis to try
def test_the_whole_body_becomes_one_block_map():
    sdfg = level_sweep()
    sdfg.add_transient("w", [4], dace.float64)
    loop = sdfg.start_block
    table = sdfg.add_state_before(loop, "table", is_start_block=True)
    entry, exit_node = table.add_map("table", {"v": "0:4"})
    nest = table.add_nested_sdfg(weight_table_body(), set(), {"w"})
    table.add_nedge(entry, nest, dace.Memlet())
    table.add_memlet_path(nest, exit_node, table.add_write("w"), src_conn="w", memlet=dace.Memlet("w[v]"))
    final = sdfg.add_state_after(loop, "final")
    final.add_mapped_tasklet(
        "final",
        {"b": "0:NB"},
        {"x": dace.Memlet("s[b]"), "c": dace.Memlet("w[3]")},
        "y = c * x",
        {"y": dace.Memlet("s[b]")},
        external_edges=True,
    )
    convert_legacy_nested_sdfgs(sdfg)
    # The table first among the blocks, as cloudsc_monolith's species table is
    edges = list(sdfg.edges())
    for block in (table, loop, final):
        sdfg.remove_node(block)
    for block in (table, loop, final):
        sdfg.add_node(block, is_start_block=block is table)
    for edge in edges:
        sdfg.add_edge(edge.src, edge.dst, edge.data)
    sdfg.validate()
    assert InterchangeLoopsIntoLaneMaps().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    (state,) = sdfg.nodes()
    (lanes,) = [n for n in state.nodes() if isinstance(n, nodes.MapEntry) and state.entry_node(n) is None]
    assert str(lanes.map.range) == "0:NB"
    rng = np.random.default_rng(1)
    q, s = rng.random((8, 6, 5)), rng.random(8)
    ref_q, ref_s = q.copy(), s.copy()
    for k in range(1, 6):
        ref_q[:, k, :] += 2 * ref_q[:, k - 1, :]
        ref_s += ref_q[:, k, 0]
    sdfg(q=q, s=s, NB=8, NK=6, NL=5)
    assert np.allclose(q, ref_q) and np.allclose(s, 3.0 * ref_s)


# Reproducer: max_pooling_3d ran its whole body on the batch axis alone, its channel and volume axes in order
def test_the_body_stays_parallel_over_axes_the_lanes_would_serialize():
    sdfg = dace.SDFG("volume_sweep")
    sdfg.add_array("a", [NB, NK, NL], dace.float64)
    sdfg.add_array("out", [NB, NK, NL], dace.float64)
    sdfg.add_transient("t", [NB, NK, NL], dace.float64)
    region = ControlFlowRegion("body")
    sdfg.add_node(region, is_start_block=True)
    whole = {"b": "0:NB", "k": "0:NK", "l": "0:NL"}
    first = region.add_state("scale", is_start_block=True)
    first.add_mapped_tasklet(
        "scale",
        whole,
        {"x": dace.Memlet("a[b, k, l]")},
        "y = 2 * x",
        {"y": dace.Memlet("t[b, k, l]")},
        external_edges=True,
    )
    second = region.add_state_after(first, "shift")
    second.add_mapped_tasklet(
        "shift",
        whole,
        {"x": dace.Memlet("t[b, k, l]")},
        "y = x + 1",
        {"y": dace.Memlet("out[b, k, l]")},
        external_edges=True,
    )
    assert InterchangeLoopsIntoLaneMaps().apply_pass(sdfg, {}) is None
    tops = [n for state in sdfg.states() for n in state.nodes() if isinstance(n, nodes.MapEntry)]
    assert [len(entry.map.params) for entry in tops] == [3, 3]


def test_a_thread_team_is_no_small_map_to_unfold():
    """qe_cegterg: one small map of the loop is unfolded, the team of a scatter beside it keeps its threads."""
    sdfg = dace.SDFG("team_beside_a_small_map")
    sdfg.add_array("a", [2, NL], dace.float64)
    sdfg.add_array("b", [NL], dace.float64)
    loop = LoopRegion("steps", "k < 3", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    small = loop.add_state("small", is_start_block=True)
    outer, outer_exit = small.add_map("pair", {"p": "0:2"}, schedule=dace.ScheduleType.Sequential)
    inner, inner_exit = small.add_map("row", {"l": "0:NL"}, schedule=dace.ScheduleType.CPU_Multicore)
    one = small.add_tasklet("one", {}, {"o"}, "o = 1")
    small.add_nedge(outer, inner, dace.Memlet())
    small.add_nedge(inner, one, dace.Memlet())
    small.add_memlet_path(
        one, inner_exit, outer_exit, small.add_write("a"), src_conn="o", memlet=dace.Memlet("a[p, l]")
    )
    shared = dace.SDFG("shared")
    shared.add_array("b", [NL], dace.float64)
    state = shared.add_state()
    state.add_mapped_tasklet(
        "fill",
        {"l": "0:NL"},
        {},
        "o = 2",
        {"o": dace.Memlet("b[l]")},
        schedule=dace.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    teamed = loop.add_state_after(small, "teamed")
    team, team_exit = teamed.add_map("team", {"t": "0:1"}, schedule=dace.ScheduleType.CPU_Persistent)
    nest = teamed.add_nested_sdfg(shared, {}, {"b"}, symbol_mapping={"NL": NL})
    teamed.add_nedge(team, nest, dace.Memlet())
    teamed.add_memlet_path(nest, team_exit, teamed.add_write("b"), src_conn="b", memlet=dace.Memlet("b[0:NL]"))
    sdfg.validate()

    assert unfold_small_maps(loop, None, sdfg.facts()) == 1

    schedules = [n.map.schedule for n, state in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert schedules.count(dace.ScheduleType.CPU_Persistent) == 1, schedules


def total_of_all_blocks(through_view: bool) -> dace.SDFG:
    """``for k: t[b] = q[b, k]; s = sum(t); acc[b] += s * q[b, k]``: the sum reads every block of ``t``, with
    ``through_view`` by a view of it."""
    sdfg = dace.SDFG(f"total_of_all_blocks_{through_view}")
    sdfg.add_array("q", [NB, NK], dace.float64)
    sdfg.add_array("acc", [NB], dace.float64)
    sdfg.add_transient("t", [NB], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    loop = LoopRegion("levels", "k < NK", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    first = loop.add_state("load", is_start_block=True)
    first.add_mapped_tasklet(
        "load",
        {"b": "0:NB"},
        {"x": dace.Memlet("q[b, k]")},
        "y = x",
        {"y": dace.Memlet("t[b]")},
        external_edges=True,
    )
    second = loop.add_state_after(first, "total")
    total = Reduce("total", "lambda x, y: x + y", None, identity=0)
    second.add_node(total)
    read = second.add_read("t")
    if through_view:
        sdfg.add_view("v", [NB, 1], dace.float64)
        view = second.add_access("v")
        second.add_edge(read, None, view, "views", dace.Memlet("t[0:NB]"))
        second.add_edge(view, None, total, "_in", dace.Memlet("v[0:NB, 0]"))
    else:
        second.add_edge(read, None, total, "_in", dace.Memlet("t[0:NB]"))
    second.add_edge(total, "_out", second.add_write("s"), None, dace.Memlet("s[0]"))
    third = loop.add_state_after(second, "accumulate")
    third.add_mapped_tasklet(
        "accumulate",
        {"b": "0:NB"},
        {"x": dace.Memlet("q[b, k]"), "f": dace.Memlet("s[0]"), "a": dace.Memlet("acc[b]")},
        "o = a + f * x",
        {"o": dace.Memlet("acc[b]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


# Reproducer: conv2d_relu_hswish, its product over the whole batch, read through a view, ran once per batch entry on
# data the other entries were still writing
@pytest.mark.parametrize("through_view", [False, True])
def test_a_library_node_over_all_lanes_keeps_the_loop_outside(through_view: bool):
    sdfg = total_of_all_blocks(through_view)

    assert InterchangeLoopsIntoLaneMaps().apply_pass(sdfg, {}) is None

    q, acc = np.random.default_rng(6).random((500, 7)), np.zeros(500)
    sdfg(q=q, acc=acc, NB=500, NK=7)
    np.testing.assert_allclose(acc, q @ q.sum(axis=0), rtol=1e-12)


# Reproducer: cloudsc assembled its solver matrix on one thread. Its 5x5 map over column maps, unfolded, kept the
# second axis as a map inside the loop's nest, which then ran the column maps it holds in order.
def test_the_columns_under_an_unfolded_small_nest_run_on_threads():
    sdfg = dace.SDFG("small_square_over_columns")
    sdfg.add_symbol("NL", dace.int64)
    sdfg.add_array("a", [2, 2, NL], dace.float64)
    sdfg.add_array("b", [NL], dace.float64)
    loop = LoopRegion("steps", "k < 3", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("assemble", is_start_block=True)
    square, square_exit = state.add_map("square", {"m": "0:2", "n": "0:2"})
    # A branch between the axes and the columns: a nest of several states, which only an empty state takes inline
    body = dace.SDFG("columns")
    body.add_symbol("NL", dace.int64)
    body.add_array("a", [2, 2, NL], dace.float64)
    branch = ConditionalBlock("diagonal")
    body.add_node(branch, is_start_block=True)
    for condition, value in (("m == n", 1), (None, 2)):
        region = ControlFlowRegion(f"set_{value}", sdfg=body)
        branch.add_branch(None if condition is None else CodeBlock(condition), region)
        region.add_state(f"columns_{value}", is_start_block=True).add_mapped_tasklet(
            f"column_{value}", {"l": "0:NL"}, {}, f"o = {value}", {"o": dace.Memlet("a[m, n, l]")}, external_edges=True
        )
    nest = state.add_nested_sdfg(body, {}, {"a"}, symbol_mapping={"m": "m", "n": "n", "NL": NL})
    state.add_nedge(square, nest, dace.Memlet())
    state.add_memlet_path(nest, square_exit, state.add_write("a"), src_conn="a", memlet=dace.Memlet("a[m, n, 0:NL]"))
    # A second statement in the state keeps the loop's nest from being inlined into it
    state.add_mapped_tasklet("two", {"j": "0:NL"}, {}, "o = 2", {"o": dace.Memlet("b[j]")}, external_edges=True)
    # ...ordered after the nest, so the nest cannot be isolated in a state of its own either
    second = next(n for n in state.data_nodes() if n.data == "b")
    state.add_nedge(square_exit, second, dace.Memlet())
    sdfg.validate()

    assert unfold_small_maps(loop, None, sdfg.facts()) == 1
    sdfg.validate()

    code = sdfg.generate_code()[0].clean_code
    assert re.search(r"#pragma omp parallel for[^\n]*\n\s*for \(int64_t l = 0", code), code
    a, b = np.zeros((2, 2, 5)), np.zeros(5)
    sdfg(a=a, b=b, NL=5)
    assert np.all(a == np.where(np.eye(2, dtype=bool), 1, 2)[..., None]) and np.all(b == 2)


if __name__ == "__main__":
    test_level_loop_moves_into_one_block_map()
    test_a_lane_parameter_named_apart_does_not_refuse_the_loop()
    test_a_time_step_loop_stays_outside()
    test_a_loop_whose_iterator_bounds_an_inner_loop_indexes_its_cells()
    test_stencil_time_steps_stay_outside_the_lanes()
    test_the_whole_body_becomes_one_block_map()
    test_a_thread_team_is_no_small_map_to_unfold()
    test_a_library_node_over_all_lanes_keeps_the_loop_outside(False)
    test_a_library_node_over_all_lanes_keeps_the_loop_outside(True)
    test_the_columns_under_an_unfolded_small_nest_run_on_threads()
