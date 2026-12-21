# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The lane-varying guard gate counts a value the map body computed ahead of the call as per lane, so a guard fed it by a
connector leaves its map scalar instead of failing after the tile passes ran (CloudSC's evaporation guard
``zdqs > 0``, computed in the map body and read by the inner SDFG that holds the ``if``)."""

import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.passes.vectorization.utils.map_predicates import NO_VECTORIZE_MARKER
from dace.transformation.passes.vectorization.vectorize_multi_dim import AssertNoUnsplattableAccesses

N = dace.symbol("N")
M = dace.symbol("M")


def guard_inner_sdfg() -> dace.SDFG:
    """``if t > 1: b[i] += t`` over the scalar ``t`` and the array ``b[M]``, its index ``i`` mapped from outside."""
    inner = dace.SDFG("guarded_update")
    inner.add_symbol("i", dace.int32)
    inner.add_scalar("t", dace.float64)
    inner.add_array("b", [M], dace.float64)
    block = ConditionalBlock("guard")
    inner.add_node(block, is_start_block=True)
    arm = ControlFlowRegion("arm", sdfg=inner)
    block.add_branch(CodeBlock("t > 1.0"), arm)
    state = arm.add_state("update", is_start_block=True)
    tasklet = state.add_tasklet("add", {"x", "u"}, {"o"}, "o = x + u")
    state.add_edge(state.add_read("b"), None, tasklet, "x", dace.Memlet("b[i]"))
    state.add_edge(state.add_read("t"), None, tasklet, "u", dace.Memlet("t[0]"))
    state.add_edge(tasklet, "o", state.add_write("b"), None, dace.Memlet("b[i]"))
    return inner


def staged_guard(index: str = "i") -> dace.SDFG:
    """``for i in map(0:N): t = 2 * a[index]; if t > 1: b[i] += t``, the ``if`` in a body called with ``t``, ``b[M]`` too
    short to prove the arm in range without its guard."""
    sdfg = dace.SDFG("staged_guard")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [M], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:N"})
    double = state.add_tasklet("double", {"x"}, {"o"}, "o = 2.0 * x")
    state.add_memlet_path(state.add_read("a"), entry, double, dst_conn="x", memlet=dace.Memlet(f"a[{index}]"))
    staged = state.add_access("t")
    state.add_edge(double, "o", staged, None, dace.Memlet("t[0]"))
    call = state.add_nested_sdfg(guard_inner_sdfg(), {"t", "b"}, {"b"}, symbol_mapping={"i": "i"})
    state.add_edge(staged, None, call, "t", dace.Memlet("t[0]"))
    state.add_memlet_path(state.add_read("b"), entry, call, dst_conn="b", memlet=dace.Memlet("b[0:M]"))
    state.add_memlet_path(call, exit_, state.add_write("b"), src_conn="b", memlet=dace.Memlet("b[0:M]"))
    return sdfg


def map_labels(sdfg: dace.SDFG) -> set[str]:
    return {n.map.label for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)}


def test_a_guard_fed_a_staged_per_lane_value_marks_the_map_scalar():
    sdfg = staged_guard()
    sdfg.validate()
    with pytest.warns(UserWarning, match=r"lane-varying guard"):
        assert AssertNoUnsplattableAccesses(widths=(4,)).apply_pass(sdfg, {}) is None
    assert map_labels(sdfg) == {"m" + NO_VECTORIZE_MARKER}


def test_a_guard_fed_a_staged_value_equal_on_every_lane_keeps_the_map_tiled():
    sdfg = staged_guard(index="0")
    AssertNoUnsplattableAccesses(widths=(4,)).apply_pass(sdfg, {})
    assert map_labels(sdfg) == {"m"}


if __name__ == "__main__":
    test_a_guard_fed_a_staged_per_lane_value_marks_the_map_scalar()
    test_a_guard_fed_a_staged_value_equal_on_every_lane_keeps_the_map_tiled()
