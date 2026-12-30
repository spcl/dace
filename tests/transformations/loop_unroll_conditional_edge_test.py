# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""LoopUnroll on loop bodies whose interstate edges or nested SDFGs use the loop variable."""

import numpy as np
import pytest

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate import LoopUnroll


def write_state(sdfg: dace.SDFG, loop: LoopRegion, label: str, value: float) -> dace.SDFGState:
    state = loop.add_state(label)
    tasklet = state.add_tasklet(label, {}, {"out"}, f"out = {value}")
    state.add_edge(tasklet, "out", state.add_write("A"), None, dace.Memlet("A[i]"))
    return state


def test_unroll_conditional_edge_on_loop_variable():
    sdfg = dace.SDFG("loop_unroll_conditional_edge")
    sdfg.add_array("A", [8], dace.float64)
    loop = LoopRegion("loop", "i < 8", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    head = loop.add_state("head", is_start_block=True)
    low = write_state(sdfg, loop, "low", 1.0)
    high = write_state(sdfg, loop, "high", 2.0)
    tail = loop.add_state("tail")
    loop.add_edge(head, low, dace.InterstateEdge("i < 3"))
    loop.add_edge(head, high, dace.InterstateEdge("i >= 3"))
    loop.add_edge(low, tail, dace.InterstateEdge())
    loop.add_edge(high, tail, dace.InterstateEdge())
    sdfg.validate()

    assert sdfg.apply_transformations(LoopUnroll) == 1
    assert not any(isinstance(n, LoopRegion) for n in sdfg.all_control_flow_regions())

    a = np.zeros(8)
    sdfg(A=a)
    assert np.array_equal(a, np.where(np.arange(8) < 3, 1.0, 2.0))


def test_unroll_nested_sdfg_mapping_loop_variable():
    inner = dace.SDFG("inner")
    inner.add_symbol("i", dace.int64)
    inner.add_array("B", [8], dace.float64)
    istate = inner.add_state()
    tasklet = istate.add_tasklet("w", {}, {"out"}, "out = i * 10")
    istate.add_edge(tasklet, "out", istate.add_write("B"), None, dace.Memlet("B[i]"))

    sdfg = dace.SDFG("loop_unroll_nested_mapping")
    sdfg.add_array("A", [8], dace.float64)
    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    nsdfg = state.add_nested_sdfg(inner, {}, {"B"}, symbol_mapping={"i": "i"})
    state.add_edge(nsdfg, "B", state.add_write("A"), None, dace.Memlet("A[0:8]"))
    sdfg.validate()

    assert sdfg.apply_transformations(LoopUnroll) == 1
    sdfg.validate()

    a = np.zeros(8)
    sdfg(A=a)
    ref = np.zeros(8)
    ref[:4] = np.arange(4) * 10
    assert np.array_equal(a, ref)


# Reproducer (never remove): LoopUnroll dropped the value a loop leaves in its variable, so the SDFG asked for it as an
# argument; a loop of no trip also moved the start block (dace-fortran, ICON solve_nh, dace-extended 1.2.1)
@pytest.mark.parametrize("condition, final", [("n < 1", 1), ("n < 8", 9)], ids=["no_trip", "trips"])
def test_the_loop_variable_keeps_its_value_after_the_loop(condition: str, final: int):
    sdfg = dace.SDFG(f"loop_unroll_final_value_{final}")
    sdfg.add_array("out", [2], dace.int32)
    for name in ("n", "total"):
        sdfg.add_symbol(name, dace.int32)
    loop = LoopRegion("loop", condition, "n", "n = 1", "n = n + 2")
    before = sdfg.add_state("before", is_start_block=True)
    sdfg.add_node(loop)
    sdfg.add_edge(before, loop, dace.InterstateEdge(assignments={"total": "5"}))
    body = loop.add_state("body", is_start_block=True)
    loop.add_state_after(body, "carry", assignments={"total": "total + n"})
    after = sdfg.add_state_after(loop, "after")
    write = after.add_access("out")
    for index, value in enumerate(("total", "n")):
        tasklet = after.add_tasklet(value, {}, {"o"}, f"o = {value}")
        after.add_edge(tasklet, "o", write, None, dace.Memlet(f"out[{index}]"))

    assert sdfg.apply_transformations(LoopUnroll) == 1
    sdfg.validate()

    out = np.zeros(2, dtype=np.int32)
    sdfg(out=out)
    assert out.tolist() == [5 + sum(range(1, final, 2)), final]


if __name__ == "__main__":
    test_the_loop_variable_keeps_its_value_after_the_loop("n < 1", 1)
    test_the_loop_variable_keeps_its_value_after_the_loop("n < 8", 9)
    test_unroll_conditional_edge_on_loop_variable()
    test_unroll_nested_sdfg_mapping_loop_variable()
