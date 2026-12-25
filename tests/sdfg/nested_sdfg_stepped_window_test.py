# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reads in interstate edges and conditions of a nested SDFG whose connector is every second element of an array."""

import numpy as np
import pytest

import dace
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg import dealias
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.helpers import unsqueeze_memlet, window_as_counted

#: Elements 0 to 5 of ``W[1:12:2]`` are 1, 3, 5, 100, 9, 11: element 3 is ``W[7]``, and ``W[4]`` is 4.
W = np.arange(13.0)
W[7] = 100


def reading_on_an_edge(element: str) -> dace.SDFG:
    """``out[0] = <element>``, read into a symbol between two states."""
    sdfg = dace.SDFG("on_an_edge")
    sdfg.add_symbol("x", dace.float64)
    first, second = sdfg.add_state("first", is_start_block=True), sdfg.add_state("second")
    sdfg.add_edge(first, second, dace.InterstateEdge(assignments={"x": element}))
    store(second, "x")
    return sdfg


def reading_in_a_branch(element: str) -> dace.SDFG:
    """``out[0] = 100`` if ``<element>`` is large, else 0."""
    sdfg = dace.SDFG("in_a_branch")
    block = ConditionalBlock("large")
    sdfg.add_node(block, is_start_block=True)
    for condition, value in ((CodeBlock(f"{element} > 50"), 100), (None, 0)):
        region = ControlFlowRegion(f"value_{value}", sdfg=sdfg)
        store(region.add_state("store", is_start_block=True), str(value))
        block.add_branch(condition, region)
    return sdfg


def reading_in_a_loop(element: str) -> dace.SDFG:
    """``out[0]`` is the last ``k`` of a loop that runs to ``<element>``."""
    sdfg = dace.SDFG("in_a_loop")
    loop = LoopRegion("count", f"k <= {element}", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    store(loop.add_state("store", is_start_block=True), "k")
    return sdfg


def store(state: dace.SDFGState, value: str) -> None:
    tasklet = state.add_tasklet("store", {}, {"o"}, f"o = {value}")
    state.add_edge(tasklet, "o", state.add_write("out"), None, Memlet("out[0]"))


def call(inner: dace.SDFG, shape: int, stride: int) -> float:
    """What ``inner`` stores when its ``w`` of ``shape`` elements, ``stride`` apart, is connected to ``W[1:12:2]``."""
    inner.add_array("w", [shape], dace.float64, strides=[stride])
    inner.add_array("out", [1], dace.float64)
    sdfg = dace.SDFG(f"stepped_window_{inner.name}_{stride}")
    sdfg.add_array("W", [13], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    state = sdfg.add_state()
    node = state.add_nested_sdfg(inner, {"w"}, {"out"})
    state.add_edge(state.add_read("W"), None, node, "w", Memlet("W[1:12:2]"))
    state.add_edge(node, "out", state.add_write("out"), None, Memlet("out[0]"))
    dealias.integrate_nested_sdfg(inner)
    sdfg.validate()
    out = np.zeros(1)
    sdfg(W=W, out=out)
    return out[0]


@pytest.mark.parametrize("build", [reading_on_an_edge, reading_in_a_branch, reading_in_a_loop])
def test_a_connector_that_counts_the_selected_elements(build):
    assert call(build("w[3]"), shape=6, stride=2) == 100


@pytest.mark.parametrize("build", [reading_on_an_edge, reading_in_a_branch, reading_in_a_loop])
def test_a_connector_that_keeps_the_stride_of_the_array(build):
    """Its index carries the step already, which must not come in a second time."""
    assert call(build("w[6]"), shape=11, stride=1) == 100


def test_a_window_with_an_index_and_a_step():
    """``x[k, 2:5]`` of the window ``A[4, 1:12:2, 3:20:3]``."""
    outer = Memlet("A[4, 1:12:2, 3:20:3]")
    assert unsqueeze_memlet(Memlet("x[k, 2:5]"), outer).subset == dace.subsets.Range.from_string("4, 2*k + 1, 9:16:3")
    compact = dace.data.Array(dace.float64, [6, 6], strides=[60, 3])
    array = dace.data.Array(dace.float64, [8, 13, 30])
    assert window_as_counted(outer, compact, array).subset == outer.subset
    kept = dace.data.Array(dace.float64, [6, 17], strides=[60, 1])
    assert window_as_counted(outer, kept, array).subset == dace.subsets.Range.from_string("4, 1:12:2, 3:20")


if __name__ == "__main__":
    for reading in (reading_on_an_edge, reading_in_a_branch, reading_in_a_loop):
        test_a_connector_that_counts_the_selected_elements(reading)
        test_a_connector_that_keeps_the_stride_of_the_array(reading)
    test_a_window_with_an_index_and_a_step()
