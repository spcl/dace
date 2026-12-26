# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``guard_source`` names the value a guard scalar holds at the guard, and refuses a scalar it cannot name."""

import pytest

import dace
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize.guard_values import guard_source

N = dace.symbol("N")


def guarded_loop(dtype: dace.typeclass = dace.float64) -> tuple[dace.SDFG, LoopRegion, dace.SDFGState, dace.SDFGState]:
    """``for i: <load>; <gap>; if t > 0: b[i] = 1`` with an empty ``load`` and ``gap``."""
    sdfg = dace.SDFG("guarded_loop")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_array("c", [N], dace.float64)
    sdfg.add_scalar("t", dtype, transient=True)
    sdfg.add_symbol("k", dace.int64)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    load = loop.add_state("load", is_start_block=True)
    gap = loop.add_state_after(load, "gap")
    guard = ConditionalBlock("guard")
    loop.add_node(guard)
    loop.add_edge(gap, guard, dace.InterstateEdge())
    then = ControlFlowRegion("then")
    guard.add_branch(dace.properties.CodeBlock("t > 0"), then)
    body = then.add_state("body", is_start_block=True)
    one = body.add_tasklet("one", {}, {"o"}, "o = 1.0")
    body.add_edge(one, "o", body.add_write("b"), None, dace.Memlet("b[i]"))
    return sdfg, loop, load, gap


def copy_element(state: dace.SDFGState, element: str, target: str) -> None:
    state.add_nedge(state.add_read(element.split("[")[0]), state.add_write(target), dace.Memlet(element))


def source_at_guard(sdfg: dace.SDFG) -> str | None:
    sdfg.validate()
    guard = next(b for b in sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock))
    return guard_source(sdfg, "t", guard)


def test_a_copied_element_is_the_guard_value():
    sdfg, loop, load, gap = guarded_loop()
    copy_element(load, "a[i]", "t")
    assert source_at_guard(sdfg) == "a[i]"


def test_a_pure_tasklet_over_elements_is_the_guard_value():
    sdfg, loop, load, gap = guarded_loop()
    tasklet = load.add_tasklet("sum", {"x", "y"}, {"o"}, "o = x + y")
    load.add_edge(load.add_read("a"), None, tasklet, "x", dace.Memlet("a[i]"))
    load.add_edge(load.add_read("c"), None, tasklet, "y", dace.Memlet("c[i]"))
    load.add_edge(tasklet, "o", load.add_write("t"), None, dace.Memlet("t[0]"))
    assert source_at_guard(sdfg) == "a[i] + c[i]"


def test_a_second_write_is_refused():
    sdfg, loop, load, gap = guarded_loop()
    copy_element(load, "a[i]", "t")
    copy_element(gap, "c[i]", "t")
    assert source_at_guard(sdfg) is None


def test_a_reducing_write_is_refused():
    sdfg, loop, load, gap = guarded_loop()
    tasklet = load.add_tasklet("fold", {"x"}, {"o"}, "o = x")
    load.add_edge(load.add_read("a"), None, tasklet, "x", dace.Memlet("a[i]"))
    load.add_edge(tasklet, "o", load.add_write("t"), None, dace.Memlet("t[0]", wcr="lambda x, y: x + y"))
    assert source_at_guard(sdfg) is None


def test_a_dynamic_write_is_refused():
    sdfg, loop, load, gap = guarded_loop()
    tasklet = load.add_tasklet("maybe", {"x"}, {"o"}, "o = x")
    load.add_edge(load.add_read("a"), None, tasklet, "x", dace.Memlet("a[i]"))
    load.add_edge(tasklet, "o", load.add_write("t"), None, dace.Memlet("t[0]", dynamic=True))
    assert source_at_guard(sdfg) is None


def test_an_update_of_itself_is_refused():
    sdfg, loop, load, gap = guarded_loop()
    tasklet = load.add_tasklet("bump", {"x"}, {"o"}, "o = x + 1.0")
    load.add_edge(load.add_read("t"), None, tasklet, "x", dace.Memlet("t[0]"))
    load.add_edge(tasklet, "o", load.add_write("t"), None, dace.Memlet("t[0]"))
    assert source_at_guard(sdfg) is None


def test_a_conditional_write_is_refused():
    sdfg, loop, load, gap = guarded_loop()
    maybe = loop.add_state_before(gap, "maybe")
    copy_element(maybe, "a[i]", "t")
    loop.edges_between(load, maybe)[0].data.condition = dace.properties.CodeBlock("c[i] > 0")
    loop.add_edge(load, gap, dace.InterstateEdge("not (c[i] > 0)"))
    assert source_at_guard(sdfg) is None


@pytest.mark.parametrize("where", ["load", "gap"])
def test_a_source_written_before_the_guard_is_refused(where):
    sdfg, loop, load, gap = guarded_loop()
    scalar = load.add_access("t")
    load.add_nedge(load.add_read("a"), scalar, dace.Memlet("a[i]"))
    state = load if where == "load" else gap
    zero = state.add_tasklet("zero", {}, {"o"}, "o = 0.0")
    state.add_edge(zero, "o", state.add_write("a"), None, dace.Memlet("a[i]"))
    if where == "load":
        state.add_nedge(scalar, zero, dace.Memlet())
    assert source_at_guard(sdfg) is None


def test_an_index_symbol_reassigned_before_the_guard_is_refused():
    sdfg, loop, load, gap = guarded_loop()
    copy_element(load, "a[k]", "t")
    loop.edges_between(load, gap)[0].data.assignments["k"] = "k + 1"
    assert source_at_guard(sdfg) is None


def test_a_store_that_narrows_the_value_is_refused():
    """``t = a[i]`` with an integer ``t`` drops the fraction: ``a[i] > 0`` differs from ``t > 0`` at 0.5."""
    sdfg, loop, load, gap = guarded_loop(dace.int64)
    copy_element(load, "a[i]", "t")
    assert source_at_guard(sdfg) is None


if __name__ == "__main__":
    test_a_copied_element_is_the_guard_value()
    test_a_pure_tasklet_over_elements_is_the_guard_value()
    test_a_second_write_is_refused()
    test_a_reducing_write_is_refused()
    test_a_dynamic_write_is_refused()
    test_an_update_of_itself_is_refused()
    test_a_conditional_write_is_refused()
    for place in ("load", "gap"):
        test_a_source_written_before_the_guard_is_refused(place)
    test_an_index_symbol_reassigned_before_the_guard_is_refused()
    test_a_store_that_narrows_the_value_is_refused()
