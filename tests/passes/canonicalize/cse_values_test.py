# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit test for :class:`EliminateCommonSubexpressions` (values): two scalars computed alike from one unwritten input are one."""

import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.interstate import LoopToMap
from dace.transformation.passes.canonicalize.common_subexpressions import EliminateCommonSubexpressions

N = dace.symbol("N")


def test_duplicate_invariant_scalars_merge() -> None:
    """Two transient scalars computed alike from one unwritten input are one; their readers read the first."""
    sdfg = dace.SDFG("duplicate_scalars")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_scalar("k", dace.float64)
    state = sdfg.add_state()
    b = state.add_write("b")
    for name, rng in (("s0", "0:M"), ("s1", "M:N")):
        sdfg.add_scalar(name, dace.float64, transient=True)
        negate = state.add_tasklet(f"neg_{name}", {"inp"}, {"out"}, "out = -inp")
        state.add_edge(state.add_read("k"), None, negate, "inp", dace.Memlet("k[0]"))
        value = state.add_access(name)
        state.add_edge(negate, "out", value, None, dace.Memlet(f"{name}[0]"))
        state.add_mapped_tasklet(
            f"scale_{name}",
            {"i": rng},
            {"x": dace.Memlet("a[i]"), "s": dace.Memlet(f"{name}[0]")},
            "y = s * x",
            {"y": dace.Memlet("b[i]")},
            input_nodes={name: value},
            output_nodes={"b": b},
            external_edges=True,
        )
    assert EliminateCommonSubexpressions(reads=False).apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert "s1" not in sdfg.arrays
    assert sum(isinstance(n, nodes.Tasklet) and n.label.startswith("neg_") for n in state.nodes()) == 1
    a = np.random.default_rng(2).random(9)
    b_out = np.zeros(9)
    sdfg(a=a, b=b_out, k=np.float64(1.5), N=9, M=4)
    np.testing.assert_allclose(b_out, -1.5 * a)


def test_guards_computed_twice_keep_a_block_scratch_private() -> None:
    """A block scratch written under one guard and read under its twin, computed alike, is private to the block."""
    sdfg = dace.SDFG("twin_guards")
    sdfg.add_array("fall", [1], dace.float64)
    sdfg.add_array("a", [N, N], dace.float64)
    sdfg.add_array("b", [N, N], dace.float64)
    sdfg.add_array("work", [N], dace.float64, transient=True)
    sdfg.add_scalar("flag", dace.float64, transient=True)
    loop = LoopRegion("blocks", "ibl < N", "ibl", "ibl = 0", "ibl = ibl + 1")
    sdfg.add_node(loop, is_start_block=True)
    guards = loop.add_state("guards", is_start_block=True)
    flag = guards.add_access("flag")
    load = guards.add_tasklet("load", {"inp"}, {"out"}, "out = inp")
    guards.add_edge(guards.add_read("fall"), None, load, "inp", dace.Memlet("fall[0]"))
    guards.add_edge(load, "out", flag, None, dace.Memlet("flag[0]"))
    for name in ("write_guard", "read_guard"):
        sdfg.add_scalar(name, dace.bool_, transient=True)
        test = guards.add_tasklet(f"test_{name}", {"inp"}, {"out"}, "out = inp > 0")
        guards.add_edge(flag, None, test, "inp", dace.Memlet("flag[0]"))
        guards.add_edge(test, "out", guards.add_write(name), None, dace.Memlet(f"{name}[0]"))
    previous = guards
    for guard, source, target in (
        ("write_guard", "a[j, ibl]", "work[j]"),
        ("read_guard", "work[j]", "b[j, ibl]"),
    ):
        block = ConditionalBlock(f"if_{guard}")
        loop.add_node(block)
        body = ControlFlowRegion(f"body_{guard}", sdfg=sdfg)
        block.add_branch(CodeBlock(guard), body)
        body.add_state(f"copy_{guard}", is_start_block=True).add_mapped_tasklet(
            f"copy_{guard}",
            {"j": "0:N"},
            {"x": dace.Memlet(source)},
            "y = x",
            {"y": dace.Memlet(target)},
            external_edges=True,
        )
        loop.add_edge(previous, block, dace.InterstateEdge())
        previous = block

    assert EliminateCommonSubexpressions(reads=False).apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert sdfg.apply_transformations_repeated(LoopToMap) == 1
    sdfg.validate()
    assert not any(isinstance(region, LoopRegion) for region in sdfg.all_control_flow_regions(recursive=True))
    a = np.random.default_rng(3).random((5, 5))
    b = np.zeros((5, 5))
    sdfg(fall=np.ones(1), a=a, b=b, N=5)
    np.testing.assert_array_equal(b, a)


@pytest.mark.parametrize("rewritten", ["scalar", "input"])
def test_scalars_of_two_values_stay_apart(rewritten: str) -> None:
    """One code over one name gives two values once a scalar or the input is written again, so neither is renamed."""
    sdfg = dace.SDFG(f"rewritten_{rewritten}")
    sdfg.add_array("fall", [1], dace.float64)
    sdfg.add_array("hits", [2], dace.float64)
    sdfg.add_scalar("flag", dace.float64, transient=True)
    state = sdfg.add_state()

    def assign(source: dace.sdfg.nodes.AccessNode, target: str, code: str) -> dace.sdfg.nodes.AccessNode:
        tasklet = state.add_tasklet(f"set_{target}", {"inp"}, {"out"}, code)
        state.add_edge(source, None, tasklet, "inp", dace.Memlet(f"{source.data}[0]"))
        node = state.add_access(target)
        state.add_edge(tasklet, "out", node, None, dace.Memlet(f"{target}[0]"))
        return node

    for name in ("first", "second"):
        sdfg.add_scalar(name, dace.bool_, transient=True)
    flag = assign(state.add_read("fall"), "flag", "out = inp")
    first = assign(flag, "first", "out = inp > 0")
    if rewritten == "input":
        flag = assign(first, "flag", "out = 0")
    second = assign(flag, "second", "out = inp > 0")
    last = sdfg.add_state_after(state)
    if rewritten == "scalar":
        zero = last.add_tasklet("clear", {}, {"out"}, "out = False")
        last.add_edge(zero, "out", last.add_write("second"), None, dace.Memlet("second[0]"))
    for position, name in enumerate((first.data, second.data)):
        block = ConditionalBlock(f"if_{name}")
        sdfg.add_node(block)
        body = ControlFlowRegion(f"body_{name}", sdfg=sdfg)
        block.add_branch(CodeBlock(name), body)
        store = body.add_state(f"store_{name}", is_start_block=True)
        one = store.add_tasklet("one", {}, {"out"}, "out = 1")
        store.add_edge(one, "out", store.add_write("hits"), None, dace.Memlet(f"hits[{position}]"))
        sdfg.add_edge(last, block, dace.InterstateEdge())
        last = block

    assert EliminateCommonSubexpressions(reads=False).apply_pass(sdfg, {}) is None
    sdfg.validate()
    hits = np.zeros(2)
    sdfg(fall=np.ones(1), hits=hits)
    np.testing.assert_array_equal(hits, [1.0, 0.0])


if __name__ == "__main__":
    test_duplicate_invariant_scalars_merge()
    test_guards_computed_twice_keep_a_block_scratch_private()
    test_scalars_of_two_values_stay_apart("scalar")
    test_scalars_of_two_values_stay_apart("input")
