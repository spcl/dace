# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit test for :class:`EliminateCommonSubexpressions` (values): two scalars computed alike from the same values are one."""

import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.interstate import LoopToMap
from dace.transformation.passes.canonicalize.common_subexpressions import EliminateCommonSubexpressions
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")


@pytest.mark.parametrize("connectors", [("out", "out"), ("out_s0", "out_s1")])
def test_duplicate_invariant_scalars_merge(connectors) -> None:
    """Two transient scalars computed alike from one unwritten input are one; their readers read the first. The name of
    the connector a value leaves through does not count (CloudSC's ``_out_if_cond_349`` and ``_out_if_cond_357``)."""
    sdfg = dace.SDFG("duplicate_scalars")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_scalar("k", dace.float64)
    state = sdfg.add_state()
    b = state.add_write("b")
    for name, rng, out in zip(("s0", "s1"), ("0:M", "M:N"), connectors):
        sdfg.add_scalar(name, dace.float64, transient=True)
        negate = state.add_tasklet(f"neg_{name}", {"inp"}, {out}, f"{out} = -inp")
        state.add_edge(state.add_read("k"), None, negate, "inp", dace.Memlet("k[0]"))
        value = state.add_access(name)
        state.add_edge(negate, out, value, None, dace.Memlet(f"{name}[0]"))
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


def twin_guards(name: str) -> dace.SDFG:
    """``for ibl: if write_guard: work[:] = a[:, ibl]; if read_guard: b[:, ibl] = work[:]``, both guards computed alike."""
    sdfg = dace.SDFG(name)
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
            {"x": dace.Memlet(source), "g": dace.Memlet(f"{guard}[0]")},
            "y = x if g else 0",
            {"y": dace.Memlet(target)},
            external_edges=True,
        )
        loop.add_edge(previous, block, dace.InterstateEdge())
        previous = block
    return sdfg


@pytest.mark.parametrize("canonical", [False, True])
def test_guards_computed_twice_keep_a_block_scratch_private(canonical: bool) -> None:
    """A block scratch written under one guard and read under its twin, computed alike, is private to the block. The
    canonical form merges the twins before it lifts the last loops."""
    sdfg = twin_guards(f"twin_guards_{canonical}")
    if canonical:
        canonicalize(sdfg)
    else:
        assert EliminateCommonSubexpressions(reads=False).apply_pass(sdfg, {}) == 1
        sdfg.validate()
        assert sdfg.apply_transformations_repeated(LoopToMap) == 1
    sdfg.validate()
    assert not any(isinstance(region, LoopRegion) for region in sdfg.all_control_flow_regions(recursive=True))
    a = np.random.default_rng(3).random((5, 5))
    b = np.zeros((5, 5))
    sdfg(fall=np.ones(1), a=a, b=b, N=5)
    np.testing.assert_array_equal(b, a)


def test_twins_merge_across_an_ordered_read_a_cleared_value_and_a_read_only_node() -> None:
    """``f = a > 0; b = f; f = False; g = a > 0; c = g``, where the second read of ``a`` waits for ``b``: an ordering edge
    into a read node is no write of ``a``. ``g`` is read again in a second state (CloudSC's guards of column 3)."""
    sdfg = dace.SDFG("ordered_twins")
    sdfg.add_array("a", [1], dace.float64)
    for name in ("b", "c", "d"):
        sdfg.add_array(name, [1], dace.bool_)
    for name in ("f", "g"):
        sdfg.add_scalar(name, dace.bool_, transient=True)
    state = sdfg.add_state(is_start_block=True)
    last = None
    for name, target in (("f", "b"), ("g", "c")):
        source, value, result = state.add_access("a"), state.add_access(name), state.add_access(target)
        if last is not None:
            state.add_nedge(last, source, dace.Memlet())
        test = state.add_tasklet(f"test_{name}", {"inp"}, {"out"}, "out = inp > 0")
        state.add_edge(source, None, test, "inp", dace.Memlet("a[0]"))
        state.add_edge(test, "out", value, None, dace.Memlet(f"{name}[0]"))
        use = state.add_tasklet(f"use_{name}", {"inp"}, {"out"}, "out = inp")
        state.add_edge(value, None, use, "inp", dace.Memlet(f"{name}[0]"))
        state.add_edge(use, "out", result, None, dace.Memlet(f"{target}[0]"))
        last = result
        if name == "f":
            clear = state.add_tasklet("clear", set(), {"out"}, "out = False")
            state.add_nedge(result, clear, dace.Memlet())
            state.add_edge(clear, "out", state.add_access("f"), None, dace.Memlet("f[0]"))
    again = sdfg.add_state_after(state)
    use = again.add_tasklet("use_again", {"inp"}, {"out"}, "out = inp")
    again.add_edge(again.add_read("g"), None, use, "inp", dace.Memlet("g[0]"))
    again.add_edge(use, "out", again.add_write("d"), None, dace.Memlet("d[0]"))
    sdfg.validate()

    assert EliminateCommonSubexpressions(reads=False).apply_pass(sdfg, {})
    sdfg.validate()
    assert len({"f", "g"} & sdfg.arrays.keys()) == 1
    b, c, d = (np.zeros(1, bool) for unused in range(3))
    sdfg(a=np.ones(1), b=b, c=c, d=d)
    assert b[0] and c[0] and d[0]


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


def scalar_from(state: dace.SDFGState, source: nodes.AccessNode, code: str, target: nodes.AccessNode) -> None:
    """``target = code(source)`` in ``state``."""
    tasklet = state.add_tasklet(f"set_{target.data}", {"inp"}, {"out"}, code)
    state.add_edge(source, None, tasklet, "inp", dace.Memlet(f"{source.data}[0]"))
    state.add_edge(tasklet, "out", target, None, dace.Memlet(f"{target.data}[0]"))


def test_a_read_of_the_older_value_keeps_both_scalars() -> None:
    """A scalar read ahead of its write holds the last iteration's value, which its twin already replaced."""
    sdfg = dace.SDFG("older_value")
    sdfg.add_array("a", [3], dace.float64)
    sdfg.add_array("seen", [3], dace.bool_)
    for name in ("first", "second"):
        sdfg.add_scalar(name, dace.bool_, transient=True)
    loop = LoopRegion("steps", "k < 3", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("step", is_start_block=True)
    value = state.add_access("a")
    load = state.add_tasklet("first_of_k", {"inp"}, {"out"}, "out = inp > 0")
    first = state.add_access("first")
    state.add_edge(value, None, load, "inp", dace.Memlet("a[0]"))
    state.add_edge(load, "out", first, None, dace.Memlet("first[0]"))
    older = state.add_access("second")
    keep = state.add_tasklet("keep", {"inp"}, {"out"}, "out = inp")
    state.add_edge(older, None, keep, "inp", dace.Memlet("second[0]"))
    state.add_edge(keep, "out", state.add_write("seen"), None, dace.Memlet("seen[k]"))
    second = state.add_access("second")
    again = state.add_tasklet("second_of_k", {"inp"}, {"out"}, "out = inp > 0")
    state.add_edge(value, None, again, "inp", dace.Memlet("a[0]"))
    state.add_edge(again, "out", second, None, dace.Memlet("second[0]"))
    state.add_nedge(keep, second, dace.Memlet())

    assert EliminateCommonSubexpressions(reads=False).apply_pass(sdfg, {}) is None
    sdfg.validate()
    assert {"first", "second"} <= sdfg.arrays.keys()


def set_if_large(state: dace.SDFGState, source: nodes.AccessNode, target: nodes.AccessNode) -> nodes.NestedSDFG:
    """``if source > 2: target = True`` as a nested SDFG, which keeps ``target`` on the other path."""
    inner = dace.SDFG(f"set_{target.data}_if_large")
    inner.add_array("inp", [1], dace.float64)
    inner.add_scalar("out", dace.bool_)
    block = ConditionalBlock("large")
    inner.add_node(block, is_start_block=True)
    body = ControlFlowRegion("set", sdfg=inner)
    block.add_branch(CodeBlock("inp[0] > 2"), body)
    store = body.add_state("store", is_start_block=True)
    one = store.add_tasklet("one", {}, {"res"}, "res = True")
    store.add_edge(one, "res", store.add_write("out"), None, dace.Memlet("out[0]"))
    nested = state.add_nested_sdfg(inner, {"inp"}, {"out"})
    state.add_edge(source, None, nested, "inp", dace.Memlet(f"{source.data}[0]"))
    state.add_edge(nested, "out", target, None, dace.Memlet(f"{target.data}[0]"))
    return nested


@pytest.mark.parametrize("second_value", ["computed", "cleared_after_use", "read_between", "stored_on_one_path"])
def test_a_constant_nothing_reads_leaves_one_value(second_value: str) -> None:
    """A guard computed and also cleared holds one value for its readers, unless the cleared one can be seen."""
    sdfg = dace.SDFG("cleared_guard")
    sdfg.add_array("fall", [1], dace.float64)
    sdfg.add_array("hits", [3], dace.float64)
    state = sdfg.add_state()
    source = state.add_read("fall")
    for position, name in enumerate(("first", "second")):
        sdfg.add_scalar(name, dace.bool_, transient=True)
        clear = state.add_tasklet(f"clear_{name}", {}, {"out"}, "out = False")
        cleared = state.add_access(name)
        state.add_edge(clear, "out", cleared, None, dace.Memlet(f"{name}[0]"))
        computed = state.add_access(name)
        if second_value == "stored_on_one_path" and name == "second":
            compute = set_if_large(state, source, computed)
        else:
            scalar_from(state, source, "out = inp > 0", computed)
            compute = state.in_edges(computed)[0].src
        show = state.add_tasklet(f"show_{name}", {"inp"}, {"out"}, "out = inp")
        state.add_edge(computed, None, show, "inp", dace.Memlet(f"{name}[0]"))
        state.add_edge(show, "out", state.add_write("hits"), None, dace.Memlet(f"hits[{position}]"))
        if second_value == "cleared_after_use":
            state.add_nedge(show, clear, dace.Memlet())
        elif second_value == "read_between" and name == "second":
            early = state.add_tasklet("early", {"inp"}, {"out"}, "out = inp")
            state.add_edge(cleared, None, early, "inp", dace.Memlet(f"{name}[0]"))
            state.add_edge(early, "out", state.add_write("hits"), None, dace.Memlet("hits[2]"))
            state.add_nedge(early, compute, dace.Memlet())
        else:
            state.add_nedge(cleared, compute, dace.Memlet())

    EliminateCommonSubexpressions(reads=False).apply_pass(sdfg, {})
    sdfg.validate()
    assert ("second" in sdfg.arrays) == (second_value in ("read_between", "stored_on_one_path"))
    hits = np.full(3, -1.0)
    sdfg(fall=np.ones(1), hits=hits)
    second, early = {
        "computed": (1.0, -1.0),
        "cleared_after_use": (1.0, -1.0),
        "read_between": (1.0, 0.0),
        "stored_on_one_path": (0.0, -1.0),
    }[second_value]
    np.testing.assert_array_equal(hits, [1.0, second, early])


if __name__ == "__main__":
    test_duplicate_invariant_scalars_merge()
    test_guards_computed_twice_keep_a_block_scratch_private()
    test_scalars_of_two_values_stay_apart("scalar")
    test_scalars_of_two_values_stay_apart("input")
    test_a_read_of_the_older_value_keeps_both_scalars()
    test_a_constant_nothing_reads_leaves_one_value("computed")
    test_a_constant_nothing_reads_leaves_one_value("cleared_after_use")
    test_a_constant_nothing_reads_leaves_one_value("read_between")
    test_a_constant_nothing_reads_leaves_one_value("stored_on_one_path")
