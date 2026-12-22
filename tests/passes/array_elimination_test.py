# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.

import pytest

import dace
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.array_elimination import ArrayElimination


def test_redundant_simple():

    @dace.program
    def tester(A: dace.float64[20], B: dace.float64[20]):
        e = dace.ndarray([20], dace.float64)
        f = dace.ndarray([20], dace.float64)
        g = dace.ndarray([20], dace.float64)
        h = dace.ndarray([20], dace.float64)
        c = A + 1
        d = A + 2
        e[:] = c
        f[:] = d
        g[:] = f
        h[:] = d
        B[:] = g + e

    sdfg = tester.to_sdfg(simplify=False)
    sdutil.inline_sdfgs(sdfg)
    sdutil.fuse_states(sdfg)
    sdutil.inline_sdfgs(sdfg)
    sdutil.fuse_states(sdfg)
    Pipeline([ArrayElimination()]).apply_pass(sdfg, {})
    assert len(sdfg.arrays) == 4


def test_merge_simple():
    sdfg = dace.SDFG("tester")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [20], dace.float64)

    state = sdfg.add_state()
    a1 = state.add_read("A")
    a2 = state.add_read("A")
    b1 = state.add_write("B")
    b2 = state.add_write("B")
    t1 = state.add_tasklet("doit1", {"a"}, {"b"}, "b = a")
    t2 = state.add_tasklet("doit2", {"a"}, {"b"}, "b = a")
    state.add_edge(a1, None, t1, "a", dace.Memlet("A[0]"))
    state.add_edge(a2, None, t2, "a", dace.Memlet("A[1]"))
    state.add_edge(t1, "b", b1, None, dace.Memlet("B[0]"))
    state.add_edge(t2, "b", b2, None, dace.Memlet("B[1]"))

    Pipeline([ArrayElimination()]).apply_pass(sdfg, {})
    assert len(state.data_nodes()) == 2


def test_remove_unused_scalars() -> None:
    sdfg = dace.SDFG("tester")
    sdfg.add_array("A", [10], dace.float32)
    sdfg.add_array("B", [10], dace.float32)
    sdfg.add_scalar("tmp", dace.int32, transient=True)

    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "copy",
        {"i": dace.subsets.Range.from_string("0:10")},
        code="a = b; t=1",
        inputs={"a": dace.Memlet("A[i]")},
        outputs={"b": dace.Memlet("B[i]"), "t": dace.Memlet("tmp[0]")},
        external_edges=True,
    )
    sdfg.simplify()
    assert "tmp" not in sdfg.arrays


def test_copy_with_references() -> None:
    """Both sides of a copy may change through references."""
    sdfg = dace.SDFG("tester")
    sdfg.add_array("A", [10], dace.float64)
    sdfg.add_transient("copied", [10], dace.float64)
    sdfg.add_reference("ref", [10], dace.float64)
    sdfg.add_array("result", [10], dace.float64)
    copy = sdfg.add_state()
    copy.add_nedge(copy.add_read("A"), copy.add_write("copied"), dace.Memlet("A[0:10]"))
    point = sdfg.add_state_after(copy)
    point.add_edge(point.add_read("copied"), None, point.add_write("ref"), "set", dace.Memlet("copied[0:10]"))
    write = sdfg.add_state_after(point)
    tasklet = write.add_tasklet("write", {}, {"out"}, "out = 5")
    write.add_edge(tasklet, "out", write.add_write("ref"), None, dace.Memlet("ref[0]"))
    read = sdfg.add_state_after(write)
    read.add_nedge(read.add_read("ref"), read.add_write("result"), dace.Memlet("ref[0:10]"))

    Pipeline([ArrayElimination()]).apply_pass(sdfg, {})
    assert "copied" in sdfg.arrays


@pytest.mark.parametrize("use_loop", (False, True))
def test_array_in_condition(use_loop):
    """A copy that only the condition of a branch or loop reads is not redundant."""
    sdfg = dace.SDFG("array_in_condition")
    sdfg.add_array("mask", [4, 5], dace.bool_)
    sdfg.add_array("result", [1], dace.float64)
    sdfg.add_transient("row", [5], dace.bool_)
    state = sdfg.add_state(is_start_block=True)
    state.add_nedge(state.add_read("mask"), state.add_write("row"), dace.Memlet("mask[1, 0:5] -> [0:5]"))
    if use_loop:
        body = region = LoopRegion("loop", "row[i]", "i", "i = 0", "i = i + 1")
    else:
        region = ConditionalBlock("branch")
        body = ControlFlowRegion("body", sdfg=sdfg)
        region.add_branch(dace.properties.CodeBlock("row[2]"), body)
    sdfg.add_node(region)
    sdfg.add_edge(state, region, dace.InterstateEdge())
    write = body.add_state(is_start_block=True)
    tasklet = write.add_tasklet("write", {}, {"out"}, "out = 1")
    write.add_edge(tasklet, "out", write.add_write("result"), None, dace.Memlet("result[0]"))

    Pipeline([ArrayElimination()]).apply_pass(sdfg, {})
    assert "row" in sdfg.arrays
    sdfg.validate()


if __name__ == "__main__":
    test_redundant_simple()
    test_merge_simple()
    test_remove_unused_scalars()
    test_copy_with_references()
    test_array_in_condition(False)
    test_array_in_condition(True)
