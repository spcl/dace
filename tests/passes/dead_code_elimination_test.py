# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Various tests for dead code elimination passes."""

import typing

import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import BreakBlock, ConditionalBlock, ContinueBlock, ControlFlowRegion, LoopRegion, ReturnBlock
from dace.sdfg.validation import InvalidSDFGNodeError
from dace.transformation.pass_pipeline import FixedPointPipeline, Pipeline
from dace.transformation.passes.analysis import AccessSets
from dace.transformation.passes.dead_dataflow_elimination import DeadDataflowElimination
from dace.transformation.passes.dead_state_elimination import DeadStateElimination


def test_dse_simple():
    sdfg = dace.SDFG("dsetester")
    sdfg.add_array("a", [20], dace.float64)
    sdfg.add_symbol("s", dace.uint64)
    init = sdfg.add_state()
    s1 = sdfg.add_state()
    s2 = sdfg.add_state()
    s1.add_mapped_tasklet("doit", dict(i="0:20"), {}, "out = 1", dict(out=dace.Memlet("a[i]")), external_edges=True)
    s2.add_mapped_tasklet("doit", dict(i="0:20"), {}, "out = 2", dict(out=dace.Memlet("a[i]")), external_edges=True)

    sdfg.add_edge(init, s1, dace.InterstateEdge("s > s"))  # Always false
    sdfg.add_edge(init, s2, dace.InterstateEdge("s <= s"))

    DeadStateElimination().apply_pass(sdfg, {})
    assert set(sdfg.nodes()) == {init, s2}


def test_dse_unconditional():
    sdfg = dace.SDFG("dse_tester")
    sdfg.add_symbol("a", dace.int32)
    s = sdfg.add_state()
    s1 = sdfg.add_state()
    s2 = sdfg.add_state()
    s3 = sdfg.add_state()
    e = sdfg.add_state()
    sdfg.add_edge(s, s1, dace.InterstateEdge("a > 0"))
    sdfg.add_edge(s, s2, dace.InterstateEdge("a >= a"))  # Always True
    sdfg.add_edge(s, s3, dace.InterstateEdge("a < 0"))
    sdfg.add_edge(s1, e, dace.InterstateEdge())
    sdfg.add_edge(s2, e, dace.InterstateEdge())
    sdfg.add_edge(s3, e, dace.InterstateEdge())

    DeadStateElimination().apply_pass(sdfg, {})
    assert set(sdfg.states()) == {s, s2, e}


def test_dse_edge_condition_with_integer_as_boolean_regression():
    """
    This is a regression test for issue #1129, which describes dead state elimination incorrectly eliminating interstate
    edges when integers are used as boolean values in interstate edge conditions. Code taken from issue #1129.
    """
    sdfg = dace.SDFG("dse_edge_condition_with_integer_as_boolean_regression")
    sdfg.add_scalar("N", dtype=dace.int32, transient=True)
    sdfg.add_scalar("result", dtype=dace.int32)
    state_init = sdfg.add_state()
    state_middle = sdfg.add_state()
    state_end = sdfg.add_state()
    sdfg.add_edge(
        state_init, state_end, dace.InterstateEdge(condition="(not ((N > 20) != 0))", assignments={"result": "N"})
    )
    sdfg.add_edge(state_init, state_middle, dace.InterstateEdge(condition="((N > 20) != 0)"))
    sdfg.add_edge(state_middle, state_end, dace.InterstateEdge(assignments={"result": "20"}))

    res = DeadStateElimination().apply_pass(sdfg, {})
    assert res is None


def test_dse_inside_loop():
    sdfg = dace.SDFG("dse_inside_loop")
    sdfg.add_symbol("a", dace.int32)
    loop = LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1")
    start = sdfg.add_state(is_start_block=True)
    sdfg.add_node(loop)
    end = sdfg.add_state()
    sdfg.add_edge(start, loop, dace.InterstateEdge())
    sdfg.add_edge(loop, end, dace.InterstateEdge())
    s = loop.add_state(is_start_block=True)
    s1 = loop.add_state()
    s2 = loop.add_state()
    s3 = loop.add_state()
    e = loop.add_state()
    loop.add_edge(s, s1, dace.InterstateEdge("a > 0"))
    loop.add_edge(s, s2, dace.InterstateEdge("a >= a"))  # Always True
    loop.add_edge(s, s3, dace.InterstateEdge("a < 0"))
    loop.add_edge(s1, e, dace.InterstateEdge())
    loop.add_edge(s2, e, dace.InterstateEdge())
    loop.add_edge(s3, e, dace.InterstateEdge())

    DeadStateElimination().apply_pass(sdfg, {})
    assert set(sdfg.states()) == {start, s, s2, e, end}


def test_dse_inside_loop_conditional():
    sdfg = dace.SDFG("dse_inside_loop")
    sdfg.add_symbol("a", dace.int32)
    loop = LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1")
    start = sdfg.add_state(is_start_block=True)
    sdfg.add_node(loop)
    end = sdfg.add_state()
    sdfg.add_edge(start, loop, dace.InterstateEdge())
    sdfg.add_edge(loop, end, dace.InterstateEdge())
    s = loop.add_state(is_start_block=True)
    cond_block = ConditionalBlock("cond", sdfg, loop)
    loop.add_node(cond_block)
    b1 = ControlFlowRegion("b1", sdfg)
    s1 = b1.add_state()
    cond_block.add_branch(CodeBlock("a > 0"), b1)
    b2 = ControlFlowRegion("b2", sdfg)
    s2 = b2.add_state()
    cond_block.add_branch(CodeBlock("a >= a"), b2)
    b3 = ControlFlowRegion("b3", sdfg)
    b3.add_state()
    cond_block.add_branch(CodeBlock("a < 0"), b3)
    e = loop.add_state()
    loop.add_edge(s, cond_block, dace.InterstateEdge())
    loop.add_edge(cond_block, e, dace.InterstateEdge())

    DeadStateElimination().apply_pass(sdfg, {})
    # ``a > 0`` is tested before the always-true arm, so its branch still runs; only the arm after that one is dead.
    assert set(sdfg.states()) == {start, s, s1, s2, e, end}


def test_dse_dead_branches_match_declared_type():
    """``_find_dead_branches`` returns what its annotation promises: ``(Optional[CodeBlock], region)``.

    It used to append two-element *lists* while claiming ``List[Tuple[...]]``. Today's only consumers
    unpack and ``len()`` the result, so nothing broke -- but the annotation was a lie, and the guard of
    an ``else`` arm is ``None``, which the element type did not admit either.
    """
    sdfg = dace.SDFG("dse_dead_branch_types")
    sdfg.add_symbol("a", dace.int32)
    cond_block = ConditionalBlock("cond", sdfg)
    sdfg.add_node(cond_block, is_start_block=True)
    taken = ControlFlowRegion("taken", sdfg)
    taken.add_state()
    cond_block.add_branch(CodeBlock("a >= a"), taken)
    shadowed = ControlFlowRegion("shadowed", sdfg)
    shadowed.add_state()
    cond_block.add_branch(CodeBlock("a > 0"), shadowed)
    otherwise = ControlFlowRegion("otherwise", sdfg)
    otherwise.add_state()
    cond_block.add_branch(None, otherwise)

    dead = DeadStateElimination()._find_dead_branches(cond_block)

    # The first arm is always true, so both later arms -- including the guardless ``else`` -- are dead.
    assert [branch for _, branch in dead] == [shadowed, otherwise]
    for entry in dead:
        assert isinstance(entry, tuple), type(entry)
        cond, branch = entry
        assert cond is None or isinstance(cond, CodeBlock), type(cond)
        assert isinstance(branch, ControlFlowRegion), type(branch)


def test_dse_keeps_the_arm_before_an_always_true_one():
    """``if a > 0: first elif 1 == 1: second else: third`` keeps ``first``: an always-true arm kills only later arms."""
    sdfg = dace.SDFG("dse_keeps_earlier_arm")
    sdfg.add_symbol("a", dace.int32)
    cond_block = ConditionalBlock("cond", sdfg)
    sdfg.add_node(cond_block, is_start_block=True)
    arms = [ControlFlowRegion(label, sdfg) for label in ("first", "second", "third")]
    for arm, cond in zip(arms, (CodeBlock("a > 0"), CodeBlock("1 == 1"), None)):
        arm.add_state()
        cond_block.add_branch(cond, arm)

    DeadStateElimination().apply_pass(sdfg, {})

    assert [branch for _, branch in cond_block.branches] == arms[:2]


def test_dse_malformed_conditional_block():
    sdfg = dace.SDFG("dse_malformed_conditional_block")
    sdfg.add_symbol("a", dace.int32)
    condition = ConditionalBlock("cond", sdfg)
    sdfg.add_node(condition)

    branch_else = ControlFlowRegion("else", sdfg)
    branch_else.add_state()
    condition.add_branch(None, branch_else)

    branch_if = ControlFlowRegion("if", sdfg)
    branch_if.add_state()
    condition.add_branch(CodeBlock("a > 0"), branch_if)

    merge_state = sdfg.add_state("merge_state")
    sdfg.add_edge(condition, merge_state, dace.InterstateEdge())

    with pytest.raises(
        InvalidSDFGNodeError,
        match="Conditional block detected, where else branch is not the last branch.",
    ):
        DeadStateElimination().apply_pass(sdfg, {})


def test_dse_malformed_conditional_block_in_region_names_its_own_region():
    """The malformed-conditional error resolves its block id against the region the block lives in.

    ``block_id`` indexes the *parent region*. Passing only the SDFG made the error resolve the id
    against the SDFG's own block list, so a conditional at index 1 of a loop was reported as
    whichever top-level block happened to sit at index 1 -- here, an unrelated state.
    """
    sdfg = dace.SDFG("dse_malformed_conditional_in_loop")
    sdfg.add_symbol("a", dace.int32)
    entry = sdfg.add_state("entry", is_start_block=True)
    decoy = sdfg.add_state("decoy_block_at_index_one")
    loop = LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(entry, decoy, dace.InterstateEdge())
    sdfg.add_edge(decoy, loop, dace.InterstateEdge())

    loop.add_state("preamble", is_start_block=True)
    condition = ConditionalBlock("cond", sdfg, loop)
    loop.add_node(condition)
    loop.add_edge(loop.node(0), condition, dace.InterstateEdge())
    branch_else = ControlFlowRegion("else", sdfg)
    branch_else.add_state()
    condition.add_branch(None, branch_else)
    branch_if = ControlFlowRegion("if", sdfg)
    branch_if.add_state()
    condition.add_branch(CodeBlock("a > 0"), branch_if)
    # ``add_node`` does not register the region, so the cfg ids are stale until this runs.
    sdfg.reset_cfg_list()

    # The conditional is block 1 of the loop, and an unrelated state is block 1 of the SDFG.
    assert condition.block_id == 1
    assert sdfg.node(1) is decoy

    with pytest.raises(InvalidSDFGNodeError) as excinfo:
        DeadStateElimination().apply_pass(sdfg, {})

    err = excinfo.value
    assert err.sdfg is loop
    assert err.sdfg.node(err.state_id) is condition
    assert err.to_json()["cfg_id"] == loop.cfg_id
    # Formatting must not raise, and must not blame the unrelated top-level state.
    assert "decoy_block_at_index_one" not in str(err)


def test_dse_after_return():
    sdfg = dace.SDFG("dse_after_return")
    start = sdfg.add_state(is_start_block=True)
    ret = ReturnBlock("ret")
    sdfg.add_node(ret)
    unreachable = sdfg.add_state()
    sdfg.add_edge(start, ret, dace.InterstateEdge())
    sdfg.add_edge(ret, unreachable, dace.InterstateEdge())

    DeadStateElimination().apply_pass(sdfg, {})
    assert set(sdfg.nodes()) == {start, ret}


def test_dse_after_break():
    sdfg = dace.SDFG("dse_after_break")
    loop = LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1")
    start = sdfg.add_state(is_start_block=True)
    sdfg.add_node(loop)
    end = sdfg.add_state()
    sdfg.add_edge(start, loop, dace.InterstateEdge())
    sdfg.add_edge(loop, end, dace.InterstateEdge())
    body = loop.add_state(is_start_block=True)
    brk = BreakBlock("brk")
    loop.add_node(brk)
    unreachable = loop.add_state()
    loop.add_edge(body, brk, dace.InterstateEdge())
    loop.add_edge(brk, unreachable, dace.InterstateEdge())

    DeadStateElimination().apply_pass(sdfg, {})
    assert set(loop.nodes()) == {body, brk}
    assert set(sdfg.states()) == {start, body, end}


def test_dse_after_continue():
    sdfg = dace.SDFG("dse_after_continue")
    loop = LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1")
    start = sdfg.add_state(is_start_block=True)
    sdfg.add_node(loop)
    end = sdfg.add_state()
    sdfg.add_edge(start, loop, dace.InterstateEdge())
    sdfg.add_edge(loop, end, dace.InterstateEdge())
    body = loop.add_state(is_start_block=True)
    cont = ContinueBlock("cont")
    loop.add_node(cont)
    unreachable = loop.add_state()
    loop.add_edge(body, cont, dace.InterstateEdge())
    loop.add_edge(cont, unreachable, dace.InterstateEdge())

    DeadStateElimination().apply_pass(sdfg, {})
    assert set(loop.nodes()) == {body, cont}
    assert set(sdfg.states()) == {start, body, end}


def test_dse_reachable_around_return():
    sdfg = dace.SDFG("dse_reachable_around_return")
    sdfg.add_symbol("a", dace.int32)
    start = sdfg.add_state(is_start_block=True)
    ret = ReturnBlock("ret")
    sdfg.add_node(ret)
    after = sdfg.add_state()
    sdfg.add_edge(start, ret, dace.InterstateEdge("a > 0"))
    sdfg.add_edge(start, after, dace.InterstateEdge("a <= 0"))
    sdfg.add_edge(ret, after, dace.InterstateEdge())

    DeadStateElimination().apply_pass(sdfg, {})
    assert set(sdfg.nodes()) == {start, ret, after}


def test_dde_simple():

    @dace.program
    def dde_tester(a: dace.float64[20], b: dace.float64[20]):
        c = a + b
        b[:] = a

    sdfg = dde_tester.to_sdfg()
    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    sdfg.simplify()
    assert sdfg.number_of_nodes() == 1
    # Access node with c should not exist
    assert all(n.data != "c" for n in sdfg.node(0).data_nodes())


def test_dde_libnode():

    @dace.program
    def dde_tester(a: dace.float64[20], b: dace.float64[20]):
        c = a @ b
        b[:] = a

    sdfg = dde_tester.to_sdfg()
    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    sdfg.simplify()
    assert sdfg.number_of_nodes() == 1
    # Access node with c should not exist
    assert all(n.data != "c" for n in sdfg.node(0).data_nodes())


@pytest.mark.parametrize("second_tasklet", (False, True))
def test_dde_access_node_in_scope(second_tasklet):
    sdfg = dace.SDFG("dde_anis")
    sdfg.add_transient("a", [20], dace.float64)
    state = sdfg.add_state()

    # map->map->tasklet[,tasklet]->mapexit->(accessnode)->mapexit
    ome, omx = state.add_map("outer", dict(i="0:10"))
    ime, imx = state.add_map("inner", dict(j="0:2"))
    t = state.add_tasklet("doit", {}, {"out"}, "out = 1")
    w = state.add_write("a")
    state.add_memlet_path(ome, ime, t, memlet=dace.Memlet())
    state.add_memlet_path(t, imx, w, memlet=dace.Memlet("a[i*2+j]"), src_conn="out")
    state.add_nedge(w, omx, dace.Memlet())

    if second_tasklet:
        t2 = state.add_tasklet("stateful", {}, {}, "", side_effects=True)
        state.add_nedge(ime, t2, dace.Memlet())
        state.add_nedge(t2, imx, dace.Memlet())

    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    if second_tasklet:
        assert set(state.nodes()) == {ome, ime, t2, imx, omx}
    else:
        assert state.number_of_nodes() == 0
    sdfg.validate()


def test_dde_connectors():
    """Tests removal of connectors on tasklets and nested SDFGs."""

    @dace.program
    def dde_conntest(a: dace.float64[20], b: dace.float64[20]):
        c = dace.ndarray([20], dace.float64)
        for i in dace.map[0:20]:
            with dace.tasklet:
                inp << a[i]

                out1 = inp * 2
                out2 = inp + 3

                out1 >> c[i]
                out2 >> b[i]

    sdfg = dde_conntest.to_sdfg()  # Nested SDFG or tasklet depends on simplify configuration
    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    assert all("c" not in [n.data for n in state.data_nodes()] for state in sdfg.nodes())
    sdfg.validate()


def test_dde_scope_reconnect():
    """
    Corner case:
    map {
        tasklet(callback()) -> s -> tasklet(do nothing)
    }
    expected map to stay connected
    """
    sdfg = dace.SDFG("dde_scope_tester")
    sdfg.add_symbol("cb", dace.callback(dace.float64))
    sdfg.add_scalar("s", dace.float64, transient=True)

    state = sdfg.add_state()
    me, mx = state.add_map("doit", dict(i="0:2"))
    # Tasklet has a callback and cannot be removed
    t1 = state.add_tasklet("callback", {}, {"o"}, "o = cb()", side_effects=True)
    # Tasklet has no output and thus can be removed
    t2 = state.add_tasklet("nothing", {"inp"}, {}, "")
    s = state.add_access("s")
    state.add_nedge(me, t1, dace.Memlet())
    state.add_edge(t1, "o", s, None, dace.Memlet("s"))
    state.add_edge(s, None, t2, "inp", dace.Memlet("s"))
    state.add_nedge(t2, mx, dace.Memlet())

    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    assert set(state.nodes()) == {me, t1, s, mx}
    sdfg.validate()


@pytest.mark.parametrize("libnode", (False, True))
def test_dde_inout(libnode):
    """Tests nested SDFG with the same array as input and output."""
    sdfg = dace.SDFG("dde_inout")
    sdfg.add_array("a", [20], dace.float64)
    sdfg.add_transient("b", [20], dace.float64)
    state = sdfg.add_state()

    if not libnode:

        @dace.program
        def nested(a: dace.float64[20], b: dace.float64[20]):
            for i in range(1, 20):
                b[i] = a[i - 1] + 1
            for i in range(19):
                a[i] = b[i + 1] + 1

        nsdfg = nested.to_sdfg(simplify=False)
        node = state.add_nested_sdfg(nsdfg, {"b"}, {"a", "b"})
        outconn = "b"
    else:
        node = dace.nodes.LibraryNode("tester")  # Library node without side effects
        node.add_in_connector("b")
        node.add_out_connector("a")
        node.add_out_connector("bout")
        state.add_node(node)
        outconn = "bout"  # Library node has different output connector name

    state.add_edge(node, "a", state.add_write("a"), None, dace.Memlet("a"))
    state.add_edge(state.add_read("b"), None, node, "b", dace.Memlet("b"))
    state.add_edge(node, outconn, state.add_write("b"), None, dace.Memlet("b"))

    assert sorted([n.data for n in state.data_nodes()]) == ["a", "b", "b"]
    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    assert sorted([n.data for n in state.data_nodes()]) == ["a", "b", "b"]
    sdfg.validate()


def test_dde_inout_two_states():
    """Test two states with read/write in second state."""

    sdfg = dace.SDFG("dde_inout_two_states")
    sdfg.add_scalar("tmp", dace.float32)
    sdfg.add_scalar("computed", dace.float32, transient=True)

    start_state = sdfg.add_state("start_state", is_start_block=True)
    s1_read_tmp = start_state.add_read("tmp")
    s1_write_computed = start_state.add_write("computed")

    # upstream tasklet that writes a transient (to be read in a separate state)
    first_tasklet = start_state.add_tasklet(
        "write", {"read_tmp"}, {"write_computed"}, "write_computed = read_tmp * 2 + 1"
    )
    start_state.add_memlet_path(s1_read_tmp, first_tasklet, dst_conn="read_tmp", memlet=dace.Memlet(data="tmp"))
    start_state.add_memlet_path(
        first_tasklet, s1_write_computed, src_conn="write_computed", memlet=dace.Memlet(data="computed")
    )

    next_state = sdfg.add_state_after(start_state, "next_state")
    s2_write_computed = next_state.add_write("computed")
    s2_read_computed = next_state.add_read("computed")
    s2_write_tmp = next_state.add_write("tmp")

    # downstream tasklet that reads _and_ writes a transient
    second_tasklet = next_state.add_tasklet(
        "read_write",
        {"read_computed"},
        {"write_tmp", "write_computed"},
        "write_computed = 2 * read_computed\nwrite_tmp = write_computed + read_computed",
    )
    next_state.add_memlet_path(
        s2_read_computed, second_tasklet, dst_conn="read_computed", memlet=dace.Memlet(data="computed")
    )
    next_state.add_memlet_path(second_tasklet, s2_write_tmp, src_conn="write_tmp", memlet=dace.Memlet(data="tmp"))
    next_state.add_memlet_path(
        second_tasklet, s2_write_computed, src_conn="write_computed", memlet=dace.Memlet(data="computed")
    )

    results = {}
    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, results)

    dde_results = results["DeadDataflowElimination"][0]
    assert dde_results.get(start_state) is None, "No changes to `start_state` expected."
    expected_cleanup = dde_results.get(next_state)
    assert expected_cleanup == {s2_write_computed}, "Expected to clean up write to `computed` from `next_state`."


def test_dce():
    """End-to-end test evaluating both dataflow and state elimination."""

    # Code should end up as b[:] = a + 2; b += 1
    @dace.program
    def dce_tester(a: dace.float64[20], b: dace.float64[20]):
        c = a + 1
        d = 4
        e = 5
        f = c + e
        # Unused branch
        if a[0] > 1:
            b[:] = 5
        b[:] = a + 1  # Ends up overwritten
        b[:] = a + 2
        b += 1

    sdfg = dce_tester.to_sdfg(simplify=False)
    result = Pipeline([DeadDataflowElimination(), DeadStateElimination()]).apply_pass(sdfg, {})
    sdfg.simplify()
    assert sdfg.number_of_nodes() <= 4

    # Check that arrays were removed
    assert all("c" not in [n.data for n in state.data_nodes()] for state in sdfg.nodes())
    assert any(
        "f" in [n.data for n in rstate if isinstance(n, dace.nodes.AccessNode)]
        for rstate in result[DeadDataflowElimination.__name__][0].values()
    )


def test_dce_callback():

    def dace_inhibitor(f):
        return f

    @dace_inhibitor
    def callback(arr):
        # Do something with the array
        print(arr)

    @dace.program
    def dce_cb(a: dace.float64[20]):
        callback(a)

    with pytest.warns(match="Automatically creating callback"):
        sdfg = dce_cb.to_sdfg()
    num_tasklets_before = len([n for n, p in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)])
    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    num_tasklets_after = len([n for n, p in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)])
    assert num_tasklets_after > 0 and num_tasklets_after == num_tasklets_before


def test_dce_callback_manual():
    sdfg = dace.SDFG("dce_cbman")
    sdfg.add_array("a", [20], dace.float64)
    sdfg.add_symbol("cb", dace.callback(None, dace.float64))
    state = sdfg.add_state()

    r = state.add_read("a")
    t = state.add_tasklet("callback", {"inp"}, {}, "cb(inp)")
    state.add_edge(r, None, t, "inp", dace.Memlet("a[0:20]"))

    sdfg.validate()
    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    assert set(state.nodes()) == {r, t}
    sdfg.validate()


@pytest.mark.parametrize("dtype", (dace.float64, dace.bool, np.float64))
def test_dce_add_type_hint_of_variable(dtype):
    """
    The code of this test comes from this issue: https://github.com/spcl/dace/issues/1150#issue-1445418361
    and this issue: https://github.com/spcl/dace/issues/1710
    and this PR: https://github.com/spcl/dace/pull/1721
    """
    if dtype is dace.bool:
        true_value = True
        false_value = False
    else:
        true_value = 3.0
        false_value = 7.0

    sdfg = dace.SDFG("test")
    state = sdfg.add_state()
    sdfg.add_array("out", dtype=dtype, shape=(10,))
    sdfg.add_array("cond", dtype=dace.bool, shape=(10,))
    sdfg.add_array("tmp", dtype=dtype, shape=(10,), transient=True)
    tasklet, *_ = state.add_mapped_tasklet(
        code=f"""
if _cond:
    _tmp = {true_value}
else:
    _tmp = {false_value}
_out = _tmp
        """,
        inputs={"_cond": dace.Memlet(subset="k", data="cond")},
        outputs={
            "_out": dace.Memlet(subset="k", data="out"),
            "_tmp": dace.Memlet(subset="k", data="tmp"),
        },
        map_ranges={"k": "0:10"},
        name="test_tasklet",
        external_edges=True,
    )
    sdfg.simplify()
    assert tasklet.code.as_string.startswith("_tmp:")

    compiledsdfg = sdfg.compile()
    cond = np.random.choice(a=[True, False], size=(10,))
    if isinstance(dtype, dace.typeclass):
        out = np.zeros((10,), dtype=dtype.as_numpy_dtype())
    else:
        out = np.zeros((10,), dtype=dtype)

    compiledsdfg(cond=cond, out=out)
    assert np.all(out == np.where(cond, true_value, false_value))


def test_prune_single_branch_conditional_block():
    sdfg = dace.SDFG("conditional_sdfg")

    for name in "abc":
        sdfg.add_array(
            name,
            shape=(10,),
            dtype=dace.float64,
            transient=False,
        )
    sdfg.arrays["b"].transient = True

    first_state = sdfg.add_state("first_state")
    first_state.add_mapped_tasklet(
        "first_comp",
        map_ranges={"__i0": "0:10"},
        inputs={"__in1": dace.Memlet("a[__i0]")},
        code="__out = __in1 + 10.0",
        outputs={"__out": dace.Memlet("b[__i0]")},
        external_edges=True,
    )

    # create states inside the nested SDFG for the if-branches
    if_region = dace.sdfg.state.ConditionalBlock("if")
    sdfg.add_node(if_region)
    sdfg.add_edge(first_state, if_region, dace.InterstateEdge())

    then_body = dace.sdfg.state.ControlFlowRegion("then_body", sdfg=sdfg)
    then_state = then_body.add_state("true_branch", is_start_block=True)
    if_region.add_branch(dace.sdfg.state.CodeBlock("True"), then_body)
    then_state.add_mapped_tasklet(
        "second_comp",
        map_ranges={"__i0": "0:10"},
        inputs={"__in1": dace.Memlet("b[__i0]")},
        code="__out = __in1 + 1.0",
        outputs={"__out": dace.Memlet("c[__i0]")},
        external_edges=True,
    )
    sdfg.validate()
    res = DeadStateElimination().apply_pass(sdfg, {})
    assert res and len(res) == 1
    assert sdfg.out_edges(first_state)[0].dst == then_body


def test_dde_loop_condition():

    @dace.program
    def loop_condition(A: dace.float64[20]):
        for i in dace.map[0:20]:
            f = 0.0
            while f < 10.0:
                with dace.tasklet:
                    a << A[i]
                    f_out = a + 1.0
                    b = f_out
                    f_out >> f
                    b >> A[i]

    sdfg = loop_condition.to_sdfg(simplify=False)
    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    count_f_nodes = sum(
        1 for a, _ in sdfg.all_nodes_recursive() if isinstance(a, dace.nodes.AccessNode) and a.data == "f"
    )
    assert count_f_nodes == 2


def dead_chain_in_a_loop_body() -> tuple[dace.SDFG, dace.SDFGState]:
    sdfg = dace.SDFG("dead_chain_in_a_loop_body")
    sdfg.add_array("A", [10], dace.float64)
    sdfg.add_scalar("first", dace.float64, transient=True)
    sdfg.add_scalar("second", dace.float64, transient=True)
    loop = LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    value_type = sdfg.arrays["A"].dtype
    make_first = body.add_tasklet("make_first", {"a": value_type}, {"out": sdfg.arrays["first"].dtype}, "out = a + 1.0")
    make_second = body.add_tasklet(
        "make_second", {"x": sdfg.arrays["first"].dtype}, {"out": sdfg.arrays["second"].dtype}, "out = x * 2.0"
    )
    first = body.add_access("first")
    body.add_edge(body.add_read("A"), None, make_first, "a", dace.Memlet("A[i]"))
    body.add_edge(make_first, "out", first, None, dace.Memlet("first"))
    body.add_edge(first, None, make_second, "x", dace.Memlet("first"))
    body.add_edge(make_second, "out", body.add_write("second"), None, dace.Memlet("second"))
    return sdfg, body


def test_dde_by_default_keeps_a_loop_body_value_its_own_state_reads():
    sdfg, body = dead_chain_in_a_loop_body()

    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})

    assert {n.data for n in body.data_nodes()} == {"A", "first"}
    assert [n.label for n in body.nodes() if isinstance(n, nodes.Tasklet)] == ["make_first"]


def test_dde_converging_loop_body_states_removes_the_whole_dead_chain():
    sdfg, body = dead_chain_in_a_loop_body()
    sut = DeadDataflowElimination()
    sut.converge_self_reaching_states = True

    Pipeline([sut]).apply_pass(sdfg, {})

    assert body.number_of_nodes() == 0


def _two_writes_to_one_transient(second_write_range: str) -> tuple[dace.SDFG, dace.SDFGState, nodes.AccessNode]:
    """``B[:] = 0`` then ``B[:, <range>] = A``, read back through a second access node.

    The two ``B`` access nodes are joined by no path -- the initializer's only out-edge is an
    ordering edge to ``A`` -- so deadness cannot be read off its out-edges.
    """
    sdfg = dace.SDFG("dde_two_writes")
    sdfg.add_array("A", [6, 6], dace.float64)
    sdfg.add_array("out", [6, 6], dace.float64)
    sdfg.add_transient("B", [6, 6], dace.float64)
    state = sdfg.add_state()

    init = state.add_tasklet("init", {}, {"o"}, "o = 0.0")
    ient, iex = state.add_map("init_map", dict(i="0:6", j="0:6"))
    b_init = state.add_access("B")
    state.add_nedge(ient, init, dace.Memlet())
    state.add_memlet_path(init, iex, b_init, src_conn="o", memlet=dace.Memlet("B[i, j]"))

    a_read = state.add_access("A")
    state.add_nedge(b_init, a_read, dace.Memlet())

    copy = state.add_tasklet("copy", {"inp"}, {"o"}, "o = inp")
    went, wex = state.add_map("write_map", dict(i="0:6", j=second_write_range))
    b_part = state.add_access("B")
    state.add_memlet_path(a_read, went, copy, dst_conn="inp", memlet=dace.Memlet("A[i, j]"))
    state.add_memlet_path(copy, wex, b_part, src_conn="o", memlet=dace.Memlet("B[i, j]"))

    read = state.add_tasklet("read", {"inp"}, {"o"}, "o = inp")
    rent, rex = state.add_map("read_map", dict(i="0:6", j="0:6"))
    out = state.add_access("out")
    state.add_memlet_path(b_part, rent, read, dst_conn="inp", memlet=dace.Memlet("B[i, j]"))
    state.add_memlet_path(read, rex, out, src_conn="o", memlet=dace.Memlet("out[i, j]"))

    sdfg.validate()
    return sdfg, state, b_init


def test_dde_keeps_an_initializer_the_second_write_does_not_cover():
    sdfg, state, b_init = _two_writes_to_one_transient("1:6")
    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})

    assert b_init in state.nodes(), "the zero-init was removed although column 0 is still read"
    assert any(isinstance(n, nodes.Tasklet) and n.label == "init" for n in state.nodes())

    A = np.random.rand(6, 6)
    out = np.full((6, 6), 12345.0)
    expected = A.copy()
    expected[:, 0] = 0.0
    sdfg(A=A.copy(), out=out)
    assert np.allclose(out, expected)


def test_dde_removes_an_initializer_the_second_write_fully_covers():
    """Control: the same shape, but the second write covers all of ``B``."""
    sdfg, state, b_init = _two_writes_to_one_transient("0:6")
    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})

    assert b_init not in state.nodes()
    assert not any(isinstance(n, nodes.Tasklet) and n.label == "init" for n in state.nodes())


def write_then_read_transient_element(read_index: int) -> tuple[dace.SDFG, dace.SDFGState, nodes.AccessNode]:
    sdfg = dace.SDFG(f"dde_read_element_{read_index}")
    sdfg.add_transient("T", [2], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    state = sdfg.add_state()

    first = state.add_tasklet("first", {}, {"o"}, "o = 10.0")
    first_write = state.add_access("T")
    state.add_edge(first, "o", first_write, None, dace.Memlet("T[0]"))

    second = state.add_tasklet("second", {}, {"o"}, "o = 20.0")
    second_write = state.add_access("T")
    state.add_edge(second, "o", second_write, None, dace.Memlet("T[1]"))
    state.add_nedge(first_write, second, dace.Memlet())

    copy = state.add_tasklet("copy", {"inp"}, {"o"}, "o = inp")
    state.add_edge(second_write, None, copy, "inp", dace.Memlet(f"T[{read_index}]"))
    state.add_edge(copy, "o", state.add_write("out"), None, dace.Memlet("out[0]"))
    sdfg.validate()
    return sdfg, state, first_write


def test_dde_removes_a_write_disjoint_from_the_only_read():
    sdfg, state, first_write = write_then_read_transient_element(1)
    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})

    assert first_write not in state.nodes()
    assert not any(isinstance(n, nodes.Tasklet) and n.label == "first" for n in state.nodes())
    sdfg.validate()
    out = np.zeros(1)
    sdfg(out=out)
    assert out[0] == 20.0


def test_dde_keeps_a_write_that_overlaps_the_read():
    sdfg, state, first_write = write_then_read_transient_element(0)
    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})

    assert first_write in state.nodes()
    assert any(isinstance(n, nodes.Tasklet) and n.label == "first" for n in state.nodes())
    sdfg.validate()
    out = np.zeros(1)
    sdfg(out=out)
    assert out[0] == 10.0


def _init_then_reduce(identity) -> tuple[dace.SDFG, dace.SDFGState, nodes.AccessNode]:
    """``s = 0`` then ``Reduce(s <- sum(A))``, read back through a second ``s`` access node.

    The two ``s`` nodes are joined only by an ordering edge, so deadness of the initializer is
    decided by whether the reduction's write is a full overwrite of ``s``.
    """
    sdfg = dace.SDFG("dde_init_then_reduce")
    sdfg.add_array("A", [6], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_transient("s", [1], dace.float64)
    state = sdfg.add_state()

    init = state.add_tasklet("init", {}, {"o"}, "o = 0.0")
    s_init = state.add_access("s")
    state.add_edge(init, "o", s_init, None, dace.Memlet("s[0]"))

    a_read = state.add_access("A")
    state.add_nedge(s_init, a_read, dace.Memlet())

    red = state.add_reduce("lambda a, b: a + b", None, identity)
    s_red = state.add_access("s")
    state.add_edge(a_read, None, red, "_in", dace.Memlet("A[0:6]"))
    state.add_edge(red, "_out", s_red, None, dace.Memlet("s[0]"))

    copy = state.add_tasklet("copy", {"inp"}, {"o"}, "o = inp")
    out = state.add_access("out")
    state.add_edge(s_red, None, copy, "inp", dace.Memlet("s[0]"))
    state.add_edge(copy, "o", out, None, dace.Memlet("out[0]"))

    sdfg.validate()
    return sdfg, state, s_init


def test_dde_keeps_an_initializer_a_reduction_without_identity_folds_onto():
    """A reduction with no identity has nothing to start the fold from, so it accumulates onto
    whatever ``s`` already holds. Removing the zero-init leaves it summing into garbage."""
    sdfg, state, s_init = _init_then_reduce(None)
    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})

    assert s_init in state.nodes(), "the zero-init was removed although the reduction folds onto it"
    assert any(isinstance(n, nodes.Tasklet) and n.label == "init" for n in state.nodes())

    A = np.random.rand(6)
    out = np.full((1,), 12345.0)
    sdfg(A=A.copy(), out=out)
    assert np.allclose(out, A.sum())


def test_dde_removes_an_initializer_a_reduction_with_identity_overwrites():
    """Control: an identity makes the expansion emit its own init, so the write covers all of
    ``s`` and the upstream zero-init is genuinely dead."""
    sdfg, state, s_init = _init_then_reduce(0.0)
    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})

    assert s_init not in state.nodes()
    assert not any(isinstance(n, nodes.Tasklet) and n.label == "init" for n in state.nodes())


@dace.program
def write_one_element_through_a_reshaped_copy(x: dace.float64[3, 4]):
    y = np.copy(x)
    z = y.reshape((4, 3))
    z[0, 1] = 100.0
    return z


@dace.program
def fill_through_a_reshaped_copy(x: dace.float64[3, 4]):
    y = np.copy(x)
    z = y.reshape((4, 3))
    z[:] = 7.0
    return z


def test_dde_keeps_a_copy_that_a_write_through_a_view_does_not_cover():
    """The view's edge into its data always carries the view's full range, so a one-element store
    through it read as a full overwrite and the copy it lands in was deleted as dead."""
    x = np.arange(12, dtype=np.float64).reshape(3, 4)
    expected = x.copy().reshape((4, 3))
    expected[0, 1] = 100.0

    sdfg = write_one_element_through_a_reshaped_copy.to_sdfg(simplify=True)
    got = sdfg(x=x.copy())
    assert np.array_equal(got, expected), got


def test_dde_removes_a_copy_that_a_write_through_a_view_fully_covers():
    """Control: a store of the whole view does overwrite every element the copy wrote."""
    sdfg = fill_through_a_reshaped_copy.to_sdfg(simplify=True)
    copies_from_x = [
        e for state in sdfg.states() for e in state.edges() if isinstance(e.src, nodes.AccessNode) and e.src.data == "x"
    ]
    assert not copies_from_x, "the copy the fill overwrites was kept"
    got = sdfg(x=np.arange(12, dtype=np.float64).reshape(3, 4))
    assert np.array_equal(got, np.full((4, 3), 7.0)), got


def test_dde_keeps_an_ordering_edge_whose_producer_is_live():
    """A dead transient's empty out-edge orders a LIVE producer before a reader."""
    sdfg = dace.SDFG("dde_live_ordering")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)
    state = sdfg.add_state()

    src = state.add_access("A")
    me, mx = state.add_map("reader", dict(i="0:4"))
    tasklet = state.add_tasklet("r", {"x": None}, {"z": None}, "z = x")
    state.add_memlet_path(src, me, tasklet, dst_conn="x", memlet=dace.Memlet("A[0]"))
    state.add_memlet_path(tasklet, mx, state.add_access("B"), src_conn="z", memlet=dace.Memlet("B[i]"))

    # 'w' survives on its A[0] output; 't' is never read, so DDE removes it.
    w = state.add_tasklet("w", {}, {"o": None, "p": None}, "o = 100.0\np = 999.0")
    state.add_edge(w, "o", state.add_access("A"), None, dace.Memlet("A[0]"))
    tnode = state.add_access("t")
    state.add_edge(w, "p", tnode, None, dace.Memlet("t[0]"))
    state.add_edge(tnode, None, src, None, dace.Memlet())
    sdfg.validate()

    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert tnode not in state.nodes(), "the unread transient survived"
    assert state.in_degree(src) == 1, "the happens-before edge into the reader source was dropped"

    A = np.zeros(4)
    B = np.zeros(4)
    sdfg(A=A, B=B)
    assert np.allclose(B, 100.0)


def test_dde_keeps_a_loop_write_after_removing_a_dead_nested_sdfg():
    """Removing a nested SDFG takes its regions out of the CFG list, which shifts the ``cfg_id`` of every
    region listed after it. The reachability the pass reads is keyed by the ids it was computed with, so
    looking the loop up by its new id found another region's table. The loop body then reached nothing,
    and its write of ``tmp``, which the state after the loop reads, was removed as dead (canon-GPU CloudSC
    lost every negative-value correction this way)."""
    sdfg = dace.SDFG("dde_cfg_id_shift")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_array("B", ["N"], dace.float64)
    sdfg.add_array("tmp", ["N"], dace.float64, transient=True)
    sdfg.add_array("dead", [1], dace.float64, transient=True)

    # A nested SDFG whose only output is never read, in a loop the bottom-up walk visits before ``body_loop``:
    # the pass removes it there, before it reaches ``body_loop``.
    first_loop = LoopRegion("first_loop", "k < 1", "k", "k = 0", "k = k + 1")
    sdfg.add_node(first_loop, is_start_block=True)
    first = first_loop.add_state("first", is_start_block=True)
    inner = dace.SDFG("dde_cfg_id_shift_inner")
    inner.add_array("out", [1], dace.float64)
    inner_state = inner.add_state("inner_state", is_start_block=True)
    inner_state.add_mapped_tasklet(
        "fill", dict(j="0:1"), {}, "o = 1.0", dict(o=dace.Memlet("out[j]")), external_edges=True
    )
    nested = first.add_nested_sdfg(inner, {}, {"out"})
    first.add_edge(nested, "out", first.add_write("dead"), None, dace.Memlet("dead[0]"))

    # Listed after the nested SDFG, so its cfg_id moves when the nested SDFG leaves the CFG list.
    body_loop = LoopRegion("body_loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(body_loop)
    sdfg.add_edge(first_loop, body_loop, dace.InterstateEdge())
    body = body_loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("double", {"a"}, {"t"}, "t = 2 * a")
    body.add_edge(body.add_read("A"), None, tasklet, "a", dace.Memlet("A[i]"))
    body.add_edge(tasklet, "t", body.add_write("tmp"), None, dace.Memlet("tmp[i]"))

    last = sdfg.add_state("last")
    sdfg.add_edge(body_loop, last, dace.InterstateEdge())
    last.add_nedge(last.add_read("tmp"), last.add_write("B"), dace.Memlet("tmp[0:N]"))
    sdfg.validate()
    loop_id_before = body_loop.cfg_id

    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert not any(isinstance(n, nodes.NestedSDFG) for n in first.nodes()), "the dead nested SDFG stays"
    assert body_loop.cfg_id < loop_id_before, "the removal no longer shifts the loop's cfg_id; test is vacuous"
    assert any(n.data == "tmp" for n in body.data_nodes()), "the loop's write of tmp, read after it, was removed"

    A = np.arange(8, dtype=np.float64)
    B = np.zeros(8)
    sdfg(A=A, B=B, N=8)
    assert np.allclose(B, 2 * A)


def test_dde_keeps_a_nested_write_when_simplify_reapplies_it_per_nested_sdfg():
    """Simplify applies the pass once per SDFG of the hierarchy, all with the reachability computed before the first.
    The first application removes a dead nested SDFG, which shifts the ``cfg_id`` of every region listed after it.
    The next application, on the nested SDFG in the map, tied the stale tables to the shifted ids, so its first
    state took the removed SDFG's table, reached nothing, and lost its write of ``t`` that the second state reads
    (canon-GPU CloudSC lost its ice negative-value correction this way, in the simplify the GPU offload runs)."""
    from dace.transformation.passes import analysis as ap
    from dace.transformation.passes.simplify import SimplifyPass

    sdfg = dace.SDFG("dde_simplify_reapply")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_array("B", ["N"], dace.float64)
    sdfg.add_array("dead", [1], dace.float64, transient=True)

    # Listed before the body's nested SDFG, so removing it shifts the body's cfg_id.
    first = sdfg.add_state("first", is_start_block=True)
    dead_inner = dace.SDFG("dde_simplify_reapply_dead")
    dead_inner.add_array("out", [1], dace.float64)
    dead_inner.add_state("fill", is_start_block=True).add_mapped_tasklet(
        "fill", dict(j="0:1"), {}, "o = 1.0", dict(o=dace.Memlet("out[j]")), external_edges=True
    )
    nested_dead = first.add_nested_sdfg(dead_inner, {}, {"out"})
    first.add_edge(nested_dead, "out", first.add_write("dead"), None, dace.Memlet("dead[0]"))

    # Two states inside a map, so nothing inlines them: the first writes ``t``, the second reads it.
    body = dace.SDFG("dde_simplify_reapply_body")
    body.add_symbol("i", dace.int64)
    body.add_symbol("N", dace.int64)
    body.add_array("a", ["N"], dace.float64)
    body.add_array("b", ["N"], dace.float64)
    body.add_array("t", [1], dace.float64, transient=True)
    produce = body.add_state("produce", is_start_block=True)
    double = produce.add_tasklet("double", {"x"}, {"y"}, "y = 2 * x")
    produce.add_edge(produce.add_read("a"), None, double, "x", dace.Memlet("a[i]"))
    produce.add_edge(double, "y", produce.add_write("t"), None, dace.Memlet("t[0]"))
    consume = body.add_state_after(produce, "consume")
    inc = consume.add_tasklet("inc", {"x"}, {"y"}, "y = x + 1")
    consume.add_edge(consume.add_read("t"), None, inc, "x", dace.Memlet("t[0]"))
    consume.add_edge(inc, "y", consume.add_write("b"), None, dace.Memlet("b[i]"))

    second = sdfg.add_state_after(first, "second")
    entry, exit_ = second.add_map("m", dict(i="0:N"))
    nested_body = second.add_nested_sdfg(body, {"a"}, {"b"}, symbol_mapping={"i": "i", "N": "N"})
    second.add_memlet_path(second.add_read("A"), entry, nested_body, dst_conn="a", memlet=dace.Memlet("A[0:N]"))
    second.add_memlet_path(nested_body, exit_, second.add_write("B"), src_conn="b", memlet=dace.Memlet("B[0:N]"))
    sdfg.validate()
    body_id_before = body.cfg_id

    # What simplify does with this pass: one application per SDFG, all reading the results computed up front.
    results = {
        ap.ControlFlowBlockReachability.__name__: ap.ControlFlowBlockReachability().apply_pass(sdfg, {}),
        ap.AccessSets.__name__: ap.AccessSets().apply_pass(sdfg, {}),
    }
    SimplifyPass(validate=False).apply_subpass(sdfg, DeadDataflowElimination(), results)
    sdfg.validate()
    assert not any(isinstance(n, nodes.NestedSDFG) for n in first.nodes()), "the dead nested SDFG stays"
    assert body.cfg_id < body_id_before, "the removal no longer shifts the body's cfg_id; test is vacuous"
    assert any(n.data == "t" for n in produce.data_nodes()), "the write of t, read by the next state, was removed"

    A = np.arange(8, dtype=np.float64)
    B = np.zeros(8)
    sdfg(A=A, B=B, N=8)
    assert np.allclose(B, 2 * A + 1)


def test_dde_removes_a_dead_transient_whose_ordering_edge_ends_in_an_unused_global_sink():
    """A global access node with only an empty in-edge and nothing after it is neither read nor written, so it
    orders nothing. It must not keep the dead full-size transient feeding it alive (warpx_boris_push: a fused map
    still wrote ``ux_times_tz[0:np]`` for an empty edge into a bare ``ux`` sink, and every tile of the CPF form
    allocated that whole buffer again)."""
    sdfg = dace.SDFG("dde_unused_global_sink")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    sdfg.add_transient("t", [8], dace.float64)
    state = sdfg.add_state()
    me, mx = state.add_map("m", dict(i="0:8"))
    tasklet = state.add_tasklet("f", {"x"}, {"y", "z"}, "y = 2 * x\nz = x * x")
    state.add_memlet_path(state.add_read("A"), me, tasklet, dst_conn="x", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(tasklet, mx, state.add_write("B"), src_conn="y", memlet=dace.Memlet("B[i]"))
    tnode = state.add_access("t")
    state.add_memlet_path(tasklet, mx, tnode, src_conn="z", memlet=dace.Memlet("t[i]"))
    sink = state.add_access("A")
    state.add_nedge(tnode, sink, dace.Memlet())
    sdfg.validate()

    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert not any(n.data == "t" for n in state.data_nodes()), "the unread transient survived"
    assert sink not in state.nodes(), "the data-less sink survived"

    A = np.arange(8, dtype=np.float64)
    B = np.zeros(8)
    sdfg(A=A, B=B)
    assert np.allclose(B, 2 * np.arange(8))


def test_dde_leaves_no_access_node_isolated_by_an_ordering_edge_it_removes():
    """``X -> (empty) -> Y``, both reads whose consumers die: removing ``Y`` leaves ``X`` with nothing, whichever of the
    two the cleanup looks at first (fresh graphs, so a hash order over the nodes differs between them)."""
    for k in range(20):
        sdfg = dace.SDFG(f"dde_isolated_by_ordering_{k}")
        sdfg.add_array("X", [4], dace.float64)
        sdfg.add_array("Y", [4], dace.float64)
        sdfg.add_array("T", [4], dace.float64, transient=True)
        state = sdfg.add_state()
        x, y = state.add_read("X"), state.add_read("Y")
        state.add_nedge(x, y, dace.Memlet())
        for src in (x, y):
            t = state.add_tasklet("t", {"i"}, {"o"}, "o = i")
            state.add_edge(src, None, t, "i", dace.Memlet(f"{src.data}[0]"))
            state.add_edge(t, "o", state.add_write("T"), None, dace.Memlet("T[0]"))
        Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
        assert all(state.degree(n) > 0 for n in state.nodes()), [n.label for n in state.nodes()]


def test_dde_keeps_the_order_a_removed_copy_carried_between_a_read_and_an_overwrite():
    """``X = Y + 1`` reads ``Y``, a dead copy into ``T`` follows it, and ``Y = 5`` follows the copy: the copy is all
    that orders the read before the overwrite, so removing it must leave that order behind."""
    sdfg = dace.SDFG("dde_order_through_dead_copy")
    sdfg.add_array("X", [1], dace.float64)
    sdfg.add_array("Y", [1], dace.float64)
    sdfg.add_transient("T", [1], dace.float64)
    state = sdfg.add_state()
    read = state.add_tasklet("read", {"y"}, {"x"}, "x = y + 1")
    state.add_edge(state.add_read("Y"), None, read, "y", dace.Memlet("Y[0]"))
    state.add_edge(read, "x", state.add_write("X"), None, dace.Memlet("X[0]"))
    dead = state.add_tasklet("dead", {}, {"t"}, "t = 1")
    state.add_nedge(read, dead, dace.Memlet())
    t = state.add_write("T")
    state.add_edge(dead, "t", t, None, dace.Memlet("T[0]"))
    overwrite = state.add_tasklet("overwrite", {}, {"y"}, "y = 5")
    state.add_nedge(t, overwrite, dace.Memlet())
    state.add_edge(overwrite, "y", state.add_write("Y"), None, dace.Memlet("Y[0]"))
    sdfg.validate()

    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    assert dead not in state.nodes()
    assert dace.graphlib.has_path(state._nx, read, overwrite), "the overwrite of Y must stay after its read"
    X, Y = np.zeros(1), np.full(1, 2.0)
    sdfg(X=X, Y=Y)
    assert X[0] == 3.0 and Y[0] == 5.0


def test_dde_orders_nothing_through_access_nodes_the_removal_leaves_unwritten_and_unread():
    """``IN`` is written only by dead code and ``X`` read only by dead code; ordering ``IN`` before ``X`` across the
    removed nodes would keep ``IN`` alive by an edge the sink cleanup then drops, leaving it isolated."""
    sdfg = dace.SDFG("dde_no_order_through_dead_ends")
    for name in ("IN", "X"):
        sdfg.add_array(name, [1], dace.float64)
    for name in ("U1", "U2", "U3"):
        sdfg.add_transient(name, [1], dace.float64)
    state = sdfg.add_state()
    a = state.add_tasklet("a", {}, {"o"}, "o = 1")
    u1, u2, u3 = state.add_write("U1"), state.add_access("U2"), state.add_write("U3")
    state.add_edge(a, "o", u1, None, dace.Memlet("U1[0]"))
    inp, x = state.add_access("IN"), state.add_read("X")
    state.add_nedge(u1, inp, dace.Memlet())
    t1 = state.add_tasklet("t1", {"i"}, {"o"}, "o = i")
    state.add_edge(inp, None, t1, "i", dace.Memlet("IN[0]"))
    state.add_edge(t1, "o", u2, None, dace.Memlet("U2[0]"))
    state.add_nedge(u2, x, dace.Memlet())
    t2 = state.add_tasklet("t2", {"i"}, {"o"}, "o = i")
    state.add_edge(x, None, t2, "i", dace.Memlet("X[0]"))
    state.add_edge(t2, "o", u3, None, dace.Memlet("U3[0]"))
    sdfg.validate()

    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    sdfg.validate()


def test_two_inlined_branches_of_one_name_stay_distinct():
    sdfg = dace.SDFG("inlined_branches")
    previous = sdfg.add_state("start", is_start_block=True)
    for label in ("first", "second"):
        condition = ConditionalBlock(label)
        branch = ControlFlowRegion("body")
        branch.add_state("work", is_start_block=True)
        condition.add_branch("1 == 1", branch)
        sdfg.add_node(condition)
        sdfg.add_edge(previous, condition, dace.InterstateEdge())
        previous = condition

    DeadStateElimination().apply_pass(sdfg, {})

    sdfg.validate()


def test_dead_map_with_an_ordering_edge_out_goes_whole():
    """An exit that only orders what follows is dead with its entry, not an orphan."""
    sdfg = dace.SDFG("dde_dead_map_ordering_exit")
    sdfg.add_array("y", [1], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)
    sdfg.add_transient("z", [1], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("dead", {"i": "0:4"})
    tasklet = state.add_tasklet("dead", {}, {"o"}, "o = 1.0")
    state.add_nedge(entry, tasklet, dace.Memlet())
    inner = state.add_access("t")
    state.add_edge(tasklet, "o", inner, None, dace.Memlet("t[0]"))
    state.add_nedge(inner, exit_node, dace.Memlet())
    read = state.add_read("y")
    state.add_nedge(exit_node, read, dace.Memlet())
    state.add_edge(read, None, state.add_write("z"), None, dace.Memlet("y[0] -> [0]"))
    next_state = sdfg.add_state_after(state)
    next_state.add_edge(next_state.add_read("z"), None, next_state.add_write("y"), None, dace.Memlet("z[0] -> [0]"))
    sdfg.validate()

    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})

    sdfg.validate()
    assert not any(isinstance(n, (nodes.MapEntry, nodes.MapExit)) for n in state.nodes())


def test_a_tasklet_left_without_outputs_leaves_its_map():
    """Its empty edge to the map exit only closes the scope, so the map keeps its live tasklet alone (cloudsc ``zratio``)."""
    sdfg = dace.SDFG("outputless_tasklet")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", dict(i="0:8"))
    live = state.add_tasklet("live", {"a"}, {"b"}, "b = a")
    dead = state.add_tasklet("dead", {"a"}, {}, "__out: dace.float64\n__out = a / 2.0")
    read = state.add_read("A")
    state.add_memlet_path(read, entry, live, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(read, entry, dead, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_nedge(dead, exit_node, dace.Memlet())
    state.add_memlet_path(live, exit_node, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[i]"))
    sdfg.validate()

    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert dead not in state.nodes() and live in state.nodes()


def test_dde_annotations_name_only_imported_types():
    # Python < 3.14 evaluates annotations at class creation, so an unimported name there breaks `import dace`
    hints = typing.get_type_hints(DeadDataflowElimination._closes_scope_only)
    assert hints["edge"] is dace.sdfg.graph.MultiConnectorEdge


# Reproducer: DDE dropped the only order of a live map after the sum it read in a dead computation, so a later reset of the sum raced it (CloudSC zratio/zsinksum, ault csfuse 926937)
def test_a_live_map_stays_ordered_after_the_data_its_dead_part_read():
    """``s = x``; map B reads ``s`` into a dead ``d`` and writes a live ``y``; map C, ordered after B, resets ``s``.
    Removing B's dead read must keep C after the write of ``s``."""
    sdfg = dace.SDFG("dde_keeps_scope_order")
    sdfg.add_array("x", [8], dace.float64)
    sdfg.add_array("s", [8], dace.float64)
    sdfg.add_array("y", [8], dace.float64)
    sdfg.add_transient("d", [8], dace.float64)
    state = sdfg.add_state()
    x, s_written, s_reset = state.add_read("x"), state.add_access("s"), state.add_write("s")
    d, y = state.add_write("d"), state.add_write("y")
    a_entry, a_exit = state.add_map("a", {"i": "0:8"})
    copy = state.add_tasklet("copy", {"inp"}, {"out"}, "out = inp")
    state.add_memlet_path(x, a_entry, copy, dst_conn="inp", memlet=dace.Memlet("x[i]"))
    state.add_memlet_path(copy, a_exit, s_written, src_conn="out", memlet=dace.Memlet("s[i]"))
    b_entry, b_exit = state.add_map("b", {"i": "0:8"})
    dead = state.add_tasklet("dead", {"inp"}, {"out"}, "out = inp * 2.0")
    live = state.add_tasklet("live", {}, {"out"}, "out = 1.0")
    state.add_memlet_path(s_written, b_entry, dead, dst_conn="inp", memlet=dace.Memlet("s[i]"))
    state.add_memlet_path(dead, b_exit, d, src_conn="out", memlet=dace.Memlet("d[i]"))
    state.add_nedge(b_entry, live, dace.Memlet())
    state.add_memlet_path(live, b_exit, y, src_conn="out", memlet=dace.Memlet("y[i]"))
    c_entry, c_exit = state.add_map("c", {"i": "0:8"})
    reset = state.add_tasklet("reset", {}, {"out"}, "out = 0.0")
    state.add_nedge(b_exit, c_entry, dace.Memlet())
    state.add_nedge(c_entry, reset, dace.Memlet())
    state.add_memlet_path(reset, c_exit, s_reset, src_conn="out", memlet=dace.Memlet("s[i]"))
    sdfg.validate()

    FixedPointPipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    assert dead not in state.nodes() and d not in state.nodes()
    assert c_entry in state.nodes() and s_written in state.nodes()
    reached, stack = {s_written}, [s_written]
    while stack:
        for succ in state.successors(stack.pop()):
            if succ not in reached:
                reached.add(succ)
                stack.append(succ)
    assert c_entry in reached, "the reset of s lost its order after the write of s"


def test_a_live_body_ordered_after_a_dead_value_keeps_its_map():
    """Reproducer: CloudSC's ``zsinksum = 0`` fill sat in one map with the dead ``zmax``, reached from the entry only
    through an order edge out of ``zmax``. Every successor of the entry was dead, so the entry and the exit carrying
    the fill went, leaving the fill outside any map (wrong ``zsinksum`` in the fuse phase)."""
    sdfg = dace.SDFG("dde_live_body_after_dead_value")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    sdfg.add_transient("zmax", [1], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:4"})
    dead = state.add_tasklet("dead", {"a"}, {"o"}, "o = max(a, 1e-14)")
    state.add_memlet_path(state.add_read("A"), entry, dead, dst_conn="a", memlet=dace.Memlet("A[i]"))
    value = state.add_access("zmax")
    state.add_edge(dead, "o", value, None, dace.Memlet("zmax[0]"))
    fill = state.add_tasklet("fill", {}, {"o"}, "o = 0.0")
    state.add_nedge(value, fill, dace.Memlet())
    state.add_memlet_path(fill, exit_node, state.add_write("B"), src_conn="o", memlet=dace.Memlet("B[i]"))
    sdfg.validate()

    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})

    sdfg.validate()
    assert any(isinstance(n, nodes.MapEntry) for n in state.nodes())
    out = np.ones(4)
    sdfg(A=np.arange(4.0), B=out)
    assert np.all(out == 0.0)


def test_dde_keeps_data_written_through_live_view():
    """A transient that is not read again, written through a view by a nested SDFG that also reads it: the nested
    SDFG and the view stay, and so does the transient that the view writes to."""
    inner = dace.SDFG("increment")
    inner.add_array("x", [3, 4], dace.float64)
    inner.add_state().add_mapped_tasklet(
        "increment",
        dict(i="0:3", j="0:4"),
        dict(a=dace.Memlet("x[i, j]")),
        "b = a + 1",
        dict(b=dace.Memlet("x[i, j]")),
        external_edges=True,
    )

    sdfg = dace.SDFG("dde_live_view")
    sdfg.add_transient("buf", [12], dace.float64)
    sdfg.add_view("v", [3, 4], dace.float64)
    state = sdfg.add_state()
    nsdfg = state.add_nested_sdfg(inner, {"x"}, {"x"})
    view_in, view_out = state.add_access("v"), state.add_access("v")
    state.add_edge(state.add_read("buf"), None, view_in, "views", dace.Memlet("buf[0:12]"))
    state.add_edge(view_in, None, nsdfg, "x", dace.Memlet("v[0:3, 0:4]"))
    state.add_edge(nsdfg, "x", view_out, None, dace.Memlet("v[0:3, 0:4]"))
    written = state.add_write("buf")
    state.add_edge(view_out, "views", written, None, dace.Memlet("buf[0:12]"))
    sdfg.validate()

    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert written in state.nodes() and view_out in state.nodes()


def test_dde_keeps_a_fill_that_a_fold_starts_from_when_a_later_write_shares_its_node():
    """A ``Reduce`` without identity starts from its output. Its zero fill and the later result landed on one sink
    node, the fold wrote another one, and the fill was removed: every call added onto the last one's result."""
    sdfg = dace.SDFG("fill_then_fold")
    sdfg.add_array("data", [4], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_transient("total", [1], dace.float64)
    state = sdfg.add_state()

    fill = state.add_tasklet("fill", {}, {"o"}, "o = 0.0")
    result = state.add_write("total")
    state.add_edge(fill, "o", result, None, dace.Memlet("total[0]"))
    fold = state.add_reduce("lambda a, b: a + b", None, None)
    state.add_nedge(fill, fold, dace.Memlet())
    folded = state.add_access("total")
    state.add_edge(state.add_read("data"), None, fold, "_in", dace.Memlet("data[0:4]"))
    state.add_edge(fold, "_out", folded, None, dace.Memlet("total[0]"))
    mean = state.add_tasklet("mean", {"i"}, {"o"}, "o = i / 4")
    state.add_edge(folded, None, mean, "i", dace.Memlet("total[0]"))
    state.add_edge(mean, "o", result, None, dace.Memlet("total[0]"))
    export = state.add_tasklet("export", {"i"}, {"o"}, "o = i")
    state.add_edge(folded, None, export, "i", dace.Memlet("total[0]"))
    state.add_edge(export, "o", state.add_write("out"), None, dace.Memlet("out[0]"))
    # The sum leaves before the mean overwrites it
    state.add_nedge(export, mean, dace.Memlet())
    sdfg.validate()

    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})

    assert fill in state.nodes()
    program = sdfg.compile()
    values = np.arange(4.0)
    out = np.zeros(1)
    for _ in range(2):
        program(data=values, out=out)
        assert out[0] == values.sum()


@pytest.mark.parametrize("is_read", (False, True))
def test_dde_local_in_scope(is_read):
    """An empty memlet to the scope exit does not keep data alive, unless another node reads the data."""
    sdfg = dace.SDFG(f"dde_local_in_scope_{is_read}")
    sdfg.add_array("a", [20], dace.float64)
    sdfg.add_scalar("local", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("map", {"i": "0:20"})
    compute = state.add_tasklet("compute", {}, {"used", "unused"}, "used = i; unused = i + 1")
    local = state.add_access("local")
    state.add_nedge(entry, compute, dace.Memlet())
    state.add_edge(compute, "unused", local, None, dace.Memlet("local[0]"))
    state.add_nedge(local, exit_node, dace.Memlet())
    state.add_memlet_path(compute, exit_node, state.add_access("a"), src_conn="used", memlet=dace.Memlet("a[i]"))
    if is_read:
        sdfg.add_array("b", [20], dace.float64)
        read = state.add_tasklet("read", {"inp"}, {"out"}, "out = inp")
        state.add_nedge(entry, state.add_access("local"), dace.Memlet())
        other = next(node for node in state.data_nodes() if node.data == "local" and node is not local)
        state.add_edge(other, None, read, "inp", dace.Memlet("local[0]"))
        state.add_memlet_path(read, exit_node, state.add_access("b"), src_conn="out", memlet=dace.Memlet("b[i]"))
    sdfg.validate()

    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert (local in state.nodes()) == is_read
    assert ("unused" in compute.out_connectors) == is_read
    if not is_read:
        a = np.zeros(20)
        sdfg(a=a)
        assert np.array_equal(a, np.arange(20))


@dace.program
def flag_carried_into_a_map_condition(a: dace.float64[8], b: dace.float64[8, 4]):
    flag = 0.0
    for i in range(8):
        for j in dace.map[0:4]:
            if flag > 0:
                b[i, j] = 1.0
        flag = a[i]


@pytest.mark.parametrize("simplified", [False, True])
def test_dde_keeps_a_write_a_nested_condition_reads_through_the_symbol_mapping(simplified):
    sdfg = flag_carried_into_a_map_condition.to_sdfg(simplify=simplified)
    b = np.zeros((8, 4))
    sdfg(a=np.arange(8.0), b=b)
    assert np.array_equal(b[:, 0], [0, 0, 1, 1, 1, 1, 1, 1])


def test_access_sets_read_a_symbol_mapping_that_holds_strings():
    inner = dace.SDFG("inner")
    inner.add_symbol("flag", dace.float64)
    inner.add_state()
    sdfg = dace.SDFG("string_in_a_symbol_mapping")
    sdfg.add_scalar("flag", dace.float64)
    state = sdfg.add_state()
    nest = state.add_nested_sdfg(inner, {}, {}, {"flag": "flag"})
    nest.symbol_mapping["flag"] = "flag"  # as passes that add a symbol leave it
    assert AccessSets().apply_pass(sdfg, {})[state] == ({"flag"}, set())


if __name__ == "__main__":
    test_dse_simple()
    test_dse_unconditional()
    test_dse_edge_condition_with_integer_as_boolean_regression()
    test_dse_inside_loop()
    test_dse_inside_loop_conditional()
    test_dse_dead_branches_match_declared_type()
    test_dse_malformed_conditional_block()
    test_dse_malformed_conditional_block_in_region_names_its_own_region()
    test_dse_after_return()
    test_dse_after_break()
    test_dse_after_continue()
    test_dse_reachable_around_return()
    test_dse_keeps_the_arm_before_an_always_true_one()
    test_dde_simple()
    test_dde_libnode()
    test_dde_access_node_in_scope(False)
    test_dde_access_node_in_scope(True)
    test_dde_local_in_scope(False)
    test_dde_local_in_scope(True)
    test_dde_connectors()
    test_dde_scope_reconnect()
    test_dde_inout(False)
    test_dde_inout(True)
    test_dde_inout_two_states()
    test_dce()
    test_dce_callback()
    test_dce_callback_manual()
    test_dce_add_type_hint_of_variable(dace.float64)
    test_dce_add_type_hint_of_variable(dace.bool)
    test_dce_add_type_hint_of_variable(np.float64)
    test_dde_keeps_an_initializer_a_reduction_without_identity_folds_onto()
    test_dde_removes_an_initializer_a_reduction_with_identity_overwrites()
    test_prune_single_branch_conditional_block()
    test_dde_loop_condition()
    test_dde_keeps_an_initializer_the_second_write_does_not_cover()
    test_dde_removes_an_initializer_the_second_write_fully_covers()
    test_dde_removes_a_write_disjoint_from_the_only_read()
    test_dde_keeps_a_write_that_overlaps_the_read()
    test_dde_keeps_an_ordering_edge_whose_producer_is_live()
    test_dde_removes_a_dead_transient_whose_ordering_edge_ends_in_an_unused_global_sink()
    test_dde_keeps_a_copy_that_a_write_through_a_view_does_not_cover()
    test_dde_removes_a_copy_that_a_write_through_a_view_fully_covers()
    test_dde_keeps_a_loop_write_after_removing_a_dead_nested_sdfg()
    test_dde_keeps_a_nested_write_when_simplify_reapplies_it_per_nested_sdfg()
    test_dde_keeps_the_order_a_removed_copy_carried_between_a_read_and_an_overwrite()
    test_dde_orders_nothing_through_access_nodes_the_removal_leaves_unwritten_and_unread()
    test_two_inlined_branches_of_one_name_stay_distinct()
    test_dead_map_with_an_ordering_edge_out_goes_whole()
    test_a_tasklet_left_without_outputs_leaves_its_map()
    test_dde_annotations_name_only_imported_types()
    test_a_live_map_stays_ordered_after_the_data_its_dead_part_read()
    test_a_live_body_ordered_after_a_dead_value_keeps_its_map()
    test_dde_keeps_data_written_through_live_view()
    for simplified in (False, True):
        test_dde_keeps_a_write_a_nested_condition_reads_through_the_symbol_mapping(simplified)
    test_access_sets_read_a_symbol_mapping_that_holds_strings()
