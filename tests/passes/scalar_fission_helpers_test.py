# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The shared renaming helpers of ``scalar_fission``: the forward must-definition engine and its access views."""

import dace
from dace import subsets
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.scalar_fission import (
    Accesses,
    AccessIndex,
    MustDefinition,
    SubsetAccesses,
    subsets_cover,
)


def write(state, name, subset="0"):
    tasklet = state.add_tasklet("w", {}, {"o"}, "o = 1.0")
    state.add_edge(tasklet, "o", state.add_write(name), None, dace.Memlet(f"{name}[{subset}]"))


def read(state, name, subset="0", out="out"):
    tasklet = state.add_tasklet("r", {"i"}, {"o"}, "o = i")
    state.add_edge(state.add_read(name), None, tasklet, "i", dace.Memlet(f"{name}[{subset}]"))
    state.add_edge(tasklet, "o", state.add_write(out), None, dace.Memlet(f"{out}[0]"))


def loop_sdfg(name: str, shape=(1,)):
    sdfg = dace.SDFG(name)
    sdfg.add_array("t", shape, dace.float64, transient=True)
    sdfg.add_array("out", [1], dace.float64)
    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    return sdfg, loop


def exposed(sdfg, loop, accesses) -> bool:
    return MustDefinition(accesses, AccessIndex(sdfg)).exposed(loop)


def branch(cond_block: ConditionalBlock, condition: str | None, label: str):
    body = ControlFlowRegion(label)
    state = body.add_state(label + "_s", is_start_block=True)
    cond_block.add_branch(CodeBlock(condition) if condition else None, body)
    return state


def test_a_conditional_defines_only_when_every_branch_and_an_else_write():
    for with_else in (True, False):
        sdfg, loop = loop_sdfg(f"exhaustive_{with_else}")
        cond = ConditionalBlock("if")
        loop.add_node(cond, is_start_block=True)
        write(branch(cond, "i < 2", "then"), "t")
        if with_else:
            write(branch(cond, None, "else"), "t")
        after = loop.add_state("r")
        loop.add_edge(cond, after, dace.InterstateEdge())
        read(after, "t")
        assert exposed(sdfg, loop, Accesses("t")) is not with_else


def test_a_loop_that_may_run_zero_times_defines_nothing():
    for trips, defines in (("4", True), ("K", False)):
        sdfg, loop = loop_sdfg(f"producer_{trips}")
        sdfg.add_symbol("K", dace.int32)
        producer = LoopRegion("producer", f"j < {trips}", "j", "j = 0", "j = j + 1")
        loop.add_node(producer, is_start_block=True)
        write(producer.add_state("w", is_start_block=True), "t")
        after = loop.add_state("r")
        loop.add_edge(producer, after, dace.InterstateEdge())
        read(after, "t")
        assert exposed(sdfg, loop, SubsetAccesses("t", sdfg.facts())) is not defines


def test_adjacent_writes_together_cover_a_read():
    sdfg, loop = loop_sdfg("tiles", shape=(8,))
    first = loop.add_state("w", is_start_block=True)
    write(first, "t", "0:4")
    write(first, "t", "4:8")
    second = loop.add_state_after(first, "r")
    read(second, "t", "0:8")
    assert not exposed(sdfg, loop, SubsetAccesses("t", sdfg.facts()))
    whole = subsets.Range.from_string("0:8")
    assert subsets_cover([subsets.Range.from_string("0:4"), subsets.Range.from_string("4:8")], whole, sdfg.facts())
    assert not subsets_cover([subsets.Range.from_string("0:4"), subsets.Range.from_string("5:8")], whole, sdfg.facts())


def fill_then_read_sdfg(guarded: bool) -> tuple[dace.SDFG, LoopRegion]:
    """``for i: (for p in 0..P-1: [if p > 1:] t[p] = 1); for q in 0..P-1: out = t[q]``."""
    sdfg, loop = loop_sdfg("fill_then_read" + ("_guarded" if guarded else ""), shape=(8,))
    sdfg.add_symbol("P", dace.int64)
    fill = LoopRegion("fill", "p < P", "p", "p = 0", "p = p + 1")
    loop.add_node(fill, is_start_block=True)
    if guarded:
        cond = ConditionalBlock("only_some")
        fill.add_node(cond, is_start_block=True)
        branch = ControlFlowRegion("taken", sdfg=sdfg)
        cond.add_branch(CodeBlock("p > 1"), branch)
        write(branch.add_state("w", is_start_block=True), "t", "p")
    else:
        write(fill.add_state("w", is_start_block=True), "t", "p")
    use = LoopRegion("use", "q < P", "q", "q = 0", "q = q + 1")
    loop.add_node(use)
    loop.add_edge(fill, use, dace.InterstateEdge())
    read(use.add_state("r", is_start_block=True), "t", "q")
    return sdfg, loop


# Reproducer: QE init_us_2 fills its scratch sk in a loop over ig and reads it in another; a loop counted as defining
# nothing left sk exposed, so the atom loop kept it shared and stayed in order on its counter jkb
def test_a_counted_loop_defines_the_range_it_writes():
    sdfg, loop = fill_then_read_sdfg(guarded=False)
    assert not exposed(sdfg, loop, SubsetAccesses("t", sdfg.facts()))


def test_a_loop_writing_under_a_condition_defines_nothing():
    sdfg, loop = fill_then_read_sdfg(guarded=True)
    assert exposed(sdfg, loop, SubsetAccesses("t", sdfg.facts()))


if __name__ == "__main__":
    test_a_conditional_defines_only_when_every_branch_and_an_else_write()
    test_adjacent_writes_together_cover_a_read()
    test_a_counted_loop_defines_the_range_it_writes()
    test_a_loop_writing_under_a_condition_defines_nothing()
    test_a_loop_that_may_run_zero_times_defines_nothing()
