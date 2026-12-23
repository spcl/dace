# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A copy of a block takes its own transients, never one something outside still reads."""

import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.loop_specialization import specialize_loop_under_condition


def loop_then_read(read: str) -> tuple[dace.SDFG, LoopRegion]:
    """A loop that leaves ``t`` behind, read after it as text: by a branch ``condition`` or an interstate ``edge``."""
    sdfg = dace.SDFG(f"loop_then_{read}_read")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", ["N"], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    loop = LoopRegion("rows", "i < N", "i", "i = 0", "i = i + 1", sdfg=sdfg)
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("keep_last", is_start_block=True)
    keep = body.add_tasklet("keep", {"v": None}, {"o": None}, "o = v")
    body.add_edge(body.add_read("a"), None, keep, "v", dace.Memlet("a[i]"))
    body.add_edge(keep, "o", body.add_write("t"), None, dace.Memlet("t[0]"))
    if read == "condition":
        after = ConditionalBlock("if_t")
        sdfg.add_node(after)
        sdfg.add_edge(loop, after, dace.InterstateEdge())
        branch = ControlFlowRegion("if_t_body", sdfg=sdfg)
        after.add_branch(CodeBlock("t > 0"), branch)
        branch.add_state("positive", is_start_block=True)
    else:
        sdfg.add_state_after(loop, "after", assignments={"last": "t"})
    return sdfg, loop


@pytest.mark.parametrize("read", ["condition", "edge"])
def test_a_scalar_read_as_text_after_the_loop_keeps_its_name_in_both_arms(read: str):
    sdfg, loop = loop_then_read(read)

    conditional = specialize_loop_under_condition(loop, "N > 1", lambda *_: None)

    written = [
        {
            node.data
            for block in branch.all_control_flow_blocks()
            if isinstance(block, dace.SDFGState)
            for node in block.data_nodes()
        }
        for _, branch in conditional.branches
    ]
    assert all("t" in names for names in written), written


if __name__ == "__main__":
    test_a_scalar_read_as_text_after_the_loop_keeps_its_name_in_both_arms("condition")
    test_a_scalar_read_as_text_after_the_loop_keeps_its_name_in_both_arms("edge")
