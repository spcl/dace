# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A branch or loop condition reads only names its SDFG defines."""

import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion


def branch_on(condition: str) -> dace.SDFG:
    sdfg = dace.SDFG("branch_on")
    sdfg.add_array("flags", [4], dace.int64)
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_constant("limit", 3)
    sdfg.add_symbol("count", dace.int64)
    first = sdfg.add_state(is_start_block=True)
    loop = LoopRegion("loop", "i < n", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(first, loop, dace.InterstateEdge(assignments={"count": "flags[0]"}))
    block = ConditionalBlock("dispatch")
    loop.add_node(block, is_start_block=True)
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    arm.add_state()
    block.add_branch(CodeBlock(condition), arm)
    return sdfg


@pytest.mark.parametrize("condition", ["flags[i] > n", "count > limit", "i > 0 and n > 1"])
def test_a_condition_on_defined_names_is_valid(condition: str):
    branch_on(condition).validate()


def test_a_branch_condition_on_an_undefined_name_is_refused():
    with pytest.raises(dace.sdfg.InvalidSDFGError, match=r"\"dispatch\" reads \['lost'\]"):
        branch_on("(count + lost) > 0").validate()


def test_a_loop_condition_on_an_undefined_name_is_refused():
    sdfg = branch_on("count > 0")
    loop = next(r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion))
    loop.loop_condition = CodeBlock("i < lost")
    with pytest.raises(dace.sdfg.InvalidSDFGError, match=r"\"loop\" reads \['lost'\]"):
        sdfg.validate()
