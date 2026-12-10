# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Which blocks make an SDFG's control flow unstructured."""

import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.passes.offloading.offload_to_accelerator import unstructured_control_flow


def branch_on_interstate_edges_sdfg() -> dace.SDFG:
    sdfg = dace.SDFG("branch_on_interstate_edges")
    sdfg.add_symbol("n", dace.int64)
    start = sdfg.add_state("start", is_start_block=True)
    guard = sdfg.add_state("guard")
    big, end = sdfg.add_state("big"), sdfg.add_state("end")
    sdfg.add_edge(start, guard, dace.InterstateEdge())
    sdfg.add_edge(guard, big, dace.InterstateEdge(condition="n > 0"))
    sdfg.add_edge(guard, end, dace.InterstateEdge(condition="n <= 0"))
    sdfg.add_edge(big, end, dace.InterstateEdge())
    return sdfg


def branch_in_a_conditional_block_sdfg() -> dace.SDFG:
    sdfg = dace.SDFG("branch_in_a_conditional_block")
    sdfg.add_symbol("n", dace.int64)
    start = sdfg.add_state("start", is_start_block=True)
    branch = ConditionalBlock("branch")
    sdfg.add_node(branch)
    body = ControlFlowRegion("big", sdfg=sdfg)
    body.add_state("big", is_start_block=True)
    branch.add_branch(CodeBlock("n > 0"), body)
    sdfg.add_edge(start, branch, dace.InterstateEdge())
    return sdfg


def one_conditional_edge_sdfg() -> dace.SDFG:
    sdfg = dace.SDFG("one_conditional_edge")
    sdfg.add_symbol("n", dace.int64)
    start = sdfg.add_state("start", is_start_block=True)
    sdfg.add_edge(start, sdfg.add_state("end"), dace.InterstateEdge(condition="n > 0"))
    return sdfg


CASES = [
    (branch_on_interstate_edges_sdfg, ["guard"]),
    (one_conditional_edge_sdfg, ["start"]),
    (branch_in_a_conditional_block_sdfg, []),
]


@pytest.mark.parametrize("build, unstructured", CASES)
def test_only_blocks_leaving_through_conditional_edges_are_unstructured(build, unstructured) -> None:
    assert [block.label for block in unstructured_control_flow(build())] == unstructured


if __name__ == "__main__":
    for build, unstructured in CASES:
        test_only_blocks_leaving_through_conditional_edges_are_unstructured(build, unstructured)
