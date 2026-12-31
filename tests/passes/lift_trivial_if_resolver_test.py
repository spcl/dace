# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The guards of one graph share what is derived of it until a conditional is removed."""

from unittest import mock

import dace
from dace.properties import CodeBlock
from dace.sdfg.facts_analysis import FactsAnalysis
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.passes.lift_trivial_if import LiftTrivialIf


def guarded(conditions: list[str]) -> dace.SDFG:
    sdfg = dace.SDFG("guarded")
    sdfg.add_symbol("N", dace.int64)
    previous = sdfg.add_state(is_start_block=True)
    for k, condition in enumerate(conditions):
        block = ConditionalBlock(f"if{k}", sdfg=sdfg)
        body = ControlFlowRegion(f"body{k}", sdfg=sdfg)
        body.add_state(is_start_block=True)
        block.add_branch(CodeBlock(condition), body)
        sdfg.add_node(block)
        sdfg.add_edge(previous, block, dace.InterstateEdge())
        previous = block
    return sdfg


def derivations(count: int) -> int:
    sdfg = guarded(["N > 5"] * count)
    with mock.patch.object(
        FactsAnalysis, "outer_facts", autospec=True, side_effect=FactsAnalysis.outer_facts
    ) as walked:
        LiftTrivialIf().apply_pass(sdfg, {})
    return walked.call_count


def test_undecided_guards_derive_the_facts_of_their_graph_once():
    assert derivations(5) == 1


if __name__ == "__main__":
    test_undecided_guards_derive_the_facts_of_their_graph_once()
