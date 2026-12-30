# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The orders that proofs in a nested SDFG took from the scales are premises of the program, wherever the nest is."""

import pytest

import dace
from dace.codegen import premises
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion

k, N = dace.symbolic.symbol("k"), dace.symbolic.symbol("N")
ORDER = dace.symbolic.Relation(dace.symbolic.RelationKind.LT, k, N)


def host_with_nest(kind: str, declared: tuple[str, ...]) -> dace.SDFG:
    """An SDFG over ``declared`` with a nest that took ``k < N``, in a loop or a branch that may not run."""
    inner = dace.SDFG(f"{kind}_inner")
    inner.add_symbol("k", dace.int64)
    inner.add_symbol("N", dace.int64)
    inner.add_state(is_start_block=True)
    inner.symbol_repo.runtime_premises.add(ORDER)
    host = dace.SDFG(f"reach_{kind}")
    for name in declared:
        host.add_symbol(name, dace.int64)
    if kind == "loop":
        region = LoopRegion("maybe_zero", "i < N", "i", "i = 0", "i = i + 1")
        host.add_node(region, is_start_block=True)
    else:
        block = ConditionalBlock("cond")
        host.add_node(block, is_start_block=True)
        region = ControlFlowRegion("branch", sdfg=host)
        block.add_branch(dace.properties.CodeBlock("N > 0"), region)
    region.add_state("body", is_start_block=True).add_nested_sdfg(inner, {}, {}, symbol_mapping={"k": "k", "N": "N"})
    return host


@pytest.mark.parametrize("kind", ["loop", "branch"])
def test_a_scale_order_is_a_premise_wherever_the_nest_runs(kind: str):
    assert premises.program_premises(host_with_nest(kind, ("k", "N"))) == [ORDER]


def test_an_order_over_a_symbol_the_program_does_not_take_raises():
    host = host_with_nest("branch", ("k", "N"))
    before = host.add_state("before")
    host.add_edge(before, host.start_block, dace.InterstateEdge(assignments={"k": "3"}))
    with pytest.raises(ValueError, match="does not take the symbols of its premise k < N"):
        premises.program_premises(host)


if __name__ == "__main__":
    test_a_scale_order_is_a_premise_wherever_the_nest_runs("loop")
    test_a_scale_order_is_a_premise_wherever_the_nest_runs("branch")
    test_an_order_over_a_symbol_the_program_does_not_take_raises()
