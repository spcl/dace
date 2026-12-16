# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.

import pytest

import dace
from dace import symbolic
from dace.sdfg import nodes
from dace.transformation.interstate.multistate_inline import InlineMultistateSDFG
from dace.transformation.interstate.sdfg_nesting import InlineSDFG
from dace.transformation.passes.prune_symbols import RemoveUnusedSymbols


def _record_scale_assumption(sdfg):
    relation = symbolic.Relation(symbolic.RelationKind.LT, symbolic.symbol("s"), symbolic.symbol("N"))
    assert symbolic.ask(relation, sdfg.facts()) is symbolic.Truth.TRUE
    return relation


def _nested_with_assumption(state_count, entry_assignments):
    inner = dace.SDFG("inner")
    inner.add_symbol("s", dace.int64, scale=symbolic.Scale.SMALL)
    inner.add_symbol("N", dace.int64)
    _record_scale_assumption(inner)
    states = [inner.add_state(is_start_block=True)]
    states += [inner.add_state() for _ in range(state_count - 1)]
    for source, destination in zip(states, states[1:]):
        inner.add_edge(source, destination, dace.InterstateEdge(assignments=entry_assignments))

    outer = dace.SDFG("outer")
    outer.add_symbol("S", dace.int64)
    outer.add_symbol("M", dace.int64)
    if entry_assignments:
        outer.add_symbol("s", dace.int64)
    state = outer.add_state(is_start_block=True)
    nested = state.add_nested_sdfg(inner, {}, {}, symbol_mapping={"s": "S + 1", "N": "M"})
    return outer, nested


@pytest.mark.parametrize(
    "transform,state_count,entry_assignments",
    [(InlineSDFG, 1, {}), (InlineMultistateSDFG, 2, {"s": "s + 1"})],
)
def test_inlining_translates_and_retains_runtime_assumptions(transform, state_count, entry_assignments):
    outer, nested = _nested_with_assumption(state_count, entry_assignments)

    transform().apply_to(outer, nested_sdfg=nested)

    translated = symbolic.Relation(symbolic.RelationKind.LT, symbolic.pystr_to_symbolic("S + 1"), symbolic.symbol("M"))
    assert list(outer.symbol_repo.runtime_assumptions) == [translated]
    assert {"S", "M"} <= outer.symbols.keys()
    assert set(outer.arglist()) == {"S", "M"}
    assert not any(isinstance(node, nodes.NestedSDFG) for state in outer.states() for node in state.nodes())
    outer.validate()


def test_pruning_keeps_symbols_named_by_runtime_assumptions():
    sdfg = dace.SDFG("prune_runtime_assumptions")
    sdfg.add_symbol("s", dace.int64, scale=symbolic.Scale.SMALL)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_state(is_start_block=True)
    relation = _record_scale_assumption(sdfg)

    assert RemoveUnusedSymbols().apply_pass(sdfg, {}) is None
    assert set(sdfg.symbols) == {"s", "N"}
    assert list(sdfg.symbol_repo.runtime_assumptions) == [relation]
    sdfg.validate()


if __name__ == "__main__":
    test_inlining_translates_and_retains_runtime_assumptions(InlineSDFG, 1, {})
    test_inlining_translates_and_retains_runtime_assumptions(InlineMultistateSDFG, 2, {"s": "s + 1"})
    test_pruning_keeps_symbols_named_by_runtime_assumptions()
