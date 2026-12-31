# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for folding nested-SDFG symbol mappings."""

import pytest

import dace
from dace.sdfg import dealias


@pytest.mark.parametrize("registered", [True, False])
@pytest.mark.parametrize("assumption", ["positive", "nonnegative"])
def test_fold_symbol_mapping_preserves_assumptions(assumption, registered):
    """Folded symbols retain the assumptions of the parent symbols they replace."""
    parent = dace.SDFG("parent")
    if registered:
        parent.add_symbol("N", dace.int64)
    n = dace.symbol("N", dace.int64, **{assumption: True})
    parent.add_array("A", [n], dace.float64, strides=[n])
    state = parent.add_state()

    nested = dace.SDFG("nested")
    nested.add_symbol("inner_N", dace.int64)
    inner_n = dace.symbol("inner_N", dace.int64)
    nested.add_array("B", [inner_n], dace.float64, strides=[inner_n])
    nested.add_state()
    node = state.add_nested_sdfg(nested, set(), set(), {"inner_N": n})

    assert dealias.fold_symbol_mapping(nested) == {"inner_N": "N"}
    assert nested.arrays["B"].shape[0] == n
    assert nested.arrays["B"].strides[0] == n
    assert node.symbol_mapping["N"] == n


def folded_symbol_with_parent_fact(reassigned: bool) -> dace.SDFG:
    """The nested SDFG of ``inner_N -> N`` after folding, where the parent declares ``N`` positive."""
    parent = dace.SDFG("parent")
    parent.add_symbol("N", dace.int64, predicates=frozenset({dace.symbolic.Predicate.POSITIVE}))
    parent.add_array("A", ["N"], dace.float64)
    before, state = parent.add_state(is_start_block=True), parent.add_state()
    parent.add_edge(before, state, dace.InterstateEdge(assignments={"N": "N - 1"} if reassigned else {}))
    nested = dace.SDFG("nested")
    nested.add_symbol("inner_N", dace.int64)
    nested.add_array("B", ["inner_N"], dace.float64)
    nested.add_state()
    state.add_nested_sdfg(nested, set(), set(), {"inner_N": "N"})
    assert dealias.fold_symbol_mapping(nested) == {"inner_N": "N"}
    return nested


def test_fold_symbol_mapping_keeps_the_parents_facts():
    """The folded symbol carries the sign the parent declares for it."""
    nested = folded_symbol_with_parent_fact(reassigned=False)
    assert dace.symbolic.provably_positive(dace.symbol("N"), nested.start_block.facts_at())


def test_fold_symbol_mapping_drops_facts_of_a_reassigned_symbol():
    """The parent's fact holds for the value on entry, not for the one an interstate edge assigns before the call."""
    nested = folded_symbol_with_parent_fact(reassigned=True)
    assert not dace.symbolic.provably_positive(dace.symbol("N"), nested.start_block.facts_at())


def test_fold_symbol_mapping_does_not_create_spurious_view():
    """Equivalent connectors are adopted without a view when parent symbols have assumptions."""
    parent = dace.SDFG("parent")
    parent.add_symbol("N", dace.int64)
    n = dace.symbol("N", dace.int64, positive=True)
    parent.add_array("A", [n, n], dace.float64, strides=[n, 1])
    state = parent.add_state()

    nested = dace.SDFG("nested")
    nested.add_symbol("inner_N", dace.int64)
    inner_n = dace.symbol("inner_N", dace.int64)
    nested.add_array("B", [inner_n, inner_n], dace.float64, strides=[inner_n, 1])
    nested_state = nested.add_state()
    read = nested_state.add_read("B")
    tasklet = nested_state.add_tasklet("use", {"value"}, set(), "")
    nested_state.add_edge(read, None, tasklet, "value", dace.Memlet("B[0, 0]"))

    node = state.add_nested_sdfg(nested, {"B"}, set(), {"inner_N": n})
    state.add_edge(state.add_read("A"), None, node, "B", dace.Memlet.from_array("A", parent.arrays["A"]))

    node.integrate_into_parent()

    assert not isinstance(nested.arrays["B"], dace.data.ArrayView)
    assert nested.arrays["B"].is_equivalent(parent.arrays["A"])
    parent.validate()


if __name__ == "__main__":
    for registered in [True, False]:
        test_fold_symbol_mapping_preserves_assumptions("positive", registered)
        test_fold_symbol_mapping_preserves_assumptions("nonnegative", registered)
    test_fold_symbol_mapping_keeps_the_parents_facts()
    test_fold_symbol_mapping_drops_facts_of_a_reassigned_symbol()
    test_fold_symbol_mapping_does_not_create_spurious_view()
