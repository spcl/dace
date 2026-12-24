# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Adding a statement to a large program asks for no analysis of all that is there already."""

from unittest import mock

import pytest

import dace
from dace import symbolic
from dace.frontend.python.replacements.utils import extents_need_facts
from dace.sdfg import utils as sdutil
from dace.sdfg.facts_analysis import FactsAnalysis
from dace.sdfg.propagation import propagate_memlet
from dace.sdfg.state import SDFGState, SymbolResolver
from dace.transformation.interstate import InlineSDFG, loop_fusion
from dace.transformation.passes.canonicalize.split_local_transients import SplitLocalTransients


@dace.program
def four_vector_statements(a: dace.float64[3], b: dace.float64[3], out: dace.float64[3]):
    c = a * 2.0
    d = c + b
    e = d - a
    out[:] = e * b


def test_statements_over_constant_extents_derive_no_facts():
    derive = FactsAnalysis.derive_facts
    with mock.patch.object(FactsAnalysis, "derive_facts", autospec=True, side_effect=derive) as derived:
        four_vector_statements.to_sdfg(simplify=False)
    assert derived.call_count == 0


def test_a_broadcast_over_a_plain_symbol_needs_no_facts():
    """No sign makes ``N`` one, while a relation or a proven value may."""
    sdfg = dace.SDFG("broadcast")
    sdfg.add_symbol("N", dace.int64, predicates={symbolic.Predicate.POSITIVE})
    sdfg.add_symbol("M", dace.int64)
    n, m = dace.symbol("N", dace.int64), dace.symbol("M", dace.int64)
    assert not extents_need_facts([n], [1], sdfg)
    assert not extents_need_facts([1, n], [n, n], sdfg)
    assert extents_need_facts([n], [m], sdfg)
    assert extents_need_facts([n + 1], [1], sdfg)
    assert extents_need_facts([n], [1], sdfg, {n: m + 1})
    sdfg.symbol_repo.params.relations.add(symbolic.Relation(symbolic.RelationKind.LE, m, n))
    assert extents_need_facts([m], [1], sdfg)


def test_an_unchanged_shape_is_compared_by_identity():
    n = dace.symbol("N", dace.int64)
    desc = dace.data.Array(dace.float64, [n])
    assert desc.scaled_symbols() == {"N"}
    desc._scaled_symbols = ((dace.symbol("N", dace.int64),), desc._scaled_symbols[1])
    desc.scaled_symbols()
    assert desc._scaled_symbols[0][0] is desc.shape[0]


@pytest.mark.parametrize("subset", ["i, j", "i + 1, 3 - j", "2*i, 0", "i, 0:4", "i*i, j"])
def test_a_constant_map_propagates_as_with_every_fact(subset):
    sdfg = dace.SDFG("constant_map")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [20, 20], dace.float64)
    sdfg.add_array("B", ["N"], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:4", "j": "0:3"})
    memlet = dace.Memlet(f"A[{subset}]")
    alone = propagate_memlet(state, memlet, entry, False)
    resolved = propagate_memlet(state, memlet, entry, False, defined_variables=set(), symbols=SymbolResolver())
    assert (alone.subset, alone.volume, alone.dynamic) == (resolved.subset, resolved.volume, resolved.dynamic)


@dace.program
def loops_that_must_stay_apart(a: dace.float64[20], b: dace.float64[20]):
    for i in range(19):
        a[i] = b[i] + a[i]
    for i in range(19):
        b[i] = a[i + 1]


def test_loops_that_may_not_fuse_are_not_tested_for_parallelism():
    sdfg = loops_that_must_stay_apart.to_sdfg(simplify=True)
    probe = loop_fusion.loop_parallelizes
    with mock.patch.object(loop_fusion, "loop_parallelizes", autospec=True, side_effect=probe) as probed:
        assert not sdfg.apply_transformations_repeated(loop_fusion.LoopFusion)
    assert probed.call_count == 0


def test_the_transient_split_reads_each_state_once():
    """Which states use a container is collected once, however many containers there are."""
    sdfg = dace.SDFG("many_transients")
    states = [sdfg.add_state(f"s{i}", is_start_block=i == 0) for i in range(6)]
    for before, after in zip(states, states[1:]):
        sdfg.add_edge(before, after, dace.InterstateEdge())
    for i, state in enumerate(states):
        sdfg.add_transient(f"t{i}", [4], dace.float64)
        state.add_mapped_tasklet(
            "fill", {"k": "0:4"}, {}, "o = 1.0", {"o": dace.Memlet(f"t{i}[k]")}, external_edges=True
        )
    listed = SDFGState.data_nodes
    with mock.patch.object(SDFGState, "data_nodes", autospec=True, side_effect=listed) as walked:
        SplitLocalTransients().split(sdfg)
    assert walked.call_count == len(states)


def test_an_inlining_that_names_nothing_reads_no_connectors():
    sdfg, nested = dace.SDFG("caller"), dace.SDFG("callee")
    for owner in (sdfg, nested):
        owner.add_array("A", [4], dace.float64)
    inner = nested.add_state()
    inner.add_edge(inner.add_tasklet("t", {}, {"o"}, "o = 1"), "o", inner.add_write("A"), None, dace.Memlet("A[0]"))
    state = sdfg.add_state()
    node = state.add_nested_sdfg(nested, set(), {"A"})
    state.add_edge(node, "A", state.add_write("A"), None, dace.Memlet("A[0:4]"))
    collect = sdutil.UsedNamesAndConnectors.connectors.func
    with mock.patch.object(
        sdutil.UsedNamesAndConnectors, "connectors", property(mock.Mock(side_effect=collect))
    ) as collected:
        InlineSDFG.apply_to(sdfg, nested_sdfg=node)
    assert collected.fget.call_count == 0
    sdfg.validate()
    assert not any(isinstance(n, dace.nodes.NestedSDFG) for n in state.nodes())


if __name__ == "__main__":
    test_an_inlining_that_names_nothing_reads_no_connectors()
    test_the_transient_split_reads_each_state_once()
    test_statements_over_constant_extents_derive_no_facts()
    test_a_broadcast_over_a_plain_symbol_needs_no_facts()
    test_an_unchanged_shape_is_compared_by_identity()
    for case in ("i, j", "i + 1, 3 - j", "2*i, 0", "i, 0:4", "i*i, j"):
        test_a_constant_map_propagates_as_with_every_fact(case)
    test_loops_that_may_not_fuse_are_not_tested_for_parallelism()
