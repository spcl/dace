# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``DISJOINT_SEGMENTS``: a block loop ``out[offs[b] : offs[b] + W] += x[b]`` owns its segment when the segments of
``offs`` do not overlap. Declared, the fact makes the loop an owner-computes map; undeclared, the loop is versioned on
an entry check of the fact; built in the program as a cumulative sum, the table proves the fact itself."""

import numpy as np
import pytest

import dace
from dace import PremiseKind as P
from dace import symbolic
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SymbolResolver
from dace.transformation.passes.analysis import array_facts
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.loop_specialization import specialize_loop_under_condition
from dace.transformation.passes.parallelization.contracts.versioning import VersionUnderDisjointPremises
from dace.transformation.passes.parallelization.parallelize_loops import ParallelizeLoops
from tests.helpers.premises import stored_facts

N = dace.symbol("N", positive=True)
W = dace.symbol("W", positive=True)


def segment_update(offs: dace.int64[N], x: dace.float64[N, W], out: dace.float64[N * W + 8]):
    for b in range(N):
        first = offs[b]
        out[first : first + W] += x[b]


def built_update(x: dace.float64[N, W], out: dace.float64[N * W]):
    offs = np.zeros((N,), dtype=np.int64)
    pos = 0
    for b in range(N):
        offs[b] = pos
        pos = pos + W
    for b in range(N):
        first = offs[b]
        out[first : first + W] += x[b]


def reference(offs: np.ndarray, x: np.ndarray, size: int) -> np.ndarray:
    out = np.zeros(size)
    for b, first in enumerate(offs):
        out[first : first + x.shape[1]] += x[b]
    return out


def wcr_writes(region: ControlFlowRegion) -> list[dace.Memlet]:
    return [
        e.data
        for e, unused in region.all_edges_recursive()
        if isinstance(e.data, dace.Memlet) and e.data.wcr is not None and e.data.data == "out"
    ]


def conditionals(sdfg: dace.SDFG) -> list[ConditionalBlock]:
    return [b for b, unused in sdfg.all_nodes_recursive() if isinstance(b, ConditionalBlock)]


# Reproducer: DISJOINT_SEGMENTS fact validation and its width round trip (lavamd box_offsets, scifix-segments)
def test_disjoint_segments_needs_a_vector_and_serializes_its_width():
    sdfg = dace.program(segment_update).to_sdfg(simplify=False)
    fact = symbolic.disjoint_segments(0, N - 1, W)
    with pytest.raises(symbolic.InconsistentPremisesError, match="one-dimensional"):
        sdfg.add_premise("x", P.DISJOINT_SEGMENTS(width="W"))
    sdfg.add_premise("offs", P.DISJOINT_SEGMENTS(width="W"))
    loaded = dace.SDFG.from_json(sdfg.to_json())
    assert loaded.premises("offs") == (fact,)
    assert fact.text("offs") == "offs starts ascending disjoint segments of width W on [0, N - 1]"


# Reproducer: guard emission, one O(n) overlap count, then owner-computes or atomic arm (lavamd nofacts)
def test_an_undeclared_segment_update_is_versioned_on_one_entry_check():
    sdfg = dace.program(segment_update).to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    checks = [
        n for n, unused in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry) and "overlaps" in n.label
    ]
    (conditional,) = conditionals(sdfg)
    assert len(checks) == 1 and not [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]
    owner, fallback = (branch for unused, branch in conditional.branches)
    # The caller declared nothing: what the owner arm assumes of ``offs``, the check established
    segments = [fact for fact in stored_facts(sdfg) if fact.kind is symbolic.FactKind.ORDER]
    assert segments and {fact.source for fact in segments} == {symbolic.PremiseSource.CHECKED}
    # Overlapping segments still map, with atomic updates
    assert not wcr_writes(owner) and wcr_writes(fallback)
    rng = np.random.default_rng(0)
    x = rng.random((4, 3))
    for offs in (np.array([0, 3, 7, 10]), np.array([0, 1, 2, 3])):
        out = np.zeros(4 * 3 + 8)
        sdfg(offs=offs, x=x, out=out, N=4, W=3)
        assert np.allclose(out, reference(offs, x, out.size))


# Reproducer: schedule choice, declared segments revert the block WCR to owner-computes (lavamd facts, scifix-segments)
def test_declared_disjoint_segments_make_the_block_loop_owner_computes():
    premises = {"offs": [P.DISJOINT_SEGMENTS(width=W)]}
    sdfg = dace.program(premises=premises)(segment_update).to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    assert not wcr_writes(sdfg) and not conditionals(sdfg)
    assert not [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]
    offs = np.array([0, 3, 7, 10])
    x = np.random.default_rng(1).random((4, 3))
    out = np.zeros(4 * 3 + 8)
    sdfg(offs=offs, x=x, out=out, N=4, W=3)
    assert np.allclose(out, reference(offs, x, out.size))


# Reproducer: the pass versioned a loop on segments the program declares
def test_declared_segments_get_no_entry_check():
    premises = {"offs": [P.DISJOINT_SEGMENTS(width=W)]}
    sdfg = dace.program(premises=premises)(segment_update).to_sdfg(simplify=True)
    assert VersionUnderDisjointPremises().apply_pass(sdfg, {}) is None and not conditionals(sdfg)


# Reproducer: a lifted running sum, ``offs[b] = 3 * b + pos`` with ``pos`` a scalar 0, gave no segments
def test_a_cumulative_table_starting_at_a_scalar_constant_proves_its_segments():
    for known in (True, False):
        sdfg = dace.SDFG("scalar_start")
        sdfg.add_symbol("N", dace.int64)
        sdfg.add_array("out", [N], dace.int64)
        sdfg.add_transient("offs", [N], dace.int64)
        sdfg.add_scalar("pos", dace.int64, transient=True)
        first = sdfg.add_state("first", is_start_block=True)
        inputs = {} if known else {"p": dace.Memlet("out[0]")}
        begin = first.add_tasklet("begin", dict.fromkeys(inputs), {"o"}, "o = 0" if known else "o = p")
        for conn, memlet in inputs.items():
            first.add_edge(first.add_read("out"), None, begin, conn, memlet)
        first.add_edge(begin, "o", first.add_write("pos"), None, dace.Memlet("pos[0]"))
        table = sdfg.add_state_after(first, "table")
        reads, writes = {"p": dace.Memlet("pos[0]")}, {"o": dace.Memlet("offs[b]")}
        table.add_mapped_tasklet("table", {"b": "0:N"}, reads, "o = 3 * b + p", writes, external_edges=True)
        fact = array_facts.segments_fact([table, first], "offs", sdfg.arrays["offs"])
        assert (None if fact is None else str(fact.width)) == ("3" if known else None)


# Reproducer: in-program cumulative offset table proves its segments, no guard (mg_vcycle offs, scifix-segments)
def test_an_in_program_cumulative_table_proves_its_segments():
    sdfg = dace.program(built_update).to_sdfg(simplify=True)
    consumer = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)][-1]
    segments = [
        f
        for f in array_facts.facts_at(sdfg, consumer, ["offs"])
        if f.kind is array_facts.FactKind.ORDER and f.width != 0
    ]
    assert [(str(f.lo), str(f.hi), str(f.width)) for f in segments] == [("0", "N - 1", "W")]
    ParallelizeLoops().apply_pass(sdfg, {})
    # The loop that fills the table is parallel too, since its running offset has a closed form (i * W)
    assert not [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]
    canonical = dace.program(built_update).to_sdfg(simplify=True)
    canonicalize(canonical, target="cpu")
    assert not conditionals(canonical)
    x = np.random.default_rng(2).random((4, 3))
    out = np.zeros(4 * 3)
    canonical(x=x, out=out, N=4, W=3)
    assert np.allclose(out, reference(np.arange(4) * 3, x, out.size))


# Reproducer (22-D): a CHECKED claim lives inside its fast arm only, so a nest versioned twice on the same
# claim tests it once (one ConditionalBlock): nested lookups inside the arm find the claim established.
def test_a_loop_nest_versioned_twice_on_the_same_claim_tests_it_once():
    sdfg = dace.program(segment_update).to_sdfg(simplify=True)
    assert VersionUnderDisjointPremises().apply_pass(sdfg, {}) == 1
    (conditional,) = conditionals(sdfg)
    fast, fallback = (branch for unused, branch in conditional.branches)
    fast_facts = SymbolResolver().data_facts_at(next(iter(fast.all_control_flow_blocks())), "offs")
    assert len(fast_facts) == 1 and fast_facts[0].kind is symbolic.FactKind.ORDER
    assert fast_facts[0].source is symbolic.PremiseSource.CHECKED
    assert not SymbolResolver().data_facts_at(next(iter(fallback.all_control_flow_blocks())), "offs")
    # The scoped CHECKED claim survives a JSON round trip (the region owner serializes).
    loaded = dace.SDFG.from_json(sdfg.to_json())
    (loaded_conditional,) = conditionals(loaded)
    loaded_fast = loaded_conditional.branches[0][1]
    loaded_facts = SymbolResolver().data_facts_at(next(iter(loaded_fast.all_control_flow_blocks())), "offs")
    assert len(loaded_facts) == 1 and loaded_facts[0].kind is symbolic.FactKind.ORDER
    assert loaded_facts[0].source is symbolic.PremiseSource.CHECKED
    assert loaded_facts[0] == fast_facts[0]

    @dace.program
    def nest(A: dace.float64[10], B: dace.float64[10]):
        for i in range(10):
            for j in range(10):
                A[i] += B[j]

    nested = nest.to_sdfg(simplify=True)
    outer = next(r for r in nested.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable == "i")
    fact = symbolic.disjoint_segments(0, 9, 1)
    specialize_loop_under_condition(outer, "1 == 1", lambda *unused: None, nested, premise=("B", fact))
    (only,) = conditionals(nested)
    fast_arm = only.branches[0][1]
    for block in fast_arm.all_control_flow_blocks():
        seen = SymbolResolver().data_facts_at(block, "B")
        assert any(f.kind is symbolic.FactKind.ORDER for f in seen)
        assert all(f.source is symbolic.PremiseSource.CHECKED for f in seen if f.kind is symbolic.FactKind.ORDER)
    slow_arm = only.branches[1][1]
    for block in slow_arm.all_control_flow_blocks():
        assert not SymbolResolver().data_facts_at(block, "B")
    # No second test was needed: the single conditional above is the only one.
    assert len(conditionals(nested)) == 1
    loaded_nested = dace.SDFG.from_json(nested.to_json())
    (loaded_only,) = conditionals(loaded_nested)
    loaded_fast_arm = loaded_only.branches[0][1]
    for block in loaded_fast_arm.all_control_flow_blocks():
        seen = SymbolResolver().data_facts_at(block, "B")
        assert any(f.kind is symbolic.FactKind.ORDER and f.source is symbolic.PremiseSource.CHECKED for f in seen)


def segments_from_a_base() -> dace.SDFG:
    """``fv[off[l] + base : off[l] + base + W] = x[l]`` over ``l``, with ``base`` a scalar argument."""
    sdfg = dace.SDFG("segments_from_a_base")
    for name in ("N", "M", "W", "first"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_scalar("base", dace.int64)
    sdfg.add_array("off", ["N"], dace.int64)
    sdfg.add_array("x", ["N"], dace.float64)
    sdfg.add_array("fv", ["M"], dace.float64)
    loop = LoopRegion("segments", "l < N", "l", "l = 0", "l = l + 1")
    sdfg.add_node(loop, is_start_block=True)
    head, body = loop.add_state("head", is_start_block=True), loop.add_state("body")
    loop.add_edge(head, body, dace.InterstateEdge(assignments={"first": "off[l] + base"}))
    store = dace.Memlet("fv[first + k]")
    body.add_mapped_tasklet(
        "store", {"k": "0:W"}, {"a": dace.Memlet("x[l]")}, "b = a", {"b": store}, external_edges=True
    )
    return sdfg


# Reproducer: QE init_us_2_acc, whose proven atom loop got a second check, on segments of width jkb + nhnt
def test_a_loop_its_facts_already_prove_gets_no_check():
    sdfg = segments_from_a_base()
    sdfg.add_premise("off", P.DISJOINT_SEGMENTS(width="W"))
    assert VersionUnderDisjointPremises().apply_pass(sdfg, {}) is None
    assert not conditionals(sdfg)


def test_a_segment_width_that_reads_a_scalar_states_no_fact():
    sdfg = segments_from_a_base()
    (loop,) = (r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion))
    assert array_facts.segment_hypotheses(sdfg, loop, "fv") == []


if __name__ == "__main__":
    test_declared_segments_get_no_entry_check()
    test_a_cumulative_table_starting_at_a_scalar_constant_proves_its_segments()
    test_disjoint_segments_needs_a_vector_and_serializes_its_width()
    test_an_undeclared_segment_update_is_versioned_on_one_entry_check()
    test_declared_disjoint_segments_make_the_block_loop_owner_computes()
    test_an_in_program_cumulative_table_proves_its_segments()
    test_a_loop_nest_versioned_twice_on_the_same_claim_tests_it_once()
    test_a_loop_its_facts_already_prove_gets_no_check()
    test_a_segment_width_that_reads_a_scalar_states_no_fact()
