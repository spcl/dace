# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A deep copy of a fissioned SDFG keeps its nested parents on the live tree.

A transformation history entry holds the properties and the match of what was applied, by number. One that held graph
objects, its own or those an analysis of its keeps, would name some that a later pass took out of the graph. Copying it
then copied a graph whose nested SDFGs live elsewhere by now, which the deep-copy repair announces with a warning.
"""

import copy
import gc
import warnings
import weakref

import dace
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import SymbolResolver
from dace.transformation.dataflow import MapExpansion
from dace.transformation.interstate import InlineSDFG, SubgraphFission
from dace.transformation.passes.canonicalize.pipeline import StructuralCleanup

N = dace.symbol("N")


@dace.program
def long_body(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in dace.map[0:N]:
        t = a[i] * 2.0
        for k in range(3):
            t = t + a[i]
        b[i] = t
        c[i] = b[i] + t


def fissioned_and_cleaned() -> dace.SDFG:
    """The map body split at its first block, then the states fused back as a move's cleanup does."""
    sdfg = long_body.to_sdfg(simplify=True)
    ((state, entry),) = [(s, n) for s in sdfg.states() for n in s.nodes() if isinstance(n, nodes.MapEntry)]
    (body,) = {edge.dst for edge in state.out_edges(entry)}
    cut = list(sdutil.dfs_topological_sort(body.sdfg))[0]
    assert sdfg.apply_transformations(SubgraphFission, options={"cut": cut.label}) == 1
    StructuralCleanup().apply_pass(sdfg, {})
    sdfg.validate()
    return sdfg


def assert_homed(sdfg: dace.SDFG) -> None:
    """Every nested SDFG directly under ``sdfg`` names that SDFG, its own state and its own wrapping node."""
    states = list(sdfg.states())
    found = [n for state in states for n in state.nodes() if isinstance(n, nodes.NestedSDFG)]
    assert len(found) == 2, [n.label for n in found]
    for node in found:
        assert node.sdfg.parent_sdfg is sdfg, node.label
        assert node.sdfg.parent_nsdfg_node is node, node.label
        assert node.sdfg.parent in states, node.label


def without_guids(value: object) -> object:
    """An SDFG JSON without the identity fields a copy draws anew."""
    if isinstance(value, dict):
        return {key: without_guids(item) for key, item in value.items() if key != "guid"}
    if isinstance(value, list):
        return [without_guids(item) for item in value]
    return value


# Reproducer: SubgraphFission + StructuralCleanup left a nested SDFG's parent on a removed state in the deep copy,
# which FixNestedSDFGReferences repaired with "Fixed 1 nested SDFG parent references during deep copy" (Tactics 9)
def test_deep_copy_of_a_fissioned_sdfg_needs_no_parent_repair():
    """The live copy's nested parents stay on the live tree, so no repair warning fires and the copy validates."""
    sdfg = fissioned_and_cleaned()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cloned = copy.deepcopy(sdfg)

    messages = [str(w.message) for w in caught]
    assert not [m for m in messages if "nested SDFG parent references" in m], messages
    assert_homed(cloned)
    cloned.validate()
    assert without_guids(cloned.to_json()) == without_guids(sdfg.to_json())


def nest(state: dace.SDFGState, body: dace.SDFG) -> nodes.NestedSDFG:
    """``body``, which fills ``out``, as a nested SDFG of ``state`` writing the container ``out``."""
    node = state.add_nested_sdfg(body, {}, {"out"})
    state.add_edge(node, "out", state.add_write("out"), None, dace.Memlet("out[0]"))
    return node


def with_out(name: str) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    sdfg.add_array("out", [1], dace.float64)
    return sdfg


# Reproducer: ExpandLoweredMaps shares one resolver between its expansions, and each entry of the history kept it. The
# deep copy of the canonicalized CloudSC then warned (Tactics, three jobs, since e2bbfa9591)
def test_the_history_keeps_no_analysis_of_what_was_applied():
    """The resolver of an expansion knows a loop body that is inlined later: no copy follows it, and it is freed."""
    sdfg = with_out("expanded")
    sdfg.add_array("a", [4, 4], dace.float64)
    state = sdfg.add_state()
    _, entry, _ = state.add_mapped_tasklet(
        "fill", {"i": "0:4", "j": "0:4"}, {}, "o = 1.0", {"o": dace.Memlet("a[i, j]")}, external_edges=True
    )
    body = with_out("loop_body")
    work = body.add_state("work")
    inner = nest(work, with_out("inner"))
    taken_out = nest(sdfg.add_state_after(state, "loop"), body)

    symbols = SymbolResolver()
    symbols.facts_at(work)
    expansion = MapExpansion()
    expansion.symbols = symbols
    expansion.setup_match(sdfg, sdfg.cfg_id, state.block_id, {MapExpansion.map_entry: state.node_id(entry)}, 0)
    expansion.apply_pattern()
    # As inlining does: the content of the body moves to the caller, the body is left
    taken_out.sdfg.parent = taken_out.sdfg.parent_sdfg = taken_out.sdfg.parent_nsdfg_node = None
    state_of_inner = sdfg.add_state("inlined")
    state_of_inner.add_node(inner)
    sdfg.remove_node(next(block for block in sdfg.nodes() if block.label == "loop"))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cloned = copy.deepcopy(sdfg)
    assert not [w for w in caught if "nested SDFG parent references" in str(w.message)]

    for (applied,) in (sdfg.transformation_hist, cloned.transformation_hist):
        assert type(applied) is MapExpansion and list(applied.subgraph.values()) == [0]
        assert applied.to_json() == expansion.to_json()
    resolver = weakref.ref(symbols)
    del symbols, expansion
    gc.collect()
    assert resolver() is None


# Reproducer: an entry kept the matched node object, here the inlined nested SDFG whose content lives in the caller now
# (Tactics tests/test_rollback_equivalence.py)
def test_the_history_numbers_the_nodes_of_a_match_given_as_objects():
    """The first copy leaves the kept nested SDFG without a caller, so it is the copy of the copy that repaired it."""
    sdfg = with_out("caller")
    state = sdfg.add_state()
    body = with_out("body")
    nest(body.add_state("work"), with_out("inner"))
    nested = nest(state, body)
    number = state.node_id(nested)

    inline = InlineSDFG()
    inline.setup_match(sdfg, sdfg.cfg_id, state.block_id, {InlineSDFG.nested_sdfg: nested}, 0, override=True)
    inline.apply_pattern()
    assert nested not in state.nodes()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cloned = copy.deepcopy(copy.deepcopy(sdfg))
    assert not [w for w in caught if "nested SDFG parent references" in str(w.message)]
    for (applied,) in (sdfg.transformation_hist, cloned.transformation_hist):
        assert list(applied.subgraph.values()) == [number]
        assert applied.to_json() == inline.to_json()


if __name__ == "__main__":
    test_the_history_numbers_the_nodes_of_a_match_given_as_objects()
    test_the_history_keeps_no_analysis_of_what_was_applied()
    test_deep_copy_of_a_fissioned_sdfg_needs_no_parent_repair()
