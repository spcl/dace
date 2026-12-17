# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A deep copy of a fissioned SDFG keeps its nested parents on the live tree.

A transformation history entry holds a subgraph view of the graph as it was when the transformation applied. Its nodes
and inner SDFGs are the live graph's own objects, so a pass that later removes a state leaves the snapshot naming a
state no longer in the tree. Copying the snapshot with the same memo resolves a live nested SDFG's parent onto that
removed state, which the deep-copy repair then announces with a warning.
"""

import copy
import warnings

import dace
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.transformation.interstate import SubgraphFission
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


if __name__ == "__main__":
    test_deep_copy_of_a_fissioned_sdfg_needs_no_parent_repair()
