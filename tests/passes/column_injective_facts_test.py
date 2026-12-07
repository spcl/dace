# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``COLUMN_INJECTIVE``: each column of an index table holds distinct entries, while two columns may share values
(LULESH's ``nodelist``: corner ``c`` of every element is a distinct node). The scatter ``for e: for c: f[idx[e, c]]
+= v[e, c]`` then runs its corner loop outside and maps each corner's element loop without atomics: declared, or
behind a hoisted check that every column increases."""

import numpy as np

import dace
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.symbolic import DataFact, DataFactKind
from dace.transformation.interstate.move_loop_into_map import MoveLoopIntoMap
from dace.transformation.passes.canonicalize.pipeline import canonicalize

E = dace.symbol("E")
N = dace.symbol("N")
COLUMN = DataFact(DataFactKind.COLUMN_INJECTIVE)
STAGES = ["ingest", "lift_semantics", "normalize_statements", "cleanup", "derive_parallelism"]


def corner_scatter(nodelist: dace.int64[E, 8], v: dace.float64[E, 8], fx: dace.float64[N]):
    for e in range(E):
        for c in range(8):
            fx[nodelist[e, c]] = fx[nodelist[e, c]] + v[e, c]


def hex_mesh(edge: int) -> tuple[np.ndarray, int]:
    """LULESH's element-to-node table of an ``edge**3`` cube (``lulesh-init.cc``): each column strictly increases."""
    nodes = edge + 1
    i, j, k = np.meshgrid(np.arange(edge), np.arange(edge), np.arange(edge), indexing="ij")
    base = (i * nodes * nodes + j * nodes + k).reshape(-1)
    plane, row = nodes * nodes, nodes
    offsets = [0, 1, row + 1, row, plane, plane + 1, plane + row + 1, plane + row]
    return np.stack([base + o for o in offsets], axis=1).astype(np.int64), nodes**3


def reference(nodelist: np.ndarray, v: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(n)
    np.add.at(out, nodelist, v)
    return out


def loops(sdfg: dace.SDFG) -> list[LoopRegion]:
    return [r for sd in sdfg.all_sdfgs_recursive() for r in sd.all_control_flow_regions() if isinstance(r, LoopRegion)]


def derived(facts: dict, guards: bool) -> dace.SDFG:
    """The scatter through canonicalization's parallelism derivation, where :class:`InjectiveColumnScatters` runs."""
    sdfg = dace.program(facts=facts)(corner_scatter).to_sdfg(simplify=True)
    with dace.config.temporary_config():
        dace.Config.set("optimizer", "canonicalization", "guards", value=guards)
        canonicalize(sdfg, target="cpu", validate=True, validate_all=False, stages=STAGES)
    return sdfg


def run(sdfg: dace.SDFG, nodelist: np.ndarray, n: int) -> np.ndarray:
    v = np.arange(nodelist.size, dtype=np.float64).reshape(nodelist.shape) / 7.0
    fx = np.zeros(n)
    sdfg(nodelist=nodelist, v=v, fx=fx, E=nodelist.shape[0], N=n)
    assert np.allclose(fx, reference(nodelist, v, n))
    return fx


def test_a_column_injective_fact_holds_of_a_two_dimensional_table_and_serializes():
    sdfg = dace.program(facts={"nodelist": COLUMN})(corner_scatter).to_sdfg(simplify=True)
    assert sdfg.data_assumptions("nodelist") == (COLUMN,)
    assert dace.SDFG.from_json(sdfg.to_json()).data_assumptions("nodelist") == (COLUMN,)
    assert COLUMN.text("nodelist") == "nodelist injective within each column"


def test_the_declared_fact_runs_the_corner_loop_outside_and_maps_each_corner():
    """Without the fact or a guard nothing is pinned (one element-and-corner map with atomics); with the fact the
    corner loop runs outside, pinned, around a map over the elements."""
    assert not [r for r in loops(derived({}, guards=False)) if r.pinned_sequential]
    sdfg = derived({"nodelist": COLUMN}, guards=False)
    (corner,) = loops(sdfg)
    assert corner.pinned_sequential and "InjectiveColumnScatters" in corner.pinned_by
    (entry,) = [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert (
        len(entry.map.params) == 1 and "nodelist injective within each column (declared)" in entry.specialization_hint
    )
    nodelist, n = hex_mesh(3)
    run(sdfg, nodelist, n)


def test_the_guard_checks_the_columns_once_and_falls_back_on_a_repeat():
    sdfg = derived({}, guards=True)
    (dispatch,) = [b for b in sdfg.all_control_flow_regions() if isinstance(b, ConditionalBlock)]
    assert dispatch.branches[0][0].as_string == "(nodelist_column_repeats == 0)"
    assert any(s.label == "nodelist_column_repeats_check" for s in sdfg.states())
    (parallel,) = [r for r in loops(sdfg) if r.pinned_sequential]
    assert parallel.parent_graph is dispatch.branches[0][1]
    nodelist, n = hex_mesh(3)
    run(sdfg, nodelist, n)
    repeated = nodelist.copy()
    repeated[1, 0] = repeated[0, 0]
    run(sdfg, repeated, n)


def test_canonicalize_keeps_each_corner_a_plain_store_map_inside_the_pinned_corner_loop():
    """The proven stores lose their WCR (no atomics), and the corner loop is not moved into the element map, where
    two elements' different corners would meet."""
    sdfg = dace.program(facts={"nodelist": COLUMN})(corner_scatter).to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True, validate_all=False)
    assert not any(
        e.data.wcr is not None and e.data.data == "fx"
        for sd in sdfg.all_sdfgs_recursive()
        for state in sd.states()
        for e in state.edges()
    )
    entries = [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert entries and all(len(entry.map.params) == 1 for entry in entries)
    nodelist, n = hex_mesh(8)
    run(sdfg, nodelist, n)


def test_a_corner_loop_does_not_move_into_a_map_storing_through_its_column():
    """The element map stores through ``nodelist[e, c]`` conflict-free for one ``c`` only."""
    sdfg = derived({"nodelist": COLUMN}, guards=False)
    (corner,) = loops(sdfg)
    corner.pinned_sequential = False
    assert not MoveLoopIntoMap.can_be_applied_to(corner.sdfg, loop=corner)


if __name__ == "__main__":
    test_a_column_injective_fact_holds_of_a_two_dimensional_table_and_serializes()
    test_the_declared_fact_runs_the_corner_loop_outside_and_maps_each_corner()
    test_the_guard_checks_the_columns_once_and_falls_back_on_a_repeat()
    test_canonicalize_keeps_each_corner_a_plain_store_map_inside_the_pinned_corner_loop()
    test_a_corner_loop_does_not_move_into_a_map_storing_through_its_column()
