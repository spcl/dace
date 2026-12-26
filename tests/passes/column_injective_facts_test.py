# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``COLUMN_INJECTIVE``: each column of an index table holds distinct entries, while two columns may share values
(LULESH's ``nodelist``: corner ``c`` of every element is a distinct node). The scatter ``for e: for c: f[idx[e, c]]
+= v[e, c]`` then runs its corner loop outside and maps each corner's element loop without atomics: declared, or
behind a hoisted check that every column increases."""

from unittest import mock

import numpy as np
import pytest

import dace
from dace import PremiseKind as P
from dace.sdfg import propagation
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.symbolic import DistinctGroup, FactKind, Premise, PremiseSource
from dace.transformation.interstate.move_loop_into_map import MoveLoopIntoMap
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.parallelization import parallelize_loops
from dace.transformation.passes.parallelization.contracts import versioning
from dace.transformation.passes.parallelization.contracts.versioning import VersionUnderColumnPremises
from dace.transformation.passes.parallelization.parallelize_loops import ParallelizeLoops, ProbeSession, probes_of
from tests.helpers.premises import stored_facts

E = dace.symbol("E")
N = dace.symbol("N")
COLUMN = Premise(FactKind.DISTINCT, group=DistinctGroup.COLUMN)
STAGES = ["ingest", "lift_semantics", "normalize_statements", "cleanup", "derive_parallelism"]


def corner_scatter(nodelist: dace.int64[E, 8], v: dace.float64[E, 8], fx: dace.float64[N]):
    for e in range(E):
        for c in range(8):
            fx[nodelist[e, c]] = fx[nodelist[e, c]] + v[e, c]


def two_scatters(
    nodelist: dace.int64[E, 8], x: dace.float64[N], fx: dace.float64[N], fy: dace.float64[N], steps: dace.int64
):
    for t in range(steps):
        fx[:] = 0.0
        fy[:] = 0.0
        for e in range(E):
            for c in range(8):
                fx[nodelist[e, c]] = fx[nodelist[e, c]] + x[nodelist[e, c]]
        for e in range(E):
            for c in range(8):
                fy[nodelist[e, c]] = fy[nodelist[e, c]] + 2.0 * x[nodelist[e, c]]
        x[:] = x + 1e-3 * (fx - fy)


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


def derived(premises: dict, program=corner_scatter) -> dace.SDFG:
    """The scatter through canonicalization's parallelism derivation, where :class:`InjectiveColumnScatters` runs."""
    sdfg = dace.program(premises=premises)(program).to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True, validate_all=False, stages=STAGES)
    return sdfg


def run(sdfg: dace.SDFG, nodelist: np.ndarray, n: int) -> np.ndarray:
    v = np.arange(nodelist.size, dtype=np.float64).reshape(nodelist.shape) / 7.0
    fx = np.zeros(n)
    sdfg(nodelist=nodelist, v=v, fx=fx, E=nodelist.shape[0], N=n)
    assert np.allclose(fx, reference(nodelist, v, n))
    return fx


def test_a_column_injective_fact_holds_of_a_two_dimensional_table_and_serializes():
    sdfg = dace.program(premises={"nodelist": [P.INJECTIVE_FIRST_AXIS]})(corner_scatter).to_sdfg(simplify=True)
    assert sdfg.premises("nodelist") == (COLUMN,)
    assert dace.SDFG.from_json(sdfg.to_json()).premises("nodelist") == (COLUMN,)
    assert COLUMN.text("nodelist") == "nodelist injective within each column"


def test_the_declared_fact_runs_the_corner_loop_outside_and_maps_each_corner():
    """With the fact the corner loop runs outside, pinned, around a map over the elements."""
    sdfg = derived({"nodelist": [P.INJECTIVE_FIRST_AXIS]})
    (corner,) = loops(sdfg)
    assert corner.pinned_by and "InjectiveColumnScatters" in corner.pinned_by
    (entry,) = [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert (
        len(entry.map.params) == 1 and "nodelist injective within each column (declared)" in entry.specialization_hint
    )
    nodelist, n = hex_mesh(3)
    run(sdfg, nodelist, n)


def test_the_guard_checks_the_columns_once_and_falls_back_on_a_repeat():
    sdfg = derived({})
    (dispatch,) = [b for b in sdfg.all_control_flow_regions() if isinstance(b, ConditionalBlock)]
    assert dispatch.branches[0][0].as_string == "(nodelist_column_repeats == 0)"
    (check,) = [s for s in sdfg.states() if s.label == "nodelist_column_repeats_check"]
    (scan,) = [n for n in check.nodes() if isinstance(n, dace.nodes.MapEntry)]
    assert len(scan.map.params) == 1, "one flat dimension: a GPU grid caps y at 65535"
    (parallel,) = [r for r in loops(sdfg) if r.pinned_by]
    assert parallel.parent_graph is dispatch.branches[0][1]
    # The caller declared nothing: what the element body assumes, the check established
    distinct = [fact for fact in stored_facts(sdfg) if fact.is_distinct(DistinctGroup.COLUMN)]
    assert distinct and {fact.source for fact in distinct} == {PremiseSource.CHECKED}
    nodelist, n = hex_mesh(3)
    run(sdfg, nodelist, n)
    repeated = nodelist.copy()
    repeated[1, 0] = repeated[0, 0]
    run(sdfg, repeated, n)


# Reproducer: early same-range FuseLoops merged the scatters before the guard planner (4f5bd16b86)
def test_one_check_versions_consecutive_scatters_together():
    """The ``fx`` and ``fy`` nests of a time step share one conditional, so their corner loops fuse (LULESH: one
    conditional per scatter split ``fx``, ``fy``, ``fz`` into 48 corner maps in place of 16)."""
    sdfg = derived({}, program=two_scatters)
    (dispatch,) = [b for b in sdfg.all_control_flow_regions(recursive=True) if isinstance(b, ConditionalBlock)]
    parallel, fallback = (body for cond, body in dispatch.branches)
    (corner,) = [r for r in parallel.nodes() if isinstance(r, LoopRegion) and r.pinned_by]
    assert {"fx", "fy"} <= corner.read_and_write_sets()[1], "one corner pass scatters into both"
    assert not [r for r in fallback.nodes() if isinstance(r, LoopRegion)]
    nodelist, n = hex_mesh(3)
    x = np.arange(n, dtype=np.float64) / 7.0
    expected, fx, fy = x.copy(), np.zeros(n), np.zeros(n)
    for step in range(3):
        rx, ry = reference(nodelist, expected[nodelist], n), reference(nodelist, 2.0 * expected[nodelist], n)
        expected += 1e-3 * (rx - ry)
    sdfg(nodelist=nodelist, x=x, fx=fx, fy=fy, steps=3, E=nodelist.shape[0], N=n)
    assert np.allclose(x, expected) and np.allclose(fx, rx) and np.allclose(fy, ry)


@pytest.mark.gpu
def test_the_guarded_scatter_runs_on_the_gpu_with_more_rows_than_a_grid_spans_in_y():
    """69k rows: the check as a 2-D map launched a grid of 68920 in y, which CUDA refuses ("invalid argument")."""
    sdfg = dace.program(corner_scatter).to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu", validate=True, validate_all=False)
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    import cupy  # only the GPU leg needs it

    nodelist, n = hex_mesh(41)
    v = np.arange(nodelist.size, dtype=np.float64).reshape(nodelist.shape) / 7.0
    fx = cupy.zeros(n)
    sdfg(nodelist=cupy.asarray(nodelist), v=cupy.asarray(v), fx=fx, E=nodelist.shape[0], N=n)
    assert np.allclose(fx.get(), reference(nodelist, v, n))


def test_canonicalize_keeps_each_corner_a_plain_store_map_inside_the_pinned_corner_loop():
    """The proven stores lose their WCR (no atomics), and the corner loop is not moved into the element map, where
    two elements' different corners would meet."""
    sdfg = dace.program(premises={"nodelist": [P.INJECTIVE_FIRST_AXIS]})(corner_scatter).to_sdfg(simplify=True)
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
    sdfg = derived({"nodelist": [P.INJECTIVE_FIRST_AXIS]})
    (corner,) = loops(sdfg)
    corner.pinned_by = ""
    assert not MoveLoopIntoMap.can_be_applied_to(corner.sdfg, loop=corner)


def test_the_shared_probes_after_a_declared_lift_answer_as_fresh_ones():
    # Reproducer: the declared lift mapped and pinned corner nests in place without telling the shared probe session,
    # so it kept answering from the sweep's record: a pinned corner loop still refused on its scatter, and the time
    # loop on a store the lift had turned into a map.
    sdfg = dace.program(premises={"nodelist": [P.INJECTIVE_FIRST_AXIS]})(two_scatters).to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True, validate_all=False, stages=STAGES[:-1])
    # The refusals a sweep that leaves these updates alone records
    results: dict = {}
    ParallelizeLoops().lift_all(sdfg, results)
    session = probes_of(results)
    assert VersionUnderColumnPremises().apply_pass(sdfg, results) == 2
    for loop in loops(sdfg):
        shared, fresh = session.verdict(loop), ProbeSession().verdict(loop)
        assert (shared.accepted, shared.refusal and shared.refusal.kind) == (
            fresh.accepted,
            fresh.refusal and fresh.refusal.kind,
        ), loop.label


def test_the_column_pass_propagates_once_for_all_corner_nests_it_lifts():
    """A propagation walks the whole program, and ran after every lifted corner nest: most of lulesh's lift time."""
    sdfg = dace.program(premises={"nodelist": [P.INJECTIVE_FIRST_AXIS]})(two_scatters).to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True, validate_all=False, stages=STAGES[:-1])
    results: dict = {}
    ParallelizeLoops().lift_all(sdfg, results)
    whole = mock.Mock(wraps=propagation.propagate_memlets_sdfg)
    with (
        mock.patch.object(versioning, "propagate_memlets_sdfg", whole),
        mock.patch.object(parallelize_loops, "propagate_memlets_sdfg", whole),
    ):
        assert VersionUnderColumnPremises().apply_pass(sdfg, results) == 2
    assert whole.call_count == 1
    sdfg.validate()


if __name__ == "__main__":
    test_the_column_pass_propagates_once_for_all_corner_nests_it_lifts()
    test_a_column_injective_fact_holds_of_a_two_dimensional_table_and_serializes()
    test_the_declared_fact_runs_the_corner_loop_outside_and_maps_each_corner()
    test_the_guard_checks_the_columns_once_and_falls_back_on_a_repeat()
    test_one_check_versions_consecutive_scatters_together()
    test_the_guarded_scatter_runs_on_the_gpu_with_more_rows_than_a_grid_spans_in_y()
    test_canonicalize_keeps_each_corner_a_plain_store_map_inside_the_pinned_corner_loop()
    test_a_corner_loop_does_not_move_into_a_map_storing_through_its_column()
    test_the_shared_probes_after_a_declared_lift_answer_as_fresh_ones()
