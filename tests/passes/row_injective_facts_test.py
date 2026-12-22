# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``ROW_INJECTIVE``: the entries of each row of an index table are distinct, while two rows may share values (QE's
per-k-point G-to-grid maps ``nlk``). Declared, it proves a scatter through one row conflict-free, read in place or
through a whole copy of the row; undeclared, ``ScatterToGuardedMaps`` checks every row once at the entry."""

import numpy as np

import dace
from dace import PremiseKind as P
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.symbolic import DistinctGroup, FactKind, Premise
from dace.transformation.passes.parallelization.contracts.guarded_scatter import ScatterToGuardedMaps
from dace.transformation.passes.parallelization.parallelize_loops import ParallelizeLoops

R = dace.symbol("R")
C = dace.symbol("C")
N = dace.symbol("N")
ROW = Premise(FactKind.DISTINCT, group=DistinctGroup.ROW)


def loop_variables(sdfg: dace.SDFG) -> set[str]:
    return {
        r.loop_variable
        for sd in sdfg.all_sdfgs_recursive()
        for r in sd.all_control_flow_regions()
        if isinstance(r, LoopRegion)
    }


def scatter_rows(idx: dace.int64[R, C], x: dace.float64[R, C], y: dace.float64[N]):
    for r in range(R):
        for j in range(C):
            y[idx[r, j]] = x[r, j]


def scatter_one_row(idx: dace.int64[R, C], k: dace.int64, x: dace.float64[C], y: dace.float64[N]):
    g = idx[k, :].copy()
    for i in range(C):
        y[g[i]] = x[i]


def table(repeat_in_row: bool) -> np.ndarray:
    """Two rows holding the same 6 grid points in different orders; optionally one row repeats a point."""
    rows = np.array([[0, 3, 5, 1, 4, 2], [2, 4, 1, 5, 3, 0]], dtype=np.int64)
    if repeat_in_row:
        rows[1, 5] = rows[1, 0]
    return rows


def parallelized(function, premises: dict) -> dace.SDFG:
    sdfg = dace.program(premises=premises)(function).to_sdfg(simplify=True)
    ParallelizeLoops().apply_pass(sdfg, {})
    return sdfg


def test_a_row_injective_fact_holds_of_a_two_dimensional_table_and_serializes():
    sdfg = dace.program(premises={"idx": [P.INJECTIVE_LAST_AXIS]})(scatter_rows).to_sdfg(simplify=True)
    assert sdfg.premises("idx") == (ROW,)
    assert dace.SDFG.from_json(sdfg.to_json()).premises("idx") == (ROW,)


def test_a_scatter_through_one_row_maps_its_inner_loop_and_keeps_the_outer_one():
    """Rows share values, so the loop over rows stays sequential; within a row the stores are distinct."""
    assert loop_variables(parallelized(scatter_rows, {})) == {"r", "j"}
    sdfg = parallelized(scatter_rows, {"idx": [P.INJECTIVE_LAST_AXIS]})
    assert loop_variables(sdfg) == {"r"}
    idx, x = table(False), np.arange(12, dtype=np.float64).reshape(2, 6).copy()
    y = np.zeros(6)
    sdfg(idx=idx, x=x, y=y, R=2, C=6, N=6)
    ref = np.zeros(6)
    for r in range(2):
        ref[idx[r]] = x[r]
    assert np.array_equal(y, ref)


def test_a_scatter_through_a_copied_row_maps_under_the_declared_fact():
    """qe_cegterg's ``gmap = nlk[k, :npw]``: a whole copy of one row is injective."""
    assert loop_variables(parallelized(scatter_one_row, {})) == {"i"}
    sdfg = parallelized(scatter_one_row, {"idx": [P.INJECTIVE_LAST_AXIS]})
    assert not loop_variables(sdfg)
    nodes = [node for node, parent in sdfg.all_nodes_recursive()]
    notes = [n.specialization_hint or "" for n in nodes if isinstance(n, dace.nodes.MapEntry)]
    assert any("g injective (copy" in n and "one row of idx" in n for n in notes)


def test_the_row_guard_checks_every_row_once_at_the_entry_and_falls_back_on_a_repeat():
    sdfg = dace.program(scatter_one_row).to_sdfg(simplify=True)
    ScatterToGuardedMaps(emit_unparallelized_else_branch=True).apply_pass(sdfg, {})
    guard = next(b for b in sdfg.successors(sdfg.start_block))
    assert isinstance(guard, LoopRegion) and guard.label == "_row_guard_idx"
    (dispatch,) = [b for b in sdfg.all_control_flow_regions() if isinstance(b, ConditionalBlock)]
    assert dispatch.branches[0][0].as_string == "(__row_guard_dups_idx > 0)"
    for repeat in (False, True):
        idx, x = table(repeat), np.arange(6, dtype=np.float64) + 1
        y = np.zeros(6)
        sdfg(idx=idx, k=1, x=x, y=y, R=2, C=6, N=6)
        ref = np.zeros(6)
        for i in range(6):
            ref[idx[1, i]] = x[i]
        assert np.array_equal(y, ref)


if __name__ == "__main__":
    test_a_row_injective_fact_holds_of_a_two_dimensional_table_and_serializes()
    test_a_scatter_through_one_row_maps_its_inner_loop_and_keeps_the_outer_one()
    test_a_scatter_through_a_copied_row_maps_under_the_declared_fact()
    test_the_row_guard_checks_every_row_once_at_the_entry_and_falls_back_on_a_repeat()
