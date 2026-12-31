# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``ROW_INJECTIVE``: the entries of each row of an index table are distinct, while two rows may share values (QE's
per-k-point G-to-grid maps ``nlk``). Declared, it proves a scatter through one row conflict-free, read in place or
through a whole copy of the row; undeclared, ``ScatterToGuardedMaps`` checks every row once at the entry."""

import numpy as np
import z3

import dace
from dace import PremiseKind as P
from dace import symbolic
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.symbolic import DistinctGroup, FactKind, Premise
from dace.transformation.passes.analysis import array_facts, smt_dependence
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
    ScatterToGuardedMaps().apply_pass(sdfg, {})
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


def follows(reads: list[str], assumed: list[z3.BoolRef], claim) -> bool:
    """Whether the row premise on ``A`` and ``assumed`` prove ``claim`` of the terms of ``reads``."""
    symbols, arrays = {}, {}
    terms = [smt_dependence._sympy_to_z3(symbolic.pystr_to_symbolic(read), symbols, arrays) for read in reads]
    solver = z3.Solver()
    solver.add(*array_facts.fact_axioms([("A", ROW)], arrays, terms, symbols), *assumed, z3.Not(claim(*terms)))
    return solver.check() == z3.unsat


# Reproducer (never remove): the reads A[b, r, x] and A[b, q, x] told Z3 that the whole rows r and q differ, which the
# premise does not say
def test_two_equal_rows_of_a_three_dimensional_table_are_allowed():
    q, r = z3.Ints("q r")
    assert not follows(["A[b, r, x]", "A[b, q, x]"], [q != r], lambda a, b: a.arg(0) != b.arg(0))
    assert not follows(["A[b, r, x]", "A[b, q, x]"], [q != r], lambda a, b: a != b)


def test_two_entries_of_one_row_differ_in_a_table_of_any_rank():
    x, y = z3.Ints("x y")
    for row in ("r", "b, r"):
        assert follows([f"A[{row}, x]", f"A[{row}, y]"], [x != y], lambda a, b: a != b)
    assert not follows(["A[r, x]", "A[q, y]"], [x != y], lambda a, b: a != b)


if __name__ == "__main__":
    test_two_equal_rows_of_a_three_dimensional_table_are_allowed()
    test_two_entries_of_one_row_differ_in_a_table_of_any_rank()
    test_a_row_injective_fact_holds_of_a_two_dimensional_table_and_serializes()
    test_a_scatter_through_one_row_maps_its_inner_loop_and_keeps_the_outer_one()
    test_a_scatter_through_a_copied_row_maps_under_the_declared_fact()
    test_the_row_guard_checks_every_row_once_at_the_entry_and_falls_back_on_a_repeat()
