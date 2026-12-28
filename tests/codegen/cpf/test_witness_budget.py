# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The witness search spends one z3 budget per loop (``WITNESS_RLIMIT``), not one per pair of accesses: QE cegterg's
tiled GPU nests asked three 50M-unit queries per loop, 40-200 s each, and the render stalled for hours."""

from typing import Any
from unittest import mock

import pytest

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.analysis import smt_dependence
from dace.transformation.passes.canonicalize import annotate_loop_kinds

z3 = pytest.importorskip("z3")

N = dace.symbol("N", dtype=dace.int64)


@dace.program
def shifted_updates(a: dace.float64[N], b: dace.float64[N]):
    for i in range(1, N - 1):
        a[i] = a[i - 1] + b[i]
        b[i + 1] = a[i + 1] + b[i - 1]


def exhausting(*args: Any, rlimit: int = smt_dependence.DEFAULT_RLIMIT, **kwargs: Any) -> Any:
    """A witness query z3 cannot decide: it spends the whole ``rlimit`` it is given."""
    x, y, z = z3.Ints("x y z")
    solver = smt_dependence.bounded_solver(rlimit)
    solver.add(x * x * x + y * y * y + z * z * z == 42, x > 10**6)
    assert solver.check() == z3.unknown
    return smt_dependence.BudgetExpired()


def test_a_loop_of_undecidable_pairs_spends_one_witness_budget():
    sdfg = shifted_updates.to_sdfg(simplify=True)
    loop = next(r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion))
    before = smt_dependence.spent_units()
    with mock.patch.object(smt_dependence, "find_conflict_witness", autospec=True, side_effect=exhausting) as queried:
        searched = annotate_loop_kinds.witness_search(loop)
    spent = smt_dependence.spent_units() - before
    # Before: 18 pairs at 50M units each, 900M units in 140 s
    assert spent <= smt_dependence.WITNESS_RLIMIT + 1000, spent
    assert queried.call_count == 1
    assert searched.expired and searched.label is None


def test_a_query_with_no_units_left_expires_without_asking_z3():
    i = dace.symbol("i")
    with mock.patch.object(smt_dependence, "bounded_solver", autospec=True) as solver:
        found = smt_dependence.find_conflict_witness((i,), (i,), (("i", 0, N - 1, 1),), (("i", 0, N - 1, 1),), {"N"}, 0)
    assert isinstance(found, smt_dependence.BudgetExpired)
    solver.assert_not_called()


@dace.program
def two_carried_loops(a: dace.float64[N], b: dace.float64[N]):
    for i in range(1, N - 1):
        a[i] = a[i - 1] + b[i]
        b[i + 1] = a[i + 1] + b[i - 1]
    for j in range(1, N - 1):
        a[j] = a[j - 1] + b[j]
        b[j + 1] = a[j + 1] + b[j - 1]


def test_one_annotation_walks_the_sdfg_for_its_sizes_once():
    sdfg = two_carried_loops.to_sdfg(simplify=True)
    walk = annotate_loop_kinds.size_symbols
    with mock.patch.object(annotate_loop_kinds, "size_symbols", autospec=True, side_effect=walk) as walked:
        annotate_loop_kinds.AnnotateLoopKinds().apply_pass(sdfg, {})
    assert walked.call_count == 1, walked.call_count


if __name__ == "__main__":
    test_a_loop_of_undecidable_pairs_spends_one_witness_budget()
    test_a_query_with_no_units_left_expires_without_asking_z3()
    test_one_annotation_walks_the_sdfg_for_its_sizes_once()
