# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for the guarded-fusion planner ``plan_guarded_fusion``.

The planner reads sibling loops over adjacent ranges of one iterator as a single range, each sibling paired with
the guards that hold inside it. ``ParallelizeLoops`` uses it to hold a sibling sequential when another sibling of
the chain must stay sequential. The tests pin what it accepts and refuses, and that a refusal does not mutate.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")

import pytest

import dace
from dace import symbolic
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.guarded_fusion import plan_guarded_fusion

N = dace.symbol("N")


@dace.program
def lu_factorization(A: dace.float64[N, N]):
    """polybench ``lu``: the ``j < i`` column update, then the ``j >= i`` row update. Two sibling
    loops over complementary halves of one ``j`` range -- the shape guarded fusion exists for."""
    for i in range(0, N):
        for j in range(0, i):
            for k in range(0, j):
                A[i, j] -= A[i, k] * A[k, j]
            A[i, j] /= A[j, j]
        for j in range(i, N):
            for k in range(0, i):
                A[i, j] -= A[i, k] * A[k, j]


@dace.program
def disjoint_but_not_adjacent(A: dace.float64[N], B: dace.float64[N]):
    """The two ``j`` loops leave a hole at ``j == N // 2``, so their union is NOT one range and
    the concatenation argument does not hold."""
    for i in range(0, N):
        for j in range(0, N // 2):
            B[j] += A[j] * 2.0
        for j in range(N // 2 + 1, N):
            B[j] += A[j] * 3.0


@dace.program
def computation_beside_the_chain(A: dace.float64[N], B: dace.float64[N]):
    """Adjacent ranges, but a store sits between the two loops -- fusing would sweep it into a
    branch it does not belong to, and it would run once per ``j`` instead of once per ``i``."""
    for i in range(0, N):
        for j in range(0, N // 2):
            B[j] += A[j] * 2.0
        B[0] = A[0]
        for j in range(N // 2, N):
            B[j] += A[j] * 3.0


def outer_loop(sdfg: dace.SDFG, var: str) -> LoopRegion:
    """The one ``LoopRegion`` whose iterator is ``var``."""
    found = [
        c
        for sd in sdfg.all_sdfgs_recursive()
        for c in sd.all_control_flow_regions()
        if isinstance(c, LoopRegion) and c.loop_variable == var
    ]
    assert len(found) == 1, f"expected exactly one {var} loop, got {len(found)}"
    return found[0]


def test_plan_reads_lu_siblings_as_one_range_with_their_ranges_as_guards():
    """The planner's whole contribution is the pairing of each sibling with the constraints that
    hold inside it. For lu those are ``0 <= j <= i - 1`` and ``i <= j <= N - 1`` -- and it is the
    FIRST of those that makes lu analysable: it is what tells the dependence engine that the
    ``A[j, j]`` read happens only where ``j < i``, hence at a strictly earlier iteration."""
    sdfg = lu_factorization.to_sdfg(simplify=True)
    plan = plan_guarded_fusion(outer_loop(sdfg, "i"))

    assert plan is not None
    assert plan.var == "j"
    assert len(plan.loops) == 2
    assert symbolic.simplify(plan.lo) == 0
    assert symbolic.simplify(plan.hi - (symbolic.symbol("N") - 1)) == 0

    j, i, n = symbolic.symbol("j"), symbolic.symbol("i"), symbolic.symbol("N")
    assert [symbolic.simplify(g) for g in plan.guards[0]] == [j, symbolic.simplify(i - j - 1)]
    assert [symbolic.simplify(g) for g in plan.guards[1]] == [symbolic.simplify(j - i), symbolic.simplify(n - j - 1)]


@pytest.mark.parametrize(
    "program, why",
    [
        (disjoint_but_not_adjacent, "a hole between the two ranges"),
        (computation_beside_the_chain, "a store beside the chain"),
    ],
)
def test_planner_refuses_what_would_not_concatenate(program, why):
    """Both refusals are load-bearing, and for different reasons: a hole means the fused sweep
    would run iterations neither sibling ever ran, and a store beside the chain would move from
    once-per-``i`` to once-per-``j``. Neither is caught downstream -- the skew only ever asks
    whether a schedule is legal, never whether the nest it was handed is the original one."""
    sdfg = program.to_sdfg(simplify=True)
    assert plan_guarded_fusion(outer_loop(sdfg, "i")) is None, f"must refuse {why}"


def test_planner_does_not_mutate_on_refusal():
    """A refusing planner must leave the graph bit-identical: ``_try_skew`` calls it speculatively
    on every two-level nest it meets, and most of those never fuse."""
    sdfg = computation_beside_the_chain.to_sdfg(simplify=True)
    before = sdfg.to_json()
    assert plan_guarded_fusion(outer_loop(sdfg, "i")) is None
    assert sdfg.to_json() == before


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
