# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for :class:`~dace.transformation.passes.canonicalize.premises.declare_map_premises.DeclareMapPremises`: a
``dace.map`` that stores ``X[idx[i]] = v`` declares ``idx`` injective over its range."""

import numpy as np
import pytest

import dace
from dace.libraries.sort.nodes.scatter_conflict_check import ScatterConflictCheck
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.symbolic import DistinctGroup, Premise, PremiseKind, PremiseSource
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.canonicalize.premises.declare_map_premises import DeclareMapPremises

N = dace.symbol("N")
M = dace.symbol("M")

WHOLE = Premise(PremiseKind.DISTINCT)


@dace.program
def whole_range(x: dace.float64[M], v: dace.float64[N], idx: dace.int64[N]):
    for i in dace.map[0:N]:
        x[idx[i]] = v[i]


@dace.program
def part_of_the_range(x: dace.float64[M], v: dace.float64[N], idx: dace.int64[N]):
    for i in dace.map[2 : N - 1]:
        x[idx[i - 1]] = v[i]


@dace.program
def two_dimensions(x: dace.float64[M, 4], v: dace.float64[N], idx: dace.int64[N]):
    for i, j in dace.map[0:N, 0:4]:
        x[idx[i], j] = v[i]


@dace.program
def accumulating(x: dace.float64[M], v: dace.float64[N], idx: dace.int64[N]):
    for i in dace.map[0:N]:
        x[idx[i]] += v[i]


@dace.program
def updating(x: dace.float64[M], v: dace.float64[N], idx: dace.int64[N]):
    for i in dace.map[0:N]:
        x[idx[i]] = min(x[idx[i]], v[i])


@dace.program
def masked(x: dace.float64[M], v: dace.float64[N], idx: dace.int64[N]):
    for i in dace.map[0:N]:
        if v[i] > 0:
            x[idx[i]] = v[i]


@dace.program
def numpy_store(x: dace.float64[M], v: dace.float64[N], idx: dace.int64[N]):
    x[idx] = v


@dace.program
def slot_moves_with_the_map(x: dace.float64[M], v: dace.float64[N], idx: dace.int64[N]):
    for i in dace.map[0:N]:
        x[idx[i] + i] = v[i]


@dace.program
def index_loaded_on_a_condition(x: dace.float64[M], v: dace.float64[N], idx: dace.int64[N]):
    for i in dace.map[0:N]:
        slot = i
        if v[i] > 0:
            slot = idx[i]
        x[slot] = v[i]


@dace.program
def index_written_before(x: dace.float64[M], v: dace.float64[N], idx: dace.int64[N]):
    for i in dace.map[0:N]:
        idx[i] = i
    for i in dace.map[0:N]:
        x[idx[i]] = v[i]


@dace.program
def in_a_branch(x: dace.float64[M], v: dace.float64[N], idx: dace.int64[N], flag: dace.int64):
    if flag > 0:
        for i in dace.map[0:N]:
            x[idx[i]] = v[i]
    for i in range(N):
        x[idx[i]] = 2 * v[i]


def declared(program) -> tuple[dace.SDFG, tuple[Premise, ...]]:
    sdfg = program.to_sdfg(simplify=True)
    DeclareMapPremises().apply_pass(sdfg, {})
    sdfg.validate()
    return sdfg, sdfg.data_assumptions("idx")


def conflict_checks(sdfg: dace.SDFG) -> int:
    return sum(isinstance(node, ScatterConflictCheck) for node, parent in sdfg.all_nodes_recursive())


@pytest.mark.parametrize("program", [whole_range, two_dimensions])
def test_a_map_over_the_whole_index_array_declares_it_injective(program):
    premises = declared(program)[1]
    assert premises == (WHOLE,)
    assert premises[0].source is PremiseSource.DECLARED


def test_a_map_over_a_part_declares_only_the_entries_it_reads():
    sdfg, premises = declared(part_of_the_range)
    assert premises == (Premise(PremiseKind.DISTINCT, 1, N - 3, group=DistinctGroup.SPAN),)
    assert dace.SDFG.from_json(sdfg.to_json()).data_assumptions("idx") == premises


@pytest.mark.parametrize(
    "program",
    [
        accumulating,
        updating,
        masked,
        numpy_store,
        slot_moves_with_the_map,
        index_loaded_on_a_condition,
        index_written_before,
    ],
)
def test_a_store_that_may_repeat_an_index_declares_nothing(program):
    assert declared(program)[1] == ()


def test_a_map_in_a_branch_declares_inside_the_branch_only():
    sdfg, premises = declared(in_a_branch)
    assert premises == ()
    (arm,) = [region for c in sdfg.nodes() if isinstance(c, ConditionalBlock) for condition, region in c.branches]
    assert sdfg.premise_repo.get("idx", at=arm) == (WHOLE,)


# Reproducer: the map was lowered to a loop and got a run-time conflict check and a sequential fallback
@pytest.mark.parametrize("program", [whole_range, part_of_the_range, two_dimensions])
def test_a_declared_scatter_map_canonicalizes_to_a_map_with_no_check(program):
    sdfg = program.to_sdfg(simplify=True)
    columns = program is two_dimensions
    n = 64
    idx = np.random.default_rng(5).permutation(n).astype(np.int64)
    v = np.arange(n, dtype=np.float64) + 1
    shape = (n, 4) if columns else (n,)
    expected = np.zeros(shape)
    if program is part_of_the_range:
        expected[idx[1 : n - 2]] = v[2 : n - 1]
    else:
        expected[idx] = v[:, None] if columns else v

    canonicalize(sdfg, validate=True)

    assert conflict_checks(sdfg) == 0
    assert not [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    x = np.zeros(shape)
    sdfg(x=x, v=v, idx=idx, N=n, M=n)
    assert np.array_equal(x, expected)


@pytest.mark.parametrize("program", [numpy_store, in_a_branch])
def test_a_scatter_no_map_declares_keeps_its_check(program):
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    assert conflict_checks(sdfg) == 1


if __name__ == "__main__":
    for case in (whole_range, two_dimensions):
        test_a_map_over_the_whole_index_array_declares_it_injective(case)
    test_a_map_over_a_part_declares_only_the_entries_it_reads()
    for case in (
        accumulating,
        updating,
        masked,
        numpy_store,
        slot_moves_with_the_map,
        index_loaded_on_a_condition,
        index_written_before,
    ):
        test_a_store_that_may_repeat_an_index_declares_nothing(case)
    test_a_map_in_a_branch_declares_inside_the_branch_only()
    for case in (whole_range, part_of_the_range, two_dimensions):
        test_a_declared_scatter_map_canonicalizes_to_a_map_with_no_check(case)
    for case in (numpy_store, in_a_branch):
        test_a_scatter_no_map_declares_keeps_its_check(case)
