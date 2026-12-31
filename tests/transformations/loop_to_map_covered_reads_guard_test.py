# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A loop whose scratch buffer is filled over one range and read over another is parallel where the first holds the second.
Bounds fixed before the loop are compared there, once; otherwise the loop keeps its order."""

import types
from collections.abc import Callable

import numpy as np
import pytest

import dace
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.interstate import LoopToMap
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.parallelization.contracts.covered_reads import prepare
from dace.transformation.passes.parallelization.contracts.versioning import VersionUnderConstraintPremises
from dace.transformation.passes.parallelization.parallelize_loops import ProbeSession

B, N = dace.symbol("B"), dace.symbol("N")
BLOCKS, COLUMNS = 6, 8


@dace.program
def two_column_ranges(a: dace.float64[B, N], out: dace.float64[B, N], block: dace.int64[4], index: dace.int64[4]):
    """ICON's cell loop: columns ``index[0]..index[1]`` of the blocks ``block[0]..block[1]``, each open except in the first
    and the last block, are stored, and those of the second range read."""
    row = np.empty(N)
    first, last, first_2, last_2 = block[0], block[1], block[2], block[3]
    for b in range(first, last + 1):
        low = index[0] if b == first else 0
        high = index[1] if b == last else N
        for i in range(low, high):
            row[i] = 2.0 * a[b, i]
        if b >= first_2 and b <= last_2:
            low_2 = index[2] if b == first_2 else 0
            high_2 = index[3] if b == last_2 else N
            for j in range(low_2, high_2):
                out[b, j] = row[j] + 1.0


@dace.program
def bounds_from_branches(a: dace.float64[B, N], out: dace.float64[B, N], block: dace.int64[4], index: dace.int64[4]):
    """:func:`two_column_ranges` as the Fortran source writes it: branches assign the bounds, the buffer has levels, so
    that its maps are nested, and the loop also reads an array that a loop ahead fills."""
    row, weight = np.empty((N, N)), np.empty((B, N))
    first, last, first_2, last_2 = block[0], block[1], block[2], block[3]
    start, end, start_2, end_2 = index[0], index[1], index[2], index[3]
    for b in range(B):
        for i in range(N):
            weight[b, i] = 0.5 * a[b, i]
    for b in range(first, last + 1):
        if b == first:
            low = start
            high = N
            if b == last:
                high = end
        elif b == last:
            low = 0
            high = end
        else:
            low = 0
            high = N
        for k in range(N):
            for i in range(low, high):
                row[i, k] = a[b, i] + k
        if b >= first_2 and b <= last_2:
            if b == first_2:
                low_2 = start_2
                high_2 = N
                if b == last_2:
                    high_2 = end_2
            elif b == last_2:
                low_2 = 0
                high_2 = end_2
            else:
                low_2 = 0
                high_2 = N
            for k in range(1, N):
                for j in range(low_2, high_2):
                    out[b, j] = out[b, j] + row[j, k] * weight[b, j]


@dace.program
def branches_ahead_of_a_loop(
    a: dace.float64[B, N], out: dace.float64[B, N], block: dace.int64[4], index: dace.int64[4]
):
    """:func:`two_column_ranges` with branches for the bounds, and a loop after it that any order suits."""
    row = np.empty(N)
    first, last = block[0], block[1]
    start, end, start_2, end_2 = index[0], index[1], index[2], index[3]
    for b in range(first, last + 1):
        if b == first:
            low = start
            high = N
            if b == last:
                high = end
        elif b == last:
            low = 0
            high = end
        else:
            low = 0
            high = N
        for i in range(low, high):
            row[i] = 2.0 * a[b, i]
        if b == first:
            low_2 = start_2
        else:
            low_2 = 0
        if b == last:
            high_2 = end_2
        else:
            high_2 = N
        for j in range(low_2, high_2):
            out[b, j] = row[j] + 1.0
    for c in range(B):
        out[c, 0] = 3.0 * out[c, 0]


@dace.program
def read_from_a_column_on(a: dace.float64[B, N], out: dace.float64[B, N], block: dace.int64[4], index: dace.int64[4]):
    row = np.empty(N)
    low, high = index[0], index[1]
    for b in range(B):
        for i in range(high):
            row[i] = 2.0 * a[b, i]
        for j in range(low, high):
            out[b, j] = row[j] + 1.0


@dace.program
def range_by_block(a: dace.float64[B, N], out: dace.float64[B, N], block: dace.int64[4], index: dace.int64[4]):
    """The stored range follows a table over the blocks: no test ahead of the loop is stated."""
    row = np.empty(N)
    for b in range(B):
        high = block[b % 4]
        for i in range(high):
            row[i] = 2.0 * a[b, i]
        for j in range(index[3]):
            out[b, j] = row[j] + 1.0


@dace.program
def refused_after_folding(a: dace.float64[B, N], out: dace.float64[B, N], block: dace.int64[4], index: dace.int64[4]):
    """The stored range starts at a bound that branches assign and follows a table over the blocks."""
    row = np.empty(N)
    first, start = block[0], index[0]
    for b in range(B):
        low = start if b == first else 0
        high = block[b % 4]
        for i in range(low, high):
            row[i] = 2.0 * a[b, i]
        for j in range(index[3]):
            out[b, j] = row[j] + 1.0


def lifted_then_versioned(sdfg: dace.SDFG) -> None:
    """The flow of dace-fortran."""
    sdfg.apply_transformations_repeated(LoopToMap)
    VersionUnderConstraintPremises().apply_pass(sdfg, {})


def block_loops(graph) -> list[LoopRegion]:
    """The outermost loops of ``graph`` around a store of ``out``."""
    if isinstance(graph, LoopRegion):
        regions = graph.all_control_flow_regions()
        stores = any(
            node.data == "out" for region in regions for state in region.states() for node in state.data_nodes()
        )
        return [graph] if stores else []
    blocks = [block for block in graph.nodes() if isinstance(block, (ControlFlowRegion, ConditionalBlock))]
    if isinstance(graph, ConditionalBlock):
        blocks = [branch for unused, branch in graph.branches]
    return [loop for block in blocks for loop in block_loops(block)]


def versions(sdfg: dace.SDFG) -> list[ConditionalBlock]:
    """The tests ahead of a block loop that is kept in the other arm."""
    return [block for block in sdfg.nodes() if isinstance(block, ConditionalBlock) and block_loops(block)]


def run(program, sdfg: dace.SDFG, block: list[int], index: list[int]) -> None:
    names = {**program.f.__globals__, "B": BLOCKS, "N": COLUMNS}
    # Whole numbers: a sum of levels is exact in any order
    a = np.random.default_rng(0).integers(1, 100, (BLOCKS, COLUMNS)).astype(np.float64)
    tables = np.array(block), np.array(index)
    expected, out = np.zeros_like(a), np.zeros_like(a)
    types.FunctionType(program.f.__code__, names)(a, expected, *tables)
    sdfg(a=a, out=out, block=tables[0], index=tables[1], B=BLOCKS, N=COLUMNS)
    assert np.array_equal(out, expected), tables


#: Blocks and columns of the two ranges, and whether the first holds the second in every block.
MESHES = [
    ([0, 5, 0, 5], [2, 6, 3, 5], True),
    ([0, 5, 1, 4], [2, 6, 1, 7], True),
    ([0, 5, 0, 4], [2, 6, 2, 7], True),
    ([2, 1, 0, 5], [2, 6, 0, 8], True),
    ([0, 5, 0, 5], [0, 6, 0, 7], False),
    ([0, 5, 1, 5], [0, 6, 1, 7], False),
]


@pytest.mark.parametrize("program", [two_column_ranges, bounds_from_branches])
@pytest.mark.parametrize("flow", [lifted_then_versioned, canonicalize])
def test_one_test_ahead_of_the_blocks_decides_between_a_map_and_the_loop(flow, program):
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name += f"_{flow.__name__}"
    flow(sdfg)
    (version,) = versions(sdfg)
    (test, parallel), (otherwise, kept) = version.branches
    assert test is not None and otherwise is None
    assert not block_loops(parallel) and len(block_loops(kept)) == 1
    assert block_loops(kept)[0].pinned_by
    # Each iteration of the map has a buffer of its own
    assert not any(node.data.startswith("row") for state in parallel.states() for node in state.data_nodes())
    for block, index, unused in MESHES:
        run(program, sdfg, block, index)


@pytest.mark.parametrize("block, index, holds", MESHES)
def test_the_test_holds_exactly_where_every_block_stores_what_it_reads(block, index, holds):
    """The values are right in either arm, so the condition itself is evaluated."""
    sdfg = two_column_ranges.to_sdfg(simplify=True)
    canonicalize(sdfg)
    (version,) = versions(sdfg)
    first, last, first_2, last_2 = block
    names = dict(first=first, last=last, first_2=first_2, last_2=last_2, index=index, block=block, N=COLUMNS, B=BLOCKS)
    text = version.branches[0][0].as_string
    values = dict(names)
    for edge in sdfg.edges():
        for name, value in edge.data.assignments.items():
            values.setdefault(name, eval(value, {}, values))
    assert bool(eval(text, {}, values)) is holds


# Reproducer (never remove): the verdict on the second loop read the branches that preparing the first one had folded
# away, and ICON's solve_nh stopped with KeyError: ConditionalBlock
def test_a_loop_after_folded_branches_is_judged_on_the_folded_graph():
    sdfg = branches_ahead_of_a_loop.to_sdfg(simplify=True)
    first, after = block_loops(sdfg)
    for inner in [region for region in first.all_control_flow_regions() if isinstance(region, LoopRegion)]:
        if inner is not first:
            LoopToMap.apply_to(sdfg, loop=inner)
    assert any(isinstance(b, ConditionalBlock) for b in first.all_control_flow_blocks())
    session = ProbeSession()
    (changed,) = prepare(sdfg, session, lambda loop: True)
    assert changed is first and not any(isinstance(b, ConditionalBlock) for b in first.all_control_flow_blocks())
    assert session.verdict(after).accepted
    run(branches_ahead_of_a_loop, sdfg, *MESHES[0][:2])


# Reproducer (never remove): a loop whose branches were folded before it was refused left a changed graph that the pass
# reported as unchanged (review finding guards-4)
def test_a_refused_loop_that_was_folded_counts_as_a_change():
    sdfg = refused_after_folding.to_sdfg(simplify=True)
    sdfg.apply_transformations_repeated(LoopToMap)
    before = sdfg.to_json()
    changes = VersionUnderConstraintPremises().apply_pass(sdfg, {})
    assert not versions(sdfg) and len(block_loops(sdfg)) == 1
    assert sdfg.to_json() != before and changes
    assert VersionUnderConstraintPremises().apply_pass(sdfg, {}) is None


@pytest.mark.parametrize("flow", [lifted_then_versioned, canonicalize])
def test_a_range_that_follows_a_table_over_the_blocks_keeps_the_loop(flow):
    sdfg = range_by_block.to_sdfg(simplify=True)
    sdfg.name += f"_{flow.__name__}"
    flow(sdfg)
    assert not versions(sdfg) and len(block_loops(sdfg)) == 1
    run(range_by_block, sdfg, [8, 3, 5, 8], [0, 0, 0, 7])


@pytest.mark.parametrize("flow", [lifted_then_versioned, canonicalize])
def test_a_read_from_any_column_on_is_held_by_a_store_of_all_before_its_end(flow):
    """``row[low:high]`` starts inside the array, so ``row[0:high]`` holds it, whatever ``low`` is: no test."""
    sdfg = read_from_a_column_on.to_sdfg(simplify=True)
    sdfg.name += f"_{flow.__name__}"
    flow(sdfg)
    assert not versions(sdfg) and not block_loops(sdfg)
    run(read_from_a_column_on, sdfg, [0, 0, 0, 0], [3, 6, 0, 0])


@dace.program
def two_level_ranges(a: dace.float64[B, N], out: dace.float64[B, N], block: dace.int64[4], index: dace.int64[4]):
    """The buffer has levels: ``block[0]`` of them are stored and ``block[1]`` read, from column ``index[0]`` and
    ``index[1]`` on in the first block. The read is made where ``index[2]`` is positive."""
    row = np.empty((N, N))
    levels, levels_2, first, stop = block[0], block[1], block[2], block[3]
    start, start_2, reads = index[0], index[1], index[2]
    for b in range(first, stop):
        low = start if b == first else 0
        for i in range(low, N):
            for k in range(levels):
                row[i, k] = a[b, i] + k
        if reads > 0:
            low_2 = start_2 if b == first else 0
            for i in range(low_2, N):
                for k in range(levels_2):
                    out[b, i] = out[b, i] + row[i, k]


def guard_of(program) -> Callable[[list[int], list[int]], bool]:
    """The test ahead of the block loop of ``program``, as a function of ``block`` and ``index``."""
    sdfg = program.to_sdfg(simplify=True)
    lifted_then_versioned(sdfg)
    (version,) = versions(sdfg)
    text = version.branches[0][0].as_string

    def holds(block: list[int], index: list[int]) -> bool:
        values = dict(index=index, block=block, N=COLUMNS, B=BLOCKS)
        for edge in sdfg.edges():
            for name, value in edge.data.assignments.items():
                values.setdefault(name, eval(value, {}, values))
        return bool(eval(text, {}, values))

    return holds


# Reproducer (never remove): "levels hold and no trip or columns hold" was read as "(levels hold and no trip) or columns
# hold", so the columns alone let the blocks run in parallel (found on ICON solve_nh, block loop jb_1)
def test_each_axis_has_to_hold_unless_nothing_is_read():
    holds = guard_of(two_level_ranges)
    assert holds([5, 5, 0, 6], [2, 3, 1, 0])
    assert not holds([4, 5, 0, 6], [2, 3, 1, 0])
    assert not holds([5, 5, 0, 6], [3, 2, 1, 0])
    assert holds([4, 5, 0, 6], [3, 2, 0, 0])


@dace.program
def read_under_two_guards(a: dace.float64[B, N], out: dace.float64[B, N], block: dace.int64[4], index: dace.int64[4]):
    """The read is made where ``index[2]`` is a position of ``block`` and ``block`` is positive there."""
    row = np.empty(N)
    start, start_2, k = index[0], index[1], index[2]
    for b in range(B):
        low = start if b == 0 else 0
        for i in range(low, N):
            row[i] = 2.0 * a[b, i]
        if k < 4:
            if block[k] > 0:
                low_2 = start_2 if b == 0 else 0
                for i in range(low_2, N):
                    out[b, i] = row[i] + 1.0


# Reproducer (never remove): the test ahead of the loop evaluated the guards of a read inner one first, so
# ``block[k] > 0`` indexed out of bounds where ``k < 4`` does not hold
def test_an_inner_guard_is_tested_only_where_the_outer_one_holds():
    holds = guard_of(read_under_two_guards)
    assert holds([1, 1, 1, 1], [3, 2, 10**8, 0])
    assert not holds([1, 1, 1, 1], [3, 2, 1, 0])
    assert holds([1, 0, 1, 1], [3, 2, 1, 0])


@dace.program
def read_in_a_loop_under_a_guard(
    a: dace.float64[B, N], out: dace.float64[B, N], block: dace.int64[4], index: dace.int64[4]
):
    """``index[3]`` sweeps add the buffer, each where ``block`` is positive at ``index[2]``."""
    row = np.empty(N)
    start, start_2, k, sweeps = index[0], index[1], index[2], index[3]
    for b in range(B):
        low = start if b == 0 else 0
        for i in range(low, N):
            row[i] = 2.0 * a[b, i]
        for sweep in range(sweeps):
            if block[k] > 0:
                low_2 = start_2 if b == 0 else 0
                for i in range(low_2, N):
                    out[b, i] = out[b, i] + row[i]


@dace.program
def bound_read_under_a_guard(
    a: dace.float64[B, N], out: dace.float64[B, N], block: dace.int64[4], index: dace.int64[4]
):
    """The end of the read columns is ``block`` at ``index[1]``, where that is a position of ``block``."""
    row = np.empty(N)
    stored, k = index[0], index[1]
    for b in range(B):
        for i in range(stored):
            row[i] = 2.0 * a[b, i]
        if k < 4:
            high = block[k]
            for i in range(high):
                out[b, i] = row[i] + 1.0


# Reproducer (never remove): the test ahead of the loop indexed ``block[k]`` for a read in a loop that makes no trip
def test_a_guard_in_a_loop_is_tested_only_where_the_loop_runs():
    holds = guard_of(read_in_a_loop_under_a_guard)
    assert holds([1, 1, 1, 1], [3, 2, 10**8, 0])
    assert not holds([1, 1, 1, 1], [3, 2, 1, 2])


# Reproducer (never remove): the test ahead of the loop compared a bound ``block[k]`` before ``k < 4``
def test_a_bound_that_is_read_under_a_guard_is_compared_only_where_it_holds():
    holds = guard_of(bound_read_under_a_guard)
    assert holds([1, 5, 1, 1], [5, 10**8, 0, 0])
    assert holds([1, 5, 1, 1], [5, 1, 0, 0])
    assert not holds([1, 6, 1, 1], [5, 1, 0, 0])


@dace.program
def bound_read_in_one_block_of_a_range(
    a: dace.float64[B, N], out: dace.float64[B, N], block: dace.int64[4], index: dace.int64[4]
):
    """Blocks from ``index[2]`` on read; the last of them up to ``block`` at ``index[1]``."""
    row = np.empty(N)
    stored, k, first = index[0], index[1], index[2]
    for b in range(B):
        high = stored if b == B - 1 else N
        for i in range(high):
            row[i] = 2.0 * a[b, i]
        if b >= first:
            high_2 = block[k] if b == B - 1 else N
            for i in range(high_2):
                out[b, i] = row[i] + 1.0


# Reproducer (never remove): a bound read under a condition on the block was left out of the test ahead of the loop, so
# ICON's velocity_tendencies ran its blocks in order
def test_a_bound_of_a_named_iteration_is_compared_where_that_iteration_reads():
    holds = guard_of(bound_read_in_one_block_of_a_range)
    assert holds([1, 5, 1, 1], [5, 1, 0, 0])
    assert not holds([1, 6, 1, 1], [5, 1, 0, 0])
    assert holds([1, 1, 1, 1], [5, 10**8, BLOCKS, 0])


if __name__ == "__main__":
    pytest.main([__file__])
