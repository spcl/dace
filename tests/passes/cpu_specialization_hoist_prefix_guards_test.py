# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A guard of the leading axes of a collapsed map is tested once per tile of the last axis."""

import numpy as np

import dace
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock
from dace.transformation.passes.cpu_specialization.hoist_prefix_guards import HoistPrefixGuards

N, M = dace.symbol("N"), dace.symbol("M")


@dace.program
def outer_guard(a: dace.int32[N], b: dace.int32[M], out: dace.float64[N, M]):
    for i, j in dace.map[0:N, 0:M]:
        if a[i] >= 0 and b[j] == a[i]:
            out[i, j] = a[i] + j


@dace.program
def inner_guard(a: dace.int32[N], b: dace.int32[M], out: dace.float64[N, M]):
    for i, j in dace.map[0:N, 0:M]:
        if b[j] >= 0 and b[j] != a[i]:
            out[i, j] = a[i] + j


@dace.program
def effect_outside_guard(a: dace.int32[N], b: dace.int32[M], out: dace.float64[N, M]):
    for i, j in dace.map[0:N, 0:M]:
        out[i, j] = b[j]
        if a[i] >= 0:
            out[i, j] = a[i] + j


def maps(sdfg: dace.SDFG) -> list[nodes.MapEntry]:
    return [item[0] for item in sdfg.all_nodes_recursive() if isinstance(item[0], nodes.MapEntry)]


def collapsed(program: dace.frontend.python.parser.DaceProgram) -> dace.SDFG:
    """The program as one map over (i, j) the CPU shares out collapsed."""
    sdfg = program.to_sdfg(simplify=True)
    (entry,) = maps(sdfg)
    entry.map.schedule = dace.ScheduleType.CPU_Multicore
    entry.map.collapse = 2
    return sdfg


def test_guard_of_the_outer_axis_leaves_the_inner_loop():
    # Reproducer (never remove): the outer guard of a collapsed map was tested for every pair (dbcsr, 2.9x slower)
    sdfg = collapsed(outer_guard)
    assert HoistPrefixGuards().apply_pass(sdfg, {}) == 1
    sdfg.validate()

    (merged, state) = next(
        (n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry) and n.map.collapse == 2
    )
    assert merged.map.params[0] == "i" and merged.map.schedule == dace.ScheduleType.CPU_Multicore
    (nest,) = [n for n in state.scope_children()[merged] if isinstance(n, nodes.NestedSDFG)]
    (guard,) = nest.sdfg.nodes()
    assert isinstance(guard, ConditionalBlock)
    assert [entry.map.params for entry in maps(nest.sdfg)] == [["j"]]

    for m in (0, 3, 1000):
        a = np.array([2, -1, 0, 7, -5], dtype=np.int32)
        b = (np.arange(m) % 8).astype(np.int32)
        out = np.zeros((a.size, m))
        expected = np.where((a[:, None] >= 0) & (a[:, None] == b[None, :]), a[:, None] + np.arange(m), 0.0)
        sdfg(a=a, b=b, out=out, N=a.size, M=m)
        np.testing.assert_array_equal(out, expected)


def test_guard_that_depends_on_the_inner_axis_stays():
    assert HoistPrefixGuards().apply_pass(collapsed(inner_guard), {}) is None


def test_guard_that_does_not_cover_every_effect_stays():
    assert HoistPrefixGuards().apply_pass(collapsed(effect_outside_guard), {}) is None


if __name__ == "__main__":
    test_guard_of_the_outer_axis_leaves_the_inner_loop()
    test_guard_that_depends_on_the_inner_axis_stays()
    test_guard_that_does_not_cover_every_effect_stays()
