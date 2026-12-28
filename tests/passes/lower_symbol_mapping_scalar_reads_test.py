# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A scalar that a condition inside a map body tests is mapped as a symbol by the frontend. Simplification gives it a
connector and a memlet, so the passes that order, rename or delete data see the read."""

import numpy as np
import pytest

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.analysis.analysis import AccessSets
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")


@dace.program
def carried_flag(a: dace.float64[8], b: dace.float64[8, 4]):
    flag = 0.0
    for i in range(8):
        for j in dace.map[0:4]:
            if flag > 0:
                b[i, j] = 1.0
        flag = a[i]


@dace.program
def temporary_of_two_loops(a: dace.float64[8], b: dace.float64[8, 4], c: dace.float64[8, 4]):
    for i in range(8):
        t = a[i] - 3
        for j in dace.map[0:4]:
            if t > 0:
                b[i, j] = 1.0
    for i in range(8):
        t = a[i] - 5
        for j in dace.map[0:4]:
            if t > 0:
                c[i, j] = 1.0


@dace.program
def fractional_threshold(a: dace.float64[N, 4], b: dace.float64[N, 4], thr: dace.float64):
    for i in dace.map[0:N]:
        t = a[i, 0]
        for j in dace.map[0:4]:
            if t > thr:
                b[i, j] = 1.0


def test_access_sets_read_a_symbol_mapped_scalar():
    sdfg = carried_flag.to_sdfg(simplify=False)
    access_sets = AccessSets().apply_pass(sdfg, {})
    (loop,) = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]
    assert "flag" in access_sets[loop][0]


@pytest.mark.parametrize("canonical", [False, True])
def test_a_flag_a_later_iteration_tests(canonical):
    sdfg = carried_flag.to_sdfg(simplify=True)
    if canonical:
        canonicalize(sdfg, target="cpu", validate=True)
    nests = [(n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG)]
    for nest, state in nests:
        scope = state.entry_node(nest) or nest
        for write in (n for n in state.data_nodes() if n.data == "flag" and state.in_degree(n) > 0):
            assert write in set(state.bfs_nodes(scope)) or scope in set(state.bfs_nodes(write))
    b = np.zeros((8, 4))
    sdfg(a=np.arange(8.0), b=b)
    assert np.array_equal(b[:, 0], [0, 0, 1, 1, 1, 1, 1, 1])


def test_two_loops_that_set_the_same_temporary_become_maps():
    sdfg = temporary_of_two_loops.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    assert not any(isinstance(r, LoopRegion) for r in sdfg.all_control_flow_regions(recursive=True))
    a, b, c = np.arange(8.0), np.zeros((8, 4)), np.zeros((8, 4))
    sdfg(a=a, b=b, c=c)
    assert np.array_equal(b[:, 0], a > 3)
    assert np.array_equal(c[:, 0], a > 5)


def test_a_floating_point_scalar_is_not_truncated():
    sdfg = fractional_threshold.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    a, b = np.tile(np.linspace(0.0, 1.0, 8)[:, None], (1, 4)), np.zeros((8, 4))
    sdfg(a=a, b=b, thr=0.5, N=8)
    assert np.array_equal(b, a > 0.5)


@dace.program
def guarded_by_an_argument(a: dace.float64[N], b: dace.float64[N], thr: dace.float64):
    for i in dace.map[0:N]:
        if thr > 0:
            b[i] = a[i]


def test_an_argument_nothing_writes_stays_mapped_with_its_type():
    sdfg = guarded_by_an_argument.to_sdfg(simplify=True)
    (nest,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG)]
    (name,) = [inner for inner, value in nest.symbol_mapping.items() if str(value) == "thr"]
    assert nest.sdfg.symbols[name] == dace.float64
    b = np.zeros(4)
    sdfg(a=np.ones(4), b=b, thr=0.5, N=4)
    assert np.array_equal(b, np.ones(4))


if __name__ == "__main__":
    test_access_sets_read_a_symbol_mapped_scalar()
    for canonical in (False, True):
        test_a_flag_a_later_iteration_tests(canonical)
    test_two_loops_that_set_the_same_temporary_become_maps()
    test_a_floating_point_scalar_is_not_truncated()
    test_an_argument_nothing_writes_stays_mapped_with_its_type()
