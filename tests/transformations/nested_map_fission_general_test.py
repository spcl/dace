# Copyright 2019-2024 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the generalized ``NestedMapFission`` transformation.

``NestedMapFission`` duplicates a parent map once per independent inner map.
Besides the original NestedSDFG-wrapped form it also handles the common
inlined same-state shape (a parent map directly enclosing >= 2 inner maps,
no NestedSDFG indirection), delegating the dependency-respecting split to
``MapFission``. Applied repeatedly it cascades an arbitrarily deep nest.

All kernels use the dace Python frontend only.
"""

import copy

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.transformation.dataflow.nested_map_fission import NestedMapFission

N, M = dace.symbol("N"), dace.symbol("M")


@dace.program
def two_independent(x: dace.float64[N, M], y: dace.float64[N, M]):
    for j in dace.map[0:M]:
        for i in dace.map[0:N]:
            x[i, j] = 1.0
        for i in dace.map[0:N]:
            y[i, j] = 2.0


@dace.program
def single_inner_map(x: dace.float64[N, M]):
    for j in dace.map[0:M]:
        for i in dace.map[0:N]:
            x[i, j] = 1.0


def _toplevel_map_entries(sdfg: dace.SDFG):
    """Top-level (outermost) ``MapEntry`` nodes across all states.

    :param sdfg: The SDFG to scan.
    :return: The list of outermost map entries.
    """
    return [n for st in sdfg.states() for n in st.nodes() if isinstance(n, nodes.MapEntry) and st.entry_node(n) is None]


def test_inlined_two_independent_maps_are_split():
    n, m = 6, 5
    sdfg = two_independent.to_sdfg(simplify=True)
    assert len(_toplevel_map_entries(sdfg)) == 1

    x0, y0 = np.zeros((n, m)), np.zeros((n, m))
    copy.deepcopy(sdfg)(x=x0, y=y0, N=n, M=m)

    applied = sdfg.apply_transformations_repeated(NestedMapFission)
    assert applied >= 1
    sdfg.validate()
    # The single parent map became two independent parent maps.
    assert len(_toplevel_map_entries(sdfg)) == 2

    x1, y1 = np.zeros((n, m)), np.zeros((n, m))
    sdfg(x=x1, y=y1, N=n, M=m)
    assert np.allclose(x1, x0) and np.allclose(y1, y0)
    assert np.allclose(x1, 1.0) and np.allclose(y1, 2.0)


def test_single_inner_map_is_noop():
    sdfg = single_inner_map.to_sdfg(simplify=True)
    # Only one inner map: nothing to duplicate, the pass must not apply.
    assert sdfg.apply_transformations_repeated(NestedMapFission) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
