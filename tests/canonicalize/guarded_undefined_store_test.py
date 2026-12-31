# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``np.empty`` under a guard: once its store is dropped, no guard without an arm may stay beside the maps."""

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock
from dace.transformation.passes.canonicalize.pipeline import canonicalize, stage_labels

K, N = dace.symbol("K"), dace.symbol("N")


@dace.program
def guarded_levels(a: dace.float64[K, N], idx: dace.int64[N], keep: dace.bool[K], out: dace.float64[K, N]):
    for k in range(K):
        if not keep[k]:
            continue
        gathered = np.empty((N,), np.float64)
        for i in range(N):
            gathered[i] = a[k, idx[i]]
        doubled = np.empty((N,), np.float64)
        for i in range(N):
            doubled[i] = a[k, idx[i]] * 2.0
        out[k, :] += gathered * doubled


# Reproducer: ICON velocity tendencies kept empty guards beside the cell maps of a level, so the maps lay in several states
@pytest.mark.parametrize("target", ["cpu", "gpu"])
def test_a_guard_of_undefined_stores_alone_leaves_with_them(target):
    sdfg = guarded_levels.to_sdfg(simplify=True)
    labels = stage_labels(target)

    canonicalize(sdfg, target=target, stages=labels[: labels.index("fuse")])

    guards = [
        block
        for sd in sdfg.all_sdfgs_recursive()
        for block in sd.all_control_flow_blocks()
        if isinstance(block, ConditionalBlock)
    ]
    assert guards
    assert not [
        guard.label
        for guard in guards
        if all(not isinstance(b, dace.SDFGState) or b.is_empty() for b in guard.all_control_flow_blocks())
    ]
    cells = [
        state for node, state in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry) and state.sdfg.parent
    ]
    assert len(cells) == 4 and len({id(state) for state in cells}) == 1

    a, idx = np.random.default_rng(3).random((5, 7)), np.arange(7)[::-1].copy()
    keep, out = np.array([True, False, True, True, False]), np.ones((5, 7))
    expected = np.where(keep[:, None], 1.0 + a[:, idx] * (a[:, idx] * 2.0), 1.0)
    if target == "cpu":
        sdfg(a=a, idx=idx, keep=keep, out=out, K=5, N=7)
        np.testing.assert_array_equal(out, expected)


if __name__ == "__main__":
    pytest.main([__file__])
