# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Canonicalization gives each value its own container before it normalizes the guards around the values."""

from unittest import mock

import numpy as np

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.pipeline import NormalizeGuards, canonicalize

N = dace.symbol("N")


@dace.program
def shared_scratch(a: dace.float64[N], b: dace.float64[N], x: dace.float64[N], y: dace.float64[N]):
    """One scalar and one row serve two unrelated guarded loops, as cloudsc's ``zdtdp`` and ``zdqs`` do."""
    row = np.zeros((N,), dtype=np.float64)
    for i in range(N):
        row[i] = a[i] * 2.0
    for i in range(N):
        if a[i] > 0.5:
            t = row[i] + 1.0
            x[i] = t * t
    for i in range(N):
        row[i] = b[i] * 3.0
    for i in range(N):
        if b[i] > 0.5:
            t = row[i] - 1.0
            y[i] = t * t


def loops_writing(sdfg: dace.SDFG) -> dict[str, set[str]]:
    """The outermost loops that write each transient."""
    writers: dict[str, set[str]] = {}
    for loop in sdfg.nodes():
        for state in loop.states() if isinstance(loop, LoopRegion) else ():
            for node in state.data_nodes():
                if state.sdfg.arrays[node.data].transient and state.in_degree(node):
                    writers.setdefault(node.data, set()).add(loop.label)
    return writers


def test_no_two_loops_share_a_scratch_container_when_the_guards_are_normalized():
    sdfg = shared_scratch.to_sdfg(simplify=True)
    original = NormalizeGuards.apply_pass
    at_guards = []

    def record(self, graph, results):
        at_guards.append(loops_writing(graph))
        return original(self, graph, results)

    with mock.patch.object(NormalizeGuards, "apply_pass", autospec=True, side_effect=record):
        canonicalize(sdfg, target="cpu")
    assert at_guards[0]
    assert {name: loops for name, loops in at_guards[0].items() if len(loops) > 1} == {}

    rng = np.random.default_rng(0)
    a, b = rng.random(11), rng.random(11)
    x, y = np.zeros(11), np.zeros(11)
    sdfg(a=a, b=b, x=x, y=y, N=11)
    np.testing.assert_allclose(x, np.where(a > 0.5, (a * 2 + 1) ** 2, 0), rtol=1e-14)
    np.testing.assert_allclose(y, np.where(b > 0.5, (b * 3 - 1) ** 2, 0), rtol=1e-14)


if __name__ == "__main__":
    test_no_two_loops_share_a_scratch_container_when_the_guards_are_normalized()
