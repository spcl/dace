# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end + structural tests for :class:`DistributeLoops` on a guarded map
body using a Python-frontend kernel with ICON/cloudsc-style neighbour-gather
indirection in a subset of dimensions.
"""

import copy

import numpy as np

import dace
from dace.sdfg.state import ConditionalBlock
from dace.transformation.passes.canonicalize.loop_distribution import DistributeLoops

N = dace.symbol("N")
L = dace.symbol("L")


def _count_conditional_blocks(sdfg: dace.SDFG) -> int:
    """Number of ``ConditionalBlock`` regions anywhere in ``sdfg`` (recursive)."""
    return sum(1 for cfg in sdfg.all_control_flow_regions(recursive=True) if isinstance(cfg, ConditionalBlock))


@dace.program
def fission_two_outputs(
    active: dace.int32[1],
    w: dace.float64[N, L],
    v: dace.float64[N, L],
    cidx: dace.int32[N, 2],
    vidx: dace.int32[N, 2],
    b: dace.float64[N, L],
    d: dace.float64[N, L],
):
    """CCF's matched shape: ONE map whose body is a guard with two
    independent neighbour-gather outputs (the map body lowers to a
    NestedSDFG holding the ConditionalBlock -- the MapFission-blocking
    NestedSDFG CCF replicates per output group)."""
    for i, k in dace.map[0:N, 0:L]:
        if active[0] > 0:
            b[i, k] = w[cidx[i, 0], k] + 1.0
            d[i, k] = v[vidx[i, 1], k] * 3.0


def _oracle_fission_two(active, w, v, cidx, vidx, n, l):
    b = np.zeros((n, l))
    d = np.zeros((n, l))
    if active[0] > 0:
        for i in range(n):
            for k in range(l):
                b[i, k] = w[cidx[i, 0], k] + 1.0
                d[i, k] = v[vidx[i, 1], k] * 3.0
    return b, d


def test_conditional_component_fission_two_outputs():
    """Guard over two independent gathers -> conditional replicated per
    output; numerically equal to the numpy oracle (taken + not taken)."""
    n, l = 12, 4
    rng = np.random.default_rng(0)
    w = rng.random((n, l))
    v = rng.random((n, l))
    cidx = rng.integers(0, n, size=(n, 2), dtype=np.int32)
    vidx = rng.integers(0, n, size=(n, 2), dtype=np.int32)

    sdfg = fission_two_outputs.to_sdfg(simplify=True)
    cb_before = _count_conditional_blocks(sdfg)
    assert cb_before >= 1, "kernel should start with at least one ConditionalBlock"

    applied = DistributeLoops().apply_pass(sdfg, {})
    assert applied, "DistributeLoops must replicate the guarded NestedSDFG"
    sdfg.validate()

    cb_after = _count_conditional_blocks(sdfg)
    assert cb_after > cb_before, f"conditional must be replicated per output: {cb_before} -> {cb_after}"
    assert cb_after >= 2, "expected one guard per independent output"

    for active_val in (np.int32(1), np.int32(0)):
        active = np.array([active_val], dtype=np.int32)
        exp_b, exp_d = _oracle_fission_two(active, w, v, cidx, vidx, n, l)
        got_b = np.zeros((n, l))
        got_d = np.zeros((n, l))
        csdfg = copy.deepcopy(sdfg)
        csdfg(
            active=active.copy(), w=w.copy(), v=v.copy(), cidx=cidx.copy(), vidx=vidx.copy(), b=got_b, d=got_d, N=n, L=l
        )
        np.testing.assert_allclose(got_b, exp_b, rtol=1e-12, err_msg=f"b mismatch active={active_val}")
        np.testing.assert_allclose(got_d, exp_d, rtol=1e-12, err_msg=f"d mismatch active={active_val}")


if __name__ == "__main__":
    test_conditional_component_fission_two_outputs()
    print("All tests passed.")
