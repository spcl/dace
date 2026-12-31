# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A reduction map inside an OpenMP team stays a map."""

import numpy as np

import dace
from dace.transformation.passes.vectorization.lift_map_reduction import LiftMapReductionToReduce


def sum_in_a_team() -> dace.SDFG:
    """``out[0] = start[0] + sum(A)`` by a worksharing map inside a ``CPU_Persistent`` region."""
    body = dace.SDFG("body")
    sdfg = dace.SDFG("sum_in_a_team")
    for owner in (sdfg, body):
        owner.add_array("A", ["N"], dace.float64)
        owner.add_array("out", [1], dace.float64)
    inner = body.add_state()
    cols, cols_exit = inner.add_map("cols", dict(k="0:N"), schedule=dace.ScheduleType.CPU_Multicore)
    same = inner.add_tasklet("same", {"a"}, {"o"}, "o = a")
    inner.add_memlet_path(inner.add_read("A"), cols, same, dst_conn="a", memlet=dace.Memlet("A[k]"))
    into_out = dace.Memlet("out[0]", wcr="lambda a, b: a + b")
    inner.add_memlet_path(same, cols_exit, inner.add_write("out"), src_conn="o", memlet=into_out)
    state = sdfg.add_state()
    team, team_exit = state.add_map("team", dict(t="0:1"), schedule=dace.ScheduleType.CPU_Persistent)
    nest = state.add_nested_sdfg(body, {"A"}, {"out"}, {"N": "N"})
    state.add_memlet_path(state.add_read("A"), team, nest, dst_conn="A", memlet=dace.Memlet("A[0:N]"))
    state.add_memlet_path(nest, team_exit, state.add_write("out"), src_conn="out", memlet=dace.Memlet("out[0]"))
    sdfg.validate()
    return sdfg


def test_a_reduction_in_a_persistent_team_is_not_lifted():
    # Reproducer: gmres, a lifted reduction in a team gave NaN and errors of 1e176 on four threads
    sdfg = sum_in_a_team()
    assert LiftMapReductionToReduce().apply_pass(sdfg, {}) is None
    A = np.random.default_rng(0).random(4099)
    out = np.array([100.0])
    sdfg(A=A, out=out, N=A.size)
    np.testing.assert_allclose(out[0], 100.0 + A.sum(), rtol=1e-12)
