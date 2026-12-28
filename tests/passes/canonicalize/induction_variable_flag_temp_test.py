# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A counter update that reads a comparison temporary is not a constant-step counter."""

import numpy as np

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.induction_variable_substitution import sink_chained_iv_update
from dace.transformation.passes.canonicalize.pipeline import canonicalize


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_a_counter_bumped_by_a_comparison_flag_is_left_alone():
    """histogram_equalization: ``t = x < y; k = k + t`` substituted the comparison into the step and raised."""
    sdfg = dace.SDFG("flag_temp_counter")
    for name, dtype in (("k", dace.int64), ("t", dace.bool_), ("x", dace.int64), ("y", dace.int64)):
        sdfg.add_symbol(name, dtype)
    loop = LoopRegion("l", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    first = loop.add_state("first", is_start_block=True)
    second = loop.add_state("second")
    third = loop.add_state("third")
    loop.add_edge(first, second, dace.InterstateEdge(assignments={"t": "x < y"}))
    loop.add_edge(second, third, dace.InterstateEdge(assignments={"k": "k + t"}))
    assert sink_chained_iv_update(loop, sdfg) is False
    assert loop.edges_between(second, third)[0].data.assignments == {"k": "k + t"}


@dace.program
def counter_reset_in_a_branch(A: dace.float64[64], B: dace.float64[64], N: dace.int32):
    c = 0
    for i in range(N):
        B[c] += 1.0
        c += 1
        A[c] += i + 1
        if i % 3 == 0:
            c = 0


# Reproducer (never remove): the reset in the branch was not counted as a write, so the bump moved past it.
def test_a_counter_reset_in_a_branch_keeps_its_bump_in_place():
    sdfg = counter_reset_in_a_branch.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    for n in (0, 1, 4, 10):
        a, b = np.zeros(64), np.zeros(64)
        sdfg(A=a, B=b, N=n)
        want_a, want_b, c = np.zeros(64), np.zeros(64), 0
        for i in range(n):
            want_b[c] += 1.0
            c += 1
            want_a[c] += i + 1
            if i % 3 == 0:
                c = 0
        assert np.array_equal(a, want_a) and np.array_equal(b, want_b), (n, a[:5], b[:5])


if __name__ == "__main__":
    test_a_counter_bumped_by_a_comparison_flag_is_left_alone()
    test_a_counter_reset_in_a_branch_keeps_its_bump_in_place()
