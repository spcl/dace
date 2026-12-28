# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The values a loop iteration can store: ``same`` over comparisons, and logical statements in the idiom matchers."""

import numpy as np
import pytest
import sympy

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.idiom_recognition.linear_algebra import (
    LiftLinearAlgebra,
    match_triangular_solve,
)
from dace.transformation.passes.canonicalize.loop_iteration_value import Refused, same, summarize

x, y = sympy.Function("x"), sympy.Function("y")
i = sympy.Symbol("i")
N, M = dace.symbol("N"), dace.symbol("M")


@dace.program
def negation_loop(b: dace.bool_[N], c: dace.bool_[N]):
    for j in range(N):
        with dace.tasklet:
            value << b[j]
            negated >> c[j]
            negated = not value


@dace.program
def last_negation_loop(b: dace.bool_[N, M], c: dace.bool_[N]):
    for j in range(N):
        for k in range(M):
            with dace.tasklet:
                value << b[j, k]
                negated >> c[j]
                negated = not value


@dace.program
def last_comparison_loop(b: dace.float64[N, M], c: dace.bool_[N]):
    for j in range(N):
        for k in range(M):
            with dace.tasklet:
                value << b[j, k]
                positive >> c[j]
                positive = value > 0


@pytest.mark.parametrize("program", [negation_loop, last_negation_loop, last_comparison_loop])
def test_a_loop_storing_a_logical_value_is_no_substitution(program):
    # Reproducer (icon_graupel_rates): ``sympy.expand(Not)`` raised AttributeError in the triangular-solve matcher;
    # an inner loop overwriting the element raised TypeError where the accumulation was tested
    sdfg = program.to_sdfg(simplify=True)
    assert LiftLinearAlgebra().apply_pass(sdfg, {}) is None


def test_a_comparison_value_is_not_an_arithmetic_value():
    # Reproducer: ``StrictGreaterThan - Add`` raised TypeError in the triangular-solve matcher on a ``c = a > b`` loop
    assert not same(x(i) > y(i), y(i) / 2 - x(i))
    assert not same(y(i) / 2 - x(i), x(i) > y(i))


def test_a_comparison_value_equals_itself_only():
    assert same(x(i) > y(i), x(i) > y(i))
    assert not same(x(i) > y(i), x(i) < y(i))


def test_arithmetic_values_compare_by_their_difference():
    assert same(x(i) * 2 + y(i), y(i) + x(i) + x(i))
    assert not same(x(i), y(i))


def test_triangular_solve_matcher_refuses_boolean_not_store():
    """# Reproducer (icon_graupel_rates): a loop storing ``out[k] = not mask[k]`` must return None, not AttributeError."""
    n = dace.symbol("N")
    sdfg = dace.SDFG("invert_mask_loop")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("mask", [n], dace.bool_)
    sdfg.add_array("out", [n], dace.bool_)
    loop = dace.sdfg.state.LoopRegion("loop", "k < N", "k", "k = 0", "k = k + 1", sdfg=sdfg)
    state = loop.add_state("body", is_start_block=True)
    tlet = state.add_tasklet("neg", {"x"}, {"y"}, "y = not x")
    state.add_edge(state.add_read("mask"), None, tlet, "x", dace.Memlet("mask[k]"))
    state.add_edge(tlet, "y", state.add_write("out"), None, dace.Memlet("out[k]"))
    sdfg.add_node(loop, is_start_block=True)
    sdfg.validate()

    assert match_triangular_solve(sdfg, loop) is None


# Reproducer (never remove): a strided copy was summarized as if it were unit stride.
def test_a_strided_copy_is_not_summarized():
    n = dace.symbol("n")

    @dace.program
    def strided(A: dace.float64[n, 16], x: dace.float64[8], y: dace.float64[n]):
        t = np.zeros(8)
        for i in range(n):
            t[:] = A[i, 0:16:2]
            s = 0.0
            for j in range(8):
                s += t[j] * x[j]
            y[i] = s

    sdfg = strided.to_sdfg()
    loop = next(r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion))
    with pytest.raises(Refused, match="strided"):
        summarize(sdfg, loop)


if __name__ == "__main__":
    test_a_comparison_value_is_not_an_arithmetic_value()
    test_a_comparison_value_equals_itself_only()
    test_arithmetic_values_compare_by_their_difference()
    for program in (negation_loop, last_negation_loop, last_comparison_loop):
        test_a_loop_storing_a_logical_value_is_no_substitution(program)
