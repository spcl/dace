# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Gradients of branches whose condition reads a value that is overwritten later."""

import numpy as np
import pytest

import dace
from dace import SDFG, InterstateEdge, Memlet, SDFGState
from dace.autodiff import add_backward_pass
from dace.sdfg.state import ControlFlowRegion, LoopRegion


@dace.program
def branch_in_loop(X: dace.float64[4], Y: dace.float64[4]):
    s = np.zeros((1,))
    for i in range(4):
        s[0] = X[i] * 1.5
        if s[0] > 0.5:
            Y[i] = 2.0 * X[i]
        else:
            Y[i] = 3.0 * X[i]


@dace.program
def sum_of_branches(X: dace.float64[4], S: dace.float64[1]):
    Y = np.zeros((4,))
    branch_in_loop(X, Y)
    S[0] = np.sum(Y)


@dace.program
def sum_of_branches_in_nest(X: dace.float64[2, 3], S: dace.float64[1]):
    Y = np.zeros((2, 3))
    s = np.zeros((1,))
    for i in range(2):
        for j in range(2, -1, -1):
            s[0] = X[i, j] * 1.5
            if s[0] > 0.5:
                Y[i, j] = 2.0 * X[i, j]
            else:
                Y[i, j] = 3.0 * X[i, j]
    S[0] = np.sum(Y)


def check_gradient(sdfg: SDFG, x: np.ndarray, expected: np.ndarray, simplify: bool) -> None:
    add_backward_pass(sdfg, outputs=["S"], inputs=["X"], simplify=simplify)
    gradient = np.zeros_like(x)
    sdfg(X=x.copy(), S=np.zeros(1), gradient_X=gradient, gradient_S=np.ones(1))
    assert np.allclose(gradient, expected), f"got {gradient}, expected {expected}"


# Reproducer (never remove): every reversed iteration took the branch of the last one, interstate conditions in autodiff
@pytest.mark.autodiff
@pytest.mark.parametrize("simplify", [False, True])
def test_condition_overwritten_in_loop(simplify: bool):
    sdfg = sum_of_branches.to_sdfg(simplify=True)
    x = np.array([0.9, 0.1, 0.7, 0.2])
    check_gradient(sdfg, x, np.array([2.0, 3.0, 2.0, 3.0]), simplify)


# Reproducer (never remove): the conditions of a loop nest were read after the loops, interstate conditions in autodiff
@pytest.mark.autodiff
def test_condition_overwritten_in_loop_nest():
    x = np.array([[0.9, 0.1, 0.7], [0.2, 0.8, 0.3]])
    check_gradient(sum_of_branches_in_nest.to_sdfg(), x, np.array([[2.0, 3.0, 2.0], [3.0, 2.0, 3.0]]), True)


def add_scaled_read(
    region: ControlFlowRegion,
    label: str,
    factor: float,
    source: str,
    target: str,
    add: bool = False,
    start: bool = False,
) -> SDFGState:
    """Add a state that computes ``target = factor * source``, or adds to the target."""
    state = region.add_state(label, is_start_block=start)
    tasklet = state.add_tasklet("scale", {"x": None}, {"out": None}, f"out = {factor} * x")
    state.add_edge(state.add_read(source.split("[")[0]), None, tasklet, "x", Memlet(source))
    memlet = Memlet(target, wcr="lambda a, b: a + b" if add else None)
    state.add_edge(tasklet, "out", state.add_write(target.split("[")[0]), None, memlet)
    return state


# Reproducer (never remove): a condition read a scalar that a later state overwrites, interstate conditions in autodiff
@pytest.mark.autodiff
def test_condition_overwritten_after_branch():
    sdfg = SDFG("autodiff_condition_overwritten_after_branch")
    sdfg.add_array("X", [2], dace.float64)
    sdfg.add_array("S", [1], dace.float64)
    sdfg.add_transient("s", [1], dace.float64)
    write = add_scaled_read(sdfg, "write", 1.0, "X[0]", "s[0]")
    then_branch = add_scaled_read(sdfg, "then_branch", 2.0, "X[0]", "S[0]")
    else_branch = add_scaled_read(sdfg, "else_branch", 3.0, "X[0]", "S[0]")
    overwrite = add_scaled_read(sdfg, "overwrite", 1.0, "X[1]", "s[0]")
    use = add_scaled_read(sdfg, "use", 1.0, "s[0]", "S[0]", add=True)
    sdfg.add_edge(write, then_branch, InterstateEdge("s[0] > 0.5"))
    sdfg.add_edge(write, else_branch, InterstateEdge("not (s[0] > 0.5)"))
    sdfg.add_edge(then_branch, overwrite, InterstateEdge())
    sdfg.add_edge(else_branch, overwrite, InterstateEdge())
    sdfg.add_edge(overwrite, use, InterstateEdge())
    check_gradient(sdfg, np.array([0.9, 0.1]), np.array([2.0, 1.0]), False)


# Reproducer (never remove): a condition on a scalar that each iteration writes, interstate conditions in autodiff
@pytest.mark.autodiff
def test_condition_on_a_scalar_of_the_iteration():
    sdfg = SDFG("autodiff_condition_on_a_scalar_of_the_iteration")
    sdfg.add_array("X", [3], dace.float64)
    sdfg.add_array("S", [1], dace.float64)
    sdfg.add_transient("s", [1], dace.float64)
    loop = LoopRegion("loop", "i < 3", "i", "i = 0", "i = i + 1")
    sdfg.add_edge(sdfg.add_state("init", is_start_block=True), loop, InterstateEdge())
    sdfg.add_edge(loop, sdfg.add_state("end"), InterstateEdge())
    write = add_scaled_read(loop, "write", 1.0, "X[i]", "s[0]", start=True)
    then_branch = add_scaled_read(loop, "then_branch", 2.0, "X[i]", "S[0]", add=True)
    else_branch = add_scaled_read(loop, "else_branch", 3.0, "X[i]", "S[0]", add=True)
    merge = loop.add_state("merge")
    loop.add_edge(write, then_branch, InterstateEdge("s[0] > 0.5"))
    loop.add_edge(write, else_branch, InterstateEdge("not (s[0] > 0.5)"))
    loop.add_edge(then_branch, merge, InterstateEdge())
    loop.add_edge(else_branch, merge, InterstateEdge())
    check_gradient(sdfg, np.array([0.9, 0.7, 0.2]), np.array([2.0, 2.0, 3.0]), False)


if __name__ == "__main__":
    test_condition_overwritten_in_loop(False)
    test_condition_overwritten_in_loop(True)
    test_condition_overwritten_in_loop_nest()
    test_condition_overwritten_after_branch()
    test_condition_on_a_scalar_of_the_iteration()
