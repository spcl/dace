# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Gradients of loops that overwrite a value which the backward pass needs."""

import numpy as np
import pytest

import dace
from dace import SDFG, InterstateEdge, Memlet, SDFGState
from dace.autodiff import add_backward_pass
from dace.sdfg.state import ControlFlowRegion, LoopRegion

X = np.array([0.9, 0.7, 0.2])
C = 1.5


def add_tasklet(state: SDFGState, code: str, inputs: dict[str, str], output: str, add: bool = False) -> None:
    """Add a tasklet that computes ``out`` from memlets such as ``X[i]``."""
    tasklet = state.add_tasklet("compute", dict.fromkeys(inputs), {"out": None}, code)
    for connector, memlet in inputs.items():
        state.add_edge(state.add_read(memlet.split("[")[0]), None, tasklet, connector, Memlet(memlet))
    memlet = Memlet(output, wcr="lambda a, b: a + b" if add else None)
    state.add_edge(tasklet, "out", state.add_write(output.split("[")[0]), None, memlet)


def make_loop(name: str) -> tuple[SDFG, LoopRegion]:
    """Create ``s = C; for i in range(3): ...``."""
    sdfg = SDFG(name)
    sdfg.add_array("X", [3], dace.float64)
    sdfg.add_array("C", [1], dace.float64)
    sdfg.add_array("S", [1], dace.float64)
    sdfg.add_transient("s", [1], dace.float64)
    init = sdfg.add_state("init", is_start_block=True)
    add_tasklet(init, "out = c", {"c": "C[0]"}, "s[0]")
    loop = LoopRegion("loop", "i < 3", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, InterstateEdge())
    sdfg.add_edge(loop, sdfg.add_state("end"), InterstateEdge())
    return sdfg, loop


def add_product(region: ControlFlowRegion, label: str = "product") -> SDFGState:
    """Add a state with ``S += s * X[i]``."""
    state = region.add_state(label)
    add_tasklet(state, "out = a * x", {"a": "s[0]", "x": "X[i]"}, "S[0]", add=True)
    return state


def check_gradient(sdfg: SDFG, expected: np.ndarray) -> None:
    add_backward_pass(sdfg, outputs=["S"], inputs=["X"], simplify=False)
    gradient = np.zeros(3)
    sdfg(X=X.copy(), C=np.array([C]), S=np.zeros(1), gradient_X=gradient, gradient_S=np.ones(1))
    assert np.allclose(gradient, expected), f"got {gradient}, expected {expected}"


# Reproducer (never remove): only the first write in the loop was checked, _check_node_overwrite in autodiff
@pytest.mark.autodiff
def test_second_write_in_loop_varies():
    sdfg, loop = make_loop("autodiff_second_write_varies")
    first = loop.add_state(is_start_block=True)
    add_tasklet(first, "out = c", {"c": "C[0]"}, "s[0]")
    second = loop.add_state_after(first)
    add_tasklet(second, "out = a * x", {"a": "s[0]", "x": "X[i]"}, "s[0]")
    use = loop.add_state_after(second)
    add_tasklet(use, "out = a * a", {"a": "s[0]"}, "S[0]", add=True)
    check_gradient(sdfg, 2 * C * C * X)


# Reproducer (never remove): writes in an outer loop were ignored, _check_node_overwrite in autodiff
@pytest.mark.autodiff
def test_write_in_outer_loop():
    sdfg, loop = make_loop("autodiff_write_in_outer_loop")
    write = loop.add_state(is_start_block=True)
    add_tasklet(write, "out = x", {"x": "X[i]"}, "s[0]")
    inner = LoopRegion("inner", "j < 2", "j", "j = 0", "j = j + 1")
    loop.add_node(inner)
    loop.add_edge(write, inner, InterstateEdge())
    use = inner.add_state(is_start_block=True)
    add_tasklet(use, "out = a * a", {"a": "s[0]"}, "S[0]", add=True)
    check_gradient(sdfg, 4 * X)


# Reproducer (never remove): a tasklet that uses the loop variable counted as constant, _check_node_overwrite in autodiff
@pytest.mark.autodiff
def test_write_uses_loop_variable_in_tasklet():
    sdfg, loop = make_loop("autodiff_loop_variable_in_tasklet")
    write = loop.add_state(is_start_block=True)
    add_tasklet(write, "out = i + 1.0", {}, "s[0]")
    loop.add_edge(write, add_product(loop), InterstateEdge())
    check_gradient(sdfg, np.array([1.0, 2.0, 3.0]))


# Reproducer (never remove): an accumulation of a constant counted as constant, _check_node_overwrite in autodiff
@pytest.mark.autodiff
def test_accumulated_constant():
    sdfg, loop = make_loop("autodiff_accumulated_constant")
    write = loop.add_state(is_start_block=True)
    add_tasklet(write, "out = c", {"c": "C[0]"}, "s[0]", add=True)
    loop.add_edge(write, add_product(loop), InterstateEdge())
    check_gradient(sdfg, np.array([2 * C, 3 * C, 4 * C]))


# Reproducer (never remove): a write that some iterations skip counted as constant, _check_node_overwrite in autodiff
@pytest.mark.autodiff
def test_constant_write_in_branch():
    sdfg, loop = make_loop("autodiff_constant_write_in_branch")
    start = loop.add_state(is_start_block=True)
    write = loop.add_state()
    add_tasklet(write, "out = 7.0", {}, "s[0]")
    use = add_product(loop)
    loop.add_edge(start, write, InterstateEdge("i > 0"))
    loop.add_edge(start, use, InterstateEdge("i <= 0"))
    loop.add_edge(write, use, InterstateEdge())
    check_gradient(sdfg, np.array([C, 7.0, 7.0]))


@dace.program
def squares_in_nest(X: dace.float64[3], C: dace.float64[1], S: dace.float64[1]):
    Y = np.zeros((3,))
    for i in range(3):
        s = X[i] * C[0]
        for j in range(2):
            Y[i] += s * s
    S[0] = np.sum(Y)


# Reproducer (never remove): plain Python hit the ignored write in an outer loop, _check_node_overwrite in autodiff
@pytest.mark.autodiff
def test_write_in_outer_loop_of_a_program():
    check_gradient(squares_in_nest.to_sdfg(simplify=True), 4 * C * C * X)


@pytest.mark.autodiff
def test_repeated_constant_write_is_not_stored():
    sdfg, loop = make_loop("autodiff_repeated_constant_write")
    write = loop.add_state(is_start_block=True)
    add_tasklet(write, "out = 2.0 * c", {"c": "C[0]"}, "s[0]")
    loop.add_edge(write, add_product(loop), InterstateEdge())
    check_gradient(sdfg, np.full(3, 2 * C))
    assert "stored_s" not in sdfg.arrays


if __name__ == "__main__":
    test_second_write_in_loop_varies()
    test_write_in_outer_loop()
    test_write_uses_loop_variable_in_tasklet()
    test_accumulated_constant()
    test_constant_write_in_branch()
    test_write_in_outer_loop_of_a_program()
    test_repeated_constant_write_is_not_stored()
