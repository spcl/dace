# Copyright 2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``/`` on two integers in a condition is a true division and ``//`` floors, in a branch, a loop, and an interstate
edge, whatever passes run before the code is generated."""

from collections.abc import Callable

import numpy as np
import pytest

import dace
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.interstate import LoopToMap
from dace.transformation.passes.canonicalize.pipeline import canonicalize

SIZE, FIRST = 16, -8
VALUES = {"N": -5, "d": -2}
K = np.arange(SIZE, dtype=np.int32) - 7


def new_sdfg(name: str) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    for symbol in VALUES:
        sdfg.add_symbol(symbol, dace.int64)
    sdfg.add_array("k", [SIZE], dace.int32)
    sdfg.add_array("out", [SIZE], dace.float64)
    return sdfg


def store(region: ControlFlowRegion, value: float, index: str, start: bool = True) -> dace.SDFGState:
    state = region.add_state(f"store_{int(value)}", is_start_block=start)
    tasklet = state.add_tasklet("store", {}, {"o"}, f"o = {value}")
    state.add_edge(tasklet, "o", state.add_write("out"), None, dace.Memlet(f"out[{index}]"))
    return state


def branch_sdfg(condition: str, name: str) -> dace.SDFG:
    """``out[t] = 1 if condition else 2`` for every ``t``."""
    sdfg = new_sdfg(name)
    loop = LoopRegion("loop", f"t < {SIZE + FIRST}", "t", f"t = {FIRST}", "t = t + 1", sdfg=sdfg)
    sdfg.add_node(loop, is_start_block=True)
    guard = ConditionalBlock("guard", sdfg=sdfg)
    loop.add_node(guard, is_start_block=True)
    for value, code in ((1.0, dace.properties.CodeBlock(condition)), (2.0, None)):
        branch = ControlFlowRegion(f"branch_{int(value)}", sdfg=sdfg)
        guard.add_branch(code, branch)
        store(branch, value, f"t - ({FIRST})")
    return sdfg


def loop_sdfg(condition: str, name: str) -> dace.SDFG:
    """``out[t] = 1`` while ``condition`` holds."""
    sdfg = new_sdfg(name)
    loop = LoopRegion("loop", condition, "t", f"t = {FIRST}", "t = t + 1", sdfg=sdfg)
    sdfg.add_node(loop, is_start_block=True)
    store(loop, 1.0, f"t - ({FIRST})")
    return sdfg


def edge_sdfg(condition: str, name: str) -> dace.SDFG:
    """``out[0] = 1 if condition else 2``."""
    sdfg = new_sdfg(name)
    start = sdfg.add_state("start", is_start_block=True)
    sdfg.add_edge(start, store(sdfg, 1.0, "0", start=False), dace.InterstateEdge(condition))
    sdfg.add_edge(start, store(sdfg, 2.0, "0", start=False), dace.InterstateEdge(f"not ({condition})"))
    return sdfg


def in_python(build: Callable, condition: str) -> np.ndarray:
    """What Python makes of the program of ``build``."""

    def holds(t: int) -> bool:
        return eval(condition, {}, {**VALUES, "k": K, "t": t})

    out = np.zeros(SIZE)
    if build is edge_sdfg:
        out[0] = 1 if holds(0) else 2
        return out
    for i in range(SIZE):
        if build is branch_sdfg:
            out[i] = 1 if holds(FIRST + i) else 2
        elif not holds(FIRST + i):
            break
        else:
            out[i] = 1
    return out


def as_built(sdfg: dace.SDFG) -> None:
    """No pass runs."""


def maps(sdfg: dace.SDFG) -> None:
    sdfg.apply_transformations_repeated(LoopToMap)


CASES = [
    (branch_sdfg, "(t + 1) / 2 > 1"),
    (branch_sdfg, "t / d < 1"),
    (branch_sdfg, "t / 2 == N / 2"),
    (branch_sdfg, "k[t + 8] / 2 > 1"),
    (branch_sdfg, "(t / 2) * 2 == t"),
    (branch_sdfg, "N / 2 < t / 3"),
    (branch_sdfg, "t // 3 == -1"),
    (branch_sdfg, "t // d > 1"),
    (loop_sdfg, "t < N / 2"),
    (loop_sdfg, "t <= N / 2"),
    (loop_sdfg, "t < N / 2 + 1"),
    (loop_sdfg, "t / 2 < -1"),
    (loop_sdfg, "2 * t < N / 3 + 0.5"),
    (loop_sdfg, "t < N // 2"),
    (edge_sdfg, "N / 2 < -2"),
    (edge_sdfg, "k[2] / 2 < -2"),
    (edge_sdfg, "N // 2 == -3"),
]


# Reproducer: ``(t + 1) / 2 > 1`` was C's integer division, and a loop that stops there ran 4 times where Python runs 3.
# After canonicalize the quotient was a floor or a truncation, by the passes that had printed it.
@pytest.mark.parametrize("prepare", [as_built, maps, canonicalize])
@pytest.mark.parametrize("build, condition", CASES)
def test_a_condition_divides_as_python_does(build: Callable, condition: str, prepare: Callable) -> None:
    sdfg = build(condition, f"condition_division_{CASES.index((build, condition))}_{prepare.__name__}")
    prepare(sdfg)
    out = np.zeros(SIZE)
    sdfg(out=out, k=K.copy(), **VALUES)
    np.testing.assert_array_equal(out, in_python(build, condition))


@pytest.mark.parametrize("bound", ["N / 2", "N / 2 + 1"])
def test_a_loop_up_to_a_quotient_still_becomes_a_map(bound: str) -> None:
    sdfg = loop_sdfg(f"t < {bound}", "condition_division_map")
    assert sdfg.apply_transformations(LoopToMap) == 1


@pytest.mark.gpu
@pytest.mark.parametrize("condition", ["(t + 1) / 2 > 1", "t // d > 1", "k[t + 8] / 2 > 1"])
def test_a_condition_in_a_kernel_divides_as_python_does(condition: str) -> None:
    sdfg = branch_sdfg(condition, "condition_division_gpu")
    canonicalize(sdfg, target="gpu")
    sdfg.apply_gpu_transformations()
    out = np.zeros(SIZE)
    sdfg(out=out, k=K.copy(), **VALUES)
    np.testing.assert_array_equal(out, in_python(branch_sdfg, condition))


if __name__ == "__main__":
    for prepare in (as_built, maps, canonicalize):
        for build, condition in CASES:
            test_a_condition_divides_as_python_does(build, condition, prepare)
    test_a_loop_up_to_a_quotient_still_becomes_a_map("N / 2")
