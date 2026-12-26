# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``if x[j] > best[0]: best[0] = x[j]`` with the guard's two reads staged in scalars before the branch."""

import copy

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.reduce import Reduce
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize.idiom_recognition.carried import LiftReductions


def staged_extreme(name: str, staged_type=dace.float64, transient: bool = True, read_after: bool = False):
    sdfg = dace.SDFG(name)
    sdfg.add_array("x", [8], dace.float64)
    sdfg.add_array("best", [3], dace.float64)
    sdfg.add_array("seen", [1], dace.float64)
    sdfg.add_scalar("value", staged_type, transient=transient)
    sdfg.add_scalar("kept", dace.float64, transient=True)
    loop = LoopRegion("loop", "j < 8", "j", "j = 0", "j = j + 1")
    sdfg.add_node(loop, is_start_block=True)
    load = loop.add_state("load", is_start_block=True)
    load.add_nedge(load.add_read("x"), load.add_write("value"), dace.Memlet("x[j]"))
    load.add_nedge(load.add_read("best"), load.add_write("kept"), dace.Memlet("best[1]"))
    guard = ConditionalBlock("guard")
    loop.add_node(guard)
    loop.add_edge(load, guard, dace.InterstateEdge())
    branch = ControlFlowRegion("then", sdfg=sdfg)
    store = branch.add_state("store", is_start_block=True)
    store.add_nedge(store.add_read("x"), store.add_write("best"), dace.Memlet("x[j] -> [1]"))
    guard.add_branch(CodeBlock("value > kept"), branch)
    if read_after:
        after = sdfg.add_state_after(loop, "after")
        after.add_nedge(after.add_read("value"), after.add_write("seen"), dace.Memlet("value[0] -> [0]"))
    sdfg.validate()
    return sdfg


def arguments(sdfg: dace.SDFG) -> dict:
    rng = np.random.default_rng(5)
    values = {"x": rng.random(8) - 2.0, "best": np.full(3, -1.9), "seen": np.zeros(1), "value": 0.0}
    return {name: values[name] for name in sdfg.arglist()}


def lift(sdfg: dace.SDFG) -> int:
    """Lifts, checks the values against the loop, and returns the number of Reduce nodes."""
    plain, expected = copy.deepcopy(sdfg), arguments(sdfg)
    plain.name += "_plain"
    plain(**expected)
    LiftReductions().apply_pass(sdfg, {})
    sdfg.validate()
    got = arguments(sdfg)
    sdfg(**got)
    for name in ("best", "seen"):
        if name in got:
            np.testing.assert_array_equal(got[name], expected[name])
    return sum(isinstance(n, Reduce) for n, state in sdfg.all_nodes_recursive())


def test_a_guard_staged_in_scalars_lifts_to_a_reduce():
    assert lift(staged_extreme("staged_extreme")) == 1


@pytest.mark.parametrize(
    "case, options",
    [
        ("converted", {"staged_type": dace.float32}),
        ("visible", {"transient": False}),
        ("read_after", {"read_after": True}),
    ],
)
def test_a_staged_scalar_that_is_more_than_a_copy_for_the_guard_keeps_the_loop(case: str, options: dict):
    assert lift(staged_extreme(f"staged_extreme_{case}", **options)) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
